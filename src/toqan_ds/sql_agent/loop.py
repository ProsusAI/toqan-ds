# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Native tool-calling agent loop with bounded budgets, deterministic seed, and redacted JSONL logging."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..world import Snapshot, TaskSpec
from .llm import LLMClient, LLMResponse, TokenUsage, ToolCall, ToolLLMClient, redact_secrets
from .pack import PackInfo
from .tools import TOOL_SCHEMAS, CommittedFeature, SandboxToolset

TOOL_HARNESS_VERSION = "sql-feature-agent-v2"


def render_tool_system_prompt(spec: TaskSpec, max_features: int) -> str:
    return (
        "You are a disciplined autonomous relational data scientist operating inside a strict point-in-time (leak-proof) sandbox.\n"
        "Your goal is to produce an Agent-refined DFS feature table by BOTH:\n"
        "  (a) designing high-signal, leak-free, complementary SQL features on top of Heuristic DFS, AND\n"
        "  (b) pruning harmful, noisy, high-null, constant, or redundant Heuristic DFS columns with evidence.\n\n"
        "Workflow:\n"
        "1. Call `inspect_schema` to learn exact tables, keys, timestamps, and the `examples` anchor columns.\n"
        "2. Call `inspect_existing_features` to inspect existing DFS columns AND their strictly train-only "
        "diagnostics (null rates, constant/near-constant flags, redundant high-correlation pairs, and fast train-only "
        "LightGBM gain importance top-15 / bottom-20). Use these diagnostics to avoid duplicating existing aggregates "
        "and to spot weak/noisy/redundant DFS columns worth pruning.\n"
        "3. Draft deterministic, read-only SQL snippets (`SELECT e.row_id, ... FROM examples e LEFT JOIN ...`) "
        "returning exactly one row per example, using `e.seed_time` for all look-back windows.\n"
        "4. Call `validate_and_preview_sql` to check syntax, null rates, cardinality, and DFS redundancy.\n"
        "5. Call `eval_inner_cv_delta` to verify that EVERY candidate SQL addition OR DFS prune improves strictly "
        "train-only inner CV over `(DFS - dropped_dfs_columns) + committed_sql_features` and beats the original "
        "unmodified `DFS-only` baseline (`improvement_vs_original_dfs > 0`).\n"
        "6. Call `commit_feature` for SQL features that add genuine signal (or `drop_feature` to remove weak ones), "
        "and `drop_dfs_features` to prune harmful/noisy/redundant DFS columns (or `restore_dfs_features` if dropping "
        "them hurts inner CV).\n"
        "7. Call `finish` once done (up to "
        f"{max_features} total committed SQL columns; always leave >= 1 active feature overall).\n\n"
        "Modeling guardrails:\n"
        "- For heavy-tailed count/sales/order tasks (`count` or `regression`), prefer log-scaled "
        "(`ln(1 + greatest(x, 0))`) or winsorized/clipped rate and velocity features (`least(greatest(...))`) "
        "over unbounded ratios that can explode on sparse denominators.\n"
        "- Prune DFS columns conservatively in evidence-backed batches (e.g., zero-gain, high-null, near-constant, or "
        "redundant twins) and immediately restore any batch that degrades train-only inner CV.\n\n"
        "Hard rules:\n"
        "- Never reference labels, targets, outcomes, splits, or post-cutoff timestamps.\n"
        "- Never attempt to drop protected anchor, carry, meta, or protocol columns.\n"
        "- Never use nondeterministic functions (`now()`, `random()`, `current_date`, `USING SAMPLE`).\n"
        "- Feature column names must be plain snake_case identifiers without `agent__` prefix or label-like words.\n"
        f"- Task kind is `{spec.kind}` (primary metric: `{spec.metric}`)."
    )


def render_tool_user_prompt(
    snap: Snapshot,
    spec: TaskSpec,
    pack: PackInfo,
    *,
    dfs_summary: dict[str, Any] | None = None,
) -> str:
    desc = str(spec.raw.get("description") or "").strip()
    ex_cols = pack.tables.get("examples", {}).get("columns", [])
    lines = [
        f"# Task: {spec.task}",
        desc or f"Predict `{spec.kind}` outcome for `{spec.entity}` after cutoff.",
        f"Kind: `{spec.kind}` | Primary metric: `{spec.metric}` | Entity key: `{spec.entity_key}`",
        "",
        f"## Anchor Table `examples` (strictly pre-cutoff as of last train cutoff `{pack.last_train_cutoff}`, {pack.examples_rows} rows)",
        f"Columns: {', '.join(ex_cols)}",
    ]
    if pack.exposed_carry_columns:
        lines.append(f"Pre-cutoff carry context columns: {', '.join(pack.exposed_carry_columns)}")
    if pack.exposed_meta_columns:
        lines.append(f"Pre-cutoff structural/join meta columns: {', '.join(pack.exposed_meta_columns)}")
    lines.append("")
    lines.append("## Relational Tables")
    for name in sorted(snap.spec.feature_tables()):
        t = snap.spec.tables[name]
        parts = [f"key={t.key}"]
        if t.time:
            parts.append(f"time={t.time}")
        if t.links:
            parts.append("links={" + ", ".join(f"{k}->{v}" for k, v in sorted(t.links.items())) + "}")
        lines.append(f"- `{name}`: " + "; ".join(parts))
    if dfs_summary and dfs_summary.get("total_dfs_features", 0) > 0:
        lines += [
            "",
            f"## Existing DFS Baseline ({dfs_summary['total_dfs_features']} features)",
            f"- By table: {dfs_summary.get('by_source_table', {})}",
            f"- By aggregation: {dfs_summary.get('by_aggregation', {})}",
            f"- Covered windows (days): {dfs_summary.get('windows_days', [])}",
            "Use `inspect_existing_features` for exact column names before proposing new features.",
        ]
    lines.append("\nBegin by inspecting schema and existing features, then iteratively validate, evaluate CV delta, commit improvements, and finish.")
    return "\n".join(lines) + "\n"


@dataclass
class ToolLoopResult:
    committed: list[CommittedFeature] = field(default_factory=list)
    dropped_dfs_columns: list[str] = field(default_factory=list)
    dropped_dfs_reasons: dict[str, str] = field(default_factory=dict)
    cv_history: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    tool_calls_executed: int = 0
    finished: bool = False
    stop_reason: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    errors: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0


def _redact_result_for_log(name: str, result: dict[str, Any], redact_raw_values: bool) -> dict[str, Any]:
    if not redact_raw_values:
        return result
    clean = dict(result)
    if "rows" in clean:
        clean["rows"] = f"<redacted:{len(clean['rows'])} rows>"
    if name == "inspect_schema" and isinstance(clean.get("tables"), dict):
        tables = {}
        for tname, tinfo in clean["tables"].items():
            cols = [{k: v for k, v in col.items() if k != "top_values"} for col in tinfo.get("columns", [])]
            tables[tname] = {"rows": tinfo.get("rows"), "columns": cols}
        clean["tables"] = tables
    if name == "validate_and_preview_sql" and isinstance(clean.get("diagnostics"), dict):
        clean["diagnostics"] = {
            cname: {k: v for k, v in cinfo.items() if k != "top_values"}
            for cname, cinfo in clean["diagnostics"].items()
        }
    return clean


def _fallback_parse_tool_call(text: str, turn: int) -> list[ToolCall]:
    if not isinstance(text, str) or not text.strip():
        return []
    dec = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if "tool" in obj:
                return [ToolCall(id=f"call_json_{turn}", name=str(obj["tool"]), arguments=dict(obj.get("arguments") or {}))]
            if "action" in obj:
                args = {k: v for k, v in obj.items() if k != "action"}
                return [ToolCall(id=f"call_json_{turn}", name=str(obj["action"]), arguments=args)]
    return []


class ToolAgentSession:
    """Bounded native tool-calling loop with token/time limits and redacted JSONL trajectory logging."""

    def __init__(
        self,
        llm: LLMClient,
        toolset: SandboxToolset,
        snap: Snapshot,
        spec: TaskSpec,
        pack: PackInfo,
        trajectory_path: Path | None = None,
        *,
        max_turns: int = 16,
        max_total_tokens: int | None = None,
        max_wall_seconds: float | None = 300.0,
        seed: int = 0,
        temperature: float = 0.0,
        max_tokens_per_turn: int = 2048,
        redact_raw_values: bool = True,
    ):
        self.llm = llm
        self.toolset = toolset
        self.snap = snap
        self.spec = spec
        self.pack = pack
        self.trajectory_path = Path(trajectory_path) if trajectory_path is not None else None
        self.max_turns = int(max_turns)
        self.max_total_tokens = max_total_tokens
        self.max_wall_seconds = max_wall_seconds
        self.seed = int(seed)
        self.temperature = float(temperature)
        self.max_tokens_per_turn = int(max_tokens_per_turn)
        self.redact_raw_values = bool(redact_raw_values)
        self.result = ToolLoopResult()

    def _log(self, event_kind: str, /, **fields: Any) -> None:
        if self.trajectory_path is None:
            return
        self.trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.trajectory_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": round(time.time(), 3), **fields, "kind": event_kind}, default=str) + "\n")

    def _invoke_llm(self, messages: list[dict[str, Any]], turn: int) -> LLMResponse:
        if isinstance(self.llm, ToolLLMClient) or hasattr(self.llm, "complete_with_tools"):
            return self.llm.complete_with_tools(
                messages,
                TOOL_SCHEMAS,
                seed=self.seed + turn,
                temperature=self.temperature,
                max_tokens=self.max_tokens_per_turn,
            )
        text = self.llm.complete(messages)
        calls = tuple(_fallback_parse_tool_call(text, turn))
        return LLMResponse(content=text, tool_calls=calls, model=str(getattr(self.llm, "model_id", "unknown")))

    def run(self) -> ToolLoopResult:
        res = self.result
        t_start = time.monotonic()
        dfs_summary = self.toolset.dfs_index.summary()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": render_tool_system_prompt(self.spec, self.toolset.max_features)},
            {"role": "user", "content": render_tool_user_prompt(self.snap, self.spec, self.pack, dfs_summary=dfs_summary)},
        ]
        self._log(
            "start",
            harness=TOOL_HARNESS_VERSION,
            task=self.spec.task,
            task_kind=self.spec.kind,
            seed=self.seed,
            max_turns=self.max_turns,
            max_total_tokens=self.max_total_tokens,
            max_wall_seconds=self.max_wall_seconds,
            dfs_summary=dfs_summary,
        )

        while res.turns < self.max_turns and not self.toolset.finished:
            if self.max_wall_seconds is not None and (time.monotonic() - t_start) >= self.max_wall_seconds:
                res.stop_reason = "wall_time_budget_exceeded"
                break
            if self.max_total_tokens is not None and res.usage.total_tokens >= self.max_total_tokens:
                res.stop_reason = "token_budget_exceeded"
                break

            res.turns += 1
            verbose = os.environ.get("SQL_AGENT_VERBOSE", "").strip().lower() in ("1", "true", "yes")
            t_turn = time.monotonic()
            try:
                response = self._invoke_llm(messages, res.turns)
            except Exception as err:
                res.stop_reason = f"llm_error:{type(err).__name__}"
                safe_msg = redact_secrets(str(err)[:300])
                err_msg = f"{type(err).__name__}: {safe_msg}"
                res.errors.append(err_msg)
                self._log("llm_error", turn=res.turns, error=type(err).__name__, message=safe_msg)
                if verbose:
                    print(f"[agent:{self.spec.task}] turn={res.turns}/{self.max_turns} LLM_ERROR {err_msg}", file=sys.stderr, flush=True)
                break

            res.usage = res.usage.added(response.usage)
            calls = response.tool_calls or tuple(_fallback_parse_tool_call(response.content, res.turns))
            if verbose:
                call_names = [tc.name for tc in calls]
                print(
                    f"[agent:{self.spec.task}] turn={res.turns}/{self.max_turns} model={response.model} "
                    f"finish={response.finish_reason} tools={call_names} "
                    f"tokens=+{response.usage.total_tokens} (cum={res.usage.total_tokens}) dt={time.monotonic() - t_turn:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": response.content or ""}
            if calls:
                assistant_msg["tool_calls"] = [tc.to_openai_dict() for tc in calls]
            messages.append(assistant_msg)
            self._log(
                "assistant",
                turn=res.turns,
                content_chars=len(response.content or ""),
                tool_calls=[{"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in calls],
                usage=response.usage.to_dict(),
                finish_reason=response.finish_reason,
            )

            if not calls:
                messages.append({
                    "role": "user",
                    "content": json.dumps({
                        "reminder": "Please invoke one of the declared tools (`inspect_schema`, "
                                    "`inspect_existing_features`, `validate_and_preview_sql`, "
                                    "`eval_inner_cv_delta`, `commit_feature`, `drop_feature`, "
                                    "`drop_dfs_features`, `restore_dfs_features`, or `finish`)."
                    }),
                })
                continue

            for tc in calls:
                res.tool_calls_executed += 1
                t_tool = time.monotonic()
                tool_out = self.toolset.dispatch(tc.name, tc.arguments)
                if verbose:
                    extra = ""
                    if not tool_out.get("ok", True):
                        extra = f" err={str(tool_out.get('message') or tool_out.get('error') or '')[:120]}"
                    elif tc.name == "eval_inner_cv_delta":
                        extra = (
                            f" metric={tool_out.get('metric')} imp={tool_out.get('improvement')} "
                            f"vs_orig={tool_out.get('improvement_vs_original_dfs')} improved={tool_out.get('improved')}"
                        )
                    elif tc.name == "commit_feature":
                        extra = f" cols={tool_out.get('columns')} total={tool_out.get('total_committed_columns')}"
                    print(
                        f"[agent:{self.spec.task}]   tool={tc.name} ok={bool(tool_out.get('ok', True))} dt={time.monotonic() - t_tool:.1f}s{extra}",
                        file=sys.stderr,
                        flush=True,
                    )
                self._log(
                    "tool_result",
                    turn=res.turns,
                    tool_call_id=tc.id,
                    tool=tc.name,
                    ok=bool(tool_out.get("ok", True)),
                    result=_redact_result_for_log(tc.name, tool_out, self.redact_raw_values),
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(tool_out, default=str),
                })
                if self.toolset.finished:
                    break

        res.finished = self.toolset.finished
        res.committed = self.toolset.committed_list()
        res.dropped_dfs_columns = self.toolset.dropped_dfs_list()
        res.dropped_dfs_reasons = dict(self.toolset.dropped_dfs_reasons)
        res.cv_history = list(self.toolset.cv_history)
        res.elapsed_seconds = round(time.monotonic() - t_start, 3)
        if not res.stop_reason:
            res.stop_reason = "finished" if res.finished else "max_turns"
        self._log(
            "end",
            stop_reason=res.stop_reason,
            turns=res.turns,
            tool_calls_executed=res.tool_calls_executed,
            committed_columns=self.toolset.active_column_names(),
            dropped_dfs_columns=res.dropped_dfs_columns,
            usage=res.usage.to_dict(),
            elapsed_seconds=res.elapsed_seconds,
            errors=res.errors,
        )
        return res
