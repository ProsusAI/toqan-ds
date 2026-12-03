# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""High-level standalone runner for the Autonomous Relational Data Scientist (point-in-time sandbox).

Completely decoupled from any web server or vendor-specific stack: accepts any LLM client
built by :func:`toqan_ds.sql_agent.llm.create_llm_client` (OpenAI, Anthropic,
Gemini, OpenRouter, Groq, Ollama, LiteLLM, custom factory, or MockLLMClient).
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..dfs import DfsBuildResult, build_dfs_features
from ..recipe import RecipeError, run_checks
from ..recipe import build as build_recipe
from ..verify import blocking, run_agent_gates
from ..world import Snapshot, TaskSpec, infer_snapshot_spec
from . import features as F
from .compose import EMPTY_SQL
from .compose import compose as compose_recipe
from .inner_cv import DFSFeatureIndex, InnerCVEvaluator
from .llm import LLMClient, ToolLLMClient, create_llm_client
from .loop import TOOL_HARNESS_VERSION, ToolAgentSession
from .pack import build_pack, forbidden_example_columns
from .sqltool import QueryService
from .tools import SandboxToolset

FIXED_CUTOFF = "2000-01-01"
ENTITY_ALIAS = "entity_id"


@dataclass
class SQLAgentResult:
    """Outputs of a point-in-time sandbox Autonomous Relational Data Scientist run."""

    sql: str
    spec: list[dict[str, Any]]
    features: pd.DataFrame               # row_id + agent__<col> features
    dfs_features: pd.DataFrame           # row_id + kept DFS features (before drops)
    dfs_plan: dict[str, Any] | None
    dropped_dfs_columns: list[str] = field(default_factory=list)
    rationale: str = ""
    recipe_checks: dict[str, Any] = field(default_factory=dict)
    gate_report: list[dict[str, Any]] = field(default_factory=list)
    gates_passed: bool = True
    query_log: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    trajectory: list[dict[str, Any]] = field(default_factory=list)

    def combined_features(self) -> pd.DataFrame:
        """Return ``row_id + (DFS - dropped_dfs_columns) + agent__*`` aligned on ``row_id``."""
        drop_set = set(self.dropped_dfs_columns)
        dfs_cols = [c for c in self.dfs_features.columns if c != "row_id" and c not in drop_set]
        base = self.dfs_features[["row_id", *dfs_cols]].copy()
        agent_cols = [c for c in self.features.columns if c != "row_id"]
        if not agent_cols:
            return base
        return base.merge(self.features[["row_id", *agent_cols]], on="row_id", how="left", validate="one_to_one")


def _commit_best_draft(tools: SandboxToolset, res) -> None:
    """If budget ran out before any commit, commit the highest-CV validated draft."""
    drafts = [
        h for h in tools.cv_history
        if h.get("event") == "eval_inner_cv_delta"
        and h.get("sql")
        and (h.get("improvement") or 0) > 0
        and h.get("improved")
    ]
    if not drafts:
        return
    best = max(drafts, key=lambda h: h["improvement"])
    out = tools.commit_feature(
        name="agent_best_draft",
        sql=best["sql"],
        description="Best validated draft by train-only inner CV.",
    )
    if out.get("ok"):
        res.committed = tools.committed_list()


def _resolve_labels(labels: pd.Series, task_kind: str) -> tuple[pd.Series, str, str]:
    y = pd.Series(labels).reset_index(drop=True)
    if task_kind in ("regression", "count"):
        return pd.to_numeric(y, errors="coerce").astype(float), task_kind, "mae"
    classes = sorted(y.dropna().unique().tolist(), key=lambda v: (str(type(v)), v))
    if set(classes) <= {0, 1, True, False}:
        return y.astype(float), "binary", "auroc"
    if len(classes) != 2:
        raise ValueError(f"Binary task requires 2 classes, got {len(classes)}")
    mapping = {classes[0]: 0.0, classes[1]: 1.0}
    return y.map(mapping).astype(float), "binary", "auroc"


def run_sql_feature_agent(
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    labels: pd.Series,
    *,
    task_kind: str = "binary",
    cutoff_column: str | None = None,
    time_columns: dict[str, str] | None = None,
    key_columns: list[str] | tuple[str, ...] = (),
    train_count: int | None = None,
    description: str | None = None,
    task_name: str = "relational-task",
    llm: str | LLMClient | ToolLLMClient | None = None,
    provider: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    base_url: str | None = None,
    api_mode: str | None = None,
    dfs_result: DfsBuildResult | None = None,
    max_dfs_features: int | None = None,
    max_agent_features: int = 40,
    max_turns: int = 12,
    max_wall_seconds: float = 300.0,
    max_total_tokens: int | None = None,
    sample_size: int = 2000,
    inner_cv_folds: int = 3,
    inner_cv_max_train_rows: int = 20_000,
    max_agent_train_rows: int = 60_000,
    statement_timeout_s: float = 60.0,
    replay_workers: int = 4,
    run_gates: bool = True,
    seed: int = 0,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> SQLAgentResult:
    """Run Hardened DFS + provider-agnostic Autonomous Relational Data Scientist end to end.

    If any blocking leakage gate fails, fails closed cleanly to DFS-only features.
    """
    started = time.monotonic()
    time_cols = dict(time_columns or {})
    keys = [k for k in key_columns if k != cutoff_column]

    ex_in = examples.copy().reset_index(drop=True)
    if "row_id" not in ex_in.columns:
        ex_in.insert(0, "row_id", np.arange(len(ex_in), dtype=np.int64))

    n_train = int(train_count if train_count is not None else len(labels))
    if len(labels) < n_train:
        raise ValueError(f"labels length ({len(labels)}) is smaller than train_count ({n_train})")

    y_series, resolved_kind, metric = _resolve_labels(pd.Series(labels).iloc[:n_train], task_kind)

    # Determine entity key
    entity_key: str | None = None
    for k in keys:
        if k in ex_in.columns and any(k in tables[t].columns for t in time_cols if t in tables):
            entity_key = k
            break
    if entity_key is None and keys:
        entity_key = keys[0]
    aliases: dict[str, str] = {}
    if entity_key is None:
        entity_key = ENTITY_ALIAS
        aliases = {ENTITY_ALIAS: "row_id"}

    # 1. Hardened zero-LLM DFS baseline (or reuse precomputed)
    if dfs_result is None:
        dfs_result = build_dfs_features(
            ex_in,
            tables,
            cutoff_column=cutoff_column,
            time_columns=time_cols,
            key_columns=keys,
            train_count=n_train,
            max_features=max_dfs_features,
        )

    dfs_frame = dfs_result.features.copy()
    base_cols = [c for c in dfs_frame.columns if c != "row_id"]

    # Build Snapshot and agent examples frame
    snap = Snapshot(infer_snapshot_spec(tables, time_cols, key_columns=keys), dict(tables))
    ex = ex_in[["row_id", *[k for k in keys if k in ex_in.columns]]].copy()
    if aliases:
        ex[ENTITY_ALIAS] = ex["row_id"]
    ex["seed_time"] = pd.to_datetime(ex_in[cutoff_column]) if cutoff_column and cutoff_column in ex_in.columns else pd.Timestamp(FIXED_CUTOFF)
    ex["cutoff"] = ex["seed_time"].dt.strftime("%Y-%m-%d")

    context_cutoffs = sorted(ex["seed_time"].iloc[:n_train].dropna().unique())
    val_cuts = context_cutoffs[-1:] if len(context_cutoffs) >= 3 else []
    ex["split"] = np.where(
        np.arange(len(ex)) >= n_train,
        "test",
        np.where(ex["seed_time"].isin(val_cuts), "validation", "train"),
    )
    ex["label"] = np.concatenate([y_series.to_numpy(dtype=float), np.full(len(ex) - n_train, np.nan)])

    def _cut(sp: str) -> list[pd.Timestamp]:
        return sorted(pd.Timestamp(c) for c in ex.loc[ex.split == sp, "seed_time"].dropna().unique())

    spec = TaskSpec(
        task=task_name,
        kind=resolved_kind,
        metric=metric,
        entity="example" if aliases else entity_key,
        entity_key=entity_key,
        cutoffs={"train": _cut("train"), "validation": _cut("validation"), "test": _cut("test")},
        raw={"description": (description or "").strip()},
    )

    train_ex = ex[ex.split == "train"].reset_index(drop=True)
    if train_ex.empty:
        # Fallback: treat all context rows as train if validation split took everything
        ex.loc[: n_train - 1, "split"] = "train"
        train_ex = ex[ex.split == "train"].reset_index(drop=True)
        spec = TaskSpec(
            task=spec.task,
            kind=spec.kind,
            metric=spec.metric,
            entity=spec.entity,
            entity_key=spec.entity_key,
            cutoffs={"train": _cut("train"), "validation": [], "test": _cut("test")},
            raw=spec.raw,
        )

    # Subsample train rows strictly for fast inner-CV exploration when train has millions of rows
    # (final recipe replay + gates always run on full examples)
    if max_agent_train_rows and len(train_ex) > max_agent_train_rows:
        train_cuts_sorted = sorted(pd.to_datetime(train_ex["seed_time"]).unique())
        keep_cuts = train_cuts_sorted[-min(len(train_cuts_sorted), max(inner_cv_folds + 1, 4)):]
        sub_pool = train_ex[pd.to_datetime(train_ex["seed_time"]).isin(keep_cuts)].reset_index(drop=True)
        if len(sub_pool) > max_agent_train_rows:
            rng = np.random.default_rng(seed)
            per_cut = max(1, max_agent_train_rows // max(1, len(keep_cuts)))
            picked = []
            for c in keep_cuts:
                g = sub_pool[pd.to_datetime(sub_pool["seed_time"]) == c]
                if len(g) > per_cut:
                    idx = np.sort(rng.choice(len(g), size=per_cut, replace=False))
                    g = g.iloc[idx]
                picked.append(g)
            agent_train_ex = pd.concat(picked, ignore_index=True).sort_values("row_id").reset_index(drop=True)
        else:
            agent_train_ex = sub_pool
    else:
        agent_train_ex = train_ex

    dfs_train = dfs_frame[dfs_frame["row_id"].isin(agent_train_ex["row_id"])].reset_index(drop=True)
    protected = {"row_id", "seed_time", "split", "cutoff", "label", *keys, *aliases}

    # Build/resolve LLM client
    owns_client = isinstance(llm, str) or llm is None
    client = create_llm_client(
        llm,
        provider=provider,
        api_key=api_key,
        api_key_env=api_key_env,
        base_url=base_url,
        api_mode=api_mode,
    )

    with tempfile.TemporaryDirectory(prefix="toqan-sql-agent-") as tmp:
        work = Path(tmp)
        pack = build_pack(snap, spec, ex, work, sample_size=sample_size, seed=seed)
        dfs_index = DFSFeatureIndex(
            base_cols,
            train_frame=dfs_train,
            spec=spec,
            train_labels=agent_train_ex[["row_id", "label"]],
            protected_columns=protected,
            seed=seed,
        )
        inner_cv = InnerCVEvaluator(
            spec,
            agent_train_ex,
            base_features=dfs_train,
            base_columns=base_cols,
            protected_columns=protected,
            n_folds=inner_cv_folds,
            max_train_rows=inner_cv_max_train_rows,
            seed=seed,
        )
        service = QueryService(
            pack.path,
            work / "sql_audit.jsonl",
            F.allowed_tables(snap) - {"examples"},
            timeout_s=statement_timeout_s,
            forbidden_columns=forbidden_example_columns(spec),
        )
        toolset = SandboxToolset(
            snap=snap,
            spec=spec,
            pack=pack,
            service=service,
            train_examples=agent_train_ex,
            dfs_index=dfs_index,
            inner_cv=inner_cv,
            max_features=max_agent_features,
            replay_workers=replay_workers,
            statement_timeout_s=statement_timeout_s,
        )
        try:
            session = ToolAgentSession(
                client,
                toolset,
                snap,
                spec,
                pack,
                work / "trajectory.jsonl",
                max_turns=max_turns,
                max_total_tokens=max_total_tokens,
                max_wall_seconds=max_wall_seconds,
                seed=seed,
            )
            loop_res = session.run()
            if not loop_res.committed and loop_res.stop_reason != "finished":
                _commit_best_draft(toolset, loop_res)
            traj_file = work / "trajectory.jsonl"
            trajectory = [json.loads(line) for line in traj_file.read_text().splitlines()] if traj_file.exists() else []
        finally:
            service.close()
            if owns_client and hasattr(client, "close"):
                client.close()

    committed = list(loop_res.committed)
    dropped_dfs = [c for c in loop_res.dropped_dfs_columns if c in base_cols]
    kept = [
        (i, col, (cf.declared.get(col) or {}).get("type", "number"))
        for i, cf in enumerate(committed)
        for col in cf.columns
    ][:max_agent_features]
    kept_pairs = {(i, col) for i, col, _ in kept}
    snippets = [cf.sql for cf in committed]

    sql = compose_recipe(
        snippets,
        kept,
        key_columns=[k for k in keys if k in ex_in.columns],
        cutoff_column=cutoff_column,
        tables=list(tables),
        time_columns=time_cols,
        aliases=aliases,
        fixed_cutoff=FIXED_CUTOFF,
    )
    spec_out = []
    for i, cf in enumerate(committed):
        for col in cf.columns:
            if (i, col) not in kept_pairs:
                continue
            d = cf.declared.get(col) or {}
            spec_out.append({
                "name": F.PREFIX + col,
                "definition": str(d.get("description") or cf.name)[:300],
                "block": cf.name[:40],
            })

    recipe_checks: dict[str, Any] = {}
    gate_report: list[dict[str, Any]] = []
    gates_passed = True

    if not kept:
        agent_features = ex_in[["row_id"]].copy()
        recipe_checks = {"note": "no new agent SQL features committed"}
    else:
        try:
            agent_features, recipe_checks = run_checks(
                sql,
                spec_out,
                ex_in,
                tables,
                cutoff_column,
                time_cols,
                list(keys),
            )
        except RecipeError as err:
            # Fail closed cleanly to DFS-only on any recipe check failure
            gates_passed = False
            recipe_checks = {"passed": False, "failed_check": err.check, "error": str(err)}
            agent_features = ex_in[["row_id"]].copy()
            sql = EMPTY_SQL
            spec_out = []
            dropped_dfs = []
            kept = []

    if run_gates and kept and gates_passed:
        kept_prefixed = [F.PREFIX + col for _, col, _ in kept]

        def _recipe_builder(s: Snapshot, sub_ex: pd.DataFrame) -> pd.DataFrame:
            # Map agent examples (seed_time) back to the timestamp cutoff column expected by recipe SQL
            sub_in = sub_ex.copy()
            if cutoff_column and "seed_time" in sub_in.columns:
                sub_in[cutoff_column] = pd.to_datetime(sub_in["seed_time"])
            return build_recipe(sql, sub_in, s.frames)[["row_id", *kept_prefixed]]

        gate_report = run_agent_gates(
            lambda: snap.copy(),
            spec,
            ex,
            snippets,
            kept_prefixed,
            features=agent_features,
            dfs_frame=dfs_frame,
            dfs_columns=base_cols,
            dropped_dfs_columns=dropped_dfs,
            max_workers=replay_workers,
            build=_recipe_builder,
        )
        if blocking(gate_report):
            gates_passed = False
            agent_features = ex_in[["row_id"]].copy()
            sql = EMPTY_SQL
            spec_out = []
            dropped_dfs = []

    if on_event is not None:
        on_event("complete", {"gates_passed": gates_passed, "n_agent_features": len(spec_out)})

    usage = {
        "model": str(getattr(client, "model_id", llm or "unknown")),
        "agent_version": TOOL_HARNESS_VERSION,
        "turns": loop_res.turns,
        "tool_calls": loop_res.tool_calls_executed,
        "stop_reason": loop_res.stop_reason,
        "prompt_tokens": loop_res.usage.prompt_tokens,
        "completion_tokens": loop_res.usage.completion_tokens,
        "total_tokens": loop_res.usage.total_tokens,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "agent_loop_seconds": loop_res.elapsed_seconds,
        "errors": list(loop_res.errors),
    }
    query_log = [
        {"name": c.name, "sql": c.sql, "columns": list(c.columns), "cv_improvement": c.cv_improvement}
        for c in committed
    ]
    return SQLAgentResult(
        sql=sql,
        spec=spec_out,
        features=agent_features,
        dfs_features=dfs_frame,
        dfs_plan=dfs_result.plan,
        dropped_dfs_columns=dropped_dfs,
        rationale=(toolset.finish_summary or "").strip()[:4000],
        recipe_checks=recipe_checks,
        gate_report=gate_report,
        gates_passed=gates_passed,
        query_log=query_log,
        usage=usage,
        trajectory=trajectory,
    )
