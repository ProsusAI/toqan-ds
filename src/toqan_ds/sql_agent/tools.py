# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Native sandbox tool definitions and stateful dispatcher for the SQL Feature Agent.

Exposes nine tightly scoped, zero-leakage tools:
1. ``inspect_schema`` — tables, columns, types, row counts, and sample-safe stats from ``pack.duckdb``.
2. ``inspect_existing_features`` — existing DFS feature manifest + strictly train-only diagnostics.
3. ``validate_and_preview_sql`` — hostile-SQL AST/sandbox validation + pre-cutoff DuckDB dry-run diagnostics.
4. ``eval_inner_cv_delta`` — strictly train-only temporal/entity-grouped inner-CV delta.
5. ``commit_feature`` — accept a validated SQL snippet into the active feature set.
6. ``drop_feature`` — remove a previously committed SQL feature from the active set.
7. ``drop_dfs_features`` — prune weak/noisy/redundant DFS columns with guardrails and inner-CV feedback.
8. ``restore_dfs_features`` — restore previously dropped DFS columns back into the active set.
9. ``finish`` — conclude exploration and submit committed SQL features + DFS refinements for verification.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from ..world import Snapshot, TaskSpec, open_world
from . import features as F
from .inner_cv import ID_AND_LABEL_COLS, CVDeltaResult, DFSFeatureIndex, InnerCVEvaluator
from .pack import PackInfo, forbidden_example_columns
from .sqltool import QueryService, Refused, check_sql

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_schema",
            "description": (
                "Inspect available tables, columns, DuckDB types, row counts, and sample-safe aggregate stats "
                "strictly from the train pre-cutoff world pack (including the `examples` anchor table)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {
                        "type": "string",
                        "description": "Optional single table name to inspect; omit to inspect all tables.",
                    },
                    "include_stats": {
                        "type": "boolean",
                        "description": "Whether to compute null rates, distinct counts, and numeric min/max/mean.",
                        "default": True,
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_existing_features",
            "description": (
                "Inspect existing DFS feature names, types, source tables, windows, and strictly train-only "
                "diagnostics (null rates, constant/near-constant flags, redundant high-correlation pairs, "
                "and fast train-only LightGBM gain importance top-15 / bottom-20) so you can design "
                "complementary SQL features and prune noisy/redundant DFS columns with evidence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {"type": "string", "description": "Optional source table filter."},
                    "pattern": {"type": "string", "description": "Optional regex filter on feature names."},
                    "limit": {"type": "integer", "description": "Max matching features to return (1..200).", "default": 50},
                    "include_diagnostics": {
                        "type": "boolean",
                        "description": "Include train-only DFS diagnostics.",
                        "default": True,
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_and_preview_sql",
            "description": (
                "Run a candidate feature SQL snippet (`SELECT e.row_id, ... FROM examples e LEFT JOIN ...`) "
                "through the hostile-SQL validator and read-only pre-cutoff DuckDB pack. Returns schema, "
                "null rate, cardinality, numeric range, DFS redundancy hints, and runtime diagnostics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "Read-only deterministic SELECT/WITH query returning row_id + >=1 feature column, 1 row per example.",
                    },
                    "name": {"type": "string", "description": "Optional logical label for this candidate snippet."},
                },
                "required": ["sql"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "eval_inner_cv_delta",
            "description": (
                "Evaluate a candidate SQL snippet and/or hypothetical DFS column pruning via strictly train-only "
                "temporal/entity-grouped inner CV on top of `(DFS - dropped_dfs_columns) + committed_sql_features`, "
                "reporting deltas against BOTH current state and original unmodified DFS-only baseline."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "Optional validated feature SQL snippet. Omit to evaluate DFS pruning or current state.",
                    },
                    "feature_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subset of output column names from `sql` to evaluate.",
                    },
                    "drop_dfs_columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional additional DFS column names to hypothetically drop during this CV check.",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "commit_feature",
            "description": (
                "Commit a validated SQL snippet into the final accepted agent feature set. "
                "Subsequent `eval_inner_cv_delta` calls include all committed features in the baseline."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Unique identifier for this committed feature snippet."},
                    "sql": {"type": "string", "description": "Read-only deterministic feature SQL snippet."},
                    "description": {"type": "string", "description": "Concise description of the domain signal."},
                    "column_type": {
                        "type": "string",
                        "enum": ["number", "boolean", "category", "ordinal"],
                        "description": "Optional declared type when the snippet emits one column.",
                    },
                    "columns": {
                        "type": "array",
                        "description": "Optional per-column metadata [{name, type, description}] for multi-column snippets.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "type": {"type": "string", "enum": ["number", "boolean", "category", "ordinal"]},
                                "description": {"type": "string"},
                            },
                            "required": ["name"],
                        },
                    },
                },
                "required": ["name", "sql"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drop_feature",
            "description": "Remove a previously committed SQL feature (by snippet name or column name).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Snippet name or column name to remove."},
                    "reason": {"type": "string", "description": "Short reason for dropping the feature."},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "drop_dfs_features",
            "description": (
                "Prune weak, noisy, high-null, constant, or redundant DFS columns from the active feature set. "
                "Refuses protected columns or emptying the active feature set. Returns train-only inner-CV feedback."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Existing DFS column names to drop.",
                    },
                    "reason": {"type": "string", "description": "Concise evidence-based reason for pruning."},
                },
                "required": ["columns", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restore_dfs_features",
            "description": "Restore previously dropped DFS columns back into the active feature set.",
            "parameters": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Previously dropped DFS column names to restore.",
                    },
                },
                "required": ["columns"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish feature discovery and submit all committed SQL features and DFS refinements for replay and leakage verification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Brief summary of committed features, pruned DFS columns, and rationale.",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
]


@dataclass(frozen=True)
class CommittedFeature:
    name: str
    sql: str
    columns: tuple[str, ...]
    declared: dict[str, dict[str, Any]] = field(default_factory=dict)
    cv_delta: float | None = None
    cv_improvement: float | None = None
    cv_metric: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sql": self.sql,
            "columns": list(self.columns),
            "declared": self.declared,
            "cv_delta": self.cv_delta,
            "cv_improvement": self.cv_improvement,
            "cv_metric": self.cv_metric,
        }


def _safe_column_diagnostics(
    frame: pd.DataFrame,
    checked: F.Validated,
    *,
    redact_raw_values: bool = True,
) -> dict[str, dict[str, Any]]:
    diag: dict[str, dict[str, Any]] = {}
    for col in [c for c in frame.columns if c != "row_id"]:
        info: dict[str, Any] = dict(checked.stats.get(col) or {})
        if col in checked.rejected:
            info["status"] = "rejected"
            info["rejection_reason"] = checked.rejected[col]
        else:
            info["status"] = "ok"
            s = checked.frame[col]
            if checked.types.get(col) in ("number", "ordinal", "boolean"):
                vals = s.dropna().astype(float)
                if len(vals):
                    info["min"] = round(float(vals.min()), 6)
                    info["median"] = round(float(vals.median()), 6)
                    info["mean"] = round(float(vals.mean()), 6)
                    info["max"] = round(float(vals.max()), 6)
            elif not redact_raw_values and checked.types.get(col) == "category":
                top = s.dropna().value_counts().head(5)
                info["top_values"] = {str(k): int(v) for k, v in top.items()}
        diag[col] = info
    return diag


class SandboxToolset:
    """Executes all 9 sandboxed agent tools while tracking committed features, DFS drops, and CV history."""

    def __init__(
        self,
        *,
        snap: Snapshot,
        spec: TaskSpec,
        pack: PackInfo,
        service: QueryService,
        train_examples: pd.DataFrame | None = None,
        dfs_index: DFSFeatureIndex | None = None,
        inner_cv: InnerCVEvaluator | None = None,
        open_world_fn: Callable = open_world,
        max_features: int = F.MAX_FEATURES,
        replay_workers: int = 1,
        statement_timeout_s: float = 30.0,
        redact_raw_values: bool = True,
    ):
        if train_examples is not None and "split" in train_examples.columns:
            bad = set(train_examples["split"].dropna().unique()) - {"train"}
            if bad:
                raise ValueError(f"SandboxToolset must only receive train_examples; got splits {sorted(bad)}")
        self.snap = snap
        self.spec = spec
        self.pack = pack
        self.service = service
        self.train_examples = train_examples
        self.dfs_index = dfs_index if dfs_index is not None else DFSFeatureIndex()
        self.inner_cv = inner_cv
        self.open_world_fn = open_world_fn
        self.max_features = int(max_features)
        self.replay_workers = max(1, int(replay_workers))
        self.statement_timeout_s = float(statement_timeout_s)
        self.redact_raw_values = bool(redact_raw_values)
        self.forbidden_columns = forbidden_example_columns(spec)

        prot: set[str] = (
            set(ID_AND_LABEL_COLS)
            | {spec.entity_key, spec.unit_key}
            | ({spec.example_key} if spec.example_key else set())
            | set(spec.carry)
            | set(spec.meta)
            | set(spec.label_extra)
            | set(pack.exposed_carry_columns)
            | set(pack.exposed_meta_columns)
            | set(self.dfs_index.protected_columns)
        )
        self.protected_columns: frozenset[str] = frozenset(prot)

        self.committed: dict[str, CommittedFeature] = {}
        self._committed_train_frames: dict[str, pd.DataFrame] = {}
        self._train_eval_cache: dict[str, tuple[pd.DataFrame, F.Validated]] = {}
        self._cv_cache: dict[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], CVDeltaResult] = {}
        self.dropped_dfs_columns: set[str] = set()
        self.dropped_dfs_reasons: dict[str, str] = {}
        self.cv_history: list[dict[str, Any]] = []
        self.finished: bool = False
        self.finish_summary: str = ""

    def active_column_names(self) -> list[str]:
        return [c for cf in self.committed.values() for c in cf.columns]

    def committed_list(self) -> list[CommittedFeature]:
        return list(self.committed.values())

    def dropped_dfs_list(self) -> list[str]:
        return sorted(self.dropped_dfs_columns)

    def prunable_dfs_columns(self) -> list[str]:
        return [c for c in self.dfs_index.columns if c not in self.protected_columns]

    def active_dfs_columns(self) -> list[str]:
        return [c for c in self.prunable_dfs_columns() if c not in self.dropped_dfs_columns]

    def _validate_dfs_drop_request(
        self,
        columns: Any,
        *,
        extra_active_sql_cols: int = 0,
    ) -> tuple[list[str] | None, dict[str, Any] | None]:
        if not isinstance(columns, list) or not columns:
            return None, {
                "ok": False,
                "error": "bad_columns",
                "message": "`columns` must be a non-empty list of DFS column names",
            }
        cleaned: list[str] = []
        for item in columns:
            if not isinstance(item, str) or not item.strip():
                return None, {
                    "ok": False,
                    "error": "bad_columns",
                    "message": "each entry in `columns` must be a non-empty string",
                }
            cname = item.strip()
            if cname not in cleaned:
                cleaned.append(cname)

        protected_hits = [c for c in cleaned if c in self.protected_columns]
        if protected_hits:
            return None, {
                "ok": False,
                "error": "protected_column",
                "message": f"refusing to drop protected anchor/carry/meta/protocol column(s): {protected_hits}",
                "protected_columns": protected_hits,
            }

        dfs_set = set(self.dfs_index.columns)
        committed_set = set(self.active_column_names())
        unknown = [c for c in cleaned if c not in dfs_set]
        if unknown:
            committed_hits = [c for c in unknown if c in committed_set]
            hint = f" (use `drop_feature` for committed SQL column(s): {committed_hits})" if committed_hits else ""
            return None, {
                "ok": False,
                "error": "unknown_dfs_column",
                "message": f"column(s) not found in the DFS feature set: {unknown}{hint}",
                "unknown_columns": unknown,
            }

        proposed_dropped = self.dropped_dfs_columns | set(cleaned)
        remaining_dfs = [c for c in self.prunable_dfs_columns() if c not in proposed_dropped]
        total_remaining = len(remaining_dfs) + len(self.active_column_names()) + int(extra_active_sql_cols)
        if total_remaining < 1:
            return None, {
                "ok": False,
                "error": "cannot_empty_feature_set",
                "message": "refusing to empty the total active feature set; at least 1 active feature must remain",
                "active_dfs_count": len(self.active_dfs_columns()),
                "committed_sql_count": len(self.active_column_names()),
            }
        return cleaned, None

    def _active_committed_train_frame(self) -> pd.DataFrame | None:
        if not self._committed_train_frames:
            return None
        frames = list(self._committed_train_frames.values())
        merged = frames[0]
        for f in frames[1:]:
            merged = merged.merge(f, on="row_id", how="inner", validate="one_to_one")
        return merged

    def _validate_snippet_on_pack(self, sql: str) -> tuple[str, pd.DataFrame, F.Validated, float]:
        t0 = time.perf_counter()
        normalized_sql = check_sql(
            sql,
            F.allowed_tables(self.snap),
            snippet=True,
            forbidden_columns=self.forbidden_columns,
        )
        frame = self.service.run_snippet(normalized_sql, max_rows=self.pack.examples_rows)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if "row_id" not in frame.columns or len(frame.columns) < 2:
            raise F.ProposalError("snippet must return `row_id` plus at least one feature column")
        if frame["row_id"].duplicated().any() or len(frame) != self.pack.examples_rows:
            raise F.ProposalError(
                f"snippet must return exactly one row per example ({self.pack.examples_rows}), got {len(frame)}"
            )
        cols = [c for c in frame.columns if c != "row_id"]
        F.check_names(cols, max_features=self.max_features)
        checked = F.validate_columns(frame, pd.Series(True, index=frame.index))
        return normalized_sql, frame, checked, elapsed_ms

    def _eval_snippet_on_train(self, normalized_sql: str) -> tuple[pd.DataFrame, F.Validated]:
        if normalized_sql in self._train_eval_cache:
            return self._train_eval_cache[normalized_sql]
        if self.train_examples is None:
            raise RuntimeError("train_examples not configured for inner CV evaluation")
        feats = F.evaluate_snippets(
            self.snap,
            self.spec,
            self.train_examples,
            [normalized_sql],
            open_world_fn=self.open_world_fn,
            timeout_s=self.statement_timeout_s,
            max_workers=self.replay_workers,
        )
        cols = [c for c in feats.columns if c != "row_id"]
        F.check_names(cols, max_features=self.max_features)
        checked = F.validate_columns(feats, pd.Series(True, index=feats.index))
        self._train_eval_cache[normalized_sql] = (feats, checked)
        return feats, checked

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        args = arguments if isinstance(arguments, dict) else {}
        if name == "inspect_schema":
            return self.inspect_schema(
                table=args.get("table"),
                include_stats=bool(args.get("include_stats", True)),
            )
        if name == "inspect_existing_features":
            return self.inspect_existing_features(
                table=args.get("table"),
                pattern=args.get("pattern"),
                limit=int(args.get("limit", 50)),
                include_diagnostics=bool(args.get("include_diagnostics", True)),
            )
        if name == "validate_and_preview_sql":
            return self.validate_and_preview_sql(
                sql=str(args.get("sql") or ""),
                name=args.get("name"),
            )
        if name == "eval_inner_cv_delta":
            return self.eval_inner_cv_delta(
                sql=str(args.get("sql") or ""),
                feature_names=args.get("feature_names"),
                drop_dfs_columns=args.get("drop_dfs_columns") or None,
            )
        if name == "commit_feature":
            return self.commit_feature(
                name=str(args.get("name") or ""),
                sql=str(args.get("sql") or ""),
                description=str(args.get("description") or ""),
                column_type=args.get("column_type"),
                columns=args.get("columns"),
            )
        if name == "drop_feature":
            return self.drop_feature(
                name=str(args.get("name") or ""),
                reason=str(args.get("reason") or ""),
            )
        if name == "drop_dfs_features":
            return self.drop_dfs_features(
                columns=args.get("columns"),
                reason=str(args.get("reason") or ""),
            )
        if name == "restore_dfs_features":
            return self.restore_dfs_features(columns=args.get("columns"))
        if name == "finish":
            return self.finish(summary=str(args.get("summary") or ""))
        return {"ok": False, "error": "unknown_tool", "message": f"unknown tool {name!r}"}

    def inspect_schema(self, *, table: str | None = None, include_stats: bool = True) -> dict[str, Any]:
        out = self.service.inspect_schema(
            table=table or None,
            include_stats=include_stats,
            redact_raw_values=self.redact_raw_values,
        )
        if "error" in out:
            return {"ok": False, **out}
        return {
            "ok": True,
            "last_train_cutoff": self.pack.last_train_cutoff,
            "task_kind": self.spec.kind,
            "entity_key": self.spec.entity_key,
            "example_key": self.spec.example_key,
            "exposed_carry_columns": list(self.pack.exposed_carry_columns),
            "exposed_meta_columns": list(self.pack.exposed_meta_columns),
            **out,
        }

    def inspect_existing_features(
        self,
        *,
        table: str | None = None,
        pattern: str | None = None,
        limit: int = 50,
        include_diagnostics: bool = True,
    ) -> dict[str, Any]:
        return {
            "ok": True,
            **self.dfs_index.inspect(
                table=table,
                pattern=pattern,
                limit=limit,
                include_diagnostics=include_diagnostics,
                dropped_columns=self.dropped_dfs_columns,
            ),
            "already_committed_agent_features": self.active_column_names(),
        }

    def validate_and_preview_sql(self, *, sql: str, name: str | None = None) -> dict[str, Any]:
        try:
            normalized_sql, frame, checked, elapsed_ms = self._validate_snippet_on_pack(sql)
        except (F.ProposalError, Refused, RuntimeError) as err:
            return {"ok": False, "error": "validation_failed", "message": str(err)}
        cols = [c for c in frame.columns if c != "row_id"]
        redundancy = self.dfs_index.check_redundancy(checked.frame)
        diag = _safe_column_diagnostics(frame, checked, redact_raw_values=self.redact_raw_values)
        return {
            "ok": True,
            "name": name,
            "columns": cols,
            "usable_columns": sorted(checked.types),
            "rejected_columns": checked.rejected,
            "diagnostics": diag,
            "dfs_redundancy_warnings": redundancy,
            "pack_rows": int(len(frame)),
            "runtime_ms": elapsed_ms,
            "source_tables": list(F.snippet_tables(normalized_sql, self.snap)),
        }

    def eval_inner_cv_delta(
        self,
        *,
        sql: str = "",
        feature_names: list[str] | None = None,
        drop_dfs_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        if self.inner_cv is None:
            return {"ok": False, "error": "inner_cv_unavailable", "message": "inner CV evaluator is unavailable"}

        sql_text = (sql or "").strip()
        normalized_sql = ""
        selected: list[str] = []
        cand_frame: pd.DataFrame | None = None
        rejected_cols: dict[str, str] = {}
        redundancy: dict[str, dict[str, Any]] = {}

        if sql_text:
            try:
                normalized_sql = check_sql(
                    sql_text,
                    F.allowed_tables(self.snap),
                    snippet=True,
                    forbidden_columns=self.forbidden_columns,
                )
                _, checked = self._eval_snippet_on_train(normalized_sql)
            except (F.ProposalError, Refused, RuntimeError) as err:
                return {"ok": False, "error": "evaluation_failed", "message": str(err)}

            rejected_cols = dict(checked.rejected)
            usable = list(checked.types)
            if feature_names:
                missing = [c for c in feature_names if c not in usable]
                if missing:
                    return {
                        "ok": False,
                        "error": "invalid_feature_names",
                        "message": f"requested columns not usable on train: {missing}",
                        "usable_columns": usable,
                        "rejected_columns": checked.rejected,
                    }
                selected = list(feature_names)
            else:
                selected = usable

            if not selected:
                return {
                    "ok": False,
                    "error": "no_usable_columns",
                    "message": f"all candidate columns failed train-only validation: {checked.rejected}",
                    "rejected_columns": checked.rejected,
                }
            cand_frame = checked.frame[["row_id", *selected]]
            redundancy = self.dfs_index.check_redundancy(cand_frame)

        cand_dropped = set(self.dropped_dfs_columns)
        if drop_dfs_columns is not None:
            cleaned_drops, err_resp = self._validate_dfs_drop_request(
                drop_dfs_columns,
                extra_active_sql_cols=len(selected),
            )
            if err_resp is not None:
                return err_resp
            assert cleaned_drops is not None
            cand_dropped |= set(cleaned_drops)

        committed_frame = self._active_committed_train_frame()
        committed_sig = tuple(self.active_column_names())
        cur_drop_sig = tuple(sorted(self.dropped_dfs_columns))
        cand_drop_sig = tuple(sorted(cand_dropped))
        cache_key = (normalized_sql + "|" + ",".join(selected), committed_sig, cur_drop_sig, cand_drop_sig)
        try:
            if cache_key in self._cv_cache:
                cv_res = self._cv_cache[cache_key]
            else:
                cv_res = self.inner_cv.evaluate_delta(
                    cand_frame,
                    committed_frame=committed_frame,
                    committed_columns=committed_sig,
                    dropped_dfs_columns=cur_drop_sig,
                    candidate_dropped_dfs_columns=cand_drop_sig,
                )
                self._cv_cache[cache_key] = cv_res
        except Exception as err:
            return {"ok": False, "error": "cv_failed", "message": str(err)[:300]}

        record = {
            "event": "eval_inner_cv_delta",
            "sql": normalized_sql,
            "columns": selected,
            "candidate_dropped_dfs_columns": list(cand_drop_sig),
            **cv_res.to_dict(),
            "dfs_redundancy_warnings": redundancy,
        }
        self.cv_history.append(record)
        return {
            "ok": True,
            **cv_res.to_dict(),
            "rejected_columns": rejected_cols,
            "dfs_redundancy_warnings": redundancy,
        }

    def commit_feature(
        self,
        *,
        name: str,
        sql: str,
        description: str = "",
        column_type: str | None = None,
        columns: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        snippet_name = str(name).strip()
        if not snippet_name:
            return {"ok": False, "error": "bad_name", "message": "commit_feature requires a non-empty `name`"}
        if snippet_name in self.committed:
            return {"ok": False, "error": "duplicate_snippet", "message": f"feature {snippet_name!r} is already committed; drop it first"}

        try:
            normalized_sql, frame, checked, elapsed_ms = self._validate_snippet_on_pack(sql)
        except (F.ProposalError, Refused, RuntimeError) as err:
            return {"ok": False, "error": "commit_rejected", "message": str(err)}

        out_cols = [c for c in frame.columns if c != "row_id"]
        existing_cols = set(self.active_column_names())
        clash = sorted(set(out_cols) & existing_cols)
        if clash:
            return {"ok": False, "error": "duplicate_columns", "message": f"columns already committed: {clash}"}
        if len(existing_cols) + len(out_cols) > self.max_features:
            return {
                "ok": False,
                "error": "too_many_features",
                "message": f"committing {len(out_cols)} columns would exceed max_features ({self.max_features})",
            }

        declared: dict[str, dict[str, Any]] = {}
        if columns:
            for item in columns:
                if not isinstance(item, dict) or "name" not in item:
                    return {"ok": False, "error": "bad_columns", "message": "each entry in `columns` requires `name`"}
                cname = str(item["name"])
                ctype = item.get("type")
                if ctype is not None and ctype not in F.COLUMN_TYPES:
                    return {"ok": False, "error": "bad_type", "message": f"{cname}: type must be in {F.COLUMN_TYPES}"}
                declared[cname] = {"type": ctype, "description": str(item.get("description") or description)}
            if set(declared) != set(out_cols):
                return {
                    "ok": False,
                    "error": "columns_mismatch",
                    "message": f"`columns` {sorted(declared)} must match snippet output columns {sorted(out_cols)}",
                }
        else:
            if column_type is not None and column_type not in F.COLUMN_TYPES:
                return {"ok": False, "error": "bad_type", "message": f"column_type must be in {F.COLUMN_TYPES}"}
            for c in out_cols:
                declared[c] = {
                    "type": column_type if len(out_cols) == 1 else None,
                    "description": description,
                }

        checked_decl = F.validate_columns(frame, pd.Series(True, index=frame.index), declared)
        if not checked_decl.types:
            return {
                "ok": False,
                "error": "all_columns_rejected",
                "message": f"every column failed validation on pack: {checked_decl.rejected}",
                "rejected_columns": checked_decl.rejected,
            }

        cv_res: CVDeltaResult | None = None
        if self.inner_cv is not None and self.train_examples is not None:
            try:
                _, train_checked = self._eval_snippet_on_train(normalized_sql)
                usable = [c for c in out_cols if c in train_checked.types]
                if not usable:
                    return {
                        "ok": False,
                        "error": "all_columns_rejected_on_train",
                        "message": f"every column failed train-only validation: {train_checked.rejected}",
                        "rejected_columns": train_checked.rejected,
                    }
                cand_train = train_checked.frame[["row_id", *usable]]
                committed_sig = tuple(self.active_column_names())
                cur_drop_sig = tuple(sorted(self.dropped_dfs_columns))
                cache_key = (normalized_sql + "|" + ",".join(usable), committed_sig, cur_drop_sig, cur_drop_sig)
                if cache_key in self._cv_cache:
                    cv_res = self._cv_cache[cache_key]
                else:
                    cv_res = self.inner_cv.evaluate_delta(
                        cand_train,
                        committed_frame=self._active_committed_train_frame(),
                        committed_columns=committed_sig,
                        dropped_dfs_columns=cur_drop_sig,
                    )
                    self._cv_cache[cache_key] = cv_res
                self._committed_train_frames[snippet_name] = cand_train
            except Exception as err:
                return {"ok": False, "error": "train_eval_failed", "message": str(err)[:300]}

        cf = CommittedFeature(
            name=snippet_name,
            sql=normalized_sql,
            columns=tuple(out_cols),
            declared=declared,
            cv_delta=round(cv_res.delta, 6) if cv_res else None,
            cv_improvement=round(cv_res.improvement, 6) if cv_res else None,
            cv_metric=cv_res.metric if cv_res else None,
        )
        self.committed[snippet_name] = cf
        self.cv_history.append({
            "event": "commit_feature",
            "name": snippet_name,
            "columns": out_cols,
            "kept": True,
            **(cv_res.to_dict() if cv_res else {}),
        })
        return {
            "ok": True,
            "committed_name": snippet_name,
            "columns": out_cols,
            "usable_on_pack": sorted(checked_decl.types),
            "rejected_on_pack": checked_decl.rejected,
            "total_committed_columns": len(self.active_column_names()),
            "dropped_dfs_columns": self.dropped_dfs_list(),
            "pack_runtime_ms": elapsed_ms,
            "cv": cv_res.to_dict() if cv_res else None,
        }

    def drop_feature(self, *, name: str, reason: str = "") -> dict[str, Any]:
        target = str(name).strip()
        found_key = None
        if target in self.committed:
            found_key = target
        else:
            for k, cf in self.committed.items():
                if target in cf.columns:
                    found_key = k
                    break
        if found_key is None:
            return {
                "ok": False,
                "error": "not_found",
                "message": f"no committed feature named {target!r}",
                "committed_features": list(self.committed.keys()),
            }
        cand_remaining_sql = len(self.active_column_names()) - len(self.committed[found_key].columns)
        if self.prunable_dfs_columns() and len(self.active_dfs_columns()) + cand_remaining_sql < 1:
            return {
                "ok": False,
                "error": "cannot_empty_feature_set",
                "message": "refusing to drop the last remaining active feature; restore at least one DFS column first",
            }
        removed = self.committed.pop(found_key)
        self._committed_train_frames.pop(found_key, None)
        self.cv_history.append({
            "event": "drop_feature",
            "name": found_key,
            "columns": list(removed.columns),
            "kept": False,
            "reason": reason,
        })
        return {
            "ok": True,
            "dropped": found_key,
            "dropped_columns": list(removed.columns),
            "remaining_committed_columns": self.active_column_names(),
        }

    def drop_dfs_features(self, *, columns: Any, reason: str = "") -> dict[str, Any]:
        reason_str = str(reason or "").strip()
        if not reason_str:
            return {
                "ok": False,
                "error": "missing_reason",
                "message": "drop_dfs_features requires a non-empty `reason` explaining why these DFS columns are pruned",
            }
        cleaned, err_resp = self._validate_dfs_drop_request(columns)
        if err_resp is not None:
            return err_resp
        assert cleaned is not None

        newly_dropped = [c for c in cleaned if c not in self.dropped_dfs_columns]
        already_dropped = [c for c in cleaned if c in self.dropped_dfs_columns]
        new_drop_set = self.dropped_dfs_columns | set(cleaned)

        cv_res: CVDeltaResult | None = None
        if self.inner_cv is not None and newly_dropped:
            try:
                committed_sig = tuple(self.active_column_names())
                cur_drop_sig = tuple(sorted(self.dropped_dfs_columns))
                cand_drop_sig = tuple(sorted(new_drop_set))
                cache_key = ("__drop_dfs__", committed_sig, cur_drop_sig, cand_drop_sig)
                if cache_key in self._cv_cache:
                    cv_res = self._cv_cache[cache_key]
                else:
                    cv_res = self.inner_cv.evaluate_delta(
                        None,
                        committed_frame=self._active_committed_train_frame(),
                        committed_columns=committed_sig,
                        dropped_dfs_columns=cur_drop_sig,
                        candidate_dropped_dfs_columns=cand_drop_sig,
                    )
                    self._cv_cache[cache_key] = cv_res
            except Exception as err:
                return {"ok": False, "error": "cv_failed", "message": str(err)[:300]}

        for c in cleaned:
            self.dropped_dfs_columns.add(c)
            self.dropped_dfs_reasons[c] = reason_str

        self.cv_history.append({
            "event": "drop_dfs_features",
            "columns": cleaned,
            "newly_dropped": newly_dropped,
            "reason": reason_str,
            **(cv_res.to_dict() if cv_res else {}),
        })
        return {
            "ok": True,
            "dropped_now": newly_dropped,
            "already_dropped": already_dropped,
            "dropped_dfs_columns": self.dropped_dfs_list(),
            "active_dfs_count": len(self.active_dfs_columns()),
            "committed_sql_count": len(self.active_column_names()),
            "reason": reason_str,
            "cv": cv_res.to_dict() if cv_res else None,
        }

    def restore_dfs_features(self, *, columns: Any) -> dict[str, Any]:
        if not isinstance(columns, list) or not columns:
            return {
                "ok": False,
                "error": "bad_columns",
                "message": "`columns` must be a non-empty list of previously dropped DFS column names",
            }
        cleaned: list[str] = []
        for item in columns:
            if not isinstance(item, str) or not item.strip():
                return {
                    "ok": False,
                    "error": "bad_columns",
                    "message": "each entry in `columns` must be a non-empty string",
                }
            cname = item.strip()
            if cname not in cleaned:
                cleaned.append(cname)

        not_dropped = [c for c in cleaned if c not in self.dropped_dfs_columns]
        if not_dropped:
            return {
                "ok": False,
                "error": "not_dropped",
                "message": f"column(s) are not currently dropped: {not_dropped}",
                "dropped_dfs_columns": self.dropped_dfs_list(),
            }

        new_drop_set = self.dropped_dfs_columns - set(cleaned)
        cv_res: CVDeltaResult | None = None
        if self.inner_cv is not None:
            try:
                committed_sig = tuple(self.active_column_names())
                cur_drop_sig = tuple(sorted(self.dropped_dfs_columns))
                cand_drop_sig = tuple(sorted(new_drop_set))
                cache_key = ("__restore_dfs__", committed_sig, cur_drop_sig, cand_drop_sig)
                if cache_key in self._cv_cache:
                    cv_res = self._cv_cache[cache_key]
                else:
                    cv_res = self.inner_cv.evaluate_delta(
                        None,
                        committed_frame=self._active_committed_train_frame(),
                        committed_columns=committed_sig,
                        dropped_dfs_columns=cur_drop_sig,
                        candidate_dropped_dfs_columns=cand_drop_sig,
                    )
                    self._cv_cache[cache_key] = cv_res
            except Exception as err:
                return {"ok": False, "error": "cv_failed", "message": str(err)[:300]}

        for c in cleaned:
            self.dropped_dfs_columns.discard(c)
            self.dropped_dfs_reasons.pop(c, None)

        self.cv_history.append({
            "event": "restore_dfs_features",
            "columns": cleaned,
            **(cv_res.to_dict() if cv_res else {}),
        })
        return {
            "ok": True,
            "restored": cleaned,
            "dropped_dfs_columns": self.dropped_dfs_list(),
            "active_dfs_count": len(self.active_dfs_columns()),
            "committed_sql_count": len(self.active_column_names()),
            "cv": cv_res.to_dict() if cv_res else None,
        }

    def finish(self, *, summary: str = "") -> dict[str, Any]:
        self.finished = True
        self.finish_summary = summary
        return {
            "ok": True,
            "finished": True,
            "committed_snippets": list(self.committed.keys()),
            "committed_columns": self.active_column_names(),
            "n_committed_columns": len(self.active_column_names()),
            "dropped_dfs_columns": self.dropped_dfs_list(),
            "n_dropped_dfs_columns": len(self.dropped_dfs_columns),
        }
