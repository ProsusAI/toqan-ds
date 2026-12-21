# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""First-class public temporal leakage verifier and blocking verification suite.

Provides two entry points:
- :func:`verify_no_future_leakage`: standalone future-event leakage canary usable with ANY
  feature builder (Hardened DFS, SQL agent recipes, or custom user feature code). Injects
  extreme synthetic events at ``cutoff``, ``cutoff + 1s``, ``cutoff + 1d``, and ``cutoff + 15d``
  (plus tests hard truncation ``event_time < cutoff``) and asserts outputs agree within ``1e-9``.
- :func:`run_agent_gates`: blocking verification suite (``future-rows``, ``determinism``,
  ``single-feature``, plus ``list-metadata`` for ranking tasks; note ``gate_list_metadata``
  currently raises ``NotImplementedError`` for ranking tasks and is deferred to a follow-up).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import pandas as pd

from .sql_agent import gates as G
from .sql_agent.features import evaluate_snippets
from .world import Snapshot, TaskSpec, infer_snapshot_spec, open_world

BLOCKING_GATES = (
    "future-rows",
    "determinism",
    "single-feature",
    "list-metadata",
)


class LeakageError(AssertionError):
    """Raised when a feature builder fails temporal leakage verification."""


@dataclass(frozen=True)
class LeakageCheckResult:
    passed: bool
    cutoffs_checked: list[str]
    planted_rows: int
    changed_columns: list[str]
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "cutoffs_checked": list(self.cutoffs_checked),
            "planted_rows": int(self.planted_rows),
            "changed_columns": list(self.changed_columns),
            "details": list(self.details),
        }


def verify_no_future_leakage(
    builder: Callable[[pd.DataFrame, dict[str, pd.DataFrame]], pd.DataFrame],
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    cutoff_column: str,
    time_columns: dict[str, str],
    entity_key: str,
    entity_table: str | None = None,
    primary_keys: dict[str, str | None] | None = None,
    foreign_keys: dict[str, dict[str, str]] | None = None,
    cutoffs: list[pd.Timestamp] | None = None,
    n_entities: int = 50,
    extreme_value: float = 999_999.0,
    rtol: float = 1e-9,
    atol: float = 1e-9,
    raise_on_fail: bool = False,
) -> LeakageCheckResult:
    """Temporal leakage canary for BOTH DFS and SQL agent (or custom) feature builders.

    For each sampled cutoff ``T``:
    1. Builds baseline features on ``examples[cutoff == T]`` with the unmodified ``tables``.
    2. Injects extreme synthetic events at ``T`` (exact cutoff), ``T + 1s``, ``T + 1d``, and
       ``T + 15d`` for the sampled entities into every timed table (plus late timed parents),
       rebuilds features, and asserts bit-identical outputs within ``1e-9``.
    3. Truncates every timed table strictly to ``event_time < T``, rebuilds features, and
       asserts outputs match baseline within ``1e-9``.
    """
    if "row_id" not in examples.columns:
        ex_all = examples.copy()
        ex_all.insert(0, "row_id", range(len(ex_all)))
    else:
        ex_all = examples

    ex_times = pd.to_datetime(ex_all[cutoff_column])
    if isinstance(ex_times.dtype, pd.DatetimeTZDtype):
        ex_times = ex_times.dt.tz_convert("UTC").dt.tz_localize(None)
    uniq = sorted(pd.Timestamp(c) for c in ex_times.dropna().unique())
    if not uniq:
        return LeakageCheckResult(passed=True, cutoffs_checked=[], planted_rows=0, changed_columns=[], details=[])

    if cutoffs is not None:
        chosen = [pd.Timestamp(c) for c in cutoffs]
    else:
        idxs = sorted({0, len(uniq) // 2, len(uniq) - 1})
        chosen = [uniq[i] for i in idxs]

    snap_spec = infer_snapshot_spec(
        tables,
        dict(time_columns),
        key_columns=[entity_key],
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
    )
    spec = TaskSpec(
        task="leakage-canary",
        kind="binary",
        metric="auroc",
        entity=entity_table or entity_key,
        entity_key=entity_key,
        cutoffs={"train": chosen, "validation": [], "test": []},
    )

    details: list[dict[str, Any]] = []
    all_changed: set[str] = set()
    total_planted = 0

    for ts in chosen:
        sub = ex_all[ex_times == ts].head(n_entities).reset_index(drop=True)
        if sub.empty:
            continue
        baseline = builder(sub, tables)

        # Canary A: inject extreme synthetic rows at ts, ts+1s, ts+1d, ts+15d
        poisoned_snap = Snapshot(snap_spec, dict(tables))
        planted = G.plant_future_rows(
            poisoned_snap,
            spec,
            sub[entity_key].tolist(),
            ts,
            extreme_value=extreme_value,
        )
        total_planted += planted
        after_inject = builder(sub, poisoned_snap.frames)
        inject_diff = G.compare_feature_frames(baseline, after_inject, rtol=rtol, atol=atol)

        # Canary B: truncate all timed tables strictly to time < ts
        truncated_tables = {}
        for tname, df in tables.items():
            tcol = time_columns.get(tname)
            if tcol and tcol in df.columns:
                tser = pd.to_datetime(df[tcol])
                if isinstance(tser.dtype, pd.DatetimeTZDtype):
                    tser = tser.dt.tz_convert("UTC").dt.tz_localize(None)
                truncated_tables[tname] = df[tser < ts].copy()
            else:
                truncated_tables[tname] = df
        after_trunc = builder(sub, truncated_tables)
        trunc_diff = G.compare_feature_frames(baseline, after_trunc, rtol=rtol, atol=atol)

        changed = sorted(set(inject_diff) | set(trunc_diff))
        all_changed.update(changed)
        details.append({
            "cutoff": str(ts),
            "n_examples": int(len(sub)),
            "planted_rows": int(planted),
            "inject_changed": inject_diff,
            "truncate_changed": trunc_diff,
            "passed": len(changed) == 0,
        })

    result = LeakageCheckResult(
        passed=len(all_changed) == 0,
        cutoffs_checked=[str(c) for c in chosen],
        planted_rows=total_planted,
        changed_columns=sorted(all_changed),
        details=details,
    )
    if raise_on_fail and not result.passed:
        raise LeakageError(
            f"Temporal leakage detected in columns {result.changed_columns} "
            f"across cutoffs {result.cutoffs_checked}"
        )
    return result


def make_builder(
    spec: TaskSpec,
    snippets,
    kept: list[str],
    *,
    open_world_fn=open_world,
    max_workers: int = 1,
) -> Callable[[Snapshot, pd.DataFrame], pd.DataFrame]:
    def build(snap: Snapshot, examples: pd.DataFrame) -> pd.DataFrame:
        frame = evaluate_snippets(
            snap,
            spec,
            examples,
            snippets,
            open_world_fn=open_world_fn,
            max_workers=max_workers,
        )
        return frame[["row_id", *kept]]

    return build


def run_agent_gates(
    make_snapshot: Callable[[], Snapshot],
    spec: TaskSpec,
    examples: pd.DataFrame,
    snippets,
    kept: list[str],
    *,
    features: pd.DataFrame | None = None,
    dfs_frame: pd.DataFrame | None = None,
    dfs_columns: Iterable[str] | None = None,
    dropped_dfs_columns: Iterable[str] = (),
    open_world_fn=open_world,
    gate_sample: int = 300,
    n_entities: int = 50,
    single_feature_threshold: float = 0.97,
    shuffled_tol: float | None = None,
    max_workers: int = 1,
    build: Callable[[Snapshot, pd.DataFrame], pd.DataFrame] | None = None,
) -> list[dict]:
    """Run blocking leakage gates against kept agent columns (fail closed).

    Notes
    -----
    - ``dfs_frame``, ``dfs_columns``, and ``dropped_dfs_columns`` are retained
      for caller backward compatibility (e.g. ``sql_agent/runner.py``) and are
      ignored now that the model-based gates have been removed.
    - ``shuffled_tol`` is deprecated and ignored in ``v0.1.1`` (retained so
      existing callers passing ``shuffled_tol=...`` do not break).
    - ``gate_list_metadata`` currently raises ``NotImplementedError`` for
      ranking tasks (deferred to a follow-up).
    """
    del dfs_frame, dfs_columns, dropped_dfs_columns, shuffled_tol
    report: list[dict] = []
    gate_kind = "regression" if spec.kind in ("count", "regression") else "binary"
    has_agent_sql = bool(kept and snippets)

    if has_agent_sql:
        if build is None:
            build = make_builder(spec, snippets, kept, open_world_fn=open_world_fn, max_workers=max_workers)
        cutoffs = list(dict.fromkeys([*spec.cutoffs["train"][:1], *spec.cutoffs["train"][-1:], *spec.cutoffs["validation"][:1]]))
        try:
            report.append(G.gate_future_rows(make_snapshot, spec, examples, build, cutoffs=cutoffs, n_entities=n_entities))
        except Exception as err:
            report.append({"gate": "future-rows", "status": "fail", "error": str(err)[:300]})

        sample = examples[examples["split"].isin(["train", "validation"])].groupby("cutoff", group_keys=False).head(gate_sample)

        def once() -> pd.DataFrame:
            return build(make_snapshot(), sample)

        try:
            report.append(G.gate_determinism(once))
        except Exception as err:
            report.append({"gate": "determinism", "status": "fail", "error": str(err)[:300]})
    else:
        report.append({"gate": "future-rows", "status": "skip", "reason": "no new agent SQL columns"})
        report.append({"gate": "determinism", "status": "skip", "reason": "no new agent SQL columns"})

    merged: pd.DataFrame | None = None
    if "label" in examples.columns and features is not None and kept:
        ex_extra = [
            c for c in dict.fromkeys([
                "row_id", "split", "cutoff", "seed_time", "label", spec.entity_key,
                *([spec.example_key] if spec.example_key else []),
                *spec.carry, *spec.meta, *spec.label_extra,
            ])
            if c in examples.columns and (c == "row_id" or c not in kept)
        ]
        merged = features[["row_id", *kept]].merge(examples[ex_extra], on="row_id", how="inner")

    if not kept:
        report.append({"gate": "single-feature", "status": "skip", "reason": "no new agent SQL columns"})
    elif merged is None:
        report.append({"gate": "single-feature", "status": "skip", "reason": "no labelled features provided"})
    else:
        tr = merged[merged["split"] == "train"].dropna(subset=["label"])
        if tr.empty:
            report.append({"gate": "single-feature", "status": "skip", "reason": "no labelled training rows"})
        else:
            try:
                report.append(G.gate_single_feature(tr, kept, gate_kind, threshold=single_feature_threshold))
            except Exception as err:
                report.append({"gate": "single-feature", "status": "fail", "error": str(err)[:300]})

    try:
        report.append(G.gate_list_metadata(spec, frame=merged if spec.kind == "ranking" else None))
    except Exception as err:
        report.append({"gate": "list-metadata", "status": "fail", "error": str(err)[:300]})

    return report


blocking = G.blocking
