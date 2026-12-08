# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""First-class public temporal leakage verifier and 6-gate verification suite.

Provides two entry points:
- :func:`verify_no_future_leakage`: standalone future-event leakage canary usable with ANY
  feature builder (Hardened DFS, SQL agent recipes, or custom user feature code). Injects
  extreme synthetic events at ``cutoff``, ``cutoff + 1s``, ``cutoff + 1d``, and ``cutoff + 15d``
  (plus tests hard truncation ``event_time < cutoff``) and asserts outputs agree within ``1e-9``.
- :func:`run_agent_gates`: full 6-gate blocking verification suite (``future-rows``, ``determinism``,
  ``shuffled-label``, ``shifted-window``, ``single-feature``, ``list-metadata``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import pandas as pd

from .sql_agent import gates as G
from .sql_agent.features import evaluate_snippets
from .world import Snapshot, TaskSpec, infer_snapshot_spec, open_world

SIX_BLOCKING_GATES = (
    "future-rows",
    "determinism",
    "shuffled-label",
    "shifted-window",
    "single-feature",
    "list-metadata",
)
SHIFTED_MIN_COVERAGE = 0.95


class LeakageError(AssertionError):
    """Raised when a feature builder fails temporal leakage verification."""


class ShiftedLabelsUnavailable(ValueError):
    """Raised when shifted-window labels cannot be constructed from available cutoffs."""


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


def shifted_labels(examples: pd.DataFrame, entity_key: str) -> pd.DataFrame:
    use = examples[examples["split"].isin(["train", "validation"])].dropna(subset=["label"])
    stamps = sorted(pd.to_datetime(use["seed_time"]).unique())
    following = {pd.Timestamp(a): pd.Timestamp(b) for a, b in zip(stamps, stamps[1:])}
    nxt = use[["row_id", entity_key, "seed_time"]].copy()
    nxt["__next"] = pd.to_datetime(nxt["seed_time"]).map(following)
    later = use[[entity_key, "seed_time", "label"]].rename(columns={"seed_time": "__next"})
    later["__next"] = pd.to_datetime(later["__next"])
    later = later.drop_duplicates([entity_key, "__next"])
    eligible = nxt.dropna(subset=["__next"])
    out = eligible.merge(later, on=[entity_key, "__next"], how="inner")
    if out.empty:
        raise ShiftedLabelsUnavailable("no train/validation rows available for shifted-window gate")
    coverage = len(out) / max(1, len(eligible))
    if coverage < SHIFTED_MIN_COVERAGE:
        raise ShiftedLabelsUnavailable(
            f"entity has a label at next cutoff for only {coverage:.1%} of rows"
        )
    return out[["row_id", "label"]]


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
    shuffled_tol: float = 0.05,
    max_workers: int = 1,
    build: Callable[[Snapshot, pd.DataFrame], pd.DataFrame] | None = None,
) -> list[dict]:
    """Run all 6 blocking leakage gates against kept agent columns and refined DFS table (fail closed)."""
    report: list[dict] = []
    gate_kind = "regression" if spec.kind in ("count", "regression") else "binary"
    dropped_set = {str(c) for c in (dropped_dfs_columns or ()) if str(c).strip()}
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
    model_gate_cols: list[str] = list(kept)
    if "label" in examples.columns and (features is not None or dfs_frame is not None):
        ex_extra = [
            c for c in dict.fromkeys([
                "row_id", "split", "cutoff", "seed_time", "label", spec.entity_key,
                *([spec.example_key] if spec.example_key else []),
                *spec.carry, *spec.meta, *spec.label_extra,
            ])
            if c in examples.columns and (c == "row_id" or c not in kept)
        ]
        if features is not None and kept:
            merged = features[["row_id", *kept]].merge(examples[ex_extra], on="row_id", how="inner")
        else:
            merged = examples[ex_extra].copy()

        if dfs_frame is not None and "row_id" in dfs_frame.columns:
            cand_dfs = list(dfs_columns) if dfs_columns is not None else [
                c for c in dfs_frame.columns if c not in set(merged.columns)
            ]
            prot_carry = set(spec.carry)
            add_dfs = [
                c for c in cand_dfs
                if c in dfs_frame.columns and (c not in dropped_set or c in prot_carry) and c not in set(merged.columns)
            ]
            carry_in_dfs = [c for c in cand_dfs if c in prot_carry and c in merged.columns]
            if add_dfs:
                merged = merged.merge(dfs_frame[["row_id", *add_dfs]], on="row_id", how="left")
            model_gate_cols = list(dict.fromkeys([*carry_in_dfs, *add_dfs, *kept]))

        if not model_gate_cols:
            merged = None

    if merged is None:
        report.append({"gate": "shuffled-label", "status": "skip", "reason": "no labelled features provided"})
    else:
        tr = merged[merged["split"] == "train"].dropna(subset=["label"])
        va = merged[merged["split"] == "validation"].dropna(subset=["label"])
        if tr.empty or va.empty:
            report.append({"gate": "shuffled-label", "status": "skip", "reason": "needs train and validation labels"})
        elif gate_kind == "binary" and (tr["label"].nunique() < 2 or va["label"].nunique() < 2):
            report.append({"gate": "shuffled-label", "status": "skip", "reason": "single class in train or validation"})
        else:
            try:
                report.append(G.gate_shuffled_label(tr, va, model_gate_cols, gate_kind, tol=shuffled_tol))
            except Exception as err:
                report.append({"gate": "shuffled-label", "status": "fail", "error": str(err)[:300]})

    skip_reason = (spec.raw.get("gate_skips") or {}).get("shifted-window")
    if skip_reason:
        report.append({"gate": "shifted-window", "status": "skip", "reason": str(skip_reason)})
    elif merged is None:
        report.append({"gate": "shifted-window", "status": "skip", "reason": "no labelled features provided"})
    else:
        tr = merged[merged["split"] == "train"].dropna(subset=["label"])
        va = merged[merged["split"] == "validation"].dropna(subset=["label"])
        if tr.empty or va.empty:
            report.append({"gate": "shifted-window", "status": "skip", "reason": "needs train and validation labels"})
        else:
            try:
                shifted = shifted_labels(examples, spec.entity_key)
                fs = merged.drop(columns="label").merge(shifted, on="row_id", how="inner")
                trs = fs[fs["split"] == "train"].dropna(subset=["label"])
                vas = fs[fs["split"] == "validation"].dropna(subset=["label"])
                if vas.empty and not trs.empty:
                    st = pd.to_datetime(trs["seed_time"])
                    last = st.max()
                    vas, trs = trs[st == last], trs[st < last]
                    lab = merged.dropna(subset=["label"])
                    mt = pd.to_datetime(lab["seed_time"])
                    tr, va = lab[mt < last], lab[mt == last]
                override = (spec.raw.get("gates") or {}).get("shifted-window") or {}
                report.append(
                    G.gate_shifted_window(
                        tr,
                        va,
                        trs,
                        vas,
                        model_gate_cols,
                        gate_kind,
                        tol=float(override.get("tolerance", G.SHIFTED_TOLERANCE)),
                        reason=override.get("reason"),
                    )
                )
            except ShiftedLabelsUnavailable as err:
                report.append({"gate": "shifted-window", "status": "skip", "reason": str(err)[:300]})
            except Exception as err:
                report.append({"gate": "shifted-window", "status": "fail", "error": str(err)[:300]})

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
