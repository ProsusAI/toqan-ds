# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Train-only inner-CV evaluator and Heuristic DFS feature index.

Strict isolation guarantees:
- ``InnerCVEvaluator`` accepts ONLY rows with ``split == "train"`` (refuses validation/test rows).
- Folds are strictly temporal (expanding-window over train cutoffs when >= 2 train cutoffs exist)
  or entity-grouped deterministic K-fold (when only 1 train cutoff exists).
- Evaluates incremental delta over ``(existing DFS features + already-committed agent features)``.
- Raw labels and row-level predictions never cross back to the LLM — only aggregate fold stats.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from ..world import TaskSpec

ID_AND_LABEL_COLS = frozenset({"row_id", "seed_time", "split", "cutoff", "label"})


def clip_counts(pred) -> np.ndarray:
    """Clip count predictions at 0."""
    return np.maximum(np.asarray(pred, dtype=np.float64), 0.0)


_WIN_RE = re.compile(r"_(\d+)d$")
_AGG_TOKENS = (
    "count", "sum", "mean", "avg", "std", "min", "max", "share", "mode",
    "nunique", "n_unique", "trend", "vel", "gap", "days_since", "last",
    "recency", "freq", "diversity", "life",
)


def _parse_dfs_name(name: str) -> tuple[str, str, int | None]:
    """Infer ``(source_table, family, window_days)`` from a DFS column name."""
    parts = name.split("__")
    table = parts[0] if len(parts) > 1 else "other"
    rest = "__".join(parts[1:]) if len(parts) > 1 else name
    m = _WIN_RE.search(rest)
    win = int(m.group(1)) if m else None
    family = "other"
    low = rest.lower()
    for tok in _AGG_TOKENS:
        if low.startswith(tok) or f"_{tok}" in low:
            family = tok
            break
    return table, family, win


class DFSFeatureIndex:
    """Compact summary and searchable manifest of existing DFS features + train-only diagnostics."""

    def __init__(
        self,
        columns: Iterable[str] = (),
        *,
        train_frame: pd.DataFrame | None = None,
        spec: TaskSpec | None = None,
        train_labels: pd.DataFrame | pd.Series | None = None,
        protected_columns: Iterable[str] = (),
        seed: int = 0,
    ):
        if train_frame is not None and "split" in train_frame.columns:
            bad = set(train_frame["split"].dropna().unique()) - {"train"}
            if bad:
                raise ValueError(
                    f"DFSFeatureIndex is strictly train-only; received forbidden split(s): {sorted(bad)}"
                )
        self.columns: tuple[str, ...] = tuple(dict.fromkeys(str(c) for c in columns))
        self._train_frame = train_frame
        self._spec = spec
        self._train_labels = train_labels
        self.protected_columns: frozenset[str] = frozenset(str(c) for c in (protected_columns or ()))
        self._seed = int(seed)
        self._raw_diagnostics_cache: dict[str, Any] | None = None
        self._entries: list[dict[str, Any]] = []
        for col in self.columns:
            tbl, fam, win = _parse_dfs_name(col)
            self._entries.append({
                "name": col,
                "type": "unknown",
                "source_table": tbl,
                "aggregation": fam,
                "window_days": win,
                "description": "",
            })

    def __len__(self) -> int:
        return len(self.columns)

    def prunable_columns(self) -> list[str]:
        return [c for c in self.columns if c not in self.protected_columns]

    def summary(self) -> dict[str, Any]:
        by_table: dict[str, int] = defaultdict(int)
        by_agg: dict[str, int] = defaultdict(int)
        windows: set[int] = set()
        for e in self._entries:
            by_table[str(e["source_table"])] += 1
            by_agg[str(e["aggregation"])] += 1
            if e["window_days"] is not None:
                windows.add(int(e["window_days"]))
        return {
            "total_dfs_features": len(self._entries),
            "by_source_table": dict(sorted(by_table.items())),
            "by_aggregation": dict(sorted(by_agg.items())),
            "windows_days": sorted(windows),
        }

    def _compute_raw_diagnostics(
        self,
        *,
        corr_threshold: float = 0.98,
        max_rows: int = 10_000,
        n_jobs: int = 4,
    ) -> dict[str, Any]:
        if self._raw_diagnostics_cache is not None:
            return self._raw_diagnostics_cache
        if self._train_frame is None or not self.columns:
            self._raw_diagnostics_cache = {}
            return self._raw_diagnostics_cache

        df = self._train_frame
        avail = [c for c in self.columns if c in df.columns]
        if not avail or len(df) == 0:
            self._raw_diagnostics_cache = {}
            return self._raw_diagnostics_cache

        prunable = [c for c in avail if c not in self.protected_columns]
        n_rows = len(df)
        if n_rows > max_rows:
            rng = np.random.default_rng(self._seed)
            sub_idx = np.sort(rng.choice(n_rows, size=max_rows, replace=False))
            sub = df.iloc[sub_idx]
        else:
            sub = df

        col_stats: dict[str, dict[str, Any]] = {}
        high_null: list[dict[str, Any]] = []
        const_cols: list[dict[str, Any]] = []
        num_cols: list[str] = []

        for c in prunable:
            s = sub[c]
            null_rate = float(s.isna().mean())
            nunique_non_null = int(s.nunique(dropna=True))
            nunique_all = int(s.nunique(dropna=False))
            near_const = nunique_all <= 1
            top_share = 1.0
            if not near_const:
                vc = s.value_counts(dropna=False)
                top_share = float(vc.iloc[0] / len(s)) if len(vc) else 1.0
                if top_share >= 0.995:
                    near_const = True
            col_stats[c] = {
                "null_rate": round(null_rate, 4),
                "train_distinct": nunique_non_null,
                "top_value_share": round(top_share, 4),
                "constant_or_near_constant": bool(near_const),
            }
            if null_rate >= 0.5:
                high_null.append({"name": c, "null_rate": round(null_rate, 4), "train_distinct": nunique_non_null})
            if near_const:
                const_cols.append({
                    "name": c,
                    "null_rate": round(null_rate, 4),
                    "top_value_share": round(top_share, 4),
                    "train_distinct": nunique_non_null,
                })
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and not near_const:
                num_cols.append(c)

        high_null.sort(key=lambda x: (-x["null_rate"], x["name"]))
        const_cols.sort(key=lambda x: (-x["top_value_share"], x["name"]))

        redundant_pairs: list[dict[str, Any]] = []
        if len(num_cols) >= 2 and len(sub) >= 10:
            mat = sub[num_cols].to_numpy(dtype=np.float64, copy=True)
            col_means = np.nanmean(mat, axis=0)
            col_means = np.where(np.isfinite(col_means), col_means, 0.0)
            nan_mask = ~np.isfinite(mat)
            if nan_mask.any():
                mat[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
            mat -= mat.mean(axis=0, keepdims=True)
            stds = mat.std(axis=0)
            valid_idx = np.flatnonzero(stds > 1e-12)
            if len(valid_idx) >= 2:
                V = np.nan_to_num(mat[:, valid_idx] / stds[valid_idx], nan=0.0, posinf=0.0, neginf=0.0)
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    corr = np.abs((V.T @ V) / float(len(V)))
                corr = np.where(np.isfinite(corr), corr, 0.0)
                iu, ju = np.triu_indices(len(valid_idx), k=1)
                hits = np.flatnonzero(corr[iu, ju] >= corr_threshold)
                if len(hits) > 0:
                    pairs = [
                        (float(corr[iu[h], ju[h]]), num_cols[valid_idx[iu[h]]], num_cols[valid_idx[ju[h]]])
                        for h in hits
                    ]
                    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
                    redundant_pairs = [
                        {"col_a": a, "col_b": b, "abs_corr": round(min(v, 1.0), 4)}
                        for v, a, b in pairs[:20]
                    ]

        gain_map: dict[str, float] = {}
        split_map: dict[str, int] = {}
        importance_metric: str | None = None
        y_series: pd.Series | None = None
        if self._train_labels is not None:
            if isinstance(self._train_labels, pd.DataFrame) and "row_id" in self._train_labels.columns and "label" in self._train_labels.columns:
                if "row_id" in sub.columns:
                    lbl = self._train_labels[["row_id", "label"]].drop_duplicates("row_id").set_index("row_id")["label"]
                    y_series = sub["row_id"].map(lbl)
            elif isinstance(self._train_labels, pd.Series):
                y_series = self._train_labels.reindex(sub.index)
        elif "label" in sub.columns:
            y_series = sub["label"]

        if y_series is not None and prunable:
            valid_y = y_series.notna().to_numpy()
            if int(valid_y.sum()) >= 20:
                try:
                    import lightgbm as lgb

                    sub_y_df = sub.loc[valid_y].reset_index(drop=True)
                    y_arr = y_series.loc[valid_y].to_numpy(dtype=float)
                    model_cols = list(avail)
                    fit_mask = np.ones(len(sub_y_df), dtype=bool)
                    X = _encode_matrix(sub_y_df, model_cols, fit_mask)
                    kind = self._spec.kind if self._spec is not None else "binary"
                    params = dict(
                        n_estimators=60,
                        learning_rate=0.08,
                        num_leaves=31,
                        min_child_samples=max(5, min(20, len(sub_y_df) // 10)),
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=self._seed,
                        n_jobs=1 if len(sub_y_df) < 5000 else n_jobs,
                        verbose=-1,
                    )
                    model = None
                    if kind in ("count", "regression"):
                        model = lgb.LGBMRegressor(objective="l1", **params)
                        model.fit(X, y_arr)
                        importance_metric = "lgbm_l1_gain"
                    elif len(np.unique((y_arr > 0).astype(int))) >= 2:
                        model = lgb.LGBMClassifier(**params)
                        model.fit(X, (y_arr > 0).astype(int))
                        importance_metric = "lgbm_binary_gain"
                    if model is not None:
                        gains = model.booster_.feature_importance(importance_type="gain")
                        splits = model.booster_.feature_importance(importance_type="split")
                        for c, g, sp in zip(model_cols, gains, splits):
                            gain_map[c] = float(g)
                            split_map[c] = int(sp)
                except Exception:
                    gain_map = {}
                    split_map = {}

        total_gain = sum(gain_map.get(c, 0.0) for c in prunable)
        for c in prunable:
            if c in gain_map:
                col_stats[c]["lgbm_gain"] = round(gain_map[c], 4)
                col_stats[c]["lgbm_gain_share"] = round(gain_map[c] / total_gain, 5) if total_gain > 0 else 0.0
                col_stats[c]["lgbm_splits"] = split_map.get(c, 0)

        self._raw_diagnostics_cache = {
            "n_train_rows_profiled": int(len(sub)),
            "prunable_columns": prunable,
            "col_stats": col_stats,
            "high_null_columns": high_null[:20],
            "constant_or_near_constant_columns": const_cols[:20],
            "redundant_high_corr_pairs": redundant_pairs,
            "importance_metric": importance_metric,
            "has_gain": bool(gain_map),
        }
        return self._raw_diagnostics_cache

    def diagnostics(
        self,
        *,
        dropped_columns: Iterable[str] = (),
        top_k: int = 15,
        bottom_k: int = 20,
    ) -> dict[str, Any]:
        raw = self._compute_raw_diagnostics()
        dropped_set = set(dropped_columns or ())
        if not raw:
            return {
                "available": False,
                "prunable_dfs_count": len(self.prunable_columns()),
                "active_dfs_count": len([c for c in self.prunable_columns() if c not in dropped_set]),
                "dropped_dfs_count": len(dropped_set),
                "protected_columns": sorted(self.protected_columns),
            }

        prunable: list[str] = raw["prunable_columns"]
        col_stats: dict[str, dict[str, Any]] = raw["col_stats"]
        out: dict[str, Any] = {
            "available": True,
            "n_train_rows_profiled": raw["n_train_rows_profiled"],
            "prunable_dfs_count": len(prunable),
            "active_dfs_count": len([c for c in prunable if c not in dropped_set]),
            "dropped_dfs_count": len(dropped_set),
            "protected_columns": sorted(self.protected_columns),
            "high_null_columns": [
                {**item, "dropped": item["name"] in dropped_set} for item in raw["high_null_columns"]
            ],
            "constant_or_near_constant_columns": [
                {**item, "dropped": item["name"] in dropped_set} for item in raw["constant_or_near_constant_columns"]
            ],
            "redundant_high_corr_pairs": [
                {
                    **pair,
                    "col_a_dropped": pair["col_a"] in dropped_set,
                    "col_b_dropped": pair["col_b"] in dropped_set,
                }
                for pair in raw["redundant_high_corr_pairs"]
            ],
        }
        if raw["has_gain"]:
            ranked = [
                {
                    "name": c,
                    "gain": col_stats[c].get("lgbm_gain", 0.0),
                    "gain_share": col_stats[c].get("lgbm_gain_share", 0.0),
                    "splits": col_stats[c].get("lgbm_splits", 0),
                    "null_rate": col_stats[c]["null_rate"],
                    "constant_or_near_constant": col_stats[c]["constant_or_near_constant"],
                    "dropped": c in dropped_set,
                }
                for c in prunable
            ]
            top_sorted = sorted(ranked, key=lambda r: (-r["gain"], -r["splits"], r["name"]))
            bottom_sorted = sorted(ranked, key=lambda r: (r["gain"], r["splits"], -r["null_rate"], r["name"]))
            out["importance_metric"] = raw["importance_metric"]
            out["zero_gain_count"] = sum(1 for r in ranked if r["gain"] <= 0.0)
            out["top_important"] = top_sorted[:top_k]
            out["bottom_low_gain"] = bottom_sorted[:bottom_k]
        return out

    def inspect(
        self,
        *,
        table: str | None = None,
        pattern: str | None = None,
        limit: int = 50,
        include_diagnostics: bool = True,
        dropped_columns: Iterable[str] = (),
    ) -> dict[str, Any]:
        dropped_set = set(dropped_columns or ())
        matches = self._entries
        if table:
            t_low = table.lower()
            matches = [e for e in matches if str(e["source_table"]).lower() == t_low]
        if pattern:
            rx = re.compile(pattern, re.IGNORECASE)
            matches = [
                e for e in matches
                if rx.search(e["name"]) or rx.search(str(e["description"])) or rx.search(str(e["aggregation"]))
            ]
        cap = max(1, min(int(limit), 200))
        raw_diag = self._compute_raw_diagnostics() if include_diagnostics else {}
        col_stats = raw_diag.get("col_stats") or {}

        enriched: list[dict[str, Any]] = []
        for e in matches[:cap]:
            item = dict(e)
            cname = item["name"]
            item["dropped"] = cname in dropped_set
            if cname in self.protected_columns:
                item["protected"] = True
            if cname in col_stats:
                item["null_rate"] = col_stats[cname]["null_rate"]
                item["constant_or_near_constant"] = col_stats[cname]["constant_or_near_constant"]
                if "lgbm_gain" in col_stats[cname]:
                    item["lgbm_gain"] = col_stats[cname]["lgbm_gain"]
            enriched.append(item)

        out: dict[str, Any] = {
            **self.summary(),
            "matched_count": len(matches),
            "returned_count": len(enriched),
            "dropped_dfs_columns": sorted(dropped_set),
            "active_dfs_count": len([c for c in self.columns if c not in dropped_set]),
            "features": enriched,
        }
        if include_diagnostics and self._train_frame is not None:
            out["diagnostics"] = self.diagnostics(dropped_columns=dropped_set)
        return out

    def check_redundancy(
        self,
        candidate_frame: pd.DataFrame,
        *,
        corr_threshold: float = 0.98,
    ) -> dict[str, dict[str, Any]]:
        flags: dict[str, dict[str, Any]] = {}
        existing_set = set(self.columns)
        cand_cols = [c for c in candidate_frame.columns if c != "row_id"]
        for c in cand_cols:
            if c in existing_set:
                flags[c] = {"reason": "exact_name_match", "matched_dfs_column": c}

        if self._train_frame is None or not self.columns or "row_id" not in self._train_frame.columns:
            return flags

        dfs_num = [
            c for c in self.columns
            if c in self._train_frame.columns and pd.api.types.is_numeric_dtype(self._train_frame[c])
        ]
        if not dfs_num:
            return flags

        check_cols = [c for c in cand_cols if c not in flags]
        if not check_cols:
            return flags

        merged = self._train_frame[["row_id", *dfs_num]].merge(
            candidate_frame[["row_id", *check_cols]],
            on="row_id",
            how="inner",
        )
        if len(merged) < 10:
            return flags

        dfs_mat = merged[dfs_num].astype("float64")
        dfs_std = dfs_mat.std(ddof=0)
        valid_dfs = [c for c in dfs_num if pd.notna(dfs_std[c]) and dfs_std[c] > 0]
        if not valid_dfs:
            return flags
        D = dfs_mat[valid_dfs]

        for c in check_cols:
            if not pd.api.types.is_numeric_dtype(merged[c]):
                continue
            s = merged[c].astype("float64")
            if s.std(ddof=0) <= 0 or s.notna().sum() < 10:
                continue
            corrs = D.corrwith(s).abs().dropna()
            if len(corrs) == 0:
                continue
            best_col = str(corrs.idxmax())
            best_val = float(corrs.loc[best_col])
            if best_val >= corr_threshold:
                flags[c] = {
                    "reason": "high_correlation_with_dfs",
                    "matched_dfs_column": best_col,
                    "abs_corr": round(best_val, 4),
                }
        return flags


@dataclass(frozen=True)
class CVDeltaResult:
    metric: str
    higher_is_better: bool
    baseline_score: float
    candidate_score: float
    delta: float
    improvement: float
    improved: bool
    n_folds: int
    split_strategy: str
    fold_baseline_scores: tuple[float, ...]
    fold_candidate_scores: tuple[float, ...]
    baseline_n_features: int
    candidate_columns: tuple[str, ...]
    n_train_rows: int
    decision_hint: str
    original_dfs_score: float | None = None
    delta_vs_original_dfs: float | None = None
    improvement_vs_original_dfs: float | None = None
    improved_vs_original_dfs: bool | None = None
    dropped_dfs_columns: tuple[str, ...] = ()
    active_dfs_n_features: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "metric": self.metric,
            "higher_is_better": self.higher_is_better,
            "baseline_score": round(self.baseline_score, 6),
            "candidate_score": round(self.candidate_score, 6),
            "delta": round(self.delta, 6),
            "improvement": round(self.improvement, 6),
            "improved": self.improved,
            "n_folds": self.n_folds,
            "split_strategy": self.split_strategy,
            "fold_baseline_scores": [round(s, 6) for s in self.fold_baseline_scores],
            "fold_candidate_scores": [round(s, 6) for s in self.fold_candidate_scores],
            "baseline_n_features": self.baseline_n_features,
            "candidate_columns": list(self.candidate_columns),
            "n_train_rows": self.n_train_rows,
            "decision_hint": self.decision_hint,
        }
        if self.original_dfs_score is not None:
            out["original_dfs_score"] = round(self.original_dfs_score, 6)
        if self.delta_vs_original_dfs is not None:
            out["delta_vs_original_dfs"] = round(self.delta_vs_original_dfs, 6)
        if self.improvement_vs_original_dfs is not None:
            out["improvement_vs_original_dfs"] = round(self.improvement_vs_original_dfs, 6)
        if self.improved_vs_original_dfs is not None:
            out["improved_vs_original_dfs"] = self.improved_vs_original_dfs
        out["dropped_dfs_columns"] = list(self.dropped_dfs_columns)
        if self.active_dfs_n_features is not None:
            out["active_dfs_n_features"] = self.active_dfs_n_features
        return out


def _encode_matrix(df: pd.DataFrame, columns: list[str], fit_mask: np.ndarray) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame({"__bias__": np.zeros(len(df), dtype=np.float32)}, index=df.index)
    X = pd.DataFrame(index=df.index)
    for c in columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            X[c] = s.astype(np.float32)
        else:
            cats = pd.Index(sorted(s.iloc[fit_mask].dropna().astype(str).unique()))
            codes = pd.Categorical(s.astype("string"), categories=cats).codes.astype(np.float32)
            codes[codes < 0] = np.nan
            X[c] = codes
    return X


def _build_folds(
    train_df: pd.DataFrame,
    spec: TaskSpec,
    *,
    n_folds: int = 3,
    strategy: str = "auto",
    seed: int = 0,
) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]]:
    cutoffs = sorted(pd.to_datetime(train_df["seed_time"]).unique())
    use_temporal = (strategy == "temporal") or (strategy == "auto" and len(cutoffs) >= 2)
    if use_temporal and len(cutoffs) >= 2:
        k = min(max(1, int(n_folds)), len(cutoffs) - 1)
        eval_cutoffs = cutoffs[-k:]
        st = pd.to_datetime(train_df["seed_time"]).to_numpy()
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for c in eval_cutoffs:
            tr_idx = np.flatnonzero(st < c)
            va_idx = np.flatnonzero(st == c)
            if len(tr_idx) > 0 and len(va_idx) > 0:
                folds.append((tr_idx, va_idx))
        if folds:
            return "temporal", folds

    group_col = spec.entity_key if spec.entity_key in train_df.columns else "row_id"
    keys = train_df[group_col].astype(str)
    uniq = sorted(keys.unique())
    k = min(max(2, int(n_folds)), len(uniq))
    if k < 2:
        raise ValueError(f"cannot build inner CV folds: only {len(uniq)} distinct {group_col!r} value(s) in train")
    bucket_of = {
        u: int(hashlib.sha256(f"inner-cv|{seed}|{u}".encode()).hexdigest()[:8], 16) % k
        for u in uniq
    }
    buckets = keys.map(bucket_of).to_numpy()
    folds = []
    for b in range(k):
        va_idx = np.flatnonzero(buckets == b)
        tr_idx = np.flatnonzero(buckets != b)
        if len(tr_idx) > 0 and len(va_idx) > 0:
            folds.append((tr_idx, va_idx))
    return f"grouped:{group_col}", folds


def _subsample_deterministic(idx: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    if len(idx) <= max_rows:
        return idx
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=max_rows, replace=False))


class InnerCVEvaluator:
    """Fast, strictly train-only LightGBM probe computing incremental CV deltas."""

    def __init__(
        self,
        spec: TaskSpec,
        train_examples: pd.DataFrame,
        *,
        base_features: pd.DataFrame | None = None,
        base_columns: Iterable[str] | None = None,
        protected_columns: Iterable[str] = (),
        n_folds: int = 3,
        split_strategy: str = "auto",
        min_delta: float = 0.0,
        max_train_rows: int = 20_000,
        seed: int = 0,
        n_estimators: int = 80,
        n_jobs: int = 4,
    ):
        if "split" in train_examples.columns:
            bad_splits = set(train_examples["split"].dropna().unique()) - {"train"}
            if bad_splits:
                raise ValueError(
                    f"InnerCVEvaluator is strictly train-only; received forbidden split(s): {sorted(bad_splits)}"
                )
        if "label" not in train_examples.columns:
            raise ValueError("InnerCVEvaluator requires training labels in `train_examples`")

        df = train_examples.dropna(subset=["label"]).sort_values("row_id", kind="mergesort").reset_index(drop=True)
        if df.empty:
            raise ValueError("InnerCVEvaluator has no labelled training rows")

        self.spec = spec
        self.min_delta = float(min_delta)
        self.max_train_rows = int(max_train_rows)
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.n_jobs = int(n_jobs)
        self.train_row_ids: frozenset = frozenset(df["row_id"].tolist())

        meta_exclude = (
            ID_AND_LABEL_COLS
            | {spec.entity_key}
            | ({spec.example_key} if spec.example_key else set())
            | set(spec.meta)
            | set(spec.label_extra)
        )

        if base_features is not None:
            new_cols = [c for c in base_features.columns if c != "row_id" and c not in df.columns]
            if new_cols:
                df = df.merge(base_features[["row_id", *new_cols]], on="row_id", how="left", validate="one_to_one")

        if base_columns is not None:
            resolved_base = [c for c in base_columns if c in df.columns and c not in meta_exclude]
        else:
            resolved_base = [c for c in df.columns if c not in meta_exclude]

        self.train_df = df
        self.base_columns: list[str] = list(dict.fromkeys(resolved_base))
        self.original_base_columns: tuple[str, ...] = tuple(self.base_columns)
        prot = set(str(c) for c in (protected_columns or ()))
        prot.update(spec.carry)
        prot.update(spec.meta)
        self.protected_columns: frozenset[str] = frozenset(prot)
        self.split_strategy, self.folds = _build_folds(
            self.train_df, spec, n_folds=n_folds, strategy=split_strategy, seed=seed
        )
        self._score_cache: dict[tuple[str, ...], tuple[float, tuple[float, ...]]] = {}

    @property
    def metric_info(self) -> tuple[str, bool]:
        if self.spec.kind == "binary":
            return "auroc", True
        if self.spec.kind in ("count", "regression"):
            return "mae", False
        raise ValueError(f"unsupported task kind: {self.spec.kind}")

    def _score_columns(self, df: pd.DataFrame, columns: list[str]) -> tuple[float, tuple[float, ...]]:
        from sklearn.metrics import mean_absolute_error, roc_auc_score

        try:
            import lightgbm as lgb
        except ImportError:
            lgb = None

        kind = self.spec.kind
        y = df["label"].to_numpy(dtype=float)
        fold_scores: list[float] = []

        for fold_i, (tr_idx, va_idx) in enumerate(self.folds):
            tr_use = _subsample_deterministic(tr_idx, self.max_train_rows, self.seed + fold_i)
            X = _encode_matrix(df, columns, tr_use)
            X_tr, y_tr = X.iloc[tr_use], y[tr_use]
            X_va, y_va = X.iloc[va_idx], y[va_idx]

            if lgb is not None:
                params = dict(
                    n_estimators=self.n_estimators,
                    learning_rate=0.08,
                    num_leaves=31,
                    min_child_samples=max(5, min(20, len(tr_use) // 10)),
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=self.seed + fold_i,
                    n_jobs=1 if len(tr_use) < 5000 else self.n_jobs,
                    verbose=-1,
                )
                if kind == "binary":
                    if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
                        continue
                    model = lgb.LGBMClassifier(**params)
                    model.fit(X_tr, (y_tr > 0).astype(int))
                    pred = model.predict_proba(X_va)[:, 1]
                    fold_scores.append(float(roc_auc_score((y_va > 0).astype(int), pred)))
                elif kind in ("count", "regression"):
                    model = lgb.LGBMRegressor(objective="l1", **params)
                    model.fit(X_tr, y_tr)
                    pred = model.predict(X_va)
                    if kind == "count":
                        pred = clip_counts(pred)
                    fold_scores.append(float(mean_absolute_error(y_va, pred)))
            else:
                from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

                if kind == "binary":
                    if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
                        continue
                    model = HistGradientBoostingClassifier(max_iter=self.n_estimators, random_state=self.seed + fold_i)
                    model.fit(X_tr, (y_tr > 0).astype(int))
                    pred = model.predict_proba(X_va)[:, 1]
                    fold_scores.append(float(roc_auc_score((y_va > 0).astype(int), pred)))
                else:
                    model = HistGradientBoostingRegressor(
                        loss="absolute_error", max_iter=self.n_estimators, random_state=self.seed + fold_i
                    )
                    model.fit(X_tr, y_tr)
                    pred = model.predict(X_va)
                    if kind == "count":
                        pred = clip_counts(pred)
                    fold_scores.append(float(mean_absolute_error(y_va, pred)))

        if not fold_scores:
            raise ValueError(f"no valid inner-CV fold could be scored for task kind {kind!r}")
        return float(np.mean(fold_scores)), tuple(fold_scores)

    def _score_base_subset(self, cols: list[str]) -> tuple[float, tuple[float, ...]]:
        key = tuple(cols)
        if key in self._score_cache:
            return self._score_cache[key]
        res = self._score_columns(self.train_df, cols)
        self._score_cache[key] = res
        return res

    def original_dfs_score(self) -> tuple[float, tuple[float, ...]]:
        return self._score_base_subset(list(self.original_base_columns))

    def _active_base_columns(self, dropped_dfs_columns: Iterable[str]) -> list[str]:
        drop_set = {str(c) for c in (dropped_dfs_columns or ()) if str(c) not in self.protected_columns}
        return [c for c in self.original_base_columns if c not in drop_set]

    def evaluate_delta(
        self,
        candidate_frame: pd.DataFrame | None = None,
        *,
        committed_frame: pd.DataFrame | None = None,
        committed_columns: Iterable[str] = (),
        dropped_dfs_columns: Iterable[str] = (),
        candidate_dropped_dfs_columns: Iterable[str] | None = None,
    ) -> CVDeltaResult:
        cand_cols: list[str] = []
        if candidate_frame is not None:
            cand_cols = [c for c in candidate_frame.columns if c != "row_id"]
            if not cand_cols:
                raise ValueError("candidate_frame contains no feature columns")
            if not self.train_row_ids.issubset(set(candidate_frame["row_id"])):
                raise ValueError("candidate_frame does not cover all training rows")

        cur_drop_set = {str(c) for c in (dropped_dfs_columns or ()) if str(c) not in self.protected_columns}
        cand_drop_set = (
            {str(c) for c in candidate_dropped_dfs_columns if str(c) not in self.protected_columns}
            if candidate_dropped_dfs_columns is not None
            else set(cur_drop_set)
        )

        orig_mean, orig_folds = self.original_dfs_score()

        work = self.train_df.copy()
        comm_added: list[str] = []
        if committed_frame is not None:
            comm_cols = [
                c
                for c in (list(committed_columns) or [col for col in committed_frame.columns if col != "row_id"])
                if c != "row_id"
            ]
            add_comm = [c for c in comm_cols if c in committed_frame.columns]
            if add_comm:
                drop_dup = [c for c in add_comm if c in work.columns]
                if drop_dup:
                    work = work.drop(columns=drop_dup)
                work = work.merge(committed_frame[["row_id", *add_comm]], on="row_id", how="left", validate="one_to_one")
                comm_added = add_comm

        cur_dfs_cols = self._active_base_columns(cur_drop_set)
        cand_dfs_cols = self._active_base_columns(cand_drop_set)
        cur_all_cols = list(dict.fromkeys([*cur_dfs_cols, *comm_added]))
        cand_base_cols = list(dict.fromkeys([*cand_dfs_cols, *comm_added]))

        state_only_vs_orig = (candidate_frame is None) and (cand_drop_set == cur_drop_set)
        if state_only_vs_orig:
            base_mean, base_folds = orig_mean, orig_folds
            baseline_n_features = len(self.original_base_columns)
        else:
            if not comm_added:
                base_mean, base_folds = self._score_base_subset(cur_all_cols)
            else:
                base_mean, base_folds = self._score_columns(work, cur_all_cols)
            baseline_n_features = len(cur_all_cols)

        if candidate_frame is not None:
            overlap = [c for c in cand_cols if c in work.columns]
            work_cand = work.drop(columns=overlap) if overlap else work
            work_cand = work_cand.merge(
                candidate_frame[["row_id", *cand_cols]], on="row_id", how="left", validate="one_to_one"
            )
            cand_all_cols = list(dict.fromkeys([*cand_base_cols, *cand_cols]))
            if not cand_all_cols:
                raise ValueError("candidate feature set is empty")
            cand_mean, cand_folds = self._score_columns(work_cand, cand_all_cols)
        else:
            cand_all_cols = cand_base_cols
            if not cand_all_cols:
                raise ValueError("candidate feature set is empty after dropping DFS columns")
            if not comm_added:
                cand_mean, cand_folds = self._score_base_subset(cand_all_cols)
            else:
                cand_mean, cand_folds = self._score_columns(work, cand_all_cols)

        metric_name, higher_is_better = self.metric_info
        delta = cand_mean - base_mean
        improvement = delta if higher_is_better else (base_mean - cand_mean)
        improved = bool(improvement > self.min_delta)

        delta_vs_orig = cand_mean - orig_mean
        imp_vs_orig = delta_vs_orig if higher_is_better else (orig_mean - cand_mean)
        improved_vs_orig = bool(imp_vs_orig > self.min_delta)

        hint = (
            f"KEEP candidate ({metric_name} improved by +{improvement:.5f}; vs original DFS: {imp_vs_orig:+.5f})"
            if improved
            else f"REJECT/REVISE candidate ({metric_name} improvement {improvement:+.5f} <= min_delta {self.min_delta:.5f}; vs original DFS: {imp_vs_orig:+.5f})"
        )
        return CVDeltaResult(
            metric=metric_name,
            higher_is_better=higher_is_better,
            baseline_score=base_mean,
            candidate_score=cand_mean,
            delta=delta,
            improvement=improvement,
            improved=improved,
            n_folds=len(cand_folds),
            split_strategy=self.split_strategy,
            fold_baseline_scores=base_folds,
            fold_candidate_scores=cand_folds,
            baseline_n_features=baseline_n_features,
            candidate_columns=tuple(cand_cols),
            n_train_rows=len(self.train_df),
            decision_hint=hint,
            original_dfs_score=orig_mean,
            delta_vs_original_dfs=delta_vs_orig,
            improvement_vs_original_dfs=imp_vs_orig,
            improved_vs_original_dfs=improved_vs_orig,
            dropped_dfs_columns=tuple(sorted(cand_drop_set)),
            active_dfs_n_features=len(cand_dfs_cols),
        )
