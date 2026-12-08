# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Strictly label-free, train-only feature cleaner for tabular models.

Performs zero supervised feature selection and never inspects target labels or fits any
supervised estimator:
1. Drops nested/non-scalar columns.
2. Drops sparse text-embedding columns below ``min_text_coverage`` (default ``0.20``).
3. Drops all-NaN and constant (``nunique <= 1``) columns.
4. Drops exact-duplicate columns (and optional high-collinearity ``|r| >= corr_threshold``
   redundant numeric copies when requested).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from .world import is_nested_column


@dataclass(frozen=True)
class LabelFreeFilterStats:
    """Audit summary of strictly label-free column cleanup on ``train_table``."""

    n_input: int
    n_kept: int
    dropped_nested: int
    dropped_sparse_text: int
    dropped_low_coverage: int
    dropped_constant: int
    dropped_exact_duplicate: int
    dropped_collinear: int


def _exact_column_digest(s: pd.Series) -> bytes:
    """Compute a deterministic content digest for exact-duplicate detection on ``train_table``."""
    h = hashlib.blake2b(digest_size=16)
    if is_numeric_dtype(s) or is_bool_dtype(s):
        arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
        is_nan = np.isnan(arr)
        # Normalize -0.0 to +0.0 and NaNs to canonical bit pattern so exact duplicates match reliably
        clean = np.where(is_nan, 0.0, np.where(arr == 0.0, 0.0, arr))
        h.update(b"num:")
        h.update(is_nan.tobytes())
        h.update(clean.tobytes())
    else:
        arr_obj = pd.util.hash_pandas_object(s.astype("string"), index=False).to_numpy(dtype=np.uint64)
        h.update(b"cat:")
        h.update(arr_obj.tobytes())
    return h.digest()


def _drop_collinear_numeric(
    sub: pd.DataFrame,
    cols: list[str],
    *,
    corr_threshold: float,
) -> tuple[list[str], int]:
    """Greedily drop numeric columns with ``|r| >= corr_threshold`` in original column order."""
    num_cols = [c for c in cols if is_numeric_dtype(sub[c]) or is_bool_dtype(sub[c])]
    if len(num_cols) <= 1:
        return cols, 0

    X = sub[num_cols].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    X[~np.isfinite(X)] = np.nan
    with np.errstate(invalid="ignore"):
        col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    nan_rows, nan_cols = np.where(np.isnan(X))
    if len(nan_rows) > 0:
        X[nan_rows, nan_cols] = col_means[nan_cols]

    X = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(X, axis=0)
    valid_idx = np.flatnonzero(norms > 1e-8)
    if len(valid_idx) <= 1:
        return cols, 0

    Xn = X[:, valid_idx] / norms[valid_idx]
    gram = np.abs(Xn.T @ Xn)
    dropped = np.zeros(len(valid_idx), dtype=bool)
    keep_num: set[str] = set()
    for i in range(len(valid_idx)):
        if dropped[i]:
            continue
        keep_num.add(num_cols[valid_idx[i]])
        dups = np.flatnonzero(gram[i, i + 1 :] >= float(corr_threshold)) + (i + 1)
        if len(dups) > 0:
            dropped[dups] = True

    other_cols = {c for c in cols if c not in set(num_cols)}
    kept = [c for c in cols if c in keep_num or c in other_cols]
    return kept, len(cols) - len(kept)


def filter_label_free_features(
    df_fit: pd.DataFrame,
    *,
    min_text_coverage: float = 0.20,
    min_coverage: float = 0.0,
    drop_exact_duplicates: bool = True,
    corr_threshold: float | None = None,
    fit_max_rows: int = 100_000,
    seed: int = 0,
) -> tuple[list[str], LabelFreeFilterStats]:
    """Return strictly label-free cleaned feature names computed ONLY from ``df_fit``.

    Never accepts or inspects target labels, validation data, or test data.
    """
    raw_cols = [c for c in df_fit.columns if c != "row_id"]
    if not raw_cols or len(df_fit) == 0:
        return [], LabelFreeFilterStats(
            n_input=len(raw_cols),
            n_kept=0,
            dropped_nested=0,
            dropped_sparse_text=0,
            dropped_low_coverage=0,
            dropped_constant=0,
            dropped_exact_duplicate=0,
            dropped_collinear=0,
        )

    if fit_max_rows > 0 and len(df_fit) > fit_max_rows:
        rng = np.random.default_rng(int(seed))
        sub_idx = np.sort(rng.choice(len(df_fit), size=int(fit_max_rows), replace=False))
        sub = df_fit.iloc[sub_idx]
    else:
        sub = df_fit

    dropped_nested = 0
    dropped_sparse_text = 0
    dropped_low_cov = 0
    dropped_const = 0
    dropped_dup = 0

    kept: list[str] = []
    seen_digests: set[bytes] = set()

    for col in raw_cols:
        s = sub[col]
        if is_nested_column(s):
            dropped_nested += 1
            continue
        cov = float(s.notna().mean())
        if min_text_coverage > 0.0 and col.startswith("txt__") and cov < min_text_coverage:
            dropped_sparse_text += 1
            continue
        if min_coverage > 0.0 and cov < min_coverage:
            dropped_low_cov += 1
            continue
        if cov == 0.0 or s.nunique(dropna=True) <= 1:
            dropped_const += 1
            continue
        if drop_exact_duplicates:
            dig = _exact_column_digest(s)
            if dig in seen_digests:
                dropped_dup += 1
                continue
            seen_digests.add(dig)
        kept.append(col)

    dropped_collinear = 0
    if corr_threshold is not None and 0.0 < float(corr_threshold) < 1.0 and len(kept) > 1:
        kept, dropped_collinear = _drop_collinear_numeric(
            sub,
            kept,
            corr_threshold=float(corr_threshold),
        )

    stats = LabelFreeFilterStats(
        n_input=len(raw_cols),
        n_kept=len(kept),
        dropped_nested=dropped_nested,
        dropped_sparse_text=dropped_sparse_text,
        dropped_low_coverage=dropped_low_cov,
        dropped_constant=dropped_const,
        dropped_exact_duplicate=dropped_dup,
        dropped_collinear=dropped_collinear,
    )
    return kept, stats


def label_free_stats_dict(stats: LabelFreeFilterStats) -> dict[str, Any]:
    """Serialize :class:`LabelFreeFilterStats` into a plain JSON-friendly dict."""
    return {
        "n_input": stats.n_input,
        "n_kept": stats.n_kept,
        "dropped_nested": stats.dropped_nested,
        "dropped_sparse_text": stats.dropped_sparse_text,
        "dropped_low_coverage": stats.dropped_low_coverage,
        "dropped_constant": stats.dropped_constant,
        "dropped_exact_duplicate": stats.dropped_exact_duplicate,
        "dropped_collinear": stats.dropped_collinear,
    }
