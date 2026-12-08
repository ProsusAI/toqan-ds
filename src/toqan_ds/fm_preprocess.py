# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Train-only robust numeric/categorical preprocessor for in-context tabular foundation models.

Standalone (zero DuckDB dependency) so GPU scoring environments can import it directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

FM_CLIP_LOWER_Q = 0.001
FM_CLIP_UPPER_Q = 0.999
FM_LOG_MAX_THRESHOLD = 1e4
FM_SKEW_MAX_THRESHOLD = 1e3
FM_SKEW_THRESHOLD = 5.0
FM_FIT_MAX_ROWS = 250_000


@dataclass
class RobustFMPreprocessor:
    """Strictly train-fit robust encoder & heavy-tail stabilizer for in-context tabular FMs.

    Prevents heavy-tailed sums/ratios/IDs (e.g. ``~1e6``, which also overflow ``fp16`` at 65,504)
    from destabilizing in-context tabular attention:
    1. Encodes categorical/string columns using train-only sorted categories (unseen -> ``NaN``).
    2. Clips numeric columns to train ``[lower_q, upper_q]`` (default ``[0.001, 0.999]``) quantiles.
    3. Applies monotonic ``sign(x) * log1p(|x|)`` compression to numeric columns whose clipped train
       ``max(|x|) > log_max_threshold`` (``1e4``) or ``(max(|x|) > skew_max_threshold`` (``1e3``)
       and ``|skew| > skew_threshold`` (``5.0``)).
    4. Emits finite ``float32`` arrays safe for ``fp16``/``bf16``/``fp32`` foundation models.
    """

    lower_q: float = FM_CLIP_LOWER_Q
    upper_q: float = FM_CLIP_UPPER_Q
    log_max_threshold: float = FM_LOG_MAX_THRESHOLD
    skew_max_threshold: float = FM_SKEW_MAX_THRESHOLD
    skew_threshold: float = FM_SKEW_THRESHOLD
    fit_max_rows: int = FM_FIT_MAX_ROWS
    seed: int = 0
    columns_: list[str] = field(default_factory=list, init=False)
    cat_maps_: dict[str, pd.Index] = field(default_factory=dict, init=False)
    clip_bounds_: dict[str, tuple[float, float]] = field(default_factory=dict, init=False)
    log1p_cols_: set[str] = field(default_factory=set, init=False)

    def fit(self, X_train: pd.DataFrame) -> "RobustFMPreprocessor":
        self.columns_ = [c for c in X_train.columns if c != "row_id"]
        self.cat_maps_ = {}
        self.clip_bounds_ = {}
        self.log1p_cols_ = set()

        n_rows = len(X_train)
        if self.fit_max_rows > 0 and n_rows > self.fit_max_rows:
            rng = np.random.default_rng(int(self.seed))
            sub_idx = np.sort(rng.choice(n_rows, size=int(self.fit_max_rows), replace=False))
            X_stat = X_train.iloc[sub_idx]
        else:
            X_stat = X_train

        for col in self.columns_:
            s = X_stat[col]
            if is_numeric_dtype(s) or is_bool_dtype(s):
                arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
                fin = arr[np.isfinite(arr)]
                if len(fin) == 0:
                    continue
                if len(fin) >= 20:
                    lo, hi = (float(v) for v in np.quantile(fin, [self.lower_q, self.upper_q]))
                    if not np.isfinite(lo) or not np.isfinite(hi) or hi < lo:
                        lo, hi = float(np.min(fin)), float(np.max(fin))
                    clipped = np.clip(fin, lo, hi)
                else:
                    lo, hi = float(np.min(fin)), float(np.max(fin))
                    clipped = fin
                self.clip_bounds_[col] = (lo, hi)

                max_abs = max(abs(lo), abs(hi))
                abs_skew = 0.0
                if len(clipped) >= 20 and float(np.std(clipped)) > 1e-12:
                    sk = float(pd.Series(clipped).skew())
                    if np.isfinite(sk):
                        abs_skew = abs(sk)
                if max_abs > self.log_max_threshold or (
                    max_abs > self.skew_max_threshold and abs_skew > self.skew_threshold
                ):
                    self.log1p_cols_.add(col)
            else:
                self.cat_maps_[col] = pd.Index(sorted(X_train[col].dropna().astype(str).unique()))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.columns_:
            return pd.DataFrame(index=X.index)
        out_cols: dict[str, np.ndarray] = {}
        for col in self.columns_:
            if col not in X.columns:
                out_cols[col] = np.full(len(X), np.nan, dtype=np.float32)
                continue
            s = X[col]
            if col in self.cat_maps_:
                # get_indexer maps unseen categories to -1 without the pandas Categorical deprecation
                codes = pd.Index(self.cat_maps_[col]).get_indexer(s.astype("string")).astype(np.float64)
                codes[codes < 0] = np.nan
                out_cols[col] = codes.astype(np.float32)
            else:
                if is_numeric_dtype(s) or is_bool_dtype(s):
                    arr = s.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
                else:
                    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
                bad = ~np.isfinite(arr)
                if bad.any():
                    arr[bad] = np.nan
                if col in self.clip_bounds_:
                    lo, hi = self.clip_bounds_[col]
                    valid = ~np.isnan(arr)
                    if valid.any():
                        arr[valid] = np.clip(arr[valid], lo, hi)
                if col in self.log1p_cols_:
                    valid = ~np.isnan(arr)
                    if valid.any():
                        arr[valid] = np.sign(arr[valid]) * np.log1p(np.abs(arr[valid]))
                # columns without train clip bounds must still stay finite after the float32 cast
                f32 = np.finfo(np.float32)
                out_cols[col] = np.clip(arr, f32.min, f32.max).astype(np.float32)
        return pd.DataFrame(out_cols, index=X.index)


def fit_transform_fm_safe(
    features: pd.DataFrame,
    train_mask: np.ndarray,
    *,
    lower_q: float = FM_CLIP_LOWER_Q,
    upper_q: float = FM_CLIP_UPPER_Q,
    log_max_threshold: float = FM_LOG_MAX_THRESHOLD,
    skew_max_threshold: float = FM_SKEW_MAX_THRESHOLD,
    skew_threshold: float = FM_SKEW_THRESHOLD,
) -> tuple[pd.DataFrame, RobustFMPreprocessor]:
    """Fit :class:`RobustFMPreprocessor` strictly on ``features.loc[train_mask]`` and transform all rows."""
    prep = RobustFMPreprocessor(
        lower_q=lower_q,
        upper_q=upper_q,
        log_max_threshold=log_max_threshold,
        skew_max_threshold=skew_max_threshold,
        skew_threshold=skew_threshold,
    )
    prep.fit(features.loc[train_mask])
    return prep.transform(features), prep
