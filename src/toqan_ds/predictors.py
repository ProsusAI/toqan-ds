# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Pluggable tabular predictors for downstream training & inference on point-in-time feature tables.

Any estimator implementing :class:`TabularPredictor` (or any scikit-learn estimator via
:class:`SklearnPredictor`) can be passed directly into :class:`~toqan_ds.pipeline.DataScientist`:

- :class:`LightGBMPredictor`: fast gradient-boosted trees with native categorical handling.
- :class:`SklearnPredictor`: wraps any scikit-learn regressor/classifier (default ``HistGradientBoosting``).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@runtime_checkable
class TabularPredictor(Protocol):
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray | pd.Series,
        *,
        task_kind: str = "binary",
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> "TabularPredictor":
        """Fit the predictor on an engineered feature DataFrame."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return positive-class probabilities (binary) or numeric predictions (regression/count)."""


def _prepare_categoricals(
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame | None = None,
    *,
    as_codes: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, pd.Index]]:
    """Consistent categorical encoding fit strictly on ``X_train``."""
    tr = X_train.copy()
    ev = X_eval.copy() if X_eval is not None else None
    cat_maps: dict[str, pd.Index] = {}
    for col in tr.columns:
        s = tr[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            tr[col] = s.astype(np.float32)
            if ev is not None and col in ev.columns:
                ev[col] = pd.to_numeric(ev[col], errors="coerce").astype(np.float32)
        else:
            cats = pd.Index(sorted(s.dropna().astype(str).unique()))
            cat_maps[col] = cats
            if as_codes:
                tr_codes = pd.Categorical(s.astype("string"), categories=cats).codes.astype(np.float32)
                tr_codes[tr_codes < 0] = np.nan
                tr[col] = tr_codes
                if ev is not None and col in ev.columns:
                    ev_codes = pd.Categorical(ev[col].astype("string"), categories=cats).codes.astype(np.float32)
                    ev_codes[ev_codes < 0] = np.nan
                    ev[col] = ev_codes
            else:
                tr[col] = pd.Categorical(s.astype("string"), categories=cats)
                if ev is not None and col in ev.columns:
                    ev[col] = pd.Categorical(ev[col].astype("string"), categories=cats)
    return tr, ev, cat_maps


def _apply_categoricals(X: pd.DataFrame, columns: list[str], cat_maps: dict[str, pd.Index], *, as_codes: bool) -> pd.DataFrame:
    data: dict[str, Any] = {}
    for col in columns:
        if col not in X.columns:
            data[col] = np.nan
            continue
        if col in cat_maps:
            cats = cat_maps[col]
            if as_codes:
                codes = pd.Categorical(X[col].astype("string"), categories=cats).codes.astype(np.float32)
                codes[codes < 0] = np.nan
                data[col] = codes
            else:
                data[col] = pd.Categorical(X[col].astype("string"), categories=cats)
        else:
            data[col] = pd.to_numeric(X[col], errors="coerce").astype(np.float32)
    return pd.DataFrame(data, index=X.index)


class LightGBMPredictor:
    """LightGBM classifier/regressor with train-only categorical encoding and optional early stopping."""

    def __init__(
        self,
        *,
        n_estimators: int = 1000,
        learning_rate: float = 0.03,
        num_leaves: int = 63,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_samples: int = 20,
        early_stopping_rounds: int | None = 50,
        seed: int = 42,
        n_jobs: int = -1,
        extra_params: dict[str, Any] | None = None,
    ):
        self.params = dict(
            n_estimators=int(n_estimators),
            learning_rate=float(learning_rate),
            num_leaves=int(num_leaves),
            subsample=float(subsample),
            subsample_freq=1,
            colsample_bytree=float(colsample_bytree),
            min_child_samples=int(min_child_samples),
            random_state=int(seed),
            n_jobs=int(n_jobs),
            verbose=-1,
            **(extra_params or {}),
        )
        self.early_stopping_rounds = early_stopping_rounds
        self.model: Any = None
        self.task_kind: str = "binary"
        self.columns_: list[str] = []
        self.cat_maps_: dict[str, pd.Index] = {}

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray | pd.Series,
        *,
        task_kind: str = "binary",
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> "LightGBMPredictor":
        import lightgbm as lgb

        self.task_kind = task_kind
        self.columns_ = list(X_train.columns)
        X_tr, X_va, self.cat_maps_ = _prepare_categoricals(X_train, X_val, as_codes=False)
        y_tr = np.asarray(y_train, dtype=float)
        if task_kind == "binary":
            y_tr = (y_tr > 0).astype(int)
            self.model = lgb.LGBMClassifier(**self.params)
        else:
            self.model = lgb.LGBMRegressor(objective="l1", **self.params)

        fit_kwargs: dict[str, Any] = {}
        if X_va is not None and y_val is not None and len(X_va) > 0:
            y_va = np.asarray(y_val, dtype=float)
            if task_kind == "binary":
                y_va = (y_va > 0).astype(int)
            fit_kwargs["eval_set"] = [(X_va, y_va)]
            if self.early_stopping_rounds:
                fit_kwargs["callbacks"] = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
        self.model.fit(X_tr, y_tr, **fit_kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LightGBMPredictor must be fitted before calling predict().")
        X_enc = _apply_categoricals(X, self.columns_, self.cat_maps_, as_codes=False)
        if self.task_kind == "binary":
            return self.model.predict_proba(X_enc)[:, 1].astype(np.float64)
        pred = self.model.predict(X_enc).astype(np.float64)
        if self.task_kind == "count":
            pred = np.maximum(pred, 0.0)
        return pred


class SklearnPredictor:
    """Wrap any scikit-learn estimator (or default HistGradientBoosting) as a :class:`TabularPredictor`."""

    def __init__(self, estimator: Any = None, *, seed: int = 42):
        self._estimator = estimator
        self.seed = int(seed)
        self.model: Any = None
        self.task_kind: str = "binary"
        self.columns_: list[str] = []
        self.cat_maps_: dict[str, pd.Index] = {}

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray | pd.Series,
        *,
        task_kind: str = "binary",
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> "SklearnPredictor":
        from sklearn.base import clone
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        self.task_kind = task_kind
        self.columns_ = list(X_train.columns)
        X_tr, _, self.cat_maps_ = _prepare_categoricals(X_train, None, as_codes=True)
        y_tr = np.asarray(y_train, dtype=float)
        if self._estimator is not None:
            self.model = clone(self._estimator)
        elif task_kind == "binary":
            self.model = HistGradientBoostingClassifier(max_iter=200, random_state=self.seed)
        else:
            self.model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, random_state=self.seed)

        if task_kind == "binary":
            y_tr = (y_tr > 0).astype(int)
        self.model.fit(X_tr, y_tr)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("SklearnPredictor must be fitted before calling predict().")
        X_enc = _apply_categoricals(X, self.columns_, self.cat_maps_, as_codes=True)
        if self.task_kind == "binary" and hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X_enc)[:, 1].astype(np.float64)
        pred = np.asarray(self.model.predict(X_enc), dtype=np.float64)
        if self.task_kind == "count":
            pred = np.maximum(pred, 0.0)
        return pred
