# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Six blocking temporal-leakage and integrity gates.

A build is accepted only when no gate returns ``status == "fail"``:
1. ``future-rows``: extreme synthetic events planted at ``cutoff``, ``cutoff + 1s``, ``cutoff + 1d``,
   ``cutoff + 15d`` (plus late parents) must not change any feature beyond ``1e-9``.
2. ``determinism``: two independent builds from fresh snapshots agree within ``1e-9``.
3. ``shuffled-label``: models fit on shuffled training labels must score near chance on validation.
4. ``shifted-window``: predicting the window after next must not score higher than the next window.
5. ``single-feature``: no single engineered feature predicts the training label above threshold.
6. ``list-metadata``: skips for non-ranking tasks.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from ..world import Snapshot, TaskSpec
from .pack import frame_sha256

ID_COLS = {"row_id", "seed_time", "split", "cutoff", "label"}
SHIFTED_TOLERANCE = 0.005
FUTURE_OFFSETS = (
    pd.Timedelta(0),
    pd.Timedelta(seconds=1),
    pd.Timedelta(days=1),
    pd.Timedelta(days=15),
)
GATE_MAX_ROWS = 100_000
GATE_SAMPLE_SEED = 20261119


def _head(snap: Snapshot, table: str, n: int, link: str | None = None, keys: list | None = None) -> pd.DataFrame:
    frame = snap.frames[table]
    if link and keys is not None:
        return frame[frame[link].isin(list(keys))].head(int(n)).copy()
    return frame.head(int(n)).copy()


def _safe_set_extreme(df: pd.DataFrame, col: str, extreme_value: float) -> None:
    """Assign ``extreme_value`` safely even if ``col`` has a narrow integer dtype (int8/int16/uint8)."""
    s = df[col]
    if pd.api.types.is_bool_dtype(s):
        return
    if pd.api.types.is_integer_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype):
        try:
            info = np.iinfo(s.dtype.numpy_dtype if hasattr(s.dtype, "numpy_dtype") else s.dtype)
            val = int(min(info.max, max(info.min, int(extreme_value))))
            df[col] = val
            return
        except (TypeError, ValueError):
            pass
    df[col] = float(extreme_value)


def plant_future_rows(
    snap: Snapshot,
    spec: TaskSpec,
    entity_keys: list,
    cutoff: pd.Timestamp,
    per_table: int = 20,
    extreme_value: float = 999_999.0,
) -> int:
    """Plant extreme synthetic events at ``cutoff``, ``cutoff + 1s``, ``+1d``, ``+15d`` (plus late parents)."""
    planted = 0
    cutoff = pd.Timestamp(cutoff)
    for name, t in snap.spec.tables.items():
        if t.static:
            continue
        frame = snap.frames[name]
        link = next((c for c, tgt in t.links.items() if tgt == spec.entity and c in frame.columns), None)
        if link is None and spec.entity_key in frame.columns:
            link = spec.entity_key
        base = _head(snap, name, per_table, link, entity_keys) if link else _head(snap, name, per_table)
        if base.empty:
            base = _head(snap, name, per_table)
        if base.empty:
            continue
        protected = {t.time, *(c for c in (t.key, link, *t.links) if c)}
        t_tz = frame[t.time].dtype.tz if isinstance(frame[t.time].dtype, pd.DatetimeTZDtype) else None
        rows = []
        for offset in FUTURE_OFFSETS:
            copy = base.copy()
            ts_val = cutoff + offset
            if t_tz is not None and ts_val.tzinfo is None:
                ts_val = ts_val.tz_localize(t_tz)
            copy[t.time] = ts_val
            for col in copy.select_dtypes("number").columns:
                if col not in protected:
                    _safe_set_extreme(copy, col, extreme_value)
            rows.append(copy)
        future = pd.concat(rows, ignore_index=True)
        snap.frames[name] = pd.concat([frame, future], ignore_index=True)
        planted += len(future)

        for col, parent in sorted(t.links.items()):
            p = snap.spec.tables[parent]
            if p.static or p.key is None or snap.frames[parent].empty:
                continue
            parent_df = snap.frames[parent]
            # 1) Plant a future-timestamped copy of an existing referenced parent key with extreme values
            #    (catches builders that forget `parent.time < cutoff` on depth-2 joins without mutating past child rows).
            ref_vals = base[col].dropna().unique()[:1]
            if len(ref_vals) > 0:
                matched_p = parent_df[parent_df[p.key] == ref_vals[0]].head(1).copy()
                if not matched_p.empty:
                    p_tz = parent_df[p.time].dtype.tz if isinstance(parent_df[p.time].dtype, pd.DatetimeTZDtype) else None
                    p_ts = cutoff + pd.Timedelta(seconds=1)
                    if p_tz is not None and p_ts.tzinfo is None:
                        p_ts = p_ts.tz_localize(p_tz)
                    matched_p[p.time] = p_ts
                    p_prot = {p.time, p.key, *p.links}
                    for pcol in matched_p.select_dtypes("number").columns:
                        if pcol not in p_prot:
                            _safe_set_extreme(matched_p, pcol, extreme_value)
                    snap.frames[parent] = pd.concat([snap.frames[parent], matched_p], ignore_index=True)
                    planted += len(matched_p)
            # 2) Plant a brand-new late parent + matching future child row at cutoff + 1s
            new_parent = parent_df.head(1).copy()
            all_pkeys = parent_df[p.key].dropna()
            if len(all_pkeys) > 0 and pd.api.types.is_numeric_dtype(all_pkeys) and not pd.api.types.is_bool_dtype(all_pkeys):
                new_id = int(all_pkeys.max()) + 1 if pd.api.types.is_integer_dtype(all_pkeys) else float(all_pkeys.max()) + 1.0
            else:
                new_id = f"__late_{parent}_0"
            new_parent[p.key] = new_id
            p_tz = parent_df[p.time].dtype.tz if isinstance(parent_df[p.time].dtype, pd.DatetimeTZDtype) else None
            p_ts = cutoff + pd.Timedelta(seconds=1)
            if p_tz is not None and p_ts.tzinfo is None:
                p_ts = p_ts.tz_localize(p_tz)
            new_parent[p.time] = p_ts
            p_prot = {p.time, p.key, *p.links}
            for pcol in new_parent.select_dtypes("number").columns:
                if pcol not in p_prot:
                    _safe_set_extreme(new_parent, pcol, extreme_value)
            snap.frames[parent] = pd.concat([snap.frames[parent], new_parent], ignore_index=True)
            child = base.head(1).copy()
            child[col] = new_id
            c_ts = cutoff + pd.Timedelta(seconds=1)
            if t_tz is not None and c_ts.tzinfo is None:
                c_ts = c_ts.tz_localize(t_tz)
            child[t.time] = c_ts
            snap.frames[name] = pd.concat([snap.frames[name], child], ignore_index=True)
            planted += 2
    return planted


def compare_feature_frames(a: pd.DataFrame, b: pd.DataFrame, *, rtol: float = 1e-9, atol: float = 1e-9) -> list[str]:
    """Return list of column names that differ beyond ``rtol``/``atol`` (or ``['<shape>']`` on mismatch)."""
    a = a.sort_values("row_id").reset_index(drop=True)
    b = b.sort_values("row_id").reset_index(drop=True)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return ["<shape>"]
    diff = []
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xa = x.to_numpy(dtype=np.float64, na_value=np.nan)
            ya = y.to_numpy(dtype=np.float64, na_value=np.nan)
            ok = bool(np.isclose(xa, ya, rtol=rtol, atol=atol, equal_nan=True).all())
        else:
            both_na = x.isna().to_numpy() & y.isna().to_numpy()
            eq = (x.astype(str) == y.astype(str)).to_numpy()
            ok = bool((eq | both_na).all())
        if not ok:
            diff.append(c)
    return diff


def gate_future_rows(
    make_snapshot: Callable[[], Snapshot],
    spec: TaskSpec,
    examples: pd.DataFrame,
    build: Callable[[Snapshot, pd.DataFrame], pd.DataFrame],
    *,
    cutoffs: list | None = None,
    n_entities: int = 50,
) -> dict:
    if cutoffs is None:
        cutoffs = list(dict.fromkeys([*spec.cutoffs.get("train", [])[:1], *spec.cutoffs.get("validation", [])[:1]]))
    details = []
    for cutoff in cutoffs:
        cutoff = pd.Timestamp(cutoff)
        ex = examples[pd.to_datetime(examples["seed_time"]) == cutoff].head(n_entities).reset_index(drop=True)
        if ex.empty:
            continue
        clean = make_snapshot()
        before = build(clean, ex)
        poisoned = make_snapshot()
        planted = plant_future_rows(poisoned, spec, ex[spec.entity_key].tolist(), cutoff)
        after = build(poisoned, ex)
        details.append({"cutoff": str(cutoff), "planted": planted, "changed": compare_feature_frames(before, after)})
    failed = any(d["changed"] for d in details)
    return {"gate": "future-rows", "status": "fail" if failed else "pass", "details": details}


def gate_determinism(build_once: Callable[[], pd.DataFrame]) -> dict:
    a, b = build_once(), build_once()
    changed = compare_feature_frames(a, b)
    return {
        "gate": "determinism",
        "status": "fail" if changed else "pass",
        "changed": changed,
        "bit_identical": frame_sha256(a, ["row_id"]) == frame_sha256(b, ["row_id"]),
    }


def _xy(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    X = frame[columns].copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
    return X


def _metric(kind: str, y, p) -> float:
    from sklearn.metrics import mean_absolute_error, roc_auc_score

    if kind == "binary":
        return float(roc_auc_score(y, p))
    return -float(mean_absolute_error(y, p))


def gate_rows(n: int, max_rows: int = GATE_MAX_ROWS) -> np.ndarray:
    if n <= max_rows:
        return np.arange(n)
    return np.sort(np.random.default_rng(GATE_SAMPLE_SEED).choice(n, size=max_rows, replace=False))


def fit_score(
    train: pd.DataFrame,
    val: pd.DataFrame,
    columns: list[str],
    kind: str,
    *,
    y_train=None,
    seed: int = 0,
    max_rows: int = GATE_MAX_ROWS,
) -> float:
    y = train["label"] if y_train is None else y_train
    rows = gate_rows(len(train), max_rows)
    X_tr = _xy(train.iloc[rows], columns)
    X_va = _xy(val, columns)
    try:
        import lightgbm as lgb

        params = dict(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=8)
        model = lgb.LGBMClassifier(**params) if kind == "binary" else lgb.LGBMRegressor(objective="l1", **params)
        model.fit(X_tr, np.asarray(y)[rows])
        p = model.predict_proba(X_va)[:, 1] if kind == "binary" else model.predict(X_va)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        for c in X_tr.columns:
            if isinstance(X_tr[c].dtype, pd.CategoricalDtype):
                cats = X_tr[c].cat.categories
                X_tr[c] = X_tr[c].cat.codes.astype(float)
                X_va[c] = pd.Categorical(X_va[c], categories=cats).codes.astype(float)
        model = (
            HistGradientBoostingClassifier(max_iter=150, random_state=seed)
            if kind == "binary"
            else HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, random_state=seed)
        )
        model.fit(X_tr, np.asarray(y)[rows])
        p = model.predict_proba(X_va)[:, 1] if kind == "binary" else model.predict(X_va)
    return _metric(kind, val["label"], p)


def feature_columns(frame: pd.DataFrame, entity_key: str, exclude: tuple[str, ...] | list[str] = ()) -> list[str]:
    return [c for c in frame.columns if c not in ID_COLS and c != entity_key and c not in set(exclude)]


def gate_shuffled_label(
    train: pd.DataFrame,
    val: pd.DataFrame,
    columns: list[str],
    kind: str,
    *,
    tol: float = 0.05,
    seeds=(0, 1, 2),
) -> dict:
    scores = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        shuffled = pd.Series(rng.permutation(train["label"].to_numpy()), index=train.index)
        scores.append(fit_score(train, val, columns, kind, y_train=shuffled, seed=seed))
    score = float(np.mean(scores))
    if kind == "binary":
        ok = abs(score - 0.5) <= tol
        ref = 0.5
    else:
        ref = -float((val["label"] - train["label"].median()).abs().mean())
        ok = score <= ref * (1 - tol)
    return {
        "gate": "shuffled-label",
        "status": "pass" if ok else "fail",
        "score": score,
        "per_seed": scores,
        "reference": ref,
        "train_rows_fit": int(min(len(train), GATE_MAX_ROWS)),
    }


def gate_shifted_window(
    train: pd.DataFrame,
    val: pd.DataFrame,
    train_shifted: pd.DataFrame,
    val_shifted: pd.DataFrame,
    columns: list[str],
    kind: str,
    *,
    tol: float = SHIFTED_TOLERANCE,
    reason: str | None = None,
) -> dict:
    if tol != SHIFTED_TOLERANCE and not (reason or "").strip():
        raise ValueError("a shifted-window tolerance other than the default needs a documented reason")
    proper = fit_score(train, val, columns, kind)
    shifted = fit_score(train_shifted, val_shifted, columns, kind)
    relative = kind != "binary"
    allowed = tol * abs(proper) if relative else tol
    ok = shifted <= proper + allowed
    out = {
        "gate": "shifted-window",
        "status": "pass" if ok else "fail",
        "proper": proper,
        "shifted": shifted,
        "tolerance": tol,
        "tolerance_mode": "relative" if relative else "absolute",
        "tolerance_abs": allowed,
        "margin": shifted - proper,
        "train_rows_fit": int(min(len(train), GATE_MAX_ROWS)),
    }
    if tol != SHIFTED_TOLERANCE:
        out["tolerance_override"] = {"default": SHIFTED_TOLERANCE, "value": tol, "reason": reason}
    return out


def gate_single_feature(
    train: pd.DataFrame,
    columns: list[str],
    kind: str,
    *,
    threshold: float = 0.97,
    sample: int = 200_000,
) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    frame = train.sample(min(sample, len(train)), random_state=0)
    y = frame["label"].to_numpy()
    strongest = []
    for c in columns:
        x = frame[c]
        if not pd.api.types.is_numeric_dtype(x):
            continue
        x = x.astype(float)
        if x.nunique(dropna=True) < 2:
            continue
        filled = x.fillna(x.min() - 1)
        if kind == "binary":
            if len(np.unique(y)) < 2:
                continue
            auc = roc_auc_score(y, filled)
            strength = max(auc, 1 - auc)
        else:
            strength = abs(spearmanr(filled, y).statistic)
        strongest.append((float(strength), c))
    strongest.sort(reverse=True)
    flagged = [c for s, c in strongest if s > threshold]
    return {
        "gate": "single-feature",
        "status": "fail" if flagged else "pass",
        "threshold": threshold,
        "top": strongest[:5],
        "flagged": flagged,
    }


def gate_list_metadata(spec: TaskSpec, frame: pd.DataFrame | None = None, **kwargs) -> dict:
    if spec.kind != "ranking":
        return {"gate": "list-metadata", "status": "skip", "reason": "not a ranking task"}
    raise NotImplementedError("ranking list-metadata gate is planned for future work")


def blocking(report: list[dict]) -> bool:
    return any(g["status"] == "fail" for g in report)
