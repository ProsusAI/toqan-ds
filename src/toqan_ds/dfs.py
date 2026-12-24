# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Hardened zero-LLM single-pass DuckDB Deep Feature Synthesis (DFS) engine.

Produces point-in-time relational features strictly respecting ``event_time < seed_time``
with zero LLM calls and deterministic train-only cleanup/pruning.

Upgrades over legacy ``dfs-v1``:
1. Adaptive multi-horizon windows (``7/28/90`` extended automatically to ``365`` / ``730`` when
   training event history spans > 180d / > 730d) + full lifetime history (never pre-filters
   the child table before computing lifetime aggregates or ``days_since_last``).
2. High-signal lifetime, recency, cadence & velocity primitives: ``life_count``,
   ``life_active_days``, ``days_since_last``, ``days_since_first``, ``active_span_days``,
   ``mean_gap_days``, ``recency_to_gap_ratio``, non-overlapping period-over-period velocity
   (``[0,W]`` vs ``[W,2W]``), short-vs-long shares, numeric ``arg_max`` last values,
   recent-vs-lifetime shifts, sum-share momentum, and categorical/ID diversity ratios.
3. Single-pass DuckDB ``FILTER (WHERE ...)`` + ``mode(... ORDER BY ...)`` + ``arg_max(...)``
   on one reusable DuckDB connection (zero-copy view registration, no per-column window CTEs).
4. Upgraded depth-2 parent-of-child joins: lifetime & windowed ``sum``/``mean`` + ``min``/``max``/``last``
   on parent numeric columns (e.g., ``product.price``), parent categorical summaries, and bounded
   cutoff chunking so depth-2 stats are NEVER silently disabled when ``len(cutoffs) > 64``.
5. Priority-tiered train-only cleanup & ``max_features`` pruning.
"""

from __future__ import annotations

import datetime
import decimal
import logging
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass
from functools import partial
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from .dfs_v3 import (
    V3_COMPACT_MAX_FEATURES,
    _rank_categorical_columns,
    _sample_pre_cutoff,
    apply_dfs_v3_plan,
    build_dfs_v3_features,
)
from .dfs_v3 import clean_dfs_v3_features as clean_dfs_v3_features
from .fm_preprocess import (
    FM_CLIP_LOWER_Q as FM_CLIP_LOWER_Q,
)
from .fm_preprocess import (
    FM_CLIP_UPPER_Q as FM_CLIP_UPPER_Q,
)
from .fm_preprocess import (
    FM_LOG_MAX_THRESHOLD as FM_LOG_MAX_THRESHOLD,
)
from .fm_preprocess import (
    FM_SKEW_MAX_THRESHOLD as FM_SKEW_MAX_THRESHOLD,
)
from .fm_preprocess import (
    FM_SKEW_THRESHOLD as FM_SKEW_THRESHOLD,
)
from .fm_preprocess import (
    RobustFMPreprocessor as RobustFMPreprocessor,
)
from .fm_preprocess import (
    fit_transform_fm_safe as fit_transform_fm_safe,
)
from .world import (
    FORBIDDEN,
    IDENT,
    Snapshot,
    evenly_spaced_positions,
    infer_snapshot_spec,
    is_list_like_column,
    is_nested_column,
    sanitize_frame_for_duckdb,
)

log = logging.getLogger(__name__)

BASE_WINDOWS_DAYS: tuple[int, ...] = (7, 28, 90)
CATEGORY_MAX_DISTINCT = 1000
MAX_ID_AVG_CHARS = 48
PROFILE_SAMPLE_ROWS = 200_000
MAX_PARENT_CAT_COLS = 6
CUTOFF_BATCH_SIZE = 32
MAX_BATCH_EXAMPLE_ROWS = 500_000
FIXED_CUTOFF = "2000-01-01"
CORR_THRESHOLD = 0.98
CORR_SAMPLE = 50_000
SAFE_COL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class DfsBuildResult:
    features: pd.DataFrame  # row_id + cleaned DFS columns (aligned with examples.row_id)
    plan: dict[str, Any]    # JSON-serializable plan for leak-free replay
    dropped: dict[str, str]
    spec: list[dict[str, str]]


def _quote(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _to_naive_timestamps(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        return ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def _entity_key(
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    time_columns: dict[str, str],
    keys: list[str],
) -> str | None:
    """Pick the primary entity join key connecting examples to timed (or lookup) tables."""
    for k in keys:
        if k in examples.columns and any(k in tables[t].columns for t in time_columns if t in tables):
            return k
    for k in keys:
        if k in examples.columns and any(k in df.columns for df in tables.values()):
            return k
    for k in keys:
        if k in examples.columns:
            return k
    ex_cols = [c for c in examples.columns if c != "row_id" and SAFE_COL_RE.match(str(c))]
    for c in ex_cols:
        if any(c in tables[t].columns for t in time_columns if t in tables):
            return c
    for c in ex_cols:
        if any(c in df.columns for df in tables.values()):
            return c
    return None


def _profile_table_columns(
    frame: pd.DataFrame,
    *,
    reserved: set[str],
    time_col: str | None,
    cutoff: pd.Timestamp | None,
    filter_target_names: bool = False,
) -> dict[str, str]:
    """Infer column types (number/boolean/category/id/date/list) strictly on training-world rows."""
    if time_col and cutoff is not None and time_col in frame.columns:
        tser = _to_naive_timestamps(frame[time_col])
        cut_ts = pd.Timestamp(cutoff)
        if cut_ts.tzinfo is not None:
            cut_ts = cut_ts.tz_convert("UTC").tz_localize(None)
        idx = np.flatnonzero((tser < cut_ts).to_numpy(dtype=bool, na_value=False))
        if len(idx) > PROFILE_SAMPLE_ROWS:
            idx = idx[evenly_spaced_positions(len(idx), PROFILE_SAMPLE_ROWS)]
        sub = frame if len(idx) == len(frame) else frame.iloc[idx]
    elif len(frame) > PROFILE_SAMPLE_ROWS:
        sub = frame.iloc[evenly_spaced_positions(len(frame), PROFILE_SAMPLE_ROWS)]
    else:
        sub = frame

    types: dict[str, str] = {}
    for col in frame.columns:
        if col in reserved or not IDENT.match(str(col)) or (filter_target_names and FORBIDDEN.search(str(col))):
            continue
        s = sub[col]
        if is_nested_column(s):
            if is_list_like_column(s) and not s.isna().all():
                types[col] = "list"
            continue
        if s.isna().all():
            continue
        if is_bool_dtype(s):
            types[col] = "boolean"
        elif is_datetime64_any_dtype(s):
            types[col] = "date"
        elif is_numeric_dtype(s):
            nonnull = s.dropna()
            if len(nonnull) == 0:
                continue
            vals = nonnull.to_numpy(dtype=np.float64, na_value=np.nan)
            finite = vals[np.isfinite(vals)]
            if len(finite) > 0 and np.all((finite == 0.0) | (finite == 1.0)):
                types[col] = "boolean"
            else:
                types[col] = "number"
        else:
            sample_obj = s.dropna().head(32)
            if len(sample_obj) > 0:
                obj_types = {type(v) for v in sample_obj}
                if all(issubclass(t, (decimal.Decimal, int, float)) and not issubclass(t, bool) for t in obj_types) and any(
                    issubclass(t, decimal.Decimal) for t in obj_types
                ):
                    types[col] = "number"
                    continue
                if all(issubclass(t, (datetime.date, datetime.datetime, pd.Timestamp)) for t in obj_types):
                    types[col] = "date"
                    continue
                if all(issubclass(t, uuid.UUID) for t in obj_types):
                    types[col] = "id"
                    continue
            try:
                distinct = int(s.nunique(dropna=True))
            except TypeError:
                continue
            if distinct <= 0:
                continue
            if distinct <= CATEGORY_MAX_DISTINCT:
                types[col] = "category"
            else:
                # Skip long free-text columns (e.g. review_text, description) instead of hashing as IDs
                nonnull = s.dropna()
                nonnull_str = nonnull.iloc[evenly_spaced_positions(len(nonnull), 500)].astype(str)
                avg_len = float(nonnull_str.str.len().mean()) if len(nonnull_str) else 0.0
                if avg_len <= MAX_ID_AVG_CHARS:
                    types[col] = "id"
    return types


def _find_child_tables(
    snap: Snapshot,
    entity_key: str,
    entity_table: str | None = None,
) -> list[tuple[str, str]]:
    """Return sorted (child_table_name, link_col) for every timed table linking to the entity."""
    children: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    use_explicit = bool(entity_table and entity_table in snap.spec.tables)
    for name in sorted(snap.spec.feature_tables()):
        tspec = snap.spec.tables[name]
        if tspec.time is None:
            continue
        frame = snap.frames[name]
        if use_explicit:
            matched_links = [
                fk_col
                for fk_col, target in sorted(tspec.links.items())
                if target == entity_table and fk_col in frame.columns and fk_col != tspec.time
            ]
            if matched_links:
                for fk_col in matched_links:
                    if (name, fk_col) not in seen:
                        children.append((name, fk_col))
                        seen.add((name, fk_col))
                continue
            if name == entity_table and tspec.key and tspec.key in frame.columns and tspec.key != tspec.time:
                children.append((name, tspec.key))
                seen.add((name, tspec.key))
                continue
            # Fallback only if entity_key is NOT this table's own primary key
            if entity_key in frame.columns and entity_key != tspec.time and entity_key != tspec.key:
                children.append((name, entity_key))
                seen.add((name, entity_key))
        else:
            if entity_key in frame.columns and entity_key != tspec.time:
                children.append((name, entity_key))
                seen.add((name, entity_key))
    return children


def _find_entity_lookup_tables(
    snap: Snapshot,
    entity_key: str,
    entity_table: str | None = None,
) -> list[str]:
    """Static lookup tables keyed directly by the entity."""
    lookups: list[str] = []
    use_explicit = bool(entity_table and entity_table in snap.spec.tables)
    if use_explicit:
        espec = snap.spec.tables[entity_table]
        if espec.time is None and espec.key and espec.key in snap.frames[entity_table].columns:
            lookups.append(entity_table)
        for name in sorted(snap.spec.feature_tables()):
            if name == entity_table:
                continue
            tspec = snap.spec.tables[name]
            if tspec.time is not None:
                continue
            if tspec.key == entity_key and str(tspec.key).lower() != "id":
                lookups.append(name)
        return lookups

    for name in sorted(snap.spec.feature_tables()):
        tspec = snap.spec.tables[name]
        if tspec.time is not None:
            continue
        if tspec.key == entity_key:
            lookups.append(name)
    return lookups


def _select_adaptive_windows(
    snap: Snapshot,
    children_raw: list[tuple[str, str]],
    last_train_cutoff: pd.Timestamp | None,
    override_windows: tuple[int, ...] | list[int] | None = None,
) -> list[int]:
    """Choose adaptive multi-horizon windows strictly from pre-``last_train_cutoff`` training span."""
    if override_windows is not None:
        return sorted({int(w) for w in override_windows if int(w) > 0})
    windows = list(BASE_WINDOWS_DAYS)
    if last_train_cutoff is None:
        return windows
    min_times: list[pd.Timestamp] = []
    for cname, _ in children_raw:
        tcol = snap.spec.tables[cname].time
        if not tcol or tcol not in snap.frames[cname].columns:
            continue
        ts = _to_naive_timestamps(snap.frames[cname][tcol])
        valid = ts[ts < last_train_cutoff]
        if len(valid) > 0:
            min_times.append(pd.Timestamp(valid.min()))
    if not min_times:
        return windows
    span_days = (pd.Timestamp(last_train_cutoff) - min(min_times)).total_seconds() / 86400.0
    if span_days > 180.0:
        windows.append(365)
    if span_days > 730.0:
        windows.append(730)
    return sorted(set(windows))


def _tie_expr(time_ref: str, child_key_ref: str | None, fallback_ref: str) -> str:
    """Deterministic tie-breaking ordering struct for DuckDB ``arg_max``."""
    if child_key_ref:
        return f"struct_pack(t := {time_ref}, k := coalesce(CAST({child_key_ref} AS VARCHAR), ''))"
    return f"struct_pack(t := {time_ref}, k := coalesce(CAST({fallback_ref} AS VARCHAR), ''))"


def _build_duckdb_dfs_sql(plan: dict[str, Any]) -> str:
    """Compile a single-pass DuckDB SELECT strictly enforcing ``c.time < ex.seed_time``."""
    windows: list[int] = list(plan["windows"])
    W = windows[-1]
    pop_window = min(W, 90)
    recent_shift_windows = [w for w in (28, 90) if w in windows] or [windows[0]]
    velocity_windows = windows[:3]
    id_windows = windows[:3]

    entity_key: str = plan["entity_key"]
    calendar: list[str] = list(plan.get("calendar", ()))
    children: list[dict[str, Any]] = list(plan.get("children", ()))
    lookups: list[dict[str, Any]] = list(plan.get("entity_lookups", ()))
    existing_names: set[str] = set(plan.get("caller_columns", ())) | {"row_id", entity_key}
    include_depth2_stats = bool(plan.get("include_depth2_stats", True))

    ctes: list[str] = [
        f"ex AS (\n  SELECT row_id, {_quote(entity_key)} AS entity_key, seed_time\n  FROM examples\n)",
        "seeds AS (\n  SELECT DISTINCT seed_time FROM ex\n)",
    ]
    joins: list[str] = []
    selects: list[str] = []
    used_out: set[str] = set(existing_names)

    def _register_name(name: str) -> str | None:
        if name in used_out or not SAFE_COL_RE.match(name):
            return None
        used_out.add(name)
        return name

    for cal in calendar:
        if cal == "day_of_week":
            col = _register_name("seed__day_of_week")
            if col:
                selects.append(f"dayofweek(ex.seed_time) AS {_quote(col)}")
        elif cal == "month":
            col = _register_name("seed__month")
            if col:
                selects.append(f"month(ex.seed_time) AS {_quote(col)}")

    # Static entity lookup attributes (including safe list length / first element extraction)
    for l_idx, lkp in enumerate(lookups):
        tname = lkp["table"]
        lkp_key = lkp.get("key") or entity_key
        col_types_lkp: dict[str, str] = (
            lkp["column_types"]
            if "column_types" in lkp
            else {c: "scalar" for c in lkp.get("columns", ())}
        )
        alias = f"lk{l_idx}"
        added_lkp = False
        for c in sorted(col_types_lkp):
            ctype = col_types_lkp[c]
            if ctype == "list":
                len_nm = _register_name(f"{tname}__len_{c}")
                if len_nm:
                    selects.append(f"CAST(len({alias}.{_quote(c)}) AS DOUBLE) AS {_quote(len_nm)}")
                    added_lkp = True
                first_nm = _register_name(f"{tname}__first_{c}")
                if first_nm:
                    selects.append(f"CAST(list_extract({alias}.{_quote(c)}, 1) AS VARCHAR) AS {_quote(first_nm)}")
                    added_lkp = True
            else:
                nm = _register_name(f"{tname}__{c}")
                if nm:
                    selects.append(f"{alias}.{_quote(c)} AS {_quote(nm)}")
                    added_lkp = True
        if added_lkp:
            joins.append(
                f"LEFT JOIN {_quote(tname)} {alias} ON {alias}.{_quote(lkp_key)} = ex.entity_key"
            )

    # Depth-1 & Depth-2 timed child tables (single-pass conditional aggregation over ALL pre-cutoff history)
    child_table_counts: dict[str, int] = {}
    for ch in children:
        child_table_counts[ch["table"]] = child_table_counts.get(ch["table"], 0) + 1

    for idx, child in enumerate(children):
        cname = child["table"]
        link = child["link"]
        time_col = child["time"]
        child_key = child.get("key")
        col_types: dict[str, str] = child["columns"]
        p = f"{cname}__{link}__" if child_table_counts.get(cname, 0) > 1 else f"{cname}__"

        t_ref = f"c.{_quote(time_col)}"
        k_ref = f"c.{_quote(child_key)}" if child_key else None

        agg_cols: list[str] = [
            f"count(*) AS {_quote(f'{p}life_count')}",
            f"count(DISTINCT CAST({t_ref} AS DATE)) AS {_quote(f'{p}life_active_days')}",
            f"(epoch_us(max(ex.seed_time)) - epoch_us(max({t_ref}))) / 86400000000.0 AS {_quote(f'{p}days_since_last')}",
            f"(epoch_us(max(ex.seed_time)) - epoch_us(min({t_ref}))) / 86400000000.0 AS {_quote(f'{p}days_since_first')}",
            f"(epoch_us(max({t_ref})) - epoch_us(min({t_ref}))) / 86400000000.0 AS {_quote(f'{p}active_span_days')}",
        ]

        counted: dict[int, str] = {}
        for w in windows:
            cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
            cnt_name = f"{p}count_{w}d"
            act_name = f"{p}active_days_{w}d"
            counted[w] = cnt_name
            agg_cols.append(f"count(*) FILTER (WHERE {cond}) AS {_quote(cnt_name)}")
            agg_cols.append(f"count(DISTINCT CAST({t_ref} AS DATE)) FILTER (WHERE {cond}) AS {_quote(act_name)}")

        prev_counted: dict[int, str] = {}
        for w in velocity_windows:
            prev_cond = (
                f"{t_ref} < ex.seed_time - INTERVAL {int(w)} DAYS "
                f"AND {t_ref} >= ex.seed_time - INTERVAL {int(2 * w)} DAYS"
            )
            prev_nm = f"__prev_count_{w}d"
            prev_counted[w] = prev_nm
            agg_cols.append(f"count(*) FILTER (WHERE {prev_cond}) AS {_quote(prev_nm)}")

        num_cols = sorted(c for c, k in col_types.items() if k == "number")
        bool_cols = sorted(c for c, k in col_types.items() if k == "boolean")
        cat_cols = sorted(c for c, k in col_types.items() if k == "category")
        id_cols = sorted(c for c, k in col_types.items() if k == "id")

        for col in num_cols:
            c_val = f"TRY_CAST(c.{_quote(col)} AS DOUBLE)"
            tie = _tie_expr(t_ref, k_ref, f"c.{_quote(col)}")
            agg_cols.append(f"sum({c_val}) AS {_quote(f'{p}sum_{col}_life')}")
            agg_cols.append(f"avg({c_val}) AS {_quote(f'{p}mean_{col}_life')}")
            agg_cols.append(f"min({c_val}) AS {_quote(f'{p}min_{col}_life')}")
            agg_cols.append(f"max({c_val}) AS {_quote(f'{p}max_{col}_life')}")
            agg_cols.append(f"stddev_samp({c_val}) AS {_quote(f'{p}std_{col}_life')}")
            agg_cols.append(f"arg_max({c_val}, {tie}) AS {_quote(f'{p}last_{col}')}")
            for w in windows:
                cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
                agg_cols.append(f"sum({c_val}) FILTER (WHERE {cond}) AS {_quote(f'{p}sum_{col}_{w}d')}")
                agg_cols.append(f"avg({c_val}) FILTER (WHERE {cond}) AS {_quote(f'{p}mean_{col}_{w}d')}")

        for col in bool_cols:
            b_val = f"TRY_CAST(c.{_quote(col)} AS DOUBLE)"
            tie = _tie_expr(t_ref, k_ref, f"c.{_quote(col)}")
            agg_cols.append(f"avg({b_val}) AS {_quote(f'{p}share_{col}_life')}")
            agg_cols.append(f"arg_max({b_val}, {tie}) AS {_quote(f'{p}last_{col}')}")
            for w in windows:
                cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
                agg_cols.append(f"avg({b_val}) FILTER (WHERE {cond}) AS {_quote(f'{p}share_{col}_{w}d')}")

        for col in cat_cols:
            c_str = f"CAST(c.{_quote(col)} AS VARCHAR)"
            tie = _tie_expr(t_ref, k_ref, f"c.{_quote(col)}")
            agg_cols.append(f"count(DISTINCT c.{_quote(col)}) AS {_quote(f'{p}n_unique_{col}_life')}")
            agg_cols.append(f"mode({c_str} ORDER BY {c_str}) AS {_quote(f'{p}mode_{col}_life')}")
            agg_cols.append(f"arg_max({c_str}, {tie}) AS {_quote(f'{p}last_{col}')}")
            for w in recent_shift_windows:
                cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
                agg_cols.append(
                    f"count(DISTINCT c.{_quote(col)}) FILTER (WHERE {cond}) AS {_quote(f'{p}n_unique_{col}_{w}d')}"
                )

        for col in id_cols:
            agg_cols.append(f"count(DISTINCT c.{_quote(col)}) AS {_quote(f'{p}n_unique_{col}_life')}")
            for w in id_windows:
                cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
                agg_cols.append(
                    f"count(DISTINCT c.{_quote(col)}) FILTER (WHERE {cond}) AS {_quote(f'{p}n_unique_{col}_{w}d')}"
                )

        # Single-pass grouped CTE directly over ex JOIN child (no materialized join CTE)
        ctes.append(
            f"a{idx} AS (\n"
            f"  SELECT ex.row_id AS row_id,\n    "
            + ",\n    ".join(agg_cols)
            + f"\n  FROM ex\n"
            f"  JOIN {_quote(cname)} c\n"
            f"    ON c.{_quote(link)} = ex.entity_key\n"
            f"    AND {t_ref} < ex.seed_time\n"
            f"  GROUP BY ex.row_id\n)"
        )
        joins.append(f"LEFT JOIN a{idx} ON a{idx}.row_id = ex.row_id")

        life_cnt_expr = f"coalesce(a{idx}.{_quote(f'{p}life_count')}, 0)"
        for nm in (f"{p}life_count", f"{p}life_active_days"):
            if _register_name(nm):
                selects.append(f"coalesce(a{idx}.{_quote(nm)}, 0) AS {_quote(nm)}")

        for nm in (f"{p}days_since_last", f"{p}days_since_first", f"{p}active_span_days"):
            if _register_name(nm):
                selects.append(f"a{idx}.{_quote(nm)} AS {_quote(nm)}")

        mean_gap_expr = (
            f"a{idx}.{_quote(f'{p}active_span_days')} / nullif(CAST({life_cnt_expr} AS DOUBLE) - 1.0, 0.0)"
        )
        if _register_name(f"{p}mean_gap_days"):
            selects.append(f"{mean_gap_expr} AS {_quote(f'{p}mean_gap_days')}")
        if _register_name(f"{p}recency_to_gap_ratio"):
            selects.append(
                f"a{idx}.{_quote(f'{p}days_since_last')} / nullif({mean_gap_expr}, 0.0) "
                f"AS {_quote(f'{p}recency_to_gap_ratio')}"
            )

        for w in windows:
            for nm in (f"{p}count_{w}d", f"{p}active_days_{w}d"):
                if _register_name(nm):
                    selects.append(f"coalesce(a{idx}.{_quote(nm)}, 0) AS {_quote(nm)}")
            share_nm = f"{p}share_of_life_{w}d"
            if _register_name(share_nm):
                selects.append(
                    f"CAST(coalesce(a{idx}.{_quote(counted[w])}, 0) AS DOUBLE) "
                    f"/ nullif(CAST({life_cnt_expr} AS DOUBLE), 0.0) AS {_quote(share_nm)}"
                )

        # Non-overlapping period-over-period velocity ([0, W] vs [W, 2W])
        for w in velocity_windows:
            cur_e = f"CAST(coalesce(a{idx}.{_quote(counted[w])}, 0) AS DOUBLE)"
            prv_e = f"CAST(coalesce(a{idx}.{_quote(prev_counted[w])}, 0) AS DOUBLE)"
            vr_nm = f"{p}vel_ratio_{w}d"
            if _register_name(vr_nm):
                selects.append(f"({cur_e} + 0.5) / ({prv_e} + 0.5) AS {_quote(vr_nm)}")
            vd_nm = f"{p}vel_diff_{w}d"
            if _register_name(vd_nm):
                selects.append(f"({cur_e} - {prv_e}) AS {_quote(vd_nm)}")

        # Rate ratios across consecutive window pairs
        for small, large in zip(windows, windows[1:]):
            nm = f"{p}trend_{small}d_vs_{large}d"
            if _register_name(nm):
                num_expr = f"coalesce(a{idx}.{_quote(counted[small])}, 0)"
                den_expr = f"(coalesce(a{idx}.{_quote(counted[large])}, 0) * {small}.0 / {large}.0)"
                selects.append(f"CAST({num_expr} AS DOUBLE) / nullif({den_expr}, 0) AS {_quote(nm)}")

        # Numeric selections (preserving unknown-vs-zero sum distinction)
        for col in num_cols:
            life_sum_nm = f"{p}sum_{col}_life"
            life_sum_expr = (
                f"CASE WHEN {life_cnt_expr} = 0 THEN 0.0 ELSE a{idx}.{_quote(life_sum_nm)} END"
            )
            if _register_name(life_sum_nm):
                selects.append(f"{life_sum_expr} AS {_quote(life_sum_nm)}")
            for suffix in ("mean", "min", "max", "std"):
                nm = f"{p}{suffix}_{col}_life"
                if _register_name(nm):
                    selects.append(f"a{idx}.{_quote(nm)} AS {_quote(nm)}")
            last_nm = f"{p}last_{col}"
            if _register_name(last_nm):
                selects.append(f"a{idx}.{_quote(last_nm)} AS {_quote(last_nm)}")
            for w in windows:
                sum_nm = f"{p}sum_{col}_{w}d"
                w_cnt_e = f"coalesce(a{idx}.{_quote(counted[w])}, 0)"
                if _register_name(sum_nm):
                    selects.append(
                        f"CASE WHEN {w_cnt_e} = 0 THEN 0.0 ELSE a{idx}.{_quote(sum_nm)} END AS {_quote(sum_nm)}"
                    )
                mean_nm = f"{p}mean_{col}_{w}d"
                if _register_name(mean_nm):
                    selects.append(f"a{idx}.{_quote(mean_nm)} AS {_quote(mean_nm)}")
            for w in recent_shift_windows:
                shift_nm = f"{p}mean_shift_{col}_{w}d"
                if _register_name(shift_nm):
                    selects.append(
                        f"(a{idx}.{_quote(f'{p}mean_{col}_{w}d')} - a{idx}.{_quote(f'{p}mean_{col}_life')}) "
                        f"AS {_quote(shift_nm)}"
                    )
                sshare_nm = f"{p}sum_share_{col}_{w}d"
                if _register_name(sshare_nm):
                    w_sum_e = (
                        f"CASE WHEN coalesce(a{idx}.{_quote(counted[w])}, 0) = 0 "
                        f"THEN 0.0 ELSE a{idx}.{_quote(f'{p}sum_{col}_{w}d')} END"
                    )
                    selects.append(f"({w_sum_e}) / nullif(({life_sum_expr}), 0.0) AS {_quote(sshare_nm)}")

        # Boolean selections
        for col in bool_cols:
            for nm in (f"{p}share_{col}_life", f"{p}last_{col}"):
                if _register_name(nm):
                    selects.append(f"a{idx}.{_quote(nm)} AS {_quote(nm)}")
            for w in windows:
                nm = f"{p}share_{col}_{w}d"
                if _register_name(nm):
                    selects.append(f"a{idx}.{_quote(nm)} AS {_quote(nm)}")

        # Categorical selections
        for col in cat_cols:
            nu_nm = f"{p}n_unique_{col}_life"
            if _register_name(nu_nm):
                selects.append(f"coalesce(a{idx}.{_quote(nu_nm)}, 0) AS {_quote(nu_nm)}")
            div_nm = f"{p}diversity_{col}_life"
            if _register_name(div_nm):
                selects.append(
                    f"CAST(coalesce(a{idx}.{_quote(nu_nm)}, 0) AS DOUBLE) "
                    f"/ nullif(CAST({life_cnt_expr} AS DOUBLE), 0.0) AS {_quote(div_nm)}"
                )
            for nm in (f"{p}mode_{col}_life", f"{p}last_{col}"):
                if _register_name(nm):
                    selects.append(f"a{idx}.{_quote(nm)} AS {_quote(nm)}")
            for w in recent_shift_windows:
                wnu_nm = f"{p}n_unique_{col}_{w}d"
                if _register_name(wnu_nm):
                    selects.append(f"coalesce(a{idx}.{_quote(wnu_nm)}, 0) AS {_quote(wnu_nm)}")

        # ID selections
        for col in id_cols:
            nu_nm = f"{p}n_unique_{col}_life"
            if _register_name(nu_nm):
                selects.append(f"coalesce(a{idx}.{_quote(nu_nm)}, 0) AS {_quote(nu_nm)}")
            div_nm = f"{p}diversity_{col}_life"
            if _register_name(div_nm):
                selects.append(
                    f"CAST(coalesce(a{idx}.{_quote(nu_nm)}, 0) AS DOUBLE) "
                    f"/ nullif(CAST({life_cnt_expr} AS DOUBLE), 0.0) AS {_quote(div_nm)}"
                )
            for w in id_windows:
                wnu_nm = f"{p}n_unique_{col}_{w}d"
                if _register_name(wnu_nm):
                    selects.append(f"coalesce(a{idx}.{_quote(wnu_nm)}, 0) AS {_quote(wnu_nm)}")

        # Depth-2: parent_of_child (single-pass join over pre-cutoff history + bounded popularity stats)
        parent_table_counts = Counter(pi["table"] for pi in child.get("parents", ()))
        for p_idx, parent_info in enumerate(child.get("parents", ())):
            other_link = parent_info["link"]
            pname = parent_info["table"]
            pkey = parent_info["key"]
            ptime = parent_info.get("time")
            pnums: list[str] = list(parent_info.get("numbers", ()))
            pcats: list[str] = list(parent_info.get("categories", ()))
            q = f"{p}{other_link}__{pname}__" if parent_table_counts[pname] > 1 else f"{p}{pname}__"

            d2_aggs: list[str] = []
            d2_selects: list[tuple[str, str]] = []  # (alias, outer_sql_expr)
            d2 = f"d{idx}_{p_idx}"

            ps_join = ""
            if include_depth2_stats:
                ps = f"ps{idx}_{p_idx}"
                ctes.append(
                    f"{ps} AS (\n"
                    f"  SELECT s.seed_time, c.{_quote(other_link)} AS parent_key, count(*) AS rows_n,"
                    f" count(DISTINCT c.{_quote(link)}) AS entities_n\n"
                    f"  FROM seeds s\n"
                    f"  JOIN {_quote(cname)} c\n"
                    f"    ON c.{_quote(time_col)} < s.seed_time\n"
                    f"    AND c.{_quote(time_col)} >= s.seed_time - INTERVAL {int(pop_window)} DAYS\n"
                    f"  WHERE c.{_quote(other_link)} IS NOT NULL\n"
                    f"  GROUP BY s.seed_time, c.{_quote(other_link)}\n)"
                )
                ps_join = (
                    f"\n  LEFT JOIN {ps} ON {ps}.seed_time = ex.seed_time "
                    f"AND {ps}.parent_key = c.{_quote(other_link)}"
                )
                pop_cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(pop_window)} DAYS"
                for stat in ("rows", "entities"):
                    for agg, fn in (("mean", "avg"), ("max", "max")):
                        nm = f"{q}{agg}_{stat}_{pop_window}d"
                        if _register_name(nm):
                            d2_aggs.append(
                                f"{fn}(CAST({ps}.{stat}_n AS DOUBLE)) FILTER (WHERE {pop_cond}) AS {_quote(nm)}"
                            )
                            d2_selects.append((nm, f"{d2}.{_quote(nm)}"))

            pt_join = ""
            if pnums or pcats:
                pt_join = f"\n  LEFT JOIN {_quote(pname)} pt ON pt.{_quote(pkey)} = c.{_quote(other_link)}"
                if ptime:
                    pt_join += f" AND pt.{_quote(ptime)} < ex.seed_time"

            for c in pnums:
                p_val = f"TRY_CAST(pt.{_quote(c)} AS DOUBLE)"
                tie = _tie_expr(t_ref, k_ref, f"pt.{_quote(c)}")
                sum_life_nm = f"{q}sum_{c}_life"
                has_sum_life = _register_name(sum_life_nm) is not None
                if has_sum_life:
                    d2_aggs.append(f"sum({p_val}) AS {_quote(sum_life_nm)}")
                    sum_life_outer = (
                        f"CASE WHEN {life_cnt_expr} = 0 THEN 0.0 ELSE {d2}.{_quote(sum_life_nm)} END"
                    )
                    d2_selects.append((sum_life_nm, sum_life_outer))
                for suffix, fn in (("mean", "avg"), ("min", "min"), ("max", "max")):
                    nm = f"{q}{suffix}_{c}_life"
                    if _register_name(nm):
                        d2_aggs.append(f"{fn}({p_val}) AS {_quote(nm)}")
                        d2_selects.append((nm, f"{d2}.{_quote(nm)}"))
                last_nm = f"{q}last_{c}"
                if _register_name(last_nm):
                    d2_aggs.append(f"arg_max({p_val}, {tie}) AS {_quote(last_nm)}")
                    d2_selects.append((last_nm, f"{d2}.{_quote(last_nm)}"))
                for w in windows:
                    cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
                    w_cnt_e = f"coalesce(a{idx}.{_quote(counted[w])}, 0)"
                    wsum_nm = f"{q}sum_{c}_{w}d"
                    if _register_name(wsum_nm):
                        d2_aggs.append(f"sum({p_val}) FILTER (WHERE {cond}) AS {_quote(wsum_nm)}")
                        d2_selects.append(
                            (wsum_nm, f"CASE WHEN {w_cnt_e} = 0 THEN 0.0 ELSE {d2}.{_quote(wsum_nm)} END")
                        )
                    wmean_nm = f"{q}mean_{c}_{w}d"
                    if _register_name(wmean_nm):
                        d2_aggs.append(f"avg({p_val}) FILTER (WHERE {cond}) AS {_quote(wmean_nm)}")
                        d2_selects.append((wmean_nm, f"{d2}.{_quote(wmean_nm)}"))
                if has_sum_life:
                    for w in recent_shift_windows:
                        wsum_nm = f"{q}sum_{c}_{w}d"
                        ss_nm = f"{q}sum_share_{c}_{w}d"
                        if _register_name(ss_nm):
                            w_cnt_e = f"coalesce(a{idx}.{_quote(counted[w])}, 0)"
                            w_sum_e = f"CASE WHEN {w_cnt_e} = 0 THEN 0.0 ELSE {d2}.{_quote(wsum_nm)} END"
                            life_sum_e = (
                                f"CASE WHEN {life_cnt_expr} = 0 THEN 0.0 ELSE {d2}.{_quote(sum_life_nm)} END"
                            )
                            d2_selects.append((ss_nm, f"({w_sum_e}) / nullif(({life_sum_e}), 0.0)"))

            for c in pcats:
                p_str = f"CAST(pt.{_quote(c)} AS VARCHAR)"
                tie = _tie_expr(t_ref, k_ref, f"pt.{_quote(c)}")
                nu_nm = f"{q}n_unique_{c}_life"
                if _register_name(nu_nm):
                    d2_aggs.append(f"count(DISTINCT pt.{_quote(c)}) AS {_quote(nu_nm)}")
                    d2_selects.append((nu_nm, f"coalesce({d2}.{_quote(nu_nm)}, 0)"))
                last_nm = f"{q}last_{c}"
                if _register_name(last_nm):
                    d2_aggs.append(f"arg_max({p_str}, {tie}) AS {_quote(last_nm)}")
                    d2_selects.append((last_nm, f"{d2}.{_quote(last_nm)}"))

            if d2_aggs:
                ctes.append(
                    f"{d2} AS (\n"
                    f"  SELECT ex.row_id AS row_id,\n    "
                    + ",\n    ".join(d2_aggs)
                    + f"\n  FROM ex\n"
                    f"  JOIN {_quote(cname)} c\n"
                    f"    ON c.{_quote(link)} = ex.entity_key\n"
                    f"    AND {t_ref} < ex.seed_time"
                    f"{ps_join}{pt_join}\n"
                    f"  GROUP BY ex.row_id\n)"
                )
                joins.append(f"LEFT JOIN {d2} ON {d2}.row_id = ex.row_id")
                for alias_name, outer_expr in d2_selects:
                    selects.append(f"{outer_expr} AS {_quote(alias_name)}")

    head = ["ex.row_id AS row_id"]
    return (
        "WITH\n"
        + ",\n".join(ctes)
        + "\nSELECT\n  "
        + ",\n  ".join(head + selects)
        + "\nFROM ex\n"
        + "\n".join(joins)
    )


def _execute_dfs_sql(
    snap: Snapshot,
    examples_keyed: pd.DataFrame,
    plan: dict[str, Any],
    *,
    threads: int | None = None,
) -> pd.DataFrame:
    """Execute the compiled DFS SQL point-in-time on one reusable DuckDB connection with bounded cutoff batching."""
    sql = _build_duckdb_dfs_sql(plan)
    unique_cutoffs = sorted(pd.Timestamp(c) for c in examples_keyed["seed_time"].dropna().unique())
    n_threads = threads if threads is not None else min(max(1, os.cpu_count() or 4), 16)

    con = duckdb.connect(config={"enable_external_access": False, "threads": int(n_threads)})
    try:
        # Attach sanitized DataFrames as DuckDB views once (zero-copy for scalar tables!)
        registered_refs: list[pd.DataFrame] = []
        for name in snap.spec.feature_tables():
            safe_df = sanitize_frame_for_duckdb(snap.frames[name])
            registered_refs.append(safe_df)
            con.register(name, safe_df)
        con.execute("SET lock_configuration = true")

        if len(unique_cutoffs) > 1 and (
            len(unique_cutoffs) > CUTOFF_BATCH_SIZE or len(examples_keyed) > MAX_BATCH_EXAMPLE_ROWS
        ):
            # Pack cutoffs into memory-bounded batches respecting both CUTOFF_BATCH_SIZE and MAX_BATCH_EXAMPLE_ROWS
            cutoff_counts = examples_keyed["seed_time"].value_counts().to_dict()
            batches: list[list[pd.Timestamp]] = []
            cur_batch: list[pd.Timestamp] = []
            cur_rows = 0
            for ts in unique_cutoffs:
                c_rows = int(cutoff_counts.get(ts, 0))
                if cur_batch and (
                    len(cur_batch) >= CUTOFF_BATCH_SIZE or cur_rows + c_rows > MAX_BATCH_EXAMPLE_ROWS
                ):
                    batches.append(cur_batch)
                    cur_batch = []
                    cur_rows = 0
                cur_batch.append(ts)
                cur_rows += c_rows
            if cur_batch:
                batches.append(cur_batch)

            parts: list[pd.DataFrame] = []
            for batch_list in batches:
                batch_set = set(batch_list)
                ex_batch = examples_keyed[examples_keyed["seed_time"].isin(batch_set)].reset_index(drop=True)
                con.register("examples", ex_batch)
                parts.append(con.execute(sql).df())
            nat_ex = examples_keyed[examples_keyed["seed_time"].isna()].reset_index(drop=True)
            if len(nat_ex) > 0:
                con.register("examples", nat_ex)
                parts.append(con.execute(sql).df())
            out = pd.concat(parts, ignore_index=True) if parts else examples_keyed[["row_id"]].copy()
        else:
            con.register("examples", examples_keyed)
            out = con.execute(sql).df()
    finally:
        con.close()

    out = out.set_index("row_id").reindex(examples_keyed["row_id"]).reset_index()
    for col in out.columns[1:]:
        s = out[col]
        if is_numeric_dtype(s) and not is_bool_dtype(s):
            arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
            if np.isinf(arr).any():
                out[col] = np.where(np.isinf(arr), np.nan, arr)
    return out


def _feature_priority_tier(col: str) -> int:
    """Priority tier for ``max_features`` pruning (1 = highest signal, 2 = core, 3 = secondary)."""
    low = col.lower()
    parts = low.split("__")
    tail = parts[-1]
    is_d2 = len(parts) >= 3

    # Tier 3: secondary extremes, dispersion, and modes
    if tail.startswith(("min_", "max_", "std_", "mode_")) and not (is_d2 and ("rows_" in tail or "entities_" in tail)):
        return 3

    # Tier 1: recency, lifetime cadence, velocity/momentum, last values, depth-2 sums/means, lifetime numeric sums/means
    if tail in (
        "days_since_last",
        "days_since_first",
        "active_span_days",
        "mean_gap_days",
        "recency_to_gap_ratio",
        "life_count",
        "life_active_days",
    ):
        return 1
    if tail.startswith(("vel_ratio_", "vel_diff_", "trend_", "share_of_life_", "sum_share_", "mean_shift_", "last_")):
        return 1
    if is_d2 and tail.startswith(("sum_", "mean_")):
        return 1
    if tail.startswith(("sum_", "mean_")) and tail.endswith("_life"):
        return 1
    # Direct entity lookup attributes (e.g., customer__age, product__price)
    if len(parts) == 2 and parts[0] != "seed" and not tail.startswith(
        ("count_", "active_days_", "n_unique_", "diversity_", "share_", "sum_", "mean_")
    ):
        return 1

    # Tier 2: windowed counts, active days, windowed numerics, diversity/n_unique, shares, calendar
    return 2


def _feature_corr_rank(col: str) -> tuple[int, int, str]:
    """Deterministic preference order so canonical features win correlation ties over derivatives."""
    tier = _feature_priority_tier(col)
    tail = col.lower().split("__")[-1]
    subrank = 50
    if tail in ("days_since_last", "life_count"):
        subrank = 0
    elif tail.startswith(("sum_", "mean_", "count_")):
        subrank = 10
    elif tail in ("mean_gap_days", "recency_to_gap_ratio", "days_since_first"):
        subrank = 20
    elif tail.startswith(("vel_ratio_", "trend_", "last_", "share_of_life_", "sum_share_", "mean_shift_")):
        subrank = 25
    elif tail in ("life_active_days", "active_span_days") or tail.startswith("active_days_"):
        subrank = 40
    return (tier, subrank, col)


def clean_dfs_features(
    features: pd.DataFrame,
    *,
    train_count: int,
    max_features: int | None = None,
    corr_threshold: float = CORR_THRESHOLD,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Train-only cleanup (all-null, constant, |corr|>0.98 twins, and priority-tiered budget cap)."""
    candidates = [c for c in features.columns if c != "row_id"]
    if not candidates or train_count <= 0:
        return features[["row_id"]].copy(), {}

    train = features.iloc[:train_count][candidates]
    dropped: dict[str, str] = {}

    for col in candidates:
        values = train[col]
        if is_nested_column(values):
            dropped[col] = "nested-unhashable"
            continue
        if values.isna().all():
            dropped[col] = "all-null-in-train"
        elif values.nunique(dropna=False) <= 1:
            dropped[col] = "constant-in-train"

    numeric = [c for c in candidates if c not in dropped and is_numeric_dtype(train[c])]
    if len(numeric) > 1 and len(train) >= 10:
        # Prefer higher coverage + canonical primary features so dense lifetime signals never lose to sparse windows
        cov_map = {c: float(train[c].notna().mean()) for c in numeric}
        numeric_ordered = sorted(
            numeric,
            key=lambda c: (-round(cov_map[c], 2), *_feature_corr_rank(c)),
        )
        sample = train[numeric_ordered]
        if len(sample) > CORR_SAMPLE:
            sample = sample.sample(CORR_SAMPLE, random_state=seed)
        corr = sample.astype(float).corr(min_periods=10).abs().to_numpy()
        kept_idx: list[int] = []
        for j, col in enumerate(numeric_ordered):
            twin = next(
                (
                    i
                    for i in kept_idx
                    if np.isfinite(corr[i, j])
                    and corr[i, j] > corr_threshold
                    and abs(cov_map[numeric_ordered[i]] - cov_map[col]) <= 0.15
                ),
                None,
            )
            if twin is None:
                kept_idx.append(j)
            else:
                dropped[col] = f"correlated>{corr_threshold}:{numeric_ordered[twin]}"

    remaining = [c for c in candidates if c not in dropped]

    if max_features is not None and max_features <= 0:
        for col in remaining:
            dropped[col] = "column-budget>0"
        remaining = []
    elif max_features is not None and len(remaining) > max_features:
        scores: list[tuple[int, float, int, str]] = []
        for col in remaining:
            s = train[col]
            tier = _feature_priority_tier(col)
            coverage = float(s.notna().mean())
            is_num = 1 if is_numeric_dtype(s) else 0
            nunique = int(s.nunique(dropna=True))
            score = coverage * 10.0 + min(nunique, 100) / 100.0 + (0.25 if is_num else 0.0)
            scores.append((tier, -score, -is_num, col))
        scores.sort()
        keep_set = {col for _, _, _, col in scores[:max_features]}
        for col in remaining:
            if col not in keep_set:
                dropped[col] = f"column-budget>{max_features}"
        remaining = [c for c in remaining if c in keep_set]

    return features[["row_id", *remaining]].copy(), dropped


SUPERVISED_COMPACT_MAX_ROWS = 200_000
SUPERVISED_COMPACT_CORR_THRESHOLD = 0.995


def select_compact_features_supervised(
    features: pd.DataFrame,
    train_y: np.ndarray | pd.Series,
    *,
    train_count: int,
    task_kind: str = "binary",
    max_features: int = V3_COMPACT_MAX_FEATURES,
    corr_threshold: float = SUPERVISED_COMPACT_CORR_THRESHOLD,
    max_fit_rows: int = SUPERVISED_COMPACT_MAX_ROWS,
    seed: int = 0,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Strictly train-only supervised compact selector for FM/API budgets (default ``<= 80`` cols).

    1. Drops nested, all-null-in-train, and constant-in-train columns using ``features.iloc[:train_count]``.
    2. Fits a fast, shallow LightGBM (``n_estimators=150, num_leaves=31, subsample=0.8`` on at most
       ``max_fit_rows=200k`` training rows, ``random_state=seed``) strictly on the training split.
    3. Ranks columns by LightGBM ``gain`` importance (breaking ties deterministically by coverage & name),
       deduplicates near-identical numeric columns (``|corr| > 0.995`` on a training sample), and keeps
       at most ``max_features`` columns. Never reads validation or test rows/labels.
    """
    candidates = [c for c in features.columns if c != "row_id"]
    if not candidates or train_count <= 0:
        return features[["row_id"]].copy(), {}

    y_all = np.asarray(train_y, dtype=np.float64)[:train_count]
    if len(y_all) != train_count:
        raise ValueError(
            f"train_y length ({len(y_all)}) must be >= train_count ({train_count})."
        )

    train = features.iloc[:train_count][candidates]
    dropped: dict[str, str] = {}

    for col in candidates:
        values = train[col]
        if is_nested_column(values):
            dropped[col] = "nested-unhashable"
            continue
        if values.isna().all():
            dropped[col] = "all-null-in-train"
        elif values.nunique(dropna=False) <= 1:
            dropped[col] = "constant-in-train"

    remaining = [c for c in candidates if c not in dropped]
    if max_features <= 0:
        for col in remaining:
            dropped[col] = "supervised-budget>0"
        return features[["row_id"]].copy(), dropped
    if not remaining:
        return features[["row_id"]].copy(), dropped

    valid_mask = np.isfinite(y_all)
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) < 20:
        return clean_dfs_features(features[["row_id", *remaining]], train_count=train_count, max_features=max_features, seed=seed)

    y_valid = y_all[valid_idx]
    if task_kind == "binary":
        y_valid_bin = (y_valid > 0).astype(int)
        degenerate_y = int(np.unique(y_valid_bin).size) < 2
    else:
        degenerate_y = float(np.nanstd(y_valid)) <= 1e-12

    if degenerate_y:
        return clean_dfs_features(features[["row_id", *remaining]], train_count=train_count, max_features=max_features, seed=seed)

    rng = np.random.default_rng(seed)
    if len(valid_idx) > max_fit_rows:
        fit_idx = np.sort(rng.choice(valid_idx, size=max_fit_rows, replace=False))
    else:
        fit_idx = valid_idx

    X_fit_dict: dict[str, Any] = {}
    for col in remaining:
        s = train[col].iloc[fit_idx]
        if is_numeric_dtype(s) or is_bool_dtype(s):
            arr = s.to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            X_fit_dict[col] = arr.astype(np.float32)
        else:
            cats = pd.Index(sorted(s.dropna().astype(str).unique()))
            X_fit_dict[col] = pd.Categorical(s.astype("string"), categories=cats)
    X_fit = pd.DataFrame(X_fit_dict)
    y_fit = (y_all[fit_idx] > 0).astype(int) if task_kind == "binary" else y_all[fit_idx]

    import lightgbm as lgb

    lgb_params: dict[str, Any] = {
        "n_estimators": 150,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "min_child_samples": min(50, max(5, len(fit_idx) // 20)),
        "random_state": int(seed),
        "n_jobs": int(n_jobs),
        "verbose": -1,
    }
    if task_kind == "binary":
        model = lgb.LGBMClassifier(**lgb_params)
    else:
        model = lgb.LGBMRegressor(objective="l1", **lgb_params)
    model.fit(X_fit, y_fit)

    gains = np.asarray(model.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    cov_map = {col: float(train[col].iloc[fit_idx].notna().mean()) for col in remaining}
    ranked = sorted(
        remaining,
        key=lambda c: (-float(gains[remaining.index(c)]), -round(cov_map[c], 3), c),
    )

    # Deduplicate near-identical numeric columns strictly on train sample
    numeric_ranked = [c for c in ranked if is_numeric_dtype(train[c]) and not is_bool_dtype(train[c])]
    corr_map: dict[str, int] = {c: i for i, c in enumerate(numeric_ranked)}
    corr_mat: np.ndarray | None = None
    if len(numeric_ranked) > 1 and len(fit_idx) >= 10:
        sample_idx = fit_idx
        if len(sample_idx) > CORR_SAMPLE:
            sample_idx = np.sort(rng.choice(sample_idx, size=CORR_SAMPLE, replace=False))
        num_sample = pd.DataFrame({
            c: train[c].iloc[sample_idx].to_numpy(dtype=np.float64, na_value=np.nan)
            for c in numeric_ranked
        })
        corr_mat = num_sample.corr(min_periods=10).abs().to_numpy()

    kept: list[str] = []
    kept_num_idx: list[int] = []
    for col in ranked:
        if len(kept) >= max_features:
            dropped[col] = f"supervised-budget>{max_features}"
            continue
        if corr_mat is not None and col in corr_map:
            j = corr_map[col]
            twin = next(
                (
                    i
                    for i in kept_num_idx
                    if np.isfinite(corr_mat[i, j])
                    and corr_mat[i, j] > corr_threshold
                    and abs(cov_map[numeric_ranked[i]] - cov_map[col]) <= 0.15
                ),
                None,
            )
            if twin is not None:
                dropped[col] = f"correlated>{corr_threshold}:{numeric_ranked[twin]}"
                continue
            kept_num_idx.append(j)
        kept.append(col)

    return features[["row_id", *kept]].copy(), dropped


def _build_duckdb_dfs_v1_sql(plan: dict[str, Any]) -> str:
    """Compile legacy v1 DFS SQL (fixed 7/28/90d windows, pre-filtered 90d scan, mean-only depth-2)."""
    windows: list[int] = list(plan["windows"])
    W = windows[-1]
    entity_key: str = plan["entity_key"]
    calendar: list[str] = list(plan.get("calendar", ()))
    children: list[dict[str, Any]] = list(plan.get("children", ()))
    lookups: list[dict[str, Any]] = list(plan.get("entity_lookups", ()))
    used_out: set[str] = set(plan.get("caller_columns", ())) | {"row_id", entity_key}
    include_d2 = bool(plan.get("include_depth2_stats", True))

    ctes = [
        f"ex AS (SELECT row_id, {_quote(entity_key)} AS entity_key, seed_time FROM examples)",
        "seeds AS (SELECT DISTINCT seed_time FROM ex)",
    ]
    joins: list[str] = []
    selects: list[str] = []

    def _reg(name: str) -> str | None:
        if name in used_out or not SAFE_COL_RE.match(name):
            return None
        used_out.add(name)
        return name

    for cal in calendar:
        if cal == "day_of_week" and _reg("seed__day_of_week"):
            selects.append('dayofweek(ex.seed_time) AS "seed__day_of_week"')
        elif cal == "month" and _reg("seed__month"):
            selects.append('month(ex.seed_time) AS "seed__month"')

    for l_idx, lkp in enumerate(lookups):
        tname = lkp["table"]
        cols = [c for c in lkp.get("columns", ()) if _reg(f"{tname}__{c}")]
        if cols:
            alias = f"lk{l_idx}"
            joins.append(
                f"LEFT JOIN {_quote(tname)} {alias} ON {alias}.{_quote(lkp.get('key') or entity_key)} = ex.entity_key"
            )
            for c in cols:
                selects.append(f"{alias}.{_quote(c)} AS {_quote(f'{tname}__{c}')}")

    child_table_counts = Counter(ch["table"] for ch in children)
    for idx, child in enumerate(children):
        cname = child["table"]
        link = child["link"]
        time_col = child["time"]
        col_types: dict[str, str] = child["columns"]
        p = f"{cname}__{link}__" if child_table_counts[cname] > 1 else f"{cname}__"
        parent_table_counts = Counter(pi["table"] for pi in child.get("parents", ()))
        t_ref = f"c.{_quote(time_col)}"

        agg_cols: list[str] = [
            f"(epoch_us(max(ex.seed_time)) - epoch_us(max({t_ref}))) / 86400000000.0 AS {_quote(f'{p}days_since_last')}",
            f"(epoch_us(max(ex.seed_time)) - epoch_us(min({t_ref}))) / 86400000000.0 AS {_quote(f'{p}days_since_first_{W}d')}",
        ]
        counted: dict[int, str] = {}
        for w in windows:
            cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
            cnt_name = f"{p}count_{w}d"
            counted[w] = cnt_name
            agg_cols.append(f"count(*) FILTER (WHERE {cond}) AS {_quote(cnt_name)}")
            agg_cols.append(
                f"count(DISTINCT CAST({t_ref} AS DATE)) FILTER (WHERE {cond}) AS {_quote(f'{p}active_days_{w}d')}"
            )

        num_cols = sorted(c for c, k in col_types.items() if k == "number")
        bool_cols = sorted(c for c, k in col_types.items() if k == "boolean")
        cat_cols = sorted(c for c, k in col_types.items() if k == "category")
        id_cols = sorted(c for c, k in col_types.items() if k == "id")

        for col in num_cols:
            c_val = f"TRY_CAST(c.{_quote(col)} AS DOUBLE)"
            for w in windows:
                cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
                agg_cols.append(f"sum({c_val}) FILTER (WHERE {cond}) AS {_quote(f'{p}sum_{col}_{w}d')}")
                agg_cols.append(f"avg({c_val}) FILTER (WHERE {cond}) AS {_quote(f'{p}mean_{col}_{w}d')}")
            agg_cols.append(f"min({c_val}) AS {_quote(f'{p}min_{col}_{W}d')}")
            agg_cols.append(f"max({c_val}) AS {_quote(f'{p}max_{col}_{W}d')}")
            agg_cols.append(f"stddev_samp({c_val}) AS {_quote(f'{p}std_{col}_{W}d')}")
        for col in bool_cols:
            b_val = f"TRY_CAST(c.{_quote(col)} AS DOUBLE)"
            for w in windows:
                cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
                agg_cols.append(f"avg({b_val}) FILTER (WHERE {cond}) AS {_quote(f'{p}share_{col}_{w}d')}")
        for col in cat_cols + id_cols:
            agg_cols.append(f"count(DISTINCT c.{_quote(col)}) AS {_quote(f'{p}n_unique_{col}_{W}d')}")

        ctes.append(
            f"a{idx} AS (\n  SELECT ex.row_id AS row_id, "
            + ", ".join(agg_cols)
            + f"\n  FROM ex JOIN {_quote(cname)} c ON c.{_quote(link)} = ex.entity_key"
            f"\n    AND {t_ref} < ex.seed_time AND {t_ref} >= ex.seed_time - INTERVAL {int(W)} DAYS"
            f"\n  GROUP BY ex.row_id\n)"
        )
        joins.append(f"LEFT JOIN a{idx} ON a{idx}.row_id = ex.row_id")

        for w in windows:
            for nm in (f"{p}count_{w}d", f"{p}active_days_{w}d"):
                if _reg(nm):
                    selects.append(f"coalesce(a{idx}.{_quote(nm)}, 0) AS {_quote(nm)}")
        for nm in (f"{p}days_since_last", f"{p}days_since_first_{W}d"):
            if _reg(nm):
                selects.append(f"a{idx}.{_quote(nm)} AS {_quote(nm)}")
        for small, large in zip(windows, windows[1:]):
            nm = f"{p}trend_{small}d_vs_{large}d"
            if _reg(nm):
                selects.append(
                    f"CAST(coalesce(a{idx}.{_quote(counted[small])}, 0) AS DOUBLE) "
                    f"/ nullif(coalesce(a{idx}.{_quote(counted[large])}, 0) * {small}.0 / {large}.0, 0) AS {_quote(nm)}"
                )
        for col in num_cols:
            for w in windows:
                sum_nm = f"{p}sum_{col}_{w}d"
                if _reg(sum_nm):
                    selects.append(
                        f"CASE WHEN coalesce(a{idx}.{_quote(counted[w])}, 0) = 0 THEN 0.0 ELSE a{idx}.{_quote(sum_nm)} END AS {_quote(sum_nm)}"
                    )
                mean_nm = f"{p}mean_{col}_{w}d"
                if _reg(mean_nm):
                    selects.append(f"a{idx}.{_quote(mean_nm)} AS {_quote(mean_nm)}")
            for agg in ("min", "max", "std"):
                nm = f"{p}{agg}_{col}_{W}d"
                if _reg(nm):
                    selects.append(f"a{idx}.{_quote(nm)} AS {_quote(nm)}")
        for col in bool_cols:
            for w in windows:
                nm = f"{p}share_{col}_{w}d"
                if _reg(nm):
                    selects.append(f"a{idx}.{_quote(nm)} AS {_quote(nm)}")
        for col in cat_cols + id_cols:
            nu_nm = f"{p}n_unique_{col}_{W}d"
            if _reg(nu_nm):
                selects.append(f"coalesce(a{idx}.{_quote(nu_nm)}, 0) AS {_quote(nu_nm)}")

        for p_idx, pinfo in enumerate(child.get("parents", ())):
            other_link = pinfo["link"]
            pname = pinfo["table"]
            pkey = pinfo["key"]
            ptime = pinfo.get("time")
            pnums = list(pinfo.get("numbers", ()))
            q = f"{p}{other_link}__{pname}__" if parent_table_counts[pname] > 1 else f"{p}{pname}__"
            d2_aggs: list[str] = []
            d2_sels: list[tuple[str, str]] = []
            d2 = f"d{idx}_{p_idx}"
            ps_join = ""
            if include_d2:
                ps = f"ps{idx}_{p_idx}"
                ctes.append(
                    f"{ps} AS (SELECT s.seed_time, c.{_quote(other_link)} AS parent_key, count(*) AS rows_n, "
                    f"count(DISTINCT c.{_quote(link)}) AS entities_n FROM seeds s JOIN {_quote(cname)} c "
                    f"ON c.{_quote(time_col)} < s.seed_time AND c.{_quote(time_col)} >= s.seed_time - INTERVAL {int(W)} DAYS "
                    f"WHERE c.{_quote(other_link)} IS NOT NULL GROUP BY s.seed_time, c.{_quote(other_link)})"
                )
                ps_join = f" LEFT JOIN {ps} ON {ps}.seed_time = ex.seed_time AND {ps}.parent_key = c.{_quote(other_link)}"
                for stat in ("rows", "entities"):
                    for agg, fn in (("mean", "avg"), ("max", "max")):
                        nm = f"{q}{agg}_{stat}_{W}d"
                        if _reg(nm):
                            d2_aggs.append(f"{fn}(CAST({ps}.{stat}_n AS DOUBLE)) AS {_quote(nm)}")
                            d2_sels.append((nm, f"{d2}.{_quote(nm)}"))
            pt_join = ""
            if pnums:
                pt_join = f" LEFT JOIN {_quote(pname)} pt ON pt.{_quote(pkey)} = c.{_quote(other_link)}"
                if ptime:
                    pt_join += f" AND pt.{_quote(ptime)} < ex.seed_time"
                for c in pnums:
                    nm = f"{q}mean_{c}"
                    if _reg(nm):
                        d2_aggs.append(f"avg(TRY_CAST(pt.{_quote(c)} AS DOUBLE)) AS {_quote(nm)}")
                        d2_sels.append((nm, f"{d2}.{_quote(nm)}"))
            if d2_aggs:
                ctes.append(
                    f"{d2} AS (SELECT ex.row_id AS row_id, "
                    + ", ".join(d2_aggs)
                    + f" FROM ex JOIN {_quote(cname)} c ON c.{_quote(link)} = ex.entity_key"
                    f" AND {t_ref} < ex.seed_time AND {t_ref} >= ex.seed_time - INTERVAL {int(W)} DAYS"
                    f"{ps_join}{pt_join} GROUP BY ex.row_id)"
                )
                joins.append(f"LEFT JOIN {d2} ON {d2}.row_id = ex.row_id")
                for alias_name, outer_expr in d2_sels:
                    selects.append(f"{outer_expr} AS {_quote(alias_name)}")

    return (
        "WITH\n"
        + ",\n".join(ctes)
        + "\nSELECT\n  "
        + ",\n  ".join(["ex.row_id AS row_id", *selects])
        + "\nFROM ex\n"
        + "\n".join(joins)
    )


def _execute_dfs_v1_sql(
    snap: Snapshot,
    examples_keyed: pd.DataFrame,
    plan: dict[str, Any],
    *,
    threads: int | None = None,
) -> pd.DataFrame:
    sql = _build_duckdb_dfs_v1_sql(plan)
    n_threads = threads if threads is not None else min(max(1, os.cpu_count() or 4), 16)
    con = duckdb.connect(config={"enable_external_access": False, "threads": int(n_threads)})
    try:
        refs = []
        for name in snap.spec.feature_tables():
            safe_df = sanitize_frame_for_duckdb(snap.frames[name])
            refs.append(safe_df)
            con.register(name, safe_df)
        con.register("examples", examples_keyed)
        con.execute("SET lock_configuration = true")
        out = con.execute(sql).df()
    finally:
        con.close()
    out = out.set_index("row_id").reindex(examples_keyed["row_id"]).reset_index()
    for col in out.columns[1:]:
        s = out[col]
        if is_numeric_dtype(s) and not is_bool_dtype(s):
            arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
            if np.isinf(arr).any():
                out[col] = np.where(np.isinf(arr), np.nan, arr)
    return out


def build_dfs_features(
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    cutoff_column: str | None,
    time_columns: dict[str, str],
    key_columns: list[str],
    train_count: int,
    caller_columns: list[str] | tuple[str, ...] = (),
    max_features: int | None = None,
    windows: tuple[int, ...] | list[int] | None = None,
    threads: int | None = None,
    preset: str = "v3",
    compact: bool = False,
    compact_max_features: int = V3_COMPACT_MAX_FEATURES,
    train_y: np.ndarray | pd.Series | None = None,
    task_kind: str = "binary",
    entity_table: str | None = None,
    primary_keys: dict[str, str | None] | None = None,
    foreign_keys: dict[str, dict[str, str]] | None = None,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
    float32_output: bool | None = None,
    filter_target_names: bool = False,
) -> DfsBuildResult:
    """Fit a point-in-time DuckDB DFS plan on training rows and compute features for ``examples``.

    Set ``filter_target_names=True`` if feature tables may contain in-place target/label columns.

    Supported presets:
    - ``preset="v3"`` (default in ``v0.1.0``): schema-driven DuckDB DFS v3+ engine (multi-scale
      exponential decay, k-th recency & inter-event gaps, temporal entropy, macro normalization,
      2-hop bipartite ASOF message passing, peer/cohort context, calendar-drift guard,
      compact budgeting, and ``float32`` output).
    - ``preset="v2"`` (legacy ``v0.0.1``): hardened single-pass DuckDB DFS baseline (also exposed
      via :func:`toqan_ds.legacy.legacy_dfs`).
    - ``preset="v1"`` (legacy): original fixed-window baseline (``7/28/90d``, 90d pre-filter).
    """
    preset_norm = str(preset).strip().lower()
    if preset_norm not in ("v1", "v2", "v3"):
        raise ValueError(f"Unsupported DFS preset {preset!r}; expected one of 'v1', 'v2', 'v3'.")

    if preset_norm == "v3":
        return build_dfs_v3_features(
            examples,
            tables,
            cutoff_column=cutoff_column,
            time_columns=time_columns,
            key_columns=key_columns,
            train_count=train_count,
            caller_columns=caller_columns,
            max_features=max_features,
            compact=compact,
            compact_max_features=compact_max_features,
            train_y=train_y,
            task_kind=task_kind,
            entity_table=entity_table,
            primary_keys=primary_keys,
            foreign_keys=foreign_keys,
            windows=windows,
            threads=threads,
            memory_limit=memory_limit,
            temp_directory=temp_directory,
            float32_output=True if float32_output is None else bool(float32_output),
            entity_key_fn=_entity_key,
            profile_fn=partial(_profile_table_columns, filter_target_names=filter_target_names),
            find_children_fn=_find_child_tables,
            find_lookups_fn=_find_entity_lookup_tables,
            supervised_selector_fn=select_compact_features_supervised,
            result_cls=DfsBuildResult,
        )

    plan_ver = "toqan-dfs-v1" if preset_norm == "v1" else "toqan-dfs-v2"
    empty = DfsBuildResult(
        features=examples[["row_id"]].copy(),
        plan={"version": plan_ver, "kept_columns": [], "entity_key": None, "children": [], "entity_lookups": []},
        dropped={},
        spec=[],
    )
    if not tables or len(examples) == 0:
        return empty

    keys = [k for k in key_columns if k != cutoff_column]
    entity_key = _entity_key(examples, tables, time_columns, keys)
    if entity_key is None or entity_key not in examples.columns:
        return empty

    snap = Snapshot(
        infer_snapshot_spec(
            tables,
            dict(time_columns),
            key_columns=keys,
            primary_keys=primary_keys,
            foreign_keys=foreign_keys,
        ),
        dict(tables),
    )
    ex_keyed = pd.DataFrame({
        "row_id": examples["row_id"].to_numpy(),
        entity_key: examples[entity_key].to_numpy(),
        "seed_time": (
            _to_naive_timestamps(examples[cutoff_column])
            if cutoff_column and cutoff_column in examples.columns
            else pd.Timestamp(FIXED_CUTOFF)
        ),
    })

    train_cutoffs = sorted(pd.Timestamp(c) for c in ex_keyed["seed_time"].iloc[:train_count].dropna().unique())
    last_train_cutoff = train_cutoffs[-1] if train_cutoffs else None
    all_cutoffs = sorted(pd.Timestamp(c) for c in ex_keyed["seed_time"].dropna().unique())

    children_raw = _find_child_tables(snap, entity_key, entity_table=entity_table)
    lookups_raw = _find_entity_lookup_tables(snap, entity_key, entity_table=entity_table)
    if not children_raw and not lookups_raw:
        return empty

    if preset_norm == "v1":
        chosen_windows = (
            sorted({int(w) for w in windows if int(w) > 0})
            if windows is not None
            else list(BASE_WINDOWS_DAYS)
        )
    else:
        chosen_windows = _select_adaptive_windows(snap, children_raw, last_train_cutoff, override_windows=windows)

    if cutoff_column and all_cutoffs and not all(c.day == 1 for c in all_cutoffs):
        calendar = ["day_of_week", "month"]
    else:
        calendar = []

    entity_lookups_plan: list[dict[str, Any]] = []
    for lname in lookups_raw:
        tspec = snap.spec.tables[lname]
        reserved = {c for c in (tspec.key, tspec.time, *tspec.links) if c}
        col_types = _profile_table_columns(
            snap.frames[lname],
            reserved=reserved,
            time_col=None,
            cutoff=None,
            filter_target_names=filter_target_names,
        )
        if preset_norm == "v1":
            col_types = {c: k for c, k in col_types.items() if k != "list"}
        if col_types:
            entity_lookups_plan.append({
                "table": lname,
                "key": tspec.key or entity_key,
                "columns": sorted(col_types),
                "column_types": dict(sorted(col_types.items())),
            })

    children_plan: list[dict[str, Any]] = []
    for cname, link in children_raw:
        tspec = snap.spec.tables[cname]
        reserved = {c for c in (tspec.key, tspec.time, link, *tspec.links) if c}
        col_types = _profile_table_columns(
            snap.frames[cname],
            reserved=reserved,
            time_col=tspec.time,
            cutoff=last_train_cutoff,
            filter_target_names=filter_target_names,
        )
        # Drop nested list cols on child tables from depth-1 aggregations (kept on static lookups)
        col_types = {c: k for c, k in col_types.items() if k != "list"}

        parents_plan: list[dict[str, Any]] = []
        for other_link, pname in sorted(tspec.links.items()):
            if other_link == link:
                continue
            pspec = snap.spec.tables[pname]
            if not pspec.key:
                continue
            p_reserved = {c for c in (pspec.key, pspec.time, *pspec.links) if c}
            p_types = _profile_table_columns(
                snap.frames[pname],
                reserved=p_reserved,
                time_col=pspec.time,
                cutoff=last_train_cutoff if pspec.time else None,
                filter_target_names=filter_target_names,
            )
            p_nums = sorted(c for c, k in p_types.items() if k == "number")
            p_cats_all = sorted(c for c, k in p_types.items() if k == "category")
            if len(p_cats_all) > MAX_PARENT_CAT_COLS:
                psub = _sample_pre_cutoff(
                    snap.frames[pname],
                    pspec.time,
                    last_train_cutoff if pspec.time else None,
                    max_rows=50_000,
                )
                p_cats = _rank_categorical_columns(psub, p_cats_all, limit=MAX_PARENT_CAT_COLS)
            else:
                p_cats = p_cats_all
            parents_plan.append({
                "link": other_link,
                "table": pname,
                "key": pspec.key,
                "time": pspec.time,
                "numbers": p_nums,
                "categories": [] if preset_norm == "v1" else p_cats,
            })

        children_plan.append({
            "table": cname,
            "link": link,
            "time": tspec.time,
            "key": tspec.key,
            "columns": col_types,
            "parents": parents_plan,
        })

    plan: dict[str, Any] = {
        "version": plan_ver,
        "windows": chosen_windows,
        "entity_key": entity_key,
        "entity_table": entity_table,
        "primary_keys": dict(primary_keys) if primary_keys is not None else None,
        "foreign_keys": {k: dict(v) for k, v in foreign_keys.items()} if foreign_keys is not None else None,
        "cutoff_column": cutoff_column,
        "time_columns": dict(time_columns),
        "key_columns": list(keys),
        "caller_columns": list(caller_columns),
        "calendar": calendar,
        "entity_lookups": entity_lookups_plan,
        "children": children_plan,
        "include_depth2_stats": (0 < len(all_cutoffs) <= 64) if preset_norm == "v1" else (len(all_cutoffs) > 0),
        "kept_columns": [],
    }

    if preset_norm == "v1":
        raw = _execute_dfs_v1_sql(snap, ex_keyed, plan, threads=threads)
    else:
        raw = _execute_dfs_sql(snap, ex_keyed, plan, threads=threads)
    effective_cap = compact_max_features if compact else max_features
    if compact and max_features is not None:
        effective_cap = min(max_features, compact_max_features)

    if compact and train_y is not None and effective_cap is not None:
        cleaned, dropped = select_compact_features_supervised(
            raw,
            train_y,
            train_count=train_count,
            task_kind=task_kind,
            max_features=effective_cap,
            n_jobs=threads if threads is not None else -1,
        )
    else:
        cleaned, dropped = clean_dfs_features(
            raw,
            train_count=train_count,
            max_features=effective_cap,
        )
    kept = list(cleaned.columns[1:])
    plan["kept_columns"] = kept
    spec = [
        {"name": col, "definition": f"Point-in-time DuckDB DFS feature `{col}`", "block": "dfs"}
        for col in kept
    ]
    return DfsBuildResult(features=cleaned, plan=plan, dropped=dropped, spec=spec)


def apply_dfs_plan(
    plan: dict[str, Any],
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    dropped_columns: list[str] | tuple[str, ...] = (),
    threads: int | None = None,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Re-execute a previously fitted DFS plan (v1, v2, or v3) on new examples (leak-free replay)."""
    if plan.get("version") == "toqan-dfs-v3":
        return apply_dfs_v3_plan(
            plan,
            examples,
            tables,
            dropped_columns=dropped_columns,
            threads=threads,
            memory_limit=memory_limit,
            temp_directory=temp_directory,
        )

    kept = [c for c in (plan.get("kept_columns") or []) if c not in set(dropped_columns)]
    if not kept or not plan.get("entity_key") or len(examples) == 0:
        return examples[["row_id"]].copy()

    entity_key = plan["entity_key"]
    cutoff_column = plan.get("cutoff_column")
    time_columns = plan.get("time_columns") or {}
    keys = plan.get("key_columns") or []
    snap = Snapshot(
        infer_snapshot_spec(
            tables,
            dict(time_columns),
            key_columns=keys,
            primary_keys=plan.get("primary_keys"),
            foreign_keys=plan.get("foreign_keys"),
        ),
        dict(tables),
    )
    ex_keyed = pd.DataFrame({
        "row_id": examples["row_id"].to_numpy(),
        entity_key: examples[entity_key].to_numpy(),
        "seed_time": (
            _to_naive_timestamps(examples[cutoff_column])
            if cutoff_column and cutoff_column in examples.columns
            else pd.Timestamp(FIXED_CUTOFF)
        ),
    })
    if plan.get("version") == "toqan-dfs-v1":
        raw = _execute_dfs_v1_sql(snap, ex_keyed, plan, threads=threads)
    else:
        raw = _execute_dfs_sql(snap, ex_keyed, plan, threads=threads)
    data = {"row_id": raw["row_id"].to_numpy()}
    for col in kept:
        data[col] = raw[col].to_numpy() if col in raw.columns else np.nan
    return pd.DataFrame(data)
