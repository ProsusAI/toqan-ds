# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""[LEGACY] Reproducible DuckDB Deep Feature Synthesis baselines.

Preserves three reproducible legacy DFS baselines for regression comparisons and
backwards compatibility:

- ``preset="dfs_full"`` (:func:`dfs_full`): Fixed-window ``7/28/90d`` Heuristic DFS-full
  baseline with depth-1 numeric/boolean/category/ID aggregates (including deterministic
  category ``mode`` and ``last`` values), depth-2 parent-of-child aggregates, full-history
  + last-20 lifetime/cadence block (``history_days``, ``__life_*``, ``__last20_*``),
  per-window numeric missingness ``gap_flags`` (``__gap_<col>_<w>d``), and train-only
  cleanup (``corr_threshold=0.98``).
- ``preset="v2"`` (:func:`legacy_dfs` default): Exact ``v0.0.1`` hardened single-pass
  DuckDB DFS baseline.
- ``preset="v1"``: Base fixed-window ``7/28/90d`` DuckDB DFS baseline (without history or
  gap-flag blocks).

For new workflows, use the default ``v0.1.0`` DFS v3+ engine via
:func:`toqan_ds.build_dfs_features` (``preset="v3"``).
"""

from __future__ import annotations

import os
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from ..dfs import (
    BASE_WINDOWS_DAYS,
    FIXED_CUTOFF,
    SAFE_COL_RE,
    DfsBuildResult,
    _entity_key,
    _execute_dfs_v1_sql,
    _find_child_tables,
    _find_entity_lookup_tables,
    _profile_table_columns,
    _quote,
    _to_naive_timestamps,
    apply_dfs_plan,
    build_dfs_features,
    clean_dfs_features,
    select_compact_features_supervised,
)
from ..world import Snapshot, infer_snapshot_spec, sanitize_frame_for_duckdb

LEGACY_DFS_V0_PRESET = "v2"
LEGACY_DFS_V1_PRESET = "v1"
LEGACY_DFS_FULL_PRESET = "dfs_full"
LEGACY_DFS_FULL_VERSION = "toqan-dfs-full-v1"
HISTORY_LAST_N = 20
_MICROS_PER_DAY = 86_400_000_000.0


def _first_monetary_column(frame: pd.DataFrame, col_types: dict[str, str]) -> str | None:
    """First numeric (non-boolean) column in source table column order."""
    for col in frame.columns:
        col_s = str(col)
        if col_types.get(col_s) == "number" and SAFE_COL_RE.match(col_s):
            return col_s
    return None


def _compute_history_data_start(
    snap: Snapshot,
    children_plan: list[dict[str, Any]],
    cutoff: pd.Timestamp | None,
) -> pd.Timestamp | None:
    """Latest earliest-known pre-cutoff timestamp across timed child tables (normalized to day)."""
    starts: list[pd.Timestamp] = []
    for child in children_plan:
        tname = child["table"]
        tcol = child["time"]
        if tname not in snap.frames or tcol not in snap.frames[tname].columns:
            continue
        ts = _to_naive_timestamps(snap.frames[tname][tcol]).dropna()
        if cutoff is not None:
            ts = ts[ts < cutoff]
        if len(ts) > 0:
            starts.append(pd.Timestamp(ts.min()))
    if not starts:
        return None
    return max(starts).normalize()


def _execute_dfs_full_addons_sql(
    snap: Snapshot,
    ex_keyed: pd.DataFrame,
    plan: dict[str, Any],
    *,
    threads: int | None = None,
) -> pd.DataFrame:
    """Compute DFS-full add-on blocks: category mode/last, history (life + last20), and gap_flags."""
    entity_key: str = plan["entity_key"]
    windows: list[int] = [int(w) for w in plan["windows"]]
    W = windows[-1]
    children: list[dict[str, Any]] = list(plan.get("children", ()))
    include_history = bool(plan.get("include_history", True))
    include_gap_flags = bool(plan.get("include_gap_flags", True))
    last_n = int(plan.get("history_last_n", HISTORY_LAST_N))
    data_start_iso = plan.get("history_data_start")
    data_start_ts = pd.Timestamp(data_start_iso) if data_start_iso else None

    out = pd.DataFrame({"row_id": ex_keyed["row_id"].to_numpy()})
    if len(ex_keyed) == 0:
        return out

    if include_history:
        if data_start_ts is not None:
            seed = pd.to_datetime(ex_keyed["seed_time"]).reset_index(drop=True)
            days = ((seed - data_start_ts) / pd.Timedelta(days=1)).clip(lower=0.0)
            out["history_days"] = days.to_numpy(dtype=np.float64)
        else:
            out["history_days"] = np.full(len(ex_keyed), np.nan, dtype=np.float64)

    if not children:
        return out

    n_threads = threads if threads is not None else min(max(1, os.cpu_count() or 4), 8)
    con = duckdb.connect(config={"enable_external_access": False, "threads": int(n_threads)})
    try:
        refs = []
        con.register("examples", ex_keyed)
        for child in children:
            tname = child["table"]
            if tname in snap.frames:
                safe = sanitize_frame_for_duckdb(snap.frames[tname])
                refs.append(safe)
                con.register(tname, safe)
        con.execute("SET lock_configuration = true")

        row_id_index = pd.Index(out["row_id"].to_numpy())

        for child in children:
            cname = child["table"]
            if cname not in snap.frames:
                continue
            link = child["link"]
            tcol = child["time"]
            pkey = child.get("key")
            col_types: dict[str, str] = child["columns"]
            money_col: str | None = child.get("history_money_col")
            p = f"{cname}__"
            t_ref = f"c.{_quote(tcol)}"
            k_expr = f"CAST(c.{_quote(pkey)} AS VARCHAR)" if pkey and pkey in snap.frames[cname].columns else "''"

            # 1. Category mode (largest window) & last_value
            cat_cols = sorted(c for c, k in col_types.items() if k == "category" and SAFE_COL_RE.match(c))
            if cat_cols:
                cat_aggs: list[str] = []
                cat_names: list[str] = []
                for col in cat_cols:
                    mode_nm = f"{p}mode_{col}_{W}d"
                    last_nm = f"{p}last_{col}"
                    c_str = f"CAST(c.{_quote(col)} AS VARCHAR)"
                    cat_aggs.append(f"mode({c_str} ORDER BY {c_str}) AS {_quote(mode_nm)}")
                    cat_aggs.append(
                        f"arg_max({c_str}, struct_pack(t := {t_ref}, k := {k_expr})) "
                        f"FILTER (WHERE {c_str} IS NOT NULL) AS {_quote(last_nm)}"
                    )
                    cat_names.extend([mode_nm, last_nm])
                cat_sql = (
                    f"SELECT ex.row_id AS row_id, {', '.join(cat_aggs)} "
                    f"FROM examples ex JOIN {_quote(cname)} c "
                    f"ON c.{_quote(link)} = ex.{_quote(entity_key)} "
                    f"AND {t_ref} < ex.seed_time AND {t_ref} >= ex.seed_time - INTERVAL {W} DAYS "
                    f"GROUP BY ex.row_id"
                )
                got_cat = con.execute(cat_sql).df().set_index("row_id").reindex(row_id_index)
                for nm in cat_names:
                    out[nm] = got_cat[nm].to_numpy()

            # 2. Full-history block (all pre-cutoff rows: life_* and last20_*)
            if include_history:
                v_expr = f"TRY_CAST(c.{_quote(money_col)} AS DOUBLE)" if money_col else "CAST(NULL AS DOUBLE)"
                hist_sql = (
                    f"WITH r AS ("
                    f"  SELECT ex.row_id AS row_id, ex.seed_time AS seed_time, {t_ref} AS ts, "
                    f"         {v_expr} AS v, {k_expr} AS k, "
                    f"         row_number() OVER (PARTITION BY ex.row_id ORDER BY {t_ref} DESC, {k_expr} DESC) AS rn "
                    f"  FROM examples ex JOIN {_quote(cname)} c "
                    f"    ON c.{_quote(link)} = ex.{_quote(entity_key)} AND {t_ref} < ex.seed_time"
                    f") SELECT row_id, "
                    f"  count(*) AS life_count, "
                    f"  sum(v ORDER BY ts, k) AS life_sum, "
                    f"  (epoch_us(any_value(seed_time)) - epoch_us(min(ts))) / {_MICROS_PER_DAY} AS life_days_since_first, "
                    f"  (epoch_us(any_value(seed_time)) - epoch_us(max(ts))) / {_MICROS_PER_DAY} AS life_days_since_last, "
                    f"  count(*) FILTER (WHERE rn <= {last_n}) AS last_count, "
                    f"  sum(v ORDER BY ts, k) FILTER (WHERE rn <= {last_n}) AS last_sum, "
                    f"  (epoch_us(max(ts) FILTER (WHERE rn <= {last_n})) - epoch_us(min(ts) FILTER (WHERE rn <= {last_n}))) / {_MICROS_PER_DAY} AS last_span, "
                    f"  (epoch_us(any_value(seed_time)) - epoch_us(min(ts) FILTER (WHERE rn <= {last_n}))) / {_MICROS_PER_DAY} AS last_days_since_oldest "
                    f"FROM r GROUP BY row_id"
                )
                got_h = con.execute(hist_sql).df().set_index("row_id").reindex(row_id_index)
                life_n = got_h["life_count"].fillna(0.0).to_numpy(dtype=np.float64)
                last_n_arr = got_h["last_count"].fillna(0.0).to_numpy(dtype=np.float64)
                out[f"{p}life_count"] = life_n
                if money_col:
                    life_s = got_h["life_sum"].to_numpy(dtype=np.float64, na_value=np.nan)
                    out[f"{p}life_sum_{money_col}"] = np.where(life_n > 0.0, life_s, 0.0)
                out[f"{p}life_days_since_first"] = got_h["life_days_since_first"].to_numpy(
                    dtype=np.float64, na_value=np.nan
                )
                out[f"{p}life_days_since_last"] = got_h["life_days_since_last"].to_numpy(
                    dtype=np.float64, na_value=np.nan
                )
                out[f"{p}last{last_n}_count"] = last_n_arr
                if money_col:
                    last_s = got_h["last_sum"].to_numpy(dtype=np.float64, na_value=np.nan)
                    out[f"{p}last{last_n}_sum_{money_col}"] = np.where(last_n_arr > 0.0, last_s, 0.0)
                last_span = got_h["last_span"].to_numpy(dtype=np.float64, na_value=np.nan)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mean_gap = np.where(last_n_arr >= 2.0, last_span / (last_n_arr - 1.0), np.nan)
                out[f"{p}last{last_n}_mean_gap_days"] = mean_gap
                out[f"{p}last{last_n}_days_since_oldest"] = got_h["last_days_since_oldest"].to_numpy(
                    dtype=np.float64, na_value=np.nan
                )

            # 3. Numeric missingness gap_flags (int8 flag = 1 iff rows exist in window w and column is all-NULL)
            if include_gap_flags:
                num_cols = sorted(c for c, k in col_types.items() if k == "number" and SAFE_COL_RE.match(c))
                if num_cols:
                    gap_aggs: list[str] = []
                    for w in windows:
                        cond = f"{t_ref} >= ex.seed_time - INTERVAL {w} DAYS"
                        gap_aggs.append(f"count(*) FILTER (WHERE {cond}) AS n_{w}")
                    gap_items: list[tuple[str, int, str]] = []
                    for i, (col, w) in enumerate((c, ww) for c in num_cols for ww in windows):
                        cond = f"{t_ref} >= ex.seed_time - INTERVAL {w} DAYS"
                        gap_aggs.append(
                            f"count(TRY_CAST(c.{_quote(col)} AS DOUBLE)) FILTER (WHERE {cond}) AS v_{i}"
                        )
                        gap_items.append((col, w, f"v_{i}"))
                    gap_sql = (
                        f"SELECT ex.row_id AS row_id, {', '.join(gap_aggs)} "
                        f"FROM examples ex JOIN {_quote(cname)} c "
                        f"ON c.{_quote(link)} = ex.{_quote(entity_key)} "
                        f"AND {t_ref} < ex.seed_time AND {t_ref} >= ex.seed_time - INTERVAL {W} DAYS "
                        f"GROUP BY ex.row_id"
                    )
                    got_g = con.execute(gap_sql).df().set_index("row_id").reindex(row_id_index).fillna(0)
                    for col, w, v_alias in gap_items:
                        flag = (got_g[f"n_{w}"].to_numpy() > 0) & (got_g[v_alias].to_numpy() == 0)
                        out[f"{p}gap_{col}_{w}d"] = flag.astype(np.int8)
    finally:
        con.close()

    return out


def _execute_dfs_full(
    snap: Snapshot,
    ex_keyed: pd.DataFrame,
    plan: dict[str, Any],
    *,
    threads: int | None = None,
) -> pd.DataFrame:
    """Execute the full Heuristic DFS-full plan (base v1 + category mode/last + history + gap_flags)."""
    base_df = _execute_dfs_v1_sql(snap, ex_keyed, plan, threads=threads)
    addons_df = _execute_dfs_full_addons_sql(snap, ex_keyed, plan, threads=threads)
    addon_cols = [c for c in addons_df.columns if c != "row_id" and c not in base_df.columns]
    if not addon_cols:
        return base_df
    return pd.concat([base_df.reset_index(drop=True), addons_df[addon_cols].reset_index(drop=True)], axis=1)


def _build_dfs_full_features(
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
    compact: bool = False,
    train_y: np.ndarray | pd.Series | None = None,
    task_kind: str = "binary",
    entity_table: str | None = None,
    primary_keys: dict[str, str | None] | None = None,
    foreign_keys: dict[str, dict[str, str]] | None = None,
    include_history: bool = True,
    include_gap_flags: bool = True,
    data_start: Any = None,
    corr_threshold: float = 0.98,
) -> DfsBuildResult:
    """Build the legacy Heuristic DFS-full feature table and replayable plan."""
    empty = DfsBuildResult(
        features=examples[["row_id"]].copy(),
        plan={
            "version": LEGACY_DFS_FULL_VERSION,
            "kept_columns": [],
            "entity_key": None,
            "children": [],
            "entity_lookups": [],
        },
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

    chosen_windows = (
        sorted({int(w) for w in windows if int(w) > 0})
        if windows is not None
        else list(BASE_WINDOWS_DAYS)
    )
    if cutoff_column and all_cutoffs and not all(c.day == 1 for c in all_cutoffs):
        calendar = ["day_of_week", "month"]
    else:
        calendar = []

    entity_lookups_plan: list[dict[str, Any]] = []
    for lname in lookups_raw:
        tspec = snap.spec.tables[lname]
        reserved = {c for c in (tspec.key, tspec.time, *tspec.links) if c}
        col_types = _profile_table_columns(snap.frames[lname], reserved=reserved, time_col=None, cutoff=None)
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
        )
        col_types = {c: k for c, k in col_types.items() if k != "list"}
        money_col = _first_monetary_column(snap.frames[cname], col_types)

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
            )
            p_nums = sorted(c for c, k in p_types.items() if k == "number")
            parents_plan.append({
                "link": other_link,
                "table": pname,
                "key": pspec.key,
                "time": pspec.time,
                "numbers": p_nums,
                "categories": [],
            })

        children_plan.append({
            "table": cname,
            "link": link,
            "time": tspec.time,
            "key": tspec.key,
            "columns": col_types,
            "parents": parents_plan,
            "history_money_col": money_col,
        })

    if data_start is not None:
        ds_ts = pd.Timestamp(data_start)
        if ds_ts.tzinfo is not None:
            ds_ts = ds_ts.tz_convert("UTC").tz_localize(None)
        ds_ts = ds_ts.normalize()
    else:
        ds_ts = _compute_history_data_start(snap, children_plan, last_train_cutoff)

    plan: dict[str, Any] = {
        "version": LEGACY_DFS_FULL_VERSION,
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
        "include_depth2_stats": len(all_cutoffs) > 0,
        "include_history": bool(include_history),
        "include_gap_flags": bool(include_gap_flags),
        "history_last_n": HISTORY_LAST_N,
        "history_data_start": ds_ts.isoformat() if ds_ts is not None else None,
        "kept_columns": [],
    }

    raw = _execute_dfs_full(snap, ex_keyed, plan, threads=threads)
    if compact and train_y is not None and max_features is not None:
        cleaned, dropped = select_compact_features_supervised(
            raw,
            train_y,
            train_count=train_count,
            task_kind=task_kind,
            max_features=max_features,
            corr_threshold=corr_threshold,
            n_jobs=threads if threads is not None else -1,
        )
    else:
        cleaned, dropped = clean_dfs_features(
            raw,
            train_count=train_count,
            max_features=max_features,
            corr_threshold=corr_threshold,
        )

    kept = list(cleaned.columns[1:])
    plan["kept_columns"] = kept
    spec = [
        {"name": col, "definition": f"Legacy Heuristic DFS-full feature `{col}`", "block": "dfs_full"}
        for col in kept
    ]
    return DfsBuildResult(features=cleaned, plan=plan, dropped=dropped, spec=spec)


def build_legacy_dfs_features(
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
    preset: str = LEGACY_DFS_V0_PRESET,
    compact: bool = False,
    train_y: np.ndarray | pd.Series | None = None,
    task_kind: str = "binary",
    entity_table: str | None = None,
    primary_keys: dict[str, str | None] | None = None,
    foreign_keys: dict[str, dict[str, str]] | None = None,
    include_history: bool = True,
    include_gap_flags: bool = True,
    data_start: Any = None,
    corr_threshold: float = 0.98,
) -> DfsBuildResult:
    """[LEGACY] Run a legacy DuckDB DFS baseline (``preset="dfs_full"``, ``"v2"``, or ``"v1"``).

    - ``preset="dfs_full"``: Fixed-window ``7/28/90d`` Heuristic DFS-full (category
      ``mode`` & ``last`` values, depth-2 ``parent_of_child``, full-history + last-20
      cadence block, and per-window numeric ``gap_flags``).
    - ``preset="v2"`` (default): Exact ``v0.0.1`` hardened DuckDB DFS baseline.
    - ``preset="v1"``: Base fixed-window ``7/28/90d`` baseline without history/gap blocks.
    """
    preset_norm = str(preset).strip().lower()
    allowed = (LEGACY_DFS_FULL_PRESET, LEGACY_DFS_V0_PRESET, LEGACY_DFS_V1_PRESET)
    if preset_norm not in allowed:
        raise ValueError(
            f"Legacy DFS supports only presets {LEGACY_DFS_FULL_PRESET!r} (DFS-full), "
            f"{LEGACY_DFS_V0_PRESET!r} (v0.0.1), or {LEGACY_DFS_V1_PRESET!r} (fixed-window); "
            f"got {preset!r}."
        )
    if preset_norm == LEGACY_DFS_FULL_PRESET:
        return _build_dfs_full_features(
            examples,
            tables,
            cutoff_column=cutoff_column,
            time_columns=time_columns,
            key_columns=key_columns,
            train_count=train_count,
            caller_columns=caller_columns,
            max_features=max_features,
            windows=windows,
            threads=threads,
            compact=compact,
            train_y=train_y,
            task_kind=task_kind,
            entity_table=entity_table,
            primary_keys=primary_keys,
            foreign_keys=foreign_keys,
            include_history=include_history,
            include_gap_flags=include_gap_flags,
            data_start=data_start,
            corr_threshold=corr_threshold,
        )
    return build_dfs_features(
        examples,
        tables,
        cutoff_column=cutoff_column,
        time_columns=time_columns,
        key_columns=key_columns,
        train_count=train_count,
        caller_columns=caller_columns,
        max_features=max_features,
        windows=windows,
        threads=threads,
        preset=preset_norm,
        compact=compact,
        train_y=train_y,
        task_kind=task_kind,
        entity_table=entity_table,
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
    )


def dfs_full(
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    cutoff_column: str | None,
    time_columns: dict[str, str],
    key_columns: list[str],
    train_count: int,
    **kwargs: Any,
) -> DfsBuildResult:
    """[LEGACY] Convenience wrapper for the fixed-window Heuristic DFS-full baseline (``preset="dfs_full"``)."""
    kwargs.pop("preset", None)
    return build_legacy_dfs_features(
        examples,
        tables,
        cutoff_column=cutoff_column,
        time_columns=time_columns,
        key_columns=key_columns,
        train_count=train_count,
        preset=LEGACY_DFS_FULL_PRESET,
        **kwargs,
    )


def apply_legacy_dfs_plan(
    plan: dict[str, Any],
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    dropped_columns: list[str] | tuple[str, ...] = (),
    threads: int | None = None,
) -> pd.DataFrame:
    """[LEGACY] Replay a previously fitted legacy DFS plan (``dfs_full``, ``v2``, or ``v1``)."""
    if plan.get("version") == LEGACY_DFS_FULL_VERSION:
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
        raw = _execute_dfs_full(snap, ex_keyed, plan, threads=threads)
        for col in kept:
            if col not in raw.columns:
                raw[col] = np.nan
        return raw[["row_id", *kept]].copy()

    return apply_dfs_plan(
        plan,
        examples,
        tables,
        dropped_columns=dropped_columns,
        threads=threads,
    )


legacy_dfs = build_legacy_dfs_features

__all__ = [
    "HISTORY_LAST_N",
    "LEGACY_DFS_FULL_PRESET",
    "LEGACY_DFS_FULL_VERSION",
    "LEGACY_DFS_V0_PRESET",
    "LEGACY_DFS_V1_PRESET",
    "apply_legacy_dfs_plan",
    "build_legacy_dfs_features",
    "dfs_full",
    "legacy_dfs",
]
