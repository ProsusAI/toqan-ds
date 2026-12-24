# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Schema-driven, leak-free Matured Outcome History & LOO Peer Cohort Target Encoding.

Pure DuckDB SQL implementation with zero dataset/task/column hardcoding:

1. **Matured Entity Outcome History:** Given a fitting label table ``(entity, anchor, label)``
   and a positive forward horizon ``H = horizon_timedelta``, each label matures strictly at
   ``known_at = anchor + H``. For any prediction anchor ``(entity, seed_ts)`` within a split
   bounded by ``visible_cutoff`` (e.g. ``val_timestamp`` on ``InnerSplit`` or
   ``test_timestamp`` on ``OuterSplit``), only outcomes satisfying
   ``known_at <= LEAST(seed_ts, visible_cutoff)`` are visible. Because ``H > 0``, no row can
   ever observe its own label or any overlapping future label.
2. **LOO Peer Cohort Target Encoding:** Automatically discovers every declared foreign-key
   path connecting the root entity table to a shared parent/group key (either a direct FK on
   ``entity_table`` or a 2-FK bridge/event table). For each cohort path:
   - Timed link rows are strictly censored at ``link_time < eff_ts`` (and donor links at
     ``link_time < donor_anchor``), guaranteeing bit-identical invariance under
     :func:`toqan_ds.verify.verify_no_future_leakage`.
   - Running cohort totals track each donor entity's latest matured outcome and explicitly
     subtract the query entity's own matured contribution for exact Leave-One-Out (LOO)
     peer means with Empirical Bayes shrinkage toward the LOO global matured prior.
"""

from __future__ import annotations

import datetime
import gc
import hashlib
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from .dfs_v3 import _default_memory_limit, _make_temp_spill_dir
from .world import sanitize_frame_for_duckdb

log = logging.getLogger(__name__)

DEFAULT_EB_ENTITY_PRIOR = 3.0
DEFAULT_EB_COHORT_PRIOR = 10.0
DEFAULT_MAX_COHORTS = 8
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_]+")

NON_STATIONARY_OH_EXACT: frozenset[str] = frozenset(
    {
        "oh__global_matured_mean",
        "oh__matured_count",
        "oh__days_since_last_matured",
        "oh__days_since_last_anchor",
    }
)


def filter_stationary_oh_columns(oh_cols: list[str]) -> list[str]:
    """Return stationary matured outcome-history columns (dropping monotonic time-growing counts/ages)."""
    out: list[str] = []
    for c in oh_cols:
        if c == "row_id" or c in NON_STATIONARY_OH_EXACT:
            continue
        if c.endswith("_vs_global_diff") or c.endswith("__vs_global"):
            continue
        if c.startswith("oh__peer_") and c.endswith("__cnt"):
            continue
        out.append(c)
    return out


def outcome_history_cache_key(plan: dict[str, Any]) -> str:
    """Return a deterministic SHA-256 cache key for an outcome-history plan.

    Explicitly includes ``target_col`` alongside ``entity_table``, ``entity_col``,
    ``horizon_ns``, ``visible_cutoff``, ``stationary_only``, and cohort paths so two
    different targets sharing the same entity table can never collide in cache.
    """
    payload = {
        "entity_table": plan.get("entity_table"),
        "entity_col": plan.get("entity_col"),
        "target_col": plan.get("target_col"),
        "cutoff_column": plan.get("cutoff_column"),
        "label_time_col": plan.get("label_time_col"),
        "horizon_ns": plan.get("horizon_ns"),
        "visible_cutoff": plan.get("visible_cutoff"),
        "stationary_only": bool(plan.get("stationary_only", True)),
        "eb_entity_prior": float(plan.get("eb_entity_prior", DEFAULT_EB_ENTITY_PRIOR)),
        "eb_cohort_prior": float(plan.get("eb_cohort_prior", DEFAULT_EB_COHORT_PRIOR)),
        "cohorts": plan.get("cohorts") or [],
        # both drive the cohort SQL (membership clocks, root join), so they change outputs
        "time_columns": plan.get("time_columns") or {},
        "primary_keys": plan.get("primary_keys") or {},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass(frozen=True)
class CohortPath:
    """One declared FK path connecting the root entity to a peer-grouping key."""

    table: str
    entity_col: str
    group_col: str
    group_table: str
    stem: str

    def to_dict(self) -> dict[str, str]:
        return {
            "table": self.table,
            "entity_col": self.entity_col,
            "group_col": self.group_col,
            "group_table": self.group_table,
            "stem": self.stem,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CohortPath:
        return cls(
            table=str(data["table"]),
            entity_col=str(data["entity_col"]),
            group_col=str(data["group_col"]),
            group_table=str(data["group_table"]),
            stem=str(data["stem"]),
        )


@dataclass(frozen=True)
class OutcomeHistoryResult:
    """Output of :func:`build_outcome_history_features`."""

    features: pd.DataFrame
    plan: dict[str, Any]
    stats: dict[str, Any]


def _quote(ident: str) -> str:
    return '"' + str(ident).replace('"', '""') + '"'


def _safe_stem(text: str) -> str:
    cleaned = _SAFE_STEM_RE.sub("_", str(text)).strip("_")
    return cleaned or "col"


def _to_naive_timestamps(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        return ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def _coerce_horizon(
    horizon_timedelta: pd.Timedelta | datetime.timedelta | str | float | int | None,
) -> pd.Timedelta | None:
    if horizon_timedelta is None:
        return None
    if isinstance(horizon_timedelta, (int, float)):
        td = pd.Timedelta(seconds=float(horizon_timedelta))
    else:
        td = pd.Timedelta(horizon_timedelta)
    if pd.isna(td) or td <= pd.Timedelta(0):
        return None
    return td


def _coerce_cutoff(ts: pd.Timestamp | str | None) -> pd.Timestamp | None:
    if ts is None:
        return None
    parsed = pd.Timestamp(ts)
    if pd.isna(parsed):
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    return parsed


def _key_sql_expr(col_expr: str, series: pd.Series) -> str:
    """Return a consistent DuckDB join-key expression avoiding float/int string mismatches."""
    if pd.api.types.is_integer_dtype(series.dtype):
        return f"CAST({col_expr} AS BIGINT)"
    if pd.api.types.is_numeric_dtype(series.dtype):
        sample = series.dropna().head(1000)
        if not sample.empty:
            arr = sample.to_numpy(dtype=np.float64, copy=False)
            fin = arr[np.isfinite(arr)]
            if len(fin) > 0 and np.all(np.floor(fin) == fin):
                return f"TRY_CAST({col_expr} AS BIGINT)"
        return f"CAST({col_expr} AS DOUBLE)"
    return f"CAST({col_expr} AS VARCHAR)"


def discover_cohort_paths(
    tables: dict[str, pd.DataFrame],
    *,
    entity_table: str | None,
    primary_keys: dict[str, str | None] | None,
    foreign_keys: dict[str, dict[str, str]] | None,
    max_cohorts: int = DEFAULT_MAX_COHORTS,
    time_columns: dict[str, str] | None = None,
    cutoff: pd.Timestamp | str | None = None,
) -> list[CohortPath]:
    """Discover all schema-declared FK peer cohort paths for ``entity_table``.

    Zero hardcoding: inspects only ``primary_keys`` and ``foreign_keys``.
    - Direct parent FKs on ``entity_table``: ``(entity_table, root_pk, fk_col, parent_table)``.
    - Bridge/event tables with an incoming FK to ``entity_table`` and another FK to any
      table with a primary key: ``(bridge_table, incoming_fk, other_fk, other_table)``.

    When more than ``max_cohorts`` paths exist, ranks candidates strictly on pre-cutoff
    rows by non-null coverage, non-mode fraction, and shared-peer fraction (with table
    and column names only as final deterministic tie-breakers).
    """
    if not entity_table or entity_table not in tables or not foreign_keys or int(max_cohorts) <= 0:
        return []
    pks = primary_keys or {}
    root_pk = pks.get(entity_table)
    if not root_pk or root_pk not in tables[entity_table].columns:
        return []

    tcols = time_columns or {}
    cutoff_ts = _coerce_cutoff(cutoff)
    sample_cache: dict[str, pd.DataFrame] = {}

    def _pre_cutoff_sample(tname: str) -> pd.DataFrame:
        if tname in sample_cache:
            return sample_cache[tname]
        df = tables[tname]
        tcol = tcols.get(tname)
        if tcol and cutoff_ts is not None and tcol in df.columns:
            tser = _to_naive_timestamps(df[tcol])
            idx = np.flatnonzero((tser < cutoff_ts).to_numpy(dtype=bool, na_value=False))
            if len(idx) > 50_000:
                step = max(1, len(idx) // 50_000)
                idx = idx[::step][:50_000]
            sub = df if len(idx) == len(df) else df.iloc[idx]
        elif len(df) > 50_000:
            step = max(1, len(df) // 50_000)
            sub = df.iloc[::step].head(50_000)
        else:
            sub = df
        sample_cache[tname] = sub
        return sub

    scored: list[tuple[int, float, float, str, str, str, str, CohortPath]] = []
    seen_stems: set[str] = set()

    for tname in sorted(tables.keys()):
        df = tables[tname]
        fks = foreign_keys.get(tname) or {}
        if not fks:
            continue
        if tname == entity_table:
            entity_cols = [root_pk]
        else:
            entity_cols = sorted(
                col for col, target in fks.items() if target == entity_table and col in df.columns
            )
        for ent_col in entity_cols:
            for grp_col, grp_tbl in sorted(fks.items()):
                if grp_col == ent_col or grp_col not in df.columns:
                    continue
                if grp_tbl not in tables:
                    continue
                grp_pk = pks.get(grp_tbl)
                if not grp_pk or grp_pk not in tables[grp_tbl].columns:
                    continue
                base_stem = _safe_stem(f"{tname}_{ent_col}_{grp_col}")
                stem = base_stem
                suffix = 2
                while stem in seen_stems:
                    stem = f"{base_stem}_{suffix}"
                    suffix += 1
                seen_stems.add(stem)
                cpath = CohortPath(
                    table=tname,
                    entity_col=ent_col,
                    group_col=grp_col,
                    group_table=grp_tbl,
                    stem=stem,
                )
                sub = _pre_cutoff_sample(tname)
                n_rows = len(sub)
                is_useful = False
                cov = 0.0
                score = 0.0
                if n_rows > 0:
                    valid_mask = sub[ent_col].notna() & sub[grp_col].notna()
                    n_valid = int(valid_mask.sum())
                    cov = float(n_valid) / float(n_rows)
                    if n_valid >= 2:
                        g_ser = sub.loc[valid_mask, grp_col]
                        e_ser = sub.loc[valid_mask, ent_col]
                        vc = g_ser.value_counts()
                        n_groups = int(len(vc))
                        n_ents = int(e_ser.nunique(dropna=True))
                        if n_groups >= 2 and n_ents >= 2:
                            non_mode = 1.0 - float(vc.iloc[0]) / float(n_valid)
                            shared_frac = float(vc[vc >= 2].sum()) / float(n_valid)
                            is_useful = shared_frac > 0.0
                            direct_bonus = 1.0 if tname == entity_table else 0.95
                            score = cov * non_mode * shared_frac * direct_bonus
                scored.append((
                    -int(is_useful),
                    -round(score, 6),
                    -round(cov, 4),
                    tname,
                    ent_col,
                    grp_col,
                    stem,
                    cpath,
                ))

    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5], x[6]))
    return [x[7] for x in scored[: int(max_cohorts)]]


def _open_duckdb(
    *,
    threads: int = 8,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
) -> tuple[duckdb.DuckDBPyConnection, tempfile.TemporaryDirectory[str]]:
    tmp_ctx = _make_temp_spill_dir(temp_directory, prefix="toqan_oh_")
    spill_sql = tmp_ctx.name.replace("'", "''")
    mem_lim = memory_limit or _default_memory_limit()
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"PRAGMA threads={max(1, int(threads))}")
        con.execute("SET preserve_insertion_order = false")
        con.execute(f"SET memory_limit = '{mem_lim}'")
        con.execute(f"PRAGMA temp_directory='{spill_sql}'")
    except Exception:
        con.close()
        tmp_ctx.cleanup()
        raise
    return con, tmp_ctx


def _execute_outcome_history(
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    label_history: pd.DataFrame,
    plan: dict[str, Any],
    *,
    threads: int = 8,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    if "row_id" in examples.columns:
        row_ids = examples["row_id"].to_numpy()
    else:
        row_ids = np.arange(len(examples), dtype=np.int64)

    empty_out = pd.DataFrame({"row_id": row_ids})
    if len(examples) == 0 or len(label_history) == 0:
        return empty_out

    horizon_ns = plan.get("horizon_ns")
    if horizon_ns is None or int(horizon_ns) <= 0:
        return empty_out
    horizon = pd.Timedelta(int(horizon_ns), unit="ns")

    cutoff_col = str(plan["cutoff_column"])
    entity_col = str(plan["entity_col"])
    label_time_col = str(plan["label_time_col"])
    target_col = str(plan["target_col"])
    entity_table = plan.get("entity_table")
    time_columns: dict[str, str] = dict(plan.get("time_columns") or {})
    primary_keys: dict[str, str | None] = dict(plan.get("primary_keys") or {})
    visible_cutoff = _coerce_cutoff(plan.get("visible_cutoff"))
    eb_entity_prior = float(plan.get("eb_entity_prior", DEFAULT_EB_ENTITY_PRIOR))
    eb_cohort_prior = float(plan.get("eb_cohort_prior", DEFAULT_EB_COHORT_PRIOR))
    cohorts = [CohortPath.from_dict(c) for c in (plan.get("cohorts") or [])]

    # Prepare normalized examples frame
    ex_df = pd.DataFrame(
        {
            "__pos__": np.arange(len(row_ids), dtype=np.int64),
            "row_id": row_ids,
            "__entity__": examples[entity_col].to_numpy(),
            "__seed_ts__": _to_naive_timestamps(examples[cutoff_col]).to_numpy(),
        }
    )
    if visible_cutoff is not None:
        ex_df["__eff_ts__"] = np.minimum(ex_df["__seed_ts__"], np.datetime64(visible_cutoff))
    else:
        ex_df["__eff_ts__"] = ex_df["__seed_ts__"]

    # Prepare normalized matured label history frame (strictly finite + matured <= visible_cutoff)
    lbl_vals = pd.to_numeric(label_history[target_col], errors="coerce").to_numpy(dtype=np.float64)
    lbl_anchor = _to_naive_timestamps(label_history[label_time_col])
    lbl_known = lbl_anchor + horizon
    lbl_ent = label_history[entity_col]

    valid_mask = np.isfinite(lbl_vals) & lbl_anchor.notna().to_numpy() & lbl_ent.notna().to_numpy()
    if visible_cutoff is not None:
        valid_mask &= (lbl_known <= visible_cutoff).to_numpy()

    if not np.any(valid_mask):
        return empty_out

    lbl_df = pd.DataFrame(
        {
            "__entity__": lbl_ent.to_numpy()[valid_mask],
            "__anchor__": lbl_anchor.to_numpy()[valid_mask],
            "__known_at__": lbl_known.to_numpy()[valid_mask],
            "__value__": lbl_vals[valid_mask],
        }
    )

    ent_key_ex = _key_sql_expr("__entity__", ex_df["__entity__"])
    ent_key_lbl = _key_sql_expr("__entity__", lbl_df["__entity__"])

    con, tmp_ctx = _open_duckdb(threads=threads, memory_limit=memory_limit, temp_directory=temp_directory)
    registered_refs: list[pd.DataFrame] = []
    try:
        con.register("__oh_ex_raw", ex_df)
        con.register("__oh_lbl_raw", lbl_df)

        con.execute(
            f"""
            CREATE TABLE __oh_ex AS
            SELECT
                __pos__,
                row_id,
                {ent_key_ex} AS entity,
                CAST(__seed_ts__ AS TIMESTAMP) AS seed_ts,
                CAST(__eff_ts__ AS TIMESTAMP) AS eff_ts
            FROM __oh_ex_raw
            """
        )
        con.unregister("__oh_ex_raw")

        # Aggregate duplicate (entity, known_at) ticks so ASOF joins are strictly 1-to-1
        con.execute(
            f"""
            CREATE TABLE __oh_lbl_ticks AS
            SELECT
                {ent_key_lbl} AS entity,
                CAST(__known_at__ AS TIMESTAMP) AS known_at,
                MAX(CAST(__anchor__ AS TIMESTAMP)) AS anchor,
                CAST(COUNT(*) AS BIGINT) AS n_tick,
                SUM(CAST(__value__ AS DOUBLE)) AS s_tick,
                SUM(CAST(__value__ AS DOUBLE) * CAST(__value__ AS DOUBLE)) AS s2_tick,
                MIN(CAST(__value__ AS DOUBLE)) AS min_tick,
                MAX(CAST(__value__ AS DOUBLE)) AS max_tick,
                AVG(CAST(__value__ AS DOUBLE)) AS mean_tick
            FROM __oh_lbl_raw
            GROUP BY 1, 2
            """
        )
        con.unregister("__oh_lbl_raw")

        # 1) Global matured running sum & count (for LOO global prior as of eff_ts)
        con.execute(
            """
            CREATE TABLE __oh_global_prefix AS
            WITH gticks AS (
                SELECT
                    known_at,
                    SUM(n_tick) AS n_g,
                    SUM(s_tick) AS s_g
                FROM __oh_lbl_ticks
                GROUP BY 1
            )
            SELECT
                known_at,
                CAST(SUM(n_g) OVER w AS BIGINT) AS g_cnt,
                SUM(s_g) OVER w AS g_sum
            FROM gticks
            WINDOW w AS (ORDER BY known_at)
            """
        )

        # 2) Per-entity matured running statistics via single-pass DuckDB window
        con.execute(
            """
            CREATE TABLE __oh_entity_prefix AS
            SELECT
                entity,
                known_at,
                anchor AS last_anchor,
                CAST(SUM(n_tick) OVER w AS BIGINT) AS cnt,
                SUM(s_tick) OVER w AS sum_v,
                SUM(s2_tick) OVER w AS sum_v2,
                MIN(min_tick) OVER w AS min_v,
                MAX(max_tick) OVER w AS max_v,
                mean_tick AS lag1,
                LAG(mean_tick, 1) OVER w AS lag2,
                LAG(mean_tick, 2) OVER w AS lag3,
                AVG(mean_tick) OVER (
                    PARTITION BY entity ORDER BY known_at ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS recent3_mean
            FROM __oh_lbl_ticks
            WINDOW w AS (PARTITION BY entity ORDER BY known_at)
            """
        )

        # Materialize base entity features once so prefix tables can be dropped immediately
        con.execute(
            """
            CREATE TABLE __oh_base AS
            SELECT
                ex.__pos__,
                ex.row_id,
                ex.entity,
                ex.eff_ts,
                CAST(COALESCE(eh.cnt, 0) AS DOUBLE) AS oh__matured_count,
                COALESCE(eh.sum_v, 0.0) AS __e_sum,
                CASE WHEN COALESCE(eh.cnt, 0) > 0 THEN eh.sum_v / eh.cnt ELSE NULL END AS oh__matured_mean,
                eh.lag1 AS oh__matured_last,
                eh.lag2 AS oh__matured_lag2,
                eh.lag3 AS oh__matured_lag3,
                CASE
                    WHEN COALESCE(eh.cnt, 0) > 1
                    THEN SQRT(GREATEST(0.0, (eh.sum_v2 - (eh.sum_v * eh.sum_v) / eh.cnt) / (eh.cnt - 1)))
                    ELSE NULL
                END AS oh__matured_std,
                eh.min_v AS oh__matured_min,
                eh.max_v AS oh__matured_max,
                eh.recent3_mean AS oh__matured_recent_mean,
                CASE
                    WHEN eh.known_at IS NOT NULL
                    THEN EPOCH(ex.eff_ts - eh.known_at) / 86400.0
                    ELSE NULL
                END AS oh__days_since_last_matured,
                CASE
                    WHEN eh.last_anchor IS NOT NULL
                    THEN EPOCH(ex.eff_ts - eh.last_anchor) / 86400.0
                    ELSE NULL
                END AS oh__days_since_last_anchor,
                CASE
                    WHEN (COALESCE(gp.g_cnt, 0) - COALESCE(eh.cnt, 0)) > 0
                    THEN (COALESCE(gp.g_sum, 0.0) - COALESCE(eh.sum_v, 0.0))
                         / (COALESCE(gp.g_cnt, 0) - COALESCE(eh.cnt, 0))
                    ELSE NULL
                END AS __global_loo_mean
            FROM __oh_ex ex
            ASOF LEFT JOIN __oh_entity_prefix eh
                ON ex.entity = eh.entity AND ex.eff_ts >= eh.known_at
            ASOF LEFT JOIN __oh_global_prefix gp
                ON ex.eff_ts >= gp.known_at
            """
        )
        con.execute("DROP TABLE IF EXISTS __oh_entity_prefix")
        con.execute("DROP TABLE IF EXISTS __oh_global_prefix")
        con.execute("DROP TABLE IF EXISTS __oh_ex")

        # 3) Schema-driven LOO Peer Cohort tables (materialize narrow per-cohort features and drop intermediates)
        active_cohorts: list[tuple[int, CohortPath]] = []

        if cohorts and entity_table and entity_table in tables:
            sanitized_cache: dict[str, pd.DataFrame] = {}

            def _get_safe(tname: str) -> pd.DataFrame:
                if tname not in sanitized_cache:
                    safe_df = sanitize_frame_for_duckdb(tables[tname])
                    sanitized_cache[tname] = safe_df
                    registered_refs.append(safe_df)
                return sanitized_cache[tname]

            root_pk = primary_keys.get(entity_table)
            root_tcol = time_columns.get(entity_table)
            root_df = tables[entity_table]

            for idx, cpath in enumerate(cohorts):
                if cpath.table not in tables or cpath.group_table not in tables:
                    continue
                edge_df = tables[cpath.table]
                peer_df = tables[cpath.group_table]
                peer_pk = primary_keys.get(cpath.group_table)
                if (
                    cpath.entity_col not in edge_df.columns
                    or cpath.group_col not in edge_df.columns
                    or not peer_pk
                    or peer_pk not in peer_df.columns
                ):
                    continue

                ent_edge_expr = _key_sql_expr(f"edge.{_quote(cpath.entity_col)}", edge_df[cpath.entity_col])
                grp_edge_expr = _key_sql_expr(f"edge.{_quote(cpath.group_col)}", edge_df[cpath.group_col])
                peer_pk_expr = _key_sql_expr(f"peer.{_quote(peer_pk)}", peer_df[peer_pk])

                con.register(f"__oh_edge_{idx}", _get_safe(cpath.table))
                con.register(f"__oh_peer_{idx}", _get_safe(cpath.group_table))
                source = f"__oh_edge_{idx} edge"
                reg_root = False

                clocks: list[str] = []
                edge_tcol = time_columns.get(cpath.table)
                if edge_tcol and edge_tcol in edge_df.columns:
                    clocks.append(f"CAST(edge.{_quote(edge_tcol)} AS TIMESTAMP)")

                if cpath.table != entity_table and root_pk and root_pk in root_df.columns:
                    con.register(f"__oh_root_{idx}", _get_safe(entity_table))
                    reg_root = True
                    root_pk_expr = _key_sql_expr(f"r.{_quote(root_pk)}", root_df[root_pk])
                    source += f" JOIN __oh_root_{idx} r ON {root_pk_expr} = {ent_edge_expr}"
                    if root_tcol and root_tcol in root_df.columns:
                        clocks.append(f"CAST(r.{_quote(root_tcol)} AS TIMESTAMP)")

                source += f" JOIN __oh_peer_{idx} peer ON {peer_pk_expr} = {grp_edge_expr}"
                peer_tcol = time_columns.get(cpath.group_table)
                if peer_tcol and peer_tcol in peer_df.columns:
                    clocks.append(f"CAST(peer.{_quote(peer_tcol)} AS TIMESTAMP)")

                if clocks:
                    avail_expr = (
                        f"GREATEST({', '.join(clocks)})" if len(clocks) > 1 else clocks[0]
                    )
                    valid_where = " AND ".join(f"{c} IS NOT NULL" for c in clocks)
                else:
                    avail_expr = "TIMESTAMP '-infinity'"
                    valid_where = "TRUE"

                valid_where += f" AND {ent_edge_expr} IS NOT NULL AND {grp_edge_expr} IS NOT NULL"

                # Entity -> cohort membership timeline
                con.execute(
                    f"""
                    CREATE TABLE __oh_members_{idx} AS
                    SELECT
                        {ent_edge_expr} AS entity,
                        {avail_expr} AS t,
                        MIN({grp_edge_expr}) AS cohort
                    FROM {source}
                    WHERE {valid_where}
                    GROUP BY 1, 2
                    """
                )
                con.unregister(f"__oh_edge_{idx}")
                con.unregister(f"__oh_peer_{idx}")
                if reg_root:
                    con.unregister(f"__oh_root_{idx}")

                # Donor cohort membership strictly BEFORE donor's anchor (l.anchor > m.t)
                # and label strictly matured at l.known_at <= visible_cutoff.
                con.execute(
                    f"""
                    CREATE TABLE __oh_donors_{idx} AS
                    SELECT
                        l.entity,
                        l.known_at AS t,
                        m.cohort,
                        l.mean_tick AS amount
                    FROM __oh_lbl_ticks l
                    ASOF LEFT JOIN __oh_members_{idx} m
                        ON l.entity = m.entity AND l.anchor > m.t
                    """
                )

                # Running cohort sums & unique-donor counts using transition deltas
                con.execute(
                    f"""
                    CREATE TABLE __oh_totals_{idx} AS
                    WITH transitions AS (
                        SELECT
                            entity,
                            t,
                            cohort,
                            amount,
                            LAG(cohort) OVER w AS old_cohort,
                            LAG(amount) OVER w AS old_amount
                        FROM __oh_donors_{idx}
                        WINDOW w AS (PARTITION BY entity ORDER BY t)
                    ),
                    deltas AS (
                        SELECT cohort, t, amount AS delta, CAST(1 AS BIGINT) AS dn
                        FROM transitions
                        WHERE cohort IS NOT NULL
                        UNION ALL
                        SELECT old_cohort AS cohort, t, -old_amount AS delta, CAST(-1 AS BIGINT) AS dn
                        FROM transitions
                        WHERE old_cohort IS NOT NULL
                    ),
                    ticks AS (
                        SELECT cohort, t, SUM(delta) AS delta, SUM(dn) AS dn
                        FROM deltas
                        GROUP BY 1, 2
                    )
                    SELECT
                        cohort,
                        t,
                        SUM(delta) OVER w AS total,
                        CAST(SUM(dn) OVER w AS BIGINT) AS n
                    FROM ticks
                    WINDOW w AS (PARTITION BY cohort ORDER BY t)
                    """
                )

                own = (
                    "(m.cohort IS NOT NULL AND d.cohort IS NOT NULL "
                    "AND m.cohort = d.cohort)"
                )
                cnt_expr = (
                    "GREATEST(CAST(0 AS BIGINT), "
                    f"COALESCE(g.n, CAST(0 AS BIGINT)) - CASE WHEN {own} THEN 1 ELSE 0 END)"
                )
                sum_expr = (
                    "(COALESCE(g.total, 0.0) "
                    f"- CASE WHEN {own} THEN COALESCE(d.amount, 0.0) ELSE 0.0 END)"
                )
                eb_expr = (
                    f"CASE WHEN ({cnt_expr}) > 0 "
                    f"THEN (({sum_expr}) + {eb_cohort_prior} * COALESCE(b.__global_loo_mean, ({sum_expr}) / ({cnt_expr}))) "
                    f"/ (({cnt_expr}) + {eb_cohort_prior}) "
                    f"ELSE NULL END"
                )
                # Strict `>` on m.t prevents any timed link at or after eff_ts from leaking!
                con.execute(
                    f"""
                    CREATE TABLE __oh_cfeat_{idx} AS
                    SELECT
                        b.__pos__,
                        CAST({cnt_expr} AS DOUBLE) AS c_cnt,
                        CASE WHEN ({cnt_expr}) > 0 THEN ({sum_expr}) / ({cnt_expr}) ELSE NULL END AS c_mean,
                        {eb_expr} AS c_eb_mean
                    FROM __oh_base b
                    ASOF LEFT JOIN __oh_members_{idx} m
                        ON b.entity = m.entity AND b.eff_ts > m.t
                    ASOF LEFT JOIN __oh_totals_{idx} g
                        ON m.cohort = g.cohort AND b.eff_ts >= g.t
                    ASOF LEFT JOIN __oh_donors_{idx} d
                        ON b.entity = d.entity AND b.eff_ts >= d.t
                    """
                )
                con.execute(f"DROP TABLE IF EXISTS __oh_members_{idx}")
                con.execute(f"DROP TABLE IF EXISTS __oh_donors_{idx}")
                con.execute(f"DROP TABLE IF EXISTS __oh_totals_{idx}")
                active_cohorts.append((idx, cpath))

            sanitized_cache.clear()
        con.execute("DROP TABLE IF EXISTS __oh_lbl_ticks")

        # 4) Final projection producing row-aligned stationary feature matrix.
        # Note: LOO global matured prior is used ONLY internally for Empirical Bayes shrinkage
        # (never emitted raw as a feature, avoiding OOD monotonic timestamp-drift extrapolation).
        select_cols: list[str] = [
            "b.row_id",
            "b.oh__matured_count",
            "b.oh__matured_mean",
            f"CASE WHEN b.oh__matured_count > 0 "
            f"THEN (b.__e_sum + {eb_entity_prior} * COALESCE(b.__global_loo_mean, b.oh__matured_mean)) "
            f"/ (b.oh__matured_count + {eb_entity_prior}) "
            f"ELSE NULL END AS oh__matured_eb_mean",
            "b.oh__matured_last",
            "b.oh__matured_lag2",
            "b.oh__matured_lag3",
            "b.oh__matured_std",
            "b.oh__matured_min",
            "b.oh__matured_max",
            "b.oh__matured_recent_mean",
            "b.oh__matured_last - b.oh__matured_mean AS oh__matured_trend",
            "b.oh__days_since_last_matured",
            "b.oh__days_since_last_anchor",
        ]

        cohort_joins: list[str] = []
        for idx, cpath in active_cohorts:
            cohort_joins.append(f"LEFT JOIN __oh_cfeat_{idx} cf{idx} ON b.__pos__ = cf{idx}.__pos__")
            p = f"oh__peer_{cpath.stem}__"
            select_cols.extend(
                [
                    f"cf{idx}.c_cnt AS {_quote(p + 'cnt')}",
                    f"cf{idx}.c_mean AS {_quote(p + 'mean')}",
                    f"cf{idx}.c_eb_mean AS {_quote(p + 'eb_mean')}",
                ]
            )

        sql = f"""
        SELECT
            {", ".join(select_cols)}
        FROM __oh_base b
        {" ".join(cohort_joins)}
        ORDER BY b.__pos__
        """

        out_df = con.execute(sql).df()
        con.execute("DROP TABLE IF EXISTS __oh_base")
        for idx, _ in active_cohorts:
            con.execute(f"DROP TABLE IF EXISTS __oh_cfeat_{idx}")
        if bool(plan.get("stationary_only", True)):
            keep_cols = ["row_id", *filter_stationary_oh_columns(list(out_df.columns))]
            out_df = out_df[keep_cols]
        return out_df
    finally:
        con.close()
        registered_refs.clear()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        gc.collect()


def build_outcome_history_features(
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    label_history: pd.DataFrame,
    *,
    horizon_timedelta: pd.Timedelta | datetime.timedelta | str | float | int | None,
    cutoff_column: str,
    entity_col: str,
    target_col: str,
    time_columns: dict[str, str],
    entity_table: str | None = None,
    primary_keys: dict[str, str | None] | None = None,
    foreign_keys: dict[str, dict[str, str]] | None = None,
    visible_cutoff: pd.Timestamp | str | None = None,
    label_time_col: str | None = None,
    stationary_only: bool = True,
    eb_entity_prior: float = DEFAULT_EB_ENTITY_PRIOR,
    eb_cohort_prior: float = DEFAULT_EB_COHORT_PRIOR,
    max_cohorts: int = DEFAULT_MAX_COHORTS,
    threads: int = 8,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
) -> OutcomeHistoryResult:
    """Build matured entity outcome history + LOO peer cohort features via DuckDB.

    Parameters
    ----------
    examples:
        Seed rows containing ``entity_col`` and ``cutoff_column`` (plus optional ``row_id``).
    tables:
        Database tables (already censored to the phase boundary).
    label_history:
        Fitting labels table containing ``entity_col``, ``label_time_col`` (or ``cutoff_column``),
        and ``target_col``. On ``InnerSplit``, pass ONLY ``train`` labels with
        ``visible_cutoff=val_timestamp``; on ``OuterSplit``, pass ``train+val`` labels with
        ``visible_cutoff=test_timestamp``.
    horizon_timedelta:
        Positive forward label horizon ``H`` such that a label anchored at ``anchor`` becomes
        observable strictly at ``known_at = anchor + H``.
    """
    td = _coerce_horizon(horizon_timedelta)
    cutoff_ts = _coerce_cutoff(visible_cutoff)
    lbl_tcol = str(label_time_col or cutoff_column)

    cohort_cutoff = cutoff_ts
    if cohort_cutoff is None and len(label_history) > 0 and lbl_tcol in label_history.columns:
        lbl_ts = _to_naive_timestamps(label_history[lbl_tcol]).dropna()
        if len(lbl_ts) > 0:
            cohort_cutoff = pd.Timestamp(lbl_ts.max())

    cohorts = (
        discover_cohort_paths(
            tables,
            entity_table=entity_table,
            primary_keys=primary_keys,
            foreign_keys=foreign_keys,
            max_cohorts=max_cohorts,
            time_columns=time_columns,
            cutoff=cohort_cutoff,
        )
        if td is not None
        else []
    )

    plan: dict[str, Any] = {
        "horizon_ns": int(td.value) if td is not None else None,
        "cutoff_column": str(cutoff_column),
        "entity_col": str(entity_col),
        "label_time_col": lbl_tcol,
        "target_col": str(target_col),
        "entity_table": entity_table,
        "time_columns": dict(time_columns),
        "primary_keys": dict(primary_keys or {}),
        "visible_cutoff": cutoff_ts.isoformat() if cutoff_ts is not None else None,
        "stationary_only": bool(stationary_only),
        "eb_entity_prior": float(eb_entity_prior),
        "eb_cohort_prior": float(eb_cohort_prior),
        "cohorts": [c.to_dict() for c in cohorts],
    }
    plan["cache_key"] = outcome_history_cache_key(plan)

    feats = _execute_outcome_history(
        examples,
        tables,
        label_history,
        plan,
        threads=threads,
        memory_limit=memory_limit,
        temp_directory=temp_directory,
    )
    feat_cols = [c for c in feats.columns if c != "row_id"]
    non_null_cols = [c for c in feat_cols if feats[c].notna().any()]
    stats = {
        "n_features": len(feat_cols),
        "n_non_null_features": len(non_null_cols),
        "n_cohorts": len(cohorts),
        "cohort_stems": [c.stem for c in cohorts],
        "horizon_days": round(float(td.total_seconds()) / 86400.0, 4) if td is not None else None,
        "visible_cutoff": plan["visible_cutoff"],
        "stationary_only": bool(stationary_only),
        "cache_key": plan["cache_key"],
    }
    return OutcomeHistoryResult(features=feats, plan=plan, stats=stats)


def apply_outcome_history_plan(
    plan: dict[str, Any],
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    label_history: pd.DataFrame,
    *,
    threads: int = 8,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Replay a previously built outcome-history ``plan`` on new examples or tables."""
    return _execute_outcome_history(
        examples,
        tables,
        label_history,
        plan,
        threads=threads,
        memory_limit=memory_limit,
        temp_directory=temp_directory,
    )


__all__ = [
    "CohortPath",
    "DEFAULT_EB_COHORT_PRIOR",
    "DEFAULT_EB_ENTITY_PRIOR",
    "DEFAULT_MAX_COHORTS",
    "NON_STATIONARY_OH_EXACT",
    "OutcomeHistoryResult",
    "apply_outcome_history_plan",
    "build_outcome_history_features",
    "discover_cohort_paths",
    "filter_stationary_oh_columns",
    "outcome_history_cache_key",
]
