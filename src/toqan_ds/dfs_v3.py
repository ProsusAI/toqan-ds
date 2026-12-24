# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""DFS v3: Schema-driven zero-LLM DuckDB Deep Feature Synthesis engine.

Implements five general, domain-agnostic point-in-time primitives strictly enforcing
``event_time < seed_time`` across all 1-hop, 2-hop, macro, and cohort queries:

- **P1**: Continuous multi-scale exponential decay intensities & weighted means,
  exact k-th-last recency (``days_since_last_{2,3,5}``), distinct-timestamp inter-event
  gaps (``median_gap_days``, ``recency_to_median_gap``, ``gap_acceleration``),
  single-pass temporal Shannon entropy (``month_entropy``, ``quarter_entropy``), and
  Gamma-Poisson / left-censoring-corrected activity rate features.
- **P2**: Macro volume normalization and causal historical-database peer standing
  (``causal_peer_rank_*`` via precomputed active-peer quantile streams strictly ``< seed_time``,
  never using other prediction rows).
- **P3**: Automatic 2-hop bipartite DuckDB message passing (``A <- Event -> B``) via
  precomputed ``ASOF`` cumulative profiles of sibling entities ``B`` (plus secondary
  2-hop timed tables ``B <- Event2`` attached through ``A``'s latest connected ``B``).
- **P4**: Strictly pre-cutoff peer/cohort context on auto-detected bounded entity
  categoricals (``2 <= n_unique <= 2000`` with HTML/whitespace normalization), lookup
  date-to-age conversion, calendar-drift guard (dropping ``seed__month`` by default),
  and YoY seasonal ratios when training span exceeds 400 days.
- **P5**: API-safe compact feature budgeting (default ``<= 80``), ``float32`` numeric
  output, DuckDB ``memory_limit`` + spill directory, and bounded cutoff batching.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import re
import tempfile
from collections import Counter
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .world import (
    LARGE_EVENT_TABLE_ROWS,
    Snapshot,
    evenly_spaced_positions,
    infer_snapshot_spec,
    is_nested_column,
    sanitize_frame_for_duckdb,
)

log = logging.getLogger(__name__)

V3_BASE_WINDOWS_DAYS: tuple[int, ...] = (1, 3, 7, 14, 28, 90)
V3_NUM_BASE_WINDOWS_DAYS: tuple[int, ...] = (3, 7, 28, 90)
V3_BASE_DECAY_TAUS: tuple[int, ...] = (2, 7, 30, 120)
V3_MAX_SIBLING_FKS = 4
V3_MAX_BP_NUM_COLS = 2
V3_MAX_B_EXTRA_TABLES = 12
V3_MAX_E2_NUM_COLS = 8
V3_MAX_PEER_CAT_COLS = 16
V3_MAX_PARENT_CAT_COLS = 16
V3_MAX_PARENT_NUM_COLS = 16
V3_MAX_PARENT_COLS = 8
V3_MAX_ENUM_COLS = 12
V3_MAX_ENUM_VALS = 5
V3_ENUM_MAX_DISTINCT = 8
V3_MAX_3HOP_TARGETS = 4
V3_MAX_3HOP_NUM_COLS = 2
V3_MAX_STATIC_GRAPH_EVENTS = 4
V3_PEER_MIN_UNIQUE = 2
V3_PEER_MAX_UNIQUE = 2000
V3_PEER_MIN_COVERAGE = 0.10
V3_PEER_MIN_MEDIAN_GROUP_SIZE = 3
V3_PEER_RANK_MIN_PEERS = 5
V3_PEER_RANK_MAX_SAMPLED_ENTITIES = 20_000
V3_PEER_RANK_TARGET_SAMPLED_ENTITIES = 18_000
V3_PEER_RANK_TARGET_TICKS = 50
V3_PEER_RANK_MAX_SMALL_TICK_DAYS = 90
V3_PEER_RANK_MIN_WINDOW_DAYS = 30
V3_PEER_RANK_MAX_WINDOW_DAYS = 365
V3_CUTOFF_BATCH_SIZE = 16
V3_MAX_BATCH_EXAMPLE_ROWS = 400_000
V3_MAX_AGG_NUM_COLS_PER_STEP = 24
V3_MAX_PARENT_CAT_COLS_PER_STEP = 6
V3_COMPACT_MAX_FEATURES = 80
V3_FIXED_CUTOFF = "2000-01-01"
V3_CORR_THRESHOLD = 0.98
V3_CORR_SAMPLE = 50_000
_V3_F32_CLIP_MAX = float(np.float64(np.finfo(np.float32).max) * 0.99)
SAFE_COL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _quote(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


_CGROUP_V2_MEM_MAX = "/sys/fs/cgroup/memory.max"
_CGROUP_V1_MEM_LIMIT = "/sys/fs/cgroup/memory/memory.limit_in_bytes"
_CGROUP_UNLIMITED_THRESHOLD = 1 << 60


def _read_cgroup_memory_limit_bytes(
    *,
    v2_path: str | os.PathLike[str] = _CGROUP_V2_MEM_MAX,
    v1_path: str | os.PathLike[str] = _CGROUP_V1_MEM_LIMIT,
) -> int | None:
    """Return Linux cgroup v2/v1 memory limit in bytes, or None if unlimited/unavailable."""
    for path in (v2_path, v1_path):
        try:
            with open(path, encoding="utf-8") as fh:
                raw = fh.read().strip()
        except OSError:
            continue
        if not raw or raw.lower() == "max":
            continue
        try:
            val = int(raw)
        except ValueError:
            continue
        if 0 < val < _CGROUP_UNLIMITED_THRESHOLD:
            return val
    return None


def _default_memory_limit(
    *,
    cgroup_v2_path: str | os.PathLike[str] = _CGROUP_V2_MEM_MAX,
    cgroup_v1_path: str | os.PathLike[str] = _CGROUP_V1_MEM_LIMIT,
) -> str:
    """Compute 60% of available RAM (min of host and Linux cgroup limit) for DuckDB 1.x/2.x."""
    host_bytes: int | None = None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        total = int(pages) * int(page_size)
        if total > 0:
            host_bytes = total
    except (ValueError, OSError, AttributeError):
        pass

    cgroup_bytes = _read_cgroup_memory_limit_bytes(
        v2_path=cgroup_v2_path,
        v1_path=cgroup_v1_path,
    )
    if host_bytes is not None and cgroup_bytes is not None:
        eff_bytes = min(host_bytes, cgroup_bytes)
    elif cgroup_bytes is not None:
        eff_bytes = cgroup_bytes
    elif host_bytes is not None:
        eff_bytes = host_bytes
    else:
        return "8GiB"

    # no fixed 1 GiB floor: on small containers it exceeded the cgroup limit and caused OOM kills
    limit_mib = max(64, int((eff_bytes * 0.60) // (1024 * 1024)))
    return f"{limit_mib}MiB"


def _make_temp_spill_dir(
    temp_directory: str | os.PathLike[str] | None,
    *,
    prefix: str,
) -> tempfile.TemporaryDirectory[str]:
    """Create an isolated temporary spill directory (honors TMPDIR when ``temp_directory`` is None)."""
    if temp_directory is None:
        return tempfile.TemporaryDirectory(prefix=prefix)
    base_dir = os.fspath(temp_directory)
    os.makedirs(base_dir, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=base_dir)


def _normalize_scalar_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).replace("&amp;", "&").replace("&quot;", '"').replace("&nbsp;", " ")
    s = _HTML_TAG_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip().lower()
    return s if s else None


def _sql_norm_str(expr: str) -> str:
    """DuckDB SQL expression for generic HTML/whitespace string normalization."""
    cleaned = (
        f"replace(replace(replace(CAST({expr} AS VARCHAR), '&amp;', '&'), '&quot;', '\"'), '&nbsp;', ' ')"
    )
    no_html = f"regexp_replace({cleaned}, '<[^>]+>', ' ', 'g')"
    collapsed = f"regexp_replace({no_html}, '\\\\s+', ' ', 'g')"
    return f"nullif(lower(trim({collapsed})), '')"


def _tie_expr(time_ref: str, child_key_ref: str | None, fallback_ref: str) -> str:
    if child_key_ref:
        return f"struct_pack(t := {time_ref}, k := coalesce(CAST({child_key_ref} AS VARCHAR), ''))"
    return f"struct_pack(t := {time_ref}, k := coalesce(CAST({fallback_ref} AS VARCHAR), ''))"


def _to_naive_timestamps(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        return ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def _sample_pre_cutoff(
    frame: pd.DataFrame,
    time_col: str | None,
    cutoff: pd.Timestamp | None,
    *,
    max_rows: int,
) -> pd.DataFrame:
    """Subsample strictly pre-cutoff rows by integer index before slicing to avoid full-table copies."""
    if time_col and cutoff is not None and time_col in frame.columns:
        tser = _to_naive_timestamps(frame[time_col])
        cut_ts = pd.Timestamp(cutoff)
        if cut_ts.tzinfo is not None:
            cut_ts = cut_ts.tz_convert("UTC").tz_localize(None)
        idx = np.flatnonzero((tser < cut_ts).to_numpy(dtype=bool, na_value=False))
        if len(idx) > max_rows:
            idx = idx[evenly_spaced_positions(len(idx), max_rows)]
        return frame if len(idx) == len(frame) else frame.iloc[idx]
    if len(frame) > max_rows:
        return frame.iloc[evenly_spaced_positions(len(frame), max_rows)]
    return frame


def _compute_train_span_days(
    snap: Snapshot,
    children_raw: list[tuple[str, str]],
    last_train_cutoff: pd.Timestamp | None,
) -> float:
    if last_train_cutoff is None:
        return 0.0
    cut_ts = pd.Timestamp(last_train_cutoff)
    if cut_ts.tzinfo is not None:
        cut_ts = cut_ts.tz_convert("UTC").tz_localize(None)
    min_times: list[pd.Timestamp] = []
    for cname, _ in children_raw:
        tcol = snap.spec.tables[cname].time
        if not tcol or tcol not in snap.frames[cname].columns:
            continue
        ts = _to_naive_timestamps(snap.frames[cname][tcol])
        valid = ts[ts < cut_ts]
        if len(valid) > 0:
            min_times.append(pd.Timestamp(valid.min()))
    if not min_times:
        return 0.0
    return max(0.0, (cut_ts - min(min_times)).total_seconds() / 86400.0)


def _select_v3_windows_and_taus(
    span_days: float,
    override_windows: tuple[int, ...] | list[int] | None = None,
) -> tuple[list[int], list[int], list[int]]:
    if override_windows is not None:
        windows = sorted({int(w) for w in override_windows if int(w) > 0})
        num_windows = list(windows)
    else:
        windows = list(V3_BASE_WINDOWS_DAYS)
        num_windows = list(V3_NUM_BASE_WINDOWS_DAYS)
        if span_days > 180.0:
            windows.append(365)
            num_windows.append(365)
        if span_days > 730.0:
            windows.append(730)
            num_windows.append(730)
        windows = sorted(set(windows))
        num_windows = sorted(set(num_windows))

    taus = list(V3_BASE_DECAY_TAUS)
    if span_days > 365.0:
        taus.append(365)
    taus = sorted(set(taus))
    return windows, num_windows, taus


def _detect_peer_cohorts(
    snap: Snapshot,
    entity_lookups_plan: list[dict[str, Any]],
    entity_key: str,
    train_entities: pd.Series,
    children_plan: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Auto-detect bounded categorical columns on entity lookups strictly from training entities."""
    if not entity_lookups_plan or not children_plan:
        return []

    # Primary child table = largest timed event table linking to entity_key
    primary_child = max(
        children_plan,
        key=lambda ch: (len(snap.frames[ch["table"]]), ch["table"]),
    )
    train_ent_set = set(train_entities.dropna().tolist())
    candidates: list[tuple[float, int, str, str, bool]] = []

    for lkp in entity_lookups_plan:
        tname = lkp["table"]
        lkp_key = lkp.get("key") or entity_key
        df = snap.frames[tname]
        if lkp_key not in df.columns:
            continue
        sub = df[df[lkp_key].isin(train_ent_set)] if train_ent_set else df
        if len(sub) < 10:
            continue
        col_types: dict[str, str] = lkp.get("column_types") or {}
        for col, ctype in sorted(col_types.items()):
            if ctype not in ("category", "list"):
                continue
            if ctype == "list":
                raw_vals = sub[col].map(
                    lambda v: (
                        v[0]
                        if isinstance(v, (list, tuple, np.ndarray)) and len(v) > 0
                        else None
                    )
                )
            else:
                raw_vals = sub[col]
            normed = raw_vals.map(_normalize_scalar_str)
            cov = float(normed.notna().mean())
            if cov < V3_PEER_MIN_COVERAGE:
                continue
            vc = normed.dropna().value_counts()
            n_uniq = int(len(vc))
            if not (V3_PEER_MIN_UNIQUE <= n_uniq <= V3_PEER_MAX_UNIQUE):
                continue
            med_size = float(vc.median()) if len(vc) > 0 else 0.0
            if med_size < V3_PEER_MIN_MEDIAN_GROUP_SIZE:
                continue
            # Prefer moderate cardinality (5..200) and high coverage
            ideal_dist = abs(np.log1p(n_uniq) - np.log1p(30.0))
            score = cov * 5.0 - 0.3 * ideal_dist
            candidates.append((-score, n_uniq, tname, col, ctype == "list"))

    candidates.sort()
    lkp_key_by_tbl = {lkp["table"]: (lkp.get("key") or entity_key) for lkp in entity_lookups_plan}
    cohorts: list[dict[str, Any]] = []
    for _, n_uniq, tname, col, is_list in candidates[:V3_MAX_PEER_CAT_COLS]:
        cohorts.append({
            "lookup_table": tname,
            "lookup_key": lkp_key_by_tbl.get(tname, entity_key),
            "column": col,
            "is_list": is_list,
            "n_unique_train": n_uniq,
            "child_table": primary_child["table"],
            "child_link": primary_child["link"],
            "child_time": primary_child["time"],
        })
    return cohorts


def _safe_val_tag(raw: Any) -> str:
    tag = re.sub(r"[^A-Za-z0-9]+", "_", str(raw)).strip("_").lower()[:24]
    return tag or "val"


def _sql_escape_str(val: str) -> str:
    return val.replace("'", "''")


def _informativeness(coverage: float, non_mode: float, n_unique: int) -> float:
    """Scale-invariant column score: coverage x share outside the most common value x cardinality."""
    card_norm = math.log1p(min(n_unique, 1000)) / math.log1p(1000.0)
    return coverage * non_mode * (0.5 + 0.5 * card_norm)


def _detect_enum_columns(
    csub: pd.DataFrame,
    col_types: dict[str, str],
    *,
    limit: int = V3_MAX_ENUM_COLS,
) -> list[dict[str, Any]]:
    """Detect low-cardinality discrete string or integer-enum columns strictly on pre-cutoff train slice.

    When more than ``limit`` columns qualify, the most informative ones are kept
    (same score as the numeric peer-rank columns).
    """
    if len(csub) < 10:
        return []
    candidates: list[tuple[int, float, str, float, dict[str, Any]]] = []
    for col, ctype in sorted(col_types.items()):
        if ctype not in ("category", "number"):
            continue
        if col not in csub.columns:
            continue
        s = csub[col].dropna()
        if len(s) < 10:
            continue
        cov = float(len(s)) / float(len(csub))
        if cov < 0.05:
            continue
        is_int_enum = False
        if ctype == "number":
            arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
            fin = arr[np.isfinite(arr)]
            if len(fin) < 10:
                continue
            if not np.all(np.isclose(fin, np.round(fin), rtol=0.0, atol=1e-9)):
                continue
            int_vals = np.round(fin).astype(np.int64)
            uniq_vals, counts = np.unique(int_vals, return_counts=True)
            n_uniq = int(len(uniq_vals))
            if not (2 <= n_uniq <= V3_ENUM_MAX_DISTINCT):
                continue
            mode_count = int(counts.max())
            order = np.argsort(-counts, kind="stable")
            top_vals = [int(uniq_vals[i]) for i in order[:V3_MAX_ENUM_VALS]]
            is_int_enum = True
        else:
            s_str = s.astype(str).str.strip()
            s_str = s_str[s_str.str.len() > 0]
            if len(s_str) < 10:
                continue
            vc = s_str.value_counts()
            n_uniq = int(len(vc))
            if not (2 <= n_uniq <= V3_ENUM_MAX_DISTINCT):
                continue
            mode_count = int(vc.iloc[0])
            # Sort by descending count, then alphabetically for determinism
            items = sorted(vc.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
            top_vals = [str(k) for k, _ in items[:V3_MAX_ENUM_VALS]]

        # Deduplicate safe tags deterministically
        used_tags: set[str] = set()
        val_entries: list[dict[str, Any]] = []
        for idx_v, v in enumerate(top_vals):
            base_tag = _safe_val_tag(v)
            tag = base_tag if base_tag not in used_tags else f"{base_tag}_{idx_v}"
            used_tags.add(tag)
            val_entries.append({"val": v, "tag": tag})
        n_valid = len(fin) if is_int_enum else len(s_str)
        candidates.append((
            n_uniq,
            -cov,
            col,
            _informativeness(cov, 1.0 - mode_count / n_valid, n_uniq),
            {"column": col, "is_int": is_int_enum, "values": val_entries},
        ))

    if len(candidates) > limit:
        candidates = sorted(candidates, key=lambda x: (-round(x[3], 6), x[1], x[2]))[:limit]
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    return [c[4] for c in candidates]


def _rank_numeric_columns(
    sub: pd.DataFrame,
    cols: list[str],
    *,
    limit: int,
) -> list[str]:
    """Rank numeric columns by scale-invariant pre-cutoff informativeness (coverage, variance, non-mode, cardinality)."""
    ordered = sorted(cols)
    if limit <= 0 or not ordered:
        return []
    n_rows = len(sub)
    if n_rows == 0:
        return ordered[:limit]
    scored: list[tuple[int, float, float, str]] = []
    for col in ordered:
        if col not in sub.columns:
            scored.append((0, 0.0, 0.0, col))
            continue
        vals = pd.to_numeric(sub[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        fin = vals[np.isfinite(vals)]
        n_fin = len(fin)
        cov = float(n_fin) / float(n_rows)
        if n_fin < 2:
            scored.append((0, 0.0, -round(cov, 4), col))
            continue
        uniq, counts = np.unique(fin, return_counts=True)
        n_uniq = int(len(uniq))
        if n_uniq < 2:
            scored.append((0, 0.0, -round(cov, 4), col))
            continue
        non_mode = 1.0 - float(counts.max()) / float(n_fin)
        scored.append((-1, -round(_informativeness(cov, non_mode, n_uniq), 6), -round(cov, 4), col))
    scored.sort()
    return [c for _, _, _, c in scored[:limit]]


def _rank_categorical_columns(
    sub: pd.DataFrame,
    cols: list[str],
    *,
    limit: int,
) -> list[str]:
    """Rank categorical columns by pre-cutoff coverage, non-mode fraction, and bounded cardinality."""
    ordered = sorted(cols)
    if limit <= 0 or not ordered:
        return []
    n_rows = len(sub)
    if n_rows == 0:
        return ordered[:limit]
    log_cap = math.log1p(100.0)
    scored: list[tuple[int, float, float, str]] = []
    for col in ordered:
        if col not in sub.columns:
            scored.append((0, 0.0, 0.0, col))
            continue
        nonnull = sub[col].dropna()
        n_valid = len(nonnull)
        cov = float(n_valid) / float(n_rows)
        if n_valid < 2:
            scored.append((0, 0.0, -round(cov, 4), col))
            continue
        vc = nonnull.astype(str).value_counts()
        n_uniq = int(len(vc))
        if n_uniq < 2:
            scored.append((0, 0.0, -round(cov, 4), col))
            continue
        non_mode = 1.0 - float(vc.iloc[0]) / float(n_valid)
        uniq_ratio = float(n_uniq) / float(n_valid)
        non_id = 1.0 - min(1.0, max(0.0, (uniq_ratio - 0.5) / 0.5))
        card_norm = math.log1p(min(n_uniq, 100)) / log_cap
        info_score = cov * non_mode * (0.3 + 0.7 * card_norm) * (0.2 + 0.8 * non_id)
        scored.append((-1, -round(info_score, 6), -round(cov, 4), col))
    scored.sort()
    return [c for _, _, _, c in scored[:limit]]


def _limit_parent_columns(
    sub: pd.DataFrame, numbers: list[str], categories: list[str], *, limit: int
) -> tuple[list[str], list[str]]:
    """Keep the ``limit`` most informative parent columns, ranking numerics and categories together."""
    cols = [*numbers, *categories]
    if len(cols) <= limit:
        return numbers, categories
    scores: dict[str, float] = {}
    for col in cols:
        nonnull = sub[col].dropna()
        if len(nonnull) < 2:
            scores[col] = 0.0
            continue
        counts = nonnull.astype(str).value_counts()
        scores[col] = _informativeness(
            len(nonnull) / len(sub), 1.0 - float(counts.iloc[0]) / len(nonnull), int(len(counts))
        )
    keep = set(sorted(cols, key=lambda c: (-round(scores[c], 6), c))[: max(0, limit)])
    return [c for c in numbers if c in keep], [c for c in categories if c in keep]


def _score_fk_column(sub: pd.DataFrame, col: str) -> tuple[bool, float, float]:
    """Return ``(is_non_constant, coverage, non_mode_fraction)`` for an FK column on a pre-cutoff slice."""
    n_rows = len(sub)
    if n_rows == 0 or col not in sub.columns:
        return False, 0.0, 0.0
    nonnull = sub[col].dropna()
    n_valid = len(nonnull)
    cov = float(n_valid) / float(n_rows)
    if n_valid < 2:
        return False, cov, 0.0
    vc = nonnull.value_counts()
    if len(vc) < 2:
        return False, cov, 0.0
    non_mode = 1.0 - float(vc.iloc[0]) / float(n_valid)
    return True, cov, non_mode


def _discover_b_extra_tables(
    snap: Snapshot,
    *,
    entity_key: str,
    entity_table: str | None = None,
    parent_table: str,
    parent_key: str,
    parent_link_child: str,
    last_train_cutoff: pd.Timestamp | None,
    profile_fn,
) -> list[dict[str, Any]]:
    """Discover timed tables E2 linking to sibling parent B without directly linking to entity A."""
    scored: list[tuple[int, int, str, str, dict[str, Any]]] = []
    for ename in sorted(snap.spec.feature_tables()):
        if ename == parent_link_child or ename == parent_table or ename == entity_table:
            continue
        espec = snap.spec.tables[ename]
        if espec.time is None:
            continue
        eframe = snap.frames[ename]
        # Skip tables already directly linked to entity A
        if entity_table and entity_table in espec.links.values():
            continue
        if not entity_table and entity_key in eframe.columns:
            continue
        # Every FK pointing to parent_table is its own path
        b_links = [fk for fk, tgt in sorted(espec.links.items()) if tgt == parent_table]
        if not b_links and parent_key in eframe.columns and parent_key != espec.time:
            b_links = [parent_key]
        if not b_links:
            continue

        reserved = {c for c in (espec.key, espec.time, *b_links, *espec.links) if c}
        e_types = profile_fn(
            eframe,
            reserved=reserved,
            time_col=espec.time,
            cutoff=last_train_cutoff,
        )
        raw_num_cols = sorted(c for c, k in e_types.items() if k == "number")
        if len(raw_num_cols) > V3_MAX_E2_NUM_COLS:
            esub = _sample_pre_cutoff(eframe, espec.time, last_train_cutoff, max_rows=50_000)
            num_cols = _rank_numeric_columns(esub, raw_num_cols, limit=V3_MAX_E2_NUM_COLS)
        else:
            num_cols = raw_num_cols
        for b_link in b_links:
            entry = {
                "table": ename,
                "link": b_link,
                "time": espec.time,
                "numbers": num_cols,
            }
            scored.append((-len(num_cols), -len(eframe), ename, b_link, entry))

    scored.sort(key=lambda x: x[:4])
    return [s[4] for s in scored[:V3_MAX_B_EXTRA_TABLES]]


def _discover_static_graph_tables(
    snap: Snapshot,
    *,
    entity_key: str,
    entity_table: str | None,
    last_train_cutoff: pd.Timestamp | None,
    profile_fn,
) -> list[dict[str, Any]]:
    """Discover static 1-to-many association / graph tables (e.g. self-join or bridge with time=None)."""
    if not entity_table or entity_table not in snap.spec.tables:
        return []
    graphs: list[dict[str, Any]] = []
    for gname in sorted(snap.spec.feature_tables()):
        if gname == entity_table:
            continue
        gspec = snap.spec.tables[gname]
        if gspec.time is not None:
            continue
        if gspec.key == entity_key:
            continue
        gframe = snap.frames[gname]
        ent_fks = [
            fk for fk, tgt in sorted(gspec.links.items())
            if tgt == entity_table and fk in gframe.columns
        ]
        if not ent_fks:
            continue
        gsub = _sample_pre_cutoff(gframe, gspec.time, last_train_cutoff, max_rows=50_000) if len(gspec.links) > 2 else None
        for ent_fk in ent_fks:
            other_fks = [
                (fk, tgt) for fk, tgt in sorted(gspec.links.items())
                if fk != ent_fk and fk in gframe.columns and tgt in snap.spec.tables
            ]
            if len(other_fks) > 1:
                fk_scored: list[tuple[int, int, float, int, str, str]] = []
                sample_df = gsub if gsub is not None else _sample_pre_cutoff(gframe, gspec.time, last_train_cutoff, max_rows=50_000)
                for fk, tgt in other_fks:
                    is_var, fk_cov, fk_non_mode = _score_fk_column(sample_df, fk)
                    n_timed = sum(
                        1
                        for ename in snap.spec.feature_tables()
                        if ename != tgt
                        and snap.spec.tables[ename].time is not None
                        and any(
                            efk in snap.frames[ename].columns
                            and efk != snap.spec.tables[ename].time
                            and etgt == tgt
                            for efk, etgt in snap.spec.tables[ename].links.items()
                        )
                    )
                    fk_scored.append((
                        -int(is_var and fk_cov > 0.0),
                        -int(n_timed > 0),
                        -round(fk_cov * (0.5 + 0.5 * fk_non_mode), 6),
                        -n_timed,
                        fk,
                        tgt,
                    ))
                fk_scored.sort()
                other_fk, target_tbl = fk_scored[0][4], fk_scored[0][5]
            else:
                other_fk, target_tbl = other_fks[0] if other_fks else (None, None)
            # Find the largest timed event tables on target_tbl for strictly pre-cutoff neighbor activity
            nb_events: list[dict[str, Any]] = []
            if other_fk and target_tbl:
                ev_scored: list[tuple[int, str, str, dict[str, Any]]] = []
                for ename in sorted(snap.spec.feature_tables()):
                    espec = snap.spec.tables[ename]
                    if espec.time is None or ename == target_tbl:
                        continue
                    eframe = snap.frames[ename]
                    nb_links = [
                        fk for fk, tgt in sorted(espec.links.items())
                        if tgt == target_tbl and fk in eframe.columns and fk != espec.time
                    ]
                    if not nb_links:
                        continue
                    reserved = {c for c in (espec.key, espec.time, *espec.links) if c}
                    e_types = profile_fn(
                        eframe,
                        reserved=reserved,
                        time_col=espec.time,
                        cutoff=last_train_cutoff,
                    )
                    esub = _sample_pre_cutoff(eframe, espec.time, last_train_cutoff, max_rows=100_000)
                    enums = _detect_enum_columns(esub, e_types, limit=1)
                    top_enum = enums[0] if enums else None
                    if top_enum is not None:
                        top_enum = {
                            "column": top_enum["column"],
                            "is_int": top_enum["is_int"],
                            "values": top_enum["values"][:2],
                        }
                    for nb_link in nb_links:
                        ev_scored.append((
                            -len(eframe),
                            ename,
                            nb_link,
                            {
                                "table": ename,
                                "link": nb_link,
                                "time": espec.time,
                                "top_enum": top_enum,
                            },
                        ))
                ev_scored.sort(key=lambda x: x[:3])
                nb_events = [e[3] for e in ev_scored[:V3_MAX_STATIC_GRAPH_EVENTS]]

            graphs.append({
                "table": gname,
                "entity_fk": ent_fk,
                "other_fk": other_fk,
                "target_table": target_tbl,
                "neighbor_events": nb_events,
                "multi_role": len(ent_fks) > 1,
            })
            # For symmetric/self-join graphs (e.g. user/friend), include primary role first; cap at 2 roles
            if len(graphs) >= 2:
                break
    return graphs


def _discover_hop3_specs(
    snap: Snapshot,
    children_plan: list[dict[str, Any]],
    entity_table: str | None,
    *,
    last_train_cutoff: pd.Timestamp | None = None,
) -> list[dict[str, Any]]:
    """Discover 3-hop bridge-sibling target profiles (A <- Bridge -> B <- Bridge -> A' <- TargetE).

    Strictly causal via ``ts = GREATEST(Bridge.time, TargetE.time)`` and ``ex.seed_time > ts``.
    """
    if len(children_plan) < 2:
        return []
    # Candidate target child tables E on A (prefer numeric-rich non-entity timed child tables)
    target_scored: list[tuple[int, int, str, str, dict[str, Any]]] = []
    for ch in children_plan:
        tname = ch["table"]
        if entity_table and tname == entity_table:
            continue
        n_rows = len(snap.frames[tname])
        if n_rows > LARGE_EVENT_TABLE_ROWS:
            continue
        raw_num_cols = sorted(c for c, k in ch["columns"].items() if k == "number")
        if len(raw_num_cols) > V3_MAX_3HOP_NUM_COLS:
            tsub = _sample_pre_cutoff(snap.frames[tname], ch["time"], last_train_cutoff, max_rows=50_000)
            num_cols = _rank_numeric_columns(tsub, raw_num_cols, limit=V3_MAX_3HOP_NUM_COLS)
        else:
            num_cols = raw_num_cols
        # Skip pure 1-to-1 metadata tables with 0 numerics unless they are sparse outcome tables
        if not num_cols and n_rows == 0:
            continue
        target_scored.append((-len(num_cols), -n_rows, tname, ch["link"], {
            "table": tname,
            "link": ch["link"],
            "time": ch["time"],
            "numbers": num_cols,
        }))
    target_scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    targets = [t[4] for t in target_scored[:V3_MAX_3HOP_TARGETS]]
    if not targets:
        return []

    specs: list[dict[str, Any]] = []
    for c_idx, ch in enumerate(children_plan):
        b_tbl = ch["table"]
        if len(snap.frames[b_tbl]) > LARGE_EVENT_TABLE_ROWS:
            continue
        for p_idx, pinfo in enumerate(ch.get("parents", ())):
            pname = pinfo["table"]
            if entity_table and pname == entity_table:
                continue
            for tgt in targets:
                if tgt["table"] == b_tbl:
                    continue
                specs.append({
                    "child_idx": c_idx,
                    "parent_idx": p_idx,
                    "bridge_table": b_tbl,
                    "bridge_link": ch["link"],
                    "bridge_time": ch["time"],
                    "other_link": pinfo["link"],
                    "parent_table": pname,
                    "target_table": tgt["table"],
                    "target_link": tgt["link"],
                    "target_time": tgt["time"],
                    "target_numbers": tgt["numbers"],
                })
    return specs


def _build_child_peer_standing_spec(
    cframe: pd.DataFrame,
    link: str,
    time_col: str,
    last_train_cutoff: pd.Timestamp | None,
    rank_num_cols: list[str],
    taus: list[int],
) -> dict[str, Any] | None:
    """Fit causal historical-DB peer-standing grid constants strictly on pre-cutoff training events."""
    if len(cframe) < V3_PEER_RANK_MIN_PEERS or link not in cframe.columns or time_col not in cframe.columns:
        return None
    tser = _to_naive_timestamps(cframe[time_col])
    mask = tser.notna().to_numpy(dtype=bool, na_value=False) & cframe[link].notna().to_numpy(dtype=bool, na_value=False)
    if last_train_cutoff is not None:
        cut_ts = pd.Timestamp(last_train_cutoff)
        if cut_ts.tzinfo is not None:
            cut_ts = cut_ts.tz_convert("UTC").tz_localize(None)
        mask &= (tser < cut_ts).to_numpy(dtype=bool, na_value=False)
    idx = np.flatnonzero(mask)
    if len(idx) < V3_PEER_RANK_MIN_PEERS:
        return None
    ts_valid = tser.iloc[idx]
    min_ts = pd.Timestamp(ts_valid.min())
    max_ts = pd.Timestamp(ts_valid.max())
    if pd.isna(min_ts) or pd.isna(max_ts):
        return None
    n_entities = int(len(pd.unique(cframe[link].to_numpy(copy=False)[idx])))
    if n_entities < V3_PEER_RANK_MIN_PEERS:
        return None
    span_days = max(1.0, (max_ts - min_ts).total_seconds() / 86400.0)
    active_window_days = int(
        round(min(float(V3_PEER_RANK_MAX_WINDOW_DAYS), max(float(V3_PEER_RANK_MIN_WINDOW_DAYS), span_days / 4.0)))
    )
    if n_entities <= V3_PEER_RANK_MAX_SAMPLED_ENTITIES:
        sample_stride = 1
        tick_step_days = max(
            1,
            min(V3_PEER_RANK_MAX_SMALL_TICK_DAYS, int(math.ceil(span_days / float(V3_PEER_RANK_TARGET_TICKS)))),
        )
    else:
        # <= 20_000 uses stride 1 (exact all-entity quantiles); > 20_000 switches to
        # max(2, round(n / 18_000)) (~10k-18k deterministic hash sample) to bound peak
        # DuckDB scan work. Keep threshold and stride math unchanged for reproducibility.
        sample_stride = max(2, int(round(float(n_entities) / float(V3_PEER_RANK_TARGET_SAMPLED_ENTITIES))))
        tick_step_days = max(1, int(math.ceil(span_days / float(V3_PEER_RANK_TARGET_TICKS))))
    return {
        "anchor_ts": min_ts.strftime("%Y-%m-%d %H:%M:%S.%f"),
        "tick_step_days": int(tick_step_days),
        "active_window_days": int(active_window_days),
        "sample_stride": int(sample_stride),
        "rank_num_cols": list(rank_num_cols[:2]),
        "has_decay_short": 7 in taus,
        "has_decay_med": 30 in taus,
        "tau_long": int(taus[-1]),
    }


def _peer_rank_metric_tags(ps: dict[str, Any]) -> list[str]:
    tags = ["lc", "dsl"]
    if ps.get("has_decay_short"):
        tags.append("d7")
    if ps.get("has_decay_med"):
        tags.append("d30")
    for j in range(len(ps.get("rank_num_cols", ()))):
        tags.append(f"sum_{j}")
        tags.append(f"dm_{j}")
    return tags


def _sql_piecewise_quantile_rank(
    v_expr: str,
    pr_alias: str,
    metric_tag: str,
    *,
    reverse: bool = False,
    null_val: str = "NULL",
) -> str:
    """Smooth piecewise-linear quantile rank in [0, 1] against historical peer knots (q10..q90)."""
    q10 = f"{pr_alias}.q10_{metric_tag}"
    q25 = f"{pr_alias}.q25_{metric_tag}"
    q50 = f"{pr_alias}.q50_{metric_tag}"
    q75 = f"{pr_alias}.q75_{metric_tag}"
    q90 = f"{pr_alias}.q90_{metric_tag}"
    if reverse:
        u = f"(-CAST(({v_expr}) AS DOUBLE))"
        a1, a2, a3, a4, a5 = f"(-{q90})", f"(-{q75})", f"(-{q50})", f"(-{q25})", f"(-{q10})"
    else:
        u = f"CAST(({v_expr}) AS DOUBLE)"
        a1, a2, a3, a4, a5 = q10, q25, q50, q75, q90
    tol = f"GREATEST(ABS({a5} - {a1}), ABS({a3}), 1.0) * 1e-9"
    step_lo = f"GREATEST({a2} - {a1}, ({a5} - {a1}) * 0.25, {tol})"
    step_hi = f"GREATEST({a5} - {a4}, ({a5} - {a1}) * 0.25, {tol})"

    def _interp(p_lo: str, span: str, lo: str, hi: str, *, degenerate: str) -> str:
        return (
            f"CASE WHEN ({hi} - {lo}) <= {tol} THEN {degenerate} "
            f"ELSE {p_lo} + {span} * LEAST(1.0, GREATEST(0.0, ({u} - {lo}) / ({hi} - {lo}))) END"
        )

    lower_bound = (
        f"(CASE "
        f"WHEN {u} <= {a1} + {tol} THEN 0.10 "
        f"WHEN {u} <= {a2} + {tol} THEN {_interp('0.10', '0.15', a1, a2, degenerate='0.10')} "
        f"WHEN {u} <= {a3} + {tol} THEN {_interp('0.25', '0.25', a2, a3, degenerate='0.25')} "
        f"WHEN {u} <= {a4} + {tol} THEN {_interp('0.50', '0.25', a3, a4, degenerate='0.50')} "
        f"ELSE {_interp('0.75', '0.15', a4, a5, degenerate='0.75')} "
        f"END)"
    )
    upper_bound = (
        f"(CASE "
        f"WHEN {u} >= {a5} - {tol} THEN 0.90 "
        f"WHEN {u} >= {a4} - {tol} THEN {_interp('0.75', '0.15', a4, a5, degenerate='0.90')} "
        f"WHEN {u} >= {a3} - {tol} THEN {_interp('0.50', '0.25', a3, a4, degenerate='0.75')} "
        f"WHEN {u} >= {a2} - {tol} THEN {_interp('0.25', '0.25', a2, a3, degenerate='0.50')} "
        f"ELSE {_interp('0.10', '0.15', a1, a2, degenerate='0.25')} "
        f"END)"
    )
    return (
        f"(CASE "
        f"WHEN {a3} IS NULL THEN NULL "
        f"WHEN ({v_expr}) IS NULL THEN {null_val} "
        f"WHEN ({a5} - {a1}) <= {tol} THEN "
        f"(CASE WHEN {u} < {a1} - {tol} THEN 0.0 WHEN {u} > {a5} + {tol} THEN 1.0 ELSE 0.5 END) "
        f"WHEN {u} < {a1} - {tol} THEN 0.10 / (1.0 + ({a1} - {u}) / {step_lo}) "
        f"WHEN {u} > {a5} + {tol} THEN 1.0 - 0.10 / (1.0 + ({u} - {a5}) / {step_hi}) "
        f"ELSE 0.5 * ({lower_bound} + {upper_bound}) "
        f"END)"
    )


def _materialize_asof_streams(
    con: duckdb.DuckDBPyConnection,
    plan: dict[str, Any],
    max_seed_ts: pd.Timestamp,
    *,
    needed_streams: set[str] | None = None,
) -> list[str]:
    """Precompute strictly pre-cutoff ASOF cumulative streams ONCE per DuckDB connection."""
    ts_lit = f"TIMESTAMP '{max_seed_ts.strftime('%Y-%m-%d %H:%M:%S.%f')}'"
    entity_key = plan["entity_key"]
    created: list[str] = []

    def _want(tbl: str) -> bool:
        return needed_streams is None or tbl in needed_streams

    for idx, child in enumerate(plan.get("children", ())):
        cname = child["table"]
        tcol = child["time"]
        # P2: global macro event stream
        macro_tbl = f"__macro_stream_{idx}"
        if _want(macro_tbl):
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE {macro_tbl} AS\n"
                f"SELECT ts, sum(n) OVER (ORDER BY ts) AS cum_cnt, min(ts) OVER (ORDER BY ts) AS first_ts\n"
                f"FROM (\n"
                f"  SELECT {_quote(tcol)} AS ts, count(*) AS n\n"
                f"  FROM {_quote(cname)}\n"
                f"  WHERE {_quote(tcol)} IS NOT NULL AND {_quote(tcol)} < {ts_lit}\n"
                f"  GROUP BY {_quote(tcol)}\n"
                f")"
            )
            created.append(macro_tbl)

        # P2: strictly causal historical-database active-peer quantile stream (< seed_time)
        ps = child.get("peer_standing")
        peer_rank_tbl = f"__peer_rank_stream_{idx}"
        if ps and _want(peer_rank_tbl):
            link = child["link"]
            anchor_lit = f"TIMESTAMP '{ps['anchor_ts']}'"
            step_days = max(1, int(ps["tick_step_days"]))
            step_us = step_days * 86_400_000_000
            active_w = max(1, int(ps["active_window_days"]))
            stride = max(1, int(ps.get("sample_stride", 1)))
            rank_nums: list[str] = list(ps.get("rank_num_cols", ()))
            has_d7 = bool(ps.get("has_decay_short", False))
            has_d30 = bool(ps.get("has_decay_med", False))
            tau_long = max(1, int(ps.get("tau_long", 120)))

            hash_filter = f"\n    AND (hash({_quote(link)}) % {stride}) = 0" if stride > 1 else ""
            raw_num_cols = [
                f"TRY_CAST({_quote(col)} AS DOUBLE) AS nv_{j}"
                for j, col in enumerate(rank_nums)
            ]
            raw_extra = (",\n    " + ",\n    ".join(raw_num_cols)) if raw_num_cols else ""

            local_age_days = (
                f"(CAST(b * {step_us} - (epoch_us(ts) - epoch_us({anchor_lit})) AS DOUBLE) / 86400000000.0)"
            )
            bkt_aggs = [
                "count(*) AS b_cnt",
                "max(ts) AS b_max_ts",
            ]
            cum_cols = [
                "sum(b_cnt) OVER (PARTITION BY ek ORDER BY b) AS cum_cnt",
            ]
            dec_aggs: list[str] = []
            state_cols = [
                "ap.tk AS tk",
                "CAST(bc.cum_cnt AS DOUBLE) AS m_lc",
                "(epoch_us(ap.tk) - epoch_us(bc.b_max_ts)) / 86400000000.0 AS m_dsl",
            ]
            if has_d7:
                bkt_aggs.append(f"sum(exp(-{local_age_days} / 7.0)) AS b_d7")
                dec_aggs.append(
                    f"sum(b.b_d7 * exp(-CAST((ap.k - b.b) * {step_days} AS DOUBLE) / 7.0)) AS m_d7"
                )
                state_cols.append("da.m_d7 AS m_d7")
            if has_d30:
                bkt_aggs.append(f"sum(exp(-{local_age_days} / 30.0)) AS b_d30")
                dec_aggs.append(
                    f"sum(b.b_d30 * exp(-CAST((ap.k - b.b) * {step_days} AS DOUBLE) / 30.0)) AS m_d30"
                )
                state_cols.append("da.m_d30 AS m_d30")
            for j in range(len(rank_nums)):
                w_long = f"exp(-{local_age_days} / {float(tau_long)})"
                bkt_aggs.append(f"sum(nv_{j}) AS b_sv_{j}")
                bkt_aggs.append(f"sum(nv_{j} * {w_long}) AS b_dsum_{j}")
                bkt_aggs.append(f"sum(CASE WHEN nv_{j} IS NOT NULL THEN {w_long} END) AS b_dw_{j}")
                cum_cols.append(f"sum(b_sv_{j}) OVER (PARTITION BY ek ORDER BY b) AS cum_sv_{j}")
                lag_w = f"exp(-CAST((ap.k - b.b) * {step_days} AS DOUBLE) / {float(tau_long)})"
                dec_aggs.append(
                    f"(sum(b.b_dsum_{j} * {lag_w}) / nullif(sum(b.b_dw_{j} * {lag_w}), 0.0)) AS m_dm_{j}"
                )
                state_cols.append(f"bc.cum_sv_{j} AS m_sum_{j}")
                state_cols.append(f"da.m_dm_{j} AS m_dm_{j}")

            metric_tags = _peer_rank_metric_tags(ps)
            q_aggs = [
                f"quantile_cont(m_{tag}, [0.10, 0.25, 0.50, 0.75, 0.90]) AS qs_{tag}"
                for tag in metric_tags
            ]
            q_unpack: list[str] = []
            for tag in metric_tags:
                for q_i, q_lbl in enumerate(("q10", "q25", "q50", "q75", "q90"), start=1):
                    q_unpack.append(f"CAST(qs_{tag}[{q_i}] AS DOUBLE) AS {q_lbl}_{tag}")

            max_tau = tau_long if rank_nums else (30 if has_d30 else 7)
            max_bkt_lag = max(
                int(math.ceil(float(active_w) / float(step_days))),
                int(math.ceil(16.0 * float(max_tau) / float(step_days))),
            ) + 1

            dec_cte = ""
            dec_join = ""
            if dec_aggs:
                dec_cte = (
                    ",\ndec_agg AS (\n"
                    "  SELECT\n"
                    "    ap.k,\n"
                    "    ap.ek,\n    "
                    + ",\n    ".join(dec_aggs)
                    + "\n  FROM active_pairs ap\n"
                    "  JOIN bkt b\n"
                    "    ON b.ek = ap.ek\n"
                    "   AND b.b <= ap.k\n"
                    f"   AND b.b >= ap.k - {max_bkt_lag}\n"
                    "  GROUP BY ap.k, ap.ek\n"
                    ")"
                )
                dec_join = "\n  LEFT JOIN dec_agg da ON da.k = ap.k AND da.ek = ap.ek"

            ts_cast = f"CAST({_quote(tcol)} AS TIMESTAMP)"
            diff_us_expr = f"(epoch_us({ts_cast}) - epoch_us({anchor_lit}))"
            b_idx_expr = (
                f"CASE WHEN {diff_us_expr} <= 0 THEN CAST(1 AS BIGINT) "
                f"ELSE (({diff_us_expr} + {step_us} - 1) // {step_us}) END"
            )
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE {peer_rank_tbl} AS\n"
                "WITH bkt AS (\n"
                "  SELECT\n"
                "    ek,\n"
                "    b,\n    "
                + ",\n    ".join(bkt_aggs)
                + "\n  FROM (\n"
                "    SELECT\n"
                f"      {_quote(link)} AS ek,\n"
                f"      {ts_cast} AS ts,\n"
                f"      {b_idx_expr} AS b"
                f"{raw_extra}\n"
                f"    FROM {_quote(cname)}\n"
                f"    WHERE {_quote(link)} IS NOT NULL\n"
                f"      AND {_quote(tcol)} IS NOT NULL\n"
                f"      AND {ts_cast} < {ts_lit}"
                f"{hash_filter}\n"
                "  ) raw\n"
                "  GROUP BY ek, b\n"
                "),\n"
                "bkt_cum AS (\n"
                "  SELECT\n"
                "    ek,\n"
                "    b,\n"
                "    b_max_ts,\n    "
                + ",\n    ".join(cum_cols)
                + "\n  FROM bkt\n"
                "),\n"
                "ticks AS (\n"
                "  SELECT\n"
                "    CAST(i AS BIGINT) AS k,\n"
                f"    ({anchor_lit} + CAST(i * {step_days} AS BIGINT) * INTERVAL 1 DAY) AS tk\n"
                "  FROM range(\n"
                "    1,\n"
                "    CAST(\n"
                "      CASE\n"
                "        WHEN (SELECT max(b_max_ts) FROM bkt) IS NULL THEN 0\n"
                "        ELSE greatest(\n"
                "          0,\n"
                f"          (epoch_us(LEAST({ts_lit}, (SELECT max(b_max_ts) FROM bkt) + INTERVAL {active_w + step_days} DAYS))\n"
                f"           - epoch_us({anchor_lit})) // {step_us} + 2\n"
                "        )\n"
                "      END AS BIGINT\n"
                "    )\n"
                "  ) r(i)\n"
                f"  WHERE ({anchor_lit} + CAST(i * {step_days} AS BIGINT) * INTERVAL 1 DAY) < {ts_lit}\n"
                "),\n"
                "active_pairs AS (\n"
                "  SELECT\n"
                "    t.k,\n"
                "    t.tk,\n"
                "    b.ek,\n"
                "    max(b.b) AS last_b\n"
                "  FROM bkt b\n"
                "  JOIN ticks t\n"
                "    ON t.k >= b.b\n"
                f"   AND t.tk < b.b_max_ts + INTERVAL {active_w} DAYS\n"
                "  GROUP BY t.k, t.tk, b.ek\n"
                ")"
                f"{dec_cte},\n"
                "ent_state AS (\n"
                "  SELECT\n    "
                + ",\n    ".join(state_cols)
                + "\n  FROM active_pairs ap\n"
                "  JOIN bkt_cum bc ON bc.ek = ap.ek AND bc.b = ap.last_b"
                f"{dec_join}\n"
                "),\n"
                "tick_q AS (\n"
                "  SELECT\n"
                "    tk,\n    "
                + ",\n    ".join(q_aggs)
                + "\n  FROM ent_state\n"
                "  GROUP BY tk\n"
                f"  HAVING count(*) >= {V3_PEER_RANK_MIN_PEERS}\n"
                ")\n"
                "SELECT\n"
                "  tk,\n  "
                + ",\n  ".join(q_unpack)
                + "\nFROM tick_q\n"
                "ORDER BY tk"
            )
            created.append(peer_rank_tbl)

        # P3: bipartite sibling B cumulative streams (+ secondary E2 streams)
        bp_nums: list[str] = list(child.get("bp_num_cols", ()))
        for p_idx, pinfo in enumerate(child.get("parents", ())):
            other_link = pinfo["link"]
            bp_tbl = f"__bp_stream_{idx}_{p_idx}"
            if _want(bp_tbl):
                inner_num_exprs = []
                outer_num_exprs = []
                for k, col in enumerate(bp_nums):
                    val_e = f"TRY_CAST({_quote(col)} AS DOUBLE)"
                    inner_num_exprs.append(f"sum({val_e}) AS sv_{k}")
                    inner_num_exprs.append(f"count({val_e}) AS nn_{k}")
                    outer_num_exprs.append(f"sum(sv_{k}) OVER (PARTITION BY bk ORDER BY ts) AS cum_sv_{k}")
                    outer_num_exprs.append(f"sum(nn_{k}) OVER (PARTITION BY bk ORDER BY ts) AS cum_nn_{k}")

                inner_extra = (", " + ", ".join(inner_num_exprs)) if inner_num_exprs else ""
                outer_extra = (", " + ", ".join(outer_num_exprs)) if outer_num_exprs else ""
                con.execute(
                    f"CREATE OR REPLACE TEMP TABLE {bp_tbl} AS\n"
                    f"SELECT bk, ts, sum(n) OVER (PARTITION BY bk ORDER BY ts) AS cum_cnt{outer_extra}\n"
                    f"FROM (\n"
                    f"  SELECT {_quote(other_link)} AS bk, {_quote(tcol)} AS ts, count(*) AS n{inner_extra}\n"
                    f"  FROM {_quote(cname)}\n"
                    f"  WHERE {_quote(other_link)} IS NOT NULL AND {_quote(tcol)} IS NOT NULL AND {_quote(tcol)} < {ts_lit}\n"
                    f"  GROUP BY {_quote(other_link)}, {_quote(tcol)}\n"
                    f")"
                )
                created.append(bp_tbl)

            for e2_idx, e2 in enumerate(pinfo.get("extra_tables", ())):
                e2_stream_tbl = f"__e2_stream_{idx}_{p_idx}_{e2_idx}"
                if not _want(e2_stream_tbl):
                    continue
                e2_tbl = e2["table"]
                e2_link = e2["link"]
                e2_time = e2["time"]
                e2_nums: list[str] = list(e2.get("numbers", ()))
                in_e2 = []
                out_e2 = []
                for k, col in enumerate(e2_nums):
                    val_e = f"TRY_CAST({_quote(col)} AS DOUBLE)"
                    in_e2.append(f"avg({val_e}) AS lv_{k}")
                    in_e2.append(f"sum({val_e}) AS sv_{k}")
                    in_e2.append(f"count({val_e}) AS nn_{k}")
                    in_e2.append(f"min({val_e}) AS mn_{k}")
                    in_e2.append(f"max({val_e}) AS mx_{k}")
                    in_e2.append(f"sum(CASE WHEN {val_e} > 0 THEN 1 ELSE 0 END) AS pos_{k}")
                    out_e2.append(f"lv_{k} AS last_val_{k}")
                    out_e2.append(f"sum(sv_{k}) OVER (PARTITION BY bk ORDER BY ts) AS cum_sv_{k}")
                    out_e2.append(f"sum(nn_{k}) OVER (PARTITION BY bk ORDER BY ts) AS cum_nn_{k}")
                    out_e2.append(f"min(mn_{k}) OVER (PARTITION BY bk ORDER BY ts) AS cum_min_{k}")
                    out_e2.append(f"max(mx_{k}) OVER (PARTITION BY bk ORDER BY ts) AS cum_max_{k}")
                    out_e2.append(f"sum(pos_{k}) OVER (PARTITION BY bk ORDER BY ts) AS cum_pos_{k}")
                in_e2_s = (", " + ", ".join(in_e2)) if in_e2 else ""
                out_e2_s = (", " + ", ".join(out_e2)) if out_e2 else ""
                con.execute(
                    f"CREATE OR REPLACE TEMP TABLE {e2_stream_tbl} AS\n"
                    f"SELECT bk, ts, sum(n) OVER (PARTITION BY bk ORDER BY ts) AS cum_cnt{out_e2_s}\n"
                    f"FROM (\n"
                    f"  SELECT {_quote(e2_link)} AS bk, {_quote(e2_time)} AS ts, count(*) AS n{in_e2_s}\n"
                    f"  FROM {_quote(e2_tbl)}\n"
                    f"  WHERE {_quote(e2_link)} IS NOT NULL AND {_quote(e2_time)} IS NOT NULL AND {_quote(e2_time)} < {ts_lit}\n"
                    f"  GROUP BY {_quote(e2_link)}, {_quote(e2_time)}\n"
                    f")"
                )
                created.append(e2_stream_tbl)

    # 3-hop bridge-sibling target streams (A <- Bridge -> B <- Bridge -> A' <- TargetE)
    for h_idx, hspec in enumerate(plan.get("hop3_specs", ())):
        h3_tbl = f"__hop3_stream_{h_idx}"
        if not _want(h3_tbl):
            continue
        b_tbl = hspec["bridge_table"]
        b_link = hspec["bridge_link"]
        b_time = hspec["bridge_time"]
        other_link = hspec["other_link"]
        t_tbl = hspec["target_table"]
        t_link = hspec["target_link"]
        t_time = hspec["target_time"]
        t_nums: list[str] = list(hspec.get("target_numbers", ()))

        e_in = []
        j_in = []
        w_out = []
        for k, col in enumerate(t_nums):
            val_e = f"TRY_CAST({_quote(col)} AS DOUBLE)"
            e_in.append(f"sum({val_e}) AS esv_{k}")
            e_in.append(f"count({val_e}) AS enn_{k}")
            j_in.append(f"sum(ea.esv_{k}) AS sv_{k}")
            j_in.append(f"sum(ea.enn_{k}) AS nn_{k}")
            w_out.append(f"sum(sv_{k}) OVER (PARTITION BY bk ORDER BY ts) AS cum_sv_{k}")
            w_out.append(f"sum(nn_{k}) OVER (PARTITION BY bk ORDER BY ts) AS cum_nn_{k}")
        e_in_s = (", " + ", ".join(e_in)) if e_in else ""
        j_in_s = (", " + ", ".join(j_in)) if j_in else ""
        w_out_s = (", " + ", ".join(w_out)) if w_out else ""
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {h3_tbl} AS\n"
            f"SELECT bk, ts,\n"
            f"  sum(en) OVER (PARTITION BY bk ORDER BY ts) AS cum_e_cnt,\n"
            f"  sum(ee) OVER (PARTITION BY bk ORDER BY ts) AS cum_e_ent{w_out_s}\n"
            f"FROM (\n"
            f"  SELECT b.{_quote(other_link)} AS bk,\n"
            f"    GREATEST(b.{_quote(b_time)}, ea.ets) AS ts,\n"
            f"    sum(ea.en) AS en,\n"
            f"    count(*) AS ee{j_in_s}\n"
            f"  FROM (\n"
            f"    SELECT {_quote(b_link)} AS ak, {_quote(other_link)}, min({_quote(b_time)}) AS {_quote(b_time)}\n"
            f"    FROM {_quote(b_tbl)}\n"
            f"    WHERE {_quote(b_link)} IS NOT NULL AND {_quote(other_link)} IS NOT NULL\n"
            f"      AND {_quote(b_time)} IS NOT NULL AND {_quote(b_time)} < {ts_lit}\n"
            f"    GROUP BY {_quote(b_link)}, {_quote(other_link)}\n"
            f"  ) b\n"
            f"  JOIN (\n"
            f"    SELECT {_quote(t_link)} AS ak, {_quote(t_time)} AS ets, count(*) AS en{e_in_s}\n"
            f"    FROM {_quote(t_tbl)}\n"
            f"    WHERE {_quote(t_link)} IS NOT NULL AND {_quote(t_time)} IS NOT NULL AND {_quote(t_time)} < {ts_lit}\n"
            f"    GROUP BY {_quote(t_link)}, {_quote(t_time)}\n"
            f"  ) ea ON ea.ak = b.ak\n"
            f"  GROUP BY b.{_quote(other_link)}, GREATEST(b.{_quote(b_time)}, ea.ets)\n"
            f")"
        )
        created.append(h3_tbl)

    # Static graph neighbor activity streams (strictly pre-cutoff ASOF streams on neighbor entities)
    for g_idx, gspec in enumerate(plan.get("static_graphs", ())):
        for ev_idx, ev in enumerate(gspec.get("neighbor_events", ())):
            sg_tbl = f"__sg_stream_{g_idx}_{ev_idx}"
            if not _want(sg_tbl):
                continue
            etbl = ev["table"]
            elink = ev["link"]
            etime = ev["time"]
            top_enum = ev.get("top_enum")
            en_in = []
            en_out = []
            if top_enum:
                ecol = top_enum["column"]
                is_int = bool(top_enum.get("is_int", False))
                for v_i, ventry in enumerate(top_enum.get("values", ())):
                    if is_int:
                        cond = f"TRY_CAST({_quote(ecol)} AS BIGINT) = {int(ventry['val'])}"
                    else:
                        cond = f"CAST({_quote(ecol)} AS VARCHAR) = '{_sql_escape_str(str(ventry['val']))}'"
                    en_in.append(f"count(*) FILTER (WHERE {cond}) AS evn_{v_i}")
                    en_out.append(f"sum(evn_{v_i}) OVER (PARTITION BY nk ORDER BY ts) AS cum_ev_{v_i}")
            en_in_s = (", " + ", ".join(en_in)) if en_in else ""
            en_out_s = (", " + ", ".join(en_out)) if en_out else ""
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE {sg_tbl} AS\n"
                f"SELECT nk, ts, sum(n) OVER (PARTITION BY nk ORDER BY ts) AS cum_cnt{en_out_s}\n"
                f"FROM (\n"
                f"  SELECT {_quote(elink)} AS nk, {_quote(etime)} AS ts, count(*) AS n{en_in_s}\n"
                f"  FROM {_quote(etbl)}\n"
                f"  WHERE {_quote(elink)} IS NOT NULL AND {_quote(etime)} IS NOT NULL AND {_quote(etime)} < {ts_lit}\n"
                f"  GROUP BY {_quote(elink)}, {_quote(etime)}\n"
                f")"
            )
            created.append(sg_tbl)

    # P4: peer/cohort streams on entity lookup bounded categoricals
    for c_idx, coh in enumerate(plan.get("peer_cohorts", ())):
        pmap_tbl = f"__peer_map_{c_idx}"
        pstr_tbl = f"__peer_stream_{c_idx}"
        if not (_want(pmap_tbl) or _want(pstr_tbl)):
            continue
        ltbl = coh["lookup_table"]
        lkey = coh.get("lookup_key") or entity_key
        col = coh["column"]
        is_list = bool(coh.get("is_list", False))
        ctbl = coh["child_table"]
        clink = coh["child_link"]
        ctime = coh["child_time"]

        raw_expr = f"list_extract(l.{_quote(col)}, 1)" if is_list else f"l.{_quote(col)}"
        grp_expr = _sql_norm_str(raw_expr)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {pmap_tbl} AS\n"
            f"WITH base AS (\n"
            f"  SELECT l.{_quote(lkey)} AS entity_key, {grp_expr} AS grp\n"
            f"  FROM {_quote(ltbl)} l\n"
            f"  WHERE l.{_quote(lkey)} IS NOT NULL\n"
            f"), sizes AS (\n"
            f"  SELECT grp, count(*) AS grp_size FROM base WHERE grp IS NOT NULL GROUP BY grp\n"
            f")\n"
            f"SELECT b.entity_key, b.grp, s.grp_size\n"
            f"FROM base b LEFT JOIN sizes s ON s.grp = b.grp"
        )
        created.append(pmap_tbl)
        if _want(pstr_tbl):
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE {pstr_tbl} AS\n"
                f"SELECT grp, ts, sum(n) OVER (PARTITION BY grp ORDER BY ts) AS cum_cnt\n"
                f"FROM (\n"
                f"  SELECT pm.grp AS grp, c.{_quote(ctime)} AS ts, count(*) AS n\n"
                f"  FROM {_quote(ctbl)} c\n"
                f"  JOIN {pmap_tbl} pm ON pm.entity_key = c.{_quote(clink)}\n"
                f"  WHERE pm.grp IS NOT NULL AND c.{_quote(ctime)} IS NOT NULL AND c.{_quote(ctime)} < {ts_lit}\n"
                f"  GROUP BY pm.grp, c.{_quote(ctime)}\n"
                f")"
            )
            created.append(pstr_tbl)
    return created


def _compile_dfs_v3_steps(
    plan: dict[str, Any],
    *,
    float32_output: bool = False,
    keep_columns: set[str] | None = None,
    include_pos: bool = False,
) -> tuple[list[tuple[str, str]], str, list[tuple[str, bool]]]:
    """Compile DFS v3 into stepped TEMP TABLE queries + a flat final row_id JOIN SELECT.

    Materializing each stage into a narrow TEMP TABLE avoids DuckDB join-order blowups
    across multi-consumer CTEs with ASOF joins, giving 5-10x faster execution and lower RSS.
    """
    windows: list[int] = list(plan["windows"])
    num_windows: list[int] = list(plan.get("num_windows") or windows)
    taus: list[int] = list(plan.get("decay_taus") or V3_BASE_DECAY_TAUS)
    W = windows[-1]
    pop_w = min(W, 90)
    short_w = min(28, max(7, pop_w // 3))
    if short_w >= pop_w:
        short_w = max(1, pop_w // 2)
    recent_shift_windows = [w for w in (28, 90) if w in num_windows] or [num_windows[0]]
    velocity_windows = [w for w in (7, 28, 90) if w in windows] or windows[:3]
    id_windows = [w for w in (7, 28, 90) if w in windows] or windows[:3]
    enable_yoy = bool(plan.get("enable_yoy", False))

    entity_key: str = plan["entity_key"]
    calendar: list[str] = list(plan.get("calendar", ()))
    children: list[dict[str, Any]] = list(plan.get("children", ()))
    lookups: list[dict[str, Any]] = list(plan.get("entity_lookups", ()))
    peer_cohorts: list[dict[str, Any]] = list(plan.get("peer_cohorts", ()))
    existing_names: set[str] = set(plan.get("caller_columns", ())) | {"row_id", entity_key}

    ex_select = (
        f"SELECT __pos__, row_id, {_quote(entity_key)} AS entity_key, seed_time FROM examples"
        if include_pos
        else f"SELECT row_id, {_quote(entity_key)} AS entity_key, seed_time FROM examples"
    )
    steps: list[tuple[str, str]] = [
        ("ex", ex_select),
        ("seeds", "SELECT DISTINCT seed_time FROM ex"),
    ]
    joins: list[tuple[str, str]] = []
    select_specs: list[tuple[str, str, bool]] = []  # (col_name, sql_expr, is_numeric)
    used_out: set[str] = set(existing_names)

    def _register_name(name: str) -> str | None:
        if name in used_out or not SAFE_COL_RE.match(name):
            if name in used_out and name not in existing_names:
                log.warning("DFS v3 dropped a second feature named %r", name)
            return None
        used_out.add(name)
        return name

    def _add_select(name: str, expr: str, *, numeric: bool = True) -> bool:
        if _register_name(name) is None:
            return False
        if keep_columns is None or name in keep_columns:
            select_specs.append((name, expr, numeric))
        return True

    # Calendar-drift guard (P4): seed__month is dropped by default in v3
    for cal in calendar:
        if cal == "day_of_week":
            _add_select("seed__day_of_week", "CAST(dayofweek(ex.seed_time) AS DOUBLE)")

    # Static entity lookup attributes + date-to-age_days conversion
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
                if _add_select(f"{tname}__len_{c}", f"CAST(len({alias}.{_quote(c)}) AS DOUBLE)"):
                    added_lkp = True
                if _add_select(
                    f"{tname}__first_{c}",
                    f"CAST(list_extract({alias}.{_quote(c)}, 1) AS VARCHAR)",
                    numeric=False,
                ):
                    added_lkp = True
            elif ctype == "date":
                if _add_select(
                    f"{tname}__age_days_{c}",
                    # dates at/after the cutoff are future information: emit NULL
                    f"CASE WHEN CAST({alias}.{_quote(c)} AS TIMESTAMP) < ex.seed_time "
                    f"THEN (epoch_us(ex.seed_time) - epoch_us(CAST({alias}.{_quote(c)} AS TIMESTAMP))) / 86400000000.0 END",
                ):
                    added_lkp = True
            elif ctype in ("number", "boolean"):
                if _add_select(f"{tname}__{c}", f"TRY_CAST({alias}.{_quote(c)} AS DOUBLE)"):
                    added_lkp = True
            else:
                if _add_select(
                    f"{tname}__{c}",
                    f"CAST({alias}.{_quote(c)} AS VARCHAR)",
                    numeric=False,
                ):
                    added_lkp = True
        if added_lkp:
            joins.append(
                (
                    alias,
                    f"LEFT JOIN {_quote(tname)} {alias} ON {alias}.{_quote(lkp_key)} = ex.entity_key",
                )
            )

    # Map primary child table -> its alias & count_28d / vel_ratio_28d expressions for P4 peer context
    child_alias_info: dict[tuple[str, str], dict[str, str]] = {}
    child_table_counts: dict[str, int] = {}
    for ch in children:
        child_table_counts[ch["table"]] = child_table_counts.get(ch["table"], 0) + 1

    hop3_specs: list[dict[str, Any]] = list(plan.get("hop3_specs", ()))
    hop3_needed_pairs: set[tuple[int, int]] = {
        (int(h["child_idx"]), int(h["parent_idx"])) for h in hop3_specs
    }
    materialized_all_b: set[tuple[int, int]] = set()

    def _ensure_all_b_tables(c_idx: int, p_idx: int, cname: str, link: str, t_ref: str, other_link: str) -> None:
        if (c_idx, p_idx) in materialized_all_b:
            return
        materialized_all_b.add((c_idx, p_idx))
        steps.append((
            f"bpe_all_{c_idx}_{p_idx}",
            f"SELECT DISTINCT ex.row_id, ex.seed_time, c.{_quote(other_link)} AS bk\n"
            f"FROM ex\n"
            f"JOIN {_quote(cname)} c\n"
            f"  ON c.{_quote(link)} = ex.entity_key\n"
            f" AND {t_ref} < ex.seed_time\n"
            f"WHERE c.{_quote(other_link)} IS NOT NULL",
        ))
        steps.append((
            f"bpk_all_{c_idx}_{p_idx}",
            f"SELECT DISTINCT seed_time, bk FROM bpe_all_{c_idx}_{p_idx}",
        ))

    # Timed child tables: P1 + P2 + P3
    for idx, child in enumerate(children):
        cname = child["table"]
        link = child["link"]
        time_col = child["time"]
        child_key = child.get("key")
        col_types: dict[str, str] = child["columns"]
        bp_nums: list[str] = list(child.get("bp_num_cols", ()))
        p = f"{cname}__{link}__" if child_table_counts.get(cname, 0) > 1 else f"{cname}__"

        t_ref = f"c.{_quote(time_col)}"
        k_ref = f"c.{_quote(child_key)}" if child_key else None
        age_expr = f"((epoch_us(ex.seed_time) - epoch_us({t_ref})) / 86400000000.0)"

        # P2: per-cutoff macro platform totals via precomputed ASOF stream
        m_cte = f"m{idx}"
        steps.append((
            m_cte,
            f"SELECT\n"
            f"  s.seed_time,\n"
            f"  coalesce(mn.cum_cnt, 0) AS plat_life_events,\n"
            f"  coalesce(mn.cum_cnt, 0) - coalesce(m28.cum_cnt, 0) AS plat_events_28d,\n"
            f"  coalesce(mn.cum_cnt, 0) - coalesce(m90.cum_cnt, 0) AS plat_events_90d,\n"
            f"  (epoch_us(s.seed_time) - epoch_us(mn.first_ts)) / 86400000000.0 AS plat_span_days\n"
            f"FROM seeds s\n"
            f"ASOF LEFT JOIN __macro_stream_{idx} mn ON s.seed_time > mn.ts\n"
            f"ASOF LEFT JOIN __macro_stream_{idx} m28 ON s.seed_time - INTERVAL 28 DAYS > m28.ts\n"
            f"ASOF LEFT JOIN __macro_stream_{idx} m90 ON s.seed_time - INTERVAL 90 DAYS > m90.ts",
        ))
        joins.append((m_cte, f"LEFT JOIN {m_cte} ON {m_cte}.seed_time = ex.seed_time"))

        # P2: per-cutoff causal historical-DB active-peer quantiles via precomputed ASOF stream
        ps = child.get("peer_standing")
        pr_cte = f"pr{idx}"
        if ps:
            pr_q_cols = [
                f"pr.{q_lbl}_{tag}"
                for tag in _peer_rank_metric_tags(ps)
                for q_lbl in ("q10", "q25", "q50", "q75", "q90")
            ]
            steps.append((
                pr_cte,
                "SELECT\n"
                "  s.seed_time,\n  "
                + ",\n  ".join(pr_q_cols)
                + "\nFROM seeds s\n"
                f"ASOF LEFT JOIN __peer_rank_stream_{idx} pr ON s.seed_time > pr.tk",
            ))
            joins.append((pr_cte, f"LEFT JOIN {pr_cte} ON {pr_cte}.seed_time = ex.seed_time"))

        # Main single-pass aggregation CTE a{idx}
        agg_cols: list[str] = [
            f"count(*) AS {_quote(f'{p}life_count')}",
            f"count(DISTINCT CAST({t_ref} AS DATE)) AS {_quote(f'{p}life_active_days')}",
            f"min({age_expr}) AS {_quote(f'{p}days_since_last')}",
            f"max({age_expr}) AS {_quote(f'{p}days_since_first')}",
            f"(max({age_expr}) - min({age_expr})) AS {_quote(f'{p}active_span_days')}",
            f"min({age_expr}, 5) AS __top5_age",
            f"min(DISTINCT {age_expr}, 16) AS __dtop_age",
        ]

        # P1: exponential decay intensities
        for tau in taus:
            agg_cols.append(f"sum(exp(-{age_expr} / {float(tau)})) AS {_quote(f'{p}decay_cnt_t{tau}')}")

        # P1: single-pass 12-month counts for month_entropy & quarter_entropy
        for m_num in range(1, 13):
            agg_cols.append(f"count(*) FILTER (WHERE month({t_ref}) = {m_num}) AS __m_{m_num}")

        # P4: YoY windows when span > 400 days
        if enable_yoy:
            agg_cols.append(
                f"count(*) FILTER (WHERE {t_ref} >= ex.seed_time - INTERVAL 395 DAYS "
                f"AND {t_ref} < ex.seed_time - INTERVAL 335 DAYS) AS __yoy_60d"
            )
            agg_cols.append(
                f"count(*) FILTER (WHERE {t_ref} >= ex.seed_time - INTERVAL 379 DAYS "
                f"AND {t_ref} < ex.seed_time - INTERVAL 351 DAYS) AS __yoy_28d"
            )

        # Multi-horizon hard windows
        counted: dict[int, str] = {}
        for w in windows:
            cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
            cnt_name = f"{p}count_{w}d"
            counted[w] = cnt_name
            agg_cols.append(f"count(*) FILTER (WHERE {cond}) AS {_quote(cnt_name)}")
            if w in (7, 28, 90, 365, 730):
                act_name = f"{p}active_days_{w}d"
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

        # Track latest sibling B key per parent for O(|ex|) P3 last_B lookup
        for p_idx, pinfo in enumerate(child.get("parents", ())):
            other_link = pinfo["link"]
            tie_b = _tie_expr(t_ref, k_ref, f"c.{_quote(other_link)}")
            agg_cols.append(f"arg_max(c.{_quote(other_link)}, {tie_b}) AS __last_b_{p_idx}")

        num_cols = sorted(c for c, k in col_types.items() if k == "number")
        mnar_cols = set(child.get("mnar_num_cols") or ())
        bool_cols = sorted(c for c, k in col_types.items() if k == "boolean")
        cat_cols = sorted(c for c, k in col_types.items() if k == "category")
        id_cols = sorted(c for c, k in col_types.items() if k == "id")

        # Exponentially-weighted numeric decay scales (short & long)
        tau_short = taus[1] if len(taus) >= 2 else taus[0]
        tau_long = taus[-1]

        def _build_num_agg_cols(cols_subset: list[str]) -> list[str]:
            out_aggs: list[str] = []
            for col in cols_subset:
                c_val = f"TRY_CAST(c.{_quote(col)} AS DOUBLE)"
                tie = _tie_expr(t_ref, k_ref, f"c.{_quote(col)}")
                out_aggs.append(f"sum({c_val}) AS {_quote(f'{p}sum_{col}_life')}")
                out_aggs.append(f"avg({c_val}) AS {_quote(f'{p}mean_{col}_life')}")
                out_aggs.append(f"min({c_val}) AS {_quote(f'{p}min_{col}_life')}")
                out_aggs.append(f"max({c_val}) AS {_quote(f'{p}max_{col}_life')}")
                out_aggs.append(f"stddev_samp({c_val}) AS {_quote(f'{p}std_{col}_life')}")
                out_aggs.append(f"arg_max({c_val}, {tie}) AS {_quote(f'{p}last_{col}')}")
                if col in mnar_cols:
                    out_aggs.append(
                        f"avg(CASE WHEN {c_val} IS NULL THEN 1.0 ELSE 0.0 END) AS {_quote(f'{p}null_share_{col}_life')}"
                    )
                    out_aggs.append(
                        f"avg(CASE WHEN {c_val} IS NULL THEN 1.0 ELSE 0.0 END) "
                        f"FILTER (WHERE {t_ref} >= ex.seed_time - INTERVAL {int(pop_w)} DAYS) "
                        f"AS {_quote(f'{p}null_share_{col}_{pop_w}d')}"
                    )
                for dt in (tau_short, tau_long):
                    w_e = f"exp(-{age_expr} / {float(dt)})"
                    out_aggs.append(f"sum({c_val} * {w_e}) AS {_quote(f'__dsum_{col}_t{dt}')}")
                    out_aggs.append(
                        f"sum(CASE WHEN {c_val} IS NOT NULL THEN {w_e} END) AS {_quote(f'__dw_{col}_t{dt}')}"
                    )
                for w in num_windows:
                    cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
                    out_aggs.append(f"sum({c_val}) FILTER (WHERE {cond}) AS {_quote(f'{p}sum_{col}_{w}d')}")
                    out_aggs.append(f"avg({c_val}) FILTER (WHERE {cond}) AS {_quote(f'{p}mean_{col}_{w}d')}")
            return out_aggs

        chunk_numeric_aggs = len(num_cols) > V3_MAX_AGG_NUM_COLS_PER_STEP
        if not chunk_numeric_aggs:
            agg_cols.extend(_build_num_agg_cols(num_cols))

        for col in bool_cols:
            b_val = f"TRY_CAST(c.{_quote(col)} AS DOUBLE)"
            tie = _tie_expr(t_ref, k_ref, f"c.{_quote(col)}")
            agg_cols.append(f"avg({b_val}) AS {_quote(f'{p}share_{col}_life')}")
            agg_cols.append(f"arg_max({b_val}, {tie}) AS {_quote(f'{p}last_{col}')}")
            for w in (7, 28, 90):
                if w in windows:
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

        # Low-cardinality discrete enum value breakdowns (single-pass FILTER aggregations)
        enum_specs: list[dict[str, Any]] = list(child.get("enum_cols", ()))
        for e_i, espec in enumerate(enum_specs):
            ecol = espec["column"]
            is_int = bool(espec.get("is_int", False))
            for v_i, ventry in enumerate(espec.get("values", ())):
                if is_int:
                    vcond = f"TRY_CAST(c.{_quote(ecol)} AS BIGINT) = {int(ventry['val'])}"
                else:
                    vcond = f"CAST(c.{_quote(ecol)} AS VARCHAR) = '{_sql_escape_str(str(ventry['val']))}'"
                agg_cols.append(f"count(*) FILTER (WHERE {vcond}) AS __en_cnt_{e_i}_{v_i}")
                agg_cols.append(
                    f"sum(exp(-{age_expr} / 30.0)) FILTER (WHERE {vcond}) AS __en_dec_{e_i}_{v_i}"
                )
                agg_cols.append(
                    f"count(*) FILTER (WHERE {vcond} AND {t_ref} >= ex.seed_time - INTERVAL 28 DAYS) "
                    f"AS __en_c28_{e_i}_{v_i}"
                )
                agg_cols.append(f"min({age_expr}) FILTER (WHERE {vcond}) AS __en_dsl_{e_i}_{v_i}")

        child_join_body = (
            f"\nFROM ex\n"
            f"JOIN {_quote(cname)} c\n"
            f"  ON c.{_quote(link)} = ex.entity_key\n"
            f"  AND {t_ref} < ex.seed_time\n"
            f"GROUP BY ex.row_id"
        )
        steps.append((
            f"a{idx}",
            "SELECT ex.row_id AS row_id,\n  " + ",\n  ".join(agg_cols) + child_join_body,
        ))
        joins.append((f"a{idx}", f"LEFT JOIN a{idx} ON a{idx}.row_id = ex.row_id"))

        # Chunk wide direct-child numeric aggregations into <= 24-col HashAggregate steps
        if chunk_numeric_aggs:
            for c_chunk, start_i in enumerate(range(0, len(num_cols), V3_MAX_AGG_NUM_COLS_PER_STEP)):
                sub_cols = num_cols[start_i : start_i + V3_MAX_AGG_NUM_COLS_PER_STEP]
                chunk_tbl = f"a{idx}_n{c_chunk}"
                steps.append((
                    chunk_tbl,
                    "SELECT ex.row_id AS row_id,\n  "
                    + ",\n  ".join(_build_num_agg_cols(sub_cols))
                    + child_join_body,
                ))
                joins.append((chunk_tbl, f"LEFT JOIN {chunk_tbl} ON {chunk_tbl}.row_id = ex.row_id"))

        # --- Outer expressions for child idx ---
        life_cnt_expr = f"CAST(coalesce(a{idx}.{_quote(f'{p}life_count')}, 0) AS DOUBLE)"
        dsl_expr = f"a{idx}.{_quote(f'{p}days_since_last')}"
        dsf_expr = f"a{idx}.{_quote(f'{p}days_since_first')}"
        span_expr = f"a{idx}.{_quote(f'{p}active_span_days')}"
        _add_select(f"{p}life_count", life_cnt_expr)
        _add_select(
            f"{p}life_active_days",
            f"CAST(coalesce(a{idx}.{_quote(f'{p}life_active_days')}, 0) AS DOUBLE)",
        )

        for nm, expr in (
            (f"{p}days_since_last", dsl_expr),
            (f"{p}days_since_first", dsf_expr),
            (f"{p}active_span_days", span_expr),
        ):
            _add_select(nm, expr)

        if ps:
            _add_select(
                f"{p}causal_peer_rank_life_count",
                _sql_piecewise_quantile_rank(life_cnt_expr, pr_cte, "lc"),
            )
            _add_select(
                f"{p}causal_peer_rank_recency",
                _sql_piecewise_quantile_rank(dsl_expr, pr_cte, "dsl", reverse=True, null_val="0.0"),
            )

        # Exact k-th-last recencies (P1)
        top5 = f"a{idx}.__top5_age"
        for k_pos in (2, 3, 5):
            _add_select(
                f"{p}days_since_last_{k_pos}",
                f"CASE WHEN len({top5}) >= {k_pos} THEN {top5}[{k_pos}] END",
            )

        # Distinct-timestamp inter-event gaps (P1, zero SQL lambdas: the syntax differs between DuckDB 1.x and 2.x)
        dtop = f"a{idx}.__dtop_age"
        gap_elems = ", ".join(
            f"CASE WHEN len({dtop}) >= {k} THEN ({dtop}[{k}] - {dtop}[{k - 1}]) END"
            for k in range(2, 17)
        )
        med_gap_expr = f"CASE WHEN len({dtop}) >= 2 THEN list_median([{gap_elems}]) END"
        last_gap_expr = f"CASE WHEN len({dtop}) >= 2 THEN ({dtop}[2] - {dtop}[1]) END"
        older_gap_expr = (
            f"CASE WHEN len({dtop}) >= 3 THEN "
            f"({dtop}[len({dtop})] - {dtop}[2]) / CAST(len({dtop}) - 2 AS DOUBLE) END"
        )
        mean_gap_expr = f"{span_expr} / nullif({life_cnt_expr} - 1.0, 0.0)"

        _add_select(f"{p}mean_gap_days", mean_gap_expr)
        _add_select(f"{p}median_gap_days", med_gap_expr)
        _add_select(f"{p}last_gap_days", last_gap_expr)
        _add_select(f"{p}recency_to_gap_ratio", f"{dsl_expr} / nullif({mean_gap_expr}, 0.0)")
        _add_select(f"{p}recency_to_median_gap", f"{dsl_expr} / nullif({med_gap_expr}, 0.0)")
        _add_select(
            f"{p}gap_acceleration",
            f"({last_gap_expr} + 0.5) / nullif({older_gap_expr} + 0.5, 0.0)",
        )

        # P1: multi-scale exponential decay intensities & smooth momentum ratios
        decay_exprs: dict[int, str] = {}
        for tau in taus:
            dnm = f"{p}decay_cnt_t{tau}"
            de = f"coalesce(a{idx}.{_quote(dnm)}, 0.0)"
            decay_exprs[tau] = de
            _add_select(dnm, de)
        if 2 in decay_exprs and 30 in decay_exprs:
            _add_select(
                f"{p}decay_ratio_t2_t30",
                f"({decay_exprs[2]} + 0.1) / ({decay_exprs[30]} + 0.1)",
            )
        if 7 in decay_exprs and 120 in decay_exprs:
            _add_select(
                f"{p}decay_ratio_t7_t120",
                f"({decay_exprs[7]} + 0.1) / ({decay_exprs[120]} + 0.1)",
            )
        if ps:
            if ps.get("has_decay_short") and 7 in decay_exprs:
                _add_select(
                    f"{p}causal_peer_rank_decay_short",
                    _sql_piecewise_quantile_rank(decay_exprs[7], pr_cte, "d7"),
                )
            if ps.get("has_decay_med") and 30 in decay_exprs:
                _add_select(
                    f"{p}causal_peer_rank_decay_med",
                    _sql_piecewise_quantile_rank(decay_exprs[30], pr_cte, "d30"),
                )

        # P1: temporal Shannon entropy (month_entropy & quarter_entropy)
        m_terms = []
        for m_num in range(1, 13):
            mc = f"CAST(coalesce(a{idx}.__m_{m_num}, 0) AS DOUBLE)"
            m_terms.append(
                f"CASE WHEN {mc} > 0 THEN -({mc} / nullif({life_cnt_expr}, 0.0)) "
                f"* ln({mc} / nullif({life_cnt_expr}, 0.0)) ELSE 0.0 END"
            )
        _add_select(
            f"{p}month_entropy",
            f"CASE WHEN {life_cnt_expr} > 0 THEN ({' + '.join(m_terms)}) END",
        )
        q_terms = []
        for q_idx in range(4):
            m_start = q_idx * 3 + 1
            qc = (
                f"CAST(coalesce(a{idx}.__m_{m_start}, 0) + coalesce(a{idx}.__m_{m_start + 1}, 0) "
                f"+ coalesce(a{idx}.__m_{m_start + 2}, 0) AS DOUBLE)"
            )
            q_terms.append(
                f"CASE WHEN {qc} > 0 THEN -({qc} / nullif({life_cnt_expr}, 0.0)) "
                f"* ln({qc} / nullif({life_cnt_expr}, 0.0)) ELSE 0.0 END"
            )
        _add_select(
            f"{p}quarter_entropy",
            f"CASE WHEN {life_cnt_expr} > 0 THEN ({' + '.join(q_terms)}) END",
        )

        # P1: Gamma-Poisson / left-censoring-corrected activity rate features
        gp_rate_expr = f"({life_cnt_expr} + 1.0) / (coalesce({dsf_expr}, 0.0) + 30.0)"
        _add_select(f"{p}gp_rate_posterior", gp_rate_expr)
        _add_select(f"{p}gp_survival_prob", f"exp(-({gp_rate_expr}) * {dsl_expr})")
        _add_select(
            f"{p}left_censor_ratio",
            f"{dsf_expr} / nullif({m_cte}.plat_span_days, 0.0)",
        )

        # P2: macro-normalized event shares
        _add_select(
            f"{p}norm_life_count",
            f"{life_cnt_expr} / nullif(CAST({m_cte}.plat_life_events AS DOUBLE), 0.0)",
        )
        if 28 in counted:
            c28 = f"CAST(coalesce(a{idx}.{_quote(counted[28])}, 0) AS DOUBLE)"
            _add_select(
                f"{p}norm_count_28d",
                f"{c28} / nullif(CAST({m_cte}.plat_events_28d AS DOUBLE), 0.0)",
            )
        if 90 in counted:
            c90 = f"CAST(coalesce(a{idx}.{_quote(counted[90])}, 0) AS DOUBLE)"
            _add_select(
                f"{p}norm_count_90d",
                f"{c90} / nullif(CAST({m_cte}.plat_events_90d AS DOUBLE), 0.0)",
            )

        # Hard window counts, shares, non-overlapping velocities & YoY seasonal ratios
        for w in windows:
            cnt_nm = f"{p}count_{w}d"
            _add_select(cnt_nm, f"CAST(coalesce(a{idx}.{_quote(cnt_nm)}, 0) AS DOUBLE)")
            if w in (7, 28, 90, 365, 730):
                act_nm = f"{p}active_days_{w}d"
                _add_select(act_nm, f"CAST(coalesce(a{idx}.{_quote(act_nm)}, 0) AS DOUBLE)")
                _add_select(
                    f"{p}share_of_life_{w}d",
                    f"CAST(coalesce(a{idx}.{_quote(counted[w])}, 0) AS DOUBLE) / nullif({life_cnt_expr}, 0.0)",
                )

        vel_ratio_28_expr = None
        for w in velocity_windows:
            cur_e = f"CAST(coalesce(a{idx}.{_quote(counted[w])}, 0) AS DOUBLE)"
            prv_e = f"CAST(coalesce(a{idx}.{_quote(prev_counted[w])}, 0) AS DOUBLE)"
            vr_expr = f"({cur_e} + 0.5) / ({prv_e} + 0.5)"
            if w == 28:
                vel_ratio_28_expr = vr_expr
            _add_select(f"{p}vel_ratio_{w}d", vr_expr)
            _add_select(f"{p}vel_diff_{w}d", f"({cur_e} - {prv_e})")

        c28_expr = (
            f"CAST(coalesce(a{idx}.{_quote(counted[28])}, 0) AS DOUBLE)"
            if 28 in counted
            else life_cnt_expr
        )
        child_alias_info[(cname, link)] = {
            "count_28d": c28_expr,
            "vel_ratio_28d": vel_ratio_28_expr or f"({c28_expr} + 0.5)",
        }

        for small, large in zip(
            [w for w in (7, 28, 90, 365) if w in windows],
            [w for w in (7, 28, 90, 365) if w in windows][1:],
        ):
            num_e = f"CAST(coalesce(a{idx}.{_quote(counted[small])}, 0) AS DOUBLE)"
            den_e = f"(CAST(coalesce(a{idx}.{_quote(counted[large])}, 0) AS DOUBLE) * {small}.0 / {large}.0)"
            _add_select(f"{p}trend_{small}d_vs_{large}d", f"{num_e} / nullif({den_e}, 0.0)")

        if enable_yoy:
            yoy60 = f"CAST(coalesce(a{idx}.__yoy_60d, 0) AS DOUBLE)"
            yoy28 = f"CAST(coalesce(a{idx}.__yoy_28d, 0) AS DOUBLE)"
            base_yr = (
                f"CAST(coalesce(a{idx}.{_quote(counted[365])}, 0) AS DOUBLE)"
                if 365 in counted
                else life_cnt_expr
            )
            _add_select(f"{p}yoy_count_60d", yoy60)
            _add_select(
                f"{p}seasonal_ratio_yoy",
                f"({yoy60} + 0.5) / ({base_yr} * (60.0 / 365.0) + 0.5)",
            )
            _add_select(f"{p}yoy_growth_28d", f"({c28_expr} + 0.5) / ({yoy28} + 0.5)")

        # Numeric selections + exponentially weighted means
        ps_num_idx: dict[str, int] = (
            {c: j for j, c in enumerate(ps.get("rank_num_cols", ()))} if ps else {}
        )
        for n_i, col in enumerate(num_cols):
            num_alias = (
                f"a{idx}_n{n_i // V3_MAX_AGG_NUM_COLS_PER_STEP}"
                if chunk_numeric_aggs
                else f"a{idx}"
            )
            life_sum_nm = f"{p}sum_{col}_life"
            life_sum_e = f"CASE WHEN {life_cnt_expr} = 0 THEN 0.0 ELSE {num_alias}.{_quote(life_sum_nm)} END"
            _add_select(life_sum_nm, life_sum_e)
            if col in ps_num_idx:
                _add_select(
                    f"{p}causal_peer_rank_sum_{col}_life",
                    _sql_piecewise_quantile_rank(life_sum_e, pr_cte, f"sum_{ps_num_idx[col]}"),
                )
            for suffix in ("mean", "min", "max", "std"):
                nm = f"{p}{suffix}_{col}_life"
                _add_select(nm, f"{num_alias}.{_quote(nm)}")
            _add_select(f"{p}last_{col}", f"{num_alias}.{_quote(f'{p}last_{col}')}")
            if col in mnar_cols:
                for ns_nm in (f"{p}null_share_{col}_life", f"{p}null_share_{col}_{pop_w}d"):
                    _add_select(ns_nm, f"{num_alias}.{_quote(ns_nm)}")

            for dt in (tau_short, tau_long):
                ds_nm = f"{p}decay_sum_{col}_t{dt}"
                dm_nm = f"{p}decay_mean_{col}_t{dt}"
                dsum_raw = f"{num_alias}.{_quote(f'__dsum_{col}_t{dt}')}"
                dw_raw = f"{num_alias}.{_quote(f'__dw_{col}_t{dt}')}"
                _add_select(ds_nm, f"CASE WHEN {life_cnt_expr} = 0 THEN 0.0 ELSE {dsum_raw} END")
                dm_e = f"({dsum_raw} / nullif({dw_raw}, 0.0))"
                _add_select(dm_nm, dm_e)
                if dt == tau_long and col in ps_num_idx:
                    _add_select(
                        f"{p}causal_peer_rank_decay_mean_{col}",
                        _sql_piecewise_quantile_rank(dm_e, pr_cte, f"dm_{ps_num_idx[col]}"),
                    )

            dsum_s = f"{num_alias}.{_quote(f'__dsum_{col}_t{tau_short}')}"
            dw_s = f"{num_alias}.{_quote(f'__dw_{col}_t{tau_short}')}"
            _add_select(
                f"{p}decay_mean_shift_{col}",
                f"(({dsum_s} / nullif({dw_s}, 0.0)) - {num_alias}.{_quote(f'{p}mean_{col}_life')})",
            )

            for w in num_windows:
                sum_nm = f"{p}sum_{col}_{w}d"
                w_cnt_e = f"coalesce(a{idx}.{_quote(counted[w])}, 0)"
                _add_select(sum_nm, f"CASE WHEN {w_cnt_e} = 0 THEN 0.0 ELSE {num_alias}.{_quote(sum_nm)} END")
                mean_nm = f"{p}mean_{col}_{w}d"
                _add_select(mean_nm, f"{num_alias}.{_quote(mean_nm)}")
            for w in recent_shift_windows:
                _add_select(
                    f"{p}mean_shift_{col}_{w}d",
                    f"({num_alias}.{_quote(f'{p}mean_{col}_{w}d')} - {num_alias}.{_quote(f'{p}mean_{col}_life')})",
                )
                w_sum_e = (
                    f"CASE WHEN coalesce(a{idx}.{_quote(counted[w])}, 0) = 0 "
                    f"THEN 0.0 ELSE {num_alias}.{_quote(f'{p}sum_{col}_{w}d')} END"
                )
                _add_select(f"{p}sum_share_{col}_{w}d", f"({w_sum_e}) / nullif(({life_sum_e}), 0.0)")

        # Boolean selections
        for col in bool_cols:
            for nm in (f"{p}share_{col}_life", f"{p}last_{col}"):
                _add_select(nm, f"a{idx}.{_quote(nm)}")
            for w in (7, 28, 90):
                if w in windows:
                    _add_select(f"{p}share_{col}_{w}d", f"a{idx}.{_quote(f'{p}share_{col}_{w}d')}")

        # Categorical selections
        for col in cat_cols:
            nu_nm = f"{p}n_unique_{col}_life"
            _add_select(nu_nm, f"CAST(coalesce(a{idx}.{_quote(nu_nm)}, 0) AS DOUBLE)")
            _add_select(
                f"{p}diversity_{col}_life",
                f"CAST(coalesce(a{idx}.{_quote(nu_nm)}, 0) AS DOUBLE) / nullif({life_cnt_expr}, 0.0)",
            )
            for nm in (f"{p}mode_{col}_life", f"{p}last_{col}"):
                _add_select(nm, f"a{idx}.{_quote(nm)}", numeric=False)
            for w in recent_shift_windows:
                wnu_nm = f"{p}n_unique_{col}_{w}d"
                _add_select(wnu_nm, f"CAST(coalesce(a{idx}.{_quote(wnu_nm)}, 0) AS DOUBLE)")

        # ID selections
        for col in id_cols:
            nu_nm = f"{p}n_unique_{col}_life"
            _add_select(nu_nm, f"CAST(coalesce(a{idx}.{_quote(nu_nm)}, 0) AS DOUBLE)")
            _add_select(
                f"{p}diversity_{col}_life",
                f"CAST(coalesce(a{idx}.{_quote(nu_nm)}, 0) AS DOUBLE) / nullif({life_cnt_expr}, 0.0)",
            )
            for w in id_windows:
                wnu_nm = f"{p}n_unique_{col}_{w}d"
                _add_select(wnu_nm, f"CAST(coalesce(a{idx}.{_quote(wnu_nm)}, 0) AS DOUBLE)")

        # Enum value breakdown selections (cnt, share_life, decay_t30, cnt_28d, share_28d, dsl)
        for e_i, espec in enumerate(enum_specs):
            ecol = espec["column"]
            for v_i, ventry in enumerate(espec.get("values", ())):
                vtag = ventry["tag"]
                ep = f"{p}enum_{ecol}_{vtag}_"
                ecnt_e = f"CAST(coalesce(a{idx}.__en_cnt_{e_i}_{v_i}, 0) AS DOUBLE)"
                ec28_e = f"CAST(coalesce(a{idx}.__en_c28_{e_i}_{v_i}, 0) AS DOUBLE)"
                edec_e = f"coalesce(a{idx}.__en_dec_{e_i}_{v_i}, 0.0)"
                edsl_e = f"a{idx}.__en_dsl_{e_i}_{v_i}"
                _add_select(f"{ep}cnt", ecnt_e)
                _add_select(f"{ep}share_life", f"{ecnt_e} / nullif({life_cnt_expr}, 0.0)")
                _add_select(f"{ep}decay_t30", edec_e)
                _add_select(f"{ep}cnt_28d", ec28_e)
                _add_select(f"{ep}share_28d", f"{ec28_e} / nullif({c28_expr}, 0.0)")
                _add_select(f"{ep}dsl", edsl_e)

        # --- P3: Automatic 2-Hop Bipartite DuckDB Message Passing (A <- Event -> B) ---
        vel_ratio_scale = float(short_w) / float(max(pop_w, 1))
        parent_table_counts = Counter(pinfo["table"] for pinfo in child.get("parents", ()))
        for p_idx, pinfo in enumerate(child.get("parents", ())):
            other_link = pinfo["link"]
            pname = pinfo["table"]
            pkey = pinfo["key"]
            ptime = pinfo.get("time")
            pnums: list[str] = list(pinfo.get("numbers", ()))
            pcats: list[str] = list(pinfo.get("categories", ()))
            # Two FKs to one parent need the FK in the name, or the second is dropped
            q = f"{p}{other_link}__{pname}__" if parent_table_counts[pname] > 1 else f"{p}{pname}__"
            stream_tbl = f"__bp_stream_{idx}_{p_idx}"

            # 1) O(|ex|) lookup on A's latest connected B (last_B)
            lb_cte = f"lb{idx}_{p_idx}"
            lb_num_sel = []
            for k, col in enumerate(bp_nums):
                lb_num_sel.append(
                    f"(bn.cum_sv_{k} / nullif(CAST(bn.cum_nn_{k} AS DOUBLE), 0.0)) AS lb_num_mean_{k}"
                )
                lb_num_sel.append(
                    f"((bn.cum_sv_{k} - coalesce(br.cum_sv_{k}, 0.0)) / "
                    f"nullif(CAST(bn.cum_nn_{k} - coalesce(br.cum_nn_{k}, 0) AS DOUBLE), 0.0)) AS lb_num_rec_{k}"
                )
            lb_extra = (",\n    " + ",\n    ".join(lb_num_sel)) if lb_num_sel else ""
            steps.append((
                lb_cte,
                f"SELECT\n"
                f"  ex.row_id,\n"
                f"  CAST(coalesce(bn.cum_cnt, 0) AS DOUBLE) AS lb_life_cnt,\n"
                f"  CAST(coalesce(bn.cum_cnt, 0) - coalesce(br.cum_cnt, 0) AS DOUBLE) AS lb_rec_cnt,\n"
                f"  CAST(coalesce(bn.cum_cnt, 0) - coalesce(bs.cum_cnt, 0) AS DOUBLE) / "
                f"nullif(CAST(coalesce(bn.cum_cnt, 0) - coalesce(br.cum_cnt, 0) AS DOUBLE) * {vel_ratio_scale:.6f}, 0.0) AS lb_velocity,\n"
                f"  (epoch_us(ex.seed_time) - epoch_us(bn.ts)) / 86400000000.0 AS lb_dsl"
                f"{lb_extra}\n"
                f"FROM ex\n"
                f"JOIN a{idx} ON a{idx}.row_id = ex.row_id\n"
                f"ASOF LEFT JOIN {stream_tbl} bn ON bn.bk = a{idx}.__last_b_{p_idx} AND ex.seed_time > bn.ts\n"
                f"ASOF LEFT JOIN {stream_tbl} br ON br.bk = a{idx}.__last_b_{p_idx} AND ex.seed_time - INTERVAL {int(pop_w)} DAYS > br.ts\n"
                f"ASOF LEFT JOIN {stream_tbl} bs ON bs.bk = a{idx}.__last_b_{p_idx} AND ex.seed_time - INTERVAL {int(short_w)} DAYS > bs.ts\n"
                f"WHERE a{idx}.__last_b_{p_idx} IS NOT NULL",
            ))
            joins.append((lb_cte, f"LEFT JOIN {lb_cte} ON {lb_cte}.row_id = ex.row_id"))
            for col_alias, out_suffix in (
                ("lb_life_cnt", "last_b_life_cnt"),
                ("lb_rec_cnt", f"last_b_rec_cnt_{pop_w}d"),
                ("lb_velocity", "last_b_velocity"),
                ("lb_dsl", "last_b_days_since_last"),
            ):
                _add_select(f"{q}{out_suffix}", f"{lb_cte}.{col_alias}")
            for k, col in enumerate(bp_nums):
                _add_select(f"{q}last_b_mean_{col}_life", f"{lb_cte}.lb_num_mean_{k}")
                _add_select(f"{q}last_b_mean_{col}_{pop_w}d", f"{lb_cte}.lb_num_rec_{k}")

            # 1b) Secondary 2-hop timed tables B <- E2 via A's last_B AND across ALL connected Bs
            extra_tables_list = list(pinfo.get("extra_tables", ()))
            extra_table_counts = Counter(e2["table"] for e2 in extra_tables_list)
            need_all_b = (
                bool(extra_tables_list and child.get("enable_e2_all", True))
                or ((idx, p_idx) in hop3_needed_pairs)
            )
            if need_all_b:
                _ensure_all_b_tables(idx, p_idx, cname, link, t_ref, other_link)

            for e2_idx, e2 in enumerate(extra_tables_list):
                e2_tbl = e2["table"]
                e2_nums: list[str] = list(e2.get("numbers", ()))
                e2_stream = f"__e2_stream_{idx}_{p_idx}_{e2_idx}"
                e2_cte = f"e2_{idx}_{p_idx}_{e2_idx}"
                e2_sel = []
                for k, col in enumerate(e2_nums):
                    e2_sel.append(f"en.last_val_{k} AS e2_last_{k}")
                    e2_sel.append(
                        f"((en.cum_sv_{k} - coalesce(er.cum_sv_{k}, 0.0)) / "
                        f"nullif(CAST(en.cum_nn_{k} - coalesce(er.cum_nn_{k}, 0) AS DOUBLE), 0.0)) AS e2_rec_{k}"
                    )
                e2_extra = (",\n    " + ",\n    ".join(e2_sel)) if e2_sel else ""
                steps.append((
                    e2_cte,
                    f"SELECT\n"
                    f"  ex.row_id,\n"
                    f"  CAST(coalesce(en.cum_cnt, 0) AS DOUBLE) AS e2_life_cnt,\n"
                    f"  (epoch_us(ex.seed_time) - epoch_us(en.ts)) / 86400000000.0 AS e2_dsl"
                    f"{e2_extra}\n"
                    f"FROM ex\n"
                    f"JOIN a{idx} ON a{idx}.row_id = ex.row_id\n"
                    f"ASOF LEFT JOIN {e2_stream} en ON en.bk = a{idx}.__last_b_{p_idx} AND ex.seed_time > en.ts\n"
                    f"ASOF LEFT JOIN {e2_stream} er ON er.bk = a{idx}.__last_b_{p_idx} AND ex.seed_time - INTERVAL {int(pop_w)} DAYS > er.ts\n"
                    f"WHERE a{idx}.__last_b_{p_idx} IS NOT NULL",
                ))
                joins.append((e2_cte, f"LEFT JOIN {e2_cte} ON {e2_cte}.row_id = ex.row_id"))
                eq = f"{q}{e2_tbl}__{e2['link']}__" if extra_table_counts[e2_tbl] > 1 else f"{q}{e2_tbl}__"
                _add_select(f"{eq}e2_life_cnt", f"{e2_cte}.e2_life_cnt")
                _add_select(f"{eq}e2_days_since_last", f"{e2_cte}.e2_dsl")
                for k, col in enumerate(e2_nums):
                    _add_select(f"{eq}e2_last_{col}", f"{e2_cte}.e2_last_{k}")
                    _add_select(f"{eq}e2_mean_{col}_{pop_w}d", f"{e2_cte}.e2_rec_{k}")

                # All-connected-B aggregation of E2 (strictly pre-cutoff on both C and E2)
                if child.get("enable_e2_all", True):
                    e2p = f"e2p_{idx}_{p_idx}_{e2_idx}"
                    e2all = f"e2all_{idx}_{p_idx}_{e2_idx}"
                    p_sel = []
                    a_aggs = [
                        "avg(p.cnt) AS avg_cnt",
                        "sum(p.cnt) AS sum_cnt",
                        "avg(CASE WHEN p.cnt > 0 THEN 1.0 ELSE 0.0 END) AS has_share",
                    ]
                    for k, col in enumerate(e2_nums):
                        p_sel.append(f"(en.cum_sv_{k} / nullif(CAST(en.cum_nn_{k} AS DOUBLE), 0.0)) AS m_{k}")
                        p_sel.append(f"coalesce(en.cum_sv_{k}, 0.0) AS s_{k}")
                        p_sel.append(f"en.cum_min_{k} AS mn_{k}")
                        p_sel.append(f"en.cum_max_{k} AS mx_{k}")
                        p_sel.append(
                            f"(CAST(en.cum_pos_{k} AS DOUBLE) / nullif(CAST(en.cum_nn_{k} AS DOUBLE), 0.0)) AS pr_{k}"
                        )
                        a_aggs.append(f"avg(p.m_{k}) AS all_mean_{k}")
                        a_aggs.append(f"sum(p.s_{k}) AS all_sum_{k}")
                        a_aggs.append(f"min(p.mn_{k}) AS all_min_{k}")
                        a_aggs.append(f"max(p.mx_{k}) AS all_max_{k}")
                        a_aggs.append(f"avg(p.pr_{k}) AS all_posr_{k}")
                    p_extra = (",\n  " + ",\n  ".join(p_sel)) if p_sel else ""
                    steps.append((
                        e2p,
                        f"SELECT\n"
                        f"  k.seed_time, k.bk,\n"
                        f"  CAST(coalesce(en.cum_cnt, 0) AS DOUBLE) AS cnt{p_extra}\n"
                        f"FROM bpk_all_{idx}_{p_idx} k\n"
                        f"ASOF LEFT JOIN {e2_stream} en ON en.bk = k.bk AND k.seed_time > en.ts",
                    ))
                    steps.append((
                        e2all,
                        "SELECT e.row_id,\n  "
                        + ",\n  ".join(a_aggs)
                        + f"\nFROM bpe_all_{idx}_{p_idx} e\n"
                        f"LEFT JOIN {e2p} p ON p.seed_time = e.seed_time AND p.bk = e.bk\n"
                        f"GROUP BY e.row_id",
                    ))
                    joins.append((e2all, f"LEFT JOIN {e2all} ON {e2all}.row_id = ex.row_id"))
                    for col_a, suf in (
                        ("avg_cnt", "e2all_mean_cnt"),
                        ("sum_cnt", "e2all_sum_cnt"),
                        ("has_share", "e2all_has_share"),
                    ):
                        _add_select(f"{eq}{suf}", f"{e2all}.{col_a}")
                    for k, col in enumerate(e2_nums):
                        for col_a, suf in (
                            (f"all_mean_{k}", f"e2all_mean_{col}"),
                            (f"all_sum_{k}", f"e2all_sum_{col}"),
                            (f"all_min_{k}", f"e2all_min_{col}"),
                            (f"all_max_{k}", f"e2all_max_{col}"),
                            (f"all_posr_{k}", f"e2all_pos_rate_{col}"),
                        ):
                            _add_select(f"{eq}{suf}", f"{e2all}.{col_a}")

            # 2) Bipartite aggregation over A's recent events [cutoff - pop_w, cutoff)
            # Precompute B profile ONCE per unique (seed_time, bk) appearing in A's recent edges
            bpk = f"bpk{idx}_{p_idx}"
            bpp = f"bpp{idx}_{p_idx}"
            bp_num_sel = []
            for k, col in enumerate(bp_nums):
                bp_num_sel.append(
                    f"(bn.cum_sv_{k} / nullif(CAST(bn.cum_nn_{k} AS DOUBLE), 0.0)) AS b_num_{k}"
                )
            bp_num_extra = (",\n    " + ",\n    ".join(bp_num_sel)) if bp_num_sel else ""
            steps.append((
                bpk,
                f"SELECT DISTINCT ex.seed_time, c.{_quote(other_link)} AS bk\n"
                f"FROM ex\n"
                f"JOIN {_quote(cname)} c\n"
                f"  ON c.{_quote(link)} = ex.entity_key\n"
                f" AND {t_ref} < ex.seed_time\n"
                f" AND {t_ref} >= ex.seed_time - INTERVAL {int(pop_w)} DAYS\n"
                f"WHERE c.{_quote(other_link)} IS NOT NULL",
            ))
            steps.append((
                bpp,
                f"SELECT\n"
                f"  k.seed_time,\n"
                f"  k.bk,\n"
                f"  CAST(coalesce(bn.cum_cnt, 0) AS DOUBLE) AS b_life_cnt,\n"
                f"  CAST(coalesce(bn.cum_cnt, 0) - coalesce(br.cum_cnt, 0) AS DOUBLE) AS b_rec_cnt,\n"
                f"  CAST(coalesce(bn.cum_cnt, 0) - coalesce(bs.cum_cnt, 0) AS DOUBLE) / "
                f"nullif(CAST(coalesce(bn.cum_cnt, 0) - coalesce(br.cum_cnt, 0) AS DOUBLE) * {vel_ratio_scale:.6f}, 0.0) AS b_velocity,\n"
                f"  (epoch_us(k.seed_time) - epoch_us(bn.ts)) / 86400000000.0 AS b_dsl"
                f"{bp_num_extra}\n"
                f"FROM {bpk} k\n"
                f"ASOF LEFT JOIN {stream_tbl} bn ON bn.bk = k.bk AND k.seed_time > bn.ts\n"
                f"ASOF LEFT JOIN {stream_tbl} br ON br.bk = k.bk AND k.seed_time - INTERVAL {int(pop_w)} DAYS > br.ts\n"
                f"ASOF LEFT JOIN {stream_tbl} bs ON bs.bk = k.bk AND k.seed_time - INTERVAL {int(short_w)} DAYS > bs.ts",
            ))

            # 2a) Recent-window ONLY bipartite aggregation (bounded to pop_w days for speed)
            dbp = f"dbp{idx}_{p_idx}"
            dbp_aggs: list[str] = []
            dbp_selects: list[tuple[str, str]] = []
            for stat_col, out_base, aggs in (
                ("b_life_cnt", "b_life_cnt", (("mean", "avg"), ("std", "stddev_samp"), ("max", "max"))),
                ("b_rec_cnt", f"b_rec_cnt_{pop_w}d", (("mean", "avg"), ("max", "max"))),
                ("b_velocity", "b_velocity", (("mean", "avg"), ("std", "stddev_samp"))),
                ("b_dsl", "b_days_since_last", (("mean", "avg"),)),
            ):
                for a_nm, fn in aggs:
                    nm = f"{q}{a_nm}_{out_base}"
                    if _register_name(nm):
                        if keep_columns is None or nm in keep_columns:
                            dbp_aggs.append(f"{fn}({bpp}.{stat_col}) AS {_quote(nm)}")
                            dbp_selects.append((nm, f"{dbp}.{_quote(nm)}"))

            for k, col in enumerate(bp_nums):
                nm = f"{q}b_mean_{col}"
                if _register_name(nm):
                    if keep_columns is None or nm in keep_columns:
                        dbp_aggs.append(f"avg({bpp}.b_num_{k}) AS {_quote(nm)}")
                        dbp_selects.append((nm, f"{dbp}.{_quote(nm)}"))

            if dbp_aggs:
                steps.append((
                    dbp,
                    "SELECT ex.row_id AS row_id,\n  "
                    + ",\n  ".join(dbp_aggs)
                    + f"\nFROM ex\n"
                    f"JOIN {_quote(cname)} c\n"
                    f"  ON c.{_quote(link)} = ex.entity_key\n"
                    f"  AND {t_ref} < ex.seed_time\n"
                    f"  AND {t_ref} >= ex.seed_time - INTERVAL {int(pop_w)} DAYS\n"
                    f"LEFT JOIN {bpp} ON {bpp}.seed_time = ex.seed_time AND {bpp}.bk = c.{_quote(other_link)}\n"
                    f"GROUP BY ex.row_id",
                ))
                joins.append((dbp, f"LEFT JOIN {dbp} ON {dbp}.row_id = ex.row_id"))
                for alias_name, outer_expr in dbp_selects:
                    select_specs.append((alias_name, outer_expr, True))

            # 2b) Static/timed parent table attributes (separated from bpp to avoid fan-out & regex overhead)
            d2 = f"d{idx}_{p_idx}"
            d2_aggs: list[str] = []
            d2_selects: list[tuple[str, str, bool]] = []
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
                if has_sum_life and (keep_columns is None or sum_life_nm in keep_columns):
                    d2_aggs.append(f"sum({p_val}) AS {_quote(sum_life_nm)}")
                    d2_selects.append((
                        sum_life_nm,
                        f"CASE WHEN {life_cnt_expr} = 0 THEN 0.0 ELSE {d2}.{_quote(sum_life_nm)} END",
                        True,
                    ))
                for suffix, fn in (("mean", "avg"), ("min", "min"), ("max", "max")):
                    nm = f"{q}{suffix}_{c}_life"
                    if _register_name(nm) and (keep_columns is None or nm in keep_columns):
                        d2_aggs.append(f"{fn}({p_val}) AS {_quote(nm)}")
                        d2_selects.append((nm, f"{d2}.{_quote(nm)}", True))
                last_nm = f"{q}last_{c}"
                if _register_name(last_nm) and (keep_columns is None or last_nm in keep_columns):
                    d2_aggs.append(f"arg_max({p_val}, {tie}) AS {_quote(last_nm)}")
                    d2_selects.append((last_nm, f"{d2}.{_quote(last_nm)}", True))
                for w in num_windows:
                    cond = f"{t_ref} >= ex.seed_time - INTERVAL {int(w)} DAYS"
                    w_cnt_e = f"coalesce(a{idx}.{_quote(counted[w])}, 0)"
                    wsum_nm = f"{q}sum_{c}_{w}d"
                    if _register_name(wsum_nm) and (keep_columns is None or wsum_nm in keep_columns):
                        d2_aggs.append(f"sum({p_val}) FILTER (WHERE {cond}) AS {_quote(wsum_nm)}")
                        d2_selects.append((
                            wsum_nm,
                            f"CASE WHEN {w_cnt_e} = 0 THEN 0.0 ELSE {d2}.{_quote(wsum_nm)} END",
                            True,
                        ))
                    wmean_nm = f"{q}mean_{c}_{w}d"
                    if _register_name(wmean_nm) and (keep_columns is None or wmean_nm in keep_columns):
                        d2_aggs.append(f"avg({p_val}) FILTER (WHERE {cond}) AS {_quote(wmean_nm)}")
                        d2_selects.append((wmean_nm, f"{d2}.{_quote(wmean_nm)}", True))

            # Distinct counts and last values of strings are memory-heavy: split wide parents into
            # several aggregation steps so one step stays within DuckDB's memory limit.
            d2_steps: list[tuple[str, list[str], list[tuple[str, str, bool]]]] = [(d2, d2_aggs, d2_selects)]
            for c_i, c in enumerate(pcats):
                if c_i and c_i % V3_MAX_PARENT_CAT_COLS_PER_STEP == 0:
                    d2, d2_aggs, d2_selects = f"d{idx}_{p_idx}_c{c_i // V3_MAX_PARENT_CAT_COLS_PER_STEP}", [], []
                    d2_steps.append((d2, d2_aggs, d2_selects))
                p_str = f"CAST(pt.{_quote(c)} AS VARCHAR)"
                tie = _tie_expr(t_ref, k_ref, f"pt.{_quote(c)}")
                nu_nm = f"{q}n_unique_{c}_life"
                if _register_name(nu_nm) and (keep_columns is None or nu_nm in keep_columns):
                    d2_aggs.append(f"count(DISTINCT pt.{_quote(c)}) AS {_quote(nu_nm)}")
                    d2_selects.append((nu_nm, f"CAST(coalesce({d2}.{_quote(nu_nm)}, 0) AS DOUBLE)", True))
                last_nm = f"{q}last_{c}"
                if _register_name(last_nm) and (keep_columns is None or last_nm in keep_columns):
                    d2_aggs.append(f"arg_max({p_str}, {tie}) AS {_quote(last_nm)}")
                    d2_selects.append((last_nm, f"{d2}.{_quote(last_nm)}", False))

            for d2, d2_aggs, d2_selects in d2_steps:
                if not d2_aggs:
                    continue
                steps.append((
                    d2,
                    "SELECT ex.row_id AS row_id,\n  "
                    + ",\n  ".join(d2_aggs)
                    + f"\nFROM ex\n"
                    f"JOIN {_quote(cname)} c\n"
                    f"  ON c.{_quote(link)} = ex.entity_key\n"
                    f"  AND {t_ref} < ex.seed_time"
                    f"{pt_join}\n"
                    f"GROUP BY ex.row_id",
                ))
                joins.append((d2, f"LEFT JOIN {d2} ON {d2}.row_id = ex.row_id"))
                for alias_name, outer_expr, is_num in d2_selects:
                    select_specs.append((alias_name, outer_expr, is_num))

    # --- P3-3hop: Bridge-Sibling Historical Target Profiles (A <- Bridge -> B <- Bridge -> A' <- TargetE) ---
    hop3_name_counts = Counter(
        (h["bridge_table"], h["parent_table"], h["target_table"]) for h in hop3_specs
    )
    for h_idx, hspec in enumerate(hop3_specs):
        c_idx = int(hspec["child_idx"])
        p_idx = int(hspec["parent_idx"])
        b_tbl = hspec["bridge_table"]
        p_tbl = hspec["parent_table"]
        t_tbl = hspec["target_table"]
        t_nums: list[str] = list(hspec.get("target_numbers", ()))
        stream_h3 = f"__hop3_stream_{h_idx}"
        stream_bp = f"__bp_stream_{c_idx}_{p_idx}"

        h3p = f"h3p_{h_idx}"
        h3a = f"h3a_{h_idx}"
        hp_sel = [
            "CAST(coalesce(hn.cum_e_cnt, 0) AS DOUBLE) / nullif(CAST(coalesce(bp.cum_cnt, 0) AS DOUBLE), 0.0) AS rate_cnt",
            "CAST(coalesce(hn.cum_e_ent, 0) AS DOUBLE) / nullif(CAST(coalesce(bp.cum_cnt, 0) AS DOUBLE), 0.0) AS rate_ent",
        ]
        ha_aggs = [
            "avg(p.rate_cnt) AS avg_rate_cnt",
            "max(p.rate_cnt) AS max_rate_cnt",
            "avg(p.rate_ent) AS avg_rate_ent",
        ]
        for k, col in enumerate(t_nums):
            hp_sel.append(
                f"coalesce(hn.cum_sv_{k}, 0.0) / nullif(CAST(coalesce(bp.cum_cnt, 0) AS DOUBLE), 0.0) AS per_b_{k}"
            )
            hp_sel.append(
                f"(hn.cum_sv_{k} / nullif(CAST(hn.cum_nn_{k} AS DOUBLE), 0.0)) AS mean_v_{k}"
            )
            ha_aggs.append(f"avg(p.per_b_{k}) AS avg_per_b_{k}")
            ha_aggs.append(f"max(p.per_b_{k}) AS max_per_b_{k}")
            ha_aggs.append(f"avg(p.mean_v_{k}) AS avg_mean_v_{k}")
        steps.append((
            h3p,
            "SELECT k.seed_time, k.bk,\n  "
            + ",\n  ".join(hp_sel)
            + f"\nFROM bpk_all_{c_idx}_{p_idx} k\n"
            f"ASOF LEFT JOIN {stream_h3} hn ON hn.bk = k.bk AND k.seed_time > hn.ts\n"
            f"ASOF LEFT JOIN {stream_bp} bp ON bp.bk = k.bk AND k.seed_time > bp.ts",
        ))
        steps.append((
            h3a,
            "SELECT e.row_id,\n  "
            + ",\n  ".join(ha_aggs)
            + f"\nFROM bpe_all_{c_idx}_{p_idx} e\n"
            f"LEFT JOIN {h3p} p ON p.seed_time = e.seed_time AND p.bk = e.bk\n"
            f"GROUP BY e.row_id",
        ))
        joins.append((h3a, f"LEFT JOIN {h3a} ON {h3a}.row_id = ex.row_id"))
        hq = f"h3__{b_tbl}__{p_tbl}__{t_tbl}__"
        if hop3_name_counts[(b_tbl, p_tbl, t_tbl)] > 1:
            # Same three tables joined through different FKs: name every FK on the path
            hq = (
                f"h3__{b_tbl}__{hspec['bridge_link']}__{hspec['other_link']}__{p_tbl}"
                f"__{t_tbl}__{hspec['target_link']}__"
            )
        for col_a, suf in (
            ("avg_rate_cnt", "mean_per_parent_cnt"),
            ("max_rate_cnt", "max_per_parent_cnt"),
            ("avg_rate_ent", "mean_parent_ent_rate"),
        ):
            _add_select(f"{hq}{suf}", f"{h3a}.{col_a}")
        for k, col in enumerate(t_nums):
            for col_a, suf in (
                (f"avg_per_b_{k}", f"mean_per_parent_{col}"),
                (f"max_per_b_{k}", f"max_per_parent_{col}"),
                (f"avg_mean_v_{k}", f"mean_val_{col}"),
            ):
                _add_select(f"{hq}{suf}", f"{h3a}.{col_a}")

    # --- Static Graph / Association Tables + Strictly Pre-Cutoff Neighbor Activity ---
    for g_idx, gspec in enumerate(plan.get("static_graphs", ())):
        gtbl = gspec["table"]
        ent_fk = gspec["entity_fk"]
        other_fk = gspec.get("other_fk")
        gp = f"graph__{gtbl}__{ent_fk}__" if gspec.get("multi_role") else f"graph__{gtbl}__"

        other_sel = f", l.{_quote(other_fk)} AS nk" if other_fk else ", NULL AS nk"
        steps.append((
            f"sge_{g_idx}",
            f"SELECT l.{_quote(ent_fk)} AS ek{other_sel}\n"
            f"FROM {_quote(gtbl)} l\n"
            f"JOIN (SELECT DISTINCT entity_key FROM ex) u ON u.entity_key = l.{_quote(ent_fk)}",
        ))
        deg_cols = ["CAST(count(*) AS DOUBLE) AS deg"]
        if other_fk:
            deg_cols.append("CAST(count(DISTINCT nk) AS DOUBLE) AS n_uniq_nb")
        steps.append((
            f"sg_deg_{g_idx}",
            f"SELECT ek, {', '.join(deg_cols)} FROM sge_{g_idx} GROUP BY ek",
        ))
        joins.append((f"sg_deg_{g_idx}", f"LEFT JOIN sg_deg_{g_idx} ON sg_deg_{g_idx}.ek = ex.entity_key"))
        _add_select(f"{gp}degree", f"coalesce(sg_deg_{g_idx}.deg, 0.0)")
        if other_fk:
            _add_select(f"{gp}n_unique_{other_fk}", f"coalesce(sg_deg_{g_idx}.n_uniq_nb, 0.0)")

        nb_events = list(gspec.get("neighbor_events", ()))
        nb_table_counts = Counter(ev["table"] for ev in nb_events)
        if other_fk and nb_events:
            steps.append((
                f"sg_sk_{g_idx}",
                f"SELECT DISTINCT ex.seed_time, e.nk\n"
                f"FROM ex\n"
                f"JOIN sge_{g_idx} e ON e.ek = ex.entity_key\n"
                f"WHERE e.nk IS NOT NULL",
            ))
            for ev_idx, ev in enumerate(nb_events):
                ev_tbl = ev["table"]
                sg_stream = f"__sg_stream_{g_idx}_{ev_idx}"
                top_enum = ev.get("top_enum")
                sgnp = f"sgnp_{g_idx}_{ev_idx}"
                sga = f"sga_{g_idx}_{ev_idx}"

                np_sel = [
                    "CAST(coalesce(sn.cum_cnt, 0) AS DOUBLE) AS nb_life",
                    "CAST(coalesce(sn.cum_cnt, 0) - coalesce(s7.cum_cnt, 0) AS DOUBLE) AS nb_7d",
                    "CAST(coalesce(sn.cum_cnt, 0) - coalesce(s28.cum_cnt, 0) AS DOUBLE) AS nb_28d",
                    "CAST(coalesce(sn.cum_cnt, 0) - coalesce(s90.cum_cnt, 0) AS DOUBLE) AS nb_90d",
                ]
                ag_sel = [
                    "avg(p.nb_life) AS avg_life",
                    "sum(p.nb_life) AS sum_life",
                    "avg(p.nb_7d) AS avg_7d",
                    "sum(p.nb_7d) AS sum_7d",
                    "avg(p.nb_28d) AS avg_28d",
                    "sum(p.nb_28d) AS sum_28d",
                    "max(p.nb_28d) AS max_28d",
                    "avg(p.nb_90d) AS avg_90d",
                    "avg(CASE WHEN p.nb_28d > 0 THEN 1.0 ELSE 0.0 END) AS frac_act_28d",
                ]
                enum_tags: list[str] = []
                if top_enum:
                    for v_i, ventry in enumerate(top_enum.get("values", ())):
                        enum_tags.append(f"{top_enum['column']}_{ventry['tag']}")
                        np_sel.append(
                            f"CAST(coalesce(sn.cum_ev_{v_i}, 0) - coalesce(s28.cum_ev_{v_i}, 0) AS DOUBLE) AS nb_ev28_{v_i}"
                        )
                        np_sel.append(
                            f"CAST(coalesce(sn.cum_ev_{v_i}, 0) AS DOUBLE) AS nb_evl_{v_i}"
                        )
                        ag_sel.append(f"avg(p.nb_ev28_{v_i}) AS avg_ev28_{v_i}")
                        ag_sel.append(f"sum(p.nb_ev28_{v_i}) AS sum_ev28_{v_i}")
                        ag_sel.append(f"avg(p.nb_evl_{v_i}) AS avg_evl_{v_i}")

                steps.append((
                    sgnp,
                    "SELECT k.seed_time, k.nk,\n  "
                    + ",\n  ".join(np_sel)
                    + f"\nFROM sg_sk_{g_idx} k\n"
                    f"ASOF LEFT JOIN {sg_stream} sn ON sn.nk = k.nk AND k.seed_time > sn.ts\n"
                    f"ASOF LEFT JOIN {sg_stream} s7 ON s7.nk = k.nk AND k.seed_time - INTERVAL 7 DAYS > s7.ts\n"
                    f"ASOF LEFT JOIN {sg_stream} s28 ON s28.nk = k.nk AND k.seed_time - INTERVAL 28 DAYS > s28.ts\n"
                    f"ASOF LEFT JOIN {sg_stream} s90 ON s90.nk = k.nk AND k.seed_time - INTERVAL 90 DAYS > s90.ts",
                ))
                steps.append((
                    sga,
                    "SELECT ex.row_id,\n  "
                    + ",\n  ".join(ag_sel)
                    + f"\nFROM ex\n"
                    f"JOIN sge_{g_idx} e ON e.ek = ex.entity_key\n"
                    f"LEFT JOIN {sgnp} p ON p.seed_time = ex.seed_time AND p.nk = e.nk\n"
                    f"GROUP BY ex.row_id",
                ))
                joins.append((sga, f"LEFT JOIN {sga} ON {sga}.row_id = ex.row_id"))
                ep = f"{gp}{ev_tbl}__{ev['link']}__" if nb_table_counts[ev_tbl] > 1 else f"{gp}{ev_tbl}__"
                for col_a, suf in (
                    ("avg_life", "nb_mean_life"),
                    ("sum_life", "nb_sum_life"),
                    ("avg_7d", "nb_mean_7d"),
                    ("sum_7d", "nb_sum_7d"),
                    ("avg_28d", "nb_mean_28d"),
                    ("sum_28d", "nb_sum_28d"),
                    ("max_28d", "nb_max_28d"),
                    ("avg_90d", "nb_mean_90d"),
                    ("frac_act_28d", "nb_frac_active_28d"),
                ):
                    _add_select(f"{ep}{suf}", f"{sga}.{col_a}")
                for v_i, etag in enumerate(enum_tags):
                    for col_a, suf in (
                        (f"avg_ev28_{v_i}", f"nb_mean_{etag}_28d"),
                        (f"sum_ev28_{v_i}", f"nb_sum_{etag}_28d"),
                        (f"avg_evl_{v_i}", f"nb_mean_{etag}_life"),
                    ):
                        _add_select(f"{ep}{suf}", f"{sga}.{col_a}")

    # --- P4: Strictly Pre-Cutoff Peer/Cohort Context ---
    cohort_col_counts = Counter(coh["column"] for coh in peer_cohorts)
    for c_idx, coh in enumerate(peer_cohorts):
        col = coh["column"]
        ctbl = coh["child_table"]
        c_info = child_alias_info.get((ctbl, coh["child_link"]))
        if not c_info:
            continue
        pc_cte = f"pc{c_idx}"
        steps.append((
            pc_cte,
            f"SELECT\n"
            f"  ex.row_id,\n"
            f"  CAST(coalesce(pn.cum_cnt, 0) - coalesce(p28.cum_cnt, 0) AS DOUBLE) AS peer_ev_28d,\n"
            f"  CAST(coalesce(pn.cum_cnt, 0) - coalesce(p28.cum_cnt, 0) AS DOUBLE) / nullif(CAST(pm.grp_size AS DOUBLE), 0.0) AS peer_avg_28d,\n"
            f"  CAST(coalesce(pn.cum_cnt, 0) - coalesce(p28.cum_cnt, 0) AS DOUBLE) / "
            f"nullif(CAST(coalesce(pn.cum_cnt, 0) - coalesce(p90.cum_cnt, 0) AS DOUBLE) * (28.0 / 90.0), 0.0) AS peer_vel_28d,\n"
            f"  (epoch_us(ex.seed_time) - epoch_us(pn.ts)) / 86400000000.0 AS peer_dsl\n"
            f"FROM ex\n"
            f"JOIN __peer_map_{c_idx} pm ON pm.entity_key = ex.entity_key\n"
            f"ASOF LEFT JOIN __peer_stream_{c_idx} pn ON pn.grp = pm.grp AND ex.seed_time > pn.ts\n"
            f"ASOF LEFT JOIN __peer_stream_{c_idx} p28 ON p28.grp = pm.grp AND ex.seed_time - INTERVAL 28 DAYS > p28.ts\n"
            f"ASOF LEFT JOIN __peer_stream_{c_idx} p90 ON p90.grp = pm.grp AND ex.seed_time - INTERVAL 90 DAYS > p90.ts\n"
            f"WHERE pm.grp IS NOT NULL",
        ))
        joins.append((pc_cte, f"LEFT JOIN {pc_cte} ON {pc_cte}.row_id = ex.row_id"))
        pq = f"peer__{coh['lookup_table']}__{col}__" if cohort_col_counts[col] > 1 else f"peer__{col}__"
        ent_c28 = c_info["count_28d"]
        ent_vel28 = c_info["vel_ratio_28d"]
        for nm, expr in (
            (f"{pq}avg_cnt_28d", f"{pc_cte}.peer_avg_28d"),
            (f"{pq}vel_28d", f"{pc_cte}.peer_vel_28d"),
            (f"{pq}days_since_last", f"{pc_cte}.peer_dsl"),
            (f"{pq}rel_cnt_28d", f"({ent_c28}) / nullif({pc_cte}.peer_avg_28d, 0.0)"),
            (f"{pq}rel_vel_28d", f"({ent_vel28}) / nullif({pc_cte}.peer_vel_28d, 0.0)"),
            (f"{pq}share_28d", f"({ent_c28}) / nullif({pc_cte}.peer_ev_28d, 0.0)"),
        ):
            _add_select(nm, expr)

    # Prune joins not referenced by any surviving projection (crucial for replay with keep_columns)
    sel_blob = "\n".join(expr for _, expr, _ in select_specs)
    active_joins = [
        jsql for jalias, jsql in joins if re.search(rf"\b{re.escape(jalias)}\b", sel_blob) is not None
    ]

    head = ["ex.__pos__ AS __pos__"] if include_pos else ["ex.row_id AS row_id"]
    if not select_specs:
        final_sql = "SELECT\n  " + ",\n  ".join(head) + "\nFROM ex"
    else:
        inner_selects = [f"{expr} AS {_quote(col)}" for col, expr, _ in select_specs]
        inner_sql = (
            "SELECT\n  "
            + ",\n  ".join(head + inner_selects)
            + "\nFROM ex"
            + (("\n" + "\n".join(active_joins)) if active_joins else "")
        )
        outer_head = ["_fin.__pos__ AS __pos__"] if include_pos else ["_fin.row_id AS row_id"]
        outer_selects: list[str] = []
        f32_lim = repr(_V3_F32_CLIP_MAX)
        for col, _, is_num in select_specs:
            qcol = _quote(col)
            if is_num:
                if float32_output:
                    outer_selects.append(
                        f"CASE WHEN isfinite(CAST(_fin.{qcol} AS DOUBLE)) "
                        f"THEN CAST(LEAST(GREATEST(CAST(_fin.{qcol} AS DOUBLE), -{f32_lim}), {f32_lim}) AS FLOAT) "
                        f"ELSE NULL END AS {qcol}"
                    )
                else:
                    outer_selects.append(
                        f"CASE WHEN isfinite(CAST(_fin.{qcol} AS DOUBLE)) "
                        f"THEN CAST(_fin.{qcol} AS DOUBLE) "
                        f"ELSE NULL END AS {qcol}"
                    )
            else:
                outer_selects.append(f"_fin.{qcol} AS {qcol}")
        final_sql = (
            "SELECT\n  "
            + ",\n  ".join(outer_head + outer_selects)
            + "\nFROM (\n"
            + inner_sql
            + "\n) _fin"
        )

    # Prune steps backward so unused intermediate TEMP TABLEs are never materialized
    live_sqls: list[str] = [final_sql]
    kept_steps_rev: list[tuple[str, str]] = []
    for tbl_name, step_sql in reversed(steps):
        if tbl_name == "ex" or any(
            re.search(rf"\b{re.escape(tbl_name)}\b", sql) is not None for sql in live_sqls
        ):
            kept_steps_rev.append((tbl_name, step_sql))
            live_sqls.append(step_sql)
    active_steps = list(reversed(kept_steps_rev))
    col_meta = [(col, is_num) for col, _, is_num in select_specs]
    return active_steps, final_sql, col_meta


def _build_duckdb_dfs_v3_steps(plan: dict[str, Any]) -> tuple[list[tuple[str, str]], str]:
    """Compile DFS v3 into stepped TEMP TABLE queries + a flat final row_id JOIN SELECT."""
    steps, final_sql, _ = _compile_dfs_v3_steps(
        plan,
        float32_output=bool(plan.get("float32_output", True)),
        keep_columns=None,
        include_pos=False,
    )
    return steps, final_sql


def _compute_drop_schedule(
    steps: list[tuple[str, str]],
    final_sql: str,
    droppable_streams: list[str] | tuple[str, ...] = (),
) -> tuple[list[list[str]], list[str]]:
    """Compute exact per-step and post-final DROP TABLE schedules from SQL table liveness."""
    n_steps = len(steps)
    drop_after_step: list[list[str]] = [[] for _ in range(n_steps)]
    drop_after_final: list[str] = []

    # Schedule batch TEMP TABLEs created in steps
    for i, (tbl_name, _) in enumerate(steps):
        pat = re.compile(rf"\b{re.escape(tbl_name)}\b")
        if pat.search(final_sql) is not None:
            drop_after_final.append(tbl_name)
            continue
        last_use = i
        for j in range(i + 1, n_steps):
            if pat.search(steps[j][1]) is not None:
                last_use = j
        drop_after_step[last_use].append(tbl_name)

    # In single-batch mode, also drop ASOF stream TEMP TABLEs after their last consumer step
    for stream_tbl in droppable_streams:
        pat = re.compile(rf"\b{re.escape(stream_tbl)}\b")
        if pat.search(final_sql) is not None:
            drop_after_final.append(stream_tbl)
            continue
        last_use = -1
        for j in range(n_steps):
            if pat.search(steps[j][1]) is not None:
                last_use = j
        if last_use >= 0:
            drop_after_step[last_use].append(stream_tbl)
        else:
            drop_after_final.append(stream_tbl)

    return drop_after_step, drop_after_final


def _run_stepped_batch(
    con: duckdb.DuckDBPyConnection,
    steps: list[tuple[str, str]],
    final_sql: str,
    *,
    drop_after_step: list[list[str]] | None = None,
    drop_after_final: list[str] | None = None,
) -> dict[str, np.ndarray]:
    if drop_after_step is None or drop_after_final is None:
        drop_after_step, drop_after_final = _compute_drop_schedule(steps, final_sql)
    for i, (tbl_name, step_sql) in enumerate(steps):
        con.execute(f"CREATE OR REPLACE TEMP TABLE {tbl_name} AS {step_sql}")
        for dead in drop_after_step[i]:
            con.execute(f"DROP TABLE IF EXISTS {dead}")
    batch_np = con.execute(final_sql).fetchnumpy()
    for dead in drop_after_final:
        con.execute(f"DROP TABLE IF EXISTS {dead}")
    return batch_np


def _scatter_batch_into_buffers(
    batch_np: dict[str, Any],
    *,
    num_cols: list[str],
    non_num_cols: list[str],
    num_buf: np.ndarray | None,
    non_num_bufs: dict[str, np.ndarray],
) -> None:
    pos = np.asarray(batch_np["__pos__"], dtype=np.int64)
    if len(pos) == 0:
        return
    if num_buf is not None:
        for j, col in enumerate(num_cols):
            val = batch_np[col]
            if isinstance(val, np.ma.MaskedArray):
                mask = val.mask
                if mask is np.ma.nomask or (isinstance(mask, np.bool_) and not mask):
                    num_buf[j, pos] = val.data
                elif isinstance(mask, np.bool_) and mask:
                    continue
                else:
                    valid = ~mask
                    if valid.any():
                        num_buf[j, pos[valid]] = val.data[valid]
            else:
                num_buf[j, pos] = val
    for col in non_num_cols:
        val = batch_np[col]
        dst = non_num_bufs[col]
        if isinstance(val, np.ma.MaskedArray):
            mask = val.mask
            if mask is np.ma.nomask or (isinstance(mask, np.bool_) and not mask):
                dst[pos] = val.data
            elif isinstance(mask, np.bool_) and mask:
                continue
            else:
                valid = ~mask
                if valid.any():
                    dst[pos[valid]] = val.data[valid]
        else:
            dst[pos] = val


def _execute_dfs_v3_sql(
    snap: Snapshot,
    examples_keyed: pd.DataFrame,
    plan: dict[str, Any],
    *,
    threads: int | None = None,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
    float32_output: bool = True,
    keep_columns: set[str] | None = None,
) -> pd.DataFrame:
    """Execute DFS v3 SQL on one reusable DuckDB connection with ASOF streams & bounded cutoff batching."""
    steps, final_sql, col_meta = _compile_dfs_v3_steps(
        plan,
        float32_output=float32_output,
        keep_columns=keep_columns,
        include_pos=True,
    )
    unique_cutoffs = sorted(pd.Timestamp(c) for c in examples_keyed["seed_time"].dropna().unique())
    if not unique_cutoffs or not col_meta:
        return examples_keyed[["row_id"]].copy()

    if not examples_keyed["row_id"].is_unique:
        # SQL groups and joins on row_id: duplicates would merge rows across cutoffs (future leakage)
        raise ValueError("DFS v3 requires unique example row_id values")
    n_rows = len(examples_keyed)
    row_ids = examples_keyed["row_id"].to_numpy()
    entity_key = plan["entity_key"]
    ex_with_pos = pd.DataFrame({
        "__pos__": np.arange(n_rows, dtype=np.int64),
        "row_id": row_ids,
        entity_key: examples_keyed[entity_key].to_numpy(),
        "seed_time": examples_keyed["seed_time"].to_numpy(),
    })

    max_seed_ts = unique_cutoffs[-1]
    n_threads = threads if threads is not None else min(max(1, os.cpu_count() or 4), 16)
    mem_lim = memory_limit or _default_memory_limit()

    tmp_ctx = _make_temp_spill_dir(temp_directory, prefix="toqan_dfs_v3_")
    spill_sql = tmp_ctx.name.replace("'", "''")

    num_cols = [c for c, is_num in col_meta if is_num]
    non_num_cols = [c for c, is_num in col_meta if not is_num]
    out_dtype = np.float32 if float32_output else np.float64
    num_buf: np.ndarray | None = None
    non_num_bufs: dict[str, np.ndarray] = {}
    buffers_allocated = False

    def _ensure_buffers() -> None:
        nonlocal num_buf, non_num_bufs, buffers_allocated
        if buffers_allocated:
            return
        if num_cols:
            num_buf = np.full((len(num_cols), n_rows), np.nan, dtype=out_dtype)
        non_num_bufs = {c: np.full(n_rows, None, dtype=object) for c in non_num_cols}
        buffers_allocated = True

    all_step_sql = "\n".join(s_sql for _, s_sql in steps)
    needed_streams = set(re.findall(r"\b(__[a-z0-9_]+)\b", all_step_sql))

    has_static_graphs = bool(plan.get("static_graphs"))
    should_batch = len(unique_cutoffs) > 1 and (
        n_rows > V3_MAX_BATCH_EXAMPLE_ROWS
        or (has_static_graphs and len(unique_cutoffs) > V3_CUTOFF_BATCH_SIZE)
    )

    con: duckdb.DuckDBPyConnection | None = None
    registered_refs: list[pd.DataFrame] = []
    try:
        con = duckdb.connect(config={"threads": int(n_threads)})
        con.execute("SET preserve_insertion_order = false")
        con.execute(f"SET memory_limit = '{mem_lim}'")
        con.execute(f"PRAGMA temp_directory='{spill_sql}'")
        con.execute("SET enable_external_access = false")

        for name in snap.spec.feature_tables():
            safe_df = sanitize_frame_for_duckdb(snap.frames[name])
            registered_refs.append(safe_df)
            con.register(name, safe_df)

        con.execute("SET lock_configuration = true")

        # Precompute strictly pre-cutoff ASOF cumulative streams ONCE before batching
        created_streams = _materialize_asof_streams(
            con,
            plan,
            max_seed_ts,
            needed_streams=needed_streams,
        )

        drop_after_step, drop_after_final = _compute_drop_schedule(
            steps,
            final_sql,
            droppable_streams=() if should_batch else created_streams,
        )

        if should_batch:
            cutoff_counts = ex_with_pos["seed_time"].value_counts().to_dict()
            batches: list[list[pd.Timestamp]] = []
            cur_batch: list[pd.Timestamp] = []
            cur_rows = 0
            for ts in unique_cutoffs:
                c_rows = int(cutoff_counts.get(ts, 0))
                if cur_batch and (
                    len(cur_batch) >= V3_CUTOFF_BATCH_SIZE or cur_rows + c_rows > V3_MAX_BATCH_EXAMPLE_ROWS
                ):
                    batches.append(cur_batch)
                    cur_batch = []
                    cur_rows = 0
                cur_batch.append(ts)
                cur_rows += c_rows
            if cur_batch:
                batches.append(cur_batch)

            for batch_list in batches:
                ex_batch = ex_with_pos[ex_with_pos["seed_time"].isin(set(batch_list))].reset_index(
                    drop=True
                )
                if len(ex_batch) == 0:
                    continue
                con.register("examples", ex_batch)
                batch_np = _run_stepped_batch(
                    con,
                    steps,
                    final_sql,
                    drop_after_step=drop_after_step,
                    drop_after_final=drop_after_final,
                )
                _ensure_buffers()
                _scatter_batch_into_buffers(
                    batch_np,
                    num_cols=num_cols,
                    non_num_cols=non_num_cols,
                    num_buf=num_buf,
                    non_num_bufs=non_num_bufs,
                )
                del batch_np, ex_batch

            nat_ex = ex_with_pos[ex_with_pos["seed_time"].isna()].reset_index(drop=True)
            if len(nat_ex) > 0:
                con.register("examples", nat_ex)
                batch_np = _run_stepped_batch(
                    con,
                    steps,
                    final_sql,
                    drop_after_step=drop_after_step,
                    drop_after_final=drop_after_final,
                )
                _ensure_buffers()
                _scatter_batch_into_buffers(
                    batch_np,
                    num_cols=num_cols,
                    non_num_cols=non_num_cols,
                    num_buf=num_buf,
                    non_num_bufs=non_num_bufs,
                )
                del batch_np, nat_ex
        else:
            con.register("examples", ex_with_pos)
            batch_np = _run_stepped_batch(
                con,
                steps,
                final_sql,
                drop_after_step=drop_after_step,
                drop_after_final=drop_after_final,
            )
            _ensure_buffers()
            _scatter_batch_into_buffers(
                batch_np,
                num_cols=num_cols,
                non_num_cols=non_num_cols,
                num_buf=num_buf,
                non_num_bufs=non_num_bufs,
            )
            del batch_np
    finally:
        if con is not None:
            con.close()
        registered_refs.clear()
        del registered_refs
        tmp_ctx.cleanup()
        gc.collect()

    if not buffers_allocated:
        return pd.DataFrame({"row_id": row_ids}, copy=False)

    # Zero-copy wrap of single contiguous (K, N) float block + interleaved non-float columns
    if num_buf is not None:
        out = pd.DataFrame(num_buf.T, columns=num_cols, copy=False)
        out.insert(0, "row_id", row_ids)
    else:
        out = pd.DataFrame({"row_id": row_ids}, copy=False)
    for target_idx, (col_name, is_num) in enumerate(col_meta, start=1):
        if not is_num:
            out.insert(target_idx, col_name, non_num_bufs[col_name])
    return out


def _v3_feature_family(col: str) -> str:
    low = col.lower()
    parts = low.split("__")
    tail = parts[-1]
    if parts[0] == "peer":
        return "p4_peer"
    if parts[0] == "h3":
        return "p3_hop3"
    if parts[0] == "graph":
        return "p3_graph"
    if tail.startswith("enum_"):
        return "p1_enum"
    if len(parts) >= 3:
        if "e2all_" in tail or "e2_" in tail:
            return "p3_e2"
        if "last_b_" in tail or tail.startswith(("b_", "mean_b_", "std_b_", "max_b_")):
            return "p3_bipartite"
        return "p3_d2_parent"
    if tail.startswith("causal_peer_rank_"):
        return "p2_rank"
    if tail.startswith(("norm_", "left_censor_")):
        return "p2_macro"
    if tail.startswith("decay_"):
        return "p1_decay"
    if tail.startswith("gp_"):
        return "p1_gp"
    if tail in (
        "days_since_last",
        "days_since_last_2",
        "days_since_last_3",
        "days_since_last_5",
        "median_gap_days",
        "mean_gap_days",
        "last_gap_days",
        "recency_to_gap_ratio",
        "recency_to_median_gap",
        "gap_acceleration",
        "days_since_first",
        "active_span_days",
        "month_entropy",
        "quarter_entropy",
    ):
        return "p1_cadence"
    if "yoy" in tail or "seasonal_ratio" in tail:
        return "p4_yoy"
    if parts[0] != "seed" and not tail.startswith(
        ("count_", "active_days_", "n_unique_", "diversity_", "share_", "sum_", "mean_", "min_", "max_", "std_", "mode_", "vel_", "trend_", "last_", "life_")
    ):
        return "lookup"
    return "p1_core"


def _v3_feature_priority_tier(col: str) -> int:
    low = col.lower()
    parts = low.split("__")
    tail = parts[-1]
    is_d2 = len(parts) >= 3

    if tail.startswith(("min_", "max_", "std_", "mode_")) and not (
        is_d2 and ("b_" in tail or "e2_" in tail)
    ):
        return 3

    if parts[0] in ("peer", "h3", "graph"):
        return 1
    if tail.startswith("enum_"):
        return 1
    if tail in (
        "days_since_last",
        "days_since_last_2",
        "days_since_last_3",
        "median_gap_days",
        "recency_to_median_gap",
        "gap_acceleration",
        "days_since_first",
        "mean_gap_days",
        "recency_to_gap_ratio",
        "life_count",
        "gp_rate_posterior",
        "gp_survival_prob",
        "left_censor_ratio",
        "seasonal_ratio_yoy",
        "yoy_growth_28d",
    ):
        return 1
    if tail.startswith((
        "decay_cnt_",
        "decay_ratio_",
        "decay_mean_",
        "decay_sum_",
        "causal_peer_rank_",
        "norm_life_",
        "norm_count_28d",
        "vel_ratio_",
        "last_",
        "sum_share_",
        "mean_shift_",
        "null_share_",
    )):
        return 1
    if is_d2 and (
        tail.startswith(("last_b_", "mean_b_", "b_mean_", "e2_", "sum_", "mean_"))
    ):
        return 1
    if tail.startswith(("sum_", "mean_")) and tail.endswith(("_life", "_7d", "_28d")):
        return 1
    if len(parts) == 2 and parts[0] != "seed" and not tail.startswith(
        ("count_", "active_days_", "n_unique_", "diversity_", "share_", "sum_", "mean_")
    ):
        return 1
    return 2


def _v3_corr_rank(col: str) -> tuple[int, int, str]:
    tier = _v3_feature_priority_tier(col)
    tail = col.lower().split("__")[-1]
    subrank = 50
    if tail in ("days_since_last", "life_count", "gp_rate_posterior", "gp_survival_prob"):
        subrank = 0
    elif tail.startswith(("decay_cnt_", "decay_mean_", "causal_peer_rank_", "last_b_", "e2_")):
        subrank = 5
    elif tail in ("days_since_last_2", "median_gap_days", "recency_to_median_gap", "gap_acceleration"):
        subrank = 10
    elif tail.startswith(("sum_", "mean_", "count_", "norm_")):
        subrank = 15
    elif tail.startswith(("vel_ratio_", "trend_", "last_", "share_of_life_", "sum_share_", "mean_shift_")):
        subrank = 25
    return (tier, subrank, col)


def clean_dfs_v3_features(
    features: pd.DataFrame,
    *,
    train_count: int,
    max_features: int | None = None,
    corr_threshold: float = V3_CORR_THRESHOLD,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Train-only cleanup & primitive-balanced priority budgeting for DFS v3."""
    candidates = [c for c in features.columns if c != "row_id"]
    if not candidates or train_count <= 0:
        return features[["row_id"]].copy(), {}

    n_tr = min(int(train_count), len(features))
    dropped: dict[str, str] = {}

    for col in candidates:
        values = features[col].iloc[:n_tr]
        if is_nested_column(values):
            dropped[col] = "nested-unhashable"
            continue
        if values.isna().all():
            dropped[col] = "all-null-in-train"
        elif values.nunique(dropna=False) <= 1:
            dropped[col] = "constant-in-train"

    sample_idx: np.ndarray | None = None
    if n_tr > V3_CORR_SAMPLE:
        sample_idx = (
            pd.RangeIndex(n_tr)
            .to_series()
            .sample(V3_CORR_SAMPLE, random_state=seed)
            .to_numpy(dtype=np.int64)
        )

    numeric = [c for c in candidates if c not in dropped and is_numeric_dtype(features[c])]
    if len(numeric) > 1 and n_tr >= 10:
        cov_map = {c: float(features[c].iloc[:n_tr].notna().mean()) for c in numeric}
        numeric_ordered = sorted(
            numeric,
            key=lambda c: (-round(cov_map[c], 2), *_v3_corr_rank(c)),
        )
        if sample_idx is not None:
            sample = pd.DataFrame(
                {c: features[c].to_numpy(copy=False)[sample_idx] for c in numeric_ordered},
                copy=False,
            )
        else:
            sample = pd.DataFrame(
                {c: features[c].iloc[:n_tr].to_numpy(copy=False) for c in numeric_ordered},
                copy=False,
            )
        corr = sample.astype(float).corr(min_periods=10).abs().to_numpy()
        del sample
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
        # Score each feature, then round-robin across primitive families inside each tier
        # so compact budgets (e.g. <= 80) always retain balanced P1/P2/P3/P4 diversity.
        scored_by_tier_fam: dict[int, dict[str, list[tuple[float, int, str]]]] = {1: {}, 2: {}, 3: {}}
        n_samp = len(sample_idx) if sample_idx is not None else max(1, n_tr)
        for col in remaining:
            s = features[col].iloc[sample_idx] if sample_idx is not None else features[col].iloc[:n_tr]
            tier = _v3_feature_priority_tier(col)
            fam = _v3_feature_family(col)
            coverage = float(s.notna().mean())
            is_num = 1 if is_numeric_dtype(s) else 0
            vc = s.value_counts(dropna=False)
            top_freq = float(vc.iloc[0]) / float(n_samp) if len(vc) > 0 else 1.0
            non_mode_frac = max(0.0, 1.0 - top_freq)
            nunique = int(s.nunique(dropna=True))
            score = coverage * 4.0 + non_mode_frac * 6.0 + min(nunique, 100) / 100.0 + (0.25 if is_num else 0.0)
            scored_by_tier_fam[tier].setdefault(fam, []).append((-score, -is_num, col))

        keep_list: list[str] = []
        for tier in (1, 2, 3):
            fams = sorted(scored_by_tier_fam[tier])
            for fam in fams:
                scored_by_tier_fam[tier][fam].sort()
            pos = {fam: 0 for fam in fams}
            while len(keep_list) < max_features:
                progressed = False
                for fam in fams:
                    idx_f = pos[fam]
                    lst = scored_by_tier_fam[tier][fam]
                    if idx_f < len(lst):
                        keep_list.append(lst[idx_f][2])
                        pos[fam] = idx_f + 1
                        progressed = True
                        if len(keep_list) >= max_features:
                            break
                if not progressed:
                    break

        keep_set = set(keep_list)
        for col in remaining:
            if col not in keep_set:
                dropped[col] = f"column-budget>{max_features}"
        remaining = [c for c in remaining if c in keep_set]

    # Zero-copy view when keeping the majority of columns (avoids doubling full-matrix peak RAM);
    # compact copy when dropping > 50% so discarded columns can be freed immediately.
    if not dropped and list(features.columns) == ["row_id", *candidates]:
        return features.copy(deep=False), dropped
    if len(remaining) <= len(candidates) // 2:
        return features[["row_id", *remaining]].copy(), dropped
    if list(features.columns) == ["row_id", *candidates]:
        out = features.copy(deep=False)
        for col in dropped:
            del out[col]
        return out, dropped
    return pd.DataFrame({c: features[c] for c in ("row_id", *remaining)}, copy=False), dropped


def build_dfs_v3_features(
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    cutoff_column: str | None,
    time_columns: dict[str, str],
    key_columns: list[str],
    train_count: int,
    caller_columns: list[str] | tuple[str, ...] = (),
    max_features: int | None = None,
    compact: bool = False,
    compact_max_features: int = V3_COMPACT_MAX_FEATURES,
    train_y: np.ndarray | pd.Series | None = None,
    task_kind: str = "binary",
    entity_table: str | None = None,
    primary_keys: dict[str, str | None] | None = None,
    foreign_keys: dict[str, dict[str, str]] | None = None,
    windows: tuple[int, ...] | list[int] | None = None,
    threads: int | None = None,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
    float32_output: bool = True,
    entity_key_fn,
    profile_fn,
    find_children_fn,
    find_lookups_fn,
    supervised_selector_fn=None,
    result_cls,
):
    """Build schema-driven DFS v3 features with strict point-in-time causality."""
    empty = result_cls(
        features=examples[["row_id"]].copy(),
        plan={
            "version": "toqan-dfs-v3",
            "kept_columns": [],
            "entity_key": None,
            "children": [],
            "entity_lookups": [],
            "peer_cohorts": [],
        },
        dropped={},
        spec=[],
    )
    if not tables or len(examples) == 0:
        return empty

    keys = [k for k in key_columns if k != cutoff_column]
    entity_key = entity_key_fn(examples, tables, time_columns, keys)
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
            else pd.Timestamp(V3_FIXED_CUTOFF)
        ),
    })

    train_cutoffs = sorted(pd.Timestamp(c) for c in ex_keyed["seed_time"].iloc[:train_count].dropna().unique())
    last_train_cutoff = train_cutoffs[-1] if train_cutoffs else None

    children_raw = find_children_fn(snap, entity_key, entity_table=entity_table)
    lookups_raw = find_lookups_fn(snap, entity_key, entity_table=entity_table)
    if not children_raw and not lookups_raw:
        return empty

    span_days = _compute_train_span_days(snap, children_raw, last_train_cutoff)
    chosen_windows, num_windows, decay_taus = _select_v3_windows_and_taus(
        span_days, override_windows=windows
    )

    # Calendar-drift guard (P4): never emit seed__month by default in v3; keep dow only if
    # training cutoffs span weekdays and are not strictly 1st-of-month snapshots.
    if (
        cutoff_column
        and len({c.dayofweek for c in train_cutoffs}) > 1
        and not all(c.day == 1 for c in train_cutoffs)
    ):
        calendar = ["day_of_week"]
    else:
        calendar = []

    entity_lookups_plan: list[dict[str, Any]] = []
    for lname in lookups_raw:
        tspec = snap.spec.tables[lname]
        reserved = {c for c in (tspec.key, tspec.time, *tspec.links) if c}
        col_types = profile_fn(snap.frames[lname], reserved=reserved, time_col=None, cutoff=None)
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
        col_types = profile_fn(
            snap.frames[cname],
            reserved=reserved,
            time_col=tspec.time,
            cutoff=last_train_cutoff,
        )
        col_types = {c: k for c, k in col_types.items() if k != "list"}
        # Profile coverage & MNAR partial-null status strictly on pre-cutoff training slice
        cframe = snap.frames[cname]
        csub = _sample_pre_cutoff(cframe, tspec.time, last_train_cutoff, max_rows=100_000)
        num_cands = [c for c, k in col_types.items() if k == "number"]
        num_cov = {c: float(csub[c].notna().mean()) if len(csub) > 0 else 0.0 for c in num_cands}
        bp_num_cols = _rank_numeric_columns(csub, num_cands, limit=V3_MAX_BP_NUM_COLS)
        mnar_num_cols = sorted(c for c in num_cands if 0.01 <= (1.0 - num_cov[c]) <= 0.99)
        enum_cols = _detect_enum_columns(csub, col_types)

        parents_scored: list[tuple[int, float, float, str, str, dict[str, Any]]] = []
        for other_link, pname in sorted(tspec.links.items()):
            if other_link == link:
                continue
            pspec = snap.spec.tables[pname]
            if not pspec.key:
                continue
            p_reserved = {c for c in (pspec.key, pspec.time, *pspec.links) if c}
            p_types = profile_fn(
                snap.frames[pname],
                reserved=p_reserved,
                time_col=pspec.time,
                cutoff=last_train_cutoff if pspec.time else None,
            )
            p_nums_all = sorted(c for c, k in p_types.items() if k == "number")
            p_cats_all = sorted(c for c, k in p_types.items() if k == "category")
            psub: pd.DataFrame | None = None
            if len(p_nums_all) > V3_MAX_PARENT_NUM_COLS or len(p_cats_all) > V3_MAX_PARENT_CAT_COLS:
                psub = _sample_pre_cutoff(snap.frames[pname], pspec.time, last_train_cutoff, max_rows=50_000)
            if len(p_nums_all) > V3_MAX_PARENT_NUM_COLS:
                p_nums = _rank_numeric_columns(psub, p_nums_all, limit=V3_MAX_PARENT_NUM_COLS)
            else:
                p_nums = p_nums_all
            if len(p_cats_all) > V3_MAX_PARENT_CAT_COLS:
                p_cats = _rank_categorical_columns(psub, p_cats_all, limit=V3_MAX_PARENT_CAT_COLS)
            else:
                p_cats = p_cats_all
            if len(p_nums) + len(p_cats) > V3_MAX_PARENT_COLS:
                if psub is None:
                    psub = _sample_pre_cutoff(snap.frames[pname], pspec.time, last_train_cutoff, max_rows=50_000)
                p_nums, p_cats = _limit_parent_columns(psub, p_nums, p_cats, limit=V3_MAX_PARENT_COLS)
            extra_tables = _discover_b_extra_tables(
                snap,
                entity_key=entity_key,
                entity_table=entity_table,
                parent_table=pname,
                parent_key=pspec.key,
                parent_link_child=cname,
                last_train_cutoff=last_train_cutoff,
                profile_fn=profile_fn,
            )
            fk_var, fk_cov, fk_non_mode = _score_fk_column(csub, other_link)
            p_richness = len(p_nums) + len(p_cats) + len(extra_tables)
            fk_score = fk_cov * (0.5 + 0.5 * fk_non_mode) * (1.0 + 0.1 * min(p_richness, 20))
            parents_scored.append((
                -int(fk_var and fk_cov > 0.0),
                -round(fk_score, 6),
                -round(fk_cov, 4),
                other_link,
                pname,
                {
                    "link": other_link,
                    "table": pname,
                    "key": pspec.key,
                    "time": pspec.time,
                    "numbers": p_nums,
                    "categories": p_cats,
                    "extra_tables": extra_tables,
                },
            ))
        parents_scored.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
        parents_plan: list[dict[str, Any]] = [p[5] for p in parents_scored[:V3_MAX_SIBLING_FKS]]

        rank_num_cols = _rank_numeric_columns(csub, num_cands, limit=2)
        peer_standing = _build_child_peer_standing_spec(
            cframe,
            link,
            tspec.time,
            last_train_cutoff,
            rank_num_cols,
            decay_taus,
        )

        children_plan.append({
            "table": cname,
            "link": link,
            "time": tspec.time,
            "key": tspec.key,
            "columns": col_types,
            "bp_num_cols": bp_num_cols,
            "mnar_num_cols": mnar_num_cols,
            "enum_cols": enum_cols,
            "peer_standing": peer_standing,
            "enable_e2_all": len(snap.frames[cname]) <= LARGE_EVENT_TABLE_ROWS,
            "parents": parents_plan,
        })

    hop3_specs = _discover_hop3_specs(
        snap, children_plan, entity_table, last_train_cutoff=last_train_cutoff
    )
    static_graphs = _discover_static_graph_tables(
        snap,
        entity_key=entity_key,
        entity_table=entity_table,
        last_train_cutoff=last_train_cutoff,
        profile_fn=profile_fn,
    )
    peer_cohorts = _detect_peer_cohorts(
        snap,
        entity_lookups_plan,
        entity_key,
        ex_keyed[entity_key].iloc[:train_count],
        children_plan,
    )

    plan: dict[str, Any] = {
        "version": "toqan-dfs-v3",
        "windows": chosen_windows,
        "num_windows": num_windows,
        "decay_taus": decay_taus,
        "enable_yoy": span_days > 400.0,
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
        "hop3_specs": hop3_specs,
        "static_graphs": static_graphs,
        "peer_cohorts": peer_cohorts,
        "float32_output": bool(float32_output),
        "kept_columns": [],
    }

    raw = _execute_dfs_v3_sql(
        snap,
        ex_keyed,
        plan,
        threads=threads,
        memory_limit=memory_limit,
        temp_directory=temp_directory,
        float32_output=float32_output,
    )
    effective_cap = compact_max_features if compact else max_features
    if compact and max_features is not None:
        effective_cap = min(max_features, compact_max_features)

    if compact and train_y is not None and supervised_selector_fn is not None and effective_cap is not None:
        cleaned, dropped = supervised_selector_fn(
            raw,
            train_y,
            train_count=train_count,
            task_kind=task_kind,
            max_features=effective_cap,
            n_jobs=threads if threads is not None else -1,
        )
    else:
        cleaned, dropped = clean_dfs_v3_features(
            raw,
            train_count=train_count,
            max_features=effective_cap,
        )
    del raw
    kept = list(cleaned.columns[1:])
    plan["kept_columns"] = kept
    spec = [
        {"name": col, "definition": f"Point-in-time DuckDB DFS v3 feature `{col}`", "block": "dfs"}
        for col in kept
    ]
    return result_cls(features=cleaned, plan=plan, dropped=dropped, spec=spec)


def apply_dfs_v3_plan(
    plan: dict[str, Any],
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    dropped_columns: list[str] | tuple[str, ...] = (),
    threads: int | None = None,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Re-execute a previously fitted DFS v3 plan on new examples (leak-free replay)."""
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
            else pd.Timestamp(V3_FIXED_CUTOFF)
        ),
    })
    raw = _execute_dfs_v3_sql(
        snap,
        ex_keyed,
        plan,
        threads=threads,
        memory_limit=memory_limit,
        temp_directory=temp_directory,
        float32_output=bool(plan.get("float32_output", True)),
        keep_columns=set(kept),
    )
    expected_cols = ["row_id", *kept]
    if list(raw.columns) == expected_cols:
        return raw
    data: dict[str, Any] = {"row_id": raw["row_id"].to_numpy(copy=False)}
    missing_dtype = np.float32 if bool(plan.get("float32_output", True)) else np.float64
    for col in kept:
        if col in raw.columns:
            data[col] = raw[col].to_numpy(copy=False)
        else:
            data[col] = np.full(len(raw), np.nan, dtype=missing_dtype)
    return pd.DataFrame(data, copy=False)
