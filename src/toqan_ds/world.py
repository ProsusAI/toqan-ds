# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Relational snapshot representation, schema inference, and point-in-time DuckDB worlds.

A :class:`Snapshot` holds named pandas DataFrames alongside inferred or explicit
:class:`SnapshotSpec` metadata (primary keys, event timestamps, and foreign-key links).

Key invariants:
- Static lookup tables (``time is None``) are visible whole at every cutoff.
- Timed event tables (``time is not None``) expose strictly ``event_time < cutoff`` rows.
- Primary-key inference checks explicit ``key_columns``, ``id`` / ``*_id`` columns, and
  cross-table shared key columns *before* falling back to column 0, while safely ignoring
  float, boolean, datetime, and nested/unhashable columns (e.g., list/struct/ndarray).
"""

from __future__ import annotations

import datetime
import decimal
import json
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np
import pandas as pd

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
FORBIDDEN = re.compile(r"label|target|outcome|churn", re.IGNORECASE)

# Event tables above this row count skip the steps whose cost grows with every event an
# entity has: hop-3 paths, all-neighbour 2-hop aggregates, and multi-event text pooling.
LARGE_EVENT_TABLE_ROWS = 3_000_000

RESERVED_EXAMPLE_COLUMNS = ("row_id", "seed_time", "split", "cutoff", "label")

_NESTED_TYPES = (list, tuple, dict, set, np.ndarray)


def evenly_spaced_positions(n_rows: int, max_rows: int) -> np.ndarray:
    """Return at most ``max_rows`` sorted positions spread over all of ``range(n_rows)``.

    A whole-number stride such as ``range(n)[:: n // k][:k]`` stops early: with ``n = 1.9 * k``
    the stride is 1 and only the first ``k`` rows are read.
    """
    n, k = int(n_rows), int(max_rows)
    if n <= k:
        return np.arange(max(n, 0), dtype=np.int64)
    return (np.arange(k, dtype=np.int64) * n) // k


def is_nested_column(series: pd.Series) -> bool:
    """Return True if ``series`` holds nested/unhashable values (lists, ndarrays, structs, dicts)."""
    dtype_str = str(series.dtype).lower()
    if any(tok in dtype_str for tok in ("list", "struct", "map", "array")):
        return True
    if not pd.api.types.is_object_dtype(series):
        return False
    sample = series.dropna().head(32)
    if sample.empty:
        return False
    return any(isinstance(v, _NESTED_TYPES) for v in sample)


def is_list_like_column(series: pd.Series) -> bool:
    """Return True if ``series`` holds list/array/tuple values (e.g. ``product.category``)."""
    dtype_str = str(series.dtype).lower()
    if "list" in dtype_str or "array" in dtype_str:
        return True
    if not pd.api.types.is_object_dtype(series):
        return False
    sample = series.dropna().head(32)
    if sample.empty:
        return False
    return any(isinstance(v, (list, tuple, np.ndarray)) for v in sample) and not any(
        isinstance(v, dict) for v in sample
    )


def _normalize_nested_value(val: Any) -> Any:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, np.ndarray):
        return [
            None if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x)
            for x in val.tolist()
        ]
    if isinstance(val, (list, tuple)):
        return [
            None if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x)
            for x in val
        ]
    if isinstance(val, (dict, set)):
        return json.dumps(val, sort_keys=True, default=str)
    return val


def sanitize_frame_for_duckdb(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` (zero-copy when already clean) with nested/exotic columns made DuckDB-safe.

    Handles:
    - Fixed-width numpy string/date arrays (``list<...>`` from Parquet) -> plain Python ``list[str]``.
    - Dict/set/struct object columns -> deterministic JSON strings.
    - Timezone-aware datetime columns -> UTC tz-naive ``datetime64[ns]``.
    - Object columns holding ``uuid.UUID``, ``decimal.Decimal``, ``datetime.date``, ``bytes``,
      or mixed scalar Python types -> clean scalar dtypes DuckDB scans cleanly.
    """
    needs_fix: dict[str, str] = {}
    for c in frame.columns:
        s = frame[c]
        if is_nested_column(s):
            needs_fix[c] = "list" if is_list_like_column(s) else "json"
            continue
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            needs_fix[c] = "tz"
            continue
        if pd.api.types.is_object_dtype(s):
            sample = s.dropna().head(32)
            if sample.empty:
                continue
            types_seen = {type(v) for v in sample}
            if any(issubclass(t, uuid.UUID) for t in types_seen) or any(
                issubclass(t, (bytes, bytearray, memoryview)) for t in types_seen
            ):
                needs_fix[c] = "str"
            elif all(issubclass(t, (decimal.Decimal, int, float)) and not issubclass(t, bool) for t in types_seen) and any(
                issubclass(t, decimal.Decimal) for t in types_seen
            ):
                needs_fix[c] = "decimal"
            elif all(issubclass(t, (datetime.date, datetime.datetime, pd.Timestamp)) for t in types_seen):
                needs_fix[c] = "date"
            elif len(types_seen) > 1:
                # Mixed scalar types (e.g. int + str) can trip DuckDB pandas scanner
                non_num = [t for t in types_seen if not issubclass(t, (int, float, np.number)) or issubclass(t, bool)]
                if non_num:
                    needs_fix[c] = "str"

    if not needs_fix:
        return frame

    out = frame.copy(deep=False)
    for c, kind in needs_fix.items():
        s = frame[c]
        if kind == "list":
            out[c] = s.map(_normalize_nested_value)
        elif kind == "json":
            out[c] = s.map(lambda v: None if v is None else json.dumps(v, sort_keys=True, default=str))
        elif kind == "tz":
            out[c] = s.dt.tz_convert("UTC").dt.tz_localize(None)
        elif kind == "decimal":
            out[c] = pd.to_numeric(s, errors="coerce")
        elif kind == "date":
            dt = pd.to_datetime(s, errors="coerce", utc=True)
            out[c] = dt.dt.tz_localize(None)
        elif kind == "str":
            out[c] = s.map(
                lambda v: None
                if v is None or (isinstance(v, float) and np.isnan(v))
                else (v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else str(v))
            )
    return out


@dataclass(frozen=True)
class TableSpec:
    key: str | None
    time: str | None
    links: dict[str, str] = field(default_factory=dict)

    @property
    def static(self) -> bool:
        return self.time is None


@dataclass(frozen=True)
class SnapshotSpec:
    tables: dict[str, TableSpec]

    def feature_tables(self) -> list[str]:
        return list(self.tables)


@dataclass
class Snapshot:
    """In-memory relational database snapshot: time-coerced DataFrames + schema spec."""

    spec: SnapshotSpec
    frames: dict[str, pd.DataFrame]

    def copy(self) -> "Snapshot":
        return Snapshot(self.spec, dict(self.frames))


@dataclass(frozen=True)
class TaskSpec:
    """Metadata describing a prediction task over a relational snapshot."""

    task: str
    kind: str  # "binary" | "count" | "regression"
    metric: str
    entity: str
    entity_key: str
    cutoffs: dict[str, list[pd.Timestamp]]
    outcome_window_days: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    example_key: str | None = None
    carry: tuple[str, ...] = ()
    meta: tuple[str, ...] = ()
    label_extra: tuple[str, ...] = ()

    @property
    def unit_key(self) -> str:
        return self.entity_key

    def all_cutoffs(self):
        for split in ("train", "validation", "test"):
            for c in self.cutoffs.get(split, []):
                yield split, c


def _is_pk_candidate(series: pd.Series) -> bool:
    """Return True if ``series`` is a valid primary-key candidate (unique, non-null, scalar non-float)."""
    if len(series) == 0:
        return False
    if (
        pd.api.types.is_float_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
        or is_nested_column(series)
    ):
        return False
    try:
        return bool(series.notna().all() and series.is_unique)
    except TypeError:
        return False


def infer_snapshot_spec(
    frames: dict[str, pd.DataFrame],
    time_columns: dict[str, str],
    key_columns: tuple[str, ...] | list[str] = (),
    *,
    primary_keys: dict[str, str | None] | None = None,
    foreign_keys: dict[str, dict[str, str]] | None = None,
) -> SnapshotSpec:
    """Infer primary keys and foreign-key links across tables (or apply explicit schema metadata).

    Primary key preference per table (skipping float, bool, datetime, and nested columns):
    0. Explicit ``primary_keys[table]`` when provided and present in ``frame.columns``.
    1. Any column in ``key_columns`` that exists in a static table and is unique and non-null.
    2. Any ``id`` / ``*_id`` column that is unique and non-null.
    3. Cross-table shared column: any unique, non-null, non-float column whose name also
       appears in at least one other table (fixes schemas where the PK is not column 0 and
       does not end in ``_id``, such as ``sku``, ``asin``, or ``article_code``).
    4. Fallback: column 0 if unique, non-null, and non-float.
    5. Timed-table fallback: any column in ``key_columns`` that is unique and non-null.

    Foreign-key links use explicit ``foreign_keys[table]`` when provided, otherwise infer
    wherever a column matches another table's inferred primary key.
    """
    preferred = list(key_columns)
    preferred_set = set(preferred)
    explicit_pks = dict(primary_keys or {})
    explicit_fks = {t: dict(m) for t, m in (foreign_keys or {}).items()}

    # Precompute column presence across tables for cross-table PK detection
    col_tables: dict[str, set[str]] = {}
    for tname, df in frames.items():
        for col in df.columns:
            col_tables.setdefault(str(col), set()).add(tname)

    keys: dict[str, str | None] = {}
    for name, frame in frames.items():
        found: str | None = None
        is_timed = name in time_columns
        time_col = time_columns.get(name)
        if name in explicit_pks:
            pk_val = explicit_pks[name]
            keys[name] = pk_val if (pk_val and pk_val in frame.columns) else None
            continue
        if len(frame.columns):
            # 1. Explicit preferred key columns on static tables
            if not is_timed:
                for col in preferred:
                    if col in frame.columns and _is_pk_candidate(frame[col]):
                        found = col
                        break
            # 2. id / *_id / *Id naming convention
            if found is None:
                for col in frame.columns:
                    if col == time_col or (is_timed and col in preferred_set):
                        continue
                    col_str = str(col)
                    low = col_str.lower()
                    is_id_name = (
                        low == "id"
                        or low.endswith("_id")
                        or (len(col_str) > 2 and col_str.endswith("Id"))
                    )
                    if is_id_name and _is_pk_candidate(frame[col]):
                        found = col
                        break
            # 3. Cross-table shared column BEFORE column-0 fallback
            if found is None:
                for col in frame.columns:
                    if col == time_col or (is_timed and col in preferred_set):
                        continue
                    shared_others = col_tables.get(str(col), set()) - {name}
                    if shared_others and _is_pk_candidate(frame[col]):
                        found = col
                        break
            # 4. Fallback: column 0
            if found is None:
                first = frame.columns[0]
                if first != time_col and not (is_timed and first in preferred_set) and _is_pk_candidate(frame[first]):
                    found = first
            # 5. Timed table fallback to preferred key column
            if found is None and is_timed:
                for col in preferred:
                    if col in frame.columns and col != time_col and _is_pk_candidate(frame[col]):
                        found = col
                        break
        keys[name] = found

    tables = {}
    for name, frame in frames.items():
        if name in explicit_fks:
            links = {
                fk_col: target
                for fk_col, target in explicit_fks[name].items()
                if target != name and target in frames and fk_col in frame.columns
            }
        else:
            links = {
                c: other
                for other, k in keys.items()
                if other != name and k is not None
                for c in frame.columns
                if c == k and c != keys[name]
            }
        tables[name] = TableSpec(
            key=keys[name],
            time=time_columns.get(name),
            links=dict(sorted(links.items())),
        )
    return SnapshotSpec(tables)


def connect(*, threads: int | None = None) -> duckdb.DuckDBPyConnection:
    n_threads = threads if threads is not None else min(max(1, os.cpu_count() or 4), 16)
    return duckdb.connect(config={"threads": int(n_threads)})


def world_rows(snap: Snapshot, name: str, cutoff) -> pd.DataFrame:
    """Rows of table ``name`` visible strictly before ``cutoff`` (lookup tables shown whole)."""
    table = snap.spec.tables[name]
    frame = snap.frames[name]
    if table.static:
        return frame
    return frame[frame[table.time] < pd.Timestamp(cutoff)]


def open_world(
    snap: Snapshot,
    cutoff,
    extra: dict[str, pd.DataFrame] | None = None,
    *,
    threads: int | None = None,
    **_,
) -> duckdb.DuckDBPyConnection:
    """Open an isolated DuckDB connection holding only rows visible strictly before ``cutoff``.

    External access is disabled and configuration is locked so untrusted SQL cannot touch disk or network.
    Uses zero-copy DataFrame registration for fast replay on multi-million-row relational tables.
    """
    n_threads = threads if threads is not None else min(max(1, os.cpu_count() or 4), 16)
    con = duckdb.connect(config={"enable_external_access": False, "threads": int(n_threads)})
    for name in snap.spec.feature_tables():
        safe_df = sanitize_frame_for_duckdb(world_rows(snap, name, cutoff))
        con.register(name, safe_df)
    for name, frame in (extra or {}).items():
        safe_df = sanitize_frame_for_duckdb(frame)
        con.register(name, safe_df)
    con.execute("SET lock_configuration = true")
    return con
