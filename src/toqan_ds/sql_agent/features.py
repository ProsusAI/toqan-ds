# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Agent SQL feature proposals: parsing, parallel per-cutoff evaluation in point-in-time worlds, and validation.

Every snippet is executed independently per cutoff in ``open_world(snap, cutoff, extra={"examples": ...})``
so point-in-time safety holds by construction, and then validated strictly on training rows.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import reduce

import duckdb
import numpy as np
import pandas as pd

from ..world import FORBIDDEN, IDENT, Snapshot, TaskSpec, open_world
from .pack import forbidden_example_columns, safe_example_columns
from .sqltool import Refused, check_sql  # noqa: F401 - re-exported for callers

MAX_FEATURES = 40
MAX_SNIPPETS = 12
PREFIX = "agent__"
RESERVED = {"row_id", "seed_time", "split", "cutoff", "label"}
COLUMN_TYPES = ("number", "boolean", "category", "ordinal")
EXAMPLE_COLUMNS = ("row_id", "seed_time", "cutoff")


class ProposalError(ValueError):
    """The proposal as a whole is unusable; the message goes back to the agent."""


@dataclass(frozen=True)
class Proposal:
    snippets: tuple[str, ...]
    declared: dict = field(default_factory=dict)
    dropped_dfs_columns: tuple[str, ...] = ()


def apply_dfs_drops(
    frame: pd.DataFrame,
    dropped_dfs_columns: Iterable[str],
    *,
    protected_columns: Iterable[str] = (),
) -> pd.DataFrame:
    """Return ``frame`` without ``dropped_dfs_columns``, refusing to drop protected columns."""
    dropped = tuple(dict.fromkeys(str(c) for c in (dropped_dfs_columns or ()) if str(c).strip()))
    if not dropped:
        return frame
    protected = set(protected_columns or ())
    bad = sorted(set(dropped) & protected)
    if bad:
        raise ProposalError(f"refusing to drop protected column(s): {bad}")
    present = [c for c in dropped if c in frame.columns]
    return frame.drop(columns=present) if present else frame


def parse_proposal(raw: dict) -> Proposal:
    raw_dropped = raw.get("dropped_dfs_columns") or []
    if not isinstance(raw_dropped, list) or not all(isinstance(c, str) and c.strip() for c in raw_dropped):
        raise ProposalError("`dropped_dfs_columns` must be a list of non-empty column names")
    dropped = tuple(dict.fromkeys(c.strip() for c in raw_dropped))

    snippets = raw.get("snippets")
    if isinstance(snippets, str):
        snippets = [snippets]
    if snippets is None and dropped:
        snippets = []
    if not isinstance(snippets, list) or (not snippets and not dropped) or not all(isinstance(s, str) and s.strip() for s in snippets):
        raise ProposalError("`snippets` must be a non-empty list of SQL strings")
    if len(snippets) > MAX_SNIPPETS:
        raise ProposalError(f"at most {MAX_SNIPPETS} snippets")
    declared: dict = {}
    for item in raw.get("columns") or []:
        if not isinstance(item, dict) or "name" not in item:
            raise ProposalError("each entry of `columns` needs a `name`")
        name = str(item["name"])
        if name in declared:
            raise ProposalError(f"duplicate column name in `columns`: {name}")
        typ = item.get("type")
        if typ is not None and typ not in COLUMN_TYPES:
            raise ProposalError(f"{name}: type must be one of {COLUMN_TYPES}")
        declared[name] = {"type": typ, "description": str(item.get("description") or "")}
    return Proposal(tuple(s.strip() for s in snippets), declared, dropped)


def check_names(names: list[str], *, max_features: int = MAX_FEATURES) -> None:
    if not names:
        raise ProposalError("the snippets return no feature columns")
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ProposalError(f"duplicate feature name: {name}")
        seen.add(name)
        if not IDENT.match(name):
            raise ProposalError(f"{name!r} is not a plain identifier")
        if name.lower() in RESERVED or name.lower() == "entity_key":
            raise ProposalError(f"{name} is a reserved name")
        if FORBIDDEN.search(name):
            raise ProposalError(f"{name} looks like a label (label-like words are not allowed in names)")
        if name.startswith(PREFIX):
            raise ProposalError(f"names may not start with {PREFIX} (added automatically)")
    if len(names) > max_features:
        raise ProposalError(f"{len(names)} feature columns proposed; at most {max_features}")


def allowed_tables(snap: Snapshot) -> set[str]:
    return {*snap.spec.feature_tables(), "examples"}


def snippet_tables(sql: str, snap: Snapshot) -> tuple[str, ...]:
    return tuple(sorted({t for t in duckdb.get_table_names(sql) if t in snap.spec.tables}))


def _run(con, sql: str, row_ids: pd.Series, timeout_s: float) -> pd.DataFrame:
    timer = threading.Timer(timeout_s, con.interrupt)
    timer.start()
    try:
        cursor = con.execute(sql)
        columns = [d[0] for d in cursor.description]
        frame = cursor.fetch_df()
    except Exception as err:
        raise ProposalError(f"snippet failed: {str(err).splitlines()[0]}") from None
    finally:
        timer.cancel()
    if len(set(columns)) != len(columns):
        raise ProposalError(f"a snippet returns duplicate column names: {columns}")
    frame.columns = columns
    if "row_id" not in columns or len(columns) < 2:
        raise ProposalError("each snippet must return row_id plus at least one feature column")
    if frame["row_id"].duplicated().any() or len(frame) != len(row_ids) or set(frame["row_id"]) != set(row_ids):
        raise ProposalError(
            f"a snippet must return exactly one row per example ({len(frame)} rows for {len(row_ids)} examples at this cutoff)"
        )
    return frame


def _evaluate_one_cutoff(
    snap: Snapshot,
    seed: pd.Timestamp,
    ex: pd.DataFrame,
    texts: list[str],
    open_world_fn,
    timeout_s: float,
    snap_lock: threading.Lock | None = None,
) -> pd.DataFrame:
    if snap_lock is not None:
        with snap_lock:
            con = open_world_fn(snap, pd.Timestamp(seed), extra={"examples": ex})
    else:
        con = open_world_fn(snap, pd.Timestamp(seed), extra={"examples": ex})
    try:
        frames = [_run(con, text, ex["row_id"], timeout_s) for text in texts]
    finally:
        con.close()
    seen: set[str] = set()
    for frame in frames:
        clash = (set(frame.columns) - {"row_id"}) & seen
        if clash:
            raise ProposalError(f"duplicate feature name across snippets: {sorted(clash)}")
        seen |= set(frame.columns) - {"row_id"}
    return reduce(lambda a, b: a.merge(b, on="row_id", how="inner", validate="one_to_one"), frames)


def evaluate_snippets(
    snap: Snapshot,
    spec: TaskSpec,
    examples: pd.DataFrame,
    snippets,
    *,
    open_world_fn=open_world,
    timeout_s: float = 120.0,
    max_workers: int = 1,
) -> pd.DataFrame:
    """Evaluate snippets independently in isolated per-cutoff point-in-time worlds, returning ``row_id`` + features."""
    allowed = allowed_tables(snap)
    forbidden = forbidden_example_columns(spec)
    texts = [check_sql(s, allowed, snippet=True, forbidden_columns=forbidden) for s in snippets]
    cols = safe_example_columns(spec, examples.columns)
    groups = [
        (pd.Timestamp(seed), ex.reset_index(drop=True))
        for seed, ex in examples[cols].groupby("seed_time", sort=True)
    ]
    if not groups:
        return pd.DataFrame({"row_id": pd.Series(dtype="object")})

    workers = max(1, min(int(max_workers), len(groups)))
    if workers == 1:
        parts = [_evaluate_one_cutoff(snap, seed, ex, texts, open_world_fn, timeout_s) for seed, ex in groups]
    else:
        snap_lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_evaluate_one_cutoff, snap, seed, ex, texts, open_world_fn, timeout_s, snap_lock)
                for seed, ex in groups
            ]
            parts = [fut.result() for fut in futures]

    out = pd.concat(parts, ignore_index=True)
    if len(out) != len(examples) or out["row_id"].duplicated().any():
        raise ProposalError("agent features: not exactly one row per example")
    return out.sort_values("row_id", kind="mergesort").reset_index(drop=True)


def column_sources(snap: Snapshot, snippets, names_by_snippet: list[list[str]]) -> dict[str, tuple[str, ...]]:
    return {n: snippet_tables(sql, snap) for sql, names in zip(snippets, names_by_snippet) for n in names}


def snippet_columns(
    snap: Snapshot,
    spec: TaskSpec,
    examples: pd.DataFrame,
    snippets,
    *,
    open_world_fn=open_world,
) -> list[list[str]]:
    """Output column names of each snippet (inspected from one cutoff's world)."""
    seed = sorted(examples["seed_time"].unique())[-1]
    cols = safe_example_columns(spec, examples.columns)
    ex = examples[examples["seed_time"] == seed][cols].head(50).reset_index(drop=True)
    forbidden = forbidden_example_columns(spec)
    con = open_world_fn(snap, pd.Timestamp(seed), extra={"examples": ex})
    try:
        out = []
        for s in snippets:
            cursor = con.execute(check_sql(s, allowed_tables(snap), snippet=True, forbidden_columns=forbidden))
            out.append([d[0] for d in cursor.description if d[0] != "row_id"])
        return out
    finally:
        con.close()


@dataclass
class Validated:
    frame: pd.DataFrame
    types: dict[str, str]
    rejected: dict[str, str]
    stats: dict[str, dict]


def _normalise(series: pd.Series, declared: str | None) -> tuple[pd.Series | None, str | None, str | None]:
    s = series
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
        return None, None, "unsupported-type:datetime (convert to days in SQL)"
    if pd.api.types.is_bool_dtype(s) and not pd.api.types.is_object_dtype(s):
        typ = "boolean"
        s = s.astype("int8")
    elif pd.api.types.is_numeric_dtype(s):
        typ = "number"
        s = s.astype("float64")
    else:
        values = s.dropna()
        if len(values) == 0:
            return s.astype("float64"), "number", None
        kinds = {type(v) for v in values.head(1000)}
        if kinds <= {bool, np.bool_}:
            typ, s = "boolean", s.map(lambda v: np.nan if v is None or v is pd.NA else float(v)).astype("float64")
        elif all(isinstance(v, str) for v in values.head(1000)):
            typ, s = "category", s.map(lambda v: None if v is None or v is pd.NA else str(v)).astype("object")
        else:
            try:
                s = pd.to_numeric(s)
                typ = "number"
                s = s.astype("float64")
            except (TypeError, ValueError):
                return None, None, "unsupported-type:" + "/".join(sorted(k.__name__ for k in kinds))
    if typ == "boolean" and s.dtype == "float64" and not s.isna().any():
        s = s.astype("int8")
    if declared and declared != typ:
        if declared == "ordinal" and typ == "number":
            return s, "ordinal", None
        if declared == "boolean" and typ == "number":
            vals = set(s.dropna().unique())
            if vals <= {0.0, 1.0}:
                return s, "boolean", None
            return None, None, "declared-boolean-but-not-0/1"
        return None, None, f"type-mismatch:declared {declared}, found {typ}"
    return s, typ, None


def validate_columns(
    features: pd.DataFrame,
    train_mask: pd.Series,
    declared: dict | None = None,
    *,
    max_null_rate: float = 0.95,
    max_categories: int = 1000,
) -> Validated:
    """Normalise dtypes and reject columns by NULL rate, constants, and types strictly on training rows."""
    declared = declared or {}
    mask = np.asarray(train_mask, dtype=bool)
    out = {"row_id": features["row_id"].to_numpy()}
    types: dict[str, str] = {}
    rejected: dict[str, str] = {}
    stats: dict[str, dict] = {}
    for column in [c for c in features.columns if c != "row_id"]:
        series, typ, reason = _normalise(features[column], (declared.get(column) or {}).get("type"))
        if reason:
            rejected[column] = reason
            continue
        train = series[mask]
        null_rate = float(train.isna().mean()) if len(train) else 1.0
        stats[column] = {"train_null_rate": round(null_rate, 6), "type": typ}
        if typ in ("number", "ordinal", "boolean") and np.isinf(series.to_numpy(dtype="float64", na_value=np.nan)).any():
            rejected[column] = "non-finite-values"
        elif null_rate > max_null_rate:
            rejected[column] = f"null-rate>{max_null_rate}"
        elif train.nunique(dropna=False) <= 1:
            rejected[column] = "constant-in-train"
        elif typ == "category" and train.nunique() > max_categories:
            rejected[column] = f"too-many-categories>{max_categories}"
        else:
            out[column] = series.to_numpy()
            types[column] = typ
            stats[column]["train_distinct"] = int(train.nunique())
    return Validated(pd.DataFrame(out), types, rejected, stats)
