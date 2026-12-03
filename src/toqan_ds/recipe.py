# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Standalone DuckDB feature recipes: one SELECT that adds leak-checked columns to each example.

A recipe reads ``examples`` (entity rows with ``row_id`` and no target) plus relational tables,
returning exactly one row per ``row_id``. Every recipe is verified through five independent checks:

1. SQL rules: single read-only SELECT parsed by DuckDB; only declared tables; no table functions,
   system clocks, or randomness.
2. Spec match: output columns match the declared spec (<= 40 features, clean identifiers, no clashes).
3. Full build: exactly one row per example ``row_id``, finite numerics / clean scalar types.
4. Time check: outputs are invariant when future rows (>= cutoff) are truncated or extreme fake
   future rows are injected at cutoff, cutoff + 1s, and beyond.
5. Stability: outputs for an example do not depend on which other examples are present (no cross-row leakage).
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .world import sanitize_frame_for_duckdb

MAX_FEATURES = 40
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?(Z|[+-]\d{2}:?\d{2})?$")
BANNED_FUNCTIONS = {
    "now", "current_date", "current_time", "current_timestamp", "get_current_time",
    "get_current_timestamp", "today", "transaction_timestamp", "localtimestamp",
    "localtime", "random", "uuid", "gen_random_uuid", "uuidv4", "uuidv7", "setseed",
    "getenv", "current_setting", "nextval", "currval", "query", "query_table",
}
BUILD_SECONDS = 300


class RecipeError(ValueError):
    """Raised when a feature recipe fails validation, execution, or leakage checks."""

    def __init__(self, check: str, message: str, **details: Any):
        super().__init__(message)
        self.check = check
        self.details = details


def strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"--[^\n]*", " ", sql)


def _walk(node: Any):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def guard_sql(sql: str, tables: Any) -> str:
    """Check 1. ``tables`` are the names the recipe may read besides ``examples``."""
    if not isinstance(sql, str) or not sql.strip():
        raise RecipeError("sql_rules", "The recipe SQL is empty.")
    if len(sql) > 60_000:
        raise RecipeError("sql_rules", "The recipe SQL is longer than 60,000 characters.")
    text = strip_comments(sql).strip().rstrip(";")
    con = duckdb.connect()
    try:
        statements = con.extract_statements(text)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise RecipeError("sql_rules", "The recipe must be exactly one SELECT statement.")
        tree = json.loads(con.execute("SELECT json_serialize_sql(?)", [text]).fetchone()[0])
    except duckdb.Error as exc:
        raise RecipeError("sql_rules", f"The recipe SQL does not parse: {str(exc)[:300]}") from None
    finally:
        con.close()
    if tree.get("error"):
        raise RecipeError(
            "sql_rules", f"The recipe SQL does not parse: {tree.get('error_message', '')[:300]}"
        )
    ctes, used, functions = set(), set(), set()
    for node in _walk(tree):
        if "cte_map" in node:
            ctes.update(entry["key"].lower() for entry in node["cte_map"].get("map", []))
        if node.get("type") == "BASE_TABLE":
            if node.get("catalog_name") or node.get("schema_name"):
                raise RecipeError("sql_rules", "Read tables by their plain names only.")
            used.add(node["table_name"].lower())
        if node.get("type") == "TABLE_FUNCTION":
            raise RecipeError("sql_rules", "Table functions are not allowed in a recipe.")
        if "function_name" in node:
            functions.add(node.get("function_name", "").lower())
        if node.get("type") == "SAMPLE" or node.get("sample"):
            raise RecipeError("sql_rules", "Sampling makes features random; remove it.")
    banned = sorted(functions & BANNED_FUNCTIONS)
    if banned:
        raise RecipeError("sql_rules", f"Functions not allowed (clock or randomness): {banned}.")
    allowed = {"examples", *(t.lower() for t in tables)}
    unknown = sorted(used - allowed - ctes)
    if unknown:
        raise RecipeError("sql_rules", f"Unknown tables: {unknown}. Use examples or {sorted(tables)}.")
    return text


def coerce_dates(frame: pd.DataFrame, columns=()) -> pd.DataFrame:
    """Return a copy of ``frame`` where ISO date strings and named columns are UTC-naive timestamps."""
    out = frame.copy()
    for c in out.columns:
        s = out[c]
        named = c in columns
        if not named and (s.dtype != object or s.isna().all()):
            if isinstance(s.dtype, pd.DatetimeTZDtype):
                out[c] = s.dt.tz_convert("UTC").dt.tz_localize(None)
            continue
        if not named:
            sample = s.dropna().head(200)
            if not all(isinstance(v, str) and DATE.match(v) for v in sample):
                continue
        try:
            parsed = pd.to_datetime(s, utc=True, format="mixed")
        except (TypeError, ValueError):
            if named:
                raise RecipeError("invalid_request", f"Column {c!r} must hold timestamps.") from None
            continue
        out[c] = parsed.dt.tz_localize(None)
    return out


def _connect() -> duckdb.DuckDBPyConnection:
    n_threads = min(max(2, os.cpu_count() or 4), 16)
    con = duckdb.connect(config={"enable_external_access": False, "threads": int(n_threads)})
    con.execute("SET lock_configuration = true")
    return con


def build(sql: str, examples: pd.DataFrame, tables: dict[str, pd.DataFrame], seconds: float = BUILD_SECONDS) -> pd.DataFrame:
    """Run a recipe SQL query against ``examples`` and ``tables``, returning features indexed by ``row_id``."""
    con = _connect()
    timer = threading.Timer(seconds, con.interrupt)
    timer.start()
    try:
        refs = [sanitize_frame_for_duckdb(examples)]
        con.register("examples", refs[0])
        for name, frame in tables.items():
            safe = sanitize_frame_for_duckdb(frame)
            refs.append(safe)
            con.register(name, safe)
        out = con.execute(sql).df()
    except duckdb.InterruptException:
        raise RecipeError("full_build", f"The recipe ran longer than {seconds} s.") from None
    except duckdb.Error as exc:
        raise RecipeError("full_build", f"The recipe failed: {str(exc)[:400]}") from None
    finally:
        timer.cancel()
        con.close()
    if len(out.columns) == 0 or out.columns[0] != "row_id":
        raise RecipeError("full_build", "The first output column must be row_id.")
    if not out.columns.is_unique:
        raise RecipeError("full_build", "Output column names must be unique.")
    if not out.row_id.is_unique or len(out) != len(examples) or set(out.row_id) != set(examples.row_id):
        raise RecipeError(
            "full_build",
            "The recipe must return exactly one row per example row_id.",
            rows=len(out),
            examples=len(examples),
        )
    out = out.set_index("row_id").loc[examples.row_id].reset_index()
    for c in out.columns[1:]:
        s = out[c]
        if s.dtype == object:
            if s.dropna().map(lambda v: isinstance(v, (str, bool))).all():
                continue
            raise RecipeError("spec", f"Feature {c!r} must be a number, boolean, string or timestamp.")
        if is_numeric_dtype(s) and np.isinf(s.astype(float)).any():
            out[c] = s.replace([np.inf, -np.inf], np.nan)
    return out


def check_spec(spec: list[dict[str, Any]], columns: list[str], caller_columns: Any) -> None:
    """Check 2. Verify spec names match returned SQL columns with valid identifiers and no clashes."""
    names = [f.get("name") for f in spec]
    if len(columns) == 0:
        raise RecipeError("spec", "The recipe adds no features.")
    if len(columns) > MAX_FEATURES:
        raise RecipeError("spec", f"At most {MAX_FEATURES} features; the recipe adds {len(columns)}.")
    bad = [c for c in columns if not NAME.match(c)]
    if bad:
        raise RecipeError("spec", f"Feature names must be simple identifiers: {bad[:5]}.")
    clash = sorted(set(columns) & set(caller_columns))
    if clash:
        raise RecipeError("spec", f"Features must not reuse the caller's column names: {clash[:5]}.")
    if names != list(columns):
        raise RecipeError(
            "spec",
            "The spec must list the SQL output columns (after row_id) in the same order.",
            spec=names[:45],
            sql=list(columns)[:45],
        )


def _diff_mask(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    changed = np.zeros(len(a), dtype=bool)
    for c in a.columns:
        x, y = a[c], b[c]
        both_na = x.isna().to_numpy() & y.isna().to_numpy()
        if is_numeric_dtype(x) and is_numeric_dtype(y):
            eq = np.isclose(x.astype(float), y.astype(float), rtol=1e-9, atol=1e-9, equal_nan=True)
        else:
            eq = (x.astype(object) == y.astype(object)).to_numpy()
        changed |= ~(eq | both_na)
    return changed


def _keys(examples: pd.DataFrame, frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c in examples.columns and c not in ("row_id",)]


def _future_rows(
    frame: pd.DataFrame,
    column: str,
    examples: pd.DataFrame,
    ts: pd.Timestamp,
    keys: list[str],
    protected: set[str],
) -> pd.DataFrame:
    """Copies of sampled entities' last event dated at ts, ts+1s, and ts+3..39 days with extreme values."""
    if keys:
        wanted = examples[keys].drop_duplicates()
        base = frame.merge(wanted, on=keys, how="inner")
        base = base.sort_values(column).groupby(keys, dropna=False).tail(1)
    else:
        base = frame.tail(0)
    if base.empty:
        base = frame.sample(min(len(frame), 200), random_state=0)
    offsets = [
        pd.Timedelta(seconds=0),
        pd.Timedelta(seconds=1),
        *(pd.Timedelta(days=int(k)) for k in range(3, 40, 6)),
    ]
    copies = []
    for delta in offsets:
        fake = base.copy()
        fake[column] = pd.Timestamp(ts) + delta
        for c in fake.select_dtypes("number").columns:
            if c not in protected:
                fake[c] = 99_999
        copies.append(fake)
    return pd.concat([frame, *copies], ignore_index=True)


def time_and_stability_checks(
    sql: str,
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    cutoff: str | None,
    time_columns: dict[str, str],
    full: pd.DataFrame,
    seed: int = 0,
) -> dict[str, Any]:
    """Checks 4 and 5 on sampled cutoffs. ``full`` is the full build for stability comparison."""
    rng = np.random.default_rng(seed)
    report: dict[str, Any] = {
        "time_check": {"examples": 0, "mismatches": 0},
        "stability": {"examples": 0, "mismatches": 0},
    }
    full_idx = full.set_index("row_id")
    if cutoff is None:
        take = min(500, max(1, len(examples) // 2)) if len(examples) > 2 else len(examples)
        picks = [examples.iloc[rng.permutation(len(examples))[:take]]]
    else:
        stamps = pd.DatetimeIndex(sorted(examples[cutoff].dropna().unique()))
        chosen = stamps[np.unique(np.linspace(0, len(stamps) - 1, min(4, len(stamps))).round().astype(int))]
        picks = []
        for ts in chosen:
            group = examples[examples[cutoff] == ts]
            take = min(400, max(1, len(group) // 2)) if len(group) > 2 else len(group)
            picks.append(group.iloc[rng.permutation(len(group))[:take]])
    for sub in picks:
        want = build(sql, sub, tables)
        moved = _diff_mask(want.drop(columns="row_id"), full_idx.loc[sub.row_id].reset_index(drop=True))
        report["stability"]["examples"] += len(sub)
        report["stability"]["mismatches"] += int(moved.sum())
        if cutoff is None or not time_columns:
            continue
        ts = pd.Timestamp(sub[cutoff].iloc[0])
        for mode in ("truncate", "inject"):
            changed = {}
            for name, frame in tables.items():
                column = time_columns.get(name)
                if column is None:
                    changed[name] = frame
                elif mode == "truncate":
                    changed[name] = frame[frame[column] < ts]
                else:
                    keys = _keys(sub, frame)
                    others = {c for n, f in tables.items() if n != name for c in f.columns}
                    protected = set(keys) | (others & set(frame.columns)) | {column}
                    changed[name] = _future_rows(frame, column, sub, ts, keys, protected)
            got = build(sql, sub, changed)
            diff = _diff_mask(got.drop(columns="row_id"), want.drop(columns="row_id"))
            report["time_check"]["examples"] += len(sub)
            report["time_check"]["mismatches"] += int(diff.sum())
    report["time_check"]["passed"] = report["time_check"]["mismatches"] == 0
    report["stability"]["passed"] = report["stability"]["mismatches"] == 0
    if cutoff is None or not time_columns:
        report["time_check"]["skipped"] = "No cutoff column or event table times."
    return report


def examples_frame(frames: list[pd.DataFrame], target: str | None, cutoff: str | None) -> pd.DataFrame:
    """Stack example DataFrames (removing target if present) with a clean integer ``row_id``."""
    parts = [f.drop(columns=[target], errors="ignore") if target else f.copy() for f in frames]
    examples = pd.concat(parts, ignore_index=True)
    if "row_id" in examples:
        raise RecipeError("invalid_request", "row_id is reserved for feature recipes; rename it.")
    examples = coerce_dates(examples, [cutoff] if cutoff else [])
    examples.insert(0, "row_id", np.arange(len(examples), dtype=np.int64))
    return examples


def prepare_tables(tables: dict[str, pd.DataFrame], time_columns: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Validate table names and coerce timestamp columns to UTC-naive datetimes."""
    out: dict[str, pd.DataFrame] = {}
    for name, frame in tables.items():
        if not NAME.match(name) or name.lower() == "examples":
            raise RecipeError("invalid_request", f"Invalid table name {name!r}.")
        column = time_columns.get(name)
        if column is not None and column not in frame:
            raise RecipeError("invalid_request", f"Table {name!r} has no time column {column!r}.")
        out[name] = coerce_dates(frame, [column] if column else [])
    unknown = set(time_columns) - set(tables)
    if unknown:
        raise RecipeError("invalid_request", f"time_columns names unknown tables: {sorted(unknown)}.")
    return out


def run_checks(
    sql: str,
    spec: list[dict[str, Any]],
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    cutoff: str | None,
    time_columns: dict[str, str],
    caller_columns: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all five recipe checks. Returns ``(features, report)``; raises :class:`RecipeError` on failure."""
    text = guard_sql(sql, tables)
    features = build(text, examples, tables)
    check_spec(spec, list(features.columns[1:]), caller_columns)
    report: dict[str, Any] = {
        "sql_rules": {"passed": True},
        "spec": {"passed": True, "features": len(spec)},
        "full_build": {"passed": True, "rows": len(features)},
    }
    report |= time_and_stability_checks(text, examples, tables, cutoff, time_columns, features)
    for check in ("time_check", "stability"):
        if not report[check]["passed"]:
            raise RecipeError(
                check,
                "Features change when future events are removed or added."
                if check == "time_check"
                else "Features depend on which other examples are present (cross-row statistics).",
                report=report,
            )
    return features, report
