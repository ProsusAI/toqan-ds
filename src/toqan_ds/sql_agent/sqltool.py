# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Read-only SQL execution guard and sandboxed QueryService on the train-only world pack.

Enforces:
- Single statement per call (SELECT/WITH/DESCRIBE/SHOW only; DML/DDL/ATTACH/COPY/PRAGMA/file readers refused).
- Read-only DuckDB connection with external access disabled and configuration locked.
- Bounded query budget, row cap, statement timeout, and JSONL query log.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd

MAX_QUERIES = 30
MAX_ROWS = 1000
MAX_SQL_CHARS = 20_000

FORBIDDEN_WORDS = re.compile(
    r"\b(attach|detach|copy|export|import|install|load|pragma|set|reset|insert|update|delete|drop|create|alter|call|"
    r"checkpoint|vacuum|truncate|use|begin|commit|rollback|prepare|execute|summarize|force|"
    r"information_schema|sqlite_\w+|pg_\w+)\b",
    re.IGNORECASE,
)
LABEL_WORDS = re.compile(r"\b(label|labels|target|outcome|split|post_cutoff)\b", re.IGNORECASE)
FORBIDDEN_CALLS = re.compile(
    r"\b(read_\w+|glob|\w+_scan|duckdb_\w+|pragma_\w+|parquet_\w+|sniff_csv|getenv|current_setting|query|query_table|"
    r"list_files|which_secret|http_\w+|write_\w+|to_parquet|to_csv)\s*\(",
    re.IGNORECASE,
)
NONDETERMINISTIC = re.compile(
    r"\b(now|today|current_date|current_time|current_timestamp|localtime|localtimestamp|get_current_time|"
    r"get_current_timestamp|random|uuid|gen_random_uuid|setseed|nextval|tablesample)\b|using\s+sample",
    re.IGNORECASE,
)
FIRST_WORDS = ("select", "with", "describe", "show")


class Refused(ValueError):
    """Raised when a SQL statement violates sandbox rules."""


def _scrub(sql: str) -> str:
    text = re.sub(r"--[^\n]*", " ", sql)
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"'(?:[^']|'')*'", "''", text)
    return text.strip().rstrip(";").strip()


def _extract_table_names(sql: str) -> set[str]:
    """Extract referenced base table names (excluding CTE names) via DuckDB AST serialization."""
    con = duckdb.connect()
    try:
        raw = con.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0]
        tree = json.loads(raw)
    except Exception:
        try:
            return {t.lower() for t in duckdb.get_table_names(sql)}
        except Exception:
            return set()
    finally:
        con.close()
    if not isinstance(tree, dict) or tree.get("error"):
        try:
            return {t.lower() for t in duckdb.get_table_names(sql)}
        except Exception:
            return set()

    ctes: set[str] = set()
    used: set[str] = set()

    def _walk(node):
        if isinstance(node, dict):
            if "cte_map" in node:
                for entry in (node["cte_map"] or {}).get("map", []):
                    if isinstance(entry, dict) and entry.get("key"):
                        ctes.add(str(entry["key"]).lower())
            if node.get("type") == "BASE_TABLE" and node.get("table_name"):
                used.add(str(node["table_name"]).lower())
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(tree)
    return used - ctes


def check_sql(
    sql: str,
    allowed_tables: set[str],
    *,
    snippet: bool = False,
    forbidden_columns: Iterable[str] | None = None,
) -> str:
    """Validate ``sql`` against sandbox rules, returning the trimmed statement or raising :class:`Refused`."""
    if not isinstance(sql, str) or not sql.strip():
        raise Refused("empty statement")
    if len(sql) > MAX_SQL_CHARS:
        raise Refused(f"statement longer than {MAX_SQL_CHARS} characters")
    text = _scrub(sql)
    try:
        statements = duckdb.connect().extract_statements(sql)
    except Exception as err:
        raise Refused(f"cannot parse: {str(err).splitlines()[0]}") from None
    if len(statements) != 1:
        raise Refused("exactly one statement per call")
    if statements[0].type != duckdb.StatementType.SELECT:
        raise Refused("only read-only SELECT / WITH / DESCRIBE / SHOW statements are allowed")
    first = re.match(r"[A-Za-z_]+", text)
    if not first or first.group(0).lower() not in FIRST_WORDS:
        raise Refused("a statement must start with SELECT, WITH, DESCRIBE or SHOW")
    if snippet and first.group(0).lower() not in ("select", "with"):
        raise Refused("a feature snippet must be a SELECT or WITH query")
    hit = FORBIDDEN_WORDS.search(text)
    if hit:
        raise Refused(f"`{hit.group(0)}` is not allowed")
    hit = LABEL_WORDS.search(text)
    if hit:
        raise Refused(f"`{hit.group(0)}`: there are no labels, outcomes or splits in this database")
    if forbidden_columns:
        extra_cols = sorted({str(c).strip() for c in forbidden_columns if str(c).strip()})
        if extra_cols:
            extra_re = re.compile(r"\b(" + "|".join(re.escape(c) for c in extra_cols) + r")\b", re.IGNORECASE)
            extra_hit = extra_re.search(text)
            if extra_hit:
                raise Refused(f"`{extra_hit.group(0)}` is a restricted target/outcome column and is not allowed")
    hit = FORBIDDEN_CALLS.search(text)
    if hit:
        raise Refused(f"function `{hit.group(1)}` is not allowed")
    if snippet:
        hit = NONDETERMINISTIC.search(text)
        if hit:
            raise Refused(f"`{hit.group(0).strip()}` is nondeterministic; feature snippets must be repeatable")
    tables = _extract_table_names(sql)
    outside = sorted(t for t in tables if t not in {a.lower() for a in allowed_tables})
    if outside:
        raise Refused(f"tables outside the snapshot: {outside}")
    if snippet and "examples" not in tables:
        raise Refused("a feature snippet must read the `examples` table")
    return sql.strip().rstrip(";").strip()


def _jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


class QueryService:
    """Read-only access to the pack database with a query budget, row cap, and timeout."""

    def __init__(
        self,
        pack_path: Path,
        log_path: Path,
        allowed_tables: set[str],
        *,
        budget: int = MAX_QUERIES,
        max_rows: int = MAX_ROWS,
        timeout_s: float = 20.0,
        forbidden_columns: Iterable[str] | None = None,
    ):
        self.con = duckdb.connect(str(pack_path), read_only=True, config={"enable_external_access": False})
        self.con.execute("SET lock_configuration = true")
        self.log_path = Path(log_path)
        self.allowed = set(allowed_tables) | {"examples"}
        self.forbidden_columns = frozenset(str(c).lower() for c in (forbidden_columns or ()))
        self.budget = min(int(budget), MAX_QUERIES)
        self.max_rows = min(int(max_rows), MAX_ROWS)
        self.timeout_s = float(timeout_s)
        self.used = 0
        self.log: list[dict] = []

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def _log(self, kind: str, sql: str, **fields) -> None:
        entry = {"kind": kind, "n": self.used, "sql": sql, **fields}
        self.log.append(entry)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    def _execute(self, text: str, limit: int):
        timer = threading.Timer(self.timeout_s, self.con.interrupt)
        timer.start()
        try:
            cursor = self.con.execute(text)
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchmany(limit + 1)
        finally:
            timer.cancel()
        return columns, rows

    def query(self, sql: str) -> dict:
        """Execute one exploratory query from the agent. Never raises."""
        if self.used >= self.budget:
            self._log("query", str(sql)[:2000], status="budget_exhausted")
            return {"error": "budget_exhausted", "message": f"the budget of {self.budget} queries is used up", "remaining": 0}
        try:
            text = check_sql(sql, self.allowed, forbidden_columns=self.forbidden_columns)
        except Refused as err:
            self._log("query", str(sql)[:2000], status="refused", reason=str(err))
            return {"error": "refused", "message": str(err), "remaining": self.remaining}
        self.used += 1
        started = time.time()
        try:
            columns, rows = self._execute(text, self.max_rows)
        except Exception as err:
            message = str(err).splitlines()[0] if str(err) else type(err).__name__
            status = "timeout" if "INTERRUPT" in message.upper() else "error"
            self._log("query", text, status=status, reason=message, seconds=round(time.time() - started, 3))
            return {"error": status, "message": message, "remaining": self.remaining}
        truncated = len(rows) > self.max_rows
        rows = rows[: self.max_rows]
        self._log(
            "query",
            text,
            status="ok",
            rows=len(rows),
            columns=len(columns),
            truncated=truncated,
            seconds=round(time.time() - started, 3),
        )
        return {
            "columns": columns,
            "rows": [[_jsonable(v) for v in r] for r in rows],
            "truncated": truncated,
            "remaining": self.remaining,
        }

    def run_snippet(self, sql: str, max_rows: int) -> pd.DataFrame:
        """Dry-run a feature snippet on the pack (not counted against query budget)."""
        text = check_sql(sql, self.allowed, snippet=True, forbidden_columns=self.forbidden_columns)
        try:
            columns, rows = self._execute(text, max_rows)
        except Exception as err:
            raise RuntimeError(str(err).splitlines()[0] if str(err) else type(err).__name__) from None
        if len(rows) > max_rows:
            raise Refused(f"snippet returned more than {max_rows} rows (one row per example is required)")
        return pd.DataFrame(rows, columns=columns)

    def inspect_schema(
        self,
        table: str | None = None,
        *,
        include_stats: bool = True,
        redact_raw_values: bool = True,
    ) -> dict:
        """Sample-safe schema & aggregate stats strictly from the train pre-cutoff pack."""
        available = sorted(r[0] for r in self.con.execute("SHOW TABLES").fetchall() if r[0] in self.allowed)
        if table is not None:
            if table not in available:
                return {"error": "unknown_table", "message": f"table {table!r} not found", "available_tables": available}
            targets = [table]
        else:
            targets = available

        schema: dict[str, dict] = {}
        for name in targets:
            desc = self.con.execute(f'DESCRIBE "{name}"').fetchall()
            n_rows = int(self.con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0])
            cols = []
            for row in desc:
                cname, dtype = str(row[0]), str(row[1])
                entry: dict = {"name": cname, "type": dtype}
                if include_stats and n_rows > 0:
                    dtype_u = dtype.upper()
                    is_nested = ("[]" in dtype_u) or dtype_u.startswith(("LIST", "STRUCT", "MAP", "ARRAY"))
                    is_num = (not is_nested) and dtype_u.startswith((
                        "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
                        "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT",
                        "FLOAT", "DOUBLE", "DECIMAL", "REAL", "BOOLEAN",
                    ))
                    is_time = (not is_nested) and dtype_u.startswith(("TIMESTAMP", "DATE"))
                    if is_nested:
                        st = self.con.execute(
                            f'SELECT count(*) - count("{cname}") FROM "{name}"'
                        ).fetchone()
                        entry["null_rate"] = round(float(st[0]) / n_rows, 4)
                    elif is_num:
                        st = self.con.execute(
                            f'SELECT count(*) - count("{cname}"), count(DISTINCT "{cname}"), '
                            f'min(CAST("{cname}" AS DOUBLE)), max(CAST("{cname}" AS DOUBLE)), avg(CAST("{cname}" AS DOUBLE)) '
                            f'FROM "{name}"'
                        ).fetchone()
                        entry.update({
                            "null_rate": round(float(st[0]) / n_rows, 4),
                            "distinct": int(st[1]),
                            "min": _jsonable(st[2]),
                            "max": _jsonable(st[3]),
                            "mean": round(float(st[4]), 4) if st[4] is not None else None,
                        })
                    elif is_time:
                        st = self.con.execute(
                            f'SELECT count(*) - count("{cname}"), count(DISTINCT "{cname}"), '
                            f'min("{cname}"), max("{cname}") FROM "{name}"'
                        ).fetchone()
                        entry.update({
                            "null_rate": round(float(st[0]) / n_rows, 4),
                            "distinct": int(st[1]),
                            "min": _jsonable(st[2]),
                            "max": _jsonable(st[3]),
                        })
                    else:
                        st = self.con.execute(
                            f'SELECT count(*) - count("{cname}"), count(DISTINCT "{cname}") FROM "{name}"'
                        ).fetchone()
                        entry.update({
                            "null_rate": round(float(st[0]) / n_rows, 4),
                            "distinct": int(st[1]),
                        })
                        if not redact_raw_values and int(st[1]) <= 20:
                            top_vals = self.con.execute(
                                f'SELECT "{cname}", count(*) AS n FROM "{name}" WHERE "{cname}" IS NOT NULL '
                                f'GROUP BY 1 ORDER BY n DESC LIMIT 5'
                            ).fetchall()
                            entry["top_values"] = [{"value": _jsonable(v), "count": int(c)} for v, c in top_vals]
                cols.append(entry)
            schema[name] = {"rows": n_rows, "columns": cols}
        return {"tables": schema, "redacted_raw_values": bool(redact_raw_values)}

    def close(self) -> None:
        self.con.close()
