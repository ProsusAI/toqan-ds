# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Compose committed SQL feature snippets into a single point-in-time DuckDB recipe SELECT.

Preserves per-cutoff point-in-time world semantics using DuckDB ``LATERAL`` subqueries: for every
distinct ``seed_time``, each event table is shadowed by a CTE filtering ``event_time < seed_time``,
so committed snippets execute unchanged against strictly pre-cutoff data.
"""

from __future__ import annotations

import re

from .features import PREFIX

EMPTY_SQL = "SELECT row_id FROM examples"


def _q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"--[^\n]*", " ", sql)


def _in_world(snippet: str, world_ctes: str) -> str:
    text = strip_comments(snippet).strip().rstrip(";").strip()
    m = re.match(r"with\s+recursive\b", text, re.I)
    if m:
        return f"WITH RECURSIVE {world_ctes}, {text[m.end():].lstrip()}"
    m = re.match(r"with\b", text, re.I)
    if m:
        return f"WITH {world_ctes}, {text[m.end():].lstrip()}"
    return f"WITH {world_ctes}\n{text}"


def compose(
    snippets: list[str],
    kept: list[tuple[int, str, str]],
    *,
    key_columns: list[str],
    cutoff_column: str | None,
    tables: list[str],
    time_columns: dict[str, str],
    aliases: dict[str, str] | None = None,
    inputs: tuple[str, list[str]] | None = None,
    fixed_cutoff: str = "2000-01-01",
) -> str:
    """Compile ``snippets`` + ``kept`` (snippet_idx, col_name, col_type) into one DuckDB recipe SELECT."""
    if not kept:
        return EMPTY_SQL
    used = sorted({i for i, _, _ in kept})
    cut = _q(cutoff_column) if cutoff_column else f"TIMESTAMP '{fixed_cutoff}'"
    ex_cols = ", ".join([
        "row_id",
        *(_q(k) for k in key_columns),
        *(f"{_q(src)} AS {_q(alias)}" for alias, src in (aliases or {}).items()),
    ])
    ctes = [
        f"__v2_examples AS (SELECT {ex_cols}, {cut} AS seed_time, strftime({cut}, '%Y-%m-%d') AS cutoff FROM examples)"
    ]
    if inputs:
        name, cols = inputs
        ctes.append(f"{_q(name)} AS (SELECT {', '.join(['row_id', *(_q(c) for c in cols)])} FROM examples)")
    events = [t for t in tables if t in time_columns]
    for t in events:
        ctes.append(f"{_q('__v2_src_' + t)} AS (SELECT * FROM {_q(t)})")
    ctes.append(
        "__v2_cutoffs AS (SELECT DISTINCT seed_time AS __v2_c FROM __v2_examples WHERE seed_time IS NOT NULL)"
    )
    world = ["examples AS (SELECT * FROM __v2_examples WHERE seed_time = __w.__v2_c)"]
    for t in events:
        world.append(f"{_q(t)} AS (SELECT * FROM {_q('__v2_src_' + t)} WHERE {_q(time_columns[t])} < __w.__v2_c)")
    world_ctes = ", ".join(world)
    for i in used:
        inner = _in_world(snippets[i], world_ctes)
        ctes.append(f"__v2_s{i} AS (SELECT __s.* FROM __v2_cutoffs __w, LATERAL (\n{inner}\n) __s)")
    select = ["e.row_id"]
    for i, col, typ in kept:
        sql_type = "VARCHAR" if typ == "category" else "DOUBLE"
        select.append(f"CAST(__v2_s{i}.{_q(col)} AS {sql_type}) AS {_q(PREFIX + col)}")
    joins = " ".join(f"LEFT JOIN __v2_s{i} ON __v2_s{i}.row_id = e.row_id" for i in used)
    return "WITH " + ",\n".join(ctes) + "\nSELECT " + ", ".join(select) + "\nFROM examples e " + joins
