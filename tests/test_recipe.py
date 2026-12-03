# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Tests for standalone DuckDB feature recipes (recipe.py)."""

from __future__ import annotations

import numpy as np
import pytest

from toqan_ds.recipe import RecipeError, guard_sql, run_checks


def test_guard_sql_blocks_hostile_and_nondeterministic_queries():
    with pytest.raises(RecipeError) as e1:
        guard_sql("SELECT row_id, now() AS t FROM examples", {"orders"})
    assert e1.value.check == "sql_rules"

    with pytest.raises(RecipeError):
        guard_sql("SELECT row_id, random() AS r FROM examples", {"orders"})

    with pytest.raises(RecipeError):
        guard_sql("DROP TABLE orders; SELECT row_id FROM examples", {"orders"})

    with pytest.raises(RecipeError):
        guard_sql("SELECT * FROM read_csv('secret.csv')", {"orders"})

    with pytest.raises(RecipeError):
        guard_sql("SELECT row_id FROM secret_table", {"orders"})


def test_recipe_run_checks_valid_round_trip(ecommerce_fixture):
    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))
    sql = """
    SELECT
        e.row_id,
        coalesce(sum(CASE WHEN o.order_time < e.cutoff AND o.order_time >= e.cutoff - INTERVAL 30 DAYS THEN o.qty END), 0.0) AS qty_30d
    FROM examples e
    LEFT JOIN orders o ON o.customer_id = e.customer_id
    GROUP BY e.row_id
    """
    spec = [{"name": "qty_30d", "definition": "Sum of qty in prior 30d"}]
    feats, report = run_checks(
        sql,
        spec,
        ex,
        ecommerce_fixture["tables"],
        cutoff="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        caller_columns=["customer_id", "cutoff"],
    )
    assert len(feats) == len(ex)
    assert list(feats.columns) == ["row_id", "qty_30d"]
    assert report["time_check"]["passed"] is True
    assert report["stability"]["passed"] is True


def test_recipe_rejects_leaky_and_cross_row_sql(ecommerce_fixture):
    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))

    # Leaky: uses <= cutoff instead of < cutoff
    leaky_sql = """
    SELECT e.row_id, coalesce(sum(CASE WHEN o.order_time <= e.cutoff THEN o.qty END), 0.0) AS bad_qty
    FROM examples e LEFT JOIN orders o ON o.customer_id = e.customer_id
    GROUP BY e.row_id
    """
    with pytest.raises(RecipeError) as err:
        run_checks(
            leaky_sql,
            [{"name": "bad_qty", "definition": "leaky"}],
            ex,
            ecommerce_fixture["tables"],
            cutoff="cutoff",
            time_columns=ecommerce_fixture["time_columns"],
            caller_columns=["customer_id"],
        )
    assert err.value.check == "time_check"

    # Cross-row instability: uses window mean over all examples
    cross_row_sql = "SELECT row_id, CAST(customer_id AS DOUBLE) - avg(CAST(customer_id AS DOUBLE)) OVER () AS centered_id FROM examples"
    with pytest.raises(RecipeError) as err2:
        run_checks(
            cross_row_sql,
            [{"name": "centered_id", "definition": "cross row"}],
            ex,
            ecommerce_fixture["tables"],
            cutoff="cutoff",
            time_columns=ecommerce_fixture["time_columns"],
            caller_columns=["customer_id"],
        )
    assert err2.value.check == "stability"
