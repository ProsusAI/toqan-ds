# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Tests for the standalone temporal leakage verifier (verify.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from toqan_ds.dfs import apply_dfs_plan, build_dfs_features
from toqan_ds.recipe import build as build_recipe
from toqan_ds.sql_agent.compose import compose
from toqan_ds.verify import LeakageError, verify_no_future_leakage


def test_leakage_canary_passes_for_hardened_dfs(ecommerce_fixture):
    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))
    dfs_res = build_dfs_features(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=len(ex),
    )

    result = verify_no_future_leakage(
        lambda sub, tbls: apply_dfs_plan(dfs_res.plan, sub, tbls),
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        entity_key="customer_id",
        raise_on_fail=True,
    )
    assert result.passed is True
    assert result.planted_rows > 0
    assert result.changed_columns == []


def test_leakage_canary_passes_for_sql_agent_composed_recipe(ecommerce_fixture):
    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))
    snippet = (
        "SELECT e.row_id, coalesce(count(o.order_id), 0) AS orders_60d "
        "FROM examples e LEFT JOIN orders o "
        "  ON o.customer_id = e.customer_id "
        "  AND o.order_time >= e.seed_time - INTERVAL 60 DAYS "
        "GROUP BY e.row_id"
    )
    sql = compose(
        [snippet],
        [(0, "orders_60d", "number")],
        key_columns=["customer_id"],
        cutoff_column="cutoff",
        tables=list(ecommerce_fixture["tables"]),
        time_columns=ecommerce_fixture["time_columns"],
    )
    result = verify_no_future_leakage(
        lambda sub, tbls: build_recipe(sql, sub, tbls),
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        entity_key="customer_id",
        raise_on_fail=True,
    )
    assert result.passed is True


def test_leakage_canary_catches_exact_cutoff_and_future_leak(ecommerce_fixture):
    """A builder using `<= cutoff` (leaking events at exact cutoff) MUST fail the canary."""
    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))

    def leaky_at_cutoff(sub: pd.DataFrame, tbls: dict[str, pd.DataFrame]) -> pd.DataFrame:
        orders = tbls["orders"]
        vals = []
        for row in sub.itertuples(index=False):
            # BUG: <= instead of < leaks exact-cutoff events!
            m = orders[(orders["customer_id"] == row.customer_id) & (orders["order_time"] <= row.cutoff)]
            vals.append(float(m["qty"].sum()))
        return pd.DataFrame({"row_id": sub["row_id"].to_numpy(), "leaky_qty": vals})

    res = verify_no_future_leakage(
        leaky_at_cutoff,
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        entity_key="customer_id",
        raise_on_fail=False,
    )
    assert res.passed is False
    assert "leaky_qty" in res.changed_columns

    with pytest.raises(LeakageError):
        verify_no_future_leakage(
            leaky_at_cutoff,
            ex,
            ecommerce_fixture["tables"],
            cutoff_column="cutoff",
            time_columns=ecommerce_fixture["time_columns"],
            entity_key="customer_id",
            raise_on_fail=True,
        )
