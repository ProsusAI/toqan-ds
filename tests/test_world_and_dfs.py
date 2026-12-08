# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Tests for hardened schema inference (world.py) and single-pass DuckDB DFS (dfs.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from toqan_ds.dfs import apply_dfs_plan, build_dfs_features
from toqan_ds.world import infer_snapshot_spec


def test_cross_table_pk_inference_before_col0_fallback():
    """PK `sku` at col 1 (not col 0, not ending in `_id`) must be detected via cross-table sharing."""
    items = pd.DataFrame({
        "display_code": ["D1", "D2", "D3"],  # col 0 is unique, NOT referenced elsewhere
        "sku": ["SKU_A", "SKU_B", "SKU_C"],  # col 1 is unique AND referenced in sales
        "price": [10.0, 20.0, 30.0],
    })
    sales = pd.DataFrame({
        "sale_id": [1, 2, 3, 4],
        "sku": ["SKU_A", "SKU_A", "SKU_B", "SKU_C"],
        "customer_id": [100, 100, 101, 101],
        "ts": pd.to_datetime(["2024-01-01", "2024-01-05", "2024-01-06", "2024-01-10"]),
    })
    spec = infer_snapshot_spec(
        {"items": items, "sales": sales},
        time_columns={"sales": "ts"},
        key_columns=["customer_id"],
    )
    assert spec.tables["items"].key == "sku"
    assert spec.tables["sales"].links.get("sku") == "items"


def test_nested_list_and_struct_columns_handled_safely(ecommerce_fixture):
    """Numpy-array list columns (like nested product.category) never crash profiling or DuckDB."""
    # Make products the entity table to verify lookup list extraction directly
    tables = dict(ecommerce_fixture["tables"])
    products = tables["products"]
    ex = pd.DataFrame({
        "row_id": np.arange(len(products)),
        "product_id": products["product_id"].to_numpy(),
        "cutoff": pd.Timestamp("2025-05-01"),
    })
    res = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns={"orders": "order_time"},
        key_columns=["product_id"],
        train_count=len(ex),
    )
    cols = set(res.features.columns)
    assert "products__len_category" in cols
    assert "products__first_category" in cols
    # Product 0 has ["Books", "Fiction"] -> len 2, first "Books"
    assert res.features.loc[0, "products__len_category"] == 2.0
    assert res.features.loc[0, "products__first_category"] == "Books"


def test_adaptive_windows_lifetime_cadence_velocity_and_depth2(ecommerce_fixture):
    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))
    train_count = int((ex["cutoff"] < pd.Timestamp("2025-06-01")).sum())

    res = build_dfs_features(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
        preset="v2",
    )
    cols = set(res.features.columns)

    # Span > 730 days -> adaptive windows include 365 and 730
    assert res.plan["windows"] == [7, 28, 90, 365, 730]

    # Lifetime, recency, cadence, velocity & last-value primitives
    expected_primitives = [
        "orders__life_count",
        "orders__days_since_last",
        "orders__days_since_first",
        "orders__active_span_days",
        "orders__mean_gap_days",
        "orders__recency_to_gap_ratio",
        "orders__vel_ratio_28d",
        "orders__last_qty",
        "orders__last_channel",
        "orders__mode_channel_life",
        "orders__diversity_channel_life",
        # Depth-2 parent numeric sum/mean/min/max/last + windowed sum (critical for LTV!)
        "orders__products__sum_price_life",
        "orders__products__mean_price_life",
        "orders__products__last_price",
        "orders__products__sum_price_365d",
        "orders__products__sum_price_90d",
        "orders__products__max_rows_90d",
    ]
    for feat in expected_primitives:
        assert feat in cols, f"Expected hardened DFS feature {feat!r} in {sorted(cols)}"
    assert "orders__products__mean_rows_90d" in (cols | set(res.dropped))

    # Plan replay reproduces identical features on test slice
    test_ex = ex.iloc[train_count:].reset_index(drop=True)
    replayed = apply_dfs_plan(res.plan, test_ex, ecommerce_fixture["tables"])
    orig_test = res.features.iloc[train_count:].reset_index(drop=True)
    assert list(replayed.columns) == list(orig_test.columns)
    for col in orig_test.columns[1:]:
        if pd.api.types.is_numeric_dtype(orig_test[col]):
            assert np.allclose(
                replayed[col].to_numpy(dtype=float),
                orig_test[col].to_numpy(dtype=float),
                rtol=1e-9,
                atol=1e-9,
                equal_nan=True,
            )


def test_lifetime_days_since_last_never_null_for_old_events_and_zero_vs_null_sum():
    """Events > 90d old still yield finite days_since_last; all-NULL values keep NULL sum while 0 events yield 0.0."""
    orders = pd.DataFrame({
        "order_id": [1, 2, 3],
        "customer_id": [1, 2, 2],
        "order_time": pd.to_datetime(["2024-01-01", "2024-12-20", "2024-12-25"]),
        "amount": [50.0, np.nan, np.nan],  # cust 1 has old valid order; cust 2 has recent NULL-amount orders
    })
    examples = pd.DataFrame({
        "row_id": [0, 1, 2],
        "customer_id": [1, 2, 3],  # cust 3 has zero orders
        "cutoff": pd.Timestamp("2025-01-01"),
    })
    res = build_dfs_features(
        examples,
        {"orders": orders},
        cutoff_column="cutoff",
        time_columns={"orders": "order_time"},
        key_columns=["customer_id"],
        train_count=3,
    )
    f = res.features.set_index("row_id")
    # Customer 1 last ordered 366 days ago — must NOT be NULL!
    assert abs(f.loc[0, "orders__days_since_last"] - 366.0) < 1e-6
    assert f.loc[0, "orders__life_count"] == 1
    assert f.loc[0, "orders__sum_amount_life"] == 50.0
    # Customer 2 has 2 events with NULL amounts -> sum stays NaN (unknown), NOT 0.0
    assert f.loc[1, "orders__life_count"] == 2
    assert pd.isna(f.loc[1, "orders__sum_amount_life"])
    # Customer 3 has 0 events -> sum is 0.0
    assert f.loc[2, "orders__life_count"] == 0
    assert f.loc[2, "orders__sum_amount_life"] == 0.0


def test_more_than_64_cutoffs_keeps_depth2_stats_via_chunking():
    """Depth-2 popularity stats must remain enabled via bounded cutoff chunking when > 64 cutoffs exist."""
    rng = np.random.default_rng(7)
    products = pd.DataFrame({"product_id": [1, 2, 3], "price": [10.0, 20.0, 30.0]})
    base = pd.Timestamp("2024-01-01")
    orders = pd.DataFrame({
        "order_id": np.arange(1, 301),
        "customer_id": rng.integers(1, 11, size=300),
        "product_id": rng.integers(1, 4, size=300),
        "order_time": [base + pd.Timedelta(days=int(d)) for d in rng.integers(0, 120, size=300)],
        "qty": rng.uniform(1.0, 5.0, size=300),
    })
    # 70 distinct cutoffs (> 64!)
    ex = pd.DataFrame({
        "row_id": np.arange(70),
        "customer_id": [(i % 10) + 1 for i in range(70)],
        "cutoff": [pd.Timestamp("2024-05-01") + pd.Timedelta(days=i) for i in range(70)],
    })
    res = build_dfs_features(
        ex,
        {"products": products, "orders": orders},
        cutoff_column="cutoff",
        time_columns={"orders": "order_time"},
        key_columns=["customer_id"],
        train_count=70,
        preset="v2",
    )
    assert res.plan["include_depth2_stats"] is True
    # Depth-2 popularity stats are computed even with >64 cutoffs (either rows or entities survives corr dedup)
    d2_pop_cols = [
        c for c in res.features.columns
        if c.startswith("orders__products__") and ("_rows_" in c or "_entities_" in c)
    ]
    assert len(d2_pop_cols) >= 1
    assert any(c.startswith("orders__products__sum_price_") for c in res.features.columns)
    assert "orders__products__sum_price_life" in (set(res.features.columns) | set(res.dropped))


def test_priority_tiered_max_features_pruning(ecommerce_fixture):
    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))
    res = build_dfs_features(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=len(ex),
        max_features=12,
        preset="v2",
    )
    kept = list(res.features.columns[1:])
    assert len(kept) == 12
    # Tier-3 secondary stats (std_, min_, max_, mode_) should be pruned before Tier-1 primitives
    assert not any("__std_" in c or "__mode_" in c for c in kept)
    assert "orders__days_since_last" in kept or "orders__life_count" in kept
