# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Zero-API-key end-to-end quickstart on a synthetic 3-table e-commerce schema.

Demonstrates:
1. Raw relational tables (``customers``, ``products``, ``orders``) with point-in-time cutoffs.
2. Hardened zero-LLM DuckDB DFS (``$0``, adaptive windows + lifetime cadence + depth-2 product spend).
3. Automated temporal leakage canary (injecting extreme synthetic events at ``cutoff`` and ``cutoff + 1s``).
4. Fitting & evaluating a downstream tabular predictor (LightGBM or scikit-learn fallback).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from toqan_ds import DataScientist


def make_synthetic_ecommerce(n_customers: int = 300, seed: int = 7):
    rng = np.random.default_rng(seed)

    customers = pd.DataFrame({
        "customer_id": np.arange(1, n_customers + 1),
        "age": rng.integers(18, 70, size=n_customers),
        "tier": rng.choice(["bronze", "silver", "gold"], size=n_customers, p=[0.5, 0.35, 0.15]),
    })

    products = pd.DataFrame({
        "product_id": np.arange(1, 51),
        "price": np.round(rng.uniform(5.0, 200.0, size=50), 2),
        "department": rng.choice(["apparel", "home", "electronics", "books"], size=50),
    })

    # Generate 2 years of timestamped orders with realistic customer engagement dynamics
    base_ts = pd.Timestamp("2024-01-01")
    order_rows = []
    oid = 1
    base_propensity = rng.normal(0.0, 1.4, size=n_customers)
    state = base_propensity.copy()
    for month_idx in range(24):
        state = 0.8 * state + 0.2 * base_propensity + rng.normal(0.0, 0.5, size=n_customers)
        rate = np.exp(np.clip(state - 0.5, -3.5, 2.0))
        for c_idx in range(n_customers):
            n_ev = int(rng.poisson(rate[c_idx]))
            for _ in range(n_ev):
                day_off = month_idx * 30 + int(rng.integers(0, 30))
                order_rows.append((
                    oid,
                    c_idx + 1,
                    int(rng.integers(1, 51)),
                    base_ts + pd.Timedelta(days=day_off),
                    int(rng.integers(1, 5)),
                    int(rng.choice([0, 1], p=[0.75, 0.25])),
                ))
                oid += 1
    orders = pd.DataFrame(
        order_rows,
        columns=["order_id", "customer_id", "product_id", "order_time", "quantity", "is_promo"],
    )

    # Build churn labels across 3 cutoffs: churn = 1 if customer places 0 orders in next 30 days
    rows = []
    cutoffs = [pd.Timestamp("2025-07-01"), pd.Timestamp("2025-09-01"), pd.Timestamp("2025-11-01")]
    for cutoff in cutoffs:
        future_buyers = set(
            orders[(orders["order_time"] >= cutoff) & (orders["order_time"] < cutoff + pd.Timedelta(days=30))]["customer_id"]
        )
        for cid in customers["customer_id"]:
            rows.append({
                "customer_id": int(cid),
                "cutoff": cutoff,
                "churn": 0 if cid in future_buyers else 1,
            })
    examples = pd.DataFrame(rows)
    train_df = examples[examples["cutoff"] < pd.Timestamp("2025-11-01")].reset_index(drop=True)
    test_df = examples[examples["cutoff"] == pd.Timestamp("2025-11-01")].reset_index(drop=True)
    return train_df, test_df, {"customers": customers, "products": products, "orders": orders}


def main() -> None:
    train_df, test_df, tables = make_synthetic_ecommerce()

    ds = DataScientist(
        task_kind="binary",
        verify_leakage=True,  # Runs automated future-event leakage canary at cutoff and cutoff + 1s
        seed=42,
    )
    ds.fit(
        train_df,
        tables,
        target_column="churn",
        cutoff_column="cutoff",
        time_columns={"orders": "order_time"},
        key_columns=["customer_id"],
    )

    probs = ds.predict(test_df, tables)
    auc = roc_auc_score(test_df["churn"], probs)

    report = ds.report_
    assert report is not None
    print(f"Mode:                  {report.mode} (zero API keys)")
    print(f"DFS features built:    {report.n_dfs_features}")
    print(f"Leakage canary passed: {report.leakage_check.passed if report.leakage_check else 'n/a'}")
    print(f"Test AUROC:            {auc:.4f}")


if __name__ == "__main__":
    main()
