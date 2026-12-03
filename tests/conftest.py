# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Shared synthetic relational fixtures for unit and integration tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ecommerce_fixture():
    """3-table synthetic e-commerce relational dataset spanning ~2.5 years with list columns."""
    rng = np.random.default_rng(123)
    n_cust = 120
    n_prod = 25

    customers = pd.DataFrame({
        "customer_id": np.arange(1, n_cust + 1),
        "age": rng.integers(20, 65, size=n_cust),
        "segment": rng.choice(["vip", "regular", "new"], size=n_cust),
    })

    categories = [
        np.array(["Books", "Fiction"]),
        np.array(["Electronics", "Audio", "Headphones"]),
        np.array(["Home"]),
        None,
    ]
    products = pd.DataFrame({
        "product_id": np.arange(1, n_prod + 1),
        "price": np.round(rng.uniform(10.0, 250.0, size=n_prod), 2),
        "brand": rng.choice(["acme", "globex", "initech"], size=n_prod),
        "category": [categories[i % len(categories)] for i in range(n_prod)],
    })

    # Orders spanning 900 days (2023-01-01 to 2025-06-19) with realistic drifting customer activity
    # (AR(1) propensity over time so next-window churn is strictly more predictable than window-after-next)
    base = pd.Timestamp("2023-01-01")
    order_rows = []
    oid = 1
    state = rng.normal(0.0, 1.0, size=n_cust)
    for month_idx in range(30):  # 30 months (~900 days)
        state = 0.65 * state + rng.normal(0.0, 0.75, size=n_cust)
        probs = 1.0 / (1.0 + np.exp(-(state - 0.1)))
        for c_idx in range(n_cust):
            n_ev = int(rng.poisson(1.4 * probs[c_idx]))
            for _ in range(n_ev):
                day_offset = month_idx * 30 + int(rng.integers(0, 30))
                order_rows.append((
                    oid,
                    c_idx + 1,
                    int(rng.integers(1, n_prod + 1)),
                    base + pd.Timedelta(days=day_offset),
                    float(rng.integers(1, 5)),
                    int(rng.choice([0, 1])),
                    str(rng.choice(["web", "ios", "android"])),
                ))
                oid += 1
    orders = pd.DataFrame(
        order_rows,
        columns=["order_id", "customer_id", "product_id", "order_time", "qty", "is_express", "channel"],
    )

    cutoffs = [
        pd.Timestamp("2025-02-01"),
        pd.Timestamp("2025-03-15"),
        pd.Timestamp("2025-04-30"),
        pd.Timestamp("2025-06-01"),
    ]
    rows = []
    for c in cutoffs:
        win = orders[(orders["order_time"] >= c) & (orders["order_time"] < c + pd.Timedelta(days=30))]
        buyers = set(win["customer_id"].tolist())
        spend_map = win.merge(products[["product_id", "price"]], on="product_id", how="left")
        spend_by_c = (spend_map["qty"] * spend_map["price"]).groupby(spend_map["customer_id"]).sum().to_dict()
        for cid in customers["customer_id"]:
            rows.append({
                "customer_id": int(cid),
                "cutoff": c,
                "churn": 0 if cid in buyers else 1,
                "future_spend": float(spend_by_c.get(cid, 0.0)),
            })
    examples = pd.DataFrame(rows)
    return {
        "examples": examples,
        "tables": {"customers": customers, "products": products, "orders": orders},
        "time_columns": {"orders": "order_time"},
        "key_columns": ["customer_id"],
        "cutoff_column": "cutoff",
    }
