# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""End-to-end tests for the point-in-time sandbox Autonomous Relational Data Scientist with deterministic MockLLMClient."""

from __future__ import annotations

import numpy as np

from toqan_ds.sql_agent.llm import MockLLMClient
from toqan_ds.sql_agent.runner import run_sql_feature_agent


def test_sql_agent_full_loop_commit_prune_and_gates(ecommerce_fixture):
    ex_full = ecommerce_fixture["examples"].copy()
    train_mask = ex_full["cutoff"] < pd.Timestamp("2025-06-01")
    train_df = ex_full[train_mask].reset_index(drop=True)
    test_df = ex_full[~train_mask].reset_index(drop=True)
    stacked = pd.concat([train_df, test_df], ignore_index=True)
    labels = train_df["churn"]
    ex_no_target = stacked.drop(columns=["churn", "future_spend"]).copy()
    ex_no_target.insert(0, "row_id", np.arange(len(ex_no_target)))

    # Complementary multi-hop SQL feature: ratio of high-price (>100) orders in last 180d
    sql_snippet = """
    SELECT
        e.row_id,
        coalesce(sum(CASE WHEN p.price >= 100.0 THEN o.qty ELSE 0.0 END), 0.0) AS premium_qty_180d
    FROM examples e
    LEFT JOIN orders o
      ON o.customer_id = e.customer_id
      AND o.order_time >= e.seed_time - INTERVAL 180 DAYS
    LEFT JOIN products p ON p.product_id = o.product_id
    GROUP BY e.row_id
    """

    mock_llm = MockLLMClient([
        {"tool": "inspect_schema", "arguments": {}},
        {"tool": "inspect_existing_features", "arguments": {"limit": 20}},
        # Attempt a hostile SQL query to prove sandbox refusal doesn't crash the loop
        {"tool": "validate_and_preview_sql", "arguments": {"sql": "SELECT row_id, now() AS bad FROM examples"}},
        {"tool": "validate_and_preview_sql", "arguments": {"sql": sql_snippet, "name": "premium_qty"}},
        {"tool": "eval_inner_cv_delta", "arguments": {"sql": sql_snippet}},
        {
            "tool": "commit_feature",
            "arguments": {
                "name": "premium_qty",
                "sql": sql_snippet,
                "description": "Total quantity of premium (>=$100) products ordered in last 180 days",
                "column_type": "number",
            },
        },
        {"tool": "finish", "arguments": {"summary": "Committed premium_qty_180d after inner-CV check."}},
    ])

    res = run_sql_feature_agent(
        ex_no_target,
        ecommerce_fixture["tables"],
        labels,
        task_kind="binary",
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=len(train_df),
        llm=mock_llm,
        max_turns=10,
        run_gates=True,
        seed=0,
    )

    assert res.gates_passed is True
    assert "agent__premium_qty_180d" in res.features.columns
    assert res.recipe_checks["time_check"]["passed"] is True
    assert res.recipe_checks["stability"]["passed"] is True
    assert [g["gate"] for g in res.gate_report] == [
        "future-rows",
        "determinism",
        "single-feature",
        "list-metadata",
    ]
    assert any(g["gate"] == "future-rows" and g["status"] == "pass" for g in res.gate_report)
    assert any(g["gate"] == "determinism" and g["status"] == "pass" for g in res.gate_report)
    assert any(g["gate"] == "single-feature" and g["status"] == "pass" for g in res.gate_report)
    assert any(g["gate"] == "list-metadata" and g["status"] == "skip" for g in res.gate_report)

    combined = res.combined_features()
    assert "agent__premium_qty_180d" in combined.columns
    assert len(combined) == len(ex_no_target)


import pandas as pd  # noqa: E402
