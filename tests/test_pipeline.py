# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""End-to-end tests for DataScientist (and TabularAgent alias) across predictors and modes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge

from toqan_ds import (
    DataScientist,
    LightGBMPredictor,
    MockLLMClient,
    RelationalDataScientist,
    SklearnPredictor,
    TabularAgent,
)


def test_data_scientist_aliases():
    assert TabularAgent is DataScientist
    assert RelationalDataScientist is DataScientist


def test_data_scientist_dfs_only_binary_and_regression(ecommerce_fixture):
    ex = ecommerce_fixture["examples"]
    train_df = ex[ex["cutoff"] < pd.Timestamp("2025-04-30")].reset_index(drop=True)
    val_df = ex[ex["cutoff"] == pd.Timestamp("2025-04-30")].reset_index(drop=True)
    test_df = ex[ex["cutoff"] == pd.Timestamp("2025-06-01")].reset_index(drop=True)

    # 1. Binary classification with LightGBM (zero API keys)
    ds_clf = DataScientist(
        task_kind="binary",
        predictor=LightGBMPredictor(n_estimators=50, seed=0),
        verify_leakage=True,
        seed=0,
    )
    ds_clf.fit(
        train_df.drop(columns=["future_spend"]),
        ecommerce_fixture["tables"],
        target_column="churn",
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        val_examples=val_df.drop(columns=["future_spend"]),
    )
    probs = ds_clf.predict(test_df.drop(columns=["churn", "future_spend"]), ecommerce_fixture["tables"])
    assert probs.shape == (len(test_df),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert ds_clf.report_ is not None
    assert ds_clf.report_.mode == "dfs"
    assert ds_clf.report_.leakage_check is not None
    assert ds_clf.report_.leakage_check.passed is True

    # 2. Regression with arbitrary sklearn estimator (Ridge via HistGB / SklearnPredictor)
    ds_reg = DataScientist(
        task_kind="regression",
        predictor=SklearnPredictor(seed=0),
        verify_leakage=True,
        seed=0,
    )
    ds_reg.fit(
        train_df.drop(columns=["churn"]),
        ecommerce_fixture["tables"],
        target_column="future_spend",
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
    )
    preds = ds_reg.predict(test_df.drop(columns=["churn", "future_spend"]), ecommerce_fixture["tables"])
    assert preds.shape == (len(test_df),)
    assert np.all(np.isfinite(preds))

    # 3. Direct sklearn estimator auto-wrapping (RandomForestClassifier)
    rf = RandomForestClassifier(n_estimators=10, random_state=0)
    # Note: RF doesn't handle NaNs in older sklearn; ensure SklearnPredictor wraps cleanly
    assert isinstance(DataScientist(predictor=Ridge()).predictor, SklearnPredictor)
    assert isinstance(DataScientist(predictor=rf).predictor, SklearnPredictor)


def test_data_scientist_with_mock_sql_agent(ecommerce_fixture):
    ex = ecommerce_fixture["examples"]
    train_df = ex[ex["cutoff"] < pd.Timestamp("2025-06-01")].drop(columns=["future_spend"]).reset_index(drop=True)
    test_df = ex[ex["cutoff"] == pd.Timestamp("2025-06-01")].drop(columns=["churn", "future_spend"]).reset_index(drop=True)

    snippet = (
        "SELECT e.row_id, coalesce(count(o.order_id), 0) AS orders_120d "
        "FROM examples e LEFT JOIN orders o "
        "  ON o.customer_id = e.customer_id AND o.order_time >= e.seed_time - INTERVAL 120 DAYS "
        "GROUP BY e.row_id"
    )
    mock = MockLLMClient([
        {"tool": "validate_and_preview_sql", "arguments": {"sql": snippet}},
        {"tool": "commit_feature", "arguments": {"name": "o120", "sql": snippet, "column_type": "number"}},
        {"tool": "finish", "arguments": {"summary": "done"}},
    ])

    ds = DataScientist(
        task_kind="binary",
        llm=mock,
        predictor=LightGBMPredictor(n_estimators=40, seed=0),
        verify_leakage=True,
        max_turns=6,
        seed=0,
    )
    ds.fit(
        train_df,
        ecommerce_fixture["tables"],
        target_column="churn",
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
    )
    X_test = ds.transform(test_df, ecommerce_fixture["tables"])
    assert "agent__orders_120d" in X_test.columns
    preds = ds.predict(test_df, ecommerce_fixture["tables"])
    assert preds.shape == (len(test_df),)
    assert ds.report_ is not None
    assert ds.report_.mode == "dfs+sql_agent"
    assert ds.report_.n_agent_features == 1
