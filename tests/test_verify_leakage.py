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


def _qty_before(op):
    """Sum of ``qty`` per example over orders whose UTC time is ``op`` the cutoff."""

    def build(sub: pd.DataFrame, tbls: dict[str, pd.DataFrame]) -> pd.DataFrame:
        times = pd.to_datetime(tbls["orders"]["order_time"], utc=True).dt.tz_localize(None)
        joined = sub.merge(tbls["orders"].assign(order_time=times), on="customer_id")
        visible = joined[op(joined["order_time"], joined["cutoff"])]
        qty = sub["row_id"].map(visible.groupby("row_id")["qty"].sum()).fillna(0.0)
        return pd.DataFrame({"row_id": sub["row_id"].to_numpy(), "qty": qty.to_numpy()})

    return build


@pytest.mark.parametrize("tz", ["UTC", "Europe/Amsterdam", "Asia/Kolkata", "America/New_York"])
def test_leakage_canary_plants_rows_at_the_utc_cutoff_for_any_time_zone(tz):
    ex = pd.DataFrame({"row_id": [0, 1], "customer_id": [1, 2], "cutoff": pd.Timestamp("2025-03-01")})
    times = pd.to_datetime(["2025-02-01 12:00", "2025-02-02 12:00"]).tz_localize("UTC").tz_convert(tz)
    orders = pd.DataFrame({"order_id": [1, 2], "customer_id": [1, 2], "order_time": times, "qty": [1.0, 2.0]})
    kwargs = dict(cutoff_column="cutoff", time_columns={"orders": "order_time"}, entity_key="customer_id")

    assert verify_no_future_leakage(_qty_before(pd.Series.lt), ex, {"orders": orders}, **kwargs).passed
    assert not verify_no_future_leakage(_qty_before(pd.Series.le), ex, {"orders": orders}, **kwargs).passed
    aware = [pd.Timestamp("2025-03-01", tz="UTC").tz_convert(tz)]
    assert not verify_no_future_leakage(
        _qty_before(pd.Series.le), ex, {"orders": orders}, cutoffs=aware, **kwargs
    ).passed


def test_blocking_gates_exclude_noisy_model_gates():
    from toqan_ds.sql_agent import gates as G
    from toqan_ds.verify import BLOCKING_GATES
    from toqan_ds.world import TaskSpec

    assert BLOCKING_GATES == ("future-rows", "determinism", "single-feature", "list-metadata")
    assert not hasattr(G, "gate_shuffled_label")
    assert not hasattr(G, "gate_shifted_window")
    assert not hasattr(G, "SHIFTED_TOLERANCE")

    rng = np.random.default_rng(0)
    tr = pd.DataFrame({
        "label": np.array([0, 1] * 50, dtype=float),
        "clean_feat": rng.normal(size=100),
        "leaky_feat": np.array([0, 1] * 50, dtype=float),
    })
    assert G.gate_single_feature(tr, ["clean_feat"], "binary")["status"] == "pass"
    res_fail = G.gate_single_feature(tr, ["clean_feat", "leaky_feat"], "binary")
    assert res_fail["status"] == "fail"
    assert res_fail["flagged"] == ["leaky_feat"]

    spec = TaskSpec(
        task="t",
        kind="binary",
        metric="auroc",
        entity="u",
        entity_key="u",
        cutoffs={"train": [], "validation": [], "test": []},
    )
    assert G.gate_list_metadata(spec)["status"] == "skip"


def test_run_agent_gates_accepts_deprecated_shuffled_tol_and_dfs_kwargs():
    from toqan_ds.verify import run_agent_gates
    from toqan_ds.world import Snapshot, SnapshotSpec, TaskSpec

    rng = np.random.default_rng(7)
    n = 60
    snap = Snapshot(SnapshotSpec(tables={}), {})
    spec = TaskSpec(
        task="t",
        kind="binary",
        metric="auroc",
        entity="u",
        entity_key="u",
        cutoffs={"train": [], "validation": [], "test": []},
    )
    examples = pd.DataFrame({
        "row_id": np.arange(n),
        "split": ["train"] * n,
        "cutoff": pd.to_datetime(["2025-01-01"] * n),
        "seed_time": pd.to_datetime(["2025-01-01"] * n),
        "u": np.arange(n),
        "label": np.array([0.0, 1.0] * (n // 2)),
    })
    features = pd.DataFrame({"row_id": np.arange(n), "f1": rng.normal(size=n)})

    report = run_agent_gates(
        lambda: snap,
        spec,
        examples,
        snippets=[],
        kept=["f1"],
        features=features,
        dfs_frame=features,
        dfs_columns=["f1"],
        dropped_dfs_columns=["old_col"],
        shuffled_tol=0.05,
    )
    by_gate = {entry["gate"]: entry for entry in report}
    assert set(by_gate) == {"future-rows", "determinism", "single-feature", "list-metadata"}
    assert by_gate["single-feature"]["status"] == "pass"
    assert all(entry["status"] != "fail" for entry in report)
