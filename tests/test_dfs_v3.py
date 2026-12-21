# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""TDD test suite for DFS v3 ($0 schema-driven DuckDB engine).

Covers:
1. Strict 1-hop & 2-hop future-event leakage canary (cutoff + 0s, +1s, +1d -> max_abs_diff == 0.0).
2. Exact v2 backwards compatibility (and v1 preset smoke test).
3. Schema-agnostic generality across 3 distinct synthetic topologies:
   - 3-table bipartite commerce (with HTML-dirty cohorts & high-cardinality ID guard)
   - 4-table sports/events multi-hop (with camelCase IDs, lookup date age, secondary 2-hop timed table)
   - Minimal 2-table sparse schema with nulls, cold-start entities, and tied timestamps
4. API-safe compact budget (<= 80 cols), float32 numeric dtypes, and < 3s speed on 10K rows.
5. Static anti-overfitting zero-hardcoding check across all `src/toqan_ds/dfs*.py`.
"""

from __future__ import annotations

import datetime
import decimal
import re
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from toqan_ds.dfs import (
    RobustFMPreprocessor,
    apply_dfs_plan,
    build_dfs_features,
    fit_transform_fm_safe,
    select_compact_features_supervised,
)
from toqan_ds.verify import verify_no_future_leakage


def _make_bipartite_commerce(n_users: int = 80, n_items: int = 40, n_orders: int = 1200, seed: int = 11):
    rng = np.random.default_rng(seed)
    tiers = ["Gold &amp; VIP", "gold & vip", "  <b>Standard</b> ", "Basic", "Plus"]
    users = pd.DataFrame({
        "user_id": np.arange(1, n_users + 1, dtype=np.int64),
        "segment": [tiers[i % len(tiers)] for i in range(n_users)],
        "account_tag": [f"ACC_{i:06d}" for i in range(n_users)],  # 100% unique ID — must NOT become cohort
        "signup_date": pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 365, size=n_users), unit="D"),
    })
    items = pd.DataFrame({
        "item_id": np.arange(1, n_items + 1, dtype=np.int64),
        "unit_price": np.round(rng.uniform(5.0, 200.0, size=n_items), 2),
        "dept": rng.choice(["Home", "Tech", "Books", "Sport"], size=n_items),
    })
    base = pd.Timestamp("2022-01-01")
    orders = pd.DataFrame({
        "order_id": np.arange(1, n_orders + 1, dtype=np.int64),
        "user_id": rng.integers(1, n_users + 1, size=n_orders, dtype=np.int64),
        "item_id": rng.integers(1, n_items + 1, size=n_orders, dtype=np.int64),
        "order_ts": [base + pd.Timedelta(hours=int(h)) for h in rng.integers(0, 24 * 900, size=n_orders)],
        "spend": np.round(rng.uniform(10.0, 300.0, size=n_orders), 2),
        "is_promo": rng.integers(0, 2, size=n_orders),
    })
    cutoffs = pd.to_datetime(["2024-02-01", "2024-04-05", "2024-06-10", "2024-08-15"])
    rows = []
    rid = 0
    for c in cutoffs:
        for uid in range(1, n_users + 1):
            rows.append({"row_id": rid, "user_id": uid, "cutoff": c})
            rid += 1
    examples = pd.DataFrame(rows)
    tables = {"users": users, "items": items, "orders": orders}
    return examples, tables, {"orders": "order_ts"}, ["user_id"]


def _make_sports_multihop(seed: int = 23):
    rng = np.random.default_rng(seed)
    n_part = 50
    n_venues = 12
    n_events = 60

    participants = pd.DataFrame({
        "participantId": np.arange(1, n_part + 1, dtype=np.int64),
        "region": rng.choice(["North", "South", "East", "West"], size=n_part),
        "birth_date": pd.to_datetime("1990-01-01") + pd.to_timedelta(rng.integers(0, 3650, size=n_part), unit="D"),
    })
    venues = pd.DataFrame({
        "venueId": np.arange(1, n_venues + 1, dtype=np.int64),
        "elevation": np.round(rng.uniform(10.0, 2000.0, size=n_venues), 1),
        "surface": rng.choice(["clay", "grass", "hard"], size=n_venues),
    })
    ev_dates = [pd.Timestamp("2022-01-15") + pd.Timedelta(days=15 * i) for i in range(n_events)]
    events = pd.DataFrame({
        "eventId": np.arange(1, n_events + 1, dtype=np.int64),
        "venueId": rng.integers(1, n_venues + 1, size=n_events, dtype=np.int64),
        "event_date": ev_dates,
        "difficulty": np.round(rng.uniform(1.0, 10.0, size=n_events), 2),
    })
    part_rows = []
    pid = 1
    for eid, edate, vid in zip(events["eventId"], events["event_date"], events["venueId"]):
        chosen = rng.choice(np.arange(1, n_part + 1), size=15, replace=False)
        for rank_idx, p in enumerate(chosen, start=1):
            part_rows.append({
                "entryId": pid,
                "participantId": int(p),
                "eventId": int(eid),
                "venueId": int(vid),
                "event_date": edate,
                "score": float(max(0.0, 25.0 - rank_idx * 1.5 + rng.normal(0, 1.0))),
                "finish_rank": float(rank_idx),
            })
            pid += 1
    participations = pd.DataFrame(part_rows)

    # Secondary timed table linked ONLY to venues (2-hop A <- participations -> venues <- venue_metrics)
    vm_rows = []
    vmid = 1
    for vid in range(1, n_venues + 1):
        for m in range(24):
            vm_rows.append({
                "metricId": vmid,
                "venueId": vid,
                "recorded_at": pd.Timestamp("2022-01-01") + pd.Timedelta(days=35 * m),
                "venue_rating": float(np.round(rng.uniform(50.0, 100.0), 2)),
            })
            vmid += 1
    venue_metrics = pd.DataFrame(vm_rows)

    cutoffs = pd.to_datetime(["2023-07-01", "2023-10-01", "2024-01-01", "2024-04-01"])
    ex_rows = []
    rid = 0
    for c in cutoffs:
        for p in range(1, n_part + 1):
            ex_rows.append({"row_id": rid, "participantId": p, "cutoff": c})
            rid += 1
    examples = pd.DataFrame(ex_rows)
    tables = {
        "participants": participants,
        "venues": venues,
        "events": events,
        "participations": participations,
        "venue_metrics": venue_metrics,
    }
    time_cols = {
        "events": "event_date",
        "participations": "event_date",
        "venue_metrics": "recorded_at",
    }
    return examples, tables, time_cols, ["participantId"]


def test_dfs_v3_strict_2hop_future_event_leakage_canary():
    """Planted future events at cutoff +0s, +1s, +1d (1-hop & 2-hop) must cause max_abs_diff == 0.0."""
    examples, tables, time_cols, key_cols = _make_sports_multihop(seed=7)
    train_count = int((examples["cutoff"] < pd.Timestamp("2024-01-01")).sum())

    res = build_dfs_features(
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        key_columns=key_cols,
        train_count=train_count,
        preset="v3",
    )
    assert res.plan["version"] == "toqan-dfs-v3"
    assert len(res.features.columns) > 20

    # Standard verify_no_future_leakage canary across cutoffs
    canary = verify_no_future_leakage(
        lambda sub, tbls: apply_dfs_plan(res.plan, sub, tbls),
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        entity_key="participantId",
        raise_on_fail=True,
    )
    assert canary.passed is True
    assert canary.changed_columns == []

    # Explicit 1-hop AND 2-hop poisoning at cutoff + 0s, cutoff + 1s, cutoff + 1d
    target_cutoff = pd.Timestamp("2024-01-01")
    sub = examples[examples["cutoff"] == target_cutoff].reset_index(drop=True)
    base_feats = apply_dfs_plan(res.plan, sub, tables)

    poisoned = {k: v.copy() for k, v in tables.items()}
    offsets = [pd.Timedelta(seconds=0), pd.Timedelta(seconds=1), pd.Timedelta(days=1)]

    # Poison 1-hop event table `participations`
    extra_part = []
    next_eid = int(poisoned["participations"]["entryId"].max()) + 1
    for off in offsets:
        for pid in sub["participantId"].unique()[:20]:
            extra_part.append({
                "entryId": next_eid,
                "participantId": int(pid),
                "eventId": 1,
                "venueId": 1,
                "event_date": target_cutoff + off,
                "score": 999999.0,
                "finish_rank": 999999.0,
            })
            next_eid += 1
    poisoned["participations"] = pd.concat(
        [poisoned["participations"], pd.DataFrame(extra_part)], ignore_index=True
    )

    # Poison 2-hop secondary timed table `venue_metrics`
    extra_vm = []
    next_vmid = int(poisoned["venue_metrics"]["metricId"].max()) + 1
    for off in offsets:
        for vid in poisoned["venues"]["venueId"].unique():
            extra_vm.append({
                "metricId": next_vmid,
                "venueId": int(vid),
                "recorded_at": target_cutoff + off,
                "venue_rating": 999999.0,
            })
            next_vmid += 1
    poisoned["venue_metrics"] = pd.concat(
        [poisoned["venue_metrics"], pd.DataFrame(extra_vm)], ignore_index=True
    )

    # Poison timed parent table `events`
    extra_ev = []
    next_evid = int(poisoned["events"]["eventId"].max()) + 1
    for off in offsets:
        extra_ev.append({
            "eventId": next_evid,
            "venueId": 1,
            "event_date": target_cutoff + off,
            "difficulty": 999999.0,
        })
        next_evid += 1
    poisoned["events"] = pd.concat([poisoned["events"], pd.DataFrame(extra_ev)], ignore_index=True)

    after_feats = apply_dfs_plan(res.plan, sub, poisoned)
    assert list(after_feats.columns) == list(base_feats.columns)
    for col in base_feats.columns[1:]:
        s0 = base_feats[col]
        s1 = after_feats[col]
        if pd.api.types.is_numeric_dtype(s0):
            a0 = s0.to_numpy(dtype=np.float64)
            a1 = s1.to_numpy(dtype=np.float64)
            nan_mask = np.isnan(a0) & np.isnan(a1)
            assert np.array_equal(np.isnan(a0), np.isnan(a1)), f"NaN mask changed in {col}"
            if (~nan_mask).any():
                max_abs_diff = float(np.max(np.abs(a0[~nan_mask] - a1[~nan_mask])))
                assert max_abs_diff == 0.0, f"Leakage in {col}: max_abs_diff={max_abs_diff}"
        else:
            assert s0.astype("string").equals(s1.astype("string")), f"Categorical leakage in {col}"


def test_dfs_v3_default_and_legacy_v2_v1_presets(ecommerce_fixture):
    """Default build_dfs_features uses DFS v3+; legacy v2 and v1 presets remain bit-identical."""
    from toqan_ds.legacy import legacy_dfs

    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))
    train_count = int((ex["cutoff"] < pd.Timestamp("2025-06-01")).sum())

    res_default = build_dfs_features(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
    )
    res_v3 = build_dfs_features(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
        preset="v3",
    )
    assert res_default.plan["version"] == "toqan-dfs-v3"
    assert list(res_default.features.columns) == list(res_v3.features.columns)
    for col in res_default.features.columns[1:]:
        s0 = res_default.features[col]
        s1 = res_v3.features[col]
        if pd.api.types.is_numeric_dtype(s0):
            assert np.allclose(
                s0.to_numpy(dtype=float), s1.to_numpy(dtype=float), rtol=0.0, atol=0.0, equal_nan=True
            ), f"Mismatch in default v3 column {col}"
        else:
            assert s0.astype("string").equals(s1.astype("string"))

    res_v2 = build_dfs_features(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
        preset="v2",
    )
    res_legacy = legacy_dfs(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
    )
    assert res_v2.plan["version"] == "toqan-dfs-v2"
    assert list(res_v2.features.columns) == list(res_legacy.features.columns)
    for col in res_v2.features.columns[1:]:
        s0 = res_v2.features[col]
        s1 = res_legacy.features[col]
        if pd.api.types.is_numeric_dtype(s0):
            # DuckDB parallel SUM order is not deterministic: allow float64 rounding only
            assert np.allclose(
                s0.to_numpy(dtype=float), s1.to_numpy(dtype=float), rtol=1e-12, atol=0.0, equal_nan=True
            ), f"Mismatch in legacy v2 column {col}"
        else:
            assert s0.astype("string").equals(s1.astype("string"))

    res_v1 = build_dfs_features(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
        preset="v1",
    )
    assert res_v1.plan["version"] == "toqan-dfs-v1"
    assert res_v1.plan["windows"] == [7, 28, 90]
    assert len(res_v1.features.columns) > 5


def test_dfs_v3_generality_across_three_topologies():
    """DFS v3 must fire P1/P2/P3/P4 cleanly across 3 distinct schemas with deterministic finite outputs."""
    # Topology 1: 3-table bipartite commerce
    ex1, tbl1, tc1, kc1 = _make_bipartite_commerce()
    tr1 = int((ex1["cutoff"] < pd.Timestamp("2024-08-01")).sum())
    r1 = build_dfs_features(
        ex1, tbl1, cutoff_column="cutoff", time_columns=tc1, key_columns=kc1, train_count=tr1, preset="v3"
    )
    r1_repeat = build_dfs_features(
        ex1, tbl1, cutoff_column="cutoff", time_columns=tc1, key_columns=kc1, train_count=tr1, preset="v3"
    )
    cols1 = list(r1.features.columns[1:])
    assert cols1 == list(r1_repeat.features.columns[1:]), "Column ordering must be deterministic"
    all_c1 = set(cols1) | set(r1.dropped)

    # P1: decay, exact k-th recency, median_gap, entropy, Gamma-Poisson
    assert any("decay_cnt_t" in c for c in all_c1)
    assert any("days_since_last_2" in c for c in all_c1)
    assert any("median_gap_days" in c for c in all_c1)
    assert any("month_entropy" in c for c in all_c1)
    assert any("gp_rate_posterior" in c for c in all_c1)
    assert any("gp_survival_prob" in c for c in all_c1)
    # Macro normalization and causal peer standing use historical events, not the prediction batch.
    assert any("norm_life_count" in c or "norm_count_28d" in c for c in all_c1)
    assert any("causal_peer_rank_" in c for c in all_c1)
    assert not any("pct_rank_" in c for c in all_c1)
    batch = ex1.iloc[-10:].copy()
    pd.testing.assert_frame_equal(
        apply_dfs_plan(r1.plan, batch, tbl1).tail(1).reset_index(drop=True),
        apply_dfs_plan(r1.plan, batch.tail(1), tbl1).reset_index(drop=True),
        check_exact=False, atol=1e-6, rtol=1e-5,
    )
    # P3: bipartite 2-hop A <- orders -> items
    assert any("orders__items__b_" in c or "orders__items__last_b_" in c for c in all_c1)
    # P4: peer/cohort context fired on bounded `segment`, NOT on 100%-unique `account_tag`, and seed__month dropped
    assert any("peer__" in c and "segment" in c for c in all_c1)
    assert not any("peer__" in c and "account_tag" in c for c in all_c1)
    assert "seed__month" not in cols1
    assert any("seasonal_ratio_yoy" in c or "yoy_growth_28d" in c for c in all_c1)
    # Lookup date converted to point-in-time age_days
    assert any("age_days_signup_date" in c for c in all_c1)

    # Topology 2: 4-table sports/events multi-hop
    ex2, tbl2, tc2, kc2 = _make_sports_multihop()
    tr2 = int((ex2["cutoff"] < pd.Timestamp("2024-04-01")).sum())
    r2 = build_dfs_features(
        ex2, tbl2, cutoff_column="cutoff", time_columns=tc2, key_columns=kc2, train_count=tr2, preset="v3"
    )
    all_c2 = set(r2.features.columns[1:]) | set(r2.dropped)
    assert any("participations__venues__" in c for c in all_c2)
    assert any("venue_metrics" in c for c in all_c2), "Secondary 2-hop timed table E2 must be discovered"
    assert any("peer__" in c and "region" in c for c in all_c2)
    assert any("age_days_birth_date" in c for c in all_c2)
    assert "seed__month" not in set(r2.features.columns)

    # Topology 3: minimal 2-table sparse schema with nulls, cold-start entities, and tied timestamps
    sparse_events = pd.DataFrame({
        "ev_id": [1, 2, 3, 4, 5],
        "ent_id": [1, 1, 1, 2, 2],  # ent 3 & 4 are cold-start!
        "ev_time": pd.to_datetime([
            "2024-01-05", "2024-01-05", "2024-01-20",  # tied timestamps for ent 1
            "2024-01-10", "2024-01-10",                # only tied timestamps for ent 2
        ]),
        "metric": [10.0, np.nan, 25.0, np.nan, np.nan],
    })
    sparse_entities = pd.DataFrame({
        "ent_id": [1, 2, 3, 4],
        "flag": ["A", None, "A", "B"],
    })
    sparse_ex = pd.DataFrame({
        "row_id": [0, 1, 2, 3, 4, 5, 6, 7],
        "ent_id": [1, 2, 3, 4, 1, 2, 3, 4],
        "cutoff": pd.to_datetime(["2024-02-01"] * 4 + ["2024-03-01"] * 4),
    })
    r3 = build_dfs_features(
        sparse_ex,
        {"entities": sparse_entities, "events": sparse_events},
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        train_count=4,
        preset="v3",
    )
    assert len(r3.features) == len(sparse_ex)
    for res_obj in (r1, r2, r3):
        for col in res_obj.features.columns[1:]:
            if pd.api.types.is_numeric_dtype(res_obj.features[col]):
                vals = res_obj.features[col].to_numpy(dtype=np.float64)
                assert not np.isinf(vals).any(), f"Infinite value found in {col}"


def test_dfs_v3_api_safe_compact_budget_float32_and_speed():
    """Compact mode must emit <= 80 features, float32 numeric cols, and run < 3s on 10K synthetic rows."""
    ex, tbl, tc, kc = _make_bipartite_commerce(n_users=500, n_items=200, n_orders=10_000, seed=99)
    # 2,000 examples over 10,000 events
    train_count = int((ex["cutoff"] < pd.Timestamp("2024-08-01")).sum())

    t0 = time.perf_counter()
    res = build_dfs_features(
        ex,
        tbl,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        train_count=train_count,
        preset="v3",
        compact=True,
        compact_max_features=80,
    )
    elapsed = time.perf_counter() - t0

    feat_cols = [c for c in res.features.columns if c != "row_id"]
    assert 0 < len(feat_cols) <= 80, f"Compact mode returned {len(feat_cols)} features (> 80)"
    assert elapsed < 3.0, f"DFS v3 took {elapsed:.2f}s (> 3.0s budget) on 10K synthetic rows"

    numeric_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(res.features[c])]
    assert len(numeric_cols) > 0
    for c in numeric_cols:
        assert res.features[c].dtype == np.float32, f"Expected float32 for {c}, got {res.features[c].dtype}"


def test_dfs_anti_overfitting_zero_hardcoded_identifiers():
    """Static check: zero benchmark/dataset/domain identifiers may appear in src/toqan_ds/dfs*.py."""
    src_dir = Path(__file__).resolve().parents[1] / "src" / "toqan_ds"
    dfs_files = sorted(src_dir.glob("dfs*.py"))
    assert len(dfs_files) >= 1

    forbidden_tokens = [
        "rel-hm",
        "rel-amazon",
        "rel-f1",
        "rel-trial",
        "rel-stack",
        "rel-event",
        "rel-avito",
        "ratebeer",
        "amazon",
        "product_id",
        "customer_id",
        "article_id",
        "driverId",
        "constructorId",
    ]
    for fp in dfs_files:
        text = fp.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            pattern = re.compile(re.escape(tok), re.IGNORECASE)
            assert not pattern.search(text), f"Forbidden benchmark identifier {tok!r} found in {fp.name}"


def test_select_compact_features_supervised_train_only_no_leakage():
    """Supervised compact selector respects <= cap, ranks true signal first, deduplicates >0.995, and never reads val/test."""
    rng = np.random.default_rng(123)
    n_tr, n_va = 600, 200
    n = n_tr + n_va

    signal_1 = rng.normal(0.0, 1.0, size=n)
    signal_2 = rng.uniform(-2.0, 2.0, size=n)
    # Near-identical twin of signal_1 (|corr| > 0.999)
    signal_1_twin = signal_1 * 2.5 + rng.normal(0.0, 1e-3, size=n)
    y_bin = ((signal_1 * 2.0 - signal_2 * 1.5 + rng.normal(0.0, 0.3, size=n)) > 0.0).astype(float)
    y_reg = np.maximum(0.0, 10.0 + 3.0 * signal_1 - 2.0 * signal_2 + rng.normal(0.0, 0.5, size=n))

    data: dict[str, object] = {
        "row_id": np.arange(n, dtype=np.int64),
        "sig_1": signal_1,
        "sig_1_twin": signal_1_twin,
        "sig_2": signal_2,
        "all_null": np.full(n, np.nan),
        "constant_tr": np.concatenate([np.ones(n_tr), rng.normal(0.0, 5.0, size=n_va)]),
    }
    for i in range(110):
        data[f"noise_{i:03d}"] = rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame(data)

    # 1) Binary selection respects <= 80 cap, keeps true signals, drops >0.995 twin & train-constant
    sel_bin, dropped_bin = select_compact_features_supervised(
        df, y_bin[:n_tr], train_count=n_tr, task_kind="binary", max_features=80, seed=0, n_jobs=2
    )
    kept_bin = list(sel_bin.columns[1:])
    assert 0 < len(kept_bin) <= 80
    assert "sig_1" in kept_bin[:5] or "sig_1_twin" in kept_bin[:5]
    assert not ("sig_1" in kept_bin and "sig_1_twin" in kept_bin), "Near-identical >0.995 twin must be deduplicated"
    assert "sig_2" in kept_bin[:5]
    assert "constant_tr" not in kept_bin and dropped_bin.get("constant_tr") == "constant-in-train"
    assert "all_null" not in kept_bin and dropped_bin.get("all_null") == "all-null-in-train"

    # 2) Strict zero-leakage check: corrupting val/test rows MUST NOT change selected columns at all!
    df_mut = df.copy()
    for c in df_mut.columns[1:]:
        df_mut.iloc[n_tr:, df_mut.columns.get_loc(c)] = 1e9
    sel_mut, _ = select_compact_features_supervised(
        df_mut, y_bin[:n_tr], train_count=n_tr, task_kind="binary", max_features=80, seed=0, n_jobs=2
    )
    assert list(sel_mut.columns) == list(sel_bin.columns), "Val/test mutation must not affect train-only selection"

    # 3) Regression mode works identically with <= 25 cap
    sel_reg, _ = select_compact_features_supervised(
        df, y_reg[:n_tr], train_count=n_tr, task_kind="regression", max_features=25, seed=0, n_jobs=2
    )
    kept_reg = list(sel_reg.columns[1:])
    assert len(kept_reg) == 25
    assert "sig_2" in kept_reg[:5]


def test_fm_safe_robust_preprocessor_clips_and_compresses_without_val_leakage():
    """FM-safe preprocessor fits quantiles/log1p strictly on train and keeps all values finite & fp16-safe."""
    rng = np.random.default_rng(7)
    n_tr, n_va = 1000, 200
    tr_mask = np.array([True] * n_tr + [False] * n_va)

    huge_id = np.concatenate([rng.uniform(1e5, 9.5e5, size=n_tr), np.full(n_va, 5e7)])
    skewed = np.concatenate([np.exp(rng.normal(2.0, 2.2, size=n_tr)), np.full(n_va, 1e9)])
    normal_col = np.concatenate([rng.normal(0.0, 1.0, size=n_tr), np.full(n_va, 1e6)])
    cat_col = ["a", "b", "c", None] * (n_tr // 4) + ["unseen_val_cat"] * n_va

    df = pd.DataFrame({
        "row_id": np.arange(n_tr + n_va),
        "huge_id": huge_id,
        "skewed": skewed,
        "normal_col": normal_col,
        "cat_col": cat_col,
    })

    X_out, prep = fit_transform_fm_safe(df, tr_mask)
    assert isinstance(prep, RobustFMPreprocessor)
    assert "row_id" not in X_out.columns
    assert "huge_id" in prep.log1p_cols_
    assert "skewed" in prep.log1p_cols_
    assert "normal_col" not in prep.log1p_cols_

    # Val/test extreme spikes must be clipped to train quantiles (and safely inside fp16 max 65504!)
    for col in X_out.columns:
        assert X_out[col].dtype == np.float32
        vals = X_out[col].to_numpy(dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        assert not np.isinf(vals).any()
        assert float(np.max(np.abs(fin))) < 500.0, f"{col} exceeds safe FM range: {np.max(np.abs(fin))}"

    # Unseen validation category maps to NaN
    assert X_out.loc[~tr_mask, "cat_col"].isna().all()

    # Zero val/test leakage: changing val rows MUST produce identical fitted bounds & train outputs
    df_mut = df.copy()
    df_mut.loc[~tr_mask, "normal_col"] = -9e12
    df_mut.loc[~tr_mask, "huge_id"] = -9e12
    X_mut, prep_mut = fit_transform_fm_safe(df_mut, tr_mask)
    assert prep_mut.clip_bounds_ == prep.clip_bounds_
    assert prep_mut.log1p_cols_ == prep.log1p_cols_
    assert np.allclose(
        X_mut.loc[tr_mask, "normal_col"].to_numpy(),
        X_out.loc[tr_mask, "normal_col"].to_numpy(),
        equal_nan=True,
    )


def test_dfs_v2_and_v3_exotic_duckdb_types_and_explicit_fks():
    """Defensive audit: BOOLEAN, DATE, TIMESTAMPTZ, DECIMAL, VARCHAR[], DATE[], UUID, Int64, all-NULL, multi-FK, 0-event cutoff."""
    n_u = 30
    users = pd.DataFrame({
        "Id": np.arange(1, n_u + 1, dtype=np.int64),
        "is_active": pd.Series([True, False, pd.NA] * 10, dtype="boolean"),
        "joined_date": [datetime.date(2022, 1, (i % 28) + 1) for i in range(n_u)],
        "balance": [decimal.Decimal(f"{i * 12.34:.2f}") for i in range(n_u)],
        "user_uuid": [uuid.uuid4() for _ in range(n_u)],
        "tags": [["x", "y"] if i % 2 == 0 else [] for i in range(n_u)],
        "milestones": [[datetime.date(2023, 1, 1)] if i % 3 == 0 else None for i in range(n_u)],
        "empty_col": [None] * n_u,
        "tier": ["gold", "silver", "bronze"] * 10,
    })
    items = pd.DataFrame({
        "Id": np.arange(1, 11, dtype=np.int64),
        "item_price": [decimal.Decimal(f"{(i + 1) * 9.99:.2f}") for i in range(10)],
        "category": ["cat_a", "cat_b"] * 5,
    })
    # Timed child table whose OWN PK is `Id`, with TWO FKs to `users` (`ActorId`, `ReviewerId`) and tz-aware timestamp!
    rng = np.random.default_rng(42)
    n_ev = 200
    events = pd.DataFrame({
        "Id": np.arange(1000, 1000 + n_ev, dtype=np.int64),
        "ActorId": rng.integers(1, n_u + 1, size=n_ev, dtype=np.int64),
        "ReviewerId": rng.integers(1, n_u + 1, size=n_ev, dtype=np.int64),
        "ItemId": rng.integers(1, 11, size=n_ev, dtype=np.int64),
        "created_at": pd.to_datetime("2024-03-01", utc=True) + pd.to_timedelta(rng.integers(0, 120, size=n_ev), unit="D"),
        "amount": [decimal.Decimal(f"{v:.2f}") for v in rng.uniform(1.0, 500.0, size=n_ev)],
        "nullable_int": pd.Series([int(v) if i % 5 else pd.NA for i, v in enumerate(rng.integers(1, 50, size=n_ev))], dtype="Int64"),
        "flag_b": pd.Series([True, False] * (n_ev // 2), dtype="boolean"),
    })
    # Include an EARLY cutoff (2024-01-01) BEFORE ALL events (0 event rows before cutoff!)
    cutoffs = pd.to_datetime(["2024-01-01", "2024-05-01", "2024-07-15"], utc=True)
    ex_rows = []
    rid = 0
    for c in cutoffs:
        for uid in range(1, n_u + 1):
            ex_rows.append({"row_id": rid, "UserId": uid, "cutoff": c})
            rid += 1
    examples = pd.DataFrame(ex_rows)
    tables = {"users": users, "items": items, "events": events}
    pks = {"users": "Id", "items": "Id", "events": "Id"}
    fks = {"events": {"ActorId": "users", "ReviewerId": "users", "ItemId": "items"}}
    train_count = 2 * n_u
    train_y = rng.integers(0, 2, size=train_count).astype(float)

    for preset in ("v2", "v3"):
        res = build_dfs_features(
            examples,
            tables,
            cutoff_column="cutoff",
            time_columns={"events": "created_at"},
            key_columns=["UserId"],
            entity_table="users",
            primary_keys=pks,
            foreign_keys=fks,
            train_count=train_count,
            train_y=train_y,
            task_kind="binary",
            preset=preset,
            compact=True,
            compact_max_features=40,
        )
        feat_cols = list(res.features.columns[1:])
        assert 0 < len(feat_cols) <= 40
        # Verify BOTH FK roles (ActorId & ReviewerId) were disambiguated cleanly without colliding on events.Id
        all_cols = set(feat_cols) | set(res.dropped)
        assert any(c.startswith("events__ActorId__") for c in all_cols)
        assert any(c.startswith("events__ReviewerId__") for c in all_cols)
        # Verify leakage canary PASSES with explicit schema metadata
        canary = verify_no_future_leakage(
            lambda sub, tbls, _p=res.plan: apply_dfs_plan(_p, sub, tbls),
            examples,
            tables,
            cutoff_column="cutoff",
            time_columns={"events": "created_at"},
            entity_key="UserId",
            entity_table="users",
            primary_keys=pks,
            foreign_keys=fks,
            raise_on_fail=True,
        )
        assert canary.passed is True
        assert canary.changed_columns == []

