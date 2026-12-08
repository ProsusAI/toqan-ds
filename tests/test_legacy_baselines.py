# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Unit tests for ``toqan_ds.legacy`` baselines (v0.0.1 DFS and Event Sequence heuristic)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from toqan_ds.dfs import build_dfs_features
from toqan_ds.legacy import (
    EDGES_12,
    LEGACY_DFS_FULL_PRESET,
    LEGACY_DFS_FULL_VERSION,
    LEGACY_DFS_V0_PRESET,
    LEGACY_DFS_V1_PRESET,
    LEGACY_EVENT_SEQUENCE_VERSION,
    Candidate,
    ColumnSpec,
    EventField,
    EventLeakageError,
    EventSequenceConfig,
    EventSourceSpec,
    PostCutoffError,
    PrivacyConfig,
    ProtocolCard,
    apply_event_sequence_plan,
    apply_legacy_dfs_plan,
    approx_tokens,
    average_two_order_probs,
    bin_labels,
    build_decision_prompt,
    build_event_sequences,
    build_legacy_dfs_features,
    build_uplift_prompts,
    candidate_from_row,
    decode_count,
    dfs_full,
    fit_count_block,
    fit_quantile_bins,
    format_event_sequence,
    format_lite_table,
    layout_candidates,
    legacy_dfs,
    redact,
    render_compact_row,
    restricted_softmax,
    select_count_decoder,
    uplift_score,
)
from toqan_ds.verify import verify_no_future_leakage


def test_legacy_dfs_v0_and_v1_reproducibility(ecommerce_fixture):
    """toqan_ds.legacy.legacy_dfs reproduces v0.0.1 (preset='v2') and v1 cleanly and rejects v3."""
    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))
    train_count = int((ex["cutoff"] < pd.Timestamp("2025-06-01")).sum())

    res_leg = legacy_dfs(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
    )
    res_v2 = build_dfs_features(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
        preset=LEGACY_DFS_V0_PRESET,
    )
    assert res_leg.plan["version"] == "toqan-dfs-v2"
    assert list(res_leg.features.columns) == list(res_v2.features.columns)

    replayed = apply_legacy_dfs_plan(res_leg.plan, ex.iloc[train_count:].reset_index(drop=True), ecommerce_fixture["tables"])
    assert list(replayed.columns) == list(res_leg.features.columns)

    res_v1 = build_legacy_dfs_features(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
        preset=LEGACY_DFS_V1_PRESET,
    )
    assert res_v1.plan["version"] == "toqan-dfs-v1"

    with pytest.raises(ValueError, match="Legacy DFS supports only presets"):
        legacy_dfs(
            ex,
            ecommerce_fixture["tables"],
            cutoff_column="cutoff",
            time_columns=ecommerce_fixture["time_columns"],
            key_columns=ecommerce_fixture["key_columns"],
            train_count=train_count,
            preset="v3",
        )


def test_event_sequence_single_entity_layout_determinism_and_capping():
    """format_event_sequence renders deterministic summary + most-recent-first lines and caps oldest-first."""
    fields = (
        EventField("event_type", "category"),
        EventField("amount", "number"),
        EventField("is_promo", "boolean"),
        EventField("note", "text"),
    )
    events = [
        {
            "time": "2025-05-01T10:00:00",
            "event_type": "view",
            "amount": None,
            "is_promo": False,
            "note": "checked catalog",
        },
        {
            "time": "2025-05-10T10:00:00",
            "event_type": "purchase",
            "amount": 42.5,
            "is_promo": True,
            "note": "email alice@example.com or visit https://shop.example/item/1",
        },
        {
            "time": "2025-05-12T10:00:00",
            "event_type": "purchase",
            "amount": 100.0,
            "is_promo": False,
            "note": "call +1 (555) 123-4567 order 9876543210",
        },
    ]

    v1 = format_event_sequence(
        events,
        cutoff="2025-05-15T10:00:00",
        fields=fields,
        type_col="event_type",
        amount_col="amount",
        history_start="2025-01-01T10:00:00",
        gap_since_prev=True,
        budget_tokens=600,
    )
    # Input-order independence: reversed events produce byte-identical text
    v2 = format_event_sequence(
        list(reversed(events)),
        cutoff="2025-05-15T10:00:00",
        fields=fields,
        type_col="event_type",
        amount_col="amount",
        history_start="2025-01-01T10:00:00",
        gap_since_prev=True,
        budget_tokens=600,
    )
    assert v1.text == v2.text
    assert v1.version == LEGACY_EVENT_SEQUENCE_VERSION
    assert "history available: 134d" in v1.text
    assert "events in last 7d/30d/90d: 2/3/3" in v1.text
    assert "last event: 3d ago" in v1.text
    assert "event types: purchase=2, view=1" in v1.text
    assert "amount total in last 7d/30d/90d: 142.5/142.5/142.5" in v1.text
    assert "showing last 3 of 3 events" in v1.text
    assert "recent events (most recent first):" in v1.text
    assert "- 3d ago (+2d since prev):" in v1.text
    assert "- 14d ago (first event):" in v1.text
    # Privacy redaction active
    assert "[email]" in v1.text and "alice@example.com" not in v1.text
    assert "[url]" in v1.text and "https://shop.example" not in v1.text
    assert "[phone]" in v1.text and "555" not in v1.text
    assert "[digits]" in v1.text and "9876543210" not in v1.text
    assert redact(redact("Contact @user123 on 2025-05-10 with id 1234567890")) == redact(
        "Contact @user123 on 2025-05-10 with id 1234567890"
    )

    # Tight budget drops oldest event lines first and recomputes showing line
    v_capped = format_event_sequence(
        events,
        cutoff="2025-05-15T10:00:00",
        fields=fields,
        type_col="event_type",
        amount_col="amount",
        gap_since_prev=True,
        budget_tokens=75,
    )
    assert v_capped.n_events_shown < 3
    assert v_capped.n_events_total == 3
    assert f"showing last {v_capped.n_events_shown} of 3 events" in v_capped.text
    assert v_capped.n_tokens <= 75 or v_capped.n_events_shown == 0
    assert len(v_capped.dropped) == 3 - v_capped.n_events_shown
    assert approx_tokens("") == 0


def test_event_sequence_raises_on_post_cutoff_and_forbidden_fields():
    """Post-cutoff timestamps raise PostCutoffError; forbidden label keys raise EventLeakageError."""
    with pytest.raises(PostCutoffError):
        format_event_sequence(
            [{"time": "2025-05-15T10:00:00", "amount": 10.0}],
            cutoff="2025-05-15T10:00:00",
        )

    with pytest.raises(EventLeakageError):
        format_event_sequence(
            [{"time": "2025-05-10T10:00:00", "target_churn": None}],
            cutoff="2025-05-15T10:00:00",
            forbidden_fields=["target_churn"],
        )


def test_build_event_sequences_multitable_exact_summaries_and_leakage_canary():
    """Batch Event Sequence builder interleaves multi-table events, computes exact totals beyond k, and passes canary."""
    customers = pd.DataFrame({"customer_id": [1, 2, 3], "tier": ["gold", "silver", "bronze"]})
    orders = pd.DataFrame({
        "order_id": [1, 2, 3, 4, 5],
        "customer_id": [1, 1, 1, 1, 2],
        "order_time": pd.to_datetime([
            "2025-01-10",
            "2025-03-01",
            "2025-04-20",
            "2025-05-10",
            "2025-05-05",
        ]),
        "amount": [10.0, 20.0, 30.0, 40.0, 15.0],
        "channel": ["web", "app", "web", "app", "web"],
    })
    tickets = pd.DataFrame({
        "ticket_id": [10, 11],
        "customer_id": [1, 2],
        "created_at": pd.to_datetime(["2025-05-12", "2025-05-20"]),  # ticket 11 is post-cutoff!
        "topic": ["billing", "delivery"],
    })
    examples = pd.DataFrame({
        "row_id": [0, 1, 2],
        "customer_id": [1, 2, 3],
        "cutoff": pd.to_datetime(["2025-05-15", "2025-05-15", "2025-05-15"]),
    })
    tables = {"customers": customers, "orders": orders, "tickets": tickets}
    time_cols = {"orders": "order_time", "tickets": "created_at"}

    # Test with k=2 so customer 1 has 5 total pre-cutoff events (4 orders + 1 ticket) but shows only last 2
    cfg = EventSequenceConfig(k=2, budget_tokens=600, amount_column="amount", privacy=PrivacyConfig())
    res = build_event_sequences(
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        key_columns=["customer_id"],
        entity_table="customers",
        config=cfg,
    )
    assert res.plan["version"] == LEGACY_EVENT_SEQUENCE_VERSION
    assert res.stats["n_sources"] == 2

    # Customer 1: 5 pre-cutoff events total, showing last 2 (ticket on May 12 + order on May 10)
    row0 = res.frame.iloc[0]
    assert row0["n_events_total"] == 5
    assert row0["n_events_shown"] == 2
    assert "showing last 2 of 5 events" in row0["event_sequence"]
    assert "event types: orders=4, tickets=1" in row0["event_sequence"]
    assert "event=tickets" in row0["event_sequence"]
    assert "event=orders" in row0["event_sequence"]
    assert "+2d since prev" in row0["event_sequence"]  # May 12 - May 10 = 2d
    assert "+20d since prev" in row0["event_sequence"]  # May 10 - Apr 20 = 20d (uses k+1 fetch!)

    # Customer 2: ticket on May 20 is strictly post-cutoff and MUST NOT appear
    row1 = res.frame.iloc[1]
    assert row1["n_events_total"] == 1
    assert "delivery" not in row1["event_sequence"]

    # Customer 3: cold-start entity with zero events renders cleanly
    row2 = res.frame.iloc[2]
    assert row2["n_events_total"] == 0
    assert "last event: none" in row2["event_sequence"]
    assert "showing last 0 of 0 events" in row2["event_sequence"]

    # Plan replay reproduces byte-identical sequences
    replayed = apply_event_sequence_plan(res.plan, examples, tables)
    assert replayed["event_sequence"].tolist() == res.frame["event_sequence"].tolist()

    # Explicit EventSourceSpec support
    explicit_res = build_event_sequences(
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        key_columns=["customer_id"],
        entity_table="customers",
        sources=[
            EventSourceSpec(
                table="orders",
                label="order",
                fields=(EventField("amount", "number"), EventField("channel", "category")),
            )
        ],
        config=EventSequenceConfig(k=5, amount_column="amount"),
    )
    assert explicit_res.frame.iloc[0]["n_events_total"] == 4
    assert "amount total in last 7d/30d/90d: 40/70/90" in explicit_res.frame.iloc[0]["event_sequence"]

    # Automated future-event leakage canary via verify_no_future_leakage
    canary = verify_no_future_leakage(
        lambda sub, tbls: apply_event_sequence_plan(res.plan, sub, tbls)[["row_id", "event_sequence", "n_events_total"]],
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        entity_key="customer_id",
        entity_table="customers",
        n_entities=10,
        raise_on_fail=True,
    )
    assert canary.passed is True
    assert canary.changed_columns == []


def test_legacy_dfs_full_history_last20_gap_flags_mode_last_and_canary(ecommerce_fixture):
    """preset='dfs_full' / dfs_full builds Heuristic DFS-full (v1 + mode/last + history + gap_flags) leak-free."""
    ex = ecommerce_fixture["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))
    train_count = int((ex["cutoff"] < pd.Timestamp("2025-06-01")).sum())

    res = dfs_full(
        ex,
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        key_columns=ecommerce_fixture["key_columns"],
        train_count=train_count,
    )
    assert res.plan["version"] == LEGACY_DFS_FULL_VERSION
    cols = set(res.features.columns)
    assert "orders__life_count" in cols
    assert "orders__last20_count" in cols
    assert "orders__life_days_since_first" in cols
    assert "orders__last20_mean_gap_days" in cols

    # Replay matches fitted test slice identically
    test_ex = ex.iloc[train_count:].reset_index(drop=True)
    replayed = apply_legacy_dfs_plan(res.plan, test_ex, ecommerce_fixture["tables"])
    assert list(replayed.columns) == list(res.features.columns)
    pd.testing.assert_frame_equal(
        replayed.reset_index(drop=True),
        res.features.iloc[train_count:].reset_index(drop=True),
        check_dtype=False,
    )

    # Future-event canary passes cleanly on DFS-full
    canary = verify_no_future_leakage(
        lambda sub, tbls: apply_legacy_dfs_plan(res.plan, sub, tbls),
        test_ex.head(20).reset_index(drop=True),
        ecommerce_fixture["tables"],
        cutoff_column="cutoff",
        time_columns=ecommerce_fixture["time_columns"],
        entity_key="customer_id",
        n_entities=10,
        raise_on_fail=True,
    )
    assert canary.passed is True
    assert canary.changed_columns == []


def test_legacy_dfs_full_exact_gap_flags_and_last20_semantics():
    """Verify exact gap_flags (sum=NaN vs sum=0) and life vs last20 (>20 rows) + category mode/last."""
    # Customer 1: 2 orders in last 7d with NaN amount -> gap_amount_7d=1, sum_amount_7d=NaN
    # Customer 2: 0 orders in last 7d (1 old order at 120d) -> gap_amount_7d=0, sum_amount_7d=0.0
    # Customer 3: 25 daily orders with amount=10.0 -> life_count=25, last20_count=20, last20_mean_gap_days=1.0
    rows = [
        {"order_id": 1, "customer_id": 1, "order_time": "2025-05-12", "amount": np.nan, "channel": "app"},
        {"order_id": 2, "customer_id": 1, "order_time": "2025-05-13", "amount": np.nan, "channel": "app"},
        {"order_id": 3, "customer_id": 2, "order_time": "2025-01-05", "amount": 50.0, "channel": "web"},
    ]
    base_day = pd.Timestamp("2025-04-15")
    for i in range(25):
        rows.append({
            "order_id": 100 + i,
            "customer_id": 3,
            "order_time": (base_day + pd.Timedelta(days=i)).strftime("%Y-%m-%d"),
            "amount": 10.0,
            "channel": "web" if i < 20 else "app",
        })
    orders = pd.DataFrame(rows)
    orders["order_time"] = pd.to_datetime(orders["order_time"])
    customers = pd.DataFrame({"customer_id": [1, 2, 3], "segment": ["a", "b", "c"]})
    examples = pd.DataFrame({
        "row_id": [0, 1, 2, 3, 4, 5],
        "customer_id": [1, 2, 3, 1, 2, 3],
        "cutoff": pd.to_datetime(["2025-05-14"] * 3 + ["2025-05-15"] * 3),
    })

    res = legacy_dfs(
        examples,
        {"customers": customers, "orders": orders},
        cutoff_column="cutoff",
        time_columns={"orders": "order_time"},
        key_columns=["customer_id"],
        train_count=6,
        preset=LEGACY_DFS_FULL_PRESET,
        corr_threshold=0.999999,
    )
    f = res.features.set_index("row_id")
    # Customer 1 at 2025-05-14: has 2 rows in 7d window with all-null amount -> gap=1, sum=NaN
    assert f.loc[0, "orders__gap_amount_7d"] == 1
    assert pd.isna(f.loc[0, "orders__sum_amount_7d"])
    assert f.loc[0, "orders__last_channel"] == "app"

    # Customer 2 at 2025-05-14: no rows in 7d window -> gap=0, sum=0.0, life_count=1
    assert f.loc[1, "orders__gap_amount_7d"] == 0
    assert f.loc[1, "orders__sum_amount_7d"] == 0.0
    assert f.loc[1, "orders__life_count"] == 1.0
    assert f.loc[1, "orders__life_sum_amount"] == 50.0

    # Customer 3 at 2025-05-14: 25 orders total (Apr 15..May 9), last20 = 20 orders, mean gap = 1.0d
    assert f.loc[2, "orders__life_count"] == 25.0
    assert f.loc[2, "orders__life_sum_amount"] == 250.0
    assert f.loc[2, "orders__last20_count"] == 20.0
    assert f.loc[2, "orders__last20_sum_amount"] == 200.0
    assert abs(float(f.loc[2, "orders__last20_mean_gap_days"]) - 1.0) < 1e-6
    assert f.loc[2, "orders__mode_channel_90d"] == "web"
    assert f.loc[2, "orders__last_channel"] == "app"
    # history_days: data_start is 2025-01-05; May 14 - Jan 5 = 129d, May 15 - Jan 5 = 130d
    assert abs(float(f.loc[2, "history_days"]) - 129.0) < 1e-6
    assert abs(float(f.loc[5, "history_days"]) - 130.0) < 1e-6


def test_event_sequence_with_carry_columns_and_lite_table():
    """build_event_sequences supports prepended carry_columns; format_lite_table respects priority & budget."""
    customers = pd.DataFrame({"customer_id": [1, 2], "tier": ["gold", "bronze"]})
    orders = pd.DataFrame({
        "order_id": [1, 2],
        "customer_id": [1, 2],
        "order_time": pd.to_datetime(["2025-05-10", "2025-05-11"]),
        "amount": [25.0, 10.0],
    })
    examples = pd.DataFrame({
        "row_id": [0, 1],
        "customer_id": [1, 2],
        "cutoff": pd.to_datetime(["2025-05-15", "2025-05-15"]),
        "region": ["north", "south"],
    })
    res = build_event_sequences(
        examples,
        {"customers": customers, "orders": orders},
        cutoff_column="cutoff",
        time_columns={"orders": "order_time"},
        key_columns=["customer_id"],
        entity_table="customers",
        config=EventSequenceConfig(carry_columns=("tier", "region"), amount_column="amount"),
    )
    row0_txt = res.frame.iloc[0]["event_sequence"]
    assert row0_txt.startswith("tier: gold\nregion: north\n\n")
    assert "recent events (most recent first):" in row0_txt
    replayed = apply_event_sequence_plan(res.plan, examples, {"customers": customers, "orders": orders})
    assert replayed["event_sequence"].tolist() == res.frame["event_sequence"].tolist()

    # Lite-table priority ordering, ID exclusion, budget capping, and forbidden-field guard
    cols = (
        ColumnSpec("customer_id", "id", priority=10),
        ColumnSpec("recency_days", "number", priority=5, unit="days"),
        ColumnSpec("spend_30d", "number", priority=3),
        ColumnSpec("note", "text", priority=0),
    )
    lite = format_lite_table(
        {"customer_id": 999, "recency_days": 3, "spend_30d": 120.5, "note": "vip buyer"},
        cols,
        budget_tokens=250,
    )
    assert lite.excluded == ("customer_id",)
    assert lite.text.splitlines() == [
        "recency_days: 3 days",
        "spend_30d: 120.5",
        "note: vip buyer",
    ]
    lite_capped = format_lite_table(
        {"customer_id": 999, "recency_days": 3, "spend_30d": 120.5, "note": "vip buyer"},
        cols,
        budget_tokens=10,
    )
    assert lite_capped.n_columns_shown < 3
    assert "note" in lite_capped.dropped

    compact = render_compact_row({"customer_id": 1, "recency_days": 3, "spend_30d": 120.5}, cols[:3])
    assert compact.text == "recency_days: 3 days | spend_30d: 120.5"

    with pytest.raises(EventLeakageError):
        format_lite_table({"churn": 1}, (ColumnSpec("churn", "boolean"),), forbidden_fields=("churn",))


def test_decision_prompts_all_four_protocols_and_12_class_count_readout():
    """Verify binary, count (12-class + two-order), ranking (SHA-256 shuffle), uplift prompts & decoders."""
    view = format_event_sequence(
        [{"time": "2025-05-10", "amount": 12.0}, {"time": "2025-05-13", "amount": 25.0}],
        cutoff="2025-05-15",
        amount_col="amount",
    )

    # 1. Binary prompt + restricted_softmax + Readout
    p_bin_proto = ProtocolCard.binary("Will this entity churn in the next 30 days?")
    p_bin = build_decision_prompt(view, p_bin_proto)
    assert "Question: Will this entity churn in the next 30 days?" in p_bin.text
    assert "A. no\nB. yes" in p_bin.text
    assert p_bin.text.endswith("Answer:")
    probs = restricted_softmax(np.array([-1.0, 0.0]))
    score = p_bin.readout.score({" A": float(probs[0]), "B": float(probs[1])})
    assert abs(score - float(probs[1])) < 1e-12

    # 2. Uplift paired prompts differ ONLY in the Treatment arm line
    p_up_proto = ProtocolCard.uplift(
        "Will the user purchase within 7 days?",
        arms=("no offer", "10% discount"),
    )
    arm0, arm1 = build_uplift_prompts(view, p_up_proto)
    diff_lines = [
        (a, b) for a, b in zip(arm0.text.splitlines(), arm1.text.splitlines()) if a != b
    ]
    assert diff_lines == [("Treatment arm: no offer", "Treatment arm: 10% discount")]
    u = uplift_score(arm1.readout, {"A": 0.2, "B": 0.8}, {"A": 0.5, "B": 0.5})
    assert abs(u - 0.3) < 1e-12

    # 3. Ranking prompt: SHA-256 deterministic shuffle independent of input order + inverse map
    cand_cols = (ColumnSpec("id", "id"), ColumnSpec("name", "text", priority=2), ColumnSpec("price", "number", priority=1))
    cands = [
        candidate_from_row({"id": f"c{i}", "name": f"Item {i}", "price": 10 + i}, cand_cols)
        for i in range(12)
    ]
    p_rank_proto = ProtocolCard.ranking("Which candidate will the user choose?", max_candidates=9, salt="demo")
    r1 = build_decision_prompt(view, p_rank_proto, candidates=cands, list_id="q_42")
    r2 = build_decision_prompt(view, p_rank_proto, candidates=list(reversed(cands)), list_id="q_42")
    assert r1.text == r2.text
    assert len(r1.meta["shown_order"]) == 9
    assert len(r1.meta["dropped_candidates"]) == 3
    layout = layout_candidates("q_42", [c.id for c in cands], salt="demo", cap=9)
    assert list(layout.order) == r1.meta["shown_order"]
    cscores = r1.readout.candidate_scores({"1": 0.7, "2": 0.3})
    assert abs(cscores[layout.candidate_at(1)] - 0.7) < 1e-12
    assert abs(cscores[layout.candidate_at(2)] - 0.3) < 1e-12

    # 4. Count protocol: 12-class log-spaced edges, two-order averaging, and decoders A/B/C/D
    assert len(EDGES_12) == 11
    assert len(bin_labels(EDGES_12)) == 12
    p_cnt_proto = ProtocolCard.count("How many orders in the next 7 days?", edges=EDGES_12)
    p_asc = build_decision_prompt(view, p_cnt_proto, reverse_options=False)
    p_rev = build_decision_prompt(view, p_cnt_proto, reverse_options=True)
    assert p_asc.options[0]["label"] == "<= 0" and p_asc.options[-1]["label"] == "> 250"
    assert p_rev.options[0]["label"] == "> 250" and p_rev.options[-1]["label"] == "<= 0"

    # Build synthetic training labels spanning all 12 classes
    train_y = np.array(
        [0, 0, 1, 1, 2, 2, 3, 4, 5, 7, 8, 12, 15, 23, 30, 40, 50, 73, 100, 130, 180, 250, 300, 400],
        dtype=np.float64,
    )
    block = fit_count_block(train_y, edges=EDGES_12, scale=1.0)
    assert len(block["keys"]) == 12
    assert block["counts"][0] == 2

    # Two-order probability averaging
    p_a = np.zeros((2, 12))
    p_a[0, 0] = 0.8
    p_a[0, 1] = 0.2
    p_a[1, 5] = 0.6
    p_a[1, 6] = 0.4
    p_r = p_a[:, ::-1].copy()
    p_avg = average_two_order_probs(p_a, p_r)
    np.testing.assert_allclose(p_avg, p_a, atol=1e-12)

    for dec in ("A", "B", "C", "D"):
        yhat = decode_count(dec, p_avg, block)
        assert yhat.shape == (2,)
        assert np.all(np.isfinite(yhat)) and np.all(yhat >= 0.0)
    # Row 0 has 0.8 mass on class 0 (values [0, 0]) -> cumulative-median decoder C returns exact 0.0
    assert decode_count("C", p_avg, block)[0] == 0.0

    best_dec, mae_map = select_count_decoder(p_avg, np.array([0.0, 11.0]), block)
    assert best_dec in ("A", "B", "C", "D")
    assert set(mae_map.keys()) == {"A", "B", "C", "D"}

    # Train-only quantile bins helper (5-class ablation)
    q_edges = fit_quantile_bins(train_y, n_bins=5)
    assert len(q_edges) >= 2 and all(b > a for a, b in zip(q_edges[:-1], q_edges[1:]))
    assert Candidate("x", "txt").id == "x"

