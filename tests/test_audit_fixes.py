# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0
"""Regression tests for the v0.1.2 pre-release audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from toqan_ds import dfs_v3
from toqan_ds.world import evenly_spaced_positions


@pytest.mark.parametrize("n", [0, 1, 99, 100, 101, 150, 199, 200, 12_345])
def test_evenly_spaced_positions_cover_the_whole_range(n):
    pos = evenly_spaced_positions(n, 100)
    assert len(pos) == min(n, 100)
    assert len(np.unique(pos)) == len(pos)
    if n:
        assert pos[0] == 0 and pos[-1] < n
        assert np.max(np.diff(np.append(pos, n))) <= -(-n // min(n, 100))


def test_pre_cutoff_sample_reads_recent_rows():
    """199 eligible rows sampled to 100 must reach the end of the eligible range, not stop at row 100."""
    frame = pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=250, freq="D"), "v": np.arange(250)})
    cutoff = frame["ts"].iloc[199]
    timed = dfs_v3._sample_pre_cutoff(frame, "ts", cutoff, max_rows=100)
    assert len(timed) == 100 and timed["v"].max() >= 197 and timed["ts"].max() < cutoff
    static = dfs_v3._sample_pre_cutoff(frame.iloc[:199], None, None, max_rows=100)
    assert len(static) == 100 and static["v"].max() >= 197


def _enum_frame() -> pd.DataFrame:
    n = 400
    return pd.DataFrame({
        "almost_constant": [1] * 396 + [2] * 4,  # fewest values, carries almost no information
        "status": ["yes", "no", "maybe", "invited"] * (n // 4),
    })


def test_enum_limit_keeps_the_most_informative_column_not_the_fewest_values():
    types = {"almost_constant": "number", "status": "category"}
    assert [e["column"] for e in dfs_v3._detect_enum_columns(_enum_frame(), types)] == ["almost_constant", "status"]
    assert [e["column"] for e in dfs_v3._detect_enum_columns(_enum_frame(), types, limit=1)] == ["status"]


def test_graph_neighbour_features_use_the_most_informative_column():
    from toqan_ds.dfs import build_dfs_features

    rng = np.random.default_rng(0)
    n = 40
    events = _enum_frame()
    events.insert(0, "eid", np.arange(len(events)))
    events["uid"] = rng.integers(0, n, len(events))
    events["ts"] = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 120, len(events)), "D")
    res = build_dfs_features(
        pd.DataFrame({"row_id": np.arange(n), "uid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")}),
        {
            "users": pd.DataFrame({"uid": np.arange(n)}),
            "friends": pd.DataFrame({"a": rng.integers(0, n, 100), "b": rng.integers(0, n, 100)}),
            "events": events,
        },
        cutoff_column="cutoff",
        time_columns={"events": "ts"},
        key_columns=["uid"],
        train_count=n,
        entity_table="users",
        primary_keys={"users": "uid", "friends": None, "events": "eid"},
        foreign_keys={"friends": {"a": "users", "b": "users"}, "events": {"uid": "users"}},
        max_features=None,
        preset="v3",
    )
    tops = {ev["top_enum"]["column"] for g in res.plan["static_graphs"] for ev in g["neighbor_events"]}
    assert tops == {"status"}


@pytest.mark.parametrize("filter_on", [False, True])
def test_event_sequence_target_name_filter_is_off_by_default(filter_on):
    from toqan_ds.legacy.event_sequence import EventSequenceConfig, build_event_sequences

    n = 10
    res = build_event_sequences(
        pd.DataFrame({"row_id": np.arange(n), "uid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")}),
        {
            "users": pd.DataFrame({"uid": np.arange(n)}),
            "visits": pd.DataFrame({
                "vid": np.arange(n), "uid": np.arange(n), "ts": pd.Timestamp("2024-05-01"), "outcome_code": ["won"] * n
            }),
        },
        cutoff_column="cutoff",
        time_columns={"visits": "ts"},
        key_columns=["uid"],
        entity_table="users",
        primary_keys={"users": "uid", "visits": "vid"},
        foreign_keys={"visits": {"uid": "users"}},
        config=EventSequenceConfig(filter_target_names=True) if filter_on else None,
    )
    assert ("outcome_code" in str(res.plan)) is not filter_on


def test_wide_parent_categories_are_split_into_steps_with_identical_values(monkeypatch):
    from toqan_ds.dfs import build_dfs_features

    rng = np.random.default_rng(1)
    n, m = 40, 400
    items = pd.DataFrame({"iid": np.arange(50), "weight": rng.normal(size=50)})
    for j in range(14):
        items[f"cat{j:02d}"] = rng.choice(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"], 50)
    tables = {
        "users": pd.DataFrame({"uid": np.arange(n)}),
        "items": items,
        "orders": pd.DataFrame({
            "oid": np.arange(m),
            "uid": rng.integers(0, n, m),
            "iid": rng.integers(0, 50, m),
            "ts": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 120, m), "D"),
        }),
    }

    monkeypatch.setattr(dfs_v3, "V3_MAX_PARENT_COLS", 100)

    def build():
        return build_dfs_features(
            pd.DataFrame({"row_id": np.arange(n), "uid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")}),
            tables,
            cutoff_column="cutoff",
            time_columns={"orders": "ts"},
            key_columns=["uid"],
            train_count=n,
            entity_table="users",
            primary_keys={"users": "uid", "items": "iid", "orders": "oid"},
            foreign_keys={"orders": {"uid": "users", "iid": "items"}},
            max_features=None,
            preset="v3",
            threads=1,
        )

    split = build()
    names = [name for name, _ in dfs_v3._compile_dfs_v3_steps(split.plan)[0]]
    assert {"d0_0", "d0_0_c1", "d0_0_c2"} <= set(names)
    assert {f"orders__items__last_cat{j:02d}" for j in range(14)} <= {*split.plan["kept_columns"], *split.dropped}
    monkeypatch.setattr(dfs_v3, "V3_MAX_PARENT_CAT_COLS_PER_STEP", 100)
    pd.testing.assert_frame_equal(split.features, build().features, rtol=1e-6)


@pytest.mark.parametrize("coverage", [0.02, 0.19, 0.21, 0.9])
def test_text_detection_has_no_coverage_cut_off(coverage):
    from toqan_ds.text_features import detect_text_columns

    n = 2000
    n_text = int(n * coverage)
    sentences = [f"patient reported mild symptoms during visit number {i}" for i in range(n_text)]
    frame = pd.DataFrame({
        "note": sentences + [None] * (n - n_text),
        "empty": [None] * n,
        "summary": [f"general description of record {i} in the study" for i in range(n)],
    })
    assert detect_text_columns(frame, reserved=set()) == ["summary", "note"]
    # Coverage still ranks: with room for one column the better-filled one wins
    assert detect_text_columns(frame, reserved=set(), max_cols=1) == ["summary"]


def test_parent_columns_share_one_budget_ranked_by_information():
    rng = np.random.default_rng(2)
    n = 1000
    frame = pd.DataFrame({
        "amount": rng.normal(size=n),
        "flag": [0.0] * 990 + [1.0] * 10,
        "city": rng.choice(list("abcdefghij"), n),
        "almost_empty": ["x", "y"] + [None] * (n - 2),
    })
    nums, cats = ["amount", "flag"], ["almost_empty", "city"]
    assert dfs_v3._limit_parent_columns(frame, nums, cats, limit=4) == (nums, cats)
    assert dfs_v3._limit_parent_columns(frame, nums, cats, limit=2) == (["amount"], ["city"])
    assert dfs_v3.V3_MAX_PARENT_COLS == 8
