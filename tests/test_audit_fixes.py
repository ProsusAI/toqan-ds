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
