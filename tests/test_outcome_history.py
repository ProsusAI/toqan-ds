# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Unit tests & strict temporal leakage verification for ``toqan_ds.outcome_history``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from toqan_ds.outcome_history import (
    apply_outcome_history_plan,
    build_outcome_history_features,
    discover_cohort_paths,
)
from toqan_ds.verify import verify_no_future_leakage


def _make_synthetic_relational_world():
    """Create a 3-table relational schema (users, groups, memberships) with timed links."""
    users = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4],
            "region_id": [10, 10, 20, 20],
            "signup_ts": pd.to_datetime(["2023-01-01", "2023-01-01", "2023-01-01", "2023-01-01"]),
        }
    )
    regions = pd.DataFrame({"region_id": [10, 20], "region_name": ["north", "south"]})
    clubs = pd.DataFrame({"club_id": [100, 200], "club_name": ["alpha", "beta"]})
    memberships = pd.DataFrame(
        {
            "mem_id": [1, 2, 3, 4, 5],
            "user_id": [1, 2, 3, 4, 1],
            "club_id": [100, 100, 200, 200, 200],
            # User 1 moves from club 100 to club 200 on 2023-03-15
            "joined_at": pd.to_datetime(
                ["2023-01-05", "2023-01-05", "2023-01-05", "2023-01-05", "2023-03-15"]
            ),
        }
    )
    tables = {
        "users": users,
        "regions": regions,
        "clubs": clubs,
        "memberships": memberships,
    }
    time_columns = {"users": "signup_ts", "memberships": "joined_at"}
    primary_keys = {
        "users": "user_id",
        "regions": "region_id",
        "clubs": "club_id",
        "memberships": "mem_id",
    }
    foreign_keys = {
        "users": {"region_id": "regions"},
        "memberships": {"user_id": "users", "club_id": "clubs"},
    }
    # 30-day forward horizon labels anchored at Feb 1, Mar 1, Apr 1, May 1
    labels = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4],
            "seed_time": pd.to_datetime(
                [
                    "2023-02-01",
                    "2023-02-01",
                    "2023-02-01",
                    "2023-02-01",
                    "2023-03-01",
                    "2023-03-01",
                    "2023-03-01",
                    "2023-03-01",
                    "2023-04-01",
                    "2023-04-01",
                    "2023-04-01",
                    "2023-04-01",
                ]
            ),
            "y": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        }
    )
    return tables, time_columns, primary_keys, foreign_keys, labels


def test_matured_outcome_history_exact_values_and_no_self_leakage():
    """Verify known_at = anchor + H <= seed_ts strictly excludes unmatured & self labels."""
    tables, time_columns, primary_keys, foreign_keys, labels = _make_synthetic_relational_world()

    # Horizon = 30 days:
    # - Feb 1 anchors mature on Mar 3 (2023-03-03) -> NOT visible on Mar 1!
    # - Mar 1 anchors mature on Mar 31 (2023-03-31) -> visible on Apr 1!
    # - Apr 1 anchors mature on May 1 (2023-05-01) -> NOT visible on Apr 1!
    examples = labels[["user_id", "seed_time"]].copy()
    examples.insert(0, "row_id", np.arange(len(examples), dtype=np.int64))

    res = build_outcome_history_features(
        examples,
        tables,
        labels,
        horizon_timedelta=pd.Timedelta(days=30),
        cutoff_column="seed_time",
        entity_col="user_id",
        target_col="y",
        time_columns=time_columns,
        entity_table="users",
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
        stationary_only=False,
    )
    feats = res.features

    # At Feb 1 (rows 0..3) and Mar 1 (rows 4..7): NOTHING has matured yet (Feb 1 + 30d = Mar 3 > Mar 1)
    assert np.all(feats.iloc[:8]["oh__matured_count"].to_numpy() == 0.0)
    assert feats.iloc[:8]["oh__matured_mean"].isna().all()
    assert feats.iloc[:8]["oh__matured_last"].isna().all()

    # At Apr 1 (rows 8..11): BOTH Feb 1 (known Mar 3) and Mar 1 (known Mar 31) have matured!
    # Apr 1 itself matures May 1 so it MUST NOT be included.
    apr = feats.iloc[8:12].reset_index(drop=True)
    assert np.all(apr["oh__matured_count"].to_numpy() == 2.0)
    # User 1: Feb 1 -> 1.0, Mar 1 -> 0.0 => mean = 0.5, last = 0.0, lag2 = 1.0
    assert np.isclose(apr.loc[0, "oh__matured_mean"], 0.5)
    assert np.isclose(apr.loc[0, "oh__matured_last"], 0.0)
    assert np.isclose(apr.loc[0, "oh__matured_lag2"], 1.0)
    assert np.isclose(apr.loc[0, "oh__days_since_last_matured"], 1.0)  # Apr 1 - Mar 31 = 1 day

    # User 2: Feb 1 -> 0.0, Mar 1 -> 1.0 => mean = 0.5, last = 1.0
    assert np.isclose(apr.loc[1, "oh__matured_mean"], 0.5)
    assert np.isclose(apr.loc[1, "oh__matured_last"], 1.0)


def test_loo_peer_cohort_exact_leave_one_out_and_inner_outer_boundaries():
    """Verify exact LOO peer exclusion AND strict InnerSplit vs OuterSplit boundary censoring."""
    tables, time_columns, primary_keys, foreign_keys, labels = _make_synthetic_relational_world()

    paths = discover_cohort_paths(
        tables,
        entity_table="users",
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
    )
    stems = {p.stem for p in paths}
    assert "users_user_id_region_id" in stems
    assert "memberships_user_id_club_id" in stems

    # Evaluate at May 15 with InnerSplit boundary = Apr 1 (only Feb 1 + Mar 1 labels mature <= Apr 1!)
    # vs OuterSplit boundary = May 15 (Feb 1 + Mar 1 + Apr 1 all mature <= May 15!)
    query = pd.DataFrame(
        {
            "row_id": [0, 1, 2, 3],
            "user_id": [1, 2, 3, 4],
            "seed_time": pd.to_datetime(["2023-05-15"] * 4),
        }
    )

    inner_res = build_outcome_history_features(
        query,
        tables,
        labels,
        horizon_timedelta=pd.Timedelta(days=30),
        cutoff_column="seed_time",
        entity_col="user_id",
        target_col="y",
        time_columns=time_columns,
        entity_table="users",
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
        visible_cutoff=pd.Timestamp("2023-04-01"),
        stationary_only=False,
    )
    outer_res = build_outcome_history_features(
        query,
        tables,
        labels,
        horizon_timedelta=pd.Timedelta(days=30),
        cutoff_column="seed_time",
        entity_col="user_id",
        target_col="y",
        time_columns=time_columns,
        entity_table="users",
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
        visible_cutoff=pd.Timestamp("2023-05-15"),
        stationary_only=False,
    )

    # InnerSplit (boundary Apr 1): Apr 1 labels mature May 1 > Apr 1, so each user has count=2, NOT 3!
    assert np.all(inner_res.features["oh__matured_count"].to_numpy() == 2.0)
    # OuterSplit (boundary May 15): Apr 1 labels mature May 1 <= May 15, so each user has count=3!
    assert np.all(outer_res.features["oh__matured_count"].to_numpy() == 3.0)

    # Check exact LOO peer mean along users.region_id on InnerSplit (boundary Apr 1):
    # Region 10 has users {1, 2}. Latest matured outcomes as of Apr 1 are Mar 1: user 1 -> 0.0, user 2 -> 1.0.
    # For user 1, LOO peer in region 10 is ONLY user 2 => cnt=1, mean=1.0!
    # For user 2, LOO peer in region 10 is ONLY user 1 => cnt=1, mean=0.0!
    reg_cnt = "oh__peer_users_user_id_region_id__cnt"
    reg_mean = "oh__peer_users_user_id_region_id__mean"
    assert inner_res.features.loc[0, reg_cnt] == 1.0
    assert np.isclose(inner_res.features.loc[0, reg_mean], 1.0)
    assert inner_res.features.loc[1, reg_cnt] == 1.0
    assert np.isclose(inner_res.features.loc[1, reg_mean], 0.0)


def test_outcome_history_passes_verify_no_future_leakage_canary():
    """Full canary: injecting future rows at cutoff, +1s, +1d, +15d and hard truncation must be bit-identical."""
    tables, time_columns, primary_keys, foreign_keys, labels = _make_synthetic_relational_world()

    examples = pd.DataFrame(
        {
            "row_id": np.arange(8, dtype=np.int64),
            "user_id": [1, 2, 3, 4, 1, 2, 3, 4],
            "seed_time": pd.to_datetime(
                [
                    "2023-04-01",
                    "2023-04-01",
                    "2023-04-01",
                    "2023-04-01",
                    "2023-05-15",
                    "2023-05-15",
                    "2023-05-15",
                    "2023-05-15",
                ]
            ),
        }
    )

    res = build_outcome_history_features(
        examples,
        tables,
        labels,
        horizon_timedelta=pd.Timedelta(days=30),
        cutoff_column="seed_time",
        entity_col="user_id",
        target_col="y",
        time_columns=time_columns,
        entity_table="users",
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
        visible_cutoff=pd.Timestamp("2023-05-15"),
    )

    canary = verify_no_future_leakage(
        lambda sub, tbls: apply_outcome_history_plan(res.plan, sub, tbls, labels),
        examples,
        tables,
        cutoff_column="seed_time",
        time_columns=time_columns,
        entity_key="user_id",
        entity_table="users",
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
        n_entities=10,
        raise_on_fail=True,
    )
    assert canary.passed is True
    assert canary.changed_columns == []
    assert canary.planted_rows > 0


def test_outcome_history_handles_missing_or_zero_horizon_safely():
    """Returns empty feature frame (only row_id) without error when horizon is None or <= 0."""
    tables, time_columns, primary_keys, foreign_keys, labels = _make_synthetic_relational_world()
    examples = labels[["user_id", "seed_time"]].copy()
    examples.insert(0, "row_id", np.arange(len(examples), dtype=np.int64))

    for bad_h in (None, pd.Timedelta(0), pd.Timedelta(days=-5)):
        res = build_outcome_history_features(
            examples,
            tables,
            labels,
            horizon_timedelta=bad_h,
            cutoff_column="seed_time",
            entity_col="user_id",
            target_col="y",
            time_columns=time_columns,
            entity_table="users",
            primary_keys=primary_keys,
            foreign_keys=foreign_keys,
        )
        assert list(res.features.columns) == ["row_id"]
        assert len(res.features) == len(examples)


def test_outcome_history_timeless_entity_and_peer_tables():
    """Verify timeless entity/peer links (TIMESTAMP '-infinity') resolve LOO peer means cleanly."""
    tables, _, primary_keys, foreign_keys, labels = _make_synthetic_relational_world()
    query = pd.DataFrame(
        {
            "row_id": [0, 1],
            "user_id": [1, 2],
            "seed_time": pd.to_datetime(["2023-04-01", "2023-04-01"]),
        }
    )
    res = build_outcome_history_features(
        query,
        tables,
        labels,
        horizon_timedelta=pd.Timedelta(days=30),
        cutoff_column="seed_time",
        entity_col="user_id",
        target_col="y",
        time_columns={},
        entity_table="users",
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
        visible_cutoff=pd.Timestamp("2023-04-01"),
    )
    reg_mean = "oh__peer_users_user_id_region_id__mean"
    assert np.isclose(res.features.loc[0, reg_mean], 1.0)
    assert np.isclose(res.features.loc[1, reg_mean], 0.0)
