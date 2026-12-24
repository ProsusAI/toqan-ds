# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Bit-exact invariance & memory-layout unit tests for v0.1.0 DFS v3 and outcome history."""

from __future__ import annotations

import os
import tempfile
import warnings

import numpy as np
import pandas as pd

import toqan_ds.dfs_v3 as dfs_v3
from toqan_ds.dfs import (
    _profile_table_columns,
    apply_dfs_plan,
    build_dfs_features,
)
from toqan_ds.dfs_v3 import (
    _compile_dfs_v3_steps,
    _compute_drop_schedule,
    _execute_dfs_v3_sql,
    _sample_pre_cutoff,
    clean_dfs_v3_features,
)
from toqan_ds.outcome_history import (
    _open_duckdb,
    apply_outcome_history_plan,
    build_outcome_history_features,
)
from toqan_ds.verify import verify_no_future_leakage
from toqan_ds.world import Snapshot, infer_snapshot_spec


def _assert_bit_exact_frames(
    got: pd.DataFrame, ref: pd.DataFrame, *, label: str = "", rtol: float = 0.0
) -> None:
    """Compare frames exactly, or within ``rtol`` for sums whose order depends on DuckDB threads."""
    assert list(got.columns) == list(ref.columns), f"{label}: column mismatch"
    assert len(got) == len(ref), f"{label}: row count mismatch"
    assert np.array_equal(got["row_id"].to_numpy(), ref["row_id"].to_numpy()), f"{label}: row_id order mismatch"
    for col in ref.columns[1:]:
        sg, sr = got[col], ref[col]
        if pd.api.types.is_numeric_dtype(sr):
            assert sg.dtype == sr.dtype, f"{label}.{col}: dtype {sg.dtype} != {sr.dtype}"
            if rtol > 0.0:
                np.testing.assert_allclose(
                    sg.to_numpy(), sr.to_numpy(), rtol=rtol, atol=0.0, err_msg=f"{label}.{col}"
                )
                continue
            assert np.array_equal(sg.to_numpy(), sr.to_numpy(), equal_nan=True), (
                f"{label}.{col}: numeric values are not bit-identical"
            )
        else:
            vg = [None if pd.isna(x) else str(x) for x in sg.tolist()]
            vr = [None if pd.isna(x) else str(x) for x in sr.tolist()]
            assert vg == vr, f"{label}.{col}: string/object values differ"


def _make_bipartite_with_nat_and_unsorted_row_ids(seed: int = 101):
    rng = np.random.default_rng(seed)
    n_u, n_i, n_o = 36, 18, 500
    users = pd.DataFrame({
        "user_id": np.arange(1, n_u + 1, dtype=np.int64),
        "segment": rng.choice(["Gold", "Silver", "Bronze", "VIP"], size=n_u),
        "signup_date": pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 365, size=n_u), unit="D"),
        "tags": [["a", "b"] if i % 2 == 0 else ["c"] for i in range(n_u)],
        "score_u": np.round(rng.uniform(0.0, 100.0, size=n_u), 3),
        "active_flag": [i % 2 == 0 for i in range(n_u)],
    })
    items = pd.DataFrame({
        "item_id": np.arange(1, n_i + 1, dtype=np.int64),
        "price": np.round(rng.uniform(5.0, 250.0, size=n_i), 2),
        "dept": rng.choice(["Home", "Tech", "Books"], size=n_i),
    })
    base_ts = pd.Timestamp("2022-01-01")
    orders = pd.DataFrame({
        "order_id": np.arange(1, n_o + 1, dtype=np.int64),
        "user_id": rng.integers(1, n_u + 1, size=n_o, dtype=np.int64),
        "item_id": rng.integers(1, n_i + 1, size=n_o, dtype=np.int64),
        "order_ts": [base_ts + pd.Timedelta(hours=int(h)) for h in rng.integers(0, 24 * 800, size=n_o)],
        "spend": np.round(rng.uniform(1.0, 500.0, size=n_o), 3),
        "qty": rng.integers(1, 6, size=n_o).astype(np.float64),
        "channel": rng.choice(["web", "app", "store"], size=n_o),
        "is_promo": rng.integers(0, 2, size=n_o),
    })
    cutoffs = pd.to_datetime(["2023-06-01", "2023-09-01", "2023-12-01", "2024-03-01"])
    rows = []
    rid = 1000
    for c in cutoffs:
        for uid in range(1, n_u + 1):
            rows.append({"row_id": rid, "user_id": uid, "cutoff": c})
            rid += 1
    for uid in [1, 5, 10, n_u]:
        rows.append({"row_id": rid, "user_id": uid, "cutoff": pd.NaT})
        rid += 1
    ex = pd.DataFrame(rows)
    ex = ex.iloc[rng.permutation(len(ex))].reset_index(drop=True)
    return ex, {"users": users, "items": items, "orders": orders}, {"orders": "order_ts"}, ["user_id"]


def _make_wide_numeric_child(n_num_cols: int = 32, seed: int = 202):
    rng = np.random.default_rng(seed)
    n_u, n_e = 24, 300
    users = pd.DataFrame({
        "user_id": np.arange(1, n_u + 1, dtype=np.int64),
        "grp": rng.choice(["A", "B", "C"], size=n_u),
    })
    ev: dict[str, object] = {
        "ev_id": np.arange(1, n_e + 1, dtype=np.int64),
        "user_id": rng.integers(1, n_u + 1, size=n_e, dtype=np.int64),
        "ev_ts": [pd.Timestamp("2023-01-01") + pd.Timedelta(hours=int(h)) for h in rng.integers(0, 24 * 400, size=n_e)],
        "kind": rng.choice(["k1", "k2", "k3"], size=n_e),
        "flag": rng.integers(0, 2, size=n_e),
    }
    for j in range(n_num_cols):
        vals = rng.normal(loc=float(j), scale=5.0, size=n_e)
        if j % 5 == 0:
            vals[rng.random(n_e) < 0.25] = np.nan
        ev[f"num_{j:02d}"] = vals
    events = pd.DataFrame(ev)
    cutoffs = pd.to_datetime(["2023-08-01", "2023-11-01", "2024-02-01"])
    rows = [{"row_id": i, "user_id": (i % n_u) + 1, "cutoff": cutoffs[i // n_u]} for i in range(n_u * len(cutoffs))]
    ex = pd.DataFrame(rows)
    return ex, {"users": users, "events": events}, {"events": "ev_ts"}, ["user_id"]


def _make_static_graph_multi_cutoff(n_cutoffs: int = 20, seed: int = 303):
    rng = np.random.default_rng(seed)
    n_u = 20
    users = pd.DataFrame({
        "user_id": np.arange(1, n_u + 1, dtype=np.int64),
        "tier": rng.choice(["t1", "t2"], size=n_u),
    })
    edges = []
    for u in range(1, n_u + 1):
        nbrs = rng.choice(np.arange(1, n_u + 1), size=4, replace=False)
        for v in nbrs:
            if u != v:
                edges.append({"src_user": u, "dst_user": int(v)})
    friends = pd.DataFrame(edges)
    n_act = 400
    actions = pd.DataFrame({
        "act_id": np.arange(1, n_act + 1, dtype=np.int64),
        "user_id": rng.integers(1, n_u + 1, size=n_act, dtype=np.int64),
        "act_ts": [pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(d)) for d in rng.integers(0, 360, size=n_act)],
        "act_type": rng.choice(["click", "like", "share"], size=n_act),
        "val": rng.uniform(0.0, 10.0, size=n_act),
    })
    cutoffs = [pd.Timestamp("2023-07-01") + pd.Timedelta(days=7 * k) for k in range(n_cutoffs)]
    rows = []
    rid = 0
    for c in cutoffs:
        for u in range(1, 9):
            rows.append({"row_id": rid, "user_id": u, "cutoff": c})
            rid += 1
    ex = pd.DataFrame(rows)
    tables = {"users": users, "friends": friends, "actions": actions}
    pks = {"users": "user_id", "actions": "act_id"}
    fks = {"friends": {"src_user": "users", "dst_user": "users"}, "actions": {"user_id": "users"}}
    return ex, tables, {"actions": "act_ts"}, ["user_id"], "users", pks, fks


def test_dfs_v3_batching_nat_unsorted_row_id_and_float32_sql_parity(monkeypatch):
    """Multi-batch == single-batch bit-exact (with NaT + unsorted row_id), and SQL FLOAT matches numpy float32."""
    ex, tables, tc, kc = _make_bipartite_with_nat_and_unsorted_row_ids()
    train_count = 90

    res_single_f32 = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        train_count=train_count,
        preset="v3",
        float32_output=True,
        threads=2,
    )
    res_single_f64 = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        train_count=train_count,
        preset="v3",
        float32_output=False,
        threads=2,
    )

    # Force multi-cutoff batching with tiny thresholds
    monkeypatch.setattr(dfs_v3, "V3_MAX_BATCH_EXAMPLE_ROWS", 32)
    monkeypatch.setattr(dfs_v3, "V3_CUTOFF_BATCH_SIZE", 2)
    res_batched_f32 = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        train_count=train_count,
        preset="v3",
        float32_output=True,
        threads=2,
    )
    res_batched_f64 = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        train_count=train_count,
        preset="v3",
        float32_output=False,
        threads=2,
    )

    # Two separate runs add the same decay terms in a thread-dependent order. The largest difference
    # seen over 25 repeats was 3e-15 relative, so allow 1e-12 in float64 and one float32 rounding step.
    _assert_bit_exact_frames(
        res_batched_f32.features, res_single_f32.features, label="batched_vs_single_f32", rtol=1.2e-7
    )
    _assert_bit_exact_frames(
        res_batched_f64.features, res_single_f64.features, label="batched_vs_single_f64", rtol=1e-12
    )

    # Verify SQL FLOAT clip+cast matches numpy float64 -> float32 clip+cast bit-for-bit on shared columns
    f32_max = np.float64(np.finfo(np.float32).max) * 0.99
    shared = [c for c in res_single_f32.features.columns[1:] if c in res_single_f64.features.columns]
    assert len(shared) > 50
    for col in shared:
        s32 = res_single_f32.features[col]
        s64 = res_single_f64.features[col]
        if pd.api.types.is_numeric_dtype(s64):
            assert s32.dtype == np.float32
            assert s64.dtype == np.float64
            arr64 = s64.to_numpy(dtype=np.float64)
            expected = np.clip(arr64, -f32_max, f32_max).astype(np.float32)
            assert np.array_equal(s32.to_numpy(), expected, equal_nan=True), f"SQL FLOAT mismatch in {col}"


def test_dfs_v3_wide_numeric_chunking_parity_and_single_float_block(monkeypatch):
    """Wide (>24 numeric cols) child table chunks into a0_n0/a0_n1 bit-identically and yields 1 FloatBlock."""
    ex, tables, tc, kc = _make_wide_numeric_child(n_num_cols=32)

    res_chunked = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        train_count=48,
        preset="v3",
        float32_output=True,
        threads=2,
    )
    steps_chunked, _, _ = _compile_dfs_v3_steps(res_chunked.plan, float32_output=True, include_pos=True)
    step_names = [name for name, _ in steps_chunked]
    assert "a0_n0" in step_names and "a0_n1" in step_names

    # Verify raw execution returns ONE single contiguous float32 block (no 800-block fragmentation!)
    snap = Snapshot(infer_snapshot_spec(tables, tc, key_columns=kc), dict(tables))
    ex_keyed = pd.DataFrame({
        "row_id": ex["row_id"].to_numpy(),
        "user_id": ex["user_id"].to_numpy(),
        "seed_time": pd.to_datetime(ex["cutoff"]),
    })
    raw = _execute_dfs_v3_sql(snap, ex_keyed, res_chunked.plan, threads=2, float32_output=True)
    f32_blocks = [b for b in raw._mgr.blocks if b.dtype == np.float32]
    assert len(f32_blocks) == 1, f"Expected 1 contiguous float32 block, got {len(f32_blocks)}"
    assert raw.shape[1] > 500
    assert len(raw._mgr.blocks) <= 10, f"Fragmented raw blocks: {len(raw._mgr.blocks)}"

    # Compare against unchunked threshold (1000) -> must be 100% bit-identical!
    monkeypatch.setattr(dfs_v3, "V3_MAX_AGG_NUM_COLS_PER_STEP", 1000)
    res_unchunked = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        train_count=48,
        preset="v3",
        float32_output=True,
        threads=2,
    )
    steps_unchunked, _, _ = _compile_dfs_v3_steps(res_unchunked.plan, float32_output=True, include_pos=True)
    assert all(not name.startswith("a0_n") for name, _ in steps_unchunked)
    _assert_bit_exact_frames(res_chunked.features, res_unchunked.features, label="wide_chunked_vs_unchunked")


def test_dfs_v3_static_graph_cutoff_batching_and_drop_schedule(monkeypatch):
    """Static graph with >16 cutoffs triggers cutoff batching automatically and matches unbatched bit-for-bit."""
    ex, tables, tc, kc, et, pks, fks = _make_static_graph_multi_cutoff(n_cutoffs=20)
    assert len(ex) < dfs_v3.V3_MAX_BATCH_EXAMPLE_ROWS

    batch_calls: list[int] = []
    orig_runner = dfs_v3._run_stepped_batch

    def _counting_runner(*args, **kwargs):
        batch_calls.append(1)
        return orig_runner(*args, **kwargs)

    monkeypatch.setattr(dfs_v3, "_run_stepped_batch", _counting_runner)
    res_batched = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        entity_table=et,
        primary_keys=pks,
        foreign_keys=fks,
        train_count=100,
        preset="v3",
        float32_output=True,
        threads=2,
    )
    assert len(batch_calls) == 2, f"Expected 2 cutoff batches for 20 cutoffs, got {len(batch_calls)}"

    # Compare against unbatched (raise V3_CUTOFF_BATCH_SIZE > 20)
    batch_calls.clear()
    monkeypatch.setattr(dfs_v3, "V3_CUTOFF_BATCH_SIZE", 64)
    res_unbatched = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        entity_table=et,
        primary_keys=pks,
        foreign_keys=fks,
        train_count=100,
        preset="v3",
        float32_output=True,
        threads=2,
    )
    assert len(batch_calls) == 1
    _assert_bit_exact_frames(res_batched.features, res_unbatched.features, label="static_graph_batched")

    # Verify liveness drop schedule immediately drops dead intermediates and single-batch streams
    steps, final_sql, _ = _compile_dfs_v3_steps(res_batched.plan, float32_output=True, include_pos=True)
    drop_after_step, drop_after_final = _compute_drop_schedule(
        steps,
        final_sql,
        droppable_streams=["__macro_stream_0", "__sg_stream_0_0"],
    )
    early_drops = {t for grp in drop_after_step for t in grp}
    for dead_interm in ("seeds", "sge_0", "sg_sk_0", "sgnp_0_0", "__macro_stream_0", "__sg_stream_0_0"):
        assert dead_interm in early_drops, f"{dead_interm} should drop before final_sql"
    assert "ex" in drop_after_final


def test_apply_dfs_v3_plan_prunes_dropped_columns_and_keeps_single_float_block():
    """apply_dfs_v3_plan passes keep_columns to prune unused steps/joins, returns 1 FloatBlock, and is bit-exact."""
    ex, tables, tc, kc = _make_wide_numeric_child(n_num_cols=32)
    res = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tc,
        key_columns=kc,
        train_count=48,
        preset="v3",
        float32_output=True,
        threads=2,
    )
    # Keep only features from chunk 0 (num_00) so chunk 1 (a0_n1) should be pruned completely
    kept_subset = [c for c in res.plan["kept_columns"] if "num_00" in c]
    dropped = [c for c in res.plan["kept_columns"] if c not in set(kept_subset)]
    assert len(kept_subset) >= 5

    pruned_steps, _, _ = _compile_dfs_v3_steps(
        res.plan,
        float32_output=True,
        keep_columns=set(kept_subset),
        include_pos=True,
    )
    pruned_step_names = {name for name, _ in pruned_steps}
    assert "a0_n0" in pruned_step_names
    assert "a0_n1" not in pruned_step_names

    replayed = apply_dfs_plan(res.plan, ex, tables, dropped_columns=dropped, threads=2)
    expected = res.features[["row_id", *kept_subset]]
    _assert_bit_exact_frames(replayed, expected, label="apply_pruned_replay")

    f32_blocks = [b for b in replayed._mgr.blocks if b.dtype == np.float32]
    assert len(f32_blocks) == 1, f"Expected 1 float32 block on replay, got {len(f32_blocks)}"


def test_clean_dfs_v3_features_zero_copy_and_no_warnings(monkeypatch):
    """clean_dfs_v3_features avoids full-matrix copy on majority-keep and emits zero pandas warnings."""
    rng = np.random.default_rng(77)
    n, k = 300, 40
    kn = rng.standard_normal((k, n)).astype(np.float32)
    # Make col 0 constant and col 1 all-null, col 2 exact duplicate of col 3
    kn[0, :] = 1.0
    kn[1, :] = np.nan
    kn[2, :] = kn[3, :] * 2.0 + 5.0
    df = pd.DataFrame(kn.T, columns=[f"feat_{i:02d}" for i in range(k)], copy=False)
    df.insert(0, "row_id", np.arange(n, dtype=np.int64))

    monkeypatch.setattr(dfs_v3, "V3_CORR_SAMPLE", 100)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cleaned, dropped = clean_dfs_v3_features(df, train_count=200, max_features=None, seed=0)
    assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert dropped["feat_00"] == "constant-in-train"
    assert dropped["feat_01"] == "all-null-in-train"
    assert any(v.startswith("correlated>") for v in dropped.values())
    # Majority of columns kept -> zero-copy view shares underlying float32 buffer!
    assert any(np.shares_memory(kn, b.values) for b in cleaned._mgr.blocks)

    # Compact budget (<= 50% kept) produces a compact single-FloatBlock frame
    compact, _ = clean_dfs_v3_features(df, train_count=200, max_features=10, seed=0)
    assert compact.shape == (n, 11)
    assert len([b for b in compact._mgr.blocks if b.dtype == np.float32]) == 1


def test_subsample_before_timestamp_masking_bit_exact():
    """_sample_pre_cutoff & _profile_table_columns produce identical row slices to mask-then-subsample."""
    rng = np.random.default_rng(55)
    n = 5000
    ts = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 400, size=n), unit="D")
    frame = pd.DataFrame({
        "id": np.arange(n, dtype=np.int64),
        "t": ts,
        "x": rng.normal(size=n),
        "cat": rng.choice(["a", "b", "c"], size=n),
    })
    cutoff = pd.Timestamp("2023-08-01")
    got = _sample_pre_cutoff(frame, "t", cutoff, max_rows=200)
    ref_full = frame[frame["t"] < cutoff]
    ref = ref_full.iloc[(np.arange(200) * len(ref_full)) // 200]
    assert got.equals(ref)

    types = _profile_table_columns(frame, reserved={"id", "t"}, time_col="t", cutoff=cutoff)
    assert types == {"x": "number", "cat": "category"}


def test_outcome_history_duckdb_spill_config_cohorts_and_leakage_canary():
    """Outcome history configures preserve_insertion_order=false, cleans spill temp dir, and preserves exact parity."""
    con, tmp_ctx = _open_duckdb(threads=2, memory_limit=None, temp_directory=None)
    assert tmp_ctx is not None
    spill_path = tmp_ctx.name
    try:
        val = con.execute("SELECT current_setting('preserve_insertion_order')").fetchone()[0]
        assert str(val).lower() == "false"
        tdir = con.execute("SELECT current_setting('temp_directory')").fetchone()[0]
        assert tdir == spill_path
    finally:
        con.close()
        tmp_ctx.cleanup()

    rng = np.random.default_rng(404)
    users = pd.DataFrame({
        "user_id": [1, 2, 3, 4, 5, 6],
        "region_id": [10, 10, 10, 20, 20, 20],
        "signup_ts": pd.to_datetime(["2023-01-01"] * 6),
    })
    regions = pd.DataFrame({"region_id": [10, 20], "name": ["N", "S"]})
    clubs = pd.DataFrame({"club_id": [100, 200], "name": ["A", "B"]})
    memberships = pd.DataFrame({
        "mem_id": [1, 2, 3, 4, 5, 6, 7],
        "user_id": [1, 2, 3, 4, 5, 6, 1],
        "club_id": [100, 100, 200, 200, 100, 200, 200],
        "joined_at": pd.to_datetime(["2023-01-05"] * 6 + ["2023-03-10"]),
    })
    tables = {"users": users, "regions": regions, "clubs": clubs, "memberships": memberships}
    tcols = {"users": "signup_ts", "memberships": "joined_at"}
    pks = {"users": "user_id", "regions": "region_id", "clubs": "club_id", "memberships": "mem_id"}
    fks = {"users": {"region_id": "regions"}, "memberships": {"user_id": "users", "club_id": "clubs"}}

    dates = pd.to_datetime(["2023-02-01", "2023-03-01", "2023-04-01", "2023-05-01"])
    labels = pd.DataFrame([
        {"user_id": u, "seed_time": d, "y": float(rng.integers(0, 2))}
        for d in dates
        for u in range(1, 7)
    ])
    ex = labels[["user_id", "seed_time"]].copy()
    ex.insert(0, "row_id", np.arange(500, 500 + len(ex), dtype=np.int64))
    ex_shuffled = ex.iloc[rng.permutation(len(ex))].reset_index(drop=True)

    for stationary in (True, False):
        res_sorted = build_outcome_history_features(
            ex,
            tables,
            labels,
            horizon_timedelta=pd.Timedelta(days=30),
            cutoff_column="seed_time",
            entity_col="user_id",
            target_col="y",
            time_columns=tcols,
            entity_table="users",
            primary_keys=pks,
            foreign_keys=fks,
            visible_cutoff=pd.Timestamp("2023-05-15"),
            stationary_only=stationary,
            threads=2,
        )
        res_shuffled = build_outcome_history_features(
            ex_shuffled,
            tables,
            labels,
            horizon_timedelta=pd.Timedelta(days=30),
            cutoff_column="seed_time",
            entity_col="user_id",
            target_col="y",
            time_columns=tcols,
            entity_table="users",
            primary_keys=pks,
            foreign_keys=fks,
            visible_cutoff=pd.Timestamp("2023-05-15"),
            stationary_only=stationary,
            threads=2,
        )
        # Re-align shuffled output by row_id -> must match sorted output bit-for-bit!
        realigned = res_shuffled.features.set_index("row_id").reindex(ex["row_id"]).reset_index()
        _assert_bit_exact_frames(realigned, res_sorted.features, label=f"oh_stationary={stationary}")

        replayed = apply_outcome_history_plan(res_shuffled.plan, ex_shuffled, tables, labels, threads=2)
        _assert_bit_exact_frames(replayed, res_shuffled.features, label=f"oh_replay_stationary={stationary}")

    # Strict temporal leakage canary
    res_canary = build_outcome_history_features(
        ex,
        tables,
        labels,
        horizon_timedelta=pd.Timedelta(days=30),
        cutoff_column="seed_time",
        entity_col="user_id",
        target_col="y",
        time_columns=tcols,
        entity_table="users",
        primary_keys=pks,
        foreign_keys=fks,
        visible_cutoff=pd.Timestamp("2023-05-15"),
        stationary_only=True,
        threads=2,
    )
    canary = verify_no_future_leakage(
        lambda sub, tbls: apply_outcome_history_plan(res_canary.plan, sub, tbls, labels, threads=2),
        ex,
        tables,
        cutoff_column="seed_time",
        time_columns=tcols,
        entity_key="user_id",
        entity_table="users",
        primary_keys=pks,
        foreign_keys=fks,
        raise_on_fail=True,
    )
    assert canary.passed is True
    assert canary.changed_columns == []


def test_default_memory_limit_cgroup_v2_and_v1(tmp_path, monkeypatch):
    """_default_memory_limit respects Linux cgroup v2/v1 caps and ignores sentinels."""
    gib = 1024 * 1024 * 1024
    host_bytes = 256 * gib
    page_size = 4096

    def fake_sysconf(name: str) -> int:
        if name == "SC_PHYS_PAGES":
            return host_bytes // page_size
        if name == "SC_PAGE_SIZE":
            return page_size
        raise ValueError(name)

    monkeypatch.setattr(os, "sysconf", fake_sysconf)

    v2 = tmp_path / "memory.max"
    v1 = tmp_path / "memory.limit_in_bytes"
    missing = tmp_path / "nonexistent"

    # 1) cgroup v2 smaller than host RAM -> 60% of 32 GiB = 19660 MiB
    v2.write_text(f"{32 * gib}\n", encoding="utf-8")
    assert dfs_v3._default_memory_limit(cgroup_v2_path=v2, cgroup_v1_path=missing) == f"{int((32 * gib * 0.60) // (1024 * 1024))}MiB"

    # 2) cgroup v2 == "max" and v1 absent -> falls back to 60% of host RAM (256 GiB)
    v2.write_text("max\n", encoding="utf-8")
    expected_host = f"{int((host_bytes * 0.60) // (1024 * 1024))}MiB"
    assert dfs_v3._default_memory_limit(cgroup_v2_path=v2, cgroup_v1_path=missing) == expected_host

    # 3) cgroup v2 == "max", cgroup v1 smaller than host RAM -> 60% of 16 GiB
    v1.write_text(f"{16 * gib}\n", encoding="utf-8")
    assert dfs_v3._default_memory_limit(cgroup_v2_path=v2, cgroup_v1_path=v1) == f"{int((16 * gib * 0.60) // (1024 * 1024))}MiB"

    # 4) cgroup v1 huge sentinel (>= 1 << 60) -> ignored, falls back to host RAM
    v1.write_text("9223372036854771712\n", encoding="utf-8")
    assert dfs_v3._read_cgroup_memory_limit_bytes(v2_path=missing, v1_path=v1) is None
    assert dfs_v3._default_memory_limit(cgroup_v2_path=missing, cgroup_v1_path=v1) == expected_host

    # 5) cgroup v2 larger than host RAM -> min(host, cgroup) == host RAM
    v2.write_text(f"{512 * gib}\n", encoding="utf-8")
    assert dfs_v3._default_memory_limit(cgroup_v2_path=v2, cgroup_v1_path=missing) == expected_host

    # 6) os.sysconf unavailable -> uses cgroup if valid, else falls back to "8GiB"
    def failing_sysconf(name: str) -> int:
        raise OSError("unavailable")

    monkeypatch.setattr(os, "sysconf", failing_sysconf)
    v2.write_text(f"{10 * gib}\n", encoding="utf-8")
    assert dfs_v3._default_memory_limit(cgroup_v2_path=v2, cgroup_v1_path=missing) == f"{int((10 * gib * 0.60) // (1024 * 1024))}MiB"
    assert dfs_v3._default_memory_limit(cgroup_v2_path=missing, cgroup_v1_path=v1) == "8GiB"


def test_temp_directory_cleanup_and_bit_exact_invariance(tmp_path, monkeypatch):
    """Explicit temp_directory works across dfs_v3, outcome_history, text_features, and pipeline with zero leftovers."""
    from toqan_ds.pipeline import DataScientist
    from toqan_ds.text_features import apply_text_plan, build_text_features

    # 1) _open_duckdb sets cgroup-aware default memory_limit & isolated subdir inside temp_directory
    oh_spill = tmp_path / "oh_spill"
    con, tmp_ctx = _open_duckdb(threads=2, memory_limit=None, temp_directory=oh_spill)
    try:
        tdir = con.execute("SELECT current_setting('temp_directory')").fetchone()[0]
        assert tdir == tmp_ctx.name
        assert oh_spill in (tmp_path / "oh_spill", tmp_path)
        assert os.path.dirname(tdir) == str(oh_spill)
        mlim = con.execute("SELECT current_setting('memory_limit')").fetchone()[0]
        assert mlim  # explicitly populated from _default_memory_limit()
    finally:
        con.close()
        tmp_ctx.cleanup()
    assert list(oh_spill.iterdir()) == []

    # 2) TMPDIR honored automatically when temp_directory is None
    env_tmp = tmp_path / "env_tmpdir"
    env_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(env_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    spill_ctx = dfs_v3._make_temp_spill_dir(None, prefix="toqan_env_")
    try:
        assert os.path.dirname(spill_ctx.name) == str(env_tmp)
    finally:
        spill_ctx.cleanup()
    assert list(env_tmp.iterdir()) == []

    # 3) DFS v3 build & replay with Path temp_directory -> bit-identical + zero leftover files
    ex, tables, tcols, keys = _make_bipartite_with_nat_and_unsorted_row_ids(seed=777)
    n_tr = len(ex) // 2
    dfs_spill = tmp_path / "dfs_spill"
    ref_dfs = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tcols,
        key_columns=keys,
        train_count=n_tr,
        threads=2,
        preset="v3",
    )
    custom_dfs = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns=tcols,
        key_columns=keys,
        train_count=n_tr,
        threads=2,
        preset="v3",
        temp_directory=dfs_spill,
    )
    assert list(dfs_spill.iterdir()) == []
    _assert_bit_exact_frames(custom_dfs.features, ref_dfs.features, label="dfs_v3_temp_dir")

    replayed_dfs = apply_dfs_plan(custom_dfs.plan, ex, tables, threads=2, temp_directory=dfs_spill)
    assert list(dfs_spill.iterdir()) == []
    _assert_bit_exact_frames(replayed_dfs, ref_dfs.features, label="dfs_v3_replay_temp_dir")

    # 4) Outcome history build & replay with temp_directory -> bit-identical + zero leftover files
    rng = np.random.default_rng(778)
    users_oh = pd.DataFrame({
        "user_id": [1, 2, 3, 4],
        "region_id": [10, 10, 20, 20],
        "signup_ts": pd.to_datetime(["2023-01-01"] * 4),
    })
    regions_oh = pd.DataFrame({"region_id": [10, 20], "name": ["N", "S"]})
    dates_oh = pd.to_datetime(["2023-02-01", "2023-03-01", "2023-04-01"])
    labels_oh = pd.DataFrame([
        {"user_id": u, "seed_time": d, "y": float(rng.integers(0, 2))}
        for d in dates_oh
        for u in range(1, 5)
    ])
    ex_oh = labels_oh[["user_id", "seed_time"]].copy()
    ex_oh.insert(0, "row_id", np.arange(len(ex_oh), dtype=np.int64))
    oh_tables = {"users": users_oh, "regions": regions_oh}
    oh_kw = dict(
        horizon_timedelta=pd.Timedelta(days=20),
        cutoff_column="seed_time",
        entity_col="user_id",
        target_col="y",
        time_columns={"users": "signup_ts"},
        entity_table="users",
        primary_keys={"users": "user_id", "regions": "region_id"},
        foreign_keys={"users": {"region_id": "regions"}},
        visible_cutoff=pd.Timestamp("2023-04-15"),
        threads=2,
    )
    ref_oh = build_outcome_history_features(ex_oh, oh_tables, labels_oh, **oh_kw)
    custom_oh = build_outcome_history_features(
        ex_oh, oh_tables, labels_oh, temp_directory=oh_spill, **oh_kw
    )
    assert list(oh_spill.iterdir()) == []
    _assert_bit_exact_frames(custom_oh.features, ref_oh.features, label="oh_temp_dir")
    replayed_oh = apply_outcome_history_plan(
        custom_oh.plan, ex_oh, oh_tables, labels_oh, threads=2, temp_directory=oh_spill
    )
    assert list(oh_spill.iterdir()) == []
    _assert_bit_exact_frames(replayed_oh, ref_oh.features, label="oh_replay_temp_dir")

    # 5) Text features build & replay with temp_directory -> bit-identical + zero leftover files
    txt_spill = tmp_path / "text_spill"
    rng_txt = np.random.default_rng(779)
    n_txt_ent = 40
    vocab_a = ["espresso dark roast coffee", "organic sourdough artisan bread", "green matcha herbal tea"]
    vocab_b = ["freshly roasted morning beans", "weekend bakery flour starter", "ceremonial spring leaf blend"]
    users_txt = pd.DataFrame({
        "user_id": np.arange(1, n_txt_ent + 1, dtype=np.int64),
        "bio": [f"{vocab_a[i % 3]} {vocab_b[(i // 3) % 3]} member {i}" for i in range(n_txt_ent)],
    })
    reviews_txt = pd.DataFrame({
        "rev_id": np.arange(1, 161, dtype=np.int64),
        "user_id": rng_txt.integers(1, n_txt_ent + 1, size=160, dtype=np.int64),
        "rev_ts": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng_txt.integers(0, 60, size=160), unit="D"),
        "body": [f"detailed customer review entry {i} about {vocab_a[i % 3]} and {vocab_b[(i // 2) % 3]}" for i in range(160)],
    })
    ex_txt = pd.DataFrame({
        "row_id": np.arange(n_txt_ent, dtype=np.int64),
        "user_id": np.arange(1, n_txt_ent + 1, dtype=np.int64),
        "cutoff": pd.to_datetime(["2023-03-01"] * n_txt_ent),
    })
    txt_tables = {"users": users_txt, "reviews": reviews_txt}
    ref_txt = build_text_features(
        ex_txt,
        txt_tables,
        cutoff_column="cutoff",
        time_columns={"reviews": "rev_ts"},
        key_columns=["user_id"],
        train_count=30,
        backend="tfidf",
        n_components=4,
        threads=2,
    )
    custom_txt = build_text_features(
        ex_txt,
        txt_tables,
        cutoff_column="cutoff",
        time_columns={"reviews": "rev_ts"},
        key_columns=["user_id"],
        train_count=30,
        backend="tfidf",
        n_components=4,
        threads=2,
        temp_directory=txt_spill,
    )
    assert len(custom_txt.features.columns) > 1
    assert txt_spill.exists() and list(txt_spill.iterdir()) == []
    _assert_bit_exact_frames(custom_txt.features, ref_txt.features, label="text_temp_dir")
    replayed_txt = apply_text_plan(
        custom_txt.plan, ex_txt, txt_tables, threads=2, temp_directory=txt_spill
    )
    assert list(txt_spill.iterdir()) == []
    _assert_bit_exact_frames(replayed_txt, ref_txt.features, label="text_replay_temp_dir")

    # 6) DataScientist pipeline forwards temp_directory & cleans up completely
    pipe_spill = tmp_path / "pipe_spill"
    ex_valid = ex[ex["cutoff"].notna()].reset_index(drop=True).copy()
    ex_valid["target"] = (ex_valid["user_id"] % 2).astype(int)
    tr_df = ex_valid.iloc[:60].reset_index(drop=True)
    te_df = ex_valid.iloc[60:90].reset_index(drop=True)
    ds_ref = DataScientist(task_kind="binary", verify_leakage=False, threads=2, seed=42)
    ds_ref.fit(
        tr_df,
        tables,
        target_column="target",
        cutoff_column="cutoff",
        time_columns=tcols,
        key_columns=keys,
    )
    ds_tmp = DataScientist(
        task_kind="binary",
        verify_leakage=False,
        threads=2,
        memory_limit="2GiB",
        temp_directory=pipe_spill,
        seed=42,
    )
    ds_tmp.fit(
        tr_df,
        tables,
        target_column="target",
        cutoff_column="cutoff",
        time_columns=tcols,
        key_columns=keys,
    )
    assert list(pipe_spill.iterdir()) == []
    X_ref = ds_ref.transform(te_df, tables)
    X_tmp = ds_tmp.transform(te_df, tables)
    assert list(pipe_spill.iterdir()) == []
    pd.testing.assert_frame_equal(X_tmp, X_ref, check_exact=True)

