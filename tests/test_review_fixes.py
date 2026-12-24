# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0
"""Regression tests for the v0.1.0 review fixes (leakage guards, pinning, robustness)."""

from __future__ import annotations

import hashlib
import os
import re

import numpy as np
import pandas as pd
import pytest

from toqan_ds import dfs_v3
from toqan_ds.dfs import apply_dfs_plan, build_dfs_features
from toqan_ds.fm_preprocess import RobustFMPreprocessor
from toqan_ds.legacy.event_sequence import (
    DEFAULT_PRIVACY,
    EventSequenceConfig,
    _redact_once,
    build_event_sequences,
    redact,
)
from toqan_ds.outcome_history import outcome_history_cache_key
from toqan_ds.text_features import apply_text_plan, build_text_features
from toqan_ds.verify import verify_no_future_leakage
from toqan_ds.world import Snapshot, infer_snapshot_spec


def test_large_graph_profiles_both_roles():
    # A broadcast view exercises the old size boundary without allocating millions of edges.
    links = pd.DataFrame(np.broadcast_to(0, (5_000_001, 2)), columns=["src", "dst"], copy=False)
    tables = {"nodes": pd.DataFrame({"id": [0]}), "edges": links,
              "events": pd.DataFrame({"node": [0], "ts": [pd.Timestamp("2024-01-01")]})}
    spec = infer_snapshot_spec(
        tables, {"events": "ts"}, primary_keys={"nodes": "id", "edges": None, "events": None},
        foreign_keys={"edges": {"src": "nodes", "dst": "nodes"}, "events": {"node": "nodes"}},
    )
    plans = dfs_v3._discover_static_graph_tables(
        Snapshot(spec, tables), entity_key="id", entity_table="nodes",
        last_train_cutoff=None, profile_fn=lambda *args, **kwargs: {},
    )
    assert {p["entity_fk"] for p in plans if p["neighbor_events"]} == {"src", "dst"}


def _build(fx, ex, **kw):
    return build_dfs_features(
        ex,
        fx["tables"],
        cutoff_column="cutoff",
        time_columns=fx["time_columns"],
        key_columns=fx["key_columns"],
        train_count=len(ex) // 2,
        **kw,
    )


def _examples(fx):
    ex = fx["examples"].drop(columns=["churn", "future_spend"]).copy()
    ex.insert(0, "row_id", np.arange(len(ex)))
    return ex


def test_dfs_v3_rejects_duplicate_row_ids(ecommerce_fixture):
    ex = _examples(ecommerce_fixture)
    ex["row_id"] = ex["row_id"] % 10  # same id across cutoffs would merge rows in SQL GROUP BY
    with pytest.raises(ValueError, match="unique example row_id"):
        _build(ecommerce_fixture, ex, preset="v3")


def test_dfs_v3_lookup_dates_at_or_after_cutoff_are_null(ecommerce_fixture):
    fx = dict(ecommerce_fixture)
    tables = dict(fx["tables"])
    cust = tables["customers"].copy()
    cust["last_seen"] = pd.Timestamp("2030-01-01")  # exported later than every cutoff
    cust.loc[cust.index[::2], "last_seen"] = pd.Timestamp("2022-06-01")
    tables["customers"] = cust
    fx["tables"] = tables
    feats = _build(fx, _examples(fx), preset="v3").features
    age_cols = [c for c in feats.columns if "age_days_last_seen" in c]
    for c in age_cols:
        vals = feats[c].to_numpy(dtype=float)
        assert np.all(np.isnan(vals) | (vals > 0)), c


def test_default_memory_limit_never_exceeds_small_cgroup(tmp_path, monkeypatch):
    gib = 1024**3
    monkeypatch.setattr(os, "sysconf", lambda n: {"SC_PHYS_PAGES": (64 * gib) // 4096, "SC_PAGE_SIZE": 4096}[n])
    v2 = tmp_path / "memory.max"
    v2.write_text(f"{512 * 1024 * 1024}\n", encoding="utf-8")
    limit = dfs_v3._default_memory_limit(cgroup_v2_path=v2, cgroup_v1_path=tmp_path / "missing")
    assert int(limit.removesuffix("MiB")) < 512


def test_v1_preset_lookup_uses_lookup_primary_key(ecommerce_fixture):
    fx = dict(ecommerce_fixture)
    tables = dict(fx["tables"])
    tables["customers"] = tables["customers"].rename(columns={"customer_id": "id"})
    fx["tables"] = tables
    res = _build(fx, _examples(fx), preset="v1", entity_table="customers", primary_keys={"customers": "id"})
    assert any(c.startswith("customers__") for c in res.features.columns)


def test_fm_preprocessor_unseen_categories_and_float32_overflow():
    tr = pd.DataFrame({"cat": ["a", "b", "a"] * 10, "num": [np.nan] * 30})
    te = pd.DataFrame({"cat": ["a", "zzz"], "num": [1e300, -1e300]})
    pre = RobustFMPreprocessor().fit(tr)
    out = pre.transform(te)
    assert out["cat"].iloc[0] == pre.transform(tr)["cat"].iloc[0]
    assert np.isnan(out["cat"].iloc[1])
    assert np.isfinite(out["num"].to_numpy()).all()


def test_outcome_history_cache_key_includes_time_columns_and_keys():
    base = {"entity_table": "users", "entity_col": "user_id", "target_col": "y", "horizon_ns": 1}
    k0 = outcome_history_cache_key(base)
    assert k0 != outcome_history_cache_key({**base, "time_columns": {"orders": "t2"}})
    assert k0 != outcome_history_cache_key({**base, "primary_keys": {"users": "uid"}})


def test_text_cap_keeps_eval_only_texts():
    n_ent = 40
    events = pd.DataFrame({
        "ev_id": np.arange(400),
        "ent_id": np.repeat(np.arange(1, n_ent + 1), 10),
        "ev_time": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.tile(np.arange(10), n_ent), unit="D"),
        "review": [f"unique customer review number {i} about delivery speed and packaging" for i in range(400)],
    })
    # train rows: entities 1-20, eval rows: entities 21-40 (their texts appear only in eval rows)
    ex = pd.DataFrame({"row_id": np.arange(n_ent), "ent_id": np.arange(1, n_ent + 1), "cutoff": pd.Timestamp("2024-02-01")})
    res = build_text_features(
        ex,
        {"events": events},
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        train_count=20,
        backend="tfidf",
        max_unique_texts=300,
    )
    has = [c for c in res.features.columns if c.endswith("has_text")]
    assert has, res.features.columns
    assert res.features[has[0]].iloc[20:].mean() > 0.5


def test_event_sequence_carry_columns_respect_cutoff():
    users = pd.DataFrame({
        "user_id": [1, 1],
        # future version listed first: keep="first" without a cutoff filter would carry it
        "updated_at": pd.to_datetime(["2024-06-01", "2024-01-01"]),
        "tier": ["gold_tier_future", "bronze_tier_past"],
    })
    orders = pd.DataFrame({"order_id": [1], "user_id": [1], "t": pd.to_datetime(["2024-01-10"]), "amount": [5.0]})
    ex = pd.DataFrame({"row_id": [0], "user_id": [1], "cutoff": pd.to_datetime(["2024-03-01"])})
    res = build_event_sequences(
        ex,
        {"users": users, "orders": orders},
        cutoff_column="cutoff",
        time_columns={"users": "updated_at", "orders": "t"},
        key_columns=["user_id"],
        entity_table="users",
        primary_keys={"users": "user_id"},
        config=EventSequenceConfig(carry_columns=("tier",)),
    )
    text = " ".join(map(str, res.frame.iloc[0].tolist()))
    assert "gold_tier_future" not in text
    assert "bronze_tier_past" in text


def test_redact_uuid_and_ipv4_but_not_versions():
    assert redact("id 3f2a9c1e-4b5d-4c3a-9e1f-0123456789ab") == "id [id]"
    assert redact("from 10.0.0.1") == "from [ip]"
    assert redact("v 1.2.3 costs 12.50") == "v 1.2.3 costs 12.50"


def test_redact_url_containing_ipv4_and_uuid():
    raw = "visit https://10.0.0.1/api/3f2a9c1e-4b5d-4c3a-9e1f-0123456789ab now"
    assert _redact_once(raw, DEFAULT_PRIVACY) == "visit [url] now"
    assert redact(raw) == "visit [url] now"


def test_text_cap_train_invariant_to_eval_and_keeps_eval_texts():
    n_train, n_eval = 20, 20
    n_ent = n_train + n_eval
    # Train entities (1..20) have 200 distinct reviews; eval entities (21..40) have 200 distinct reviews
    # plus extra repeated copies of a few train reviews to stress-test global frequency skew.
    train_reviews = [
        f"train customer review {i:03d} about delivery speed and packaging quality" for i in range(200)
    ]
    eval_reviews = [
        f"eval customer review {i:03d} about order freshness and courier punctuality" for i in range(200)
    ]
    ev_rows = []
    ev_id = 0
    for idx in range(200):
        ent = 1 + (idx // 10)
        ev_rows.append((ev_id, ent, pd.Timestamp("2024-01-01") + pd.Timedelta(days=idx % 10), train_reviews[idx]))
        ev_id += 1
    for idx in range(200):
        ent = n_train + 1 + (idx // 10)
        ev_rows.append((ev_id, ent, pd.Timestamp("2024-01-01") + pd.Timedelta(days=idx % 10), eval_reviews[idx]))
        ev_id += 1
    # Skew global counts using eval rows referencing tail train reviews
    for rep in range(5):
        for tail_i in range(180, 200):
            ent = n_train + 1 + (tail_i % n_eval)
            ev_rows.append(
                (ev_id, ent, pd.Timestamp("2024-01-12") + pd.Timedelta(days=rep), train_reviews[tail_i])
            )
            ev_id += 1

    events = pd.DataFrame(ev_rows, columns=["ev_id", "ent_id", "ev_time", "review"])
    ex_joint = pd.DataFrame({
        "row_id": np.arange(n_ent),
        "ent_id": np.arange(1, n_ent + 1),
        "cutoff": pd.Timestamp("2024-02-01"),
    })
    ex_train = ex_joint.iloc[:n_train].copy()

    def _hash_embed(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 12), dtype=np.float32)
        for i, txt in enumerate(texts):
            digest = hashlib.sha256(txt.encode("utf-8")).digest()
            vals = np.frombuffer(digest[:24], dtype=np.uint16).astype(np.float32)
            out[i] = (vals - 32768.0) / 1000.0
        return out

    # Test both regimes: cap < len(train_uniq) (120) and len(train_uniq) <= cap < len(all_uniq) (300)
    for cap in (120, 300):
        for kw in ({"backend": "tfidf"}, {"backend": "encode_fn", "encode_fn": _hash_embed}):
            res_tr = build_text_features(
                ex_train,
                {"events": events},
                cutoff_column="cutoff",
                time_columns={"events": "ev_time"},
                key_columns=["ent_id"],
                train_count=n_train,
                max_unique_texts=cap,
                **kw,
            )
            res_joint = build_text_features(
                ex_joint,
                {"events": events},
                cutoff_column="cutoff",
                time_columns={"events": "ev_time"},
                key_columns=["ent_id"],
                train_count=n_train,
                max_unique_texts=cap,
                **kw,
            )
            assert list(res_joint.features.columns) == list(res_tr.features.columns)
            for col in res_tr.features.columns:
                a = res_tr.features[col].to_numpy()
                b = res_joint.features[col].iloc[:n_train].to_numpy()
                assert np.array_equal(a, b, equal_nan=True), f"train row mutated on {col} (cap={cap}, {kw['backend']})"
            has_col = next(c for c in res_joint.features.columns if c.endswith("has_text"))
            assert res_joint.features[has_col].iloc[n_train:].eq(1).all()
            replay = {"encode_fn": _hash_embed} if "encode_fn" in kw else {}
            query = ex_joint.iloc[n_train:].copy()
            query.loc[40] = [40, 999, pd.Timestamp("2024-02-01")]
            batch = apply_text_plan(res_tr.plan, query, {"events": events}, **replay)
            for i in (0, n_eval - 1, n_eval):
                single = apply_text_plan(res_tr.plan, query.iloc[[i]], {"events": events}, **replay)
                pd.testing.assert_frame_equal(
                    batch.iloc[[i]].reset_index(drop=True), single.reset_index(drop=True),
                    check_exact=False, atol=1e-6, rtol=1e-5,
                )


def test_separate_labels_allow_target_like_feature_names():
    users = pd.DataFrame({
        "uid": np.arange(40),
        "target_distance": np.arange(40) ** 2,
        "outcome_description": [f"documented historical result number {i}" for i in range(40)],
    })
    ex = users[["uid"]].assign(row_id=np.arange(40))
    opts = dict(cutoff_column=None, time_columns={}, key_columns=["uid"], train_count=40,
                primary_keys={"users": "uid"}, entity_table="users")
    for enabled in (True, False):
        dfs = build_dfs_features(ex, {"users": users}, filter_target_names=enabled, **opts)
        txt = build_text_features(ex, {"users": users}, backend="tfidf", filter_target_names=enabled, **opts)
        assert ("users__target_distance" in dfs.features) == (not enabled)
        assert bool(txt.plan["sources"]) == (not enabled)


def _make_peer_standing_dataset(*, start_date: str = "2023-01-01", n_entities: int = 120):
    rng = np.random.default_rng(7)
    base = pd.Timestamp(start_date)
    rows = []
    eid = 0
    for ent in range(n_entities):
        n_ev = 2 + (ent % 15)
        ent_scale = 10.0 + float(ent) * 3.0
        for j in range(n_ev):
            day_off = int(rng.integers(0, 260))
            ts = base + pd.Timedelta(days=day_off, hours=int(j % 24))
            rows.append((eid, ent, ts, ent_scale * (0.8 + 0.4 * (j % 3)), float(1 + (j % 4))))
            eid += 1
    events = pd.DataFrame(rows, columns=["event_id", "ent_id", "ev_time", "amount", "qty"])
    entities = pd.DataFrame({"ent_id": np.arange(n_entities)})
    t_tr1 = base + pd.Timedelta(days=120)
    t_tr2 = base + pd.Timedelta(days=180)
    t_ev1 = base + pd.Timedelta(days=220)
    t_ev2 = base + pd.Timedelta(days=250)
    ex_train = pd.concat(
        [
            pd.DataFrame({"ent_id": np.arange(n_entities), "cutoff": t_tr1}),
            pd.DataFrame({"ent_id": np.arange(n_entities), "cutoff": t_tr2}),
        ],
        ignore_index=True,
    )
    ex_train.insert(0, "row_id", np.arange(len(ex_train)))
    ex_eval = pd.concat(
        [
            pd.DataFrame({"ent_id": np.arange(50), "cutoff": t_ev1}),
            pd.DataFrame({"ent_id": np.arange(50, 100), "cutoff": t_ev2}),
        ],
        ignore_index=True,
    )
    ex_eval.insert(0, "row_id", np.arange(len(ex_train), len(ex_train) + len(ex_eval)))
    return ex_train, ex_eval, {"entities": entities, "events": events}


def test_causal_peer_rank_single_row_vs_batch_invariance(monkeypatch):
    ex_train, ex_eval, tables = _make_peer_standing_dataset()
    opts = dict(
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        primary_keys={"entities": "ent_id", "events": "event_id"},
        foreign_keys={"events": {"ent_id": "entities"}},
        entity_table="entities",
        preset="v3",
        float32_output=False,
        max_features=None,
    )
    res = build_dfs_features(ex_train, tables, train_count=len(ex_train), **opts)
    rank_cols = [c for c in res.features.columns if "causal_peer_rank_" in c]
    assert len(rank_cols) >= 6, f"Expected >=6 causal_peer_rank_* features, got {rank_cols}"
    assert not any("pct_rank_" in c for c in res.features.columns)

    # All finite peer-rank values must lie strictly in [0.0, 1.0]
    for col in rank_cols:
        vals = res.features[col].dropna().to_numpy(dtype=np.float64)
        assert len(vals) > 0
        assert float(vals.min()) >= 0.0 and float(vals.max()) <= 1.0

    # Batch (100 rows across 2 cutoffs + 1 unseen cold-start entity) vs 1-row replay must match to 1e-12
    cold = pd.DataFrame({"row_id": [999_999], "ent_id": [999_999], "cutoff": [ex_eval["cutoff"].iloc[-1]]})
    query = pd.concat([ex_eval, cold], ignore_index=True)
    batch_out = apply_dfs_plan(res.plan, query, tables)
    for col in rank_cols:
        vals = batch_out[col].dropna().to_numpy(dtype=np.float64)
        assert len(vals) > 0 and float(vals.min()) >= 0.0 and float(vals.max()) <= 1.0

    for i in (0, 25, 49, 50, 75, 99, 100):
        single_out = apply_dfs_plan(res.plan, query.iloc[[i]], tables)
        pd.testing.assert_frame_equal(
            batch_out.iloc[[i]].reset_index(drop=True),
            single_out.reset_index(drop=True),
            check_exact=False,
            atol=1e-12,
            rtol=0.0,
        )

    # Verify keep_columns pruning cleanly omits __peer_rank_stream_0 when no rank cols are kept
    no_rank_plan = dict(res.plan)
    no_rank_plan["kept_columns"] = [c for c in res.plan["kept_columns"] if "causal_peer_rank_" not in c][:5]
    steps, _, _ = dfs_v3._compile_dfs_v3_steps(no_rank_plan, keep_columns=set(no_rank_plan["kept_columns"]))
    assert "__peer_rank_stream_0" not in "\n".join(sql for _, sql in steps)
    pruned_out = apply_dfs_plan(no_rank_plan, query.iloc[:5], tables)
    assert list(pruned_out.columns) == ["row_id", *no_rank_plan["kept_columns"]]

    # Verify deterministic hash-sampling path (stride > 1) also satisfies exact 1-row invariance
    monkeypatch.setattr(dfs_v3, "V3_PEER_RANK_MAX_SAMPLED_ENTITIES", 40)
    monkeypatch.setattr(dfs_v3, "V3_PEER_RANK_TARGET_SAMPLED_ENTITIES", 30)
    res_samp = build_dfs_features(ex_train, tables, train_count=len(ex_train), **opts)
    assert res_samp.plan["children"][0]["peer_standing"]["sample_stride"] > 1
    b_samp = apply_dfs_plan(res_samp.plan, query, tables)
    s_samp = apply_dfs_plan(res_samp.plan, query.iloc[[75]], tables)
    pd.testing.assert_frame_equal(
        b_samp.iloc[[75]].reset_index(drop=True),
        s_samp.reset_index(drop=True),
        check_exact=False,
        atol=1e-12,
        rtol=0.0,
    )


def test_causal_peer_rank_strict_zero_future_leakage():
    # Use pre-1970 start date (like rel-f1) to also guard negative epoch_us handling
    ex_train, ex_eval, tables = _make_peer_standing_dataset(start_date="1955-01-01", n_entities=80)
    opts = dict(
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        primary_keys={"entities": "ent_id", "events": "event_id"},
        foreign_keys={"events": {"ent_id": "entities"}},
        entity_table="entities",
        preset="v3",
        float32_output=False,
        max_features=None,
    )
    res = build_dfs_features(ex_train, tables, train_count=len(ex_train), **opts)
    rank_cols = [c for c in res.features.columns if "causal_peer_rank_" in c]
    assert rank_cols

    t_cut = ex_eval["cutoff"].iloc[0]
    sub_eval = ex_eval[ex_eval["cutoff"] == t_cut].reset_index(drop=True)
    base_out = apply_dfs_plan(res.plan, sub_eval, tables)

    # 1) Mutate & inject massive future events at >= t_cut (exact cutoff, +1s, +1d, +100d)
    ev = tables["events"].copy()
    fut_mask = ev["ev_time"] >= t_cut
    ev.loc[fut_mask, "amount"] = ev.loc[fut_mask, "amount"] * 10_000.0 + 999_999.0
    injected = pd.DataFrame({
        "event_id": np.arange(100_000, 100_400),
        "ent_id": np.arange(400) % 80,
        "ev_time": [t_cut + pd.Timedelta(seconds=s) for s in ([0, 1, 86400, 86400 * 100] * 100)],
        "amount": 1e7,
        "qty": 999.0,
    })
    mutated_tables = {"entities": tables["entities"], "events": pd.concat([ev, injected], ignore_index=True)}
    mut_out = apply_dfs_plan(res.plan, sub_eval, mutated_tables)

    # 2) Hard truncate all events at >= t_cut
    trunc_tables = {"entities": tables["entities"], "events": tables["events"][tables["events"]["ev_time"] < t_cut].copy()}
    trunc_out = apply_dfs_plan(res.plan, sub_eval, trunc_tables)

    for label, other in (("mutated-future", mut_out), ("truncated", trunc_out)):
        pd.testing.assert_frame_equal(
            base_out,
            other,
            check_exact=False,
            atol=1e-12,
            rtol=0.0,
            obj=f"Future leakage ({label})",
        )

    # Single-threaded bit-exact check (zero floating-point reduction jitter)
    b1 = apply_dfs_plan(res.plan, sub_eval, tables, threads=1)
    m1 = apply_dfs_plan(res.plan, sub_eval, mutated_tables, threads=1)
    t1 = apply_dfs_plan(res.plan, sub_eval, trunc_tables, threads=1)
    for label, other in (("mutated-future-1t", m1), ("truncated-1t", t1)):
        for col in b1.columns:
            assert np.array_equal(
                b1[col].to_numpy(), other[col].to_numpy(), equal_nan=True
            ), f"Bit-exact future leakage in {col} ({label})"

    # Full verify_no_future_leakage canary on build_dfs_features directly
    canary = verify_no_future_leakage(
        lambda sub, tbls: build_dfs_features(sub, tbls, train_count=len(sub), **opts).features,
        ex_eval,
        tables,
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        entity_key="ent_id",
        entity_table="entities",
        primary_keys={"entities": "ent_id", "events": "event_id"},
        foreign_keys={"events": {"ent_id": "entities"}},
    )
    assert canary.passed, f"verify_no_future_leakage failed: {canary.changed_columns}"


def test_causal_peer_rank_survives_10x_scale_drift():
    # Era 1 (Jan-Jun 2023): 60 entities with amounts 10..100 and varied event counts
    # Era 2 (Jul-Dec 2023): 60 entities with 10x higher amounts 100..1000
    rows = []
    eid = 0
    era1_days = (10, 40, 80, 120, 155, 170)
    era2_days = (190, 220, 260, 300, 335, 355)
    for ent in range(60):
        amt = 10.0 + (90.0 * ent / 59.0)
        n_ev = 2 + (ent % 5)
        for day in era1_days[-n_ev:]:
            rows.append((eid, ent, pd.Timestamp("2023-01-01") + pd.Timedelta(days=day), amt))
            eid += 1
    for j in range(60):
        ent = 60 + j
        amt = 100.0 + (900.0 * j / 59.0)  # Even lowest Era-2 entity (100) >= Era-1 max (100)!
        # Give low/mid/high probe indices equal event count (4) while varying others so sum != const*mean
        n_ev = 4 if j in (5, 30, 54) else (2 + (j % 5))
        for day in era2_days[-n_ev:]:
            rows.append((eid, ent, pd.Timestamp("2023-01-01") + pd.Timedelta(days=day), amt))
            eid += 1
    events = pd.DataFrame(rows, columns=["event_id", "ent_id", "ev_time", "amount"])
    entities = pd.DataFrame({"ent_id": np.arange(120)})

    ex_era1 = pd.DataFrame({
        "row_id": np.arange(60),
        "ent_id": np.arange(60),
        "cutoff": pd.Timestamp("2023-06-30"),
    })
    ex_era2 = pd.DataFrame({
        "row_id": np.arange(60, 120),
        "ent_id": np.arange(60, 120),
        "cutoff": pd.Timestamp("2024-01-01"),
    })
    tables = {"entities": entities, "events": events}
    res = build_dfs_features(
        ex_era1,
        tables,
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        primary_keys={"entities": "ent_id", "events": "event_id"},
        foreign_keys={"events": {"ent_id": "entities"}},
        entity_table="entities",
        train_count=len(ex_era1),
        preset="v3",
        float32_output=False,
        max_features=None,
    )
    era2_out = apply_dfs_plan(res.plan, ex_era2, tables)
    for col in ("events__causal_peer_rank_decay_mean_amount", "events__causal_peer_rank_sum_amount_life"):
        assert col in era2_out.columns
        low_rank = float(era2_out[col].iloc[5])    # ~10th percentile of Era 2 (amount ~176 > Era-1 max 100!)
        mid_rank = float(era2_out[col].iloc[30])   # ~50th percentile of Era 2
        high_rank = float(era2_out[col].iloc[54])  # ~90th percentile of Era 2
        assert 0.02 <= low_rank <= 0.25, f"{col}: Era-2 low entity should have low rank, got {low_rank}"
        assert 0.35 <= mid_rank <= 0.65, f"{col}: Era-2 median entity should be near 0.5, got {mid_rank}"
        assert 0.78 <= high_rank <= 0.98, f"{col}: Era-2 high entity should have high rank, got {high_rank}"
        assert low_rank < mid_rank < high_rank
        assert (high_rank - low_rank) > 0.65


def test_dfs_v3_compiled_sql_uses_zero_lambdas():
    ex_train, ex_eval, tables = _make_peer_standing_dataset(n_entities=40)
    res = build_dfs_features(
        ex_train,
        tables,
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        primary_keys={"entities": "ent_id", "events": "event_id"},
        foreign_keys={"events": {"ent_id": "entities"}},
        entity_table="entities",
        train_count=len(ex_train),
        preset="v3",
        float32_output=False,
        max_features=None,
    )
    steps, final_sql, _ = dfs_v3._compile_dfs_v3_steps(res.plan)
    all_sql = "\n".join([*(sql for _, sql in steps), final_sql])
    assert re.search(r"\blambda\s+[A-Za-z_]\w*\s*:", all_sql, re.IGNORECASE) is None
    assert "list_transform(" not in all_sql
    assert "->" not in all_sql
    assert "list_median([" in all_sql
    # Verify compiled zero-lambda SQL executes cleanly on eval rows
    out = apply_dfs_plan(res.plan, ex_eval.iloc[:10], tables)
    med_cols = [c for c in out.columns if c.endswith("median_gap_days")]
    assert med_cols and out[med_cols[0]].notna().any()


def test_text_tfidf_train_count_zero_returns_unfitted_without_fitting_eval(monkeypatch):
    from sklearn.feature_extraction.text import TfidfVectorizer

    from toqan_ds.text_features import _aggregate_embeddings_for_source

    def _forbid_fit(self, *args, **kwargs):
        raise AssertionError("TfidfVectorizer.fit must not be called when train_count == 0")

    monkeypatch.setattr(TfidfVectorizer, "fit", _forbid_fit)

    src_frame = pd.DataFrame({
        "review": [f"eval only customer review text number {i}" for i in range(10)],
    })
    pairs = pd.DataFrame({
        "row_id": np.arange(10, dtype=np.int64),
        "tidx": np.arange(10, dtype=np.int64),
        "age_days": np.full(10, 5.0, dtype=np.float64),
    })
    feats, state = _aggregate_embeddings_for_source(
        n_examples=10,
        row_id_to_pos={i: i for i in range(10)},
        pairs=pairs,
        src_frame=src_frame,
        text_cols=["review"],
        is_entity=False,
        decay_tau_days=30.0,
        backend="tfidf",
        model_name="tfidf",
        batch_size=32,
        device="cpu",
        max_unique_texts=1000,
        fitted_tfidf_state=None,
        fitted_svd_components=None,
        train_count=0,
    )
    assert feats == {}
    assert state == {"fitted": False}


def test_causal_peer_rank_empty_bkt_ticks_zero_and_nan_ranks():
    import duckdb

    ex_train, ex_eval, tables = _make_peer_standing_dataset(n_entities=60)
    opts = dict(
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        primary_keys={"entities": "ent_id", "events": "event_id"},
        foreign_keys={"events": {"ent_id": "entities"}},
        entity_table="entities",
        preset="v3",
        float32_output=False,
        max_features=None,
    )
    res = build_dfs_features(ex_train, tables, train_count=len(ex_train), **opts)
    rank_cols = [c for c in res.features.columns if "causal_peer_rank_" in c]
    assert rank_cols

    query = ex_eval.iloc[:20].reset_index(drop=True)
    max_seed_ts = pd.Timestamp(query["cutoff"].max())
    # Shift every event strictly to >= max_seed_ts so bkt is completely empty at replay time
    future_events = tables["events"].copy()
    future_events["ev_time"] = max_seed_ts + pd.to_timedelta(np.arange(len(future_events)), unit="s")
    future_tables = {"entities": tables["entities"], "events": future_events}

    # Verify the ticks CTE directly produces 0 rows when bkt is empty (DuckDB LEAST(ts, NULL) guard)
    captured_sql: list[str] = []

    class _RecordingCon:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *args, **kwargs):
            captured_sql.append(sql)
            return self._inner.execute(sql, *args, **kwargs)

    con = duckdb.connect(":memory:")
    try:
        con.register("events", future_events)
        dfs_v3._materialize_asof_streams(
            _RecordingCon(con),
            res.plan,
            max_seed_ts,
            needed_streams={"__peer_rank_stream_0"},
        )
        assert captured_sql
        cte_body = captured_sql[0].split("AS\n", 1)[1]
        ticks_prefix = cte_body.split("active_pairs AS (", 1)[0].rstrip().rstrip(",")
        n_ticks = con.execute(f"{ticks_prefix}\nSELECT count(*) FROM ticks").fetchone()[0]
        n_stream = con.execute("SELECT count(*) FROM __peer_rank_stream_0").fetchone()[0]
    finally:
        con.close()
    assert n_ticks == 0
    assert n_stream == 0

    # Verify apply_dfs_plan runs cleanly and emits NaN for all causal_peer_rank_* columns
    out = apply_dfs_plan(res.plan, query, future_tables)
    assert len(out) == len(query)
    for col in rank_cols:
        assert col in out.columns
        assert out[col].isna().all(), f"Expected all-NaN {col} when bkt is empty"


@pytest.mark.parametrize("preset", ["v1", "v2"])
def test_filter_target_names_false_applies_to_v1_and_v2_presets(preset):
    n = 40
    users = pd.DataFrame({
        "uid": np.arange(n),
        "target_distance": np.arange(n, dtype=float) ** 2,
    })
    items = pd.DataFrame({
        "iid": np.arange(10),
        "outcome_weight": np.linspace(1.0, 10.0, 10),
    })
    orders = pd.DataFrame({
        "oid": np.arange(n * 2),
        "uid": np.repeat(np.arange(n), 2),
        "iid": np.arange(n * 2) % 10,
        "order_time": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n * 2), unit="D"),
        "churn_score": np.linspace(0.1, 0.9, n * 2),
    })
    ex = pd.DataFrame({
        "row_id": np.arange(n),
        "uid": np.arange(n),
        "cutoff": pd.Timestamp("2024-05-01"),
    })
    tables = {"users": users, "items": items, "orders": orders}
    opts = dict(
        cutoff_column="cutoff",
        time_columns={"orders": "order_time"},
        key_columns=["uid"],
        train_count=n,
        primary_keys={"users": "uid", "items": "iid", "orders": "oid"},
        foreign_keys={"orders": {"uid": "users", "iid": "items"}},
        entity_table="users",
        preset=preset,
    )

    res_filtered = build_dfs_features(ex, tables, filter_target_names=True, **opts)
    res_unfiltered = build_dfs_features(ex, tables, filter_target_names=False, **opts)

    for needle in ("target_distance", "churn_score", "outcome_weight"):
        assert not any(needle in c for c in res_filtered.features.columns), (preset, needle)
        assert any(needle in c for c in res_unfiltered.features.columns), (preset, needle)


def test_text_no_pair_drop_above_max_unique_and_unbiased_tfidf_sampling(monkeypatch):
    """Fix 1: zero train/test pairs dropped when n_unique > max_unique_texts; unbiased seeded TF-IDF sample."""
    import sys
    import types

    n_train, n_eval = 40, 20
    n_ent = n_train + n_eval
    rows = []
    ev_id = 0
    # 200 unique training texts: first 100 alphabetically start with 'aaa_' (token alphaonly),
    # last 100 start with 'zzz_' (token zetaonly) so alphabetical truncation would drop all zetaonly rows.
    for ent in range(1, n_train + 1):
        prefix = "aaa" if ent <= n_train // 2 else "zzz"
        marker = "alphaonly" if ent <= n_train // 2 else "zetaonly"
        for j in range(5):
            txt = f"{prefix}_rev_{ent:03d}_{j} {marker} customer review about delivery speed and packaging"
            rows.append((ev_id, ent, pd.Timestamp("2024-01-01") + pd.Timedelta(days=j), txt))
            ev_id += 1
    for ent in range(n_train + 1, n_ent + 1):
        for j in range(5):
            txt = f"mmm_eval_{ent:03d}_{j} evalonly customer review about freshness and courier quality"
            rows.append((ev_id, ent, pd.Timestamp("2024-01-01") + pd.Timedelta(days=j), txt))
            ev_id += 1

    events = pd.DataFrame(rows, columns=["ev_id", "ent_id", "ev_time", "review"])
    ex_all = pd.DataFrame({
        "row_id": np.arange(n_ent),
        "ent_id": np.arange(1, n_ent + 1),
        "cutoff": pd.Timestamp("2024-02-01"),
    })
    ex_tr = ex_all.iloc[:n_train].copy()
    ex_ev = ex_all.iloc[n_train:].copy()

    def _hash_embed(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 12), dtype=np.float32)
        for i, txt in enumerate(texts):
            digest = hashlib.sha256(txt.encode("utf-8")).digest()
            vals = np.frombuffer(digest[:24], dtype=np.uint16).astype(np.float32)
            out[i] = (vals - 32768.0) / 1000.0
        return out

    # 1) TF-IDF: 200 unique train texts with max_unique_texts=50 keeps 100% of train & eval rows,
    #    random-samples vocab without alphabetical bias, is deterministic by seed, and train-invariant to eval.
    res_s0_tr = build_text_features(
        ex_tr,
        {"events": events},
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        train_count=n_train,
        backend="tfidf",
        max_unique_texts=50,
        n_components=4,
        seed=0,
    )
    res_s0_repeat = build_text_features(
        ex_tr,
        {"events": events},
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        train_count=n_train,
        backend="tfidf",
        max_unique_texts=50,
        n_components=4,
        seed=0,
    )
    res_s0_joint = build_text_features(
        ex_all,
        {"events": events},
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        train_count=n_train,
        backend="tfidf",
        max_unique_texts=50,
        n_components=4,
        seed=0,
    )
    res_s1_tr = build_text_features(
        ex_tr,
        {"events": events},
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        train_count=n_train,
        backend="tfidf",
        max_unique_texts=50,
        n_components=4,
        seed=1,
    )

    has_col = "txt__events__has_text"
    # Zero dropped rows in BOTH train AND test
    assert res_s0_joint.features[has_col].eq(1.0).all()
    assert res_s0_tr.features[has_col].eq(1.0).all()
    # All 300 unique train+eval texts are transformed (not truncated to 50)
    assert res_s0_joint.stats["sources"][0]["n_unique_encoded"] == 300
    assert res_s0_tr.stats["sources"][0]["n_unique_encoded"] == 200
    # Unbiased random sampling hits BOTH 'aaa'/'alphaonly' and 'zzz'/'zetaonly' halves
    vocab_s0 = set(res_s0_tr.plan["sources"][0]["tfidf_vocabulary"].keys())
    assert "alphaonly" in vocab_s0
    assert "zetaonly" in vocab_s0
    # Reproducible with same seed & train-invariant to eval split
    assert res_s0_tr.plan["sources"][0]["tfidf_vocabulary"] == res_s0_repeat.plan["sources"][0]["tfidf_vocabulary"]
    assert res_s0_tr.plan["sources"][0]["tfidf_vocabulary"] == res_s0_joint.plan["sources"][0]["tfidf_vocabulary"]
    pd.testing.assert_frame_equal(res_s0_tr.features, res_s0_repeat.features)
    pd.testing.assert_frame_equal(
        res_s0_tr.features.reset_index(drop=True),
        res_s0_joint.features.iloc[:n_train].reset_index(drop=True),
    )
    # Different seed produces a different vocabulary subsample
    assert res_s0_tr.plan["sources"][0]["tfidf_vocabulary"] != res_s1_tr.plan["sources"][0]["tfidf_vocabulary"]
    # Strict single-row vs batch invariance (atol=1e-12) for TF-IDF replay
    ev_batch = apply_text_plan(res_s0_tr.plan, ex_ev, {"events": events})
    assert ev_batch[has_col].eq(1.0).all()
    for i in (0, 7, len(ex_ev) - 1):
        ev_single = apply_text_plan(res_s0_tr.plan, ex_ev.iloc[[i]], {"events": events})
        pd.testing.assert_frame_equal(
            ev_batch.iloc[[i]].reset_index(drop=True),
            ev_single.reset_index(drop=True),
            check_exact=False,
            atol=1e-12,
            rtol=0.0,
        )

    # 2) Dense mocked sentence_transformers: 100% of train & eval texts encoded even with max_unique_texts=50
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    seen_st_chunk_sizes: list[int] = []

    class _MockST:
        def __init__(self, model_name, **kwargs):
            self.model_name = model_name

        def get_sentence_embedding_dimension(self):
            return 12

        def encode(self, texts, **kwargs):
            seen_st_chunk_sizes.append(len(texts))
            return _hash_embed(list(texts))

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=_MockST))
    res_st = build_text_features(
        ex_all,
        {"events": events},
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        train_count=n_train,
        backend="sentence_transformers",
        max_unique_texts=50,
        encode_chunk_size=37,
        n_components=4,
        device="cpu",
        seed=0,
    )
    assert res_st.features[has_col].eq(1.0).all()
    assert res_st.stats["sources"][0]["n_unique_encoded"] == 300
    assert all(1 <= sz <= 37 for sz in seen_st_chunk_sizes)
    assert sum(seen_st_chunk_sizes) == 300


def test_chunked_dense_accumulation_matches_unchunked_and_single_row_invariance(monkeypatch):
    """Fix 1: small chunk_size=7 matches large chunk_size=10_000 and preserves exact 1-row invariance."""
    import sys
    import types

    rng = np.random.default_rng(42)
    n_train, n_eval = 30, 15
    n_ent = n_train + n_eval

    # Build a dataset with varied event counts per entity (1 event, 2..6 events, plus cold-start 0 events)
    # to test both multi-event decay accumulation and single-event direct replay projection.
    rows = []
    ev_id = 0
    for ent in range(1, n_ent + 1):
        # Entity 35 in eval gets exactly 1 event; entity 45 gets 0 events (cold-start)
        if ent == n_ent:
            continue
        n_ev = 1 if (ent % 7 == 0) else int(rng.integers(2, 7))
        for j in range(n_ev):
            day = int(rng.integers(0, 60))
            txt = f"product feedback entry {ent:03d}_{j} describing durability value and shipping speed"
            rows.append((ev_id, ent, pd.Timestamp("2024-01-01") + pd.Timedelta(days=day), txt))
            ev_id += 1
    events = pd.DataFrame(rows, columns=["ev_id", "ent_id", "ev_time", "review"])

    # Also build a single-event-per-row table (exercises fast_latest_only / direct replay projection path)
    single_events = events.sort_values(["ent_id", "ev_time"]).groupby("ent_id", as_index=False).last()

    ex_all = pd.DataFrame({
        "row_id": np.arange(n_ent),
        "ent_id": np.arange(1, n_ent + 1),
        "cutoff": pd.Timestamp("2024-04-01"),
    })
    ex_eval = ex_all.iloc[n_train:].copy()

    def _hash_embed(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 16), dtype=np.float32)
        for i, txt in enumerate(texts):
            digest = hashlib.sha256(txt.encode("utf-8")).digest()
            vals = np.frombuffer(digest[:32], dtype=np.uint16).astype(np.float32)
            out[i] = (vals - 32768.0) / 1000.0
        return out

    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    st_calls: list[int] = []

    class _MockST:
        def __init__(self, model_name, **kwargs):
            self.model_name = model_name

        def get_sentence_embedding_dimension(self):
            return 16

        def encode(self, texts, **kwargs):
            st_calls.append(len(texts))
            return _hash_embed(list(texts))

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=_MockST))

    for tbl_label, ev_tbl in (("multi_event", events), ("single_event", single_events)):
        for backend_kw, replay_kw in (
            ({"backend": "encode_fn", "encode_fn": _hash_embed}, {"encode_fn": _hash_embed}),
            ({"backend": "sentence_transformers", "device": "cpu"}, {}),
        ):
            st_calls.clear()
            res_small = build_text_features(
                ex_all,
                {"events": ev_tbl},
                cutoff_column="cutoff",
                time_columns={"events": "ev_time"},
                key_columns=["ent_id"],
                train_count=n_train,
                encode_chunk_size=7,
                n_components=5,
                seed=0,
                **backend_kw,
            )
            if backend_kw["backend"] == "sentence_transformers":
                assert len(st_calls) > 1 and max(st_calls) <= 7

            res_large = build_text_features(
                ex_all,
                {"events": ev_tbl},
                cutoff_column="cutoff",
                time_columns={"events": "ev_time"},
                key_columns=["ent_id"],
                train_count=n_train,
                encode_chunk_size=10_000,
                n_components=5,
                seed=0,
                **backend_kw,
            )

            pd.testing.assert_frame_equal(
                res_small.features,
                res_large.features,
                check_exact=False,
                atol=1e-6,
                rtol=1e-6,
                obj=f"chunked vs unchunked build ({tbl_label}, {backend_kw['backend']})",
            )

            # Replay: chunk_size=7 vs chunk_size=10_000 AND single-row vs batch invariance
            rep_small = apply_text_plan(res_small.plan, ex_eval, {"events": ev_tbl}, encode_chunk_size=7, **replay_kw)
            rep_large = apply_text_plan(
                res_large.plan, ex_eval, {"events": ev_tbl}, encode_chunk_size=10_000, **replay_kw
            )
            pd.testing.assert_frame_equal(
                rep_small,
                rep_large,
                check_exact=False,
                atol=1e-6,
                rtol=1e-6,
                obj=f"chunked vs unchunked replay ({tbl_label}, {backend_kw['backend']})",
            )

            # Single-row vs batch invariance across multi-event, 1-event (ent=35 -> idx=4), and 0-event (idx=-1)
            for idx in (0, 4, len(ex_eval) - 2, len(ex_eval) - 1):
                rep_one = apply_text_plan(
                    res_small.plan, ex_eval.iloc[[idx]], {"events": ev_tbl}, encode_chunk_size=7, **replay_kw
                )
                pd.testing.assert_frame_equal(
                    rep_small.iloc[[idx]].reset_index(drop=True),
                    rep_one.reset_index(drop=True),
                    check_exact=False,
                    atol=1e-6,
                    rtol=1e-6,
                    obj=f"single vs batch ({tbl_label}, {backend_kw['backend']}, idx={idx})",
                )


def test_zero_lambda_median_gap_days_exact_across_lengths():
    """Zero-lambda list_median([...]) produces exact inter-event gap medians for lengths 0, 1, 2, 3, 5, 16."""
    cutoff = pd.Timestamp("2024-06-01")
    # Entity -> distinct age_days before cutoff (lengths 0, 1, 2, 3, 5, 16)
    entity_ages: dict[int, list[float]] = {
        0: [],
        1: [10.0],
        2: [4.0, 11.0],
        3: [2.0, 5.0, 17.0],
        5: [1.0, 3.0, 10.0, 12.0, 30.0],
        16: [float(i * i + i) for i in range(1, 17)],
    }
    rows = []
    ev_id = 0
    for ent, ages in entity_ages.items():
        for age in ages:
            rows.append((ev_id, ent, cutoff - pd.Timedelta(days=age), float(age)))
            ev_id += 1
    events = pd.DataFrame(rows, columns=["ev_id", "ent_id", "ev_time", "val"])
    entities = pd.DataFrame({"ent_id": list(entity_ages.keys())})
    ex = pd.DataFrame({
        "row_id": np.arange(len(entity_ages)),
        "ent_id": list(entity_ages.keys()),
        "cutoff": cutoff,
    })
    res = build_dfs_features(
        ex,
        {"entities": entities, "events": events},
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        primary_keys={"entities": "ent_id", "events": "ev_id"},
        foreign_keys={"events": {"ent_id": "entities"}},
        entity_table="entities",
        train_count=len(ex),
        preset="v3",
        float32_output=False,
        max_features=None,
    )
    med_col = "events__median_gap_days"
    assert med_col in res.features.columns
    by_ent = res.features.assign(ent_id=ex["ent_id"].to_numpy()).set_index("ent_id")[med_col]
    for ent, ages in entity_ages.items():
        got = by_ent.loc[ent]
        if len(ages) < 2:
            assert pd.isna(got), f"Expected NaN for length {len(ages)}, got {got}"
        else:
            expected = float(np.median(np.diff(sorted(ages))))
            assert np.isclose(float(got), expected, atol=1e-9, rtol=1e-9), (ent, got, expected)


def test_piecewise_quantile_rank_knot_tolerance_and_symmetry():
    """1e-9 relative knot tolerance stabilizes 1-ULP tied knot perturbations and preserves exact symmetry."""
    import duckdb

    from toqan_ds.dfs_v3 import _sql_piecewise_quantile_rank

    con = duckdb.connect(":memory:")
    try:
        expr_fwd = _sql_piecewise_quantile_rank("t.v", "t", "m", reverse=False)
        expr_rev = _sql_piecewise_quantile_rank("t.v", "t", "m", reverse=True)

        # Tied discrete knots [1, 1, 2, 2, 2] perturbed by ±1e-15 at u=2.0 must always return exact 0.700
        perturbed_cases = [
            (2.0, 1.0, 1.0, 2.0, 2.0, 2.0),
            (2.0, 1.0, 1.0, 2.0 - 1e-15, 2.0 - 1e-15, 2.0),
            (2.0, 1.0, 1.0, 2.0, 2.0, 2.0 + 1e-15),
            (2.0, 1.0, 1.0, 2.0 - 4.44e-16, 2.0, 2.0 + 4.44e-16),
        ]
        for v, q10, q25, q50, q75, q90 in perturbed_cases:
            got = con.execute(
                f"SELECT {expr_fwd} FROM (SELECT ?::DOUBLE AS v, ?::DOUBLE AS q10_m, "
                f"?::DOUBLE AS q25_m, ?::DOUBLE AS q50_m, ?::DOUBLE AS q75_m, ?::DOUBLE AS q90_m) t",
                [v, q10, q25, q50, q75, q90],
            ).fetchone()[0]
            assert np.isclose(got, 0.700, atol=1e-12, rtol=0.0), (v, q10, q25, q50, q75, q90, got)

        # All-tied knots with 1-ULP noise at u=2.0 must return exact 0.500
        all_tied = con.execute(
            f"SELECT {expr_fwd} FROM (SELECT 2.0::DOUBLE AS v, "
            f"(2.0 - 1e-15)::DOUBLE AS q10_m, 2.0::DOUBLE AS q25_m, 2.0::DOUBLE AS q50_m, "
            f"2.0::DOUBLE AS q75_m, (2.0 + 1e-15)::DOUBLE AS q90_m) t"
        ).fetchone()[0]
        assert np.isclose(all_tied, 0.5, atol=1e-12, rtol=0.0)

        # Exact symmetry (fwd(v, q) + rev(v, q) == 1.0) & monotonicity across continuous and tied knots
        for knots in (
            (1.0, 1.0, 2.0 - 1e-15, 2.0 - 1e-15, 2.0),
            (1.0, 1.0, 2.0, 2.0, 2.0 + 1e-15),
            (0.0, 10.0, 25.0, 60.0, 100.0),
        ):
            grid = [-5.0, 0.0, 1.0, 1.5, 2.0 - 1e-15, 2.0, 2.0 + 1e-15, 10.0, 25.0, 60.0, 100.0, 150.0]
            fwd_vals = []
            for v in grid:
                fwd, rev = con.execute(
                    f"SELECT {expr_fwd}, {expr_rev} FROM (SELECT ?::DOUBLE AS v, ?::DOUBLE AS q10_m, "
                    f"?::DOUBLE AS q25_m, ?::DOUBLE AS q50_m, ?::DOUBLE AS q75_m, ?::DOUBLE AS q90_m) t",
                    [v, *knots],
                ).fetchone()
                assert 0.0 <= fwd <= 1.0 and 0.0 <= rev <= 1.0
                assert np.isclose(fwd + rev, 1.0, atol=1e-12, rtol=0.0), (v, knots, fwd, rev)
                fwd_vals.append(fwd)
            assert all(a <= b + 1e-12 for a, b in zip(fwd_vals, fwd_vals[1:])), (knots, fwd_vals)
    finally:
        con.close()


def test_filter_target_names_defaults_to_false():
    """Stage 1: filter_target_names defaults to False in DFS and text features, and still filters when True."""
    users = pd.DataFrame({
        "uid": np.arange(40),
        "target_distance": np.arange(40, dtype=float) ** 2,
        "outcome_description": [f"documented historical result number {i}" for i in range(40)],
    })
    ex = users[["uid"]].assign(row_id=np.arange(40))
    opts = dict(
        cutoff_column=None,
        time_columns={},
        key_columns=["uid"],
        train_count=40,
        primary_keys={"users": "uid"},
        entity_table="users",
    )

    # Default (no filter_target_names argument) must KEEP target-named columns
    dfs_default = build_dfs_features(ex, {"users": users}, **opts)
    txt_default = build_text_features(ex, {"users": users}, backend="tfidf", **opts)
    assert "users__target_distance" in dfs_default.features.columns
    assert bool(txt_default.plan["sources"])

    # Explicit filter_target_names=True must STILL drop them
    dfs_filtered = build_dfs_features(ex, {"users": users}, filter_target_names=True, **opts)
    txt_filtered = build_text_features(ex, {"users": users}, backend="tfidf", filter_target_names=True, **opts)
    assert "users__target_distance" not in dfs_filtered.features.columns
    assert not txt_filtered.plan["sources"]


def test_data_driven_peer_rank_and_cohort_selection_beats_alphabetical():
    """Data-driven ranking picks informative columns/cohorts over alphabetically earlier constant/sparse ones."""
    from toqan_ds.outcome_history import discover_cohort_paths

    rng = np.random.default_rng(42)
    n_ent = 80
    n_ev = 800
    base = pd.Timestamp("2023-01-01")
    cutoff = base + pd.Timedelta(days=180)
    ev_times = [base + pd.Timedelta(days=int(d)) for d in rng.integers(0, 175, size=n_ev)]
    c_10 = np.full(n_ev, np.nan, dtype=np.float64)
    c_10[:15] = rng.uniform(1.0, 10.0, size=15)  # 98% null sparse column
    events = pd.DataFrame({
        "ev_id": np.arange(n_ev),
        "ent_id": rng.integers(0, n_ent, size=n_ev),
        "ev_time": ev_times,
        "c_1": np.full(n_ev, 5.0),  # constant column, alphabetically first
        "c_10": c_10,  # sparse column, alphabetically second
        "z_amount": rng.uniform(0.001, 0.009, size=n_ev),  # tiny scale but dense & informative
        "z_score": rng.normal(0.0, 1.0, size=n_ev),  # dense & informative
    })
    entities = pd.DataFrame({"ent_id": np.arange(n_ent)})
    ex = pd.DataFrame({
        "row_id": np.arange(n_ent),
        "ent_id": np.arange(n_ent),
        "cutoff": cutoff,
    })
    res = build_dfs_features(
        ex,
        {"entities": entities, "events": events},
        cutoff_column="cutoff",
        time_columns={"events": "ev_time"},
        key_columns=["ent_id"],
        primary_keys={"entities": "ent_id", "events": "ev_id"},
        foreign_keys={"events": {"ent_id": "entities"}},
        entity_table="entities",
        train_count=n_ent,
        preset="v3",
        max_features=None,
    )
    rank_num_cols = res.plan["children"][0]["peer_standing"]["rank_num_cols"]
    assert set(rank_num_cols) == {"z_amount", "z_score"}, f"Expected informative cols, got {rank_num_cols}"

    # Cohort cap ranking: informative shared cohort z_region beats alphabetically earlier constant/singleton cohorts
    n_u = 60
    users = pd.DataFrame({
        "uid": np.arange(n_u),
        "a_const_fk": np.zeros(n_u, dtype=int),
        "b_singleton_fk": np.arange(n_u, dtype=int),
        "c_sparse_fk": [i % 4 if i < 4 else np.nan for i in range(n_u)],
        "z_region_fk": np.arange(n_u, dtype=int) % 5,
    })
    tbls = {
        "users": users,
        "a_const": pd.DataFrame({"id": [0]}),
        "b_singleton": pd.DataFrame({"id": np.arange(n_u)}),
        "c_sparse": pd.DataFrame({"id": np.arange(4)}),
        "z_region": pd.DataFrame({"id": np.arange(5)}),
    }
    pks = {k: ("uid" if k == "users" else "id") for k in tbls}
    fks = {
        "users": {
            "a_const_fk": "a_const",
            "b_singleton_fk": "b_singleton",
            "c_sparse_fk": "c_sparse",
            "z_region_fk": "z_region",
        }
    }
    top1 = discover_cohort_paths(tbls, entity_table="users", primary_keys=pks, foreign_keys=fks, max_cohorts=1)
    assert len(top1) == 1 and top1[0].group_col == "z_region_fk", top1


def test_text_default_max_sources_16_and_richness_ordering():
    """Stage 1: DEFAULT_MAX_SOURCES == 16 and sources are ordered by (hop, -text_score, name)."""
    from toqan_ds.text_features import DEFAULT_MAX_SOURCES, _discover_text_sources
    from toqan_ds.world import Snapshot, infer_snapshot_spec

    assert DEFAULT_MAX_SOURCES == 16

    n = 60
    base = pd.Timestamp("2024-01-01")
    cutoff = pd.Timestamp("2024-04-01")
    users = pd.DataFrame({
        "uid": np.arange(n),
        "bio": [f"registered member profile biography number {i} with interests" for i in range(n)],
    })
    # Child table 'aaa_short' is alphabetically first but short/lower coverage (~50% non-null, ~20 chars)
    aaa_texts = [f"short item note {i:03d}" if i % 2 == 0 else None for i in range(n)]
    aaa_short = pd.DataFrame({
        "aid": np.arange(n),
        "uid": np.arange(n),
        "ts": [base + pd.Timedelta(days=i % 30) for i in range(n)],
        "note": aaa_texts,
    })
    # Child table 'zzz_rich' is alphabetically last but 100% coverage & long rich natural-language text
    zzz_rich = pd.DataFrame({
        "zid": np.arange(n),
        "uid": np.arange(n),
        "ts": [base + pd.Timedelta(days=i % 30) for i in range(n)],
        "review": [
            f"detailed multi sentence customer experience review number {i} describing delivery speed "
            f"product quality packaging condition and overall satisfaction in full detail"
            for i in range(n)
        ],
    })
    tables = {"users": users, "aaa_short": aaa_short, "zzz_rich": zzz_rich}
    snap = Snapshot(
        infer_snapshot_spec(
            tables,
            {"aaa_short": "ts", "zzz_rich": "ts"},
            key_columns=["uid"],
            primary_keys={"users": "uid", "aaa_short": "aid", "zzz_rich": "zid"},
            foreign_keys={"aaa_short": {"uid": "users"}, "zzz_rich": {"uid": "users"}},
        ),
        tables,
    )
    sources = _discover_text_sources(
        snap,
        entity_key="uid",
        entity_table="users",
        last_train_cutoff=cutoff,
        train_count=n,
        max_sources=DEFAULT_MAX_SOURCES,
        max_cols_per_table=6,
        filter_target_names=False,
    )
    names = [s["name"] for s in sources]
    assert names == ["users", "zzz_rich", "aaa_short"], f"Unexpected order: {names}"
    assert [s["hop"] for s in sources] == [0, 1, 1]
    assert sources[1]["text_score"] > sources[2]["text_score"]


def test_stage2_unified_hop3_cap_and_no_500k_train_count_switch(monkeypatch):
    """Stage 2: one LARGE_EVENT_TABLE_ROWS=3M limit governs hop-3, E2 and latest-only text; train_count > 500k no longer disables them."""
    from toqan_ds import dfs_v3, text_features, world

    assert world.LARGE_EVENT_TABLE_ROWS == 3_000_000
    assert dfs_v3.LARGE_EVENT_TABLE_ROWS is world.LARGE_EVENT_TABLE_ROWS
    assert text_features.LARGE_EVENT_TABLE_ROWS is world.LARGE_EVENT_TABLE_ROWS
    assert not hasattr(dfs_v3, "V3_MAX_3HOP_TABLE_ROWS")
    assert not hasattr(dfs_v3, "V3_MAX_3HOP_BRIDGE_ROWS")
    assert not hasattr(dfs_v3, "V3_MAX_3HOP_TARGET_ROWS")

    rng = np.random.default_rng(7)
    n_u = 30
    base = pd.Timestamp("2024-01-01")
    cutoff = pd.Timestamp("2024-06-01")
    users = pd.DataFrame({"uid": np.arange(n_u)})
    groups = pd.DataFrame({"gid": np.arange(6), "tier": np.arange(6, dtype=float)})
    memberships = pd.DataFrame({
        "mid": np.arange(40),
        "uid": rng.integers(0, n_u, size=40),
        "gid": rng.integers(0, 6, size=40),
        "m_time": [base + pd.Timedelta(days=int(d)) for d in rng.integers(0, 120, size=40)],
        "weight": rng.uniform(1.0, 10.0, size=40),
    })
    scores = pd.DataFrame({
        "sid": np.arange(60),
        "uid": rng.integers(0, n_u, size=60),
        "s_time": [base + pd.Timedelta(days=int(d)) for d in rng.integers(0, 120, size=60)],
        "pts": rng.normal(50.0, 10.0, size=60),
    })
    badges = pd.DataFrame({
        "bid": np.arange(20),
        "uid": rng.integers(0, n_u, size=20),
        "b_time": [base + pd.Timedelta(days=int(d)) for d in rng.integers(0, 120, size=20)],
        "rank": rng.uniform(1.0, 5.0, size=20),
    })
    ex = pd.DataFrame({"row_id": np.arange(n_u), "uid": np.arange(n_u), "cutoff": cutoff})
    tables = {
        "users": users,
        "groups": groups,
        "memberships": memberships,
        "scores": scores,
        "badges": badges,
    }
    common = dict(
        cutoff_column="cutoff",
        time_columns={"memberships": "m_time", "scores": "s_time", "badges": "b_time"},
        key_columns=["uid"],
        primary_keys={
            "users": "uid",
            "groups": "gid",
            "memberships": "mid",
            "scores": "sid",
            "badges": "bid",
        },
        foreign_keys={
            "memberships": {"uid": "users", "gid": "groups"},
            "scores": {"uid": "users"},
            "badges": {"uid": "users"},
        },
        entity_table="users",
        preset="v3",
        max_features=None,
    )

    # train_count > 500_000 must NOT disable hop3_specs or enable_e2_all
    res_big_train = build_dfs_features(ex, tables, train_count=600_000, **common)
    targets_big = {sp["target_table"] for sp in res_big_train.plan["hop3_specs"]}
    assert {"scores", "badges"}.issubset(targets_big)
    by_child = {ch["table"]: ch for ch in res_big_train.plan["children"]}
    assert by_child["memberships"]["enable_e2_all"] is True
    assert by_child["scores"]["enable_e2_all"] is True
    assert by_child["badges"]["enable_e2_all"] is True

    # LARGE_EVENT_TABLE_ROWS=50 skips scores (60 > 50) as target & E2, keeps memberships (40) & badges (20)
    monkeypatch.setattr(dfs_v3, "LARGE_EVENT_TABLE_ROWS", 50)
    res_cap50 = build_dfs_features(ex, tables, train_count=n_u, **common)
    by_child_50 = {ch["table"]: ch for ch in res_cap50.plan["children"]}
    assert by_child_50["memberships"]["enable_e2_all"] is True
    assert by_child_50["scores"]["enable_e2_all"] is False
    assert by_child_50["badges"]["enable_e2_all"] is True
    targets_50 = {sp["target_table"] for sp in res_cap50.plan["hop3_specs"]}
    assert targets_50 == {"badges"}

    # LARGE_EVENT_TABLE_ROWS=30 skips memberships (40 > 30) as bridge & E2 -> no hop3_specs despite badges (20)
    monkeypatch.setattr(dfs_v3, "LARGE_EVENT_TABLE_ROWS", 30)
    res_cap30 = build_dfs_features(ex, tables, train_count=n_u, **common)
    by_child_30 = {ch["table"]: ch for ch in res_cap30.plan["children"]}
    assert by_child_30["memberships"]["enable_e2_all"] is False
    assert by_child_30["scores"]["enable_e2_all"] is False
    assert by_child_30["badges"]["enable_e2_all"] is True
    assert res_cap30.plan["hop3_specs"] == []


def test_stage2_text_fast_latest_only_depends_on_event_table_size_not_train_count(monkeypatch):
    """Stage 2: fast_latest_only is gated solely by len(frame) > LARGE_EVENT_TABLE_ROWS, not train_count > 500_000."""
    from toqan_ds import text_features
    from toqan_ds.world import Snapshot, infer_snapshot_spec

    n = 40
    base = pd.Timestamp("2024-01-01")
    cutoff = pd.Timestamp("2024-06-01")
    users = pd.DataFrame({"uid": np.arange(n)})
    topics = pd.DataFrame({
        "tid": np.arange(n),
        "title": [f"discussion forum topic header number {i} covering technical design" for i in range(n)],
    })
    posts = pd.DataFrame({
        "pid": np.arange(n),
        "uid": np.arange(n),
        "tid": np.arange(n),
        "ts": [base + pd.Timedelta(days=i % 30) for i in range(n)],
        "body": [f"detailed community question body number {i} explaining relational query performance" for i in range(n)],
    })
    tables = {"users": users, "topics": topics, "posts": posts}
    spec = infer_snapshot_spec(
        tables,
        {"posts": "ts"},
        key_columns=["uid"],
        primary_keys={"users": "uid", "topics": "tid", "posts": "pid"},
        foreign_keys={"posts": {"uid": "users", "tid": "topics"}},
    )
    snap = Snapshot(spec, tables)

    # Small event table (40 <= 3M) with huge train_count (600k > 500k) -> fast_latest_only must stay False
    sources_big_train = text_features._discover_text_sources(
        snap,
        entity_key="uid",
        entity_table="users",
        last_train_cutoff=cutoff,
        train_count=600_000,
        max_sources=16,
        max_cols_per_table=6,
    )
    by_name = {s["name"]: s for s in sources_big_train}
    assert by_name["posts"]["fast_latest_only"] is False
    assert by_name["posts__topics"]["fast_latest_only"] is False

    # Huge event table (> 3M) with small train_count (100) -> fast_latest_only must be True for child & 2-hop parent
    class _LargeFrameProxy:
        columns = posts.columns

        def __len__(self) -> int:
            return 3_000_001

    monkeypatch.setattr(
        text_features,
        "_detect_text_columns_scored",
        lambda frame, **kw: [("body", 10.0)] if "body" in frame.columns else (
            [("title", 10.0)] if "title" in frame.columns else []
        ),
    )
    snap_large = Snapshot(spec, {"users": users, "topics": topics, "posts": _LargeFrameProxy()})
    sources_big_table = text_features._discover_text_sources(
        snap_large,
        entity_key="uid",
        entity_table="users",
        last_train_cutoff=cutoff,
        train_count=100,
        max_sources=16,
        max_cols_per_table=6,
    )
    by_name_big = {s["name"]: s for s in sources_big_table}
    assert by_name_big["posts"]["fast_latest_only"] is True
    assert by_name_big["posts__topics"]["fast_latest_only"] is True





