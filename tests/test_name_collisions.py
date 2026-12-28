# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0
"""Feature names must stay unique when one table links to the same parent more than once."""

from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd
import pytest

from toqan_ds import apply_text_plan, build_text_features
from toqan_ds.dfs import apply_dfs_plan, build_dfs_features

WORDS = "alpha beta gamma delta river stone cloud forest engine market signal window".split()
BASE = pd.Timestamp("2024-01-01")


def _sentences(rng: np.random.Generator, n: int) -> list[str]:
    return [" ".join(rng.choice(WORDS, int(rng.integers(5, 12)))) + f" item {i}" for i in range(n)]


def _times(rng: np.random.Generator, n: int, days: int = 120) -> list[pd.Timestamp]:
    return [BASE + pd.Timedelta(days=int(d)) for d in rng.integers(0, days, size=n)]


def _hash_encode(texts: list[str]) -> np.ndarray:
    out = np.empty((len(texts), 24), dtype=np.float32)
    for i, text in enumerate(texts):
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        out[i] = np.random.default_rng(seed).normal(size=24)
    return out


def _linked_posts():
    """``links`` points at ``posts`` twice, like ``postLinks`` in rel-stack."""
    rng = np.random.default_rng(0)
    n, m = 60, 90
    tables = {
        "posts": pd.DataFrame({"pid": np.arange(n), "body": _sentences(rng, n)}),
        "links": pd.DataFrame({
            "lid": np.arange(m),
            "src": rng.integers(0, n, m),
            "dst": rng.integers(0, n, m),
            "ts": _times(rng, m),
        }),
    }
    ex = pd.DataFrame({"row_id": np.arange(n), "pid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")})
    kw = dict(
        cutoff_column="cutoff",
        time_columns={"links": "ts"},
        key_columns=["pid"],
        train_count=n,
        entity_table="posts",
        primary_keys={"posts": "pid", "links": "lid"},
        foreign_keys={"links": {"src": "posts", "dst": "posts"}},
    )
    return ex, tables, kw


@pytest.mark.parametrize("backend", ["tfidf", "encode_fn"])
def test_text_doubly_linked_table_fit_equals_predict(backend):
    ex, tables, kw = _linked_posts()
    enc = {"encode_fn": _hash_encode} if backend == "encode_fn" else {}
    res = build_text_features(ex, tables, backend=backend, **enc, **kw)
    replay = apply_text_plan(res.plan, ex, tables, **enc)

    assert list(replay.columns) == list(res.features.columns)
    for col in res.plan["kept_columns"]:
        np.testing.assert_allclose(
            res.features[col].to_numpy(float), replay[col].to_numpy(float), atol=1e-5, err_msg=col
        )

    # Each link keeps its own values, checked against a direct count of linked posts
    links = tables["links"]
    for link in ("src", "dst"):
        expected = ex["pid"].isin(links[link]).to_numpy(float)
        col = f"txt__links__{link}__posts__has_text"
        np.testing.assert_array_equal(replay[col].to_numpy(float), expected)
    for suffix in ("char_len", "svd_00"):
        a = replay[f"txt__links__src__posts__{suffix}"].to_numpy(float)
        b = replay[f"txt__links__dst__posts__{suffix}"].to_numpy(float)
        assert not np.allclose(a, b, equal_nan=True)


def test_text_two_foreign_keys_to_one_non_entity_parent_keeps_both():
    rng = np.random.default_rng(1)
    n, m = 40, 120
    tables = {
        "users": pd.DataFrame({"uid": np.arange(n)}),
        "topics": pd.DataFrame({"tid": np.arange(30), "title": _sentences(rng, 30)}),
        "visits": pd.DataFrame({
            "vid": np.arange(m),
            "uid": rng.integers(0, n, m),
            "from_tid": rng.integers(0, 30, m),
            "to_tid": rng.integers(0, 30, m),
            "ts": _times(rng, m),
        }),
    }
    ex = pd.DataFrame({"row_id": np.arange(n), "uid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")})
    res = build_text_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns={"visits": "ts"},
        key_columns=["uid"],
        train_count=n,
        entity_table="users",
        primary_keys={"users": "uid", "topics": "tid", "visits": "vid"},
        foreign_keys={"visits": {"uid": "users", "from_tid": "topics", "to_tid": "topics"}},
        backend="tfidf",
    )
    assert {s["name"] for s in res.plan["sources"]} == {"visits__from_tid__topics", "visits__to_tid__topics"}
    replay = apply_text_plan(res.plan, ex, tables)
    pd.testing.assert_frame_equal(replay, res.features, check_dtype=False, atol=1e-5)


def test_text_names_without_collision_are_unchanged():
    ex, tables, kw = _linked_posts()
    rng = np.random.default_rng(2)
    tables["users"] = pd.DataFrame({"uid": np.arange(30), "about": _sentences(rng, 30)})
    tables["comments"] = pd.DataFrame({
        "cid": np.arange(80),
        "pid": rng.integers(0, 60, 80),
        "uid": rng.integers(0, 30, 80),
        "ts": _times(rng, 80),
        "text": _sentences(rng, 80),
    })
    kw["time_columns"] = {**kw["time_columns"], "comments": "ts"}
    kw["primary_keys"] = {**kw["primary_keys"], "users": "uid", "comments": "cid"}
    kw["foreign_keys"] = {**kw["foreign_keys"], "comments": {"pid": "posts", "uid": "users"}}
    res = build_text_features(ex, tables, backend="tfidf", **kw)
    names = {s["name"] for s in res.plan["sources"]}
    assert names == {
        "posts", "comments", "comments__users", "links__src__posts", "links__dst__posts"
    }


def test_text_shared_source_name_fails_loudly():
    # x -> y__z and x__y -> z both spell "x__y__z"
    rng = np.random.default_rng(3)
    n = 40
    child = {"eid": np.arange(n), "fk": np.arange(n), "ts": _times(rng, n)}
    tables = {
        "ent": pd.DataFrame({"eid": np.arange(n)}),
        "z": pd.DataFrame({"k": np.arange(n), "body": _sentences(rng, n)}),
        "y__z": pd.DataFrame({"k": np.arange(n), "body": _sentences(rng, n)}),
        "x": pd.DataFrame(child),
        "x__y": pd.DataFrame(child),
    }
    ex = pd.DataFrame({"row_id": np.arange(n), "eid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")})
    with pytest.raises(ValueError, match="share the name 'x__y__z'"):
        build_text_features(
            ex,
            tables,
            cutoff_column="cutoff",
            time_columns={"x": "ts", "x__y": "ts"},
            key_columns=["eid"],
            train_count=n,
            entity_table="ent",
            primary_keys={"ent": "eid", "z": "k", "y__z": "k", "x": None, "x__y": None},
            foreign_keys={"x": {"eid": "ent", "fk": "y__z"}, "x__y": {"eid": "ent", "fk": "z"}},
            backend="tfidf",
        )

    # A plan saved by an older version with colliding sources must not replay silently
    ex2, tables2, kw2 = _linked_posts()
    plan = build_text_features(ex2, tables2, backend="tfidf", **kw2).plan
    for src in plan["sources"]:
        if src["kind"] == "parent":
            src["name"] = "links__posts"
    with pytest.raises(ValueError, match="share the name 'links__posts'"):
        apply_text_plan(plan, ex2, tables2)


def test_dfs_paths_that_differ_only_by_foreign_key_are_all_kept(caplog):
    """1-hop child and 2-hop parent paths over the same tables but different FKs all survive."""
    rng = np.random.default_rng(4)
    n, m = 40, 200
    tables = {
        "users": pd.DataFrame({"uid": np.arange(n)}),
        "shops": pd.DataFrame({"sid": np.arange(12), "size": rng.normal(50, 10, 12)}),
        "trips": pd.DataFrame({
            "tid": np.arange(m),
            "uid": rng.integers(0, n, m),
            "from_sid": rng.integers(0, 12, m),
            "to_sid": rng.integers(0, 12, m),
            "ts": _times(rng, m),
            "km": rng.uniform(1, 9, m),
        }),
        "gifts": pd.DataFrame({
            "gid": np.arange(m),
            "giver": rng.integers(0, n, m),
            "taker": rng.integers(0, n, m),
            "ts": _times(rng, m),
            "value": rng.uniform(1, 99, m),
        }),
    }
    ex = pd.DataFrame({"row_id": np.arange(n), "uid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")})
    with caplog.at_level(logging.WARNING, logger="toqan_ds.dfs_v3"):
        res = build_dfs_features(
            ex,
            tables,
            cutoff_column="cutoff",
            time_columns={"trips": "ts", "gifts": "ts"},
            key_columns=["uid"],
            train_count=n,
            entity_table="users",
            primary_keys={"users": "uid", "shops": "sid", "trips": "tid", "gifts": "gid"},
            foreign_keys={
                "trips": {"uid": "users", "from_sid": "shops", "to_sid": "shops"},
                "gifts": {"giver": "users", "taker": "users"},
            },
            max_features=None,
            preset="v3",
        )
    assert "second feature named" not in caplog.text
    built = {*res.plan["kept_columns"], *res.dropped}
    for fk in ("from_sid", "to_sid"):
        assert f"trips__{fk}__shops__mean_size_life" in built
    for target in ("giver", "taker"):
        assert f"gifts__{target}__count_28d" in built
    assert not any(c.startswith("h3__") for c in built)
    replay = apply_dfs_plan(res.plan, ex, tables)
    pd.testing.assert_frame_equal(replay, res.features, check_dtype=False, rtol=1e-5)


def test_dfs_peer_context_uses_its_own_link_and_lookup_table():
    rng = np.random.default_rng(5)
    n, m = 60, 400
    tables = {
        "users": pd.DataFrame({"uid": np.arange(n), "region": rng.choice(["north", "south", "east"], n)}),
        "profiles": pd.DataFrame({"uid": np.arange(n), "region": rng.choice(["red", "blue"], n)}),
        "gifts": pd.DataFrame({
            "gid": np.arange(m),
            "giver": rng.integers(0, n, m),
            "taker": rng.integers(0, n, m),
            "ts": _times(rng, m, days=150),
        }),
    }
    ex = pd.DataFrame({"row_id": np.arange(n), "uid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")})
    res = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns={"gifts": "ts"},
        key_columns=["uid"],
        train_count=n,
        entity_table="users",
        primary_keys={"users": "uid", "profiles": "uid", "gifts": "gid"},
        foreign_keys={"gifts": {"giver": "users", "taker": "users"}},
        max_features=None,
        preset="v3",
    )
    link = res.plan["peer_cohorts"][0]["child_link"]
    built = {*res.plan["kept_columns"], *res.dropped}
    assert "peer__users__region__rel_cnt_28d" in built
    assert "peer__profiles__region__rel_cnt_28d" in built
    want = [
        f"gifts__{link}__count_28d",
        "peer__users__region__avg_cnt_28d",
        "peer__users__region__rel_cnt_28d",
    ]
    out = apply_dfs_plan({**res.plan, "kept_columns": want}, ex, tables)
    count, avg, rel = (out[c].to_numpy(float) for c in want)
    assert np.isfinite(rel).any()
    np.testing.assert_allclose(rel, count / avg, rtol=1e-5)


def test_dfs_two_hop_event_table_is_joined_through_every_foreign_key():
    """users <- comments -> posts <- links(src, dst): both link columns get their own features."""
    rng = np.random.default_rng(6)
    n, p, m = 40, 50, 300
    tables = {
        "users": pd.DataFrame({"uid": np.arange(n)}),
        "posts": pd.DataFrame({"pid": np.arange(p)}),
        "comments": pd.DataFrame({
            "cid": np.arange(m), "uid": rng.integers(0, n, m), "pid": rng.integers(0, p, m), "ts": _times(rng, m)
        }),
        "links": pd.DataFrame({
            "lid": np.arange(m),
            "src": rng.integers(0, p // 2, m),  # only the first half of posts ever appears as src
            "dst": rng.integers(0, p, m),
            "ts": _times(rng, m),
        }),
    }
    ex = pd.DataFrame({"row_id": np.arange(n), "uid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")})
    res = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns={"comments": "ts", "links": "ts"},
        key_columns=["uid"],
        train_count=n,
        entity_table="users",
        primary_keys={"users": "uid", "posts": "pid", "comments": "cid", "links": "lid"},
        foreign_keys={
            "comments": {"uid": "users", "pid": "posts"},
            "links": {"src": "posts", "dst": "posts"},
        },
        max_features=None,
        preset="v3",
    )
    want = [f"comments__posts__links__{fk}__e2_life_cnt" for fk in ("src", "dst")]
    out = apply_dfs_plan({**res.plan, "kept_columns": want}, ex, tables)
    last_post = (
        tables["comments"]
        .assign(_k=tables["comments"]["cid"].astype(str))
        .sort_values(["ts", "_k"])
        .groupby("uid")["pid"]
        .last()
    )
    for fk, col in zip(("src", "dst"), want):
        per_post = tables["links"][fk].value_counts()
        expected = ex["uid"].map(last_post).map(per_post).fillna(0)
        np.testing.assert_allclose(out[col].fillna(0), expected)


def test_dfs_graph_neighbour_events_use_every_foreign_key():
    rng = np.random.default_rng(7)
    n, m = 40, 300
    tables = {
        "users": pd.DataFrame({"uid": np.arange(n)}),
        "friends": pd.DataFrame({"a": rng.integers(0, n, 120), "b": rng.integers(0, n, 120)}),
        "gifts": pd.DataFrame({
            "gid": np.arange(m), "giver": rng.integers(0, n // 2, m), "taker": rng.integers(0, n, m), "ts": _times(rng, m)
        }),
    }
    ex = pd.DataFrame({"row_id": np.arange(n), "uid": np.arange(n), "cutoff": pd.Timestamp("2024-06-01")})
    res = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns={"gifts": "ts"},
        key_columns=["uid"],
        train_count=n,
        entity_table="users",
        primary_keys={"users": "uid", "friends": None, "gifts": "gid"},
        foreign_keys={"friends": {"a": "users", "b": "users"}, "gifts": {"giver": "users", "taker": "users"}},
        max_features=None,
        preset="v3",
    )
    want = [f"graph__friends__a__gifts__{fk}__nb_sum_life" for fk in ("giver", "taker")]
    out = apply_dfs_plan({**res.plan, "kept_columns": want}, ex, tables)
    fr = tables["friends"]
    for fk, col in zip(("giver", "taker"), want):
        per_user = tables["gifts"][fk].value_counts()
        expected = fr["b"].map(per_user).fillna(0).groupby(fr["a"]).sum()
        np.testing.assert_allclose(out[col].fillna(0), ex["uid"].map(expected).fillna(0))


@pytest.mark.parametrize("preset", ["v1", "v2"])
def test_older_presets_keep_both_links_to_one_parent(preset):
    rng = np.random.default_rng(8)
    n, m = 40, 200
    tables = {
        "users": pd.DataFrame({"uid": np.arange(n)}),
        "shops": pd.DataFrame({"sid": np.arange(12), "size": rng.normal(50, 10, 12)}),
        "trips": pd.DataFrame({
            "tid": np.arange(m),
            "uid": rng.integers(0, n, m),
            "from_sid": rng.integers(0, 12, m),
            "to_sid": rng.integers(0, 12, m),
            "ts": _times(rng, m),
        }),
        "gifts": pd.DataFrame({
            "gid": np.arange(m), "giver": rng.integers(0, n, m), "taker": rng.integers(0, n, m), "ts": _times(rng, m)
        }),
    }
    ex = pd.DataFrame({"row_id": np.arange(n), "uid": np.arange(n), "cutoff": pd.Timestamp("2024-04-15")})
    res = build_dfs_features(
        ex,
        tables,
        cutoff_column="cutoff",
        time_columns={"trips": "ts", "gifts": "ts"},
        key_columns=["uid"],
        train_count=n,
        entity_table="users",
        primary_keys={"users": "uid", "shops": "sid", "trips": "tid", "gifts": "gid"},
        foreign_keys={
            "trips": {"uid": "users", "from_sid": "shops", "to_sid": "shops"},
            "gifts": {"giver": "users", "taker": "users"},
        },
        max_features=None,
        preset=preset,
    )
    built = {*res.plan["kept_columns"], *res.dropped}
    for fk in ("giver", "taker"):
        assert any(c.startswith(f"gifts__{fk}__") for c in built)
    for fk in ("from_sid", "to_sid"):
        assert any(c.startswith(f"trips__{fk}__shops__") for c in built)
    replay = apply_dfs_plan(res.plan, ex, tables)
    pd.testing.assert_frame_equal(replay, res.features, check_dtype=False, rtol=1e-5)
