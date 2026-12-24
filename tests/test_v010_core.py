# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Unit tests for v0.1.0 core upgrades: stationary OH, label-free filter, text revision pinning, and CPU safety."""

from __future__ import annotations

import ast
import inspect
import sys
import types
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from toqan_ds import (
    BGE_TEXT_REVISION,
    DEFAULT_TEXT_MODEL,
    NON_STATIONARY_OH_EXACT,
    RobustFMPreprocessor,
    __version__,
    apply_outcome_history_plan,
    apply_text_plan,
    build_outcome_history_features,
    build_text_features,
    detect_text_columns,
    filter_label_free_features,
    filter_stationary_oh_columns,
    fit_transform_fm_safe,
    outcome_history_cache_key,
    resolve_device_safe,
    resolve_text_model_revision,
)
from toqan_ds.text_features import _encode_unique_st
from toqan_ds.verify import verify_no_future_leakage


def test_version_is_0_1_1():
    assert __version__ == "0.1.1"


def test_stationary_outcome_history_default_and_target_isolated_cache_keys():
    """Default build_outcome_history_features emits stationary columns only; cache keys separate targets."""
    users = pd.DataFrame({
        "user_id": [1, 2, 3, 4],
        "region_id": [10, 10, 20, 20],
        "signup_ts": pd.to_datetime(["2023-01-01"] * 4),
    })
    regions = pd.DataFrame({"region_id": [10, 20], "region_name": ["north", "south"]})
    tables = {"users": users, "regions": regions}
    time_columns = {"users": "signup_ts"}
    primary_keys = {"users": "user_id", "regions": "region_id"}
    foreign_keys = {"users": {"region_id": "regions"}}

    labels_a = pd.DataFrame({
        "user_id": [1, 2, 3, 4, 1, 2, 3, 4],
        "seed_time": pd.to_datetime(["2023-02-01"] * 4 + ["2023-03-01"] * 4),
        "target_churn": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
    })
    labels_b = labels_a.rename(columns={"target_churn": "target_ltv"}).copy()
    query = pd.DataFrame({
        "row_id": [0, 1, 2, 3],
        "user_id": [1, 2, 3, 4],
        "seed_time": pd.to_datetime(["2023-04-01"] * 4),
    })

    res_a = build_outcome_history_features(
        query,
        tables,
        labels_a,
        horizon_timedelta=pd.Timedelta(days=30),
        cutoff_column="seed_time",
        entity_col="user_id",
        target_col="target_churn",
        time_columns=time_columns,
        entity_table="users",
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
    )
    res_b = build_outcome_history_features(
        query,
        tables,
        labels_b,
        horizon_timedelta=pd.Timedelta(days=30),
        cutoff_column="seed_time",
        entity_col="user_id",
        target_col="target_ltv",
        time_columns=time_columns,
        entity_table="users",
        primary_keys=primary_keys,
        foreign_keys=foreign_keys,
    )

    # Stationary default drops non-stationary time-growing counts & ages
    cols = set(res_a.features.columns)
    assert cols.isdisjoint(NON_STATIONARY_OH_EXACT)
    assert not any(c.startswith("oh__peer_") and c.endswith("__cnt") for c in cols)
    assert not any(c.endswith("_vs_global_diff") or c.endswith("__vs_global") for c in cols)
    assert "oh__matured_mean" in cols
    assert "oh__matured_last" in cols
    assert "oh__peer_users_user_id_region_id__mean" in cols

    # Replay preserves exact stationary column set
    replayed = apply_outcome_history_plan(res_a.plan, query, tables, labels_a)
    assert list(replayed.columns) == list(res_a.features.columns)

    # Cache keys MUST NOT collide across different targets on the same entity table
    assert res_a.plan["cache_key"] == outcome_history_cache_key(res_a.plan)
    assert res_b.plan["cache_key"] == outcome_history_cache_key(res_b.plan)
    assert res_a.plan["cache_key"] != res_b.plan["cache_key"]

    # Standalone filter helper check
    raw_names = [
        "row_id",
        "oh__matured_count",
        "oh__matured_mean",
        "oh__days_since_last_matured",
        "oh__peer_g__cnt",
        "oh__peer_g__mean",
        "oh__matured_mean_vs_global_diff",
    ]
    assert filter_stationary_oh_columns(raw_names) == ["oh__matured_mean", "oh__peer_g__mean"]


def test_label_free_filter_invariants_and_zero_gbdt_ast():
    """Label-free filter never takes labels, drops invalid/redundant cols, and imports zero GBDT libraries."""
    sig = inspect.signature(filter_label_free_features)
    assert "y" not in sig.parameters
    assert "target" not in sig.parameters

    rng = np.random.default_rng(7)
    n = 100
    x1 = rng.normal(size=n)
    df = pd.DataFrame({
        "row_id": np.arange(n, dtype=np.int64),
        "good_num": x1,
        "exact_dup_num": x1.copy(),
        "collinear_num": 2.5 * x1 + 1.0,
        "all_nan": np.full(n, np.nan),
        "const_num": np.ones(n),
        "const_cat": ["same"] * n,
        "good_cat": ["a" if i % 2 == 0 else "b" for i in range(n)],
        "exact_dup_cat": ["a" if i % 2 == 0 else "b" for i in range(n)],
        "txt__dense__svd_0": rng.normal(size=n),
        "txt__sparse__svd_0": [float(i) if i < 10 else np.nan for i in range(n)],
        "txt__empty__svd_0": np.full(n, np.nan),
        "nested_list": [[1, 2] for _ in range(n)],
    })

    kept, stats = filter_label_free_features(df, drop_exact_duplicates=True)
    # Sparse text is kept: a coverage cut-off flips between the validation fit and the refit
    assert kept == ["good_num", "collinear_num", "good_cat", "txt__dense__svd_0", "txt__sparse__svd_0"]
    assert stats.dropped_nested == 1
    assert stats.dropped_constant == 4
    assert stats.dropped_exact_duplicate == 2
    assert stats.dropped_collinear == 0

    kept_corr, stats_corr = filter_label_free_features(
        df, drop_exact_duplicates=True, corr_threshold=0.995
    )
    assert kept_corr == ["good_num", "good_cat", "txt__dense__svd_0", "txt__sparse__svd_0"]
    assert stats_corr.dropped_collinear == 1

    lf_path = Path(__file__).resolve().parents[1] / "src" / "toqan_ds" / "label_free_filter.py"
    tree = ast.parse(lf_path.read_text(encoding="utf-8"), filename=str(lf_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"lightgbm", "xgboost", "catboost"}
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in {"lightgbm", "xgboost", "catboost"}


def test_text_revision_pinning_and_cpu_safe_sentence_transformer(monkeypatch):
    """Default BGE text model pins BGE_TEXT_REVISION and passes revision=... into SentenceTransformer."""
    assert len(BGE_TEXT_REVISION) == 40
    assert resolve_text_model_revision(DEFAULT_TEXT_MODEL) == BGE_TEXT_REVISION
    assert resolve_text_model_revision(DEFAULT_TEXT_MODEL, "customrev123") == "customrev123"
    assert resolve_text_model_revision("org/custom-encoder") is None

    # CPU-safe fallback even when CUDA is requested on a CPU-only host
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert resolve_device_safe("auto") == "cpu"
    assert resolve_device_safe("cuda") == "cpu"
    assert resolve_device_safe("cuda:0") == "cpu"

    calls: list[dict[str, object]] = []

    class _FakeST:
        def __init__(self, model_name, device=None, revision=None):
            calls.append({"model_name": model_name, "device": device, "revision": revision})

        def get_sentence_embedding_dimension(self):
            return 8

        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 8), dtype=np.float32)

    fake_st_mod = types.SimpleNamespace(SentenceTransformer=_FakeST)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st_mod)

    cache: dict[str, object] = {}
    emb = _encode_unique_st(
        ["hello world", "relational database"],
        model_name=DEFAULT_TEXT_MODEL,
        batch_size=32,
        device="cuda",
        encoder_cache=cache,
    )
    assert emb.shape == (2, 8)
    assert len(calls) == 1
    assert calls[0]["model_name"] == DEFAULT_TEXT_MODEL
    assert calls[0]["device"] == "cpu"
    assert calls[0]["revision"] == BGE_TEXT_REVISION
    assert f"{DEFAULT_TEXT_MODEL}@{BGE_TEXT_REVISION}@cpu" in cache

    # Second call with same cache reuses model without re-instantiating
    _encode_unique_st(
        ["cached call"],
        model_name=DEFAULT_TEXT_MODEL,
        batch_size=32,
        device="cuda",
        encoder_cache=cache,
    )
    assert len(calls) == 1


def test_text_features_inductive_train_count_and_leakage_canary():
    """Text feature extraction fits strictly on [:train_count] and passes verify_no_future_leakage."""
    rng = np.random.default_rng(19)
    n_ent = 40
    vocab_a = ["clinical safety randomized study", "observational longitudinal cohort", "interventional phase trial"]
    vocab_b = ["cardiovascular outcomes analysis", "oncology biomarker therapy", "metabolic nutrition program"]

    entities = pd.DataFrame({
        "ent_id": np.arange(1, n_ent + 1, dtype=np.int64),
        "title": [f"{vocab_a[i % 3]} {vocab_b[(i // 3) % 3]} case {i}" for i in range(n_ent)],
        "hash_id": [uuid.uuid4().hex + uuid.uuid4().hex for _ in range(n_ent)],
        "url_col": [f"https://example.org/item/{i}" for i in range(n_ent)],
        "short_cat": [["A", "B", "C"][i % 3] for i in range(n_ent)],
    })
    events = pd.DataFrame({
        "ev_id": np.arange(1, 241, dtype=np.int64),
        "ent_id": rng.integers(1, n_ent + 1, size=240, dtype=np.int64),
        "ev_time": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 120, size=240), unit="D"),
        "notes": [f"follow up observation summary report entry {i} with multi word detail" for i in range(240)],
    })

    detected = detect_text_columns(entities, reserved={"ent_id"})
    assert "title" in detected
    assert "hash_id" not in detected
    assert "url_col" not in detected
    assert "short_cat" not in detected

    cutoffs = pd.to_datetime(["2024-03-01", "2024-04-15", "2024-05-15"])
    ex_rows = []
    rid = 0
    for c in cutoffs:
        for eid in range(1, n_ent + 1):
            ex_rows.append({"row_id": rid, "ent_id": eid, "cutoff": c})
            rid += 1
    examples = pd.DataFrame(ex_rows)
    tables = {"entities": entities, "events": events}
    time_cols = {"events": "ev_time"}
    train_count = 2 * n_ent

    res_full = build_text_features(
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        key_columns=["ent_id"],
        entity_table="entities",
        train_count=train_count,
        backend="tfidf",
        n_components=4,
        seed=0,
    )
    res_train_only = build_text_features(
        examples.iloc[:train_count].copy(),
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        key_columns=["ent_id"],
        entity_table="entities",
        train_count=train_count,
        backend="tfidf",
        n_components=4,
        seed=0,
    )
    assert res_full.plan["model_revision"] == BGE_TEXT_REVISION
    assert list(res_full.features.columns) == list(res_train_only.features.columns)
    for col in res_full.features.columns[1:]:
        assert np.allclose(
            res_full.features[col].iloc[:train_count].to_numpy(dtype=float),
            res_train_only.features[col].to_numpy(dtype=float),
            atol=1e-6,
            rtol=1e-6,
            equal_nan=True,
        )

    canary = verify_no_future_leakage(
        lambda sub, tbls: apply_text_plan(res_full.plan, sub, tbls),
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        entity_key="ent_id",
        entity_table="entities",
        n_entities=15,
        rtol=1e-4,
        atol=1e-4,
        raise_on_fail=True,
    )
    assert canary.passed is True
    assert canary.changed_columns == []


def test_robust_fm_preprocessor_inductive_and_cpu_safe():
    """RobustFMPreprocessor fits strictly on train rows, stabilizes heavy tails, and emits float32."""
    rng = np.random.default_rng(11)
    n = 200
    df = pd.DataFrame({
        "row_id": np.arange(n, dtype=np.int64),
        "heavy_num": np.concatenate([rng.lognormal(8.0, 2.0, size=n - 1), [1e9]]),
        "cat_col": ["a" if i < 100 else ("b" if i < 150 else "unseen_eval") for i in range(n)],
    })
    train_mask = np.arange(n) < 150
    out, prep = fit_transform_fm_safe(df, train_mask)
    assert isinstance(prep, RobustFMPreprocessor)
    assert "heavy_num" in prep.log1p_cols_
    assert out["heavy_num"].dtype == np.float32
    assert np.isfinite(out["heavy_num"].to_numpy()).all()
    assert out["cat_col"].iloc[150:].isna().all()
