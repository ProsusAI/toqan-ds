# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Comprehensive tests for generic text_features upgrades: presets, encode_fn, JSON plans, sparse TF-IDF, multilingual."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import types
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from toqan_ds import (
    BGE_TEXT_REVISION,
    DEFAULT_TEXT_MODEL,
    TEXT_MODEL_PRESETS,
    apply_text_plan,
    build_text_features,
    detect_text_columns,
    resolve_text_model_name,
    resolve_text_model_revision,
    resolve_text_prefix,
)
from toqan_ds.text_features import (
    _encode_unique_fn,
    _encode_unique_st,
    _estimate_word_count,
    _serialize_tfidf,
    _transform_tfidf_sparse,
)
from toqan_ds.verify import verify_no_future_leakage


def _deterministic_embed(texts: list[str], dim: int = 12) -> np.ndarray:
    """Deterministic pure-NumPy hash embedding (unnormalized) for zero-torch testing."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, txt in enumerate(texts):
        if txt == "__ZERO__":
            continue
        digest = hashlib.sha256(txt.encode("utf-8")).digest()
        vals = np.frombuffer(digest[: dim * 2], dtype=np.uint16).astype(np.float32)
        out[i] = (vals - 32768.0) / 1000.0
    return out


def _make_multitable_text_fixture(n_ent: int = 36, seed: int = 23):
    """Build synthetic entity + 1-hop timed child relational tables with natural-language text."""
    rng = np.random.default_rng(seed)
    adjs = ["fresh", "organic", "artisanal", "roasted", "seasonal", "classic"]
    nouns = ["espresso blend", "sourdough loaf", "olive oil", "green tea", "pasta sauce", "dark chocolate"]
    entities = pd.DataFrame({
        "ent_id": np.arange(1, n_ent + 1, dtype=np.int64),
        "description": [
            f"{adjs[i % len(adjs)]} {nouns[(i // len(adjs)) % len(nouns)]} item edition {i} catalog entry"
            for i in range(n_ent)
        ],
    })
    n_events = 220
    events = pd.DataFrame({
        "ev_id": np.arange(1, n_events + 1, dtype=np.int64),
        "ent_id": rng.integers(1, n_ent + 1, size=n_events, dtype=np.int64),
        "ev_time": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 120, size=n_events), unit="D"),
        "review": [
            f"customer review note {i} praising {adjs[i % len(adjs)]} {nouns[(i * 3) % len(nouns)]} quality"
            for i in range(n_events)
        ],
    })
    cutoffs = pd.to_datetime(["2024-03-01", "2024-04-15", "2024-05-15"])
    rows = []
    rid = 0
    for c in cutoffs:
        for eid in range(1, n_ent + 1):
            rows.append({"row_id": rid, "ent_id": eid, "cutoff": c})
            rid += 1
    examples = pd.DataFrame(rows)
    tables = {"entities": entities, "events": events}
    time_cols = {"events": "ev_time"}
    return examples, tables, time_cols, 2 * n_ent


def test_encode_fn_zero_torch_chunking_normalization_and_validation(monkeypatch):
    """encode_fn runs with torch & sentence_transformers blocked, honors chunking, and L2-normalizes safely."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    # Direct unit test of _encode_unique_fn: exact chunk count, prefixing, L2 norm, zero-norm safety
    seen_chunks: list[list[str]] = []

    def _raw_encode(batch: list[str]) -> np.ndarray:
        seen_chunks.append(list(batch))
        return _deterministic_embed(batch, dim=8)

    sample_texts = ["alpha text", "__ZERO__", "beta text", "gamma text", "delta text", "epsilon text", "zeta text"]
    emb = _encode_unique_fn(sample_texts, encode_fn=_raw_encode, chunk_size=3, text_prefix="")
    assert emb.shape == (7, 8)
    assert emb.dtype == np.float32
    assert [len(c) for c in seen_chunks] == [3, 3, 1]
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms[[0, 2, 3, 4, 5, 6]], 1.0, atol=1e-6)
    assert np.allclose(emb[1], 0.0, atol=1e-8)

    # Validation checks on malformed encode_fn output
    with pytest.raises(ValueError, match="encode_chunk_size"):
        _encode_unique_fn(["a"], encode_fn=_raw_encode, chunk_size=0)
    with pytest.raises(ValueError, match="2D array"):
        _encode_unique_fn(["a", "b"], encode_fn=lambda xs: np.ones(len(xs), dtype=np.float32))
    with pytest.raises(ValueError, match="rows for chunk"):
        _encode_unique_fn(["a", "b"], encode_fn=lambda xs: np.ones((len(xs) + 1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        _encode_unique_fn(["a"], encode_fn=lambda xs: np.array([[1.0, np.nan]], dtype=np.float32))
    chunk_idx = {"i": 0}

    def _bad_dim(xs: list[str]) -> np.ndarray:
        chunk_idx["i"] += 1
        d = 4 if chunk_idx["i"] == 1 else 6
        return np.ones((len(xs), d), dtype=np.float32)

    with pytest.raises(ValueError, match="inconsistent embedding dimension"):
        _encode_unique_fn(["a", "b", "c", "d"], encode_fn=_bad_dim, chunk_size=2)

    # Full end-to-end build_text_features + apply_text_plan with torch & sentence_transformers blocked
    examples, tables, time_cols, train_count = _make_multitable_text_fixture()
    call_sizes: list[int] = []

    def _chunked_callback(batch: list[str]) -> np.ndarray:
        call_sizes.append(len(batch))
        return _deterministic_embed(batch, dim=12)

    res = build_text_features(
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        key_columns=["ent_id"],
        entity_table="entities",
        train_count=train_count,
        encode_fn=_chunked_callback,
        encode_chunk_size=3,
        n_components=4,
        seed=0,
    )
    assert res.plan["backend"] == "encode_fn"
    assert res.plan["encode_chunk_size"] == 3
    assert len(res.features.columns) > 1
    assert all(1 <= sz <= 3 for sz in call_sizes)
    assert len(call_sizes) >= 10

    # apply_text_plan requires encode_fn when backend == "encode_fn"
    with pytest.raises(ValueError, match="encode_fn"):
        apply_text_plan(res.plan, examples, tables)


def test_plan_pure_json_roundtrip_parity_tfidf_and_encode_fn(monkeypatch):
    """json.loads(json.dumps(result.plan)) replays with exact parity for both tfidf and encode_fn."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    examples, tables, time_cols, train_count = _make_multitable_text_fixture()

    # 1. TF-IDF backend JSON round-trip (entity + 1-hop timed child)
    res_tfidf = build_text_features(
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
    assert len(res_tfidf.plan["sources"]) == 2
    for src in res_tfidf.plan["sources"]:
        assert "_svd" not in src
        assert "_tfidf" not in src
        assert "svd_components" in src
        assert "tfidf_vocabulary" in src
        assert "tfidf_idf" in src

    raw_json_tfidf = json.dumps(res_tfidf.plan)
    reloaded_tfidf = json.loads(raw_json_tfidf)
    replayed_tfidf = apply_text_plan(reloaded_tfidf, examples, tables)

    assert list(replayed_tfidf.columns) == list(res_tfidf.features.columns)
    for col in res_tfidf.features.columns[1:]:
        assert np.allclose(
            res_tfidf.features[col].to_numpy(dtype=float),
            replayed_tfidf[col].to_numpy(dtype=float),
            atol=1e-5,
            rtol=1e-5,
            equal_nan=True,
        ), f"Mismatch in tfidf column {col}"

    # 2. encode_fn backend JSON round-trip (entity + 1-hop timed child) with E5 preset prefixing
    seen_replay_prefixes: list[str] = []

    def _embed_fn(batch: list[str]) -> np.ndarray:
        seen_replay_prefixes.extend(batch[:2])
        return _deterministic_embed(batch, dim=12)

    res_fn = build_text_features(
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        key_columns=["ent_id"],
        entity_table="entities",
        train_count=train_count,
        model_name="multilingual",
        encode_fn=_embed_fn,
        encode_chunk_size=7,
        n_components=4,
        seed=0,
    )
    assert res_fn.plan["model_name"] == "intfloat/multilingual-e5-small"
    assert res_fn.plan["text_prefix"] == "passage: "
    assert len(res_fn.plan["sources"]) == 2
    for src in res_fn.plan["sources"]:
        assert "_svd" not in src
        assert "_tfidf" not in src
        assert "svd_components" in src

    raw_json_fn = json.dumps(res_fn.plan)
    reloaded_fn = json.loads(raw_json_fn)
    seen_replay_prefixes.clear()
    replayed_fn = apply_text_plan(reloaded_fn, examples, tables, encode_fn=_embed_fn)

    assert all(s.startswith("passage: ") for s in seen_replay_prefixes)
    assert list(replayed_fn.columns) == list(res_fn.features.columns)
    for col in res_fn.features.columns[1:]:
        assert np.allclose(
            res_fn.features[col].to_numpy(dtype=float),
            replayed_fn[col].to_numpy(dtype=float),
            atol=1e-5,
            rtol=1e-5,
            equal_nan=True,
        ), f"Mismatch in encode_fn column {col}"

    # Leakage canary passes on JSON-reloaded encode_fn plan
    canary = verify_no_future_leakage(
        lambda sub, tbls: apply_text_plan(reloaded_fn, sub, tbls, encode_fn=_embed_fn),
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        entity_key="ent_id",
        entity_table="entities",
        n_entities=12,
        rtol=1e-4,
        atol=1e-4,
        raise_on_fail=True,
    )
    assert canary.passed is True


def test_multilingual_presets_prefix_and_local_files_only(monkeypatch):
    """Model preset resolution, E5 auto-prefixing, and local_files_only plumbing work cleanly."""
    assert TEXT_MODEL_PRESETS["english"] == DEFAULT_TEXT_MODEL
    assert TEXT_MODEL_PRESETS["multilingual"] == "intfloat/multilingual-e5-small"
    assert (
        TEXT_MODEL_PRESETS["multilingual-fast"]
        == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    # Case-insensitive preset resolution & raw model ID / local path passthrough
    assert resolve_text_model_name("ENGLISH") == DEFAULT_TEXT_MODEL
    assert resolve_text_model_name("Multilingual") == "intfloat/multilingual-e5-small"
    assert (
        resolve_text_model_name("multilingual-fast")
        == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    assert resolve_text_model_name("/local/models/custom-enc") == "/local/models/custom-enc"

    # Revision pinning preserved for default & english preset, None for multilingual presets
    assert resolve_text_model_revision("english") == BGE_TEXT_REVISION
    assert resolve_text_model_revision(DEFAULT_TEXT_MODEL) == BGE_TEXT_REVISION
    assert resolve_text_model_revision("multilingual") == "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    assert resolve_text_model_revision("multilingual-fast") == "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

    # Automatic E5 prefixing vs non-E5 vs explicit override
    assert resolve_text_prefix("multilingual") == "passage: "
    assert resolve_text_prefix("intfloat/e5-base-v2") == "passage: "
    assert resolve_text_prefix("multilingual", text_prefix="") == ""
    assert resolve_text_prefix("multilingual", text_prefix="query: ") == "query: "
    assert resolve_text_prefix("multilingual-fast") == ""
    assert resolve_text_prefix("english") == ""
    assert resolve_text_prefix(DEFAULT_TEXT_MODEL) == ""

    # Plumbing into SentenceTransformer (mocked)
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    init_calls: list[dict[str, object]] = []
    encoded_batches: list[list[str]] = []

    class _MockST:
        def __init__(self, model_name, **kwargs):
            init_calls.append({"model_name": model_name, **kwargs})

        def get_sentence_embedding_dimension(self):
            return 8

        def encode(self, texts, **kwargs):
            encoded_batches.append(list(texts))
            return _deterministic_embed(list(texts), dim=8)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=_MockST))

    cache: dict[str, object] = {}
    _encode_unique_st(
        ["olá mundo", "こんにちは世界"],
        model_name="multilingual",
        local_files_only=True,
        batch_size=16,
        device="cpu",
        encoder_cache=cache,
    )
    assert init_calls[0]["model_name"] == "intfloat/multilingual-e5-small"
    assert init_calls[0]["device"] == "cpu"
    assert init_calls[0]["local_files_only"] is True
    assert init_calls[0]["revision"] == "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    assert encoded_batches[0] == ["passage: olá mundo", "passage: こんにちは世界"]

    # multilingual-fast: no prefix, no local_files_only kwarg when False
    _encode_unique_st(
        ["hello world"],
        model_name="multilingual-fast",
        local_files_only=False,
        batch_size=16,
        device="cpu",
        encoder_cache=cache,
    )
    assert init_calls[1]["model_name"] == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert "local_files_only" not in init_calls[1]
    assert init_calls[1]["revision"] == "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
    assert encoded_batches[1] == ["hello world"]


def test_detect_text_columns_multilingual_spaceless_and_short_titles():
    """detect_text_columns detects CJK/JP/Thai text, rejects IDs/URLs/enums, and supports short titles."""
    n = 40
    df = pd.DataFrame({
        "ent_id": np.arange(1, n + 1, dtype=np.int64),
        "zh_desc": [f"精选新鲜有机水果礼盒装精品推荐第{i}款美味健康" for i in range(n)],
        "ja_desc": [f"東京の人気ラーメン店おすすめ特製醤油味セット第{i}番" for i in range(n)],
        "th_desc": [f"ร้านอาหารไทยต้นตำรับอร่อยมากเมนูแนะนำพิเศษชุดที่{i}" for i in range(n)],
        "short_title": [f"Red Shirt {i:02d}" for i in range(n)],
        "uuid_col": [str(uuid.uuid4()) for _ in range(n)],
        "hex_col": [uuid.uuid4().hex for _ in range(n)],
        "url_col": [f"https://shop.example.org/products/item-{i}" for i in range(n)],
        "num_str_id": [f"90000000{i:04d}" for i in range(n)],
        "low_card_enum": [["active", "paused", "closed"][i % 3] for i in range(n)],
        "zh_low_enum": [["北京", "上海", "广州"][i % 3] for i in range(n)],
        "zh_short_id": [f"单{1000000000 + i}" for i in range(n)],
    })

    # Default thresholds: CJK/JP/Thai pass, IDs/URLs/enums/short English rejected
    detected_default = detect_text_columns(df, reserved={"ent_id"})
    assert "zh_desc" in detected_default
    assert "ja_desc" in detected_default
    assert "th_desc" in detected_default
    assert "short_title" not in detected_default
    assert "uuid_col" not in detected_default
    assert "hex_col" not in detected_default
    assert "url_col" not in detected_default
    assert "num_str_id" not in detected_default
    assert "low_card_enum" not in detected_default
    assert "zh_low_enum" not in detected_default
    assert "zh_short_id" not in detected_default

    # Lower min_mean_chars=8.0 picks up short catalog titles too
    detected_short = detect_text_columns(df, reserved={"ent_id"}, min_mean_chars=8.0)
    assert "short_title" in detected_short
    assert "uuid_col" not in detected_short
    assert "url_col" not in detected_short
    assert "low_card_enum" not in detected_short

    # Word count estimator is non-degenerate on space-less scripts and exact on ASCII
    assert _estimate_word_count("clinical safety randomized study") == 4.0
    assert _estimate_word_count("有机苹果新鲜水果") == 8.0
    assert _estimate_word_count("美味しいラーメン屋") == 9.0
    assert _estimate_word_count("ร้านอาหารไทยอร่อย") > 5.0
    assert _estimate_word_count("有机苹果") < _estimate_word_count("有机苹果新鲜水果礼盒装")

    # End-to-end min_mean_chars pass-through in build_text_features
    examples = pd.DataFrame({"row_id": np.arange(n, dtype=np.int64), "ent_id": np.arange(1, n + 1, dtype=np.int64)})
    short_df = pd.DataFrame({
        "ent_id": np.arange(1, n + 1, dtype=np.int64),
        "short_title": [f"Fresh Coffee {i:02d}" for i in range(n)],
    })
    res_default = build_text_features(
        examples,
        {"items": short_df},
        cutoff_column=None,
        time_columns={},
        key_columns=["ent_id"],
        entity_table="items",
        train_count=n,
        backend="tfidf",
        n_components=4,
    )
    assert res_default.stats["n_sources"] == 0

    res_short = build_text_features(
        examples,
        {"items": short_df},
        cutoff_column=None,
        time_columns={},
        key_columns=["ent_id"],
        entity_table="items",
        train_count=n,
        backend="tfidf",
        min_mean_chars=8.0,
        n_components=4,
    )
    assert res_short.stats["n_sources"] == 1
    assert any(c.startswith("txt__items__svd_") for c in res_short.features.columns)


def test_sparse_tfidf_pooling_no_dense_toarray_and_exact_parity(monkeypatch):
    """TF-IDF backend stays 100% sparse (zero .toarray()/.todense()), computes cos_drift, and matches sklearn."""
    # 1. Verify exact parity between pure-JSON _transform_tfidf_sparse and sklearn TfidfVectorizer.transform
    corpus = [
        "organic roasted espresso beans dark roast",
        "artisanal sourdough bread fresh bakery",
        "extra virgin olive oil cold pressed",
        "japanese matcha green tea powder ceremonial",
        "unseen query with espresso and matcha blend",
    ]
    vec = TfidfVectorizer(max_features=2048, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    vec.fit(corpus[:4])
    expected = vec.transform(corpus).astype(np.float32)
    serialized = json.loads(json.dumps(_serialize_tfidf(vec)))
    actual = _transform_tfidf_sparse(corpus, serialized)
    assert sp.issparse(actual)
    assert actual.dtype == np.float32
    assert np.allclose(actual.toarray(), expected.toarray(), atol=1e-6, rtol=1e-6)

    # 2. Verify zero .toarray() or .todense() calls in src/toqan_ds/text_features.py
    tf_path = Path(__file__).resolve().parents[1] / "src" / "toqan_ds" / "text_features.py"
    tree = ast.parse(tf_path.read_text(encoding="utf-8"), filename=str(tf_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"toarray", "todense"}, f"Forbidden dense conversion .{node.attr}() found"

    # 3. Runtime guard: fail immediately if csr_matrix.toarray() is invoked during build or replay
    def _forbid_toarray(self, *args, **kwargs):
        raise AssertionError("csr_matrix.toarray() must never be called during sparse TF-IDF pooling!")

    monkeypatch.setattr(sp.csr_matrix, "toarray", _forbid_toarray)

    examples, tables, time_cols, train_count = _make_multitable_text_fixture()
    res = build_text_features(
        examples,
        tables,
        cutoff_column="cutoff",
        time_columns=time_cols,
        key_columns=["ent_id"],
        entity_table="entities",
        train_count=train_count,
        backend="tfidf",
        n_components=4,
        max_events_per_row=32,
        seed=0,
    )
    assert "txt__events__decay_cos_sim" in res.features.columns
    cos_vals = res.features["txt__events__decay_cos_sim"].dropna().to_numpy()
    assert len(cos_vals) > 0
    assert np.isfinite(cos_vals).all()
    assert np.all((cos_vals >= -1.01) & (cos_vals <= 1.01))

    reloaded = json.loads(json.dumps(res.plan))
    replayed = apply_text_plan(reloaded, examples, tables)
    assert list(replayed.columns) == list(res.features.columns)
    for col in res.features.columns[1:]:
        assert np.allclose(
            res.features[col].to_numpy(dtype=float),
            replayed[col].to_numpy(dtype=float),
            atol=1e-5,
            rtol=1e-5,
            equal_nan=True,
        )
