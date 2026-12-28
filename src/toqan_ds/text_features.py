# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Optional schema-driven point-in-time text embedding feature extractor.

Automatically discovers free-text columns across entity, 1-hop timed child, and 2-hop
parent-of-child tables with zero dataset-specific hardcoding, encodes deduplicated strings
strictly on pre-cutoff rows (``event_time < seed_time``), selects the latest pre-cutoff text
per source by default (or pools multiple recent texts with exponential time decay when
``max_events_per_row > 1``), and fits ``TruncatedSVD`` compression strictly on training rows.

Supports three backends:
- ``"sentence_transformers"`` (optional extra ``toqan-ds[text]``): GPU-batched normalized
  embeddings via ``BAAI/bge-small-en-v1.5`` (default), built-in multilingual presets, or any
  HuggingFace / local SentenceTransformer model.
- ``"encode_fn"`` (zero extra dependencies): user-supplied ``Callable[[list[str]], np.ndarray]``
  invoked in bounded chunks for decoupled / remote / CPU-worker embedding pipelines without
  importing ``torch`` or ``sentence_transformers``.
- ``"tfidf"`` (zero extra dependencies): memory-safe sparse ``TfidfVectorizer`` + sparse CSR
  pooling + ``TruncatedSVD`` fallback used automatically when ``sentence-transformers`` is
  unavailable or in CPU-only environments.

All fitted plans returned by :func:`build_text_features` are 100% JSON-serializable (no live
or pickled estimator objects) and replay identically via :func:`apply_text_plan`.
"""

from __future__ import annotations

import base64
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize as sp_normalize

from .dfs_v3 import _default_memory_limit, _make_temp_spill_dir
from .world import (
    FORBIDDEN,
    IDENT,
    Snapshot,
    evenly_spaced_positions,
    infer_snapshot_spec,
    is_nested_column,
    sanitize_frame_for_duckdb,
)

log = logging.getLogger(__name__)

DEFAULT_TEXT_MODEL = "BAAI/bge-small-en-v1.5"
BGE_TEXT_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
TEXT_MODEL_PRESETS: dict[str, str] = {
    "english": DEFAULT_TEXT_MODEL,
    "multilingual": "intfloat/multilingual-e5-small",
    "multilingual-fast": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}
# Pinned HF commits so build and apply always load identical weights
TEXT_MODEL_REVISIONS: dict[str, str] = {
    DEFAULT_TEXT_MODEL: BGE_TEXT_REVISION,
    "intfloat/multilingual-e5-small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
}
DEFAULT_TEXT_SVD_COMPONENTS = 16
DEFAULT_DECAY_TAU_DAYS = 30.0
DEFAULT_MAX_CHARS = 768
DEFAULT_MAX_COLS_PER_TABLE = 6
DEFAULT_MAX_SOURCES = 16
DEFAULT_MAX_CHILD_EVENTS_PER_ROW = 1
DEFAULT_MAX_UNIQUE_TEXTS = 150_000
DEFAULT_ENCODE_CHUNK_SIZE = 4096
DEFAULT_ST_CHUNK_SIZE = 32_768
DEFAULT_TFIDF_CHUNK_SIZE = 50_000
TEXT_PROFILE_SAMPLE = 2000
_FIXED_CUTOFF = "2000-01-01"
_HEX_OR_UUID_RE = re.compile(r"^[0-9a-fA-F\-_]{16,}$")
_URL_ONLY_RE = re.compile(r"^https?://\S+$", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")
_SAFE_COL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_E5_MODEL_RE = re.compile(r"(?:^|[/_-])e5(?:[/_-]|$)", re.IGNORECASE)
# Non-Latin natural-language scripts (Arabic, Hebrew, Indic, Thai/Lao/Myanmar/Khmer, Japanese, Korean, CJK)
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u0590-\u06ff\u0750-\u077f\u0900-\u0d7f\u0e00-\u0eff\u1000-\u109f"
    r"\u1100-\u11ff\u1780-\u17ff\u3040-\u30ff\u3130-\u318f\u31f0-\u31ff"
    r"\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)
# Space-less natural-language scripts where whitespace splitting collapses multi-word text to 1 token
_SPACELESS_SCRIPT_RE = re.compile(
    r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u31f0-\u31ff"
    r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)


@dataclass(frozen=True)
class TextBuildResult:
    """Output of :func:`build_text_features` with replayable train-only plan."""

    features: pd.DataFrame
    plan: dict[str, Any]
    stats: dict[str, Any]


def _quote(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _to_naive_timestamps(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        return ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def _clean_text_val(val: Any, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = _WS_RE.sub(" ", str(val)).strip()
    if len(s) > max_chars:
        return s[:max_chars]
    return s


def _estimate_word_count(text: str) -> float:
    """Estimate token/word count cleanly for both space-delimited and space-less scripts."""
    if not text:
        return 0.0
    if text.isascii():
        return float(text.count(" ") + 1)
    if _SPACELESS_SCRIPT_RE.search(text):
        spaceless_cnt = len(_SPACELESS_SCRIPT_RE.findall(text))
        rem_tokens = _SPACELESS_SCRIPT_RE.sub(" ", text).split()
        return float(len(rem_tokens) + spaceless_cnt)
    return float(text.count(" ") + 1)


def _encode_f32_array(arr: np.ndarray) -> dict[str, Any]:
    """Encode a float32 numpy array into a compact, exact, pure-JSON dict."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return {
        "dtype": "float32",
        "shape": [int(s) for s in a.shape],
        "b64": base64.b64encode(a.tobytes()).decode("ascii"),
    }


def _decode_f32_array(blob: dict[str, Any]) -> np.ndarray:
    """Decode a float32 numpy array previously serialized by :func:`_encode_f32_array`."""
    raw = base64.b64decode(str(blob["b64"]).encode("ascii"))
    shape = tuple(int(s) for s in blob["shape"])
    return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()


def _l2_normalize_csr_f32(mat: sp.csr_matrix) -> sp.csr_matrix:
    """Row-wise L2-normalize a CSR matrix in float64 precision and return float32 CSR (zero rows stay zero)."""
    out = mat.tocsr().astype(np.float64, copy=True)
    if out.nnz == 0:
        return out.astype(np.float32, copy=False)
    sq = np.asarray(out.multiply(out).sum(axis=1), dtype=np.float64).ravel()
    norms = np.sqrt(sq)
    inv = np.where(norms > 1e-8, 1.0 / np.maximum(norms, 1e-8), 0.0)
    row_nnz = np.diff(out.indptr)
    out.data *= np.repeat(inv, row_nnz)
    out = out.astype(np.float32, copy=False)
    out.eliminate_zeros()
    return out


def _serialize_tfidf(tfidf: TfidfVectorizer) -> dict[str, Any]:
    """Extract a 100% JSON-serializable state dictionary from a fitted ``TfidfVectorizer``."""
    return {
        "tfidf_vocabulary": {str(tok): int(idx) for tok, idx in tfidf.vocabulary_.items()},
        "tfidf_idf": [float(v) for v in tfidf.idf_],
        "tfidf_ngram_range": [int(tfidf.ngram_range[0]), int(tfidf.ngram_range[1])],
        "tfidf_sublinear_tf": bool(tfidf.sublinear_tf),
        "tfidf_max_features": int(tfidf.max_features) if tfidf.max_features is not None else None,
        "tfidf_token_pattern": str(tfidf.token_pattern),
        "tfidf_norm": tfidf.norm,
    }


def _transform_tfidf_sparse(
    texts: list[str],
    tfidf_state: dict[str, Any],
    *,
    chunk_size: int = DEFAULT_TFIDF_CHUNK_SIZE,
) -> sp.csr_matrix:
    """Transform strings into an L2-normalized float32 CSR TF-IDF matrix using pure JSON state."""
    vocab = tfidf_state["tfidf_vocabulary"]
    idf = np.asarray(tfidf_state["tfidf_idf"], dtype=np.float64)
    ngram_raw = tfidf_state.get("tfidf_ngram_range") or [1, 2]
    ngram_range = (int(ngram_raw[0]), int(ngram_raw[1]))
    token_pattern = str(tfidf_state.get("tfidf_token_pattern") or r"(?u)\b\w\w+\b")
    sublinear_tf = bool(tfidf_state.get("tfidf_sublinear_tf", True))
    norm = tfidf_state.get("tfidf_norm", "l2")

    cv = CountVectorizer(
        vocabulary=vocab,
        ngram_range=ngram_range,
        token_pattern=token_pattern,
    )

    def _transform_chunk(chunk_texts: list[str]) -> sp.csr_matrix:
        mat = cv.transform(chunk_texts).tocsr().astype(np.float64, copy=True)
        if mat.nnz > 0:
            if sublinear_tf:
                np.log(mat.data, out=mat.data)
                mat.data += 1.0
            mat.data *= idf[mat.indices]
            if norm in ("l1", "l2"):
                mat = sp_normalize(mat, norm=norm, axis=1, copy=False)
        return _l2_normalize_csr_f32(mat)

    csize = max(1, int(chunk_size))
    if len(texts) <= csize:
        return _transform_chunk(texts)
    parts = [_transform_chunk(texts[s : s + csize]) for s in range(0, len(texts), csize)]
    return sp.vstack(parts, format="csr")


def resolve_text_model_name(model_name: str) -> str:
    """Resolve case-insensitive model presets (e.g., ``'multilingual'``) or pass through raw model IDs."""
    raw = str(model_name or DEFAULT_TEXT_MODEL).strip()
    if not raw:
        return DEFAULT_TEXT_MODEL
    return TEXT_MODEL_PRESETS.get(raw.lower(), raw)


def resolve_text_prefix(
    model_name: str,
    text_prefix: str | None = None,
) -> str:
    """Resolve optional text prefix; defaults to ``'passage: '`` for E5-family encoders."""
    if text_prefix is not None:
        return str(text_prefix)
    resolved_model = resolve_text_model_name(model_name)
    if _E5_MODEL_RE.search(resolved_model):
        return "passage: "
    return ""


def _detect_text_columns_scored(
    frame: pd.DataFrame,
    *,
    reserved: set[str],
    time_col: str | None = None,
    cutoff: pd.Timestamp | None = None,
    min_mean_chars: float = 18.0,
    min_multiword_ratio: float = 0.25,
    min_unique: int = 20,
    max_cols: int = DEFAULT_MAX_COLS_PER_TABLE,
    filter_target_names: bool = False,
) -> list[tuple[str, float]]:
    """Detect natural-language free-text columns and return ``[(column, richness_score), ...]``."""
    if len(frame) == 0:
        return []
    if time_col and cutoff is not None and time_col in frame.columns:
        tser = _to_naive_timestamps(frame[time_col])
        cut_ts = pd.Timestamp(cutoff)
        if cut_ts.tzinfo is not None:
            cut_ts = cut_ts.tz_convert("UTC").tz_localize(None)
        sub = frame[tser < cut_ts]
    else:
        sub = frame
    if len(sub) == 0:
        return []
    if len(sub) > 50_000:
        sub = sub.iloc[evenly_spaced_positions(len(sub), 50_000)]

    scored: list[tuple[float, str]] = []
    min_non_latin_chars = min(6.0, float(min_mean_chars))
    for col in frame.columns:
        if col in reserved or not IDENT.match(str(col)) or (filter_target_names and FORBIDDEN.search(str(col))):
            continue
        s = sub[col]
        if (
            is_numeric_dtype(s)
            or is_bool_dtype(s)
            or is_datetime64_any_dtype(s)
            or is_nested_column(s)
        ):
            continue
        nonnull = s.dropna()
        if len(nonnull) < min(10, max(3, min_unique // 2)):
            continue
        sample = nonnull.iloc[evenly_spaced_positions(len(nonnull), TEXT_PROFILE_SAMPLE)].astype(str).str.strip()
        sample = sample[sample.str.len() > 0]
        if len(sample) == 0:
            continue

        # Reject opaque hashes / UUIDs / pure URLs
        hash_frac = float(sample.map(lambda x: bool(_HEX_OR_UUID_RE.match(x))).mean())
        if hash_frac > 0.5:
            continue
        url_frac = float(sample.map(lambda x: bool(_URL_ONLY_RE.match(x))).mean())
        if url_frac > 0.5:
            continue

        mean_len = float(sample.str.len().mean())
        multiword = float(sample.str.contains(r"\s", regex=True).mean())
        try:
            n_uniq = int(nonnull.nunique(dropna=True))
        except TypeError:
            continue
        if n_uniq < min_unique:
            continue

        # Accept genuine natural-language free text (default: mean_len >= 18 and multi-word >= 0.25)
        qualifies = bool(mean_len >= min_mean_chars and multiword >= min_multiword_ratio)
        non_latin_frac = 0.0
        if not qualifies and mean_len >= min_non_latin_chars:
            non_latin_frac = float(sample.map(lambda x: bool(_NON_LATIN_SCRIPT_RE.search(x))).mean())
            if non_latin_frac >= 0.5:
                script_counts = sample.map(lambda x: len(_NON_LATIN_SCRIPT_RE.findall(x)))
                nonspace_lens = sample.map(lambda x: max(1, len(_WS_RE.sub("", x))))
                script_ratio = float(script_counts.sum()) / float(max(1, nonspace_lens.sum()))
                if script_ratio >= 0.30 and float(script_counts.mean()) >= 4.0:
                    qualifies = True
        if not qualifies:
            continue

        # Coverage only ranks columns. A cut-off would flip a column that sits near it between the
        # validation fit and the refit.
        coverage = float(len(nonnull)) / float(max(1, len(sub)))
        # Score favors informative text length, multi-word/script richness, and good coverage
        richness = max(multiword, non_latin_frac)
        score = float(coverage * np.log1p(min(mean_len, 400.0)) * (0.5 + richness))
        scored.append((-score, str(col)))

    scored.sort()
    return [(col, float(-neg_score)) for neg_score, col in scored[:max_cols]]


def detect_text_columns(
    frame: pd.DataFrame,
    *,
    reserved: set[str],
    time_col: str | None = None,
    cutoff: pd.Timestamp | None = None,
    min_mean_chars: float = 18.0,
    min_multiword_ratio: float = 0.25,
    min_unique: int = 20,
    max_cols: int = DEFAULT_MAX_COLS_PER_TABLE,
    filter_target_names: bool = False,
) -> list[str]:
    """Schema-driven detection of genuine natural-language free-text columns.

    Rejects numeric/boolean/date/nested columns, IDs/hashes/UUIDs, pure URLs, and
    low-cardinality enums (already modeled as categoricals by DFS). Supports both
    space-delimited languages and space-less Unicode scripts (CJK, Japanese, Korean,
    Thai, Indic, Arabic, etc.).
    """
    return [
        col
        for col, _ in _detect_text_columns_scored(
            frame,
            reserved=reserved,
            time_col=time_col,
            cutoff=cutoff,
            min_mean_chars=min_mean_chars,
            min_multiword_ratio=min_multiword_ratio,
            min_unique=min_unique,
            max_cols=max_cols,
            filter_target_names=filter_target_names,
        )
    ]


def _resolve_backend(backend: str, *, has_encode_fn: bool = False) -> str:
    if has_encode_fn:
        return "encode_fn"
    b = str(backend).strip().lower()
    if b in ("tfidf", "sentence_transformers", "encode_fn"):
        return b
    try:
        import sentence_transformers  # noqa: F401
        return "sentence_transformers"
    except ImportError:
        return "tfidf"


def resolve_text_model_revision(
    model_name: str,
    model_revision: str | None = None,
) -> str | None:
    """Return the pinned HuggingFace revision for ``model_name`` (every built-in preset is pinned)."""
    if model_revision is not None and str(model_revision).strip():
        return str(model_revision).strip()
    return TEXT_MODEL_REVISIONS.get(resolve_text_model_name(model_name))


def resolve_device_safe(device: str = "auto") -> str:
    """Resolve torch execution device cleanly for both GPU and CPU-only hosts."""
    req = str(device or "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    if req == "auto":
        return "cuda" if has_cuda else "cpu"
    if req.startswith("cuda") and not has_cuda:
        log.warning("Requested device %r but CUDA is unavailable; falling back to 'cpu'.", device)
        return "cpu"
    return req


def _encode_unique_st(
    texts: list[str],
    *,
    model_name: str,
    model_revision: str | None = None,
    text_prefix: str | None = None,
    local_files_only: bool = False,
    model_kwargs: dict[str, Any] | None = None,
    fp16_on_cuda: bool = False,
    batch_size: int,
    device: str,
    encoder_cache: dict[str, Any] | None = None,
) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    resolved_model = resolve_text_model_name(model_name)
    resolved_rev = resolve_text_model_revision(resolved_model, model_revision)
    resolved_prefix = resolve_text_prefix(resolved_model, text_prefix)
    dev = resolve_device_safe(device)

    eff_model_kwargs = dict(model_kwargs) if model_kwargs is not None else None
    if fp16_on_cuda and dev.startswith("cuda") and (eff_model_kwargs is None or "torch_dtype" not in eff_model_kwargs):
        try:
            import torch

            eff_model_kwargs = {**(eff_model_kwargs or {}), "torch_dtype": torch.float16}
        except Exception:
            pass

    cache_key = f"{resolved_model}@{resolved_rev or 'default'}@{dev}"
    if local_files_only:
        cache_key += "@local"
    if eff_model_kwargs:
        kw_sig = ",".join(f"{k}={v!r}" for k, v in sorted(eff_model_kwargs.items()))
        cache_key += f"@kwargs({kw_sig})"

    model = encoder_cache.get(cache_key) if encoder_cache is not None else None
    if model is None:
        st_kwargs: dict[str, Any] = {"device": dev}
        if resolved_rev is not None:
            st_kwargs["revision"] = resolved_rev
        if local_files_only:
            st_kwargs["local_files_only"] = True
        if eff_model_kwargs is not None:
            st_kwargs["model_kwargs"] = eff_model_kwargs
        model = SentenceTransformer(resolved_model, **st_kwargs)
        if encoder_cache is not None:
            encoder_cache[cache_key] = model

    if not texts:
        dim = int(model.get_sentence_embedding_dimension() or 384)
        return np.zeros((0, dim), dtype=np.float32)

    enc_texts = [f"{resolved_prefix}{t}" if t else t for t in texts] if resolved_prefix else texts
    emb = model.encode(
        enc_texts,
        batch_size=int(batch_size),
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(emb, dtype=np.float32)


def _encode_unique_fn(
    texts: list[str],
    *,
    encode_fn: Callable[[list[str]], np.ndarray],
    chunk_size: int = DEFAULT_ENCODE_CHUNK_SIZE,
    text_prefix: str = "",
) -> np.ndarray:
    """Invoke a user-supplied embedding callback in bounded chunks with strict validation and L2 norm."""
    csize = int(chunk_size)
    if csize < 1:
        raise ValueError(f"encode_chunk_size must be >= 1, got {chunk_size!r}")
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    enc_texts = [f"{text_prefix}{t}" if t else t for t in texts] if text_prefix else texts
    chunks: list[np.ndarray] = []
    expected_dim: int | None = None
    for s in range(0, len(enc_texts), csize):
        batch = enc_texts[s : s + csize]
        raw = encode_fn(batch)
        try:
            arr = np.asarray(raw, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"encode_fn output could not be converted to float32 array: {exc}") from exc
        if arr.ndim != 2:
            raise ValueError(f"encode_fn must return a 2D array, got shape {arr.shape}")
        if arr.shape[0] != len(batch):
            raise ValueError(
                f"encode_fn returned {arr.shape[0]} rows for chunk of size {len(batch)}"
            )
        if arr.shape[1] < 1:
            raise ValueError(f"encode_fn returned empty embedding dimension: shape {arr.shape}")
        if expected_dim is None:
            expected_dim = int(arr.shape[1])
        elif int(arr.shape[1]) != expected_dim:
            raise ValueError(
                f"encode_fn returned inconsistent embedding dimension {arr.shape[1]} != {expected_dim}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("encode_fn returned non-finite (NaN or Inf) embedding values")
        chunks.append(arr)

    emb = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return np.where(norms > 1e-8, emb / np.maximum(norms, 1e-8), 0.0).astype(np.float32)


def _concat_table_text(
    df: pd.DataFrame,
    cols: list[str],
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> pd.Series:
    """Deterministically concatenate multiple text columns into one compact string per row."""
    if not cols or len(df) == 0:
        return pd.Series([""] * len(df), index=df.index, dtype="object")
    per_col_cap = max(80, max_chars // max(1, len(cols)))
    parts: list[list[str]] = []
    for col in cols:
        if col not in df.columns:
            parts.append([""] * len(df))
            continue
        raw = df[col].tolist()
        if len(cols) == 1:
            parts.append([_clean_text_val(v, max_chars=max_chars) for v in raw])
        else:
            prefix = f"{col}: "
            parts.append([
                (prefix + txt) if (txt := _clean_text_val(v, max_chars=per_col_cap)) else ""
                for v in raw
            ])
    joined = [
        " | ".join(p for p in row_parts if p)[:max_chars]
        for row_parts in zip(*parts)
    ]
    return pd.Series(joined, index=df.index, dtype="object")


def _text_source_prefix(name: str) -> str:
    """Return the output-column prefix owned by one text source."""
    return f"txt__{name}__"


def _require_unique_text_sources(sources: list[dict[str, Any]]) -> None:
    """Raise if two text sources would write the same output columns."""
    seen: dict[str, dict[str, Any]] = {}
    for src in sources:
        prefix = _text_source_prefix(str(src["name"]))
        if prefix in seen:
            raise ValueError(
                f"Text sources share the name {src['name']!r} (feature prefix {prefix!r}): "
                f"{_describe_text_source(seen[prefix])} and {_describe_text_source(src)}. "
                "Fitted and replayed values would come from different links; rebuild the plan."
            )
        seen[prefix] = src


def _describe_text_source(src: dict[str, Any]) -> str:
    keys = ("kind", "table", "link", "child_table", "child_link", "parent_link", "parent_table")
    return "(" + ", ".join(f"{k}={src[k]}" for k in keys if src.get(k) is not None) + ")"


def _discover_text_sources(
    snap: Snapshot,
    *,
    entity_key: str,
    entity_table: str | None,
    last_train_cutoff: pd.Timestamp | None,
    max_sources: int,
    max_cols_per_table: int,
    filter_target_names: bool = False,
    min_mean_chars: float = 18.0,
    min_multiword_ratio: float = 0.25,
    min_unique: int = 20,
) -> list[dict[str, Any]]:
    """Schema-driven discovery of entity, 1-hop child, and 2-hop parent-of-child text sources."""
    sources: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, ...]] = set()
    use_explicit = bool(entity_table and entity_table in snap.spec.tables)

    # 1. Entity table itself (static or timed; strictly enforced < seed_time if timed!)
    ent_tables: list[str] = []
    if use_explicit:
        ent_tables.append(entity_table)  # type: ignore[arg-type]
    else:
        for name in sorted(snap.spec.feature_tables()):
            tspec = snap.spec.tables[name]
            if tspec.key == entity_key:
                ent_tables.append(name)

    for ename in ent_tables:
        tspec = snap.spec.tables[ename]
        ekey = tspec.key or entity_key
        if ekey not in snap.frames[ename].columns:
            continue
        reserved = {c for c in (tspec.key, tspec.time, *tspec.links) if c}
        tcols_scored = _detect_text_columns_scored(
            snap.frames[ename],
            reserved=reserved,
            time_col=tspec.time,
            cutoff=last_train_cutoff if tspec.time else None,
            min_mean_chars=min_mean_chars,
            min_multiword_ratio=min_multiword_ratio,
            min_unique=min_unique,
            max_cols=max_cols_per_table,
            filter_target_names=filter_target_names,
        )
        if tcols_scored:
            sources.append({
                "kind": "entity",
                "name": str(ename),
                "table": str(ename),
                "key": str(ekey),
                "time": str(tspec.time) if tspec.time is not None else None,
                "columns": [str(c) for c, _ in tcols_scored],
                "hop": 0,
                "text_score": float(sum(sc for _, sc in tcols_scored)),
            })
            seen_keys.add(("entity", ename))

    # 2. 1-hop timed child tables & 2-hop parent-of-child tables
    for cname in sorted(snap.spec.feature_tables()):
        tspec = snap.spec.tables[cname]
        if tspec.time is None:
            continue
        if use_explicit and cname == entity_table:
            continue
        frame = snap.frames[cname]
        matched_links: list[str] = []
        if use_explicit:
            matched_links = [
                fk for fk, tgt in sorted(tspec.links.items())
                if tgt == entity_table and fk in frame.columns and fk != tspec.time
            ]
        elif entity_key in frame.columns and entity_key != tspec.time and entity_key != tspec.key:
            matched_links = [entity_key]

        for link in matched_links:
            # 1-hop child text
            reserved = {c for c in (tspec.key, tspec.time, link, *tspec.links) if c}
            c_tcols_scored = _detect_text_columns_scored(
                frame,
                reserved=reserved,
                time_col=tspec.time,
                cutoff=last_train_cutoff,
                min_mean_chars=min_mean_chars,
                min_multiword_ratio=min_multiword_ratio,
                min_unique=min_unique,
                max_cols=max_cols_per_table,
                filter_target_names=filter_target_names,
            )
            if c_tcols_scored and ("child", cname, link) not in seen_keys:
                sources.append({
                    "kind": "child",
                    "name": str(cname) if len(matched_links) == 1 else f"{cname}__{link}",
                    "table": str(cname),
                    "link": str(link),
                    "time": str(tspec.time),
                    "columns": [str(c) for c, _ in c_tcols_scored],
                    "hop": 1,
                    "text_score": float(sum(sc for _, sc in c_tcols_scored)),
                })
                seen_keys.add(("child", cname, link))

            # 2-hop parent-of-child text (e.g., conditions_studies -> conditions.mesh_term)
            other_links = [(fk, tgt) for fk, tgt in sorted(tspec.links.items()) if fk != link]
            for other_link, pname in other_links:
                pspec = snap.spec.tables[pname]
                if not pspec.key or pspec.key not in snap.frames[pname].columns:
                    continue
                p_reserved = {c for c in (pspec.key, pspec.time, *pspec.links) if c}
                p_tcols_scored = _detect_text_columns_scored(
                    snap.frames[pname],
                    reserved=p_reserved,
                    time_col=pspec.time,
                    cutoff=last_train_cutoff if pspec.time else None,
                    min_mean_chars=min_mean_chars,
                    min_multiword_ratio=min_multiword_ratio,
                    min_unique=min_unique,
                    max_cols=max_cols_per_table,
                    filter_target_names=filter_target_names,
                )
                if p_tcols_scored and ("parent", cname, link, other_link, pname) not in seen_keys:
                    # Name the links only when the table pair alone is ambiguous
                    name_parts = [str(cname)]
                    if len(matched_links) > 1:
                        name_parts.append(str(link))
                    if sum(tgt == pname for _, tgt in other_links) > 1:
                        name_parts.append(str(other_link))
                    name_parts.append(str(pname))
                    sources.append({
                        "kind": "parent",
                        "name": "__".join(name_parts),
                        "child_table": str(cname),
                        "child_link": str(link),
                        "child_time": str(tspec.time),
                        "parent_link": str(other_link),
                        "parent_table": str(pname),
                        "parent_key": str(pspec.key),
                        "parent_time": str(pspec.time) if pspec.time is not None else None,
                        "columns": [str(c) for c, _ in p_tcols_scored],
                        "hop": 2,
                        "text_score": float(sum(sc for _, sc in p_tcols_scored)),
                    })
                    seen_keys.add(("parent", cname, link, other_link, pname))

    _require_unique_text_sources(sources)
    sources.sort(key=lambda s: (s["hop"], -round(s["text_score"], 4), s["name"]))
    return sources[:max_sources]


def _extract_source_pairs(
    snap: Snapshot,
    ex_keyed: pd.DataFrame,
    src: dict[str, Any],
    *,
    entity_key: str,
    max_events_per_row: int,
    threads: int | None = None,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Strictly point-in-time (``event_time < seed_time``) extraction of (row_id, age_days, text_key)."""
    n_threads = threads if threads is not None else min(max(1, os.cpu_count() or 4), 16)
    mem_lim = memory_limit or _default_memory_limit()
    tmp_ctx = _make_temp_spill_dir(temp_directory, prefix="toqan_text_")
    spill_sql = tmp_ctx.name.replace("'", "''")
    con: duckdb.DuckDBPyConnection | None = None
    try:
        con = duckdb.connect(config={"threads": int(n_threads)})
        con.execute("SET preserve_insertion_order = false")
        con.execute(f"SET memory_limit = '{mem_lim}'")
        con.execute(f"PRAGMA temp_directory='{spill_sql}'")
        con.execute("SET enable_external_access = false")
        con.register("examples", ex_keyed)
        kind = src["kind"]
        if kind == "entity":
            tname = src["table"]
            ekey = src["key"]
            tcol = src.get("time")
            keep = [ekey] + ([tcol] if tcol and tcol in snap.frames[tname].columns else [])
            base = snap.frames[tname][keep].copy()
            base["__tidx"] = np.arange(len(base), dtype=np.int64)
            con.register("src_tbl", sanitize_frame_for_duckdb(base))
            time_cond = f" AND s.{_quote(tcol)} < ex.seed_time" if tcol else ""
            sql = (
                f"SELECT ex.row_id, 0.0 AS age_days, s.__tidx AS tidx "
                f"FROM examples ex "
                f"JOIN src_tbl s ON s.{_quote(ekey)} = ex.{_quote(entity_key)}{time_cond}"
            )
            return con.execute(sql).df()

        if kind == "child":
            cname = src["table"]
            link = src["link"]
            tcol = src["time"]
            base = snap.frames[cname][[link, tcol]].copy()
            base["__tidx"] = np.arange(len(base), dtype=np.int64)
            con.register("child_tbl", sanitize_frame_for_duckdb(base))
            if int(max_events_per_row) <= 1 or bool(src.get("fast_latest_only", False)):
                # O(N) single-pass hash arg_max (1 latest pre-cutoff text per row)
                sql = (
                    f"SELECT ex.row_id, "
                    f"  min((epoch_us(ex.seed_time) - epoch_us(c.{_quote(tcol)})) / 86400000000.0) AS age_days, "
                    f"  arg_max(c.__tidx, struct_pack(t := c.{_quote(tcol)}, k := c.__tidx)) AS tidx "
                    f"FROM examples ex "
                    f"JOIN child_tbl c ON c.{_quote(link)} = ex.{_quote(entity_key)} "
                    f"  AND c.{_quote(tcol)} < ex.seed_time "
                    f"GROUP BY ex.row_id"
                )
            else:
                sql = (
                    f"SELECT row_id, age_days, tidx FROM ("
                    f"  SELECT ex.row_id, "
                    f"    (epoch_us(ex.seed_time) - epoch_us(c.{_quote(tcol)})) / 86400000000.0 AS age_days, "
                    f"    c.__tidx AS tidx, "
                    f"    row_number() OVER (PARTITION BY ex.row_id ORDER BY c.{_quote(tcol)} DESC, c.__tidx DESC) AS rn "
                    f"  FROM examples ex "
                    f"  JOIN child_tbl c ON c.{_quote(link)} = ex.{_quote(entity_key)} "
                    f"    AND c.{_quote(tcol)} < ex.seed_time "
                    f") WHERE rn <= {int(max_events_per_row)}"
                )
            return con.execute(sql).df()

        # kind == "parent": 2-hop child -> parent
        cname = src["child_table"]
        clink = src["child_link"]
        ctime = src["child_time"]
        plink = src["parent_link"]
        pname = src["parent_table"]
        pkey = src["parent_key"]
        ptime = src.get("parent_time")

        cbase = snap.frames[cname][[clink, plink, ctime]].copy()
        pkeep = [pkey] + ([ptime] if ptime and ptime in snap.frames[pname].columns else [])
        pbase = snap.frames[pname][pkeep].copy()
        pbase["__tidx"] = np.arange(len(pbase), dtype=np.int64)
        con.register("child_tbl", sanitize_frame_for_duckdb(cbase))
        con.register("parent_tbl", sanitize_frame_for_duckdb(pbase))
        ptime_cond = f" AND p.{_quote(ptime)} < ex.seed_time" if ptime else ""
        if int(max_events_per_row) <= 1 or bool(src.get("fast_latest_only", False)):
            sql = (
                f"SELECT ex.row_id, "
                f"  min((epoch_us(ex.seed_time) - epoch_us(c.{_quote(ctime)})) / 86400000000.0) AS age_days, "
                f"  arg_max(p.__tidx, struct_pack(t := c.{_quote(ctime)}, k := p.__tidx)) AS tidx "
                f"FROM examples ex "
                f"JOIN child_tbl c ON c.{_quote(clink)} = ex.{_quote(entity_key)} "
                f"  AND c.{_quote(ctime)} < ex.seed_time "
                f"JOIN parent_tbl p ON p.{_quote(pkey)} = c.{_quote(plink)}{ptime_cond} "
                f"GROUP BY ex.row_id"
            )
        else:
            sql = (
                f"SELECT row_id, age_days, tidx FROM ("
                f"  SELECT ex.row_id, "
                f"    (epoch_us(ex.seed_time) - epoch_us(c.{_quote(ctime)})) / 86400000000.0 AS age_days, "
                f"    p.__tidx AS tidx, "
                f"    row_number() OVER (PARTITION BY ex.row_id ORDER BY c.{_quote(ctime)} DESC, p.__tidx DESC) AS rn "
                f"  FROM examples ex "
                f"  JOIN child_tbl c ON c.{_quote(clink)} = ex.{_quote(entity_key)} "
                f"    AND c.{_quote(ctime)} < ex.seed_time "
                f"  JOIN parent_tbl p ON p.{_quote(pkey)} = c.{_quote(plink)}{ptime_cond} "
                f") WHERE rn <= {int(max_events_per_row)}"
            )
        return con.execute(sql).df()
    finally:
        if con is not None:
            con.close()
        tmp_ctx.cleanup()


def _aggregate_embeddings_for_source(
    n_examples: int,
    row_id_to_pos: dict[int, int],
    pairs: pd.DataFrame,
    src_frame: pd.DataFrame,
    text_cols: list[str],
    *,
    is_entity: bool,
    decay_tau_days: float,
    backend: str,
    model_name: str,
    model_revision: str | None = None,
    text_prefix: str | None = None,
    local_files_only: bool = False,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    encode_chunk_size: int | None = None,
    batch_size: int,
    device: str,
    max_unique_texts: int,
    fitted_tfidf_state: dict[str, Any] | None = None,
    fitted_svd_components: np.ndarray | None = None,
    train_count: int | None = None,
    n_components: int = DEFAULT_TEXT_SVD_COMPONENTS,
    seed: int = 0,
    encoder_cache: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Aggregate deduplicated pre-cutoff embeddings into dense SVD + drift + length features."""
    if len(pairs) == 0:
        return {}, {"fitted": False}

    default_chunk_size = (
        DEFAULT_ST_CHUNK_SIZE if backend == "sentence_transformers" else DEFAULT_ENCODE_CHUNK_SIZE
    )
    eff_chunk_size = default_chunk_size if encode_chunk_size is None else int(encode_chunk_size)
    if eff_chunk_size < 1:
        raise ValueError(f"encode_chunk_size must be >= 1, got {encode_chunk_size!r}")

    # Map pairs to example positions and concatenate text ONLY for unique referenced rows
    pos_arr = pairs["row_id"].map(row_id_to_pos).to_numpy(dtype=np.int64)
    tidx_arr = pairs["tidx"].to_numpy(dtype=np.int64)
    age_arr = np.maximum(0.0, pairs["age_days"].to_numpy(dtype=np.float64))

    uniq_tidx, inv_tidx = np.unique(tidx_arr, return_inverse=True)
    uniq_row_texts = _concat_table_text(src_frame.iloc[uniq_tidx], text_cols).tolist()
    raw_vals = [uniq_row_texts[i] for i in inv_tidx]
    nonempty_mask = np.fromiter((len(t) > 0 for t in raw_vals), dtype=bool, count=len(raw_vals))
    if not nonempty_mask.any():
        return {}, {"fitted": False}

    pos_arr = pos_arr[nonempty_mask]
    age_arr = age_arr[nonempty_mask]
    texts_valid = [t for t, keep in zip(raw_vals, nonempty_mask) if keep]
    char_lens = np.fromiter((len(t) for t in texts_valid), dtype=np.float64, count=len(texts_valid))
    word_cnts = np.fromiter(
        (_estimate_word_count(t) for t in texts_valid), dtype=np.float64, count=len(texts_valid)
    )

    # Deduplicate unique texts in deterministic lexicographical order (strictly among pre-cutoff rows)
    # so sparse/dense accumulation order and TF-IDF fitting are 100% independent of DuckDB row order
    # and eval split contents. Never drop train or prediction pairs.
    uniq_texts = sorted(set(texts_valid))
    uniq_map = {txt: i for i, txt in enumerate(uniq_texts)}
    txt_ids = np.fromiter((uniq_map[t] for t in texts_valid), dtype=np.int64, count=len(texts_valid))

    # Canonical pair ordering per example guarantees bit-reproducible pooling regardless of DuckDB threads
    pair_order = np.lexsort((age_arr, txt_ids, pos_arr))
    pos_arr = pos_arr[pair_order]
    age_arr = age_arr[pair_order]
    char_lens = char_lens[pair_order]
    word_cnts = word_cnts[pair_order]
    txt_ids = txt_ids[pair_order]

    cnt = np.zeros(n_examples, dtype=np.float64)
    char_sum = np.zeros(n_examples, dtype=np.float64)
    word_sum = np.zeros(n_examples, dtype=np.float64)
    np.add.at(cnt, pos_arr, 1.0)
    np.add.at(char_sum, pos_arr, char_lens)
    np.add.at(word_sum, pos_arr, word_cnts)
    has_text = cnt > 0

    resolved_prefix = resolve_text_prefix(model_name, text_prefix)
    tfidf_state_out: dict[str, Any] | None = None
    cos_drift: np.ndarray | None = None

    if backend == "tfidf":
        # Memory-safe sparse CSR TF-IDF path (zero dense .toarray() allocation!)
        if fitted_tfidf_state is None:
            n_tr_vocab = n_examples if train_count is None else int(train_count)
            if n_tr_vocab <= 0:
                return {}, {"fitted": False}
            tr_mask_pairs = pos_arr < n_tr_vocab
            tr_uids = np.unique(txt_ids[tr_mask_pairs])
            if len(tr_uids) == 0:
                return {}, {"fitted": False}
            if int(max_unique_texts) > 0 and len(tr_uids) > int(max_unique_texts):
                # Deterministic random subsample of unique training texts for vocabulary fitting only
                rng = np.random.default_rng(int(seed))
                sampled_idx = rng.choice(len(tr_uids), size=int(max_unique_texts), replace=False)
                sampled_idx.sort()
                tr_uids = tr_uids[sampled_idx]
            tr_corpus = [uniq_texts[int(u)] for u in tr_uids]
            tfidf_fit = TfidfVectorizer(
                max_features=2048,
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
            )
            try:
                tfidf_fit.fit(tr_corpus)
            except ValueError:
                return {}, {"fitted": False}
            tfidf_state_out = _serialize_tfidf(tfidf_fit)
        else:
            tfidf_state_out = fitted_tfidf_state

        uniq_csr = _transform_tfidf_sparse(uniq_texts, tfidf_state_out)
        dim = int(uniq_csr.shape[1])

        w_mean = 1.0 / np.maximum(cnt[pos_arr], 1.0)
        W_mean = sp.csr_matrix(
            (w_mean, (pos_arr, txt_ids)),
            shape=(n_examples, len(uniq_texts)),
            dtype=np.float64,
        )
        mean_unit_csr = _l2_normalize_csr_f32(W_mean @ uniq_csr)

        if not is_entity:
            if not np.any(cnt >= 2):
                cos_drift = np.full(n_examples, np.nan, dtype=np.float32)
                proj_input_csr = mean_unit_csr
            else:
                w_sum = np.zeros(n_examples, dtype=np.float64)
                weights = np.exp(-age_arr / max(float(decay_tau_days), 1e-6))
                np.add.at(w_sum, pos_arr, weights)
                has_w = w_sum > 1e-12
                use_decay = has_w & (cnt >= 2)
                denom = np.where(use_decay[pos_arr], w_sum[pos_arr], 1.0)
                w_decay = np.where(use_decay[pos_arr], weights / denom, 0.0)
                W_decay = sp.csr_matrix(
                    (w_decay, (pos_arr, txt_ids)),
                    shape=(n_examples, len(uniq_texts)),
                    dtype=np.float64,
                )
                decay_unit_csr = _l2_normalize_csr_f32(W_decay @ uniq_csr)
                dot = np.asarray(mean_unit_csr.multiply(decay_unit_csr).sum(axis=1), dtype=np.float32).ravel()
                cos_drift = np.where(has_text & (cnt >= 2), dot, np.nan).astype(np.float32)
                if np.all(use_decay[has_text]):
                    proj_input_csr = decay_unit_csr
                else:
                    sel_decay = sp.diags(use_decay.astype(np.float32), format="csr")
                    sel_mean = sp.diags((~use_decay).astype(np.float32), format="csr")
                    proj_input_csr = (sel_decay @ decay_unit_csr + sel_mean @ mean_unit_csr).tocsr()
        else:
            proj_input_csr = mean_unit_csr

        if fitted_svd_components is None:
            n_tr = train_count if train_count is not None else n_examples
            tr_valid_idx = np.flatnonzero(has_text[:n_tr])
            if len(tr_valid_idx) < 5 or dim < 2:
                return {}, {"fitted": False}
            tr_fit_idx = tr_valid_idx[evenly_spaced_positions(len(tr_valid_idx), 100_000)]
            X_tr_fit = proj_input_csr[tr_fit_idx]
            k = min(int(n_components), dim - 1, len(tr_fit_idx) - 1)
            if k < 1:
                return {}, {"fitted": False}
            svd = TruncatedSVD(n_components=k, random_state=int(seed))
            svd.fit(X_tr_fit)
            svd_components = np.ascontiguousarray(svd.components_, dtype=np.float32)
        else:
            svd_components = np.ascontiguousarray(fitted_svd_components, dtype=np.float32)
            k = int(svd_components.shape[0])

        proj = np.asarray(proj_input_csr @ svd_components.T, dtype=np.float32)
        proj[~has_text] = np.nan
    else:
        # Chunked dense neural embedding path: encode_fn callback OR sentence_transformers.
        # Encodes uniq_texts in bounded chunks and accumulates directly per example without ever
        # materializing a full (len(uniq_texts), dim) embedding matrix in RAM.
        use_encode_fn = encode_fn is not None or backend == "encode_fn"
        if use_encode_fn and encode_fn is None:
            raise ValueError("encode_fn must be provided when backend='encode_fn'")

        if fitted_svd_components is None:
            n_tr_check = train_count if train_count is not None else n_examples
            if n_tr_check <= 0 or int(has_text[:n_tr_check].sum()) < 5:
                return {}, {"fitted": False}

        # Sort pairs stably by txt_ids; since uniq_texts is lexicographically sorted and pairs are
        # pre-sorted by (pos, txt_id, age), iterating chunks [start, end) accumulates every example's
        # pairs in exact canonical (text, age) order regardless of chunk_size, batch size, or eval rows.
        order_by_txt = np.argsort(txt_ids, kind="mergesort")
        sorted_tid = txt_ids[order_by_txt]
        sorted_pos = pos_arr[order_by_txt]

        has_multi_any = bool(np.any(cnt >= 2))
        multi_idx = np.flatnonzero(cnt >= 2) if (not is_entity and has_multi_any) else np.empty(0, dtype=np.int64)
        need_decay = len(multi_idx) > 0
        pos_to_dslot: np.ndarray | None = None
        sorted_w: np.ndarray | None = None
        w_sum: np.ndarray | None = None
        if need_decay:
            pos_to_dslot = np.full(n_examples, -1, dtype=np.int64)
            pos_to_dslot[multi_idx] = np.arange(len(multi_idx), dtype=np.int64)
            weights = np.exp(-age_arr / max(float(decay_tau_days), 1e-6))
            w_sum = np.zeros(n_examples, dtype=np.float64)
            np.add.at(w_sum, pos_arr, weights)
            sorted_w = weights[order_by_txt]
        del order_by_txt

        # At replay time with at most 1 text per row, project each chunk directly into (n_examples, k)
        # without allocating an (n_examples, dim) accumulator.
        direct_replay_proj = (fitted_svd_components is not None) and (not has_multi_any)
        svd_components_in: np.ndarray | None = (
            np.ascontiguousarray(fitted_svd_components, dtype=np.float32)
            if fitted_svd_components is not None
            else None
        )
        local_cache = encoder_cache if encoder_cache is not None else {}

        dim: int | None = None
        acc_dtype: Any = np.float32
        mean_acc: np.ndarray | None = None
        decay_acc: np.ndarray | None = None
        proj_direct: np.ndarray | None = None
        pair_subchunk = 65_536

        for start in range(0, len(uniq_texts), eff_chunk_size):
            end = min(len(uniq_texts), start + eff_chunk_size)
            chunk_texts = uniq_texts[start:end]
            if use_encode_fn:
                assert encode_fn is not None
                chunk_emb = _encode_unique_fn(
                    chunk_texts,
                    encode_fn=encode_fn,
                    chunk_size=eff_chunk_size,
                    text_prefix=resolved_prefix,
                )
            else:
                chunk_emb = _encode_unique_st(
                    chunk_texts,
                    model_name=model_name,
                    model_revision=model_revision,
                    text_prefix=resolved_prefix,
                    local_files_only=local_files_only,
                    batch_size=batch_size,
                    device=device,
                    encoder_cache=local_cache,
                )
                c_norms = np.linalg.norm(chunk_emb, axis=1, keepdims=True)
                chunk_emb = np.where(
                    c_norms > 1e-8, chunk_emb / np.maximum(c_norms, 1e-8), 0.0
                ).astype(np.float32)

            c_dim = int(chunk_emb.shape[1])
            if dim is None:
                dim = c_dim
                if direct_replay_proj:
                    assert svd_components_in is not None
                    if int(svd_components_in.shape[1]) != dim:
                        raise ValueError(
                            f"Fitted SVD dim {svd_components_in.shape[1]} != encoder dim {dim}"
                        )
                    proj_direct = np.full(
                        (n_examples, int(svd_components_in.shape[0])), np.nan, dtype=np.float32
                    )
                else:
                    # Use float64 accumulators for multi-event summation when bounded (<= 1 GiB)
                    acc_dtype = (
                        np.float64
                        if (has_multi_any and (n_examples * dim <= 125_000_000))
                        else np.float32
                    )
                    mean_acc = np.zeros((n_examples, dim), dtype=acc_dtype)
                    if need_decay:
                        decay_acc = np.zeros((len(multi_idx), dim), dtype=acc_dtype)
            elif c_dim != dim:
                raise ValueError(
                    f"Encoder returned inconsistent embedding dimension {c_dim} != {dim}"
                )

            p_start = int(np.searchsorted(sorted_tid, start, side="left"))
            p_end = int(np.searchsorted(sorted_tid, end, side="left"))
            if p_start >= p_end:
                continue

            if direct_replay_proj:
                assert proj_direct is not None and svd_components_in is not None
                chunk_proj = (chunk_emb @ svd_components_in.T).astype(np.float32)
                for ps in range(p_start, p_end, pair_subchunk):
                    pe = min(p_end, ps + pair_subchunk)
                    proj_direct[sorted_pos[ps:pe]] = chunk_proj[sorted_tid[ps:pe] - start]
            else:
                assert mean_acc is not None
                for ps in range(p_start, p_end, pair_subchunk):
                    pe = min(p_end, ps + pair_subchunk)
                    sub_pos = sorted_pos[ps:pe]
                    sub_ltid = sorted_tid[ps:pe] - start
                    sub_vecs = chunk_emb[sub_ltid]
                    if not has_multi_any:
                        mean_acc[sub_pos] = sub_vecs
                    else:
                        np.add.at(mean_acc, sub_pos, sub_vecs)
                        if need_decay:
                            assert (
                                pos_to_dslot is not None
                                and sorted_w is not None
                                and decay_acc is not None
                            )
                            sub_dslot = pos_to_dslot[sub_pos]
                            d_mask = sub_dslot >= 0
                            if d_mask.any():
                                sub_w = sorted_w[ps:pe][d_mask]
                                np.add.at(
                                    decay_acc,
                                    sub_dslot[d_mask],
                                    sub_vecs[d_mask].astype(acc_dtype, copy=False) * sub_w[:, None],
                                )

        assert dim is not None
        if direct_replay_proj:
            assert proj_direct is not None and svd_components_in is not None
            svd_components = svd_components_in
            k = int(svd_components.shape[0])
            proj = proj_direct
            proj[~has_text] = np.nan
            if not is_entity:
                cos_drift = np.full(n_examples, np.nan, dtype=np.float32)
        else:
            assert mean_acc is not None
            # Normalize mean_acc in-place in row blocks (no second (n_examples, dim) copy)
            row_chunk = 200_000
            for rs in range(0, n_examples, row_chunk):
                re_ = min(n_examples, rs + row_chunk)
                block = mean_acc[rs:re_]
                ht_b = has_text[rs:re_]
                if ht_b.any():
                    if has_multi_any:
                        block[ht_b] /= cnt[rs:re_][ht_b, None].astype(acc_dtype)
                    norms = np.linalg.norm(block, axis=1, keepdims=True)
                    valid_n = norms.ravel() > 1e-8
                    block[valid_n] /= norms[valid_n]
                    block[~valid_n] = 0.0

            if not is_entity:
                cos_drift = np.full(n_examples, np.nan, dtype=np.float32)
                if need_decay:
                    assert decay_acc is not None and w_sum is not None
                    w_multi = w_sum[multi_idx]
                    has_w_multi = w_multi > 1e-12
                    if has_w_multi.any():
                        decay_acc[has_w_multi] /= w_multi[has_w_multi, None].astype(acc_dtype)
                    d_norms = np.linalg.norm(decay_acc, axis=1, keepdims=True)
                    valid_d = d_norms.ravel() > 1e-8
                    decay_acc[valid_d] /= d_norms[valid_d]
                    decay_acc[~valid_d] = 0.0
                    cos_drift[multi_idx] = np.sum(
                        mean_acc[multi_idx].astype(np.float32, copy=False)
                        * decay_acc.astype(np.float32, copy=False),
                        axis=1,
                    ).astype(np.float32)
                    if has_w_multi.any():
                        mean_acc[multi_idx[has_w_multi]] = decay_acc[has_w_multi]
                    del decay_acc

            if svd_components_in is None:
                n_tr = train_count if train_count is not None else n_examples
                tr_valid_idx = np.flatnonzero(has_text[:n_tr])
                if len(tr_valid_idx) < 5 or dim < 2:
                    return {}, {"fitted": False}
                tr_fit_idx = tr_valid_idx[evenly_spaced_positions(len(tr_valid_idx), 100_000)]
                X_tr_fit = np.asarray(mean_acc[tr_fit_idx], dtype=np.float32)
                k = min(int(n_components), dim - 1, len(tr_fit_idx) - 1)
                if k < 1:
                    return {}, {"fitted": False}
                svd = TruncatedSVD(n_components=k, random_state=int(seed))
                svd.fit(X_tr_fit)
                svd_components = np.ascontiguousarray(svd.components_, dtype=np.float32)
            else:
                svd_components = svd_components_in
                k = int(svd_components.shape[0])

            proj = np.full((n_examples, k), np.nan, dtype=np.float32)
            svd_t = svd_components.T
            for rs in range(0, n_examples, row_chunk):
                re_ = min(n_examples, rs + row_chunk)
                ht_b = has_text[rs:re_]
                if ht_b.any():
                    block_proj = (
                        np.asarray(mean_acc[rs:re_], dtype=np.float32) @ svd_t
                    ).astype(np.float32)
                    block_proj[~ht_b] = np.nan
                    proj[rs:re_] = block_proj

    out_cols: dict[str, np.ndarray] = {}
    for j in range(k):
        out_cols[f"svd_{j:02d}"] = proj[:, j]
    out_cols["char_len"] = np.where(has_text, char_sum / np.maximum(cnt, 1.0), np.nan).astype(np.float32)
    out_cols["word_cnt"] = np.where(has_text, word_sum / np.maximum(cnt, 1.0), np.nan).astype(np.float32)
    out_cols["has_text"] = has_text.astype(np.float32)
    if cos_drift is not None:
        out_cols["decay_cos_sim"] = cos_drift

    state = {
        "fitted": True,
        "svd_components": svd_components,
        "tfidf_state": tfidf_state_out,
        "n_components": int(k),
        "n_unique_encoded": int(len(uniq_texts)),
        "coverage": round(float(has_text.mean()), 4),
    }
    return out_cols, state


def build_text_features(
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    cutoff_column: str | None,
    time_columns: dict[str, str],
    key_columns: list[str],
    train_count: int,
    entity_table: str | None = None,
    primary_keys: dict[str, str | None] | None = None,
    foreign_keys: dict[str, dict[str, str]] | None = None,
    backend: str = "auto",
    model_name: str = DEFAULT_TEXT_MODEL,
    model_revision: str | None = None,
    text_prefix: str | None = None,
    local_files_only: bool = False,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    encode_chunk_size: int | None = None,
    n_components: int = DEFAULT_TEXT_SVD_COMPONENTS,
    max_sources: int = DEFAULT_MAX_SOURCES,
    filter_target_names: bool = False,
    max_cols_per_table: int = DEFAULT_MAX_COLS_PER_TABLE,
    min_mean_chars: float = 18.0,
    min_multiword_ratio: float = 0.25,
    min_unique: int = 20,
    max_events_per_row: int = DEFAULT_MAX_CHILD_EVENTS_PER_ROW,
    max_unique_texts: int = DEFAULT_MAX_UNIQUE_TEXTS,
    decay_tau_days: float = DEFAULT_DECAY_TAU_DAYS,
    batch_size: int = 1024,
    device: str = "auto",
    threads: int | None = None,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
    seed: int = 0,
    encoder_cache: dict[str, Any] | None = None,
) -> TextBuildResult:
    """Discover text sources, encode all train/eval texts in bounded chunks, and fit SVD.

    By default (``max_events_per_row=1``), each timed child or parent-of-child text source
    uses the single latest pre-cutoff text per row uniformly regardless of table size;
    pass ``max_events_per_row > 1`` to enable multi-event exponential-decay pooling.
    ``max_unique_texts`` caps only the deterministic random training-corpus sample used
    to fit the ``TfidfVectorizer`` vocabulary; no train or prediction pairs are dropped.
    Set ``filter_target_names=True`` if feature tables may contain in-place target/label columns.
    """
    resolved_model = resolve_text_model_name(model_name)
    resolved_backend = _resolve_backend(backend, has_encode_fn=(encode_fn is not None))
    eff_chunk_size = (
        (DEFAULT_ST_CHUNK_SIZE if resolved_backend == "sentence_transformers" else DEFAULT_ENCODE_CHUNK_SIZE)
        if encode_chunk_size is None
        else int(encode_chunk_size)
    )
    if eff_chunk_size < 1:
        raise ValueError(f"encode_chunk_size must be >= 1, got {encode_chunk_size!r}")
    resolved_revision = resolve_text_model_revision(resolved_model, model_revision)
    resolved_prefix = resolve_text_prefix(resolved_model, text_prefix)
    empty_plan: dict[str, Any] = {
        "version": "toqan-text-v1",
        "backend": resolved_backend,
        "model_name": resolved_model,
        "model_revision": resolved_revision,
        "text_prefix": resolved_prefix,
        "local_files_only": bool(local_files_only),
        "encode_chunk_size": int(eff_chunk_size),
        "entity_key": None,
        "sources": [],
        "kept_columns": [],
    }
    if not tables or len(examples) == 0 or train_count <= 0:
        return TextBuildResult(features=examples[["row_id"]].copy(), plan=empty_plan, stats={"n_sources": 0})

    keys = [k for k in key_columns if k != cutoff_column]
    entity_key = next((k for k in keys if k in examples.columns), None)
    if entity_key is None:
        return TextBuildResult(features=examples[["row_id"]].copy(), plan=empty_plan, stats={"n_sources": 0})

    snap = Snapshot(
        infer_snapshot_spec(
            tables,
            dict(time_columns),
            key_columns=keys,
            primary_keys=primary_keys,
            foreign_keys=foreign_keys,
        ),
        dict(tables),
    )
    ex_keyed = pd.DataFrame({
        "row_id": examples["row_id"].to_numpy(),
        entity_key: examples[entity_key].to_numpy(),
        "seed_time": (
            _to_naive_timestamps(examples[cutoff_column])
            if cutoff_column and cutoff_column in examples.columns
            else pd.Timestamp(_FIXED_CUTOFF)
        ),
    })

    train_cutoffs = sorted(pd.Timestamp(c) for c in ex_keyed["seed_time"].iloc[:train_count].dropna().unique())
    last_train_cutoff = train_cutoffs[-1] if train_cutoffs else None

    sources = _discover_text_sources(
        snap,
        entity_key=entity_key,
        entity_table=entity_table,
        last_train_cutoff=last_train_cutoff,
        max_sources=max_sources,
        filter_target_names=filter_target_names,
        max_cols_per_table=max_cols_per_table,
        min_mean_chars=min_mean_chars,
        min_multiword_ratio=min_multiword_ratio,
        min_unique=min_unique,
    )
    if not sources:
        return TextBuildResult(features=examples[["row_id"]].copy(), plan=empty_plan, stats={"n_sources": 0})

    row_id_to_pos = {int(rid): i for i, rid in enumerate(ex_keyed["row_id"].tolist())}
    feat_cols: dict[str, np.ndarray] = {"row_id": ex_keyed["row_id"].to_numpy()}
    fitted_sources: list[dict[str, Any]] = []
    stats_sources: list[dict[str, Any]] = []
    cache = encoder_cache if encoder_cache is not None else {}

    for src in sources:
        src_tbl = src["table"] if src["kind"] != "parent" else src["parent_table"]
        pairs = _extract_source_pairs(
            snap,
            ex_keyed,
            src,
            entity_key=entity_key,
            max_events_per_row=max_events_per_row,
            threads=threads,
            memory_limit=memory_limit,
            temp_directory=temp_directory,
        )
        cols_dict, state = _aggregate_embeddings_for_source(
            len(ex_keyed),
            row_id_to_pos,
            pairs,
            snap.frames[src_tbl],
            src["columns"],
            is_entity=(src["kind"] == "entity"),
            decay_tau_days=decay_tau_days,
            backend=resolved_backend,
            model_name=resolved_model,
            model_revision=resolved_revision,
            text_prefix=resolved_prefix,
            local_files_only=local_files_only,
            encode_fn=encode_fn,
            encode_chunk_size=eff_chunk_size,
            batch_size=batch_size,
            device=device,
            max_unique_texts=max_unique_texts,
            train_count=train_count,
            n_components=n_components,
            seed=seed,
            encoder_cache=cache,
        )
        if not state.get("fitted"):
            continue
        prefix = _text_source_prefix(str(src["name"]))
        added_names: list[str] = []
        for suffix, arr in cols_dict.items():
            cname = f"{prefix}{suffix}"
            if cname in feat_cols:
                raise ValueError(f"Duplicate text feature column {cname!r}")
            if _SAFE_COL_RE.match(cname):
                feat_cols[cname] = arr
                added_names.append(cname)
        src_entry = dict(src)
        src_entry["svd_components"] = _encode_f32_array(state["svd_components"])
        src_entry["n_components"] = int(state["n_components"])
        if state["tfidf_state"] is not None:
            src_entry.update(state["tfidf_state"])
        src_entry["out_columns"] = added_names
        fitted_sources.append(src_entry)
        stats_sources.append({
            "name": src["name"],
            "kind": src["kind"],
            "columns": src["columns"],
            "n_components": int(state["n_components"]),
            "n_unique_encoded": int(state["n_unique_encoded"]),
            "coverage": float(state["coverage"]),
        })

    out_df = pd.DataFrame(feat_cols)
    kept = [str(c) for c in out_df.columns[1:]]
    plan = {
        "version": "toqan-text-v1",
        "backend": resolved_backend,
        "model_name": resolved_model,
        "model_revision": resolved_revision,
        "text_prefix": resolved_prefix,
        "local_files_only": bool(local_files_only),
        "encode_chunk_size": int(eff_chunk_size),
        "entity_key": str(entity_key),
        "entity_table": str(entity_table) if entity_table is not None else None,
        "cutoff_column": str(cutoff_column) if cutoff_column is not None else None,
        "time_columns": {str(k): str(v) for k, v in time_columns.items()},
        "key_columns": [str(k) for k in keys],
        "primary_keys": (
            {str(k): (str(v) if v is not None else None) for k, v in primary_keys.items()}
            if primary_keys is not None
            else None
        ),
        "foreign_keys": (
            {str(k): {str(fk): str(tgt) for fk, tgt in v.items()} for k, v in foreign_keys.items()}
            if foreign_keys is not None
            else None
        ),
        "decay_tau_days": float(decay_tau_days),
        "max_events_per_row": int(max_events_per_row),
        "max_unique_texts": int(max_unique_texts),
        "batch_size": int(batch_size),
        "device": str(device),
        "sources": fitted_sources,
        "kept_columns": kept,
    }
    return TextBuildResult(
        features=out_df,
        plan=plan,
        stats={
            "backend": resolved_backend,
            "model_name": resolved_model,
            "model_revision": resolved_revision,
            "text_prefix": resolved_prefix,
            "n_sources": len(fitted_sources),
            "n_features": len(kept),
            "sources": stats_sources,
        },
    )


def apply_text_plan(
    plan: dict[str, Any],
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    encode_chunk_size: int | None = None,
    local_files_only: bool | None = None,
    threads: int | None = None,
    memory_limit: str | None = None,
    temp_directory: str | os.PathLike[str] | None = None,
    encoder_cache: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Replay a fitted text feature plan point-in-time on new examples (leak-free replay)."""
    kept = list(plan.get("kept_columns") or [])
    sources = list(plan.get("sources") or [])
    entity_key = plan.get("entity_key")
    if not kept or not sources or not entity_key or len(examples) == 0:
        return examples[["row_id"]].copy()
    _require_unique_text_sources(sources)

    plan_backend = str(plan.get("backend", "tfidf"))
    eff_backend = "encode_fn" if encode_fn is not None else plan_backend
    if eff_backend == "encode_fn" and encode_fn is None:
        raise ValueError(
            "Plan was built with backend='encode_fn'; pass encode_fn=... to apply_text_plan()."
        )
    default_chunk_size = (
        DEFAULT_ST_CHUNK_SIZE if eff_backend == "sentence_transformers" else DEFAULT_ENCODE_CHUNK_SIZE
    )
    eff_chunk_size = (
        int(encode_chunk_size)
        if encode_chunk_size is not None
        else int(plan.get("encode_chunk_size", default_chunk_size))
    )
    if eff_chunk_size < 1:
        raise ValueError(f"encode_chunk_size must be >= 1, got {eff_chunk_size!r}")
    eff_local_files_only = (
        bool(local_files_only)
        if local_files_only is not None
        else bool(plan.get("local_files_only", False))
    )
    plan_model = resolve_text_model_name(str(plan.get("model_name", DEFAULT_TEXT_MODEL)))
    plan_prefix = (
        str(plan["text_prefix"])
        if "text_prefix" in plan and plan["text_prefix"] is not None
        else resolve_text_prefix(plan_model, None)
    )

    cutoff_column = plan.get("cutoff_column")
    time_columns = plan.get("time_columns") or {}
    keys = plan.get("key_columns") or []
    snap = Snapshot(
        infer_snapshot_spec(
            tables,
            dict(time_columns),
            key_columns=keys,
            primary_keys=plan.get("primary_keys"),
            foreign_keys=plan.get("foreign_keys"),
        ),
        dict(tables),
    )
    ex_keyed = pd.DataFrame({
        "row_id": examples["row_id"].to_numpy(),
        entity_key: examples[entity_key].to_numpy(),
        "seed_time": (
            _to_naive_timestamps(examples[cutoff_column])
            if cutoff_column and cutoff_column in examples.columns
            else pd.Timestamp(_FIXED_CUTOFF)
        ),
    })

    row_id_to_pos = {int(rid): i for i, rid in enumerate(ex_keyed["row_id"].tolist())}
    feat_cols: dict[str, np.ndarray] = {"row_id": ex_keyed["row_id"].to_numpy()}
    cache = encoder_cache if encoder_cache is not None else {}

    for src in sources:
        src_tbl = src["table"] if src["kind"] != "parent" else src["parent_table"]
        if src_tbl not in snap.frames:
            continue
        pairs = _extract_source_pairs(
            snap,
            ex_keyed,
            src,
            entity_key=entity_key,
            max_events_per_row=int(plan.get("max_events_per_row", DEFAULT_MAX_CHILD_EVENTS_PER_ROW)),
            threads=threads,
            memory_limit=memory_limit,
            temp_directory=temp_directory,
        )

        # Decode pure-JSON SVD components (with graceful fallback for legacy in-memory plans)
        svd_components: np.ndarray | None = None
        if src.get("svd_components") is not None:
            svd_components = _decode_f32_array(src["svd_components"])
        elif src.get("_svd") is not None:
            svd_components = np.ascontiguousarray(src["_svd"].components_, dtype=np.float32)

        # Decode pure-JSON TF-IDF state (with graceful fallback for legacy in-memory plans)
        tfidf_state: dict[str, Any] | None = None
        if src.get("tfidf_vocabulary") is not None:
            tfidf_state = {
                "tfidf_vocabulary": src["tfidf_vocabulary"],
                "tfidf_idf": src["tfidf_idf"],
                "tfidf_ngram_range": src.get("tfidf_ngram_range", [1, 2]),
                "tfidf_sublinear_tf": src.get("tfidf_sublinear_tf", True),
                "tfidf_max_features": src.get("tfidf_max_features"),
                "tfidf_token_pattern": src.get("tfidf_token_pattern", r"(?u)\b\w\w+\b"),
                "tfidf_norm": src.get("tfidf_norm", "l2"),
            }
        elif src.get("_tfidf") is not None:
            tfidf_state = _serialize_tfidf(src["_tfidf"])

        n_comp = (
            int(svd_components.shape[0])
            if svd_components is not None
            else int(src.get("n_components", DEFAULT_TEXT_SVD_COMPONENTS))
        )

        cols_dict, _ = _aggregate_embeddings_for_source(
            len(ex_keyed),
            row_id_to_pos,
            pairs,
            snap.frames[src_tbl],
            src["columns"],
            is_entity=(src["kind"] == "entity"),
            decay_tau_days=float(plan.get("decay_tau_days", DEFAULT_DECAY_TAU_DAYS)),
            backend=eff_backend,
            model_name=plan_model,
            model_revision=plan.get("model_revision"),
            text_prefix=plan_prefix,
            local_files_only=eff_local_files_only,
            encode_fn=encode_fn,
            encode_chunk_size=eff_chunk_size,
            batch_size=int(plan.get("batch_size", 1024)),
            device=str(plan.get("device", "auto")),
            max_unique_texts=int(plan.get("max_unique_texts", DEFAULT_MAX_UNIQUE_TEXTS)),
            fitted_tfidf_state=tfidf_state,
            fitted_svd_components=svd_components,
            n_components=n_comp,
            encoder_cache=cache,
        )
        prefix = _text_source_prefix(str(src["name"]))
        for suffix, arr in cols_dict.items():
            cname = f"{prefix}{suffix}"
            feat_cols[cname] = arr

    data: dict[str, Any] = {"row_id": ex_keyed["row_id"].to_numpy()}
    for col in kept:
        # A whole batch without text must match a missing row in a mixed batch.
        missing = 0.0 if col.endswith("__has_text") else np.nan
        data[col] = feat_cols[col] if col in feat_cols else np.full(len(ex_keyed), missing, dtype=np.float32)
    return pd.DataFrame(data)
