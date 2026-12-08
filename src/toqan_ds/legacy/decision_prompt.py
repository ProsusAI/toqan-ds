# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""[LEGACY] Deterministic Decision-Model Prompt, Lite-Table, and Readout baselines.

Provides deterministic text serialization, prompt assembly, and answer-token readout
utilities alongside :mod:`toqan_ds.legacy.event_sequence`:

- **Lite-table & compact candidate views:** :func:`format_lite_table` (priority-ordered
  ``name: value`` lines capped within ``budget_tokens=250``) and :func:`render_compact_row`
  (single-line ``name: value | ...`` candidate descriptions).
- **Decision protocols & prompts:** :class:`ProtocolCard` for ``binary``, ``count`` (fixed
  12-class log-spaced edges :data:`EDGES_12` or train-only quantile bins
  :func:`fit_quantile_bins`), ``ranking`` (deterministic SHA-256 candidate shuffling via
  :func:`layout_candidates` with explicit ``position: n | ...`` lines), and ``uplift``
  (paired prompts differing solely in the ``Treatment arm:`` line).
- **Single-pass answer-token readouts:** :class:`DecisionReadout`,
  :func:`restricted_softmax`, :func:`average_two_order_probs`, :func:`uplift_score`, and the
  train-only 12-class log-space count decoders (:func:`fit_count_block`,
  :func:`decode_count` supporting decoders ``A`` peak+neighbours, ``B`` log-mean,
  ``C`` cumulative-median, and ``D`` expected-median, plus validation-only
  :func:`select_count_decoder`).
"""

from __future__ import annotations

import bisect
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence, Union

import numpy as np

from .event_sequence import (
    DEFAULT_MAX_CHARS,
    DEFAULT_PRIVACY,
    NULL_TEXT,
    EventLeakageError,
    EventSequenceError,
    PrivacyConfig,
    RenderedEventSequence,
    Tokenizer,
    _clean_text,
    _is_null,
    count_tokens,
    format_number,
    format_value,
)

LEGACY_LITE_TABLE_VERSION = "1"
LEGACY_PROMPT_VERSION = "1"
LEGACY_RANKING_SHUFFLE_VERSION = "1"
COUNT_BLOCK_SCHEMA = "toqan-legacy-count-block/1"

EDGES_12: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 7.0, 12.0, 23.0, 40.0, 73.0, 130.0, 250.0)
COUNT_DECODERS: tuple[str, ...] = ("A", "B", "C", "D")
Q_POINTS = 1001
MAX_OPTION_KEYS = 26
MAX_RANKING_CAP = 99
DEFAULT_CANDIDATE_MAX_CHARS = 240
_EPS = 1e-12

_ALLOWED_COL_DTYPES = frozenset({"number", "boolean", "category", "text", "date", "id"})
_PROTOCOL_KINDS = frozenset({"binary", "count", "ranking", "uplift"})
_RULES = {
    "binary": "score = P(positive option), token probabilities renormalised over the answer tokens",
    "count": "score = expected bin = sum_i i * P(bin i) (0-based bin index); use decode_count() for continuous predictions",
    "ranking": "candidate score = P(answer token of its shown position), renormalised; use candidate_scores()",
    "uplift": "per arm: P(positive option); uplift = P(positive | arm1) - P(positive | arm0) (combine_uplift)",
}
_INSTR_LETTER = "Answer with the option letter only."
_INSTR_RANK = "Answer with the position number of the best candidate only."


class DecisionPromptError(EventSequenceError):
    """Error raised during legacy lite-table, decision-prompt, or count-readout execution."""


@dataclass(frozen=True)
class ColumnSpec:
    """One column specification for ``format_lite_table`` or ``render_compact_row``."""

    name: str
    dtype: str = "text"  # number | boolean | category | text | date | id
    priority: int = 0
    unit: str | None = None
    drop_in_lite: bool = False

    def __post_init__(self) -> None:
        if self.dtype not in _ALLOWED_COL_DTYPES:
            raise DecisionPromptError(
                f"unsupported ColumnSpec dtype {self.dtype!r}; expected one of {sorted(_ALLOWED_COL_DTYPES)}"
            )


@dataclass(frozen=True)
class RenderedLiteTable:
    """Rendered lite-table or compact single-line row representation."""

    text: str
    n_tokens: int
    budget_tokens: int
    n_columns_shown: int
    n_columns_total: int
    dropped: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()
    contract: str = "lite_table_text"
    version: str = LEGACY_LITE_TABLE_VERSION

    def __str__(self) -> str:
        return self.text


def _ordered_columns(
    columns: Sequence[ColumnSpec],
    forbidden_fields: Iterable[str] = (),
) -> tuple[list[ColumnSpec], list[str]]:
    forbidden = frozenset(str(f).casefold() for f in forbidden_fields)
    for c in columns:
        if c.name.casefold() in forbidden:
            raise EventLeakageError(f"column {c.name!r} is a forbidden (label/target) field")
    excluded = [c.name for c in columns if c.dtype == "id" or c.drop_in_lite]
    keep = [(i, c) for i, c in enumerate(columns) if c.dtype != "id" and not c.drop_in_lite]
    keep.sort(key=lambda ic: (-ic[1].priority, ic[0]))
    return [c for _, c in keep], excluded


def _fit_lines(lines: Sequence[str], sep: str, budget: int, tokenizer: Tokenizer | None) -> int:
    n = len(lines)
    while n > 0 and count_tokens(sep.join(lines[:n]), tokenizer) > budget:
        n -= 1
    return n


def format_lite_table(
    row: Mapping[str, Any],
    columns: Sequence[ColumnSpec],
    *,
    budget_tokens: int = 250,
    forbidden_fields: Iterable[str] = (),
    privacy: PrivacyConfig = DEFAULT_PRIVACY,
    tokenizer: Tokenizer | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> RenderedLiteTable:
    """[LEGACY] Render one flat row as priority-ordered ``name: value`` lines capped to ``budget_tokens``."""
    if isinstance(budget_tokens, bool) or not isinstance(budget_tokens, int) or budget_tokens < 0:
        raise DecisionPromptError(f"budget_tokens must be a non-negative int, got {budget_tokens!r}")
    cols, excluded = _ordered_columns(columns, forbidden_fields)
    lines: list[str] = []
    for spec in cols:
        val = format_value(row.get(spec.name), spec.dtype, privacy=privacy, max_chars=max_chars)
        line = f"{spec.name}: {val}"
        if spec.unit and val != NULL_TEXT:
            line += f" {spec.unit}"
        lines.append(line)
    n = _fit_lines(lines, "\n", budget_tokens, tokenizer)
    text = "\n".join(lines[:n])
    return RenderedLiteTable(
        text=text,
        n_tokens=count_tokens(text, tokenizer),
        budget_tokens=budget_tokens,
        n_columns_shown=n,
        n_columns_total=len(cols),
        dropped=tuple(c.name for c in cols[n:]),
        excluded=tuple(excluded),
        contract="lite_table_text",
        version=LEGACY_LITE_TABLE_VERSION,
    )


def render_compact_row(
    row: Mapping[str, Any],
    columns: Sequence[ColumnSpec],
    *,
    budget_tokens: int = 60,
    forbidden_fields: Iterable[str] = (),
    privacy: PrivacyConfig = DEFAULT_PRIVACY,
    tokenizer: Tokenizer | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> RenderedLiteTable:
    """[LEGACY] Render one row as a single ``name: value | name: value`` line for ranking candidates."""
    if isinstance(budget_tokens, bool) or not isinstance(budget_tokens, int) or budget_tokens < 0:
        raise DecisionPromptError(f"budget_tokens must be a non-negative int, got {budget_tokens!r}")
    cols, excluded = _ordered_columns(columns, forbidden_fields)
    parts: list[str] = []
    for spec in cols:
        val = format_value(row.get(spec.name), spec.dtype, privacy=privacy, max_chars=max_chars)
        part = f"{spec.name}: {val}"
        if spec.unit and val != NULL_TEXT:
            part += f" {spec.unit}"
        parts.append(part)
    n = _fit_lines(parts, " | ", budget_tokens, tokenizer)
    text = " | ".join(parts[:n])
    return RenderedLiteTable(
        text=text,
        n_tokens=count_tokens(text, tokenizer),
        budget_tokens=budget_tokens,
        n_columns_shown=n,
        n_columns_total=len(cols),
        dropped=tuple(c.name for c in cols[n:]),
        excluded=tuple(excluded),
        contract="compact_row",
        version=LEGACY_LITE_TABLE_VERSION,
    )


def option_keys(n: int) -> tuple[str, ...]:
    """Return letter option keys ``A``, ``B``, ... for ``n <= 26`` options."""
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_OPTION_KEYS:
        raise DecisionPromptError(f"n must be an int in 1..{MAX_OPTION_KEYS}, got {n!r}")
    return tuple(chr(ord("A") + i) for i in range(n))


def _quantile_type7(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def fit_quantile_bins(values: Iterable[Any], n_bins: int) -> tuple[float, ...]:
    """[LEGACY] Fit interior right-closed quantile bin edges strictly from training labels."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise DecisionPromptError(f"n_bins must be an int >= 2, got {n_bins!r}")
    vals = sorted(float(v) for v in values if not _is_null(v) and math.isfinite(float(v)))
    if not vals:
        raise DecisionPromptError("fit_quantile_bins requires at least one finite value")
    integral = all(v == math.floor(v) for v in vals)
    hi = vals[-1]
    edges: list[float] = []
    for i in range(1, n_bins):
        e = _quantile_type7(vals, i / float(n_bins))
        if integral:
            e = float(math.floor(e))
        e = float(format_number(e))
        if e >= hi:
            continue
        prev = edges[-1] if edges else -math.inf
        if e <= prev:
            continue
        if bisect.bisect_right(vals, e) - bisect.bisect_right(vals, prev) > 0:
            edges.append(e)
    return tuple(edges)


def assign_bin(value: Any, edges: Sequence[float]) -> int:
    """0-based bin index for right-closed bins ``(-inf, e1], (e1, e2], ..., (e_m, +inf)``."""
    return bisect.bisect_left(list(edges), float(value))


def bin_labels(edges: Sequence[float]) -> tuple[str, ...]:
    """Canonical range labels: ``<= e1``, ``> e1 to <= e2``, ..., ``> e_m``."""
    if not edges:
        return ("any",)
    out = [f"<= {format_number(edges[0])}"]
    for a, b in zip(edges[:-1], edges[1:]):
        out.append(f"> {format_number(a)} to <= {format_number(b)}")
    out.append(f"> {format_number(edges[-1])}")
    return tuple(out)


@dataclass(frozen=True)
class RankingLayout:
    """Deterministically shuffled 1-based candidate layout for a ranking prompt."""

    list_id: str
    order: tuple[str, ...]
    dropped: tuple[str, ...] = ()

    def position_of(self, candidate_id: Any) -> int:
        return self.order.index(str(candidate_id)) + 1

    def candidate_at(self, position: int) -> str:
        pos = int(position)
        if not 1 <= pos <= len(self.order):
            raise DecisionPromptError(f"position {position!r} out of range 1..{len(self.order)}")
        return self.order[pos - 1]

    def positions(self) -> dict[str, int]:
        return {cid: i + 1 for i, cid in enumerate(self.order)}


def shuffle_key(list_id: Any, candidate_id: Any, salt: str = "") -> str:
    """Deterministic SHA-256 sort key for listwise ranking candidate shuffling."""
    payload = "\x1f".join(
        (f"tabtext.rank.{LEGACY_RANKING_SHUFFLE_VERSION}", str(salt), str(list_id), str(candidate_id))
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def layout_candidates(
    list_id: Any,
    candidate_ids: Iterable[Any],
    salt: str = "",
    cap: int = 9,
) -> RankingLayout:
    """Deterministically shuffle ``candidate_ids`` (input-order independent) and cap to ``cap``."""
    ids = [str(c) for c in candidate_ids]
    if len(set(ids)) != len(ids):
        raise DecisionPromptError(f"duplicate candidate ids in list {list_id!r}")
    if not ids:
        raise DecisionPromptError("empty candidate list")
    if isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= MAX_RANKING_CAP:
        raise DecisionPromptError(f"cap must be an int in 1..{MAX_RANKING_CAP}, got {cap!r}")
    ranked = sorted(ids, key=lambda c: (shuffle_key(list_id, c, salt), c))
    return RankingLayout(str(list_id), tuple(ranked[:cap]), tuple(ranked[cap:]))


@dataclass(frozen=True)
class ProtocolCard:
    """[LEGACY] Decision protocol specification (``binary``, ``count``, ``ranking``, ``uplift``)."""

    kind: str
    question: str
    labels: tuple[str, ...] = ()
    positive: str | None = None
    edges: tuple[float, ...] = ()
    max_candidates: int = 9
    salt: str = ""
    arms: tuple[str, str] = ("control", "treated")
    forbidden_fields: tuple[str, ...] = ()
    instruction: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "labels", tuple(str(x) for x in self.labels))
        object.__setattr__(self, "edges", tuple(float(e) for e in self.edges))
        object.__setattr__(self, "arms", tuple(str(a) for a in self.arms))
        object.__setattr__(self, "forbidden_fields", tuple(str(f) for f in self.forbidden_fields))
        if self.kind not in _PROTOCOL_KINDS:
            raise DecisionPromptError(f"unsupported protocol kind {self.kind!r}; expected one of {sorted(_PROTOCOL_KINDS)}")
        if not isinstance(self.question, str) or not self.question.strip():
            raise DecisionPromptError("question must be a non-empty string")
        if self.kind in ("binary", "uplift"):
            if len(self.labels) != 2 or len(set(self.labels)) != 2:
                raise DecisionPromptError(f"{self.kind} requires exactly 2 distinct labels")
            if self.positive not in self.labels:
                raise DecisionPromptError(f"positive {self.positive!r} must be one of {self.labels}")
        if self.kind == "uplift":
            if len(self.arms) != 2 or len(set(self.arms)) != 2:
                raise DecisionPromptError("uplift requires 2 distinct arm labels (arm0, arm1)")
        if self.kind == "count":
            if len(self.edges) < 1:
                raise DecisionPromptError("count requires at least 1 edge (>= 2 bins)")
            if any(b <= a for a, b in zip(self.edges[:-1], self.edges[1:])):
                raise DecisionPromptError(f"count edges must be strictly increasing: {self.edges}")
            if len(self.edges) + 1 > MAX_OPTION_KEYS:
                raise DecisionPromptError(f"count supports at most {MAX_OPTION_KEYS} bins")
        if self.kind == "ranking":
            if isinstance(self.max_candidates, bool) or not 1 <= int(self.max_candidates) <= MAX_RANKING_CAP:
                raise DecisionPromptError(f"max_candidates must be in 1..{MAX_RANKING_CAP}")

    @classmethod
    def binary(
        cls,
        question: str,
        *,
        labels: Sequence[str] = ("no", "yes"),
        positive: str = "yes",
        forbidden_fields: Iterable[str] = (),
        instruction: str | None = None,
    ) -> ProtocolCard:
        return cls(
            kind="binary",
            question=question,
            labels=tuple(labels),
            positive=positive,
            forbidden_fields=tuple(forbidden_fields),
            instruction=instruction,
        )

    @classmethod
    def count(
        cls,
        question: str,
        *,
        edges: Sequence[float] = EDGES_12,
        forbidden_fields: Iterable[str] = (),
        instruction: str | None = None,
    ) -> ProtocolCard:
        return cls(
            kind="count",
            question=question,
            edges=tuple(float(e) for e in edges),
            forbidden_fields=tuple(forbidden_fields),
            instruction=instruction,
        )

    @classmethod
    def ranking(
        cls,
        question: str,
        *,
        max_candidates: int = 9,
        salt: str = "",
        forbidden_fields: Iterable[str] = (),
        instruction: str | None = None,
    ) -> ProtocolCard:
        return cls(
            kind="ranking",
            question=question,
            max_candidates=int(max_candidates),
            salt=str(salt),
            forbidden_fields=tuple(forbidden_fields),
            instruction=instruction,
        )

    @classmethod
    def uplift(
        cls,
        question: str,
        *,
        labels: Sequence[str] = ("no", "yes"),
        positive: str = "yes",
        arms: tuple[str, str] = ("control", "treated"),
        forbidden_fields: Iterable[str] = (),
        instruction: str | None = None,
    ) -> ProtocolCard:
        return cls(
            kind="uplift",
            question=question,
            labels=tuple(labels),
            positive=positive,
            arms=arms,
            forbidden_fields=tuple(forbidden_fields),
            instruction=instruction,
        )

    def options(self, *, reverse: bool = False) -> list[dict[str, str]]:
        if self.kind == "ranking":
            return []
        lbls = list(bin_labels(self.edges)) if self.kind == "count" else list(self.labels)
        if reverse:
            lbls = list(reversed(lbls))
        keys = option_keys(len(lbls))
        return [{"key": k, "label": lbl} for k, lbl in zip(keys, lbls)]

    def positive_key(self, *, reverse: bool = False) -> str:
        if self.kind not in ("binary", "uplift"):
            raise DecisionPromptError(f"positive_key is only defined for binary/uplift, not {self.kind!r}")
        for opt in self.options(reverse=reverse):
            if opt["label"] == self.positive:
                return opt["key"]
        raise DecisionPromptError("positive label not found in options")


@dataclass(frozen=True)
class Candidate:
    """One ranking candidate with stable ``id`` and single-line ``text``."""

    id: str
    text: str


def candidate_from_row(
    row: Mapping[str, Any],
    columns: Sequence[ColumnSpec],
    *,
    id_field: str = "id",
    budget_tokens: int = 60,
    privacy: PrivacyConfig = DEFAULT_PRIVACY,
    tokenizer: Tokenizer | None = None,
) -> Candidate:
    """Render a candidate mapping into a :class:`Candidate` using :func:`render_compact_row`."""
    if id_field not in row:
        raise DecisionPromptError(f"candidate row has no {id_field!r} field")
    rendered = render_compact_row(
        row, columns, budget_tokens=budget_tokens, privacy=privacy, tokenizer=tokenizer
    )
    return Candidate(id=str(row[id_field]), text=rendered.text)


def logprobs_to_probs(logprobs: Mapping[str, float]) -> dict[str, float]:
    """Exponentiate a mapping of token log-probabilities."""
    return {k: math.exp(float(v)) for k, v in logprobs.items()}


def restricted_softmax(logprobs: Any) -> np.ndarray:
    """Max-subtracted float64 softmax restricted strictly to the answer-token logits/logprobs."""
    z = np.asarray(logprobs, dtype=np.float64)
    if not np.isfinite(z).all():
        raise DecisionPromptError("non-finite answer-token log-probabilities")
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class DecisionReadout:
    """Maps next-token probabilities after ``Answer:`` to calibrated option probabilities and scores."""

    kind: str
    answer_tokens: tuple[str, ...]
    token_to_option: dict[str, str]
    option_targets: dict[str, Any]
    positive_option: str | None
    rule: str

    def option_probs(self, token_probs: Mapping[str, float]) -> dict[str, float]:
        """Renormalised probability per option key (whitespace-stripped variants summed; 0-mass -> uniform)."""
        buckets: dict[str, list[float]] = {tok: [] for tok in self.answer_tokens}
        for tok in sorted(token_probs):
            p = float(token_probs[tok])
            if not math.isfinite(p) or p < 0:
                raise DecisionPromptError(f"token probability must be finite and >= 0: {tok!r}={p!r}")
            key = self.token_to_option.get(tok.strip())
            if key is not None:
                buckets[key].append(p)
        mass = {k: math.fsum(v) for k, v in buckets.items()}
        total = math.fsum(mass.values())
        if total <= 0:
            n = len(mass)
            return {k: 1.0 / n for k in mass}
        return {k: m / total for k, m in mass.items()}

    def score(self, token_probs: Mapping[str, float]) -> float:
        """binary/uplift: ``P(positive)``; count: expected 0-based bin index."""
        probs = self.option_probs(token_probs)
        if self.kind in ("binary", "uplift"):
            if self.positive_option is None:
                raise DecisionPromptError("positive_option is missing")
            return probs[self.positive_option]
        if self.kind == "count":
            return math.fsum(i * probs[k] for i, k in enumerate(self.answer_tokens))
        raise DecisionPromptError("ranking readouts produce per-candidate scores; call candidate_scores()")

    def candidate_scores(self, token_probs: Mapping[str, float]) -> dict[str, float]:
        """Ranking only: ``{candidate_id: P(shown_position)}``."""
        if self.kind != "ranking":
            raise DecisionPromptError("candidate_scores() is only valid for ranking readouts")
        probs = self.option_probs(token_probs)
        return {str(self.option_targets[k]): probs[k] for k in self.answer_tokens}


def combine_uplift(p_arm1: float, p_arm0: float) -> float:
    """Individual uplift estimate ``P(positive | arm1) - P(positive | arm0)``."""
    return float(p_arm1) - float(p_arm0)


def uplift_score(
    readout: DecisionReadout,
    token_probs_arm1: Mapping[str, float],
    token_probs_arm0: Mapping[str, float],
) -> float:
    """Compute uplift from paired arm-1 and arm-0 next-token probability dicts."""
    return combine_uplift(readout.score(token_probs_arm1), readout.score(token_probs_arm0))


@dataclass(frozen=True)
class DecisionPrompt:
    """Complete decision-model prompt plus structured options, readout, and audit metadata."""

    text: str
    options: list[dict[str, str]]
    readout: DecisionReadout
    meta: dict[str, Any]

    def __str__(self) -> str:
        return self.text


ViewLike = Union[
    RenderedEventSequence,
    RenderedLiteTable,
    str,
    Sequence[Union[RenderedEventSequence, RenderedLiteTable, str]],
]


def _normalise_views(views: ViewLike) -> tuple[str, str, list[str], list[str]]:
    if isinstance(views, (RenderedEventSequence, RenderedLiteTable, str)):
        seq = [views]
    else:
        seq = list(views)
    texts: list[str] = []
    contracts: list[str] = []
    dropped_cols: list[str] = []
    dropped_evs: list[str] = []
    for v in seq:
        if isinstance(v, RenderedEventSequence):
            texts.append(v.text)
            contracts.append("event_history_text")
            dropped_evs.extend(v.dropped)
        elif isinstance(v, RenderedLiteTable):
            texts.append(v.text)
            contracts.append(v.contract)
            dropped_cols.extend(v.dropped)
        else:
            texts.append(str(v))
            contracts.append("custom_text")
    return "\n\n".join(t for t in texts if t), "+".join(contracts), dropped_cols, dropped_evs


def _choice_block(protocol: ProtocolCard, *, reverse_options: bool = False) -> tuple[list[str], list[dict[str, str]]]:
    opts = protocol.options(reverse=reverse_options)
    lines = [f"Question: {protocol.question}", "Options:"]
    lines.extend(f"{o['key']}. {o['label']}" for o in opts)
    lines.append(protocol.instruction or _INSTR_LETTER)
    lines.append("Answer:")
    return lines, opts


def _choice_readout(
    protocol: ProtocolCard,
    options: Sequence[dict[str, str]],
    *,
    reverse_options: bool = False,
) -> DecisionReadout:
    keys = tuple(o["key"] for o in options)
    return DecisionReadout(
        kind=protocol.kind,
        answer_tokens=keys,
        token_to_option={k: k for k in keys},
        option_targets={o["key"]: o["label"] for o in options},
        positive_option=(
            protocol.positive_key(reverse=reverse_options)
            if protocol.kind in ("binary", "uplift")
            else None
        ),
        rule=_RULES[protocol.kind],
    )


def _join_blocks(view_text: str, extra: Sequence[str], block: Sequence[str]) -> str:
    parts: list[str] = []
    if view_text:
        parts.append(view_text)
    parts.extend(extra)
    parts.append("\n".join(block))
    return "\n\n".join(parts)


def _prompt_meta(
    protocol: ProtocolCard,
    text: str,
    contract: str,
    dropped_cols: list[str],
    dropped_evs: list[str],
    tokenizer: Tokenizer | None,
    *,
    reverse_options: bool = False,
) -> dict[str, Any]:
    return {
        "contract": contract,
        "prompt_version": LEGACY_PROMPT_VERSION,
        "protocol_kind": protocol.kind,
        "reverse_options": bool(reverse_options),
        "token_estimate": count_tokens(text, tokenizer),
        "truncated_columns": dropped_cols,
        "truncated_events": dropped_evs,
    }


def build_binary_prompt(
    views: ViewLike,
    protocol: ProtocolCard,
    *,
    reverse_options: bool = False,
    tokenizer: Tokenizer | None = None,
) -> DecisionPrompt:
    if protocol.kind != "binary":
        raise DecisionPromptError(f"expected binary protocol, got {protocol.kind!r}")
    view_text, contract, d_cols, d_evs = _normalise_views(views)
    block, opts = _choice_block(protocol, reverse_options=reverse_options)
    text = _join_blocks(view_text, [], block)
    return DecisionPrompt(
        text=text,
        options=opts,
        readout=_choice_readout(protocol, opts, reverse_options=reverse_options),
        meta=_prompt_meta(protocol, text, contract, d_cols, d_evs, tokenizer, reverse_options=reverse_options),
    )


def build_count_prompt(
    views: ViewLike,
    protocol: ProtocolCard,
    *,
    reverse_options: bool = False,
    tokenizer: Tokenizer | None = None,
) -> DecisionPrompt:
    if protocol.kind != "count":
        raise DecisionPromptError(f"expected count protocol, got {protocol.kind!r}")
    view_text, contract, d_cols, d_evs = _normalise_views(views)
    block, opts = _choice_block(protocol, reverse_options=reverse_options)
    text = _join_blocks(view_text, [], block)
    meta = _prompt_meta(protocol, text, contract, d_cols, d_evs, tokenizer, reverse_options=reverse_options)
    meta["edges"] = list(protocol.edges)
    return DecisionPrompt(
        text=text,
        options=opts,
        readout=_choice_readout(protocol, opts, reverse_options=reverse_options),
        meta=meta,
    )


def build_uplift_prompt(
    views: ViewLike,
    protocol: ProtocolCard,
    arm: int,
    *,
    reverse_options: bool = False,
    tokenizer: Tokenizer | None = None,
) -> DecisionPrompt:
    if protocol.kind != "uplift":
        raise DecisionPromptError(f"expected uplift protocol, got {protocol.kind!r}")
    if isinstance(arm, bool) or arm not in (0, 1):
        raise DecisionPromptError(f"arm must be 0 or 1, got {arm!r}")
    view_text, contract, d_cols, d_evs = _normalise_views(views)
    block, opts = _choice_block(protocol, reverse_options=reverse_options)
    text = _join_blocks(view_text, [f"Treatment arm: {protocol.arms[arm]}"], block)
    meta = _prompt_meta(protocol, text, contract, d_cols, d_evs, tokenizer, reverse_options=reverse_options)
    meta["arm"] = arm
    meta["arm_label"] = protocol.arms[arm]
    return DecisionPrompt(
        text=text,
        options=opts,
        readout=_choice_readout(protocol, opts, reverse_options=reverse_options),
        meta=meta,
    )


def build_uplift_prompts(
    views: ViewLike,
    protocol: ProtocolCard,
    *,
    reverse_options: bool = False,
    tokenizer: Tokenizer | None = None,
) -> tuple[DecisionPrompt, DecisionPrompt]:
    """Build paired ``(prompt_arm0, prompt_arm1)`` differing solely in the ``Treatment arm:`` line."""
    return (
        build_uplift_prompt(views, protocol, 0, reverse_options=reverse_options, tokenizer=tokenizer),
        build_uplift_prompt(views, protocol, 1, reverse_options=reverse_options, tokenizer=tokenizer),
    )


def _as_candidate(c: Union[Candidate, Mapping[str, Any]]) -> Candidate:
    if isinstance(c, Candidate):
        return c
    if "id" not in c or "text" not in c:
        raise DecisionPromptError(f"candidate mapping requires 'id' and 'text' keys: {dict(c)!r}")
    return Candidate(id=str(c["id"]), text=str(c["text"]))


def build_ranking_prompt(
    views: ViewLike,
    protocol: ProtocolCard,
    candidates: Sequence[Union[Candidate, Mapping[str, Any]]],
    list_id: Any,
    *,
    tokenizer: Tokenizer | None = None,
    privacy: PrivacyConfig = DEFAULT_PRIVACY,
    candidate_max_chars: int = DEFAULT_CANDIDATE_MAX_CHARS,
) -> DecisionPrompt:
    if protocol.kind != "ranking":
        raise DecisionPromptError(f"expected ranking protocol, got {protocol.kind!r}")
    cands = [_as_candidate(c) for c in candidates]
    by_id = {c.id: c for c in cands}
    layout = layout_candidates(list_id, [c.id for c in cands], protocol.salt, protocol.max_candidates)
    view_text, contract, d_cols, d_evs = _normalise_views(views)
    options: list[dict[str, str]] = []
    lines = ["Candidates (shuffled order; each line states its position):"]
    for pos, cid in enumerate(layout.order, start=1):
        ctext = _clean_text(by_id[cid].text, privacy=privacy, max_chars=candidate_max_chars) or NULL_TEXT
        lines.append(f"position: {pos} | {ctext}")
        options.append({"key": str(pos), "label": ctext})
    block = [f"Question: {protocol.question}", protocol.instruction or _INSTR_RANK, "Answer:"]
    text = _join_blocks(view_text, ["\n".join(lines)], block)
    keys = tuple(o["key"] for o in options)
    readout = DecisionReadout(
        kind="ranking",
        answer_tokens=keys,
        token_to_option={k: k for k in keys},
        option_targets={str(p): cid for p, cid in enumerate(layout.order, start=1)},
        positive_option=None,
        rule=_RULES["ranking"],
    )
    meta = _prompt_meta(protocol, text, contract, d_cols, d_evs, tokenizer)
    meta.update({
        "list_id": str(list_id),
        "shown_order": list(layout.order),
        "position_to_candidate": {str(p): cid for p, cid in enumerate(layout.order, start=1)},
        "dropped_candidates": list(layout.dropped),
    })
    return DecisionPrompt(text=text, options=options, readout=readout, meta=meta)


def build_decision_prompt(
    views: ViewLike,
    protocol: ProtocolCard,
    *,
    candidates: Sequence[Union[Candidate, Mapping[str, Any]]] | None = None,
    list_id: Any = None,
    arm: int | None = None,
    reverse_options: bool = False,
    tokenizer: Tokenizer | None = None,
    privacy: PrivacyConfig = DEFAULT_PRIVACY,
) -> DecisionPrompt:
    """[LEGACY] Assemble a complete decision-model prompt and readout from view(s) + :class:`ProtocolCard`."""
    if protocol.kind == "binary":
        return build_binary_prompt(views, protocol, reverse_options=reverse_options, tokenizer=tokenizer)
    if protocol.kind == "count":
        return build_count_prompt(views, protocol, reverse_options=reverse_options, tokenizer=tokenizer)
    if protocol.kind == "ranking":
        if candidates is None or list_id is None:
            raise DecisionPromptError("ranking prompt requires candidates= and list_id=")
        return build_ranking_prompt(
            views, protocol, candidates, list_id, tokenizer=tokenizer, privacy=privacy
        )
    if protocol.kind == "uplift":
        if arm is None:
            raise DecisionPromptError("uplift prompt requires arm=0|1 (or call build_uplift_prompts)")
        return build_uplift_prompt(views, protocol, arm, reverse_options=reverse_options, tokenizer=tokenizer)
    raise DecisionPromptError(f"unknown protocol kind {protocol.kind!r}")


# ------------------------------------------------------------ 12-class log-space count readout
def _normalise_prob_matrix(P: Any) -> np.ndarray:
    arr = np.atleast_2d(np.asarray(P, dtype=np.float64))
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise DecisionPromptError("class probabilities must be finite and >= 0")
    totals = arr.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise DecisionPromptError("a row of class probabilities sums to 0")
    return arr / totals


def average_two_order_probs(probs_asc: Any, probs_rev: Any) -> np.ndarray:
    """Average ascending and reversed-option class probabilities back into canonical ascending order."""
    p_asc = _normalise_prob_matrix(probs_asc)
    p_rev = _normalise_prob_matrix(probs_rev)
    if p_asc.shape != p_rev.shape:
        raise DecisionPromptError(f"shape mismatch between ascending {p_asc.shape} and reversed {p_rev.shape}")
    return 0.5 * (p_asc + p_rev[:, ::-1])


def _check_edges(edges: Sequence[float]) -> tuple[float, ...]:
    e = tuple(float(x) for x in edges)
    if not e or any(b <= a for a, b in zip(e[:-1], e[1:])) or not np.isfinite(e).all():
        raise DecisionPromptError(f"edges must be finite and strictly increasing: {edges!r}")
    return e


def _order_stats(sorted_y: np.ndarray) -> list[float]:
    n = len(sorted_y)
    if n <= Q_POINTS:
        return [float(v) for v in sorted_y]
    idx = np.round(np.linspace(0, n - 1, Q_POINTS)).astype(np.int64)
    return [float(sorted_y[i]) for i in idx]


def fit_count_block(
    train_labels: Sequence[float] | np.ndarray,
    *,
    edges: Sequence[float] = EDGES_12,
    scale: float = 1.0,
) -> dict[str, Any]:
    """[LEGACY] Fit a 12-class log-space count decoding table strictly on TRAINING labels.

    Computes per-class ``m_k = mean(log1p(y / scale))``, ``median_k``, and empirical quantile
    grid ``Q_k`` (up to 1,001 order statistics) for right-closed bins defined by ``edges``.
    """
    e = _check_edges(edges)
    if not (np.isfinite(scale) and scale > 0):
        raise DecisionPromptError(f"scale must be positive and finite, got {scale!r}")
    y = np.asarray(train_labels, dtype=np.float64)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        raise DecisionPromptError("fit_count_block requires at least one finite training label")
    if (y < 0).any():
        raise DecisionPromptError("count labels must be >= 0")

    cls = np.searchsorted(np.asarray(e, dtype=np.float64), y, side="left")
    n_classes = len(e) + 1
    counts = np.bincount(cls, minlength=n_classes)
    empty = [i for i, c in enumerate(counts) if c == 0]
    if empty:
        raise DecisionPromptError(
            f"classes {empty} have no training labels (counts={counts.tolist()}); choose edges matching label scale"
        )
    m_vals: list[float] = []
    med_vals: list[float] = []
    q_grids: list[list[float]] = []
    for k in range(n_classes):
        yk = np.sort(y[cls == k])
        m_vals.append(float(np.mean(np.log1p(yk / scale))))
        med_vals.append(float(np.median(yk)))
        q_grids.append(_order_stats(yk))
    return {
        "schema": COUNT_BLOCK_SCHEMA,
        "fitted_on": "train labels only",
        "edges": list(e),
        "scale": float(scale),
        "keys": list(option_keys(n_classes)),
        "labels": list(bin_labels(e)),
        "counts": [int(c) for c in counts],
        "m": m_vals,
        "median": med_vals,
        "Q": q_grids,
        "train_median": float(np.median(y)),
        "n_train": int(len(y)),
        "train_labels_sha256": hashlib.sha256(np.sort(y).tobytes()).hexdigest(),
        "q_points": Q_POINTS,
    }


def decode_count_peak(probs: Any, m: Sequence[float], *, width: int = 1, scale: float = 1.0) -> np.ndarray:
    """Decoder A: peak class +/- ``width`` neighbours renormalised in ``log1p`` space."""
    P = _normalise_prob_matrix(probs)
    m_arr = np.asarray(m, dtype=np.float64)
    k = np.argmax(P, axis=1)[:, None]
    j = np.arange(P.shape[1])[None, :]
    W = np.where(np.abs(j - k) <= int(width), P, 0.0)
    w = W / W.sum(axis=1, keepdims=True)
    return float(scale) * np.expm1((w * m_arr).sum(axis=1))


def decode_count_logmean(probs: Any, m: Sequence[float], *, scale: float = 1.0) -> np.ndarray:
    """Decoder B: full ``log1p``-space expectation ``scale * expm1(sum_k p_k m_k)``."""
    P = _normalise_prob_matrix(probs)
    return float(scale) * np.expm1((P * np.asarray(m, dtype=np.float64)).sum(axis=1))


def decode_count_median(probs: Any, Q: Sequence[Sequence[float]]) -> np.ndarray:
    """Decoder C (cumulative-median readout): first class with cumulative ``p >= 0.5`` + in-bin quantile."""
    P = _normalise_prob_matrix(probs)
    C = np.cumsum(P, axis=1)
    k = np.argmax(C >= 0.5 - _EPS, axis=1)
    rows = np.arange(len(P))
    before = np.where(k > 0, C[rows, np.maximum(k - 1, 0)], 0.0)
    pk = P[rows, k]
    u = np.clip((0.5 - before) / np.maximum(pk, _EPS), 0.0, 1.0)
    out = np.empty(len(P), dtype=np.float64)
    for c in np.unique(k):
        sel = k == c
        g = np.asarray(Q[int(c)], dtype=np.float64)
        out[sel] = np.interp(u[sel], np.linspace(0.0, 1.0, len(g)), g)
    return out


def decode_count_expected(probs: Any, medians: Sequence[float]) -> np.ndarray:
    """Decoder D: expected value over class medians ``sum_k p_k median_k``."""
    P = _normalise_prob_matrix(probs)
    return (P * np.asarray(medians, dtype=np.float64)).sum(axis=1)


def decode_count(decoder: str, probs: Any, block: Mapping[str, Any]) -> np.ndarray:
    """[LEGACY] Decode ``(n, K)`` class probabilities via count decoder ``A``, ``B``, ``C``, or ``D``."""
    n = len(block["edges"]) + 1
    for req in ("keys", "m", "median", "Q"):
        if req not in block or len(block[req]) != n:
            raise DecisionPromptError(f"count block field {req!r} must have {n} entries")
    code = str(decoder).upper()
    if code == "A":
        return decode_count_peak(probs, block["m"], scale=float(block.get("scale", 1.0)))
    if code == "B":
        return decode_count_logmean(probs, block["m"], scale=float(block.get("scale", 1.0)))
    if code == "C":
        return decode_count_median(probs, block["Q"])
    if code == "D":
        return decode_count_expected(probs, block["median"])
    raise DecisionPromptError(f"unknown count decoder {decoder!r}; expected one of {COUNT_DECODERS}")


def select_count_decoder(
    val_probs: Any,
    val_labels: Sequence[float] | np.ndarray,
    block: Mapping[str, Any],
) -> tuple[str, dict[str, float]]:
    """[LEGACY] Select the lowest-MAE count decoder among ``A..D`` strictly on validation labels."""
    y = np.asarray(val_labels, dtype=np.float64)
    maes: dict[str, float] = {}
    for name in COUNT_DECODERS:
        yhat = decode_count(name, val_probs, block)
        maes[name] = float(np.mean(np.abs(yhat - y)))
    best = min(COUNT_DECODERS, key=lambda d: (maes[d], d))
    return best, maes


__all__ = [
    "COUNT_BLOCK_SCHEMA",
    "COUNT_DECODERS",
    "DEFAULT_CANDIDATE_MAX_CHARS",
    "EDGES_12",
    "LEGACY_LITE_TABLE_VERSION",
    "LEGACY_PROMPT_VERSION",
    "LEGACY_RANKING_SHUFFLE_VERSION",
    "Q_POINTS",
    "Candidate",
    "ColumnSpec",
    "DecisionPrompt",
    "DecisionPromptError",
    "DecisionReadout",
    "ProtocolCard",
    "RankingLayout",
    "RenderedLiteTable",
    "assign_bin",
    "average_two_order_probs",
    "bin_labels",
    "build_binary_prompt",
    "build_count_prompt",
    "build_decision_prompt",
    "build_ranking_prompt",
    "build_uplift_prompt",
    "build_uplift_prompts",
    "candidate_from_row",
    "combine_uplift",
    "decode_count",
    "decode_count_expected",
    "decode_count_logmean",
    "decode_count_median",
    "decode_count_peak",
    "fit_count_block",
    "fit_quantile_bins",
    "format_lite_table",
    "layout_candidates",
    "logprobs_to_probs",
    "option_keys",
    "render_compact_row",
    "restricted_softmax",
    "select_count_decoder",
    "shuffle_key",
    "uplift_score",
]
