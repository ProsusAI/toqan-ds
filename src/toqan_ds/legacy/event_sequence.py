# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""[LEGACY] Deterministic chronological Event Sequence serialization heuristic.

Provides a schema-agnostic, point-in-time event-history text serializer designed as a
reproducible ``legacy`` baseline for zero-shot LLMs and sequence models over relational
databases. Preserved in ``toqan_ds.legacy`` so future releases can iterate on learned and
agent-driven sequence representations against a fixed, auditable baseline.

Layout (summary lines followed by most-recent-first events strictly before ``cutoff``)::

    history available: 412d
    events in last 7d/30d/90d: 2/5/9
    last event: 3d ago
    event types: purchase=6, view=3
    amount total in last 7d/30d/90d: 12/100/400
    showing last 9 of 9 events
    recent events (most recent first):
    - 3d ago (+4d since prev): event_type=purchase, amount=12
    ...

Key guarantees:
- **Strict point-in-time safety:** Only events with ``event_time < cutoff`` are visible.
  Single-entity rendering raises :class:`PostCutoffError` on any event with ``time >= cutoff``
  and :class:`EventLeakageError` on any forbidden/target column.
- **Byte-level determinism:** Locale-independent decimal number formatting, canonical
  ``(time, tie_break, rendered_fields)`` sorting, and deterministic oldest-first token-budget
  capping with recomputed ``showing last N of M events`` summaries.
- **Privacy redaction:** Deterministic, idempotent redaction of URLs, emails, handles,
  phone-like patterns, and long digit runs in text/category values.
"""

from __future__ import annotations

import math
import numbers
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation
from typing import Any, Callable, Iterable, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

from ..world import (
    FORBIDDEN,
    IDENT,
    Snapshot,
    infer_snapshot_spec,
    is_nested_column,
    sanitize_frame_for_duckdb,
)

LEGACY_EVENT_SEQUENCE_VERSION = "toqan-legacy-event-sequence-v1"
DEFAULT_SUMMARY: tuple[str, ...] = ("counts", "recency", "types", "amount", "shown")
DEFAULT_WINDOWS_DAYS: tuple[int, ...] = (7, 30, 90)
MAX_TYPES_IN_SUMMARY = 5
NULL_TEXT = "unknown"
DEFAULT_SIG_DIGITS = 4
EXACT_INT_LIMIT = 10**7
DEFAULT_MAX_CHARS = 120
_FIXED_CUTOFF = "2000-01-01"
_SYNTHETIC_TYPE_FIELD = "event"

Tokenizer = Callable[[str], int]

_CTX = Context(prec=60, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999)
_NEWLINES = re.compile("\r\n|\r|\n|\u2028|\u2029|\x0b|\x0c|\x85")
_MULTISPACE = re.compile(" {2,}")
_TRUE = frozenset({"true", "yes", "y", "t", "1"})
_FALSE = frozenset({"false", "no", "n", "f", "0"})
_EPOCH = datetime(1970, 1, 1)

_MAX_REDACT_PASSES = 8
_URL_RE = re.compile(
    r"""(?<![\w@.])(?:(?:https?|ftp)://[^\s<>"'`]+|www\.[^\s<>"'`]+|(?:[\w\-]+\.)+[a-z]{2,}/[^\s<>"'`]*)""",
    re.IGNORECASE,
)
_URL_TRAIL = ".,;:!?)]}'\""
_EMAIL_RE = re.compile(r"[\w.%+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_EMAIL_OBF_RE = re.compile(
    r"[\w.%+\-]+\s*[\[({]\s*at\s*[\])}]\s*[\w\-]+(?:(?:\s*[\[({]\s*dot\s*[\])}]\s*|\.)[\w\-]+)+",
    re.IGNORECASE,
)
_HANDLE_RE = re.compile(r"(?<![\w@.])@\w{2,}")
_PHONE_RE = re.compile(
    r"(?<!\w)(?P<date>\d{4}-\d{2}-\d{2})(?!\d)"
    r"|(?<!\w)(?P<ph>\+?[\d(][\d ().\-\u00a0]{5,}[\d)])(?!\w)"
)
_UUID_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![0-9a-f])", re.I)
_IPV4_RE = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_DECIMAL_RE = re.compile(r"^\d+\.\d+$")
_DATE_LIKE_RE = re.compile(r"^\d{1,2}[-./]\d{1,2}[-./]\d{2,4}$")
_SQL_TYPES = {
    "number": "DOUBLE",
    "boolean": "DOUBLE",
    "category": "VARCHAR",
    "text": "VARCHAR",
    "date": "TIMESTAMP",
}


class EventSequenceError(ValueError):
    """Base error for legacy Event Sequence serialization."""


class PostCutoffError(EventSequenceError):
    """Raised when an event has timestamp >= cutoff."""


class EventLeakageError(EventSequenceError):
    """Raised when an event or field spec carries a forbidden target/label column."""


@dataclass(frozen=True)
class PrivacyConfig:
    """Deterministic, idempotent PII/identifier redaction settings for rendered text."""

    enabled: bool = True
    emails: bool = True
    urls: bool = True
    handles: bool = True
    phones: bool = True
    digit_runs: bool = True
    digit_run_min: int = 9
    allow: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        allow = tuple(sorted({str(a).casefold() for a in self.allow}))
        object.__setattr__(self, "allow", allow)
        if self.digit_run_min < 2:
            raise ValueError("digit_run_min must be >= 2")

    @classmethod
    def off(cls) -> PrivacyConfig:
        return cls(enabled=False)


DEFAULT_PRIVACY = PrivacyConfig()


def _digits_count(s: str) -> int:
    return sum(1 for ch in s if ch.isdigit())


def _redact_once(text: str, cfg: PrivacyConfig) -> str:
    allow = set(cfg.allow)

    def keep(span: str) -> bool:
        return span.casefold() in allow

    if cfg.urls:

        def _url_sub(m: re.Match[str]) -> str:
            s = m.group(0)
            core = s.rstrip(_URL_TRAIL)
            if not core or keep(core):
                return s
            return "[url]" + s[len(core) :]

        text = _URL_RE.sub(_url_sub, text)

    if cfg.emails:

        def _email_sub(m: re.Match[str]) -> str:
            return m.group(0) if keep(m.group(0)) else "[email]"

        text = _EMAIL_RE.sub(_email_sub, text)
        text = _EMAIL_OBF_RE.sub(_email_sub, text)

    if cfg.digit_runs:
        # identifier shapes that the digit-run and phone rules miss;
        # run after URL/email redaction so URLs containing IPs/UUIDs redact cleanly to [url]
        text = _UUID_RE.sub(lambda m: m.group(0) if keep(m.group(0)) else "[id]", text)
        text = _IPV4_RE.sub(lambda m: m.group(0) if keep(m.group(0)) else "[ip]", text)

    if cfg.handles:

        def _handle_sub(m: re.Match[str]) -> str:
            return m.group(0) if keep(m.group(0)) else "[handle]"

        text = _HANDLE_RE.sub(_handle_sub, text)

    if cfg.phones:

        def _phone_sub(m: re.Match[str]) -> str:
            if m.group("date") is not None:
                return m.group(0)
            s = m.group("ph")
            if keep(s) or _digits_count(s) < 7:
                return s
            has_sep = s.startswith("+") or any(not ch.isdigit() for ch in s)
            if not has_sep or _DECIMAL_RE.match(s) or _DATE_LIKE_RE.match(s):
                return s
            return "[phone]"

        text = _PHONE_RE.sub(_phone_sub, text)

    if cfg.digit_runs:
        run_re = re.compile(r"(?<!\d)\d{%d,}(?!\d)" % cfg.digit_run_min)
        text = run_re.sub(lambda m: m.group(0) if keep(m.group(0)) else "[digits]", text)

    return text


def redact(text: str, config: PrivacyConfig = DEFAULT_PRIVACY) -> str:
    """Return ``text`` with identifying strings deterministically and idempotently redacted."""
    if not config.enabled or not text:
        return text
    for _ in range(_MAX_REDACT_PASSES):
        updated = _redact_once(text, config)
        if updated == text:
            break
        text = updated
    return text


def approx_tokens(text: str) -> int:
    """Deterministic dependency-free token count estimate."""
    if not text:
        return 0
    return max(int(math.ceil(len(text) / 4.0)), len(text.split()))


def count_tokens(text: str, tokenizer: Tokenizer | None = None) -> int:
    n = (tokenizer or approx_tokens)(text)
    if isinstance(n, bool) or int(n) != n or n < 0:
        raise EventSequenceError(f"tokenizer must return a non-negative integer, got {n!r}")
    return int(n)


def _is_null(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value != value:
        return True
    if isinstance(value, Decimal) and value.is_nan():
        return True
    return False


def _to_decimal(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise EventSequenceError(f"boolean given for a number value: {value!r}")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, numbers.Integral):
        return Decimal(int(value))
    if isinstance(value, numbers.Real):
        return Decimal(float.__repr__(float(value)))
    if isinstance(value, str):
        try:
            return Decimal(value.strip())
        except InvalidOperation:
            pass
    raise EventSequenceError(f"not a number: {value!r}")


def format_number(value: Any, sig: int = DEFAULT_SIG_DIGITS) -> str:
    """Format a number deterministically (4 sig figs, round-half-even, exact ints < 10^7)."""
    if _is_null(value):
        return NULL_TEXT
    d = _to_decimal(value)
    if d.is_nan():
        return NULL_TEXT
    if d.is_infinite():
        return "-inf" if d < 0 else "inf"
    if d == 0:
        return "0"
    if d == d.to_integral_value() and abs(d) < EXACT_INT_LIMIT:
        r = d.quantize(Decimal(1), context=_CTX)
    else:
        quantum = Decimal(1).scaleb(d.adjusted() - sig + 1)
        r = d.quantize(quantum, rounding=ROUND_HALF_EVEN, context=_CTX)
    s = format(r, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s


def format_bool(value: Any) -> str:
    if _is_null(value):
        return NULL_TEXT
    if isinstance(value, (bool, np.bool_)):
        return "yes" if bool(value) else "no"
    if isinstance(value, numbers.Integral) and int(value) in (0, 1):
        return "yes" if int(value) == 1 else "no"
    if isinstance(value, numbers.Real) and float(value) in (0.0, 1.0):
        return "yes" if float(value) == 1.0 else "no"
    if isinstance(value, str):
        v = value.strip().casefold()
        if v in _TRUE:
            return "yes"
        if v in _FALSE:
            return "no"
    raise EventSequenceError(f"not a boolean: {value!r}")


def parse_time(value: Any) -> datetime:
    """Parse timestamp-like input into a naive UTC :class:`datetime`."""
    if isinstance(value, bool):
        raise EventSequenceError("boolean given for a time value")
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise EventSequenceError("NaT given for a time value")
        dt = value.to_pydatetime()
    elif isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    elif isinstance(value, numbers.Real):
        dt = _EPOCH + timedelta(seconds=float(value))
    elif isinstance(value, str):
        s = value.strip()
        if s[-1:] in ("Z", "z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError as exc:
            raise EventSequenceError(f"unparseable time string: {value!r}") from exc
    else:
        raise EventSequenceError(f"not a time value: {value!r}")
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def format_date(value: Any) -> str:
    if _is_null(value):
        return NULL_TEXT
    dt = parse_time(value)
    return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}"


def format_age(delta: timedelta) -> str:
    secs = int(delta.total_seconds())
    if secs < 0:
        raise EventSequenceError("negative age")
    if secs < 3600:
        return f"{secs // 60}m ago"
    if secs < 86400:
        return f"{secs // 3600}h ago"
    return f"{secs // 86400}d ago"


def _clean_text(value: Any, *, privacy: PrivacyConfig = DEFAULT_PRIVACY, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    s = str(value)
    for _ in range(4):
        n = unicodedata.normalize("NFC", s)
        n = "".join(ch for ch in n if unicodedata.category(ch) != "Cf")
        n = _NEWLINES.sub("\n", n)
        n = "".join(" " if (ch != "\n" and unicodedata.category(ch) == "Cc") else ch for ch in n)
        n = redact(n, privacy)
        n = n.replace("\n", "\\n")
        n = _MULTISPACE.sub(" ", n).strip()
        if len(n) > max_chars:
            n = n[: max(max_chars - 3, 0)].rstrip() + "..."
        if n == s:
            break
        s = n
    return s


def format_value(
    value: Any,
    dtype: str,
    *,
    privacy: PrivacyConfig = DEFAULT_PRIVACY,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    if _is_null(value):
        return NULL_TEXT
    if dtype == "number":
        return format_number(value)
    if dtype == "boolean":
        return format_bool(value)
    if dtype == "date":
        return format_date(value)
    if isinstance(value, (bool, np.bool_)):
        return format_bool(value)
    if isinstance(value, numbers.Real) and not isinstance(value, str):
        return format_number(value)
    out = _clean_text(value, privacy=privacy, max_chars=max_chars)
    return out if out else NULL_TEXT


@dataclass(frozen=True)
class EventField:
    """One rendered attribute on an event line."""

    name: str
    dtype: str = "text"  # number | boolean | category | text | date
    source_column: str | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.dtype not in _SQL_TYPES:
            raise EventSequenceError(f"unsupported EventField dtype {self.dtype!r}; expected one of {sorted(_SQL_TYPES)}")


@dataclass(frozen=True)
class EventSourceSpec:
    """Specification of one timed relational event table for batch Event Sequence rendering."""

    table: str
    entity_column: str | None = None
    label: str | None = None
    fields: tuple[EventField, ...] = ()
    time_column: str | None = None


@dataclass(frozen=True)
class EventSequenceConfig:
    """Configuration for the [LEGACY] Event Sequence heuristic."""

    k: int = 20
    budget_tokens: int = 600
    windows_days: tuple[int, ...] = DEFAULT_WINDOWS_DAYS
    summary: tuple[str, ...] = DEFAULT_SUMMARY
    gap_since_prev: bool = True
    include_history_start: bool = True
    max_chars: int = DEFAULT_MAX_CHARS
    max_fields_per_table: int = 6
    type_column: str | None = None
    amount_column: str | None = None
    carry_columns: tuple[str, ...] = ()
    carry_budget_tokens: int = 250
    forbidden_fields: tuple[str, ...] = ()
    privacy: PrivacyConfig = DEFAULT_PRIVACY
    #: Skip auto-discovered columns named like a target (label, target, outcome, churn).
    #: Turn on only when feature tables may contain the task's own label column.
    filter_target_names: bool = False


@dataclass(frozen=True)
class RenderedEventSequence:
    """Rendered Event Sequence view for one entity at one cutoff."""

    text: str
    n_tokens: int
    budget_tokens: int
    n_events_total: int
    n_events_shown: int
    dropped: tuple[str, ...] = ()
    history_days: int | None = None
    version: str = LEGACY_EVENT_SEQUENCE_VERSION

    def __str__(self) -> str:
        return self.text


@dataclass(frozen=True)
class EventSequenceResult:
    """Batch output of :func:`build_event_sequences` with replayable plan and audit stats."""

    frame: pd.DataFrame
    plan: dict[str, Any]
    stats: dict[str, Any]


def _infer_fields_from_events(
    events: Sequence[Mapping[str, Any]],
    *,
    time_col: str,
    tie_break_col: str | None,
) -> tuple[EventField, ...]:
    names: list[str] = []
    seen: set[str] = set()
    for ev in events:
        for k in ev:
            if k in seen or k == time_col or k == tie_break_col:
                continue
            seen.add(k)
            names.append(str(k))
    fields: list[EventField] = []
    for nm in sorted(names):
        dtype = "text"
        for ev in events:
            v = ev.get(nm)
            if _is_null(v):
                continue
            if isinstance(v, (bool, np.bool_)):
                dtype = "boolean"
            elif isinstance(v, numbers.Real) and not isinstance(v, str):
                dtype = "number"
            elif isinstance(v, (datetime, date, pd.Timestamp)):
                dtype = "date"
            else:
                dtype = "text"
            break
        fields.append(EventField(name=nm, dtype=dtype))
    return tuple(fields)


def _format_event_fields(
    ev: Mapping[str, Any],
    fields: Sequence[EventField],
    *,
    time_col: str,
    privacy: PrivacyConfig,
    max_chars: int,
) -> str:
    parts: list[str] = []
    for spec in fields:
        if spec.name == time_col:
            continue
        v = ev.get(spec.name)
        if _is_null(v):
            continue
        val = format_value(v, spec.dtype, privacy=privacy, max_chars=max_chars)
        if val == NULL_TEXT:
            continue
        if spec.unit:
            parts.append(f"{spec.name}={val} {spec.unit}")
        else:
            parts.append(f"{spec.name}={val}")
    return ", ".join(parts)


def format_event_sequence(
    events: Sequence[Mapping[str, Any]],
    *,
    cutoff: Any,
    time_col: str = "time",
    fields: Sequence[EventField] | None = None,
    type_col: str | None = None,
    amount_col: str | None = None,
    tie_break_col: str | None = None,
    k: int = 20,
    budget_tokens: int = 600,
    windows_days: Sequence[int] = DEFAULT_WINDOWS_DAYS,
    summary: Sequence[str] = DEFAULT_SUMMARY,
    gap_since_prev: bool = True,
    history_start: Any = None,
    forbidden_fields: Iterable[str] = (),
    privacy: PrivacyConfig = DEFAULT_PRIVACY,
    tokenizer: Tokenizer | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
    _exact_override: dict[str, Any] | None = None,
) -> RenderedEventSequence:
    """[LEGACY] Render one entity's pre-cutoff chronological event sequence into text.

    Raises :class:`PostCutoffError` if any event has ``time >= cutoff`` and
    :class:`EventLeakageError` if any event or field declares a column in ``forbidden_fields``.
    """
    if isinstance(budget_tokens, bool) or not isinstance(budget_tokens, int) or budget_tokens < 0:
        raise EventSequenceError(f"budget_tokens must be a non-negative int, got {budget_tokens!r}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise EventSequenceError(f"k must be a non-negative int, got {k!r}")
    unknown_parts = [s for s in summary if s not in DEFAULT_SUMMARY]
    if unknown_parts:
        raise EventSequenceError(f"unknown summary parts {unknown_parts} (allowed: {DEFAULT_SUMMARY})")

    cut = parse_time(cutoff)
    hist_days: int | None = None
    if history_start is not None:
        start = parse_time(history_start)
        if start > cut:
            raise EventSequenceError(f"history_start {start.isoformat()} is after cutoff {cut.isoformat()}")
        hist_days = (cut - start).days

    resolved_fields = (
        tuple(fields)
        if fields is not None
        else _infer_fields_from_events(events, time_col=time_col, tie_break_col=tie_break_col)
    )
    forbidden = frozenset(str(f).casefold() for f in forbidden_fields)
    for spec in resolved_fields:
        if spec.name.casefold() in forbidden:
            raise EventLeakageError(f"field spec declares forbidden field {spec.name!r}")

    field_by_name = {f.name: f for f in resolved_fields}
    recs: list[tuple[datetime, str, str, float | None, Mapping[str, Any]]] = []
    for i, ev in enumerate(events):
        bad = sorted(str(key) for key in ev if str(key).casefold() in forbidden)
        if bad:
            raise EventLeakageError(f"event #{i} carries forbidden field(s) {bad}")
        if time_col not in ev:
            raise EventSequenceError(f"event #{i} has no {time_col!r} field")
        t = parse_time(ev[time_col])
        if t >= cut:
            raise PostCutoffError(f"event #{i} has time {t.isoformat()} >= cutoff {cut.isoformat()}")
        tie = ev.get(tie_break_col) if tie_break_col else None
        amt_raw = ev.get(amount_col) if amount_col else None
        amt = None if _is_null(amt_raw) else float(_to_decimal(amt_raw))
        if amt is not None and not math.isfinite(amt):
            amt = None
        rendered = _format_event_fields(ev, resolved_fields, time_col=time_col, privacy=privacy, max_chars=max_chars)
        recs.append((t, "" if tie is None else str(tie), rendered, amt, ev))

    recs.sort(key=lambda r: (r[0], r[1], r[2]))

    def _in_window(t: datetime, days: int) -> bool:
        return t >= cut - timedelta(days=int(days))

    if _exact_override is not None:
        total_events = int(_exact_override["total"])
        counts = list(_exact_override["counts"])
        amounts = list(_exact_override["amounts"])
        raw_types: dict[Any, int] = dict(_exact_override.get("types") or {})
        type_counts: dict[str, int] = {}
        if type_col and type_col in field_by_name:
            tspec = field_by_name[type_col]
            for lbl, cnt in raw_types.items():
                if _is_null(lbl):
                    continue
                key_txt = format_value(lbl, tspec.dtype, privacy=privacy, max_chars=max_chars)
                type_counts[key_txt] = type_counts.get(key_txt, 0) + int(cnt)
    else:
        total_events = len(recs)
        counts = [sum(1 for r in recs if _in_window(r[0], d)) for d in windows_days]
        amounts = [
            math.fsum(r[3] for r in recs if r[3] is not None and _in_window(r[0], d))
            for d in windows_days
        ]
        type_counts = {}
        if type_col and type_col in field_by_name:
            tspec = field_by_name[type_col]
            for r in recs:
                v = r[4].get(type_col)
                if _is_null(v):
                    continue
                lbl = format_value(v, tspec.dtype, privacy=privacy, max_chars=max_chars)
                type_counts[lbl] = type_counts.get(lbl, 0) + 1

    first_shown = len(recs) - len(recs[-k:]) if k else len(recs)
    event_lines: list[str] = []
    for idx in range(len(recs) - 1, first_shown - 1, -1):
        r = recs[idx]
        age = format_age(cut - r[0])
        if gap_since_prev:
            if idx == 0 and total_events == len(recs):
                age += " (first event)"
            elif idx > 0:
                gap_str = format_age(r[0] - recs[idx - 1][0])[: -len(" ago")]
                age += f" (+{gap_str} since prev)"
        event_lines.append(f"- {age}: {r[2]}" if r[2] else f"- {age}")

    wl = "/".join(f"{int(d)}d" for d in windows_days)

    def _build(n_shown: int) -> str:
        lines: list[str] = []
        if hist_days is not None:
            lines.append(f"history available: {hist_days}d")
        if "counts" in summary:
            lines.append(f"events in last {wl}: " + "/".join(str(c) for c in counts))
        if "recency" in summary:
            lines.append("last event: " + (format_age(cut - recs[-1][0]) if recs else "none"))
        if "types" in summary and type_col and type_col in field_by_name:
            items = sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if items:
                body = ", ".join(f"{lbl}={cnt}" for lbl, cnt in items[:MAX_TYPES_IN_SUMMARY])
                if len(items) > MAX_TYPES_IN_SUMMARY:
                    body += f", +{len(items) - MAX_TYPES_IN_SUMMARY} more"
            else:
                body = "none"
            lines.append(f"event types: {body}")
        if "amount" in summary and amount_col and amount_col in field_by_name:
            lines.append(
                f"{amount_col} total in last {wl}: " + "/".join(format_number(a) for a in amounts)
            )
        if "shown" in summary:
            lines.append(f"showing last {n_shown} of {total_events} events")
        if n_shown:
            lines.append("recent events (most recent first):")
            lines.extend(event_lines[:n_shown])
        return "\n".join(lines)

    n = len(event_lines)
    while n > 0 and count_tokens(_build(n), tokenizer) > budget_tokens:
        n -= 1
    text = _build(n)
    return RenderedEventSequence(
        text=text,
        n_tokens=count_tokens(text, tokenizer),
        budget_tokens=budget_tokens,
        n_events_total=total_events,
        n_events_shown=n,
        dropped=tuple(f"event#{rank}" for rank in range(n, len(event_lines))),
        history_days=hist_days,
        version=LEGACY_EVENT_SEQUENCE_VERSION,
    )


def _quote(ident: str) -> str:
    return '"' + str(ident).replace('"', '""') + '"'


def _to_naive_timestamps(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        return ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts


def _infer_column_dtype(series: pd.Series) -> str | None:
    if is_nested_column(series):
        return None
    if is_bool_dtype(series):
        return "boolean"
    if is_datetime64_any_dtype(series):
        return "date"
    if is_numeric_dtype(series):
        nonnull = series.dropna()
        if len(nonnull) > 0:
            vals = nonnull.to_numpy(dtype=np.float64, na_value=np.nan)
            fin = vals[np.isfinite(vals)]
            if len(fin) > 0 and np.all((fin == 0.0) | (fin == 1.0)):
                return "boolean"
        return "number"
    nonnull = series.dropna()
    if len(nonnull) == 0:
        return "text"
    try:
        n_uniq = int(nonnull.nunique(dropna=True))
    except TypeError:
        return None
    return "category" if n_uniq <= 64 else "text"


def _auto_discover_sources(
    snap: Snapshot,
    *,
    entity_key: str,
    entity_table: str | None,
    max_fields_per_table: int,
    forbidden: frozenset[str],
    filter_target_names: bool = False,
) -> list[EventSourceSpec]:
    sources: list[EventSourceSpec] = []
    for tname in sorted(snap.spec.feature_tables()):
        tspec = snap.spec.tables[tname]
        if tspec.static or not tspec.time:
            continue
        frame = snap.frames[tname]
        link_col: str | None = None
        if entity_table:
            matches = sorted(c for c, tgt in tspec.links.items() if tgt == entity_table and c in frame.columns)
            if matches:
                link_col = matches[0]
        if link_col is None and entity_key in frame.columns:
            link_col = entity_key
        if link_col is None:
            continue

        reserved = {c for c in (tspec.key, tspec.time, link_col, *tspec.links) if c}
        inferred: list[EventField] = []
        for col in frame.columns:
            col_s = str(col)
            if col_s in reserved or col_s.casefold() in forbidden:
                continue
            if not IDENT.match(col_s) or (filter_target_names and FORBIDDEN.search(col_s)):
                continue
            if col_s.lower() in {"time", _SYNTHETIC_TYPE_FIELD}:
                continue
            dt = _infer_column_dtype(frame[col_s])
            if dt is None:
                continue
            inferred.append(EventField(name=col_s, dtype=dt, source_column=col_s))
            if len(inferred) >= max_fields_per_table:
                break
        sources.append(
            EventSourceSpec(
                table=tname,
                entity_column=link_col,
                label=tname,
                fields=tuple(inferred),
                time_column=tspec.time,
            )
        )
    return sources


@dataclass
class _EntityBucket:
    events: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0
    counts: tuple[int, ...] = ()
    amounts: tuple[float, ...] = ()
    types: dict[Any, int] = field(default_factory=dict)


def _execute_event_sequences(
    plan: dict[str, Any],
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    tokenizer: Tokenizer | None = None,
    threads: int | None = None,
) -> pd.DataFrame:
    row_ids = (
        examples["row_id"].to_numpy()
        if "row_id" in examples.columns
        else np.arange(len(examples), dtype=np.int64)
    )
    if len(examples) == 0:
        return pd.DataFrame(
            columns=["row_id", "event_sequence", "n_tokens", "n_events_total", "n_events_shown", "dropped_events"]
        )

    entity_key = plan["entity_key"]
    cutoff_column = plan.get("cutoff_column")
    sources_raw = list(plan.get("sources") or [])
    if not sources_raw or not entity_key or entity_key not in examples.columns:
        return pd.DataFrame(
            {
                "row_id": row_ids,
                "event_sequence": [""] * len(examples),
                "n_tokens": np.zeros(len(examples), dtype=np.int32),
                "n_events_total": np.zeros(len(examples), dtype=np.int32),
                "n_events_shown": np.zeros(len(examples), dtype=np.int32),
                "dropped_events": np.zeros(len(examples), dtype=np.int32),
            }
        )

    global_fields = [
        EventField(
            name=f["name"],
            dtype=f["dtype"],
            source_column=f.get("source_column"),
            unit=f.get("unit"),
        )
        for f in plan["global_fields"]
    ]
    field_names = [f.name for f in global_fields]
    type_col = plan.get("type_column")
    amount_col = plan.get("amount_column")
    windows_days = tuple(int(w) for w in plan["windows_days"])
    summary = tuple(plan["summary"])
    k = int(plan["k"])
    budget_tokens = int(plan["budget_tokens"])
    gap_since_prev = bool(plan["gap_since_prev"])
    include_history_start = bool(plan["include_history_start"])
    max_chars = int(plan["max_chars"])
    privacy_cfg = PrivacyConfig(**plan["privacy"])

    seed_ts = (
        _to_naive_timestamps(examples[cutoff_column])
        if cutoff_column and cutoff_column in examples.columns
        else pd.Series([pd.Timestamp(_FIXED_CUTOFF)] * len(examples))
    )
    ent_series = examples[entity_key]
    key_is_int = pd.api.types.is_integer_dtype(ent_series.dtype)
    ex_df = pd.DataFrame(
        {
            "row_id": row_ids,
            "__ent__": ent_series.to_numpy(),
            "__cut__": seed_ts.to_numpy(),
        }
    )

    n_threads = threads if threads is not None else min(max(1, os.cpu_count() or 4), 8)
    con = duckdb.connect(config={"enable_external_access": False, "threads": int(n_threads)})
    try:
        refs = []
        for s in sources_raw:
            tname = s["table"]
            if tname not in tables:
                continue
            safe_df = sanitize_frame_for_duckdb(tables[tname])
            refs.append(safe_df)
            con.register(tname, safe_df)
        con.register("__es_ex", ex_df)
        con.execute("SET lock_configuration = true")

        # Build cutoff-grouped queries (exact full-history summaries + top k+1 events per entity)
        ex_groups: dict[pd.Timestamp, list[tuple[int, Any]]] = {}
        for pos, (rid, ent_v, cut_v) in enumerate(zip(row_ids.tolist(), ent_series.tolist(), seed_ts.tolist())):
            ts = pd.Timestamp(cut_v)
            if pd.isna(ts):
                raise ValueError(f"event sequence cutoff is missing for row position {pos}")
            ex_groups.setdefault(ts, []).append((pos, ent_v))

        texts = [""] * len(examples)
        n_toks = np.zeros(len(examples), dtype=np.int32)
        n_tots = np.zeros(len(examples), dtype=np.int32)
        n_shwn = np.zeros(len(examples), dtype=np.int32)
        n_drop = np.zeros(len(examples), dtype=np.int32)

        for cut_ts in sorted(ex_groups.keys()):
            cut_str = cut_ts.strftime("%Y-%m-%d %H:%M:%S.%f")
            group_items = ex_groups[cut_ts]
            uniq_ents = pd.unique(pd.Series([e for _, e in group_items]))
            ent_df = pd.DataFrame({"k": uniq_ents})
            con.register("__es_ents", ent_df)

            parts: list[str] = []
            for src_idx, s in enumerate(sources_raw):
                tname = s["table"]
                if tname not in tables:
                    continue
                ecol = _quote(s["entity_column"])
                tcol = _quote(s["time_column"])
                label_lit = str(s["label"]).replace("'", "''")
                s_field_map = {f["name"]: f for f in s["fields"]}
                select_fields: list[str] = []
                for j, gf in enumerate(global_fields):
                    sqlt = _SQL_TYPES[gf.dtype]
                    if gf.name == _SYNTHETIC_TYPE_FIELD and gf.source_column is None:
                        select_fields.append(f"CAST('{label_lit}' AS VARCHAR) AS f_{j}")
                    elif gf.name in s_field_map and s_field_map[gf.name].get("source_column"):
                        scol = _quote(s_field_map[gf.name]["source_column"])
                        select_fields.append(f"TRY_CAST({scol} AS {sqlt}) AS f_{j}")
                    else:
                        select_fields.append(f"CAST(NULL AS {sqlt}) AS f_{j}")
                key_expr = f"CAST({ecol} AS BIGINT)" if key_is_int else f"CAST({ecol} AS VARCHAR)"
                ent_filter = (
                    f"{key_expr} IN (SELECT CAST(k AS BIGINT) FROM __es_ents)"
                    if key_is_int
                    else f"{key_expr} IN (SELECT CAST(k AS VARCHAR) FROM __es_ents)"
                )
                parts.append(
                    f"SELECT {key_expr} AS __e, CAST({tcol} AS TIMESTAMP) AS __t, {src_idx} AS __src, "
                    f"row_number() OVER () AS __ord_row, {', '.join(select_fields)} "
                    f"FROM {_quote(tname)} "
                    f"WHERE CAST({tcol} AS TIMESTAMP) < TIMESTAMP '{cut_str}' AND {ent_filter}"
                )

            if not parts:
                continue

            union_sql = " UNION ALL ".join(parts)
            con.execute(f"CREATE OR REPLACE TEMP TABLE __es_ev AS {union_sql}")

            # Optional global pre-cutoff history_start (strictly < cut_ts so future rows never affect it)
            hist_start_val: Any = None
            if include_history_start:
                min_parts = [
                    f"SELECT min(CAST({_quote(s['time_column'])} AS TIMESTAMP)) AS mt "
                    f"FROM {_quote(s['table'])} "
                    f"WHERE CAST({_quote(s['time_column'])} AS TIMESTAMP) < TIMESTAMP '{cut_str}'"
                    for s in sources_raw
                    if s["table"] in tables
                ]
                if min_parts:
                    row_min = con.execute(
                        f"SELECT min(mt) FROM ({' UNION ALL '.join(min_parts)})"
                    ).fetchone()
                    if row_min and row_min[0] is not None:
                        hist_start_val = row_min[0]

            buckets: dict[Any, _EntityBucket] = {}
            fetch_k = k + 1 if gap_since_prev else k
            if fetch_k > 0:
                ev_rows = con.execute(
                    "SELECT * EXCLUDE (rn) FROM ("
                    "  SELECT *, row_number() OVER (PARTITION BY __e ORDER BY __t DESC, __src DESC, __ord_row DESC) AS rn "
                    "  FROM __es_ev"
                    f") WHERE rn <= {fetch_k} ORDER BY __e, rn"
                ).fetchall()
                for r in ev_rows:
                    ekey = int(r[0]) if key_is_int else str(r[0])
                    ev_dict: dict[str, Any] = {"time": r[1], "_ord": f"{int(r[2]):04d}:{int(r[3]):012d}"}
                    for gf, val in zip(global_fields, r[4 : 4 + len(global_fields)]):
                        if val is not None:
                            ev_dict[gf.name] = bool(val) if gf.dtype == "boolean" else val
                    buckets.setdefault(ekey, _EntityBucket()).events.append(ev_dict)

            agg_exprs = [
                f"count(*) FILTER (WHERE __t >= TIMESTAMP '{cut_str}' - INTERVAL {int(d)} DAY)"
                for d in windows_days
            ]
            has_amt = bool(amount_col and amount_col in field_names)
            if has_amt:
                j_amt = field_names.index(amount_col)
                agg_exprs += [
                    f"sum(f_{j_amt}) FILTER (WHERE __t >= TIMESTAMP '{cut_str}' - INTERVAL {int(d)} DAY)"
                    for d in windows_days
                ]
            for r in con.execute(f"SELECT __e, count(*), {', '.join(agg_exprs)} FROM __es_ev GROUP BY __e").fetchall():
                ekey = int(r[0]) if key_is_int else str(r[0])
                b = buckets.setdefault(ekey, _EntityBucket())
                b.total = int(r[1])
                nw = len(windows_days)
                b.counts = tuple(int(x) for x in r[2 : 2 + nw])
                b.amounts = tuple(float(x or 0.0) for x in r[2 + nw : 2 + 2 * nw]) if has_amt else ()

            if type_col and type_col in field_names:
                j_t = field_names.index(type_col)
                for e_raw, lbl, cnt in con.execute(
                    f"SELECT __e, f_{j_t}, count(*) FROM __es_ev WHERE f_{j_t} IS NOT NULL GROUP BY 1, 2"
                ).fetchall():
                    ekey = int(e_raw) if key_is_int else str(e_raw)
                    buckets.setdefault(ekey, _EntityBucket()).types[lbl] = int(cnt)

            con.execute("DROP TABLE IF EXISTS __es_ev")
            con.unregister("__es_ents")

            # Render deterministically per entity in this cutoff group
            carry_fields = list(plan.get("carry_fields") or [])
            carry_budget = int(plan.get("carry_budget_tokens", 250))
            entity_table = plan.get("entity_table")
            ent_lookup: dict[Any, dict[str, Any]] = {}
            if carry_fields and entity_table and entity_table in tables:
                edf = tables[entity_table]
                need_cols = [
                    cf["name"]
                    for cf in carry_fields
                    if cf.get("source") == "entity_table" and cf["name"] in edf.columns
                ]
                if need_cols and entity_key in edf.columns:
                    e_time = (plan.get("time_columns") or {}).get(entity_table)
                    if e_time and e_time in edf.columns:
                        # timed entity table: carry only the latest version strictly before the cutoff
                        e_ts = pd.to_datetime(edf[e_time], errors="coerce", utc=True).dt.tz_localize(None)
                        cut_naive = cut_ts.tz_convert("UTC").tz_localize(None) if cut_ts.tzinfo else cut_ts
                        past = edf.loc[e_ts < cut_naive].assign(__t=e_ts[e_ts < cut_naive])
                        sub_edf = past.sort_values("__t", kind="stable")[[entity_key, *need_cols]].drop_duplicates(
                            subset=[entity_key], keep="last"
                        )
                    else:
                        sub_edf = edf[[entity_key, *need_cols]].drop_duplicates(subset=[entity_key], keep="first")
                    for rec in sub_edf.to_dict(orient="records"):
                        raw_k = rec[entity_key]
                        if _is_null(raw_k):
                            continue
                        k_norm = int(raw_k) if key_is_int else str(raw_k)
                        ent_lookup[k_norm] = rec

            rendered_cache: dict[Any, RenderedEventSequence] = {}
            for pos, ent_v in group_items:
                ekey = int(ent_v) if key_is_int else str(ent_v)
                view = rendered_cache.get(ekey)
                if view is None:
                    b = buckets.get(ekey) or _EntityBucket(
                        counts=(0,) * len(windows_days),
                        amounts=(0.0,) * len(windows_days) if has_amt else (),
                    )
                    override = {
                        "total": b.total,
                        "counts": b.counts or (0,) * len(windows_days),
                        "amounts": b.amounts or ((0.0,) * len(windows_days) if has_amt else ()),
                        "types": b.types,
                    }
                    view = format_event_sequence(
                        b.events,
                        cutoff=cut_ts,
                        time_col="time",
                        fields=global_fields,
                        type_col=type_col,
                        amount_col=amount_col,
                        tie_break_col="_ord",
                        k=k,
                        budget_tokens=budget_tokens,
                        windows_days=windows_days,
                        summary=summary,
                        gap_since_prev=gap_since_prev,
                        history_start=hist_start_val,
                        privacy=privacy_cfg,
                        tokenizer=tokenizer,
                        max_chars=max_chars,
                        _exact_override=override,
                    )
                    rendered_cache[ekey] = view
                full_text = view.text
                if carry_fields:
                    carry_lines: list[str] = []
                    ent_rec = ent_lookup.get(ekey, {})
                    for cf in carry_fields:
                        cname = cf["name"]
                        if cf.get("source") == "examples" and cname in examples.columns:
                            raw_val = examples[cname].iloc[pos]
                        else:
                            raw_val = ent_rec.get(cname)
                        val_str = format_value(raw_val, cf["dtype"], privacy=privacy_cfg, max_chars=max_chars)
                        carry_lines.append(f"{cname}: {val_str}")
                    n_c = len(carry_lines)
                    while n_c > 0 and count_tokens("\n".join(carry_lines[:n_c]), tokenizer) > carry_budget:
                        n_c -= 1
                    carry_txt = "\n".join(carry_lines[:n_c])
                    if carry_txt:
                        full_text = f"{carry_txt}\n\n{view.text}" if view.text else carry_txt
                texts[pos] = full_text
                n_toks[pos] = count_tokens(full_text, tokenizer) if carry_fields else view.n_tokens
                n_tots[pos] = view.n_events_total
                n_shwn[pos] = view.n_events_shown
                n_drop[pos] = len(view.dropped)

        return pd.DataFrame(
            {
                "row_id": row_ids,
                "event_sequence": texts,
                "n_tokens": n_toks,
                "n_events_total": n_tots,
                "n_events_shown": n_shwn,
                "dropped_events": n_drop,
            }
        )
    finally:
        con.close()


def build_event_sequences(
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    cutoff_column: str | None,
    time_columns: dict[str, str],
    key_columns: list[str],
    entity_table: str | None = None,
    sources: Sequence[EventSourceSpec] | None = None,
    primary_keys: dict[str, str | None] | None = None,
    foreign_keys: dict[str, dict[str, str]] | None = None,
    config: EventSequenceConfig | None = None,
    tokenizer: Tokenizer | None = None,
    threads: int | None = None,
) -> EventSequenceResult:
    """[LEGACY] Build deterministic point-in-time Event Sequence strings from relational DataFrames.

    Automatically discovers timed event tables linked to ``key_columns`` / ``entity_table``
    (or uses explicit ``sources``), strictly enforces ``event_time < cutoff`` in DuckDB,
    computes exact full-history summary counts/totals, and renders each entity's most recent
    ``k`` events within ``budget_tokens``.
    """
    cfg = config or EventSequenceConfig()
    keys = [k for k in key_columns if k != cutoff_column]
    entity_key = next((k for k in keys if k in examples.columns), None)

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

    forbidden = frozenset(str(f).casefold() for f in cfg.forbidden_fields)
    if sources is None:
        resolved_sources = (
            _auto_discover_sources(
                snap,
                entity_key=entity_key,
                entity_table=entity_table,
                max_fields_per_table=cfg.max_fields_per_table,
                forbidden=forbidden,
                filter_target_names=cfg.filter_target_names,
            )
            if entity_key is not None
            else []
        )
    else:
        resolved_sources = []
        for s in sources:
            if s.table not in snap.spec.tables:
                raise EventSequenceError(f"event source table {s.table!r} not found in tables")
            tspec = snap.spec.tables[s.table]
            tcol = s.time_column or tspec.time
            if not tcol or tcol not in snap.frames[s.table].columns:
                raise EventSequenceError(f"event source table {s.table!r} must have a valid time column")
            ecol = s.entity_column
            if not ecol:
                matches = sorted(c for c, tgt in tspec.links.items() if tgt == entity_table) if entity_table else []
                ecol = matches[0] if matches else (entity_key if entity_key in snap.frames[s.table].columns else None)
            if not ecol or ecol not in snap.frames[s.table].columns:
                raise EventSequenceError(f"event source table {s.table!r} has no entity link column")
            for f in s.fields:
                if f.name.casefold() in forbidden or (f.source_column and f.source_column.casefold() in forbidden):
                    raise EventLeakageError(f"event source {s.table!r} declares forbidden field {f.name!r}")
            resolved_sources.append(
                EventSourceSpec(
                    table=s.table,
                    entity_column=ecol,
                    label=s.label or s.table,
                    fields=tuple(
                        EventField(
                            name=f.name,
                            dtype=f.dtype,
                            source_column=f.source_column or f.name,
                            unit=f.unit,
                        )
                        for f in s.fields
                    ),
                    time_column=tcol,
                )
            )

    type_col = cfg.type_column
    if type_col is None and len(resolved_sources) > 1:
        type_col = _SYNTHETIC_TYPE_FIELD

    global_map: dict[str, EventField] = {}
    if type_col == _SYNTHETIC_TYPE_FIELD:
        global_map[_SYNTHETIC_TYPE_FIELD] = EventField(
            name=_SYNTHETIC_TYPE_FIELD, dtype="category", source_column=None
        )
    for s in resolved_sources:
        for f in s.fields:
            if f.name in global_map and global_map[f.name].dtype != f.dtype:
                raise EventSequenceError(f"conflicting dtypes for event field {f.name!r}")
            global_map.setdefault(f.name, f)
    global_fields = list(global_map.values())

    carry_fields: list[dict[str, str]] = []
    for col in cfg.carry_columns:
        col_s = str(col)
        if col_s.casefold() in forbidden:
            raise EventLeakageError(f"carry_columns declares forbidden field {col_s!r}")
        if col_s in examples.columns:
            dt = _infer_column_dtype(examples[col_s]) or "text"
            carry_fields.append({"name": col_s, "dtype": dt, "source": "examples"})
        elif entity_table and entity_table in snap.frames and col_s in snap.frames[entity_table].columns:
            dt = _infer_column_dtype(snap.frames[entity_table][col_s]) or "text"
            carry_fields.append({"name": col_s, "dtype": dt, "source": "entity_table"})
        else:
            raise EventSequenceError(
                f"carry column {col_s!r} not found in examples or entity_table {entity_table!r}"
            )

    plan: dict[str, Any] = {
        "version": LEGACY_EVENT_SEQUENCE_VERSION,
        "entity_key": entity_key,
        "entity_table": entity_table,
        "cutoff_column": cutoff_column,
        "time_columns": dict(time_columns),
        "key_columns": list(keys),
        "type_column": type_col,
        "amount_column": cfg.amount_column,
        "k": int(cfg.k),
        "budget_tokens": int(cfg.budget_tokens),
        "carry_budget_tokens": int(cfg.carry_budget_tokens),
        "carry_fields": carry_fields,
        "windows_days": [int(w) for w in cfg.windows_days],
        "summary": list(cfg.summary),
        "gap_since_prev": bool(cfg.gap_since_prev),
        "include_history_start": bool(cfg.include_history_start),
        "max_chars": int(cfg.max_chars),
        "privacy": {
            "enabled": cfg.privacy.enabled,
            "emails": cfg.privacy.emails,
            "urls": cfg.privacy.urls,
            "handles": cfg.privacy.handles,
            "phones": cfg.privacy.phones,
            "digit_runs": cfg.privacy.digit_runs,
            "digit_run_min": cfg.privacy.digit_run_min,
            "allow": list(cfg.privacy.allow),
        },
        "global_fields": [
            {"name": f.name, "dtype": f.dtype, "source_column": f.source_column, "unit": f.unit}
            for f in global_fields
        ],
        "sources": [
            {
                "table": s.table,
                "entity_column": s.entity_column,
                "time_column": s.time_column,
                "label": s.label or s.table,
                "fields": [
                    {"name": f.name, "dtype": f.dtype, "source_column": f.source_column, "unit": f.unit}
                    for f in s.fields
                ],
            }
            for s in resolved_sources
        ],
    }

    frame = _execute_event_sequences(plan, examples, tables, tokenizer=tokenizer, threads=threads)
    stats = {
        "version": LEGACY_EVENT_SEQUENCE_VERSION,
        "n_rows": int(len(frame)),
        "n_sources": int(len(resolved_sources)),
        "mean_tokens": round(float(frame["n_tokens"].mean()), 2) if len(frame) else 0.0,
        "mean_events_shown": round(float(frame["n_events_shown"].mean()), 2) if len(frame) else 0.0,
    }
    return EventSequenceResult(frame=frame, plan=plan, stats=stats)


def apply_event_sequence_plan(
    plan: dict[str, Any],
    examples: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    *,
    tokenizer: Tokenizer | None = None,
    threads: int | None = None,
) -> pd.DataFrame:
    """[LEGACY] Replay a previously built Event Sequence plan on new examples or tables."""
    return _execute_event_sequences(plan, examples, tables, tokenizer=tokenizer, threads=threads)


__all__ = [
    "DEFAULT_PRIVACY",
    "DEFAULT_SUMMARY",
    "DEFAULT_WINDOWS_DAYS",
    "EventField",
    "EventLeakageError",
    "EventSequenceConfig",
    "EventSequenceError",
    "EventSequenceResult",
    "EventSourceSpec",
    "LEGACY_EVENT_SEQUENCE_VERSION",
    "PostCutoffError",
    "PrivacyConfig",
    "RenderedEventSequence",
    "apply_event_sequence_plan",
    "approx_tokens",
    "build_event_sequences",
    "count_tokens",
    "format_age",
    "format_bool",
    "format_date",
    "format_event_sequence",
    "format_number",
    "format_value",
    "parse_time",
    "redact",
]
