# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Train-only point-in-time world pack: everything the Autonomous Relational Data Scientist may inspect, stored in one DuckDB file.

Contains:
- All relational tables strictly as of the LAST TRAINING cutoff (``event_time < last_train_cutoff``).
- ``examples(row_id, [example_key,] <entity_key>, seed_time, cutoff, [<safe carry/meta columns>])``:
  a deterministic hash sample of training examples at that cutoff, with labels, splits, and
  target/post-cutoff columns strictly excluded.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd

from ..world import (
    FORBIDDEN,
    Snapshot,
    TaskSpec,
    is_nested_column,
    sanitize_frame_for_duckdb,
    world_rows,
)

PACK_VERSION = 2
EXAMPLE_COLUMNS = ("row_id", "seed_time", "cutoff")

BANNED_EXACT = frozenset({"label", "labels", "target", "y", "outcome", "split"})
BANNED_PATTERN = re.compile(
    r"(^|_)(label|labels|target|outcome|future|post_cutoff|next_window|ground_truth)($|_)",
    re.IGNORECASE,
)


class PackError(ValueError):
    pass


def frame_sha256(df: pd.DataFrame, sort_by: list[str] | None = None) -> str:
    """Content hash independent of row order, safely handling datetime and nested columns."""
    frame = df.sort_values(sort_by, kind="mergesort").reset_index(drop=True) if sort_by else df
    frame = frame.copy()
    for c in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[c]):
            frame[c] = frame[c].astype("datetime64[ns]")
        elif is_nested_column(frame[c]):
            frame[c] = frame[c].map(lambda v: "" if v is None else json.dumps(v, sort_keys=True, default=str))
    h = hashlib.sha256(json.dumps([[c, str(t)] for c, t in frame.dtypes.items()]).encode())
    h.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
    return h.hexdigest()


def is_banned_example_column(name: str, spec: TaskSpec | None = None) -> bool:
    """Return True when ``name`` must never be exposed in the agent's ``examples`` anchor view."""
    low = name.lower()
    if low in BANNED_EXACT:
        return True
    if spec is not None and name in set(spec.label_extra):
        return True
    if FORBIDDEN.search(name) or BANNED_PATTERN.search(name):
        return True
    return False


def forbidden_example_columns(spec: TaskSpec) -> set[str]:
    """Column names that SQL guards must additionally reject for this task."""
    return {c.lower() for c in spec.label_extra} | set(BANNED_EXACT)


def safe_example_columns(spec: TaskSpec, available: Iterable[str]) -> list[str]:
    """Ordered list of strictly safe pre-cutoff columns exposed in the agent's ``examples`` table."""
    avail = set(available)
    base: list[str] = ["row_id"]
    if spec.example_key and spec.example_key in avail:
        base.append(spec.example_key)
    base.extend([spec.entity_key, "seed_time", "cutoff"])
    extra_candidates = [*spec.carry, *spec.meta]
    out: list[str] = []
    for col in [*base, *extra_candidates]:
        if col in out or col not in avail:
            continue
        if col not in ("row_id", spec.entity_key, spec.example_key, "seed_time", "cutoff"):
            if is_banned_example_column(col, spec):
                continue
        out.append(col)
    return out


@dataclass(frozen=True)
class PackInfo:
    path: Path
    last_train_cutoff: str
    tables: dict
    examples_rows: int
    sample_seed: int
    exposed_carry_columns: tuple[str, ...] = field(default_factory=tuple)
    exposed_meta_columns: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "pack_version": PACK_VERSION,
            "path": self.path.name,
            "last_train_cutoff": self.last_train_cutoff,
            "tables": self.tables,
            "examples_rows": self.examples_rows,
            "sample_seed": self.sample_seed,
            "exposed_carry_columns": list(self.exposed_carry_columns),
            "exposed_meta_columns": list(self.exposed_meta_columns),
        }


def sample_examples(examples: pd.DataFrame, spec: TaskSpec, sample_size: int, seed: int) -> pd.DataFrame:
    """Seeded hash sample of training examples at the last training cutoff, without label or split."""
    cutoff = pd.Timestamp(spec.cutoffs["train"][-1])
    part = examples[(examples["split"] == "train") & (pd.to_datetime(examples["seed_time"]) == cutoff)]
    if part.empty:
        raise PackError("no training examples at the last training cutoff")
    rank = part["row_id"].map(
        lambda r: hashlib.sha256(f"agent-pack-v{PACK_VERSION}|{seed}|{r}".encode()).hexdigest()
    )
    part = part.assign(__h=rank).sort_values("__h", kind="mergesort").head(int(sample_size))
    cols = safe_example_columns(spec, part.columns)
    return part[cols].sort_values("row_id", kind="mergesort").reset_index(drop=True)


def build_pack(
    snap: Snapshot,
    spec: TaskSpec,
    examples: pd.DataFrame,
    out_dir: Path,
    *,
    sample_size: int = 2000,
    seed: int = 0,
    hash_tables: bool = True,
) -> PackInfo:
    """Materialize a read-only train-only DuckDB pack for the SQL agent."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "pack.duckdb"
    if path.exists():
        raise PackError(f"{path} already exists; every run needs its own directory")
    cutoff = pd.Timestamp(spec.cutoffs["train"][-1])
    ex = sample_examples(examples, spec, sample_size, seed)
    target = duckdb.connect(str(path))
    tables: dict = {}
    try:
        items: list[tuple[str, pd.DataFrame]] = [
            (name, world_rows(snap, name, cutoff)) for name in sorted(snap.spec.feature_tables())
        ]
        items.append(("examples", ex))
        for name, frame in items:
            if name == "examples":
                bad = [c for c in frame.columns if is_banned_example_column(c, spec)]
            else:
                bad = [c for c in frame.columns if FORBIDDEN.search(c)]
            if bad:
                raise PackError(f"{name}: the pack may not hold columns {bad}")
            safe_frame = sanitize_frame_for_duckdb(frame)
            target.register("__t", safe_frame)
            target.execute(f'CREATE TABLE "{name}" AS SELECT * FROM __t')
            target.unregister("__t")
            key = "row_id" if name == "examples" else (snap.spec.tables[name].key or (frame.columns[0] if len(frame.columns) else None))
            entry: dict = {"rows": int(len(frame)), "columns": list(frame.columns)}
            if hash_tables and len(frame) <= 500_000:
                entry["sha256"] = frame_sha256(frame, [key] if key else None)
            else:
                entry["sha256"] = hashlib.sha256(f"{name}:{len(frame)}:{list(frame.columns)}".encode()).hexdigest()
            tables[name] = entry
        target.execute("CHECKPOINT")
    finally:
        target.close()
    ex_cols = set(ex.columns)
    exposed_carry = tuple(c for c in spec.carry if c in ex_cols)
    exposed_meta = tuple(c for c in spec.meta if c in ex_cols)
    info = PackInfo(
        path,
        str(cutoff.date()),
        tables,
        int(len(ex)),
        int(seed),
        exposed_carry_columns=exposed_carry,
        exposed_meta_columns=exposed_meta,
    )
    (out_dir / "pack_manifest.json").write_text(json.dumps(info.to_dict(), indent=2, sort_keys=True))
    return info
