# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""Command-line interface for ``toqan-ds`` (Toqan Data Scientist)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .dfs import apply_dfs_plan, build_dfs_features
from .recipe import coerce_dates, prepare_tables
from .verify import verify_no_future_leakage


def _load_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _parse_kv(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"Expected key=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def cmd_dfs(args: argparse.Namespace) -> int:
    examples = _load_frame(Path(args.examples))
    if "row_id" not in examples.columns:
        examples.insert(0, "row_id", range(len(examples)))
    if args.cutoff_column:
        examples = coerce_dates(examples, [args.cutoff_column])

    table_paths = _parse_kv(args.table)
    time_columns = _parse_kv(args.time_column or [])
    tables = {name: _load_frame(Path(p)) for name, p in table_paths.items()}
    tables = prepare_tables(tables, time_columns)

    res = build_dfs_features(
        examples,
        tables,
        cutoff_column=args.cutoff_column,
        time_columns=time_columns,
        key_columns=args.key_column,
        train_count=args.train_count or len(examples),
        max_features=args.max_features,
        preset=args.preset,
        compact=args.compact,
    )

    if args.verify and args.cutoff_column and time_columns and res.plan.get("kept_columns"):
        check = verify_no_future_leakage(
            lambda sub, tbls: apply_dfs_plan(res.plan, sub, tbls),
            examples,
            tables,
            cutoff_column=args.cutoff_column,
            time_columns=time_columns,
            entity_key=res.plan["entity_key"],
        )
        if not check.passed:
            print(json.dumps(check.to_dict(), indent=2), file=sys.stderr)
            return 2

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in (".parquet", ".pq"):
        res.features.to_parquet(out_path, index=False)
    else:
        res.features.to_csv(out_path, index=False)

    print(
        json.dumps(
            {
                "rows": len(res.features),
                "features": len(res.features.columns) - 1,
                "windows_days": res.plan.get("windows"),
                "output": str(out_path),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toqan-ds",
        description="Toqan DS — autonomous point-in-time relational data science for any tabular model.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_dfs = sub.add_parser("dfs", help="Run zero-LLM point-in-time DuckDB DFS on parquet/csv tables.")
    p_dfs.add_argument("--examples", required=True, help="Path to examples CSV/Parquet.")
    p_dfs.add_argument("--table", action="append", required=True, help="Named table as name=path (repeatable).")
    p_dfs.add_argument("--time-column", action="append", help="Timed table as name=col (repeatable).")
    p_dfs.add_argument("--key-column", action="append", required=True, help="Entity join key column (repeatable).")
    p_dfs.add_argument("--cutoff-column", default=None, help="Cutoff timestamp column in examples.")
    p_dfs.add_argument("--train-count", type=int, default=None, help="Leading training rows used for cleanup.")
    p_dfs.add_argument("--max-features", type=int, default=None, help="Optional feature budget cap.")
    p_dfs.add_argument(
        "--preset",
        choices=["v1", "v2", "v3"],
        default="v3",
        help="DFS engine preset ('v3' default; 'v2' legacy v0.0.1; 'v1' legacy fixed-window).",
    )
    p_dfs.add_argument("--compact", action="store_true", help="Enable API-safe compact feature budget (<= 80).")
    p_dfs.add_argument("--verify", action="store_true", help="Run future-event leakage canary before writing.")
    p_dfs.add_argument("--output", required=True, help="Output feature CSV/Parquet path.")
    p_dfs.set_defaults(func=cmd_dfs)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
