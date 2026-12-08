# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""End-to-end Autonomous Relational Data Scientist pipeline: raw relational tables -> leak-proof features -> any tabular model.

Works in two modes:
- **Zero-LLM mode** (default, ``llm=None``): Hardened single-pass DuckDB DFS + temporal leakage
  verification + any downstream tabular predictor. Zero API keys required.
- **Data Scientist mode** (``llm=...``): Hardened DuckDB DFS + provider-agnostic Autonomous
  Relational Data Scientist operating inside a strict point-in-time sandbox (with train-only
  inner-CV selection and 6 blocking leakage gates) + any downstream tabular predictor.
"""

from __future__ import annotations

import inspect
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .dfs import DfsBuildResult, apply_dfs_plan, build_dfs_features
from .predictors import LightGBMPredictor, SklearnPredictor, TabularPredictor
from .recipe import build as build_recipe
from .recipe import coerce_dates, prepare_tables
from .sql_agent.llm import LLMClient, ToolLLMClient
from .sql_agent.runner import SQLAgentResult, run_sql_feature_agent
from .verify import LeakageCheckResult, verify_no_future_leakage


@dataclass
class FitReport:
    mode: str                                 # "dfs" | "dfs+sql_agent"
    n_dfs_features: int
    n_agent_features: int
    dropped_dfs_columns: list[str]
    final_feature_columns: list[str]
    leakage_check: LeakageCheckResult | None = None
    agent_usage: dict[str, Any] = field(default_factory=dict)
    gate_report: list[dict[str, Any]] = field(default_factory=list)


class DataScientist:
    """Autonomous Relational Data Scientist: point-in-time feature synthesis + pluggable tabular modeling."""

    def __init__(
        self,
        *,
        task_kind: str = "binary",
        predictor: TabularPredictor | Any | None = None,
        llm: str | LLMClient | ToolLLMClient | None = None,
        provider: str | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        base_url: str | None = None,
        api_mode: str | None = None,
        max_dfs_features: int | None = None,
        max_agent_features: int = 40,
        max_turns: int = 12,
        max_wall_seconds: float = 300.0,
        verify_leakage: bool = True,
        dfs_preset: str = "v3",
        dfs_windows: tuple[int, ...] | list[int] | None = None,
        threads: int | None = None,
        memory_limit: str | None = None,
        temp_directory: str | os.PathLike[str] | None = None,
        seed: int = 42,
    ):
        self.task_kind = task_kind
        self.llm = llm
        self.provider = provider
        self.api_key = api_key
        self.api_key_env = api_key_env
        self.base_url = base_url
        self.api_mode = api_mode
        self.max_dfs_features = max_dfs_features
        self.max_agent_features = max_agent_features
        self.max_turns = max_turns
        self.max_wall_seconds = max_wall_seconds
        self.verify_leakage = verify_leakage
        self.dfs_preset = dfs_preset
        self.dfs_windows = dfs_windows
        self.threads = threads
        self.memory_limit = memory_limit
        self.temp_directory = temp_directory
        self.seed = int(seed)

        if predictor is None:
            try:
                import lightgbm  # noqa: F401

                self.predictor: TabularPredictor = LightGBMPredictor(seed=self.seed)
            except ImportError:
                self.predictor = SklearnPredictor(seed=self.seed)
        elif hasattr(predictor, "fit") and hasattr(predictor, "predict") and "task_kind" in inspect.signature(predictor.fit).parameters:
            self.predictor = predictor
        else:
            # Automatically wrap any scikit-learn estimator
            self.predictor = SklearnPredictor(predictor, seed=self.seed)

        self.dfs_result_: DfsBuildResult | None = None
        self.agent_result_: SQLAgentResult | None = None
        self.feature_columns_: list[str] = []
        self.cutoff_column_: str | None = None
        self.time_columns_: dict[str, str] = {}
        self.key_columns_: list[str] = []
        self.target_column_: str | None = None
        self.caller_columns_: list[str] = []
        self.report_: FitReport | None = None

    def _prepare_examples(
        self,
        df: pd.DataFrame,
        *,
        target_column: str | None,
        cutoff_column: str | None,
    ) -> pd.DataFrame:
        out = df.drop(columns=[target_column], errors="ignore").copy().reset_index(drop=True)
        if cutoff_column and cutoff_column in out.columns:
            out = coerce_dates(out, [cutoff_column])
        if "row_id" not in out.columns:
            out.insert(0, "row_id", np.arange(len(out), dtype=np.int64))
        return out

    def fit(
        self,
        train_examples: pd.DataFrame,
        tables: dict[str, pd.DataFrame],
        *,
        target_column: str,
        cutoff_column: str | None,
        time_columns: dict[str, str],
        key_columns: list[str] | tuple[str, ...],
        val_examples: pd.DataFrame | None = None,
        description: str | None = None,
        task_name: str = "relational-task",
    ) -> "DataScientist":
        """Build point-in-time relational features, verify zero leakage, and fit the predictor."""
        self.target_column_ = target_column
        self.cutoff_column_ = cutoff_column
        self.time_columns_ = dict(time_columns)
        self.key_columns_ = list(key_columns)

        clean_tables = prepare_tables(tables, self.time_columns_)
        y_train = train_examples[target_column].reset_index(drop=True)
        y_val = val_examples[target_column].reset_index(drop=True) if val_examples is not None else None

        if val_examples is not None:
            stacked = pd.concat(
                [
                    train_examples.drop(columns=[target_column], errors="ignore"),
                    val_examples.drop(columns=[target_column], errors="ignore"),
                ],
                ignore_index=True,
            )
        else:
            stacked = train_examples.drop(columns=[target_column], errors="ignore").reset_index(drop=True)

        ex_all = self._prepare_examples(stacked, target_column=None, cutoff_column=cutoff_column)
        n_train = len(train_examples)

        reserved = {"row_id", *self.key_columns_, *([cutoff_column] if cutoff_column else [])}
        self.caller_columns_ = [c for c in ex_all.columns if c not in reserved]

        # Stage 1: Hardened zero-LLM DuckDB DFS
        self.dfs_result_ = build_dfs_features(
            ex_all,
            clean_tables,
            cutoff_column=cutoff_column,
            time_columns=self.time_columns_,
            key_columns=self.key_columns_,
            train_count=n_train,
            caller_columns=self.caller_columns_,
            max_features=self.max_dfs_features,
            windows=self.dfs_windows,
            threads=self.threads,
            memory_limit=self.memory_limit,
            temp_directory=self.temp_directory,
            preset=self.dfs_preset,
        )

        # Optional leakage canary on DFS plan replay
        leakage_res: LeakageCheckResult | None = None
        if self.verify_leakage and cutoff_column and self.time_columns_ and self.dfs_result_.plan.get("kept_columns"):
            entity_key = self.dfs_result_.plan["entity_key"]
            plan = self.dfs_result_.plan

            def _dfs_replay(sub_ex: pd.DataFrame, tbls: dict[str, pd.DataFrame]) -> pd.DataFrame:
                return apply_dfs_plan(
                    plan,
                    sub_ex,
                    tbls,
                    threads=self.threads,
                    memory_limit=self.memory_limit,
                    temp_directory=self.temp_directory,
                )

            leakage_res = verify_no_future_leakage(
                _dfs_replay,
                ex_all,
                clean_tables,
                cutoff_column=cutoff_column,
                time_columns=self.time_columns_,
                entity_key=entity_key,
                raise_on_fail=True,
            )

        # Stage 2 (optional): Provider-agnostic Autonomous Relational Data Scientist (point-in-time sandbox)
        dropped_dfs: list[str] = []
        agent_feats = ex_all[["row_id"]].copy()
        agent_usage: dict[str, Any] = {}
        gate_report: list[dict[str, Any]] = []
        mode = "dfs"

        if self.llm is not None or self.provider is not None:
            mode = "dfs+sql_agent"
            self.agent_result_ = run_sql_feature_agent(
                ex_all,
                clean_tables,
                y_train,
                task_kind=self.task_kind,
                cutoff_column=cutoff_column,
                time_columns=self.time_columns_,
                key_columns=self.key_columns_,
                train_count=n_train,
                description=description,
                task_name=task_name,
                llm=self.llm,
                provider=self.provider,
                api_key=self.api_key,
                api_key_env=self.api_key_env,
                base_url=self.base_url,
                api_mode=self.api_mode,
                dfs_result=self.dfs_result_,
                max_agent_features=self.max_agent_features,
                max_turns=self.max_turns,
                max_wall_seconds=self.max_wall_seconds,
                run_gates=self.verify_leakage,
                seed=self.seed,
            )
            dropped_dfs = list(self.agent_result_.dropped_dfs_columns)
            agent_feats = self.agent_result_.features
            agent_usage = dict(self.agent_result_.usage)
            gate_report = list(self.agent_result_.gate_report)

        # Assemble final feature matrix: caller columns + (DFS - dropped) + agent SQL features
        parts: list[pd.DataFrame] = []
        if self.caller_columns_:
            parts.append(ex_all[self.caller_columns_].reset_index(drop=True))
        dfs_keep = [c for c in self.dfs_result_.features.columns if c != "row_id" and c not in set(dropped_dfs)]
        if dfs_keep:
            parts.append(self.dfs_result_.features[dfs_keep].reset_index(drop=True))
        agent_cols = [c for c in agent_feats.columns if c != "row_id"]
        if agent_cols:
            parts.append(agent_feats[agent_cols].reset_index(drop=True))

        X_all = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=ex_all.index)
        self.feature_columns_ = list(X_all.columns)

        X_tr = X_all.iloc[:n_train].reset_index(drop=True)
        X_va = X_all.iloc[n_train:].reset_index(drop=True) if val_examples is not None else None
        self.predictor.fit(X_tr, y_train, task_kind=self.task_kind, X_val=X_va, y_val=y_val)

        self.report_ = FitReport(
            mode=mode,
            n_dfs_features=len(dfs_keep),
            n_agent_features=len(agent_cols),
            dropped_dfs_columns=dropped_dfs,
            final_feature_columns=list(self.feature_columns_),
            leakage_check=leakage_res,
            agent_usage=agent_usage,
            gate_report=gate_report,
        )
        return self

    def transform(self, examples: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Compute leak-proof features for new examples using the fitted DFS plan + SQL recipe."""
        if self.dfs_result_ is None:
            raise RuntimeError("DataScientist must be fitted before calling transform().")
        clean_tables = prepare_tables(tables, self.time_columns_)
        ex_in = self._prepare_examples(examples, target_column=self.target_column_, cutoff_column=self.cutoff_column_)
        dropped = self.agent_result_.dropped_dfs_columns if self.agent_result_ is not None else ()

        parts: list[pd.DataFrame] = []
        if self.caller_columns_:
            avail_caller = [c for c in self.caller_columns_ if c in ex_in.columns]
            if avail_caller:
                parts.append(ex_in[avail_caller].reset_index(drop=True))

        dfs_out = apply_dfs_plan(
            self.dfs_result_.plan,
            ex_in,
            clean_tables,
            dropped_columns=dropped,
            threads=self.threads,
            memory_limit=self.memory_limit,
            temp_directory=self.temp_directory,
        )
        dfs_cols = [c for c in dfs_out.columns if c != "row_id"]
        if dfs_cols:
            parts.append(dfs_out[dfs_cols].reset_index(drop=True))

        if self.agent_result_ is not None and self.agent_result_.spec:
            agent_out = build_recipe(self.agent_result_.sql, ex_in, clean_tables)
            agent_cols = [c for c in agent_out.columns if c != "row_id"]
            if agent_cols:
                parts.append(agent_out[agent_cols].reset_index(drop=True))

        X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=ex_in.index)
        for col in self.feature_columns_:
            if col not in X.columns:
                X[col] = np.nan
        return X[self.feature_columns_]

    def predict(self, examples: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> np.ndarray:
        """Transform raw relational tables point-in-time and predict with the fitted tabular model."""
        X = self.transform(examples, tables)
        return self.predictor.predict(X)


RelationalDataScientist = DataScientist
TabularAgent = DataScientist
RelationalTabularPipeline = DataScientist
