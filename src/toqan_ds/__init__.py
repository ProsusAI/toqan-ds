# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""toqan-ds (Toqan Data Scientist): Autonomous point-in-time relational data science for any tabular model."""

from .dfs import DfsBuildResult, apply_dfs_plan, build_dfs_features, clean_dfs_features
from .pipeline import (
    DataScientist,
    FitReport,
    RelationalDataScientist,
    RelationalTabularPipeline,
    TabularAgent,
)
from .predictors import (
    LightGBMPredictor,
    SklearnPredictor,
    TabularPredictor,
)
from .recipe import RecipeError, guard_sql, run_checks
from .recipe import build as build_recipe
from .sql_agent.llm import (
    AnthropicClient,
    FakeLLM,
    GeminiClient,
    LiteLLMClient,
    LLMClient,
    LLMError,
    MissingAPIKeyError,
    MockLLMClient,
    OpenAIChatClient,
    OpenAIResponsesClient,
    ToolLLMClient,
    create_llm_client,
)
from .sql_agent.runner import SQLAgentResult, run_sql_feature_agent
from .verify import LeakageCheckResult, LeakageError, blocking, run_agent_gates, verify_no_future_leakage
from .world import Snapshot, SnapshotSpec, TableSpec, TaskSpec, infer_snapshot_spec, open_world

__version__ = "0.0.1.post1"

__all__ = [
    "AnthropicClient",
    "DataScientist",
    "DfsBuildResult",
    "FakeLLM",
    "FitReport",
    "GeminiClient",
    "LLMClient",
    "LLMError",
    "LeakageCheckResult",
    "LeakageError",
    "LightGBMPredictor",
    "LiteLLMClient",
    "MissingAPIKeyError",
    "MockLLMClient",
    "OpenAIChatClient",
    "OpenAIResponsesClient",
    "RecipeError",
    "RelationalDataScientist",
    "RelationalTabularPipeline",
    "SQLAgentResult",
    "SklearnPredictor",
    "Snapshot",
    "SnapshotSpec",
    "TableSpec",
    "TabularAgent",
    "TabularPredictor",
    "TaskSpec",
    "ToolLLMClient",
    "__version__",
    "apply_dfs_plan",
    "blocking",
    "build_dfs_features",
    "build_recipe",
    "clean_dfs_features",
    "create_llm_client",
    "guard_sql",
    "infer_snapshot_spec",
    "open_world",
    "run_agent_gates",
    "run_checks",
    "run_sql_feature_agent",
    "verify_no_future_leakage",
]
