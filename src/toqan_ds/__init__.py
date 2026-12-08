# Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# License text: http://www.apache.org/licenses/LICENSE-2.0

"""toqan-ds (Toqan Data Scientist): Autonomous point-in-time relational data science for any tabular model."""

from . import legacy
from .dfs import (
    DfsBuildResult,
    RobustFMPreprocessor,
    apply_dfs_plan,
    build_dfs_features,
    clean_dfs_features,
    clean_dfs_v3_features,
    fit_transform_fm_safe,
)
from .label_free_filter import (
    LabelFreeFilterStats,
    filter_label_free_features,
    label_free_stats_dict,
)
from .outcome_history import (
    NON_STATIONARY_OH_EXACT,
    CohortPath,
    OutcomeHistoryResult,
    apply_outcome_history_plan,
    build_outcome_history_features,
    discover_cohort_paths,
    filter_stationary_oh_columns,
    outcome_history_cache_key,
)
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
from .text_features import (
    BGE_TEXT_REVISION,
    DEFAULT_TEXT_MODEL,
    TEXT_MODEL_PRESETS,
    TextBuildResult,
    apply_text_plan,
    build_text_features,
    detect_text_columns,
    resolve_device_safe,
    resolve_text_model_name,
    resolve_text_model_revision,
    resolve_text_prefix,
)
from .verify import LeakageCheckResult, LeakageError, blocking, run_agent_gates, verify_no_future_leakage
from .world import Snapshot, SnapshotSpec, TableSpec, TaskSpec, infer_snapshot_spec, open_world

__version__ = "0.1.0"

__all__ = [
    "AnthropicClient",
    "BGE_TEXT_REVISION",
    "CohortPath",
    "DEFAULT_TEXT_MODEL",
    "TEXT_MODEL_PRESETS",
    "DataScientist",
    "DfsBuildResult",
    "FakeLLM",
    "FitReport",
    "GeminiClient",
    "LLMClient",
    "LLMError",
    "LabelFreeFilterStats",
    "LeakageCheckResult",
    "LeakageError",
    "LightGBMPredictor",
    "LiteLLMClient",
    "MissingAPIKeyError",
    "MockLLMClient",
    "NON_STATIONARY_OH_EXACT",
    "OpenAIChatClient",
    "OpenAIResponsesClient",
    "OutcomeHistoryResult",
    "RecipeError",
    "RelationalDataScientist",
    "RelationalTabularPipeline",
    "RobustFMPreprocessor",
    "SQLAgentResult",
    "SklearnPredictor",
    "Snapshot",
    "SnapshotSpec",
    "TableSpec",
    "TabularAgent",
    "TabularPredictor",
    "TaskSpec",
    "TextBuildResult",
    "ToolLLMClient",
    "__version__",
    "apply_dfs_plan",
    "apply_outcome_history_plan",
    "apply_text_plan",
    "blocking",
    "build_dfs_features",
    "build_outcome_history_features",
    "build_recipe",
    "build_text_features",
    "clean_dfs_features",
    "clean_dfs_v3_features",
    "create_llm_client",
    "detect_text_columns",
    "discover_cohort_paths",
    "filter_label_free_features",
    "filter_stationary_oh_columns",
    "fit_transform_fm_safe",
    "guard_sql",
    "infer_snapshot_spec",
    "label_free_stats_dict",
    "legacy",
    "open_world",
    "outcome_history_cache_key",
    "resolve_device_safe",
    "resolve_text_model_name",
    "resolve_text_model_revision",
    "resolve_text_prefix",
    "run_agent_gates",
    "run_checks",
    "run_sql_feature_agent",
    "verify_no_future_leakage",
]
