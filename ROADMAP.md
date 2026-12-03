# Roadmap

`toqan-ds` (Toqan Data Scientist) is built around three core principles: strict point-in-time
correctness, zero-cost relational baselines via DuckDB, and an Autonomous Relational Data
Scientist that operates inside a leak-proof sandbox across any LLM provider — feeding tabular
foundation models, GBDTs, or decision models downstream.

## `v0.0.1` — Autonomous Relational Data Scientist (**Shipped**)
- **End-to-end `DataScientist` pipeline:** Raw relational tables -> point-in-time joined features -> pluggable tabular predictors (`LightGBMPredictor`, `SklearnPredictor`, or any custom `TabularPredictor`).
- **Hardened Zero-LLM DuckDB DFS (`dfs.py`):** Adaptive multi-horizon windows + full lifetime history, recency/cadence/non-overlapping velocity primitives, single-pass `FILTER (WHERE ...)` + `mode` + `arg_max`, upgraded depth-2 parent numeric sums/means/last with bounded cutoff chunking, and priority-tiered train-only pruning.
- **Provider-Agnostic Autonomous Relational Data Scientist (`sql_agent/`):** Native adapters for OpenAI Chat & Responses (including reasoning effort + encrypted reasoning replay), Anthropic Messages, Google Gemini, OpenRouter, Groq, DeepSeek, Together, Ollama/vLLM, LiteLLM, or custom factories — plus 9 sandboxed tools and train-only inner-CV selection inside a strict point-in-time sandbox.
- **First-Class Leakage Verification (`verify.py` + `recipe.py`):** Public `verify_no_future_leakage()` canary at `cutoff` and `cutoff + 1s` plus 6 blocking leakage gates.
- **Offline Synthetic Quickstart & Verification Suite:** Self-contained 3-table synthetic e-commerce demo (`examples/quickstart_multitable.py`) and automated unit tests covering DFS, leakage verification, SQL sandboxing, and provider adapters.

## `v0.2` — Native Tabular FM Backends, Benchmarks & 100M+ Row Scaling (**Next**)
- First-class predictor adapters for tabular foundation models / PFNs and AutoML frameworks with automatic compact feature budgeting and validation-gated ensemble selection.
- Reproducible public multi-table benchmark suites and end-to-end evaluation harnesses.
- Native `last-N` event-sequence primitives (`last20` gap/count/spend) and time-decayed exponential moving aggregates in DuckDB DFS.
- Disk-spilling / Arrow-streaming execution for >100M-row event tables under tight RAM caps, plus incremental feature caching keyed by `(schema_hash, plan_hash, cutoff)`.

## `v0.3` — Prompt-Cached Agents & Extended Benchmark Suites (**Planned**)
- Prefix-cached prompt layouts (OpenAI / Anthropic / Gemini prompt caching) to cut agent LLM cost by 50–70%.
- Multi-candidate batched SQL evaluation to reduce LLM round-trips.
- Extended multi-table benchmark suites, regression checks, and community ecosystem integrations.

## `v0.4+` — Production Warehouse Connectors & Decision Models (**Vision**)
- Native connectors for PostgreSQL, Snowflake, Databricks, BigQuery, and MCP servers.
- Listwise ranking (graded NDCG@k with list-metadata leakage gates) and causal uplift / treatment-effect decision models (design-weighted Qini with S/T/DR-learner probes).
- Multi-table synthetic relational data generators for CI stress testing.
