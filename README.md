<p align="center">
  <img src="https://raw.githubusercontent.com/ProsusAI/toqan-ds/main/docs/assets/hero.svg" alt="toqan-ds — The Autonomous Data Scientist for Relational Databases" width="100%" />
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-252BDD?style=flat-square&labelColor=211D1D&logo=python&logoColor=white" alt="Python 3.10+" /></a>
  <a href="src/toqan_ds/dfs_v3.py"><img src="https://img.shields.io/badge/Engine-DuckDB_DFS_v3%2B-895B00?style=flat-square&labelColor=211D1D&logo=duckdb&logoColor=white" alt="DuckDB DFS v3+" /></a>
  <a href="src/toqan_ds/sql_agent/llm.py"><img src="https://img.shields.io/badge/LLM-Any_API_Key_or_$0-C20000?style=flat-square&labelColor=211D1D&logo=white&logoColor=white" alt="Any LLM API Key" /></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-125%2F125_Passing-007118?style=flat-square&labelColor=211D1D&logo=white&logoColor=white" alt="Tests 125/125" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-6E4A0A?style=flat-square&labelColor=211D1D&logo=white&logoColor=white" alt="License: Apache-2.0" /></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#whats-in-v010">What's in v0.1.0</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#legacy-baselines">Legacy Baselines</a> ·
  <a href="#licensing-notice">Licensing</a>
</p>

**Turn any multi-table database into leak-free, prediction-ready inputs for any ML model** *(gradient-boosted trees, tabular foundation models, LLMs, or decision models)*.

Most predictive models expect clean, point-in-time inputs, while real data lives across relational tables where hand-written joins are slow and easy to leak future data into. **`toqan-ds`** runs locally on DuckDB (`$0` schema-driven Deep Feature Synthesis v3+, stationary matured outcome history, optional text embeddings, and an optional LLM-powered autonomous Data Scientist mode), emits plain auditable SQL, does not send raw table rows to an LLM (in agent mode, row values and value lists are redacted from tool results before they reach the model by default; the `redact_raw_values=False` setting disables this), and verifies every feature with automated future-data leakage gates.

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/ProsusAI/toqan-ds/main/docs/assets/architecture.svg" alt="toqan-ds Architecture — Database-to-Any-Model Router" width="100%" />
</p>

## Quickstart

```bash
# Option 1: Install from PyPI (zero-key DuckDB DFS v3+ core)
pip install toqan-ds

# Optional extras:
pip install "toqan-ds[lgbm]"    # LightGBM predictor
pip install "toqan-ds[text]"    # Point-in-time dense text embeddings (BAAI/bge-small-en-v1.5, MIT)
pip install "toqan-ds[agent]"   # Optional Autonomous SQL Data Scientist agent

# Option 2: Install from source (clone & editable install)
git clone https://github.com/ProsusAI/toqan-ds.git && cd toqan-ds && pip install -e ".[lgbm]"
```

```python
from toqan_ds import DataScientist

ds = DataScientist(task_kind="binary", verify_leakage=True)  # $0 zero-key DuckDB DFS v3+
ds.fit(
    train_df,
    {"customers": customers, "orders": orders},
    target_column="churn",
    cutoff_column="cutoff",
    time_columns={"orders": "order_time"},
    key_columns=["customer_id"],
)
preds = ds.predict(test_df, {"customers": customers, "orders": orders})
```

> **Provider-agnostic by design:** Run at `$0` with zero keys, or pass any LLM API key with `llm="<your-model>"` (OpenAI, Anthropic, Google Gemini, Ollama / local OpenAI-compatible endpoints, or `provider="litellm"`). Try the `< 3s` offline synthetic demo: `python examples/quickstart_multitable.py`.

> **Privacy:** `toqan-ds` runs locally and sends no data or usage information to Prosus. When you enable the optional LLM agent, requests are sent only to your configured provider endpoint using your own API key and are subject to that provider's terms. The optional `[text]` extra downloads embedding models from Hugging Face on first use. The legacy event-sequence and decision-prompt helpers produce text, with best-effort redaction of URLs, emails, handles, phone numbers, UUIDs, IPv4 addresses and long digit runs (not a guarantee), that you may choose to send to a model; what you send, and to whom, is your responsibility.

## What's in `v0.1.0`

`toqan-ds` `v0.1.0` promotes a 100% model-agnostic, strictly inductive relational feature stack as the default engine:

- **DFS v3+ Engine:** Schema-driven DuckDB SQL synthesis across 1-hop, 2-hop, and static-graph paths with exponential decay, temporal entropy, and cohort context.
- **Stationary Matured Outcome History:** Pure DuckDB point-in-time entity outcome history and Leave-One-Out peer cohort encoding with strict horizon maturity guards.
- **Label-Free Feature Cleaning & Robust Preprocessing:** Train-only, zero-label column filtering paired with quantile-clipped, `log1p`-stabilized `float32` preprocessing.
- **Optional Point-in-Time Text Embeddings (`toqan-ds[text]`):** Pre-cutoff free-text encoding with pinned `BAAI/bge-small-en-v1.5` (MIT) or TF-IDF fallback and train-only SVD compression.
- **Standalone Leakage Verification:** Automated point-in-time leak canary runnable against *any* custom SQL, dbt, or Python feature pipeline.

<details>
<summary>Technical details (APIs, defaults & pinned text revision)</summary>

- **DFS v3+ (`build_dfs_features`, default `preset="v3"`):** Strictly inductive (`[:train_count]`) DuckDB synthesis across 1-hop, 2-hop bipartite `ASOF`, and static-graph paths — combining continuous exponential decay intensities, exact k-th recency & inter-event gap acceleration, temporal Shannon entropy, macro normalization & causal historical peer ranks (`causal_peer_rank_*`), strictly pre-cutoff peer/cohort context, calendar-drift guard, compact feature budgeting, and `float32` output.
- **Outcome History (`build_outcome_history_features`):** Point-in-time entity outcome history (`known_at = anchor + H <= LEAST(seed_ts, visible_cutoff)`) and exact Leave-One-Out (LOO) peer cohort target encoding, defaulting to stationary columns (`stationary_only=True`) with target-isolated cache keys (`outcome_history_cache_key`).
- **Cleaning & Preprocessing (`filter_label_free_features`, `RobustFMPreprocessor`):** Train-only, zero-label column filtering (nested, constant, exact-duplicate, and optional collinearity pruning) plus quantile-clipped, `log1p`-stabilized `float32` preprocessing safe for CPU and GPU models alike.
- **Text Embeddings (`toqan-ds[text]`, `detect_text_columns`):** Schema-driven free-text column discovery, strictly pre-cutoff encoding with pinned `BAAI/bge-small-en-v1.5` (MIT, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`) or zero-dependency TF-IDF fallback, recency-weighted pooling, and train-only `TruncatedSVD` compression.
- **Leakage Verification (`verify_no_future_leakage`):** Standalone future-data leak canary for verifying custom SQL, dbt, or Python feature pipelines.

</details>

## Benchmarks

Self-computed standalone benchmark results and rankings across the 21 RelBench v1 tasks — evaluated with `PriorLabs/relarena` (`relarena-α`) against `fastdfs==1.2` on frozen `LightGBM` and `Kumo-Tabular-L`, together with methodology, confidence intervals, cold featurization runtime/RAM profiles, and third-party licence & trademark disclosures — are reported in **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

**`v0.1.2` update:** Keeps 100% of training and evaluation text via chunked dense embeddings, replaces SQL lambdas with standard SQL for DuckDB 2.x (`duckdb>=1.5,<3`; DuckDB 1.2 is no longer supported), removes all row-count and table-size feature switches for one uniform 2-hop DFS v3+ and latest point-in-time text pipeline, removes 20% text-coverage cut-offs, sets `filter_target_names=False` by default, fixes doubly linked tables and `causal_peer_rank_*` tie jitter, uses data-driven column/FK selection with a shared 8-column parent-table budget, and includes a verified 21-task RelArena replay (`toqan-ds-kumo`: `2087.2` Models + Systems / `2099.7` Models-Only, max wall `2.82 h`, peak RAM `103.7 GiB`, peak VRAM `44.9 GiB`; `toqan-ds-lightgbm`: `1882.5` / `1897.1`, max wall `1.02 h`, peak RAM `52.9 GiB`; self-computed point-estimate Elo; confidence intervals overlap; not endorsed by Prior Labs) — see [`CHANGELOG.md`](CHANGELOG.md) and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## Legacy Baselines

Legacy baselines remain available under `toqan_ds.legacy`.

<details>
<summary>Show legacy baselines & code examples (DFS-full, v0.0.1 DFS, Event Sequences)</summary>

- **Legacy Heuristic DFS-full & `v0.0.1` DFS (`toqan_ds.legacy.dfs_full` / `legacy_dfs`):** Fixed-window (`7/28/90d`) Heuristic DFS-full (`preset="dfs_full"` — with category `mode`/`last`, depth-2 parent-of-child aggregates, lifetime + last-20 cadence history, and per-window numeric `gap_flags`), alongside the `v0.0.1` hardened DFS (`preset="v2"`) and bare fixed-window (`preset="v1"`) baselines.
- **Legacy Event Sequence & Decision-Prompt Readouts (`toqan_ds.legacy`):** Deterministic chronological event-history serializer (`build_event_sequences`, `format_event_sequence`, with optional `carry_columns`, `7/30/90d` exact full-history summaries, inter-event gaps, best-effort redaction of URLs, emails, handles, phone numbers, UUIDs, IPv4 addresses and long digit runs (not a guarantee), and token-budget capping), `lite_table` / compact candidate views (`format_lite_table`, `render_compact_row`), decision prompts & single-pass readouts (`ProtocolCard`, `build_decision_prompt`, `build_uplift_prompts`, SHA-256 deterministic ranking shuffle), and 12-class log-space count decoders (`EDGES_12`, `fit_count_block`, `decode_count`, `average_two_order_probs`).

```python
from toqan_ds.legacy import (
    EventSequenceConfig,
    ProtocolCard,
    build_decision_prompt,
    build_event_sequences,
    dfs_full,
)

# Fixed-window Heuristic DFS-full baseline (v1 + mode/last + history + gap_flags)
legacy_res = dfs_full(
    examples, tables, cutoff_column="cutoff", time_columns={"orders": "order_time"},
    key_columns=["customer_id"], train_count=len(train_df),
)

# Deterministic chronological Event Sequence + decision-model prompt & readout
seq_res = build_event_sequences(
    examples, tables, cutoff_column="cutoff", time_columns={"orders": "order_time"},
    key_columns=["customer_id"], config=EventSequenceConfig(k=20, budget_tokens=600),
)
prompt = build_decision_prompt(
    seq_res.frame.iloc[0]["event_sequence"],
    ProtocolCard.binary("Will this customer churn in the next 30 days?"),
)
```

</details>

## Citations

See **[`CITATIONS.md`](CITATIONS.md)** for academic references.

## Licensing notice

**Effective date:** 5 December 2026

**What the Apache-2.0 licence covers.** The Apache License 2.0 in this repository applies **only** to the toqan-ds source code, tests, scripts and documentation that MIH AI B.V. owns. It does **not** cover:
- **Third-party software.** Libraries such as DuckDB, pandas, scikit-learn, sentence-transformers, PyTorch, and others are installed by you from public package indexes. They are not bundled with or distributed by toqan-ds, and each remains under its own licence. See [third-party-notices.md](third-party-notices.md).
- **Third-party models and weights.** toqan-ds does not include model weights. When you opt into `toqan-ds[text]`, the default text encoder `BAAI/bge-small-en-v1.5` (MIT License) is downloaded at runtime from Hugging Face Hub. Any third-party pretrained models or weights you choose to connect or download at runtime are governed solely by their own licences, and you are responsible for complying with them (including any non-commercial restrictions).
- **Datasets.** This repository contains code, tests, and a synthetic offline demo only; no third-party datasets are included. Any external datasets you use with toqan-ds remain subject to their own terms.

**Licensor.** The code in this repository is licensed by MIH AI B.V. under the Apache License, Version 2.0.

**Third-party notices.** The SciPy wheel from PyPI contains libgfortran (GPL-3.0-or-later with the GCC Runtime Library Exception) and libquadmath (LGPL-2.1-or-later), which are loaded and not distributed by toqan-ds. GPU installs of optional PyTorch-based downstream libraries pull NVIDIA CUDA libraries that NVIDIA licenses under its own terms. If you redistribute toqan-ds together with any third-party package, you are responsible for complying with that package's licence.

**Trademarks.** "Toqan" is a trademark of MIH AI B.V. or its affiliates. No trademark rights are granted by the Apache License 2.0 or by this project.

**No warranty.** The software is provided "AS IS", without warranty of any kind. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Contributing

Contributions are welcome. By submitting a contribution you agree that it is licensed under the Apache License 2.0 (see Section 5 of that licence). See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute.

Please report security issues privately as described in [SECURITY.md](SECURITY.md).

## Copyright

Copyright (c) 2026 MIH AI B.V. Licensed under the Apache License, Version 2.0.
