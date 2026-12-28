# Benchmarks (`toqan-ds v0.1.0`)

This document reports public relational benchmark results for the model-agnostic `toqan-ds` `v0.1.0` feature pipeline (DFS v3+, stationary matured outcome history, label-free feature filtering, and optional pinned `BAAI/bge-small-en-v1.5` text embeddings) under a controlled **2×2 fixed-predictor** evaluation (`fastdfs==1.2` vs. `toqan-ds v0.1.0` across frozen CPU `LightGBM` and frozen GPU `Kumo-Tabular-L`) on the official `PriorLabs/relarena` (`relarena-α`) harness. The settings used are listed below; run scripts and configurations will be published with the `relarena` adapter.

> **Important Notice (Code vs. Third-Party Models & Trademarks):**
> `toqan-ds` itself is licensed under **Apache-2.0** by MIH AI B.V. and bundles **no** third-party model weights, datasets, or benchmark harnesses. All downstream models and control featurizers evaluated below are independent third-party open-weight or open-source packages installed separately under their own licences (listed in Section 3). References to third-party names and marks — including NVIDIA and Kumo-Tabular (note that the OpenMDW License Agreement 1.1 grants **no** trademark licence), PriorLabs, RelArena, TabPFN, RelBench, TabICL, LightGBM, and `fastdfs` — are strictly factual, nominative identifications of third-party software and public benchmarks and imply no sponsorship, affiliation, or endorsement.

---

## 1. Controlled 2×2 Fixed-Predictor RelArena-α Results (21 RelBench v1 Tasks — Snapshot as of December 6, 2026)

### Protocol & Provenance
- **Benchmark suite:** All 21 official RelBench v1 entity prediction tasks (12 binary classification, 9 regression) evaluated via the official `PriorLabs/relarena` (`relarena-α`) harness (`relarena==0.1.5`, `relarena.runner.run_experiment`, nested temporal `InnerSplit` + `OuterSplit`, `upto_test_timestamp=True`, `seed=0`, `n_trials=0`).
- **Evaluation & leaderboard snapshot dates:** Core evaluations run 5 December 2026 (`run_date_utc: 2026-12-05`; zero-PyTorch `DFS v3+ + stationary OH` on `Kumo-Tabular-L` evaluated `2026-12-06`); all standalone rankings are computed against the official 21-task `PriorLabs/relarena` (`relarena-α`) leaderboard snapshot **as of December 6, 2026** (`2026-12-06`).
- **Hardware allocation:** 16 dedicated CPU cores per task for featurization and untuned `LightGBM` (`lightgbm==4.7.0`, CPU-only); single GPU per task for `Kumo-Tabular-L` (compute and peak VRAM reported in Section 2).
- **Controlled fixed-predictor design:** Each downstream predictor is held strictly identical (`n_trials=0`, zero per-featurizer tuning) across `fastdfs==1.2` (`d=4` + `_RDBL_target_history`, RelArena default) and `toqan-ds v0.1.0` (`duckdb==2.0.1`, zero per-model edits to `src/toqan_ds/`). The full `toqan-ds` stack combines DFS v3+, stationary matured outcome history (`use_outcome_history=True`), label-free filtering, and pinned `BAAI/bge-small-en-v1.5` text embeddings (rev `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, MIT); zero-PyTorch `bare DFS v3+` and `DFS v3+ + stationary OH` variants are reported alongside.
- **Leaderboard verification:** `0.00` maximum Elo discrepancy versus the official `PriorLabs/relarena` (`relarena-α`) leaderboard computation as of December 6, 2026 across both the **Models** (`n=16` standalone) and **Models + systems** (`n=20` standalone) tracks.

### Standalone 2×2 Fixed-Predictor Table (Self-computed vs. published `PriorLabs/relarena` baselines as of December 6, 2026)

<p align="center">
  <img src="assets/relarena_elo_leaderboard.png" alt="toqan-ds v0.1.0 vs. published RelArena-α baselines across 21 RelBench v1 tasks as of December 6, 2026: both toqan-ds v0.1.0 full (+ text + OH, 2096.7 Models / 2082.9 All) and bare (DFS v3+, 2080.5 Models / 2052.7 All) with Kumo-Tabular-L have the highest point-estimate Elo (self-computed; confidence intervals overlap)" width="100%" />
</p>

Each row is scored standalone against the 15 official RelArena `Models` baselines (`n = 16`) and 19 official `Models + systems` baselines (`n = 20`) on the official 21-task `PriorLabs/relarena` (`relarena-α`) leaderboard **as of December 6, 2026**:

> **How to read these rankings.** As of 6 December 2026, on the 21 RelBench v1 tasks, `toqan-ds v0.1.0` with `Kumo-Tabular-L` has the highest point-estimate Elo (2096.7; 95% CI 1989.2 to 2267.3) among the 16 models-only entries in the comparison. Confidence intervals overlap with other entries, so the ordering is not statistically conclusive. Ranks are self-computed against the published `PriorLabs/relarena` baselines; this is not an official leaderboard entry and has not been verified or endorsed by Prior Labs.

| Fixed Predictor (Licence) | Featurizer | Models-Only Rank by Elo point estimate (`n=16`, as of Dec 6, 2026; CIs overlap) | Models-Only Elo (95% CI) | Δ vs. `fastdfs` (21-Task W–L) |
| :--- | :--- | :---: | :---: | :---: |
| `LightGBM` (`lightgbm==4.7.0`, CPU, untuned, MIT) | `fastdfs==1.2` (`d=4` + `_RDBL_target_history`) | 9th of 16 | `1718.2` `[1637.2, 1811.2]` | baseline |
| `LightGBM` (`lightgbm==4.7.0`, CPU, untuned, MIT) | **`toqan-ds v0.1.0`** (`DFS v3+` + stationary OH)\* | 5th of 16 | **`1907.1`** `[1838.2, 2025.6]` *(full w/ text SVD: `1861.6`, 6th of 16)* | **`+188.9`** (`18–3` W–L) |
| `Kumo-Tabular-L` (`structured-data-models==0.3.0`, OpenMDW-1.1, `n_trials=0`) | `fastdfs==1.2` (`d=4` + `_RDBL_target_history`) | 4th of 16 | `1905.2` `[1810.7, 2033.7]` | baseline |
| `Kumo-Tabular-L` (`structured-data-models==0.3.0`, OpenMDW-1.1, `n_trials=0`) | **`toqan-ds v0.1.0`** (full)\*\* | 1st of 16 by point estimate *(1st of 20 incl. systems, `2082.9`)* | **`2096.7`** `[1989.2, 2267.3]` | **`+191.5`** (`17–4` W–L) |

\* *Primary untuned `LightGBM` row uses zero-PyTorch `toqan-ds` (`DFS v3+` + stationary OH); with dense BGE text SVD enabled (`toqan-ds` full), untuned default `LightGBM` (`n_trials=0`) reaches `1861.6` Elo (6th of 16, `+143.4` / `17–4` vs. `fastdfs`, `+493` vs. `1368.6` entity-only) because default `LightGBM` overfits dense text SVD on 2 classification tasks (`rel-amazon/item-churn`, `rel-f1/driver-dnf`).*
\*\* *Zero-PyTorch `toqan-ds` variants on frozen `Kumo-Tabular-L` also have the highest point-estimate Elo among Models and among Models + Systems as of December 6, 2026 (confidence intervals overlap): bare `DFS v3+` (no text/OH) reaches **`2080.5`** (`+175.3`, **`19–2`** W–L; `2052.7` All) and `DFS v3+` + stationary OH (no text) reaches **`2090.1`** (`+184.9`, **`19–2`** W–L; `2063.1` All).*

**Key factual takeaways:**
1. **Fixed CPU `LightGBM` (`lightgbm==4.7.0`, untuned):** Swapping `fastdfs==1.2` (`d=4` + `_RDBL_target_history`, `1718.2` Elo, 9th of 16) for `toqan-ds` (`DFS v3+` + stationary OH) raises Elo by **`+188.9`** to **`1907.1`** (**5th of 16** Models, **5th of 20** Models + Systems at `1886.5`, **`18–3`** W–L vs. `fastdfs` and **`21–0`** vs. the `1368.6` official `entity-only` `LightGBM` baseline as of December 6, 2026). Bare `toqan-ds` DFS v3+ alone reaches `1842.0` (6th of 16, `+123.8` / `16–5`).
2. **Fixed GPU `Kumo-Tabular-L` (`structured-data-models==0.3.0`, `n_trials=0`):** Swapping `fastdfs==1.2` (`d=4` + `_RDBL_target_history`, `1905.2` Elo, 4th of 16) for `toqan-ds` (full) raises Elo by **`+191.5`** to **`2096.7`** (1st of 16 Models by point estimate, `85.4%` win rate; 1st of 20 Models + Systems at **`2082.9`**, **`17–4`** W–L; confidence intervals overlap). Both zero-PyTorch variants also have the highest point-estimate Elo among Models and Models + Systems as of December 6, 2026: **bare DFS v3+** (`2080.5` Models / `2052.7` All, **`19–2`** W–L vs. `fastdfs`) and **DFS v3+ + stationary OH** (`2090.1` Models / `2063.1` All, **`19–2`** W–L vs. `fastdfs`).

*Note on overlapping confidence intervals:* Per RelArena's paired bootstrap methodology, 95% confidence intervals reflect uncertainty across the 21 RelBench v1 tasks; readers should interpret point-estimate Elo differences alongside reported 95% CIs and per-task W–L counts.

### `v0.1.2` Replay (21 RelBench v1 Tasks)

Re-running all 21 official RelBench v1 tasks on `toqan-ds v0.1.2` — keeping 100% of training and evaluation text via chunked dense embeddings, using zero-lambda SQL compatible with `duckdb>=1.5,<3` (tested on `duckdb==1.5.0`, `lightgbm==4.6.0`, `structured-data-models==0.3.0`), removing all row-count and table-size feature switches for one uniform 2-hop DFS v3+ and latest point-in-time text pipeline, removing 20% text-coverage cut-offs, applying data-driven column/FK selection with a shared 8-column parent-table budget, fixing doubly linked tables and `causal_peer_rank_*` tie jitter, setting `filter_target_names=False` by default, and dropping class-balanced Kumo context in the RelArena adapter — under the `PriorLabs/relarena` (`seed=0`, `n_trials=0`) harness gives the following self-computed point-estimate Elo scores (confidence intervals overlap across entries; this is not an official leaderboard entry and is not verified or endorsed by Prior Labs):
- **`toqan-ds-kumo` (`v0.1.2`, 21/21 tasks):** **`2087.2`** Models + Systems (`n=21`, 95% CI `2003.8` to `2210.3`) / **`2099.7`** Models-Only (`n=17`, 95% CI `2013.4` to `2239.9`). Total wall time `16.31 h` (`16.16 h` fit+predict; median `19.2 min`, max `169.3 min` / `2.82 h` on `rel-amazon/user-ltv`), peak host RAM `103.7 GiB` (`/usr/bin/time -v`, median `52.2 GiB`), peak GPU VRAM `44.9 GiB` (`nvidia-smi` on 1× NVIDIA H200).
- **`toqan-ds-lightgbm` (`v0.1.2`, 21/21 tasks):** **`1882.5`** Models + Systems (`n=21`, 95% CI `1796.8` to `1989.1`) / **`1897.1`** Models-Only (`n=17`, 95% CI `1802.2` to `2012.4`). Total wall time `6.77 h` (`6.64 h` fit+predict; median `14.3 min`, max `61.1 min` / `1.02 h` on `rel-stack/post-votes`), peak host RAM `52.9 GiB` (`/usr/bin/time -v`, median `29.9 GiB`), CPU only.

### `v0.1.1` Non-Transductive Replay (21 RelBench v1 Tasks)

Re-running all 21 official RelBench v1 tasks on `toqan-ds v0.1.1` — replacing batch `pct_rank_*` with strictly inductive `< seed_time` `causal_peer_rank_*`, restricting the `max_unique_texts` cap to training rows, profiling all roles in symmetric static graphs, and using DuckDB 1.2-compatible arrow-lambda syntax — under the same `PriorLabs/relarena` (`seed=0`, `n_trials=0`) harness gives the following self-computed point-estimate Elo scores (confidence intervals overlap across entries; this is not an official leaderboard entry and is not verified or endorsed by Prior Labs):
- **`toqan-ds-kumo` (`v0.1.1`, 21/21 tasks):** **`2063.2`** Models + Systems / **`2072.0`** Models-Only (self-computed point-estimate Elo).
- **`toqan-ds-lightgbm` (`v0.1.1`, 21/21 tasks):** **`1858.8`** Models + Systems / **`1863.9`** Models-Only (self-computed point-estimate Elo).

---

## 2. Compute, Cold Featurization Runtime & Peak RAM (`< 60 GiB`)

### End-to-End Model Compute & Peak VRAM (21 Tasks, `toqan-ds` Full)
- **`toqan-ds` + `LightGBM` (`lightgbm==4.7.0`, CPU, 16 threads/task):** `1.96 h` total compute, `0.0 GB` VRAM.
- **`toqan-ds` + `Kumo-Tabular-L` (`structured-data-models==0.3.0`, single GPU/task):** `8.92 h` total compute, `36.38 GB` peak VRAM.

### Cold Featurization Runtime & Peak RAM (`toqan-ds v0.1.0`, 16 Dedicated CPU Cores/Task, Inner + Outer Splits)

Measured on cold-cache end-to-end featurization (`seed=0`, `duckdb==2.0.1`) across all 21 RelBench v1 tasks:
- **Core DFS v3+** *(bare, zero-PyTorch)*: **`123.8 m`** (`7,428.2 s`) total, **`262.9 s`** median task time, **`620`** median kept features (`688` raw).
- **DFS v3+ + stationary outcome history** *(zero-PyTorch)*: **`134.4 m`** (`8,066.1 s`) total, **`308.6 s`** median task time, **`628`** median kept features (`706` raw).

Across the 4 largest RelBench v1 schemas under the same cold-cache protocol, `toqan-ds v0.1.0` stays below **`60 GiB`** peak RSS:

| Task & Configuration | Peak RSS (`toqan-ds v0.1.0`) | Cold Featurize Time | Outer Kept Features |
| :--- | :---: | :---: | :---: |
| `rel-stack/user-badge` *(bare DFS v3+)* | **`59.64 GiB`** (`61.1 GB`) | `648.7 s` | `646` |
| `rel-hm/item-sales` *(bare DFS v3+)* | **`29.06 GiB`** (`29.8 GB`) | `616.5 s` | `158` |
| `rel-event/user-attendance` *(bare DFS v3+)* | **`19.88 GiB`** (`20.4 GB`) | `688.2 s` | `2,548` |
| `rel-event/user-repeat` *(DFS v3+ + stationary OH)* | **`19.24 GiB`** (`19.7 GB`) | `265.4 s` | `2,484` |

In `v0.1.0`, DuckDB `memory_limit` defaults automatically to 60% of available host or Linux container cgroup RAM, and callers can additionally configure `memory_limit`, `temp_directory` (for disk spill), or tighter feature budgets on memory-constrained hosts.

---

## 3. Pinned Versions, Commit SHAs, Licences & Attribution Summary

- **`toqan-ds` (`v0.1.0`):** Apache License 2.0 (Copyright (c) 2026 MIH AI B.V.).
- **`BAAI/bge-small-en-v1.5`** (optional runtime download via `toqan-ds[text]`, Hugging Face rev `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`): MIT License.
- **`fastdfs` (`fastdfs==1.2`, `d=4`):** Third-party open-source relational feature engineering library (Apache-2.0, HKU Shanghai X-Lab; https://github.com/HKUSHXLab/fastdfs), used strictly as an independent fixed-predictor benchmark control.
- **`DuckDB` (`2.0.1`):** MIT License.
- **`LightGBM` (`4.7.0`):** MIT License (Microsoft Corporation).
- **`Kumo-Tabular-L` (`structured-data-models==0.3.0`, `nvidia/Kumo-Tabular` rev `c5893d418e162b9f841ae179dc767afefff73831`):** OpenMDW License Agreement 1.1 (grants no trademark rights in NVIDIA or Kumo marks).
- **`RelBench` & `RelArena` (`relarena==0.1.5`):** Independent public benchmarks and evaluation harnesses maintained by their respective authors (`stanford-star/relbench`, `PriorLabs/relarena`); all benchmark results and `relarena-α` leaderboard rankings reported above are factual evaluations produced on public RelBench v1 tasks as of December 6, 2026.

## Datasets and data terms

Results are reported on RelBench v1 tasks. No data is included in this repository. Each database is retrieved separately through RelBench and remains subject to its own upstream terms; see the [RelBench dataset card](https://huggingface.co/datasets/stanford-star/relbench-v1).
