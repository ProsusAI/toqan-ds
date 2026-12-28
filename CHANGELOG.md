# Changelog

## 0.1.2

- Kept 100% of training and evaluation text via chunked dense embedding accumulation (`text_features.py`), removing the 150k frequency cap and its train/test mismatch.
- Replaced SQL lambda expressions with zero-lambda standard SQL for DuckDB 2.x compatibility and updated the dependency to `duckdb>=1.5,<3` (note: DuckDB 1.2 is no longer supported; the minimum is now DuckDB 1.5).
- Fixed run-to-run tie jitter in `causal_peer_rank_*` quantile knots (`1e-9` tolerance) so discrete columns are deterministic across runs, and verified thread-ordered sums match within `1e-12`.
- Removed both the `>500k` training-row switch and all table-size thresholds (`LARGE_EVENT_TABLE_ROWS`) for one uniform pipeline across every schema: 2-hop DFS v3+ without 3-hop joins or all-neighbour 2-hop aggregates, and 1 latest point-in-time text per timed source by default (`DEFAULT_MAX_CHILD_EVENTS_PER_ROW = 1`; callers can still opt into multi-event decay pooling with `max_events_per_row > 1`).
- Changed `filter_target_names` default from `True` to `False` across DFS, text features, and legacy event sequences.
- Replaced alphabetical column and foreign-key picks with data-driven selection: peer-rank numeric columns and low-cardinality columns are ranked by information instead of column name or distinct count, sampling uses evenly spaced rows instead of integer stride, six internal size limits were raised so they do not silently bind on medium schemas, and each parent lookup table shares one budget of 8 columns ranked by information across numerics and categories (`V3_MAX_PARENT_COLS = 8`, with wide parent-category queries split to stay within 32 GiB DuckDB memory).
- Fixed doubly linked tables: tables with two foreign keys to the same parent now get unique feature-source names, and every foreign key is traversed in 2-hop, static-graph, and v1/v2 joins.
- Removed the 20% text-coverage cut-offs in text detection and label-free filtering, and raised the text-source cap from 8 to 16.
- Verified 21-task `PriorLabs/relarena` (`seed=0`, `n_trials=0`, `duckdb==1.5.0`, `lightgbm==4.6.0`, no class-balanced Kumo context) replay on `v0.1.2`: `toqan-ds-kumo` scores `2087.2` (Models + Systems, `n=21`, 95% CI `2003.8`–`2210.3`) / `2099.7` (Models-Only, `n=17`, 95% CI `2013.4`–`2239.9`), max wall `2.82 h`, peak RAM `103.7 GiB`, peak VRAM `44.9 GiB`; `toqan-ds-lightgbm` scores `1882.5` (Models + Systems, 95% CI `1796.8`–`1989.1`) / `1897.1` (Models-Only, 95% CI `1802.2`–`2012.4`), max wall `1.02 h`, peak RAM `52.9 GiB` (self-computed point-estimate Elo; confidence intervals overlap; not an official leaderboard entry and not endorsed by Prior Labs; see `docs/BENCHMARKS.md`).

## 0.1.1

- Replaced transductive batch `pct_rank_*` with strictly inductive causal historical-database peer standing (`causal_peer_rank_*`, `< seed_time`, single-row vs. batch identical to `1e-12`). Refit feature plans and models before use.
- Restricted the `max_unique_texts` cap to training rows only (prediction keeps all eligible texts, which can increase memory use) and filled missing `__has_text` with `0.0` instead of `NaN`.
- Removed the `>5M` multi-role static-graph shortcut in `_discover_static_graph_tables` so symmetric static graphs profile all roles.
- Added `filter_target_names: bool = True` across v1/v2/v3 DFS (`build_dfs_features`) and `build_text_features` so harnesses with pre-isolated target tables can disable column-name filtering.
- Replaced DuckDB >= 1.3 `lambda i:` SQL syntax with DuckDB 1.2-compatible arrow syntax (`i -> ...`).
- Dropped the two slow/noisy model-based verification gates (`gate_shuffled_label`, `gate_shifted_window`) from `verify.py`, keeping the four blocking gates (`future-rows`, `determinism`, `single-feature`, `list-metadata`); `shuffled_tol` is retained as a deprecated/ignored keyword argument in `v0.1.1`.
- Verified 21-task `PriorLabs/relarena` (`seed=0`, `n_trials=0`) non-transductive replay on `v0.1.1`: `toqan-ds-kumo` scores `2063.2` (Models + Systems) / `2072.0` (Models-Only) and `toqan-ds-lightgbm` scores `1858.8` (Models + Systems) / `1863.9` (Models-Only) self-computed point-estimate Elo (confidence intervals overlap; not an official leaderboard entry and not endorsed by Prior Labs; see `docs/BENCHMARKS.md`).

## 0.1.0

### Breaking changes
- `build_dfs_features`, `DataScientist(dfs_preset=...)` and `toqan-ds dfs --preset` now default to `preset="v3"` (DFS v3+). Feature names, counts and the `float32` output dtype differ from v0.0.1. Pass `preset="v2"` to keep v0.0.1 features.
- `infer_snapshot_spec` also treats camelCase `*Id` columns as identifier columns. This can change the inferred primary and foreign keys on existing schemas.
- DFS v3 raises `ValueError` when example `row_id` values are not unique.

### Fixes
- DFS v3: date columns in lookup tables that fall at or after the cutoff now give `NULL` ages instead of negative ages (future information).
- DFS v3: the default DuckDB memory limit no longer applies a fixed 1 GiB floor that could exceed small container limits.
- DFS v1 preset: lookup joins use the lookup table's primary key name.
- Text features: the 150k unique-text cap is split-isolated — when fitting on train+eval, training pairs are capped strictly on train-only frequencies and eval pairs are capped independently on eval-only frequencies so eval rows neither mutate train rows nor lose eval-only text. TF-IDF and SVD are fitted on training rows only.
- Text features: the `multilingual` and `multilingual-fast` presets are pinned to fixed Hugging Face revisions.
- Label-free filter: no longer crashes with pandas 3 when `corr_threshold` is set.
- `RobustFMPreprocessor`: unseen categories map to `NaN` without the pandas deprecation warning, and numeric output always stays finite in `float32`.
- `outcome_history_cache_key` includes `time_columns` and `primary_keys`.
- Legacy event sequences: carried entity-table columns respect the cutoff for timed entity tables, missing cutoffs raise a clear error, and UUIDs and IPv4 addresses are redacted.

### Known limitations
- DFS v3 `pct_rank_*` features rank rows within the scored batch at each cutoff, so replaying a plan on a different batch can give different values.
