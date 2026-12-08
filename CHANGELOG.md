# Changelog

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
