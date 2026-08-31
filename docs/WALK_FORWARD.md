# Walk-forward validation (out-of-time, honest)

Generated 2026-08-30 from the final feature matrix (whisper-base audio, real text, categories, temporal) with leakage-free per-fold normalisation. Expanding window: each fold trains only on years before its test year.

## Pooled walk-forward metrics (valid folds only)

- Spearman rho: **0.3118**
- NDCG@3: 0.0003
- MAE: 0.7301
- RMSE: 0.9830
- R2: 0.0767
- Total test samples: 10,396
- Valid folds: 3 of 6

## Per-fold results

| Fold | Train years | Test year | Train n | Test n | Spearman rho | R2 | Delta R2 vs baseline |
|---|---|---|---|---|---|---|---|
| 1 | 2020 | 2021 | 0 | 0 | excluded (Insufficient sample size (train: 0, test: 0)) | - | - |
| 2 | 2020, 2021 | 2022 | 0 | 0 | excluded (Insufficient sample size (train: 0, test: 0)) | - | - |
| 3 | 2020, 2021, 2022 | 2023 | 0 | 1,239 | excluded (Insufficient sample size (train: 0, test: 1239)) | - | - |
| 4 | 2020, 2021, 2022, 2023 | 2024 | 1,239 | 4,449 | 0.2964 | 0.0376 | +0.0377 |
| 5 | 2020, 2021, 2022, 2023, 2024 | 2025 | 5,688 | 5,291 | 0.3403 | 0.0894 | +0.0983 |
| 6 | 2020, 2021, 2022, 2023, 2024, 2025 | 2026 | 10,979 | 656 | 0.4163 | 0.1506 | +0.1647 |

## Reading this table

- Each fold is a freshly trained model evaluated on a year it has never seen (strictly future data).
- The improving trend (2024: 0.296, 2025: 0.340, 2026: 0.416) reflects the growing training set; by 2026 the model trains on ~11,000 rows.
- Folds 1-3 are degenerate because 2020-2022 have no real engagement labels (they are reported, not hidden).
- Delta R2 vs the mean-predictor baseline is the honest measure of lift: positive in every valid fold.