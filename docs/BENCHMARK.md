# Full-scale benchmark (real features, honest numbers)

Generated 2026-08-30 after the whisper-base audio upgrade (job `m8hnv`), the
feature-matrix rebuild with real text features, the `published_at` backfill,
content-category features and the leakage-free normalisation.

## Feature coverage (final matrix, 13,142 x 1,751)

| Feature family | Coverage | Source |
|---|---|---|
| CLIP visual (1,536 dims: mean + max + hook) | 12,597 rows (95.9%) | GCS batch extraction |
| Whisper audio (11 scalars) | 12,718 rows (96.8%) | whisper-base (job `m8hnv`), 100% media-id match |
| Text scalars (char, hashtags, sentiment, ...) | 13,142 rows (100%) | post captions |
| Content categories (l0/l1/l2 one-hots) | 13,142 rows (100%) | `category_l0/l1/l2` (7 + 26 + 75 values) |
| Temporal (hour, day-of-week, weekend) | 5,485 rows (41.7%) | `published_at` backfilled from GCS manifests |
| `has_published_at` flag | 5,485 rows = 1 | explicit "unknown time" encoding |

The constant-zero `post_age_days` column was removed.

## Pooled benchmark (chronological 80/10/10, test n = 1,164, leakage-free)

| Configuration | Spearman rho | NDCG@3 | MAE | R2 |
|---|---|---|---|---|
| (1) Text-only (HistGB) | 0.1781 | 0.1243 | 0.8268 | 0.0354 |
| (2) Text + CLIP raw 1,536d (HistGB) | 0.4440 | 0.1209 | 0.7643 | 0.1736 |
| (3) Text + CLIP-PCA(48) + Audio (HistGB) | **0.4473** | 0.1368 | **0.7627** | **0.1759** |
| (4) Text + CLIP-PCA + Audio + XGBRanker | 0.2649 | 0.1826 | 1.1370 | -0.6761 |

Category effect: the text-only baseline rose from 0.148 to 0.178 (+0.030),
which matters for caption-only pre-publishing queries. The pooled model was
neutral-positive (0.446 to 0.447).

## Platform benchmark (best configuration = (3) CLIP-PCA + Audio)

| Platform | Test n | Spearman rho | NDCG@3 | MAE |
|---|---|---|---|---|
| Facebook | 342 | **0.5222** | 0.3738 | 0.6134 |
| Instagram | 579 | **0.3739** | 0.5389 | 0.8070 |
| TikTok | 127 | 0.1605 | 0.4949 | 0.8590 |
| YouTube | 116 | 0.5384 | 0.3032 | 0.8763 |

## Honest notes

- The NDCG@3 drop from the older (leaky) report (0.31 to ~0.15) is the
  lookahead being removed: percentiles of test labels were previously computed
  with full-dataset knowledge. Spearman, the primary ranking metric, rose.
- TikTok / Facebook / YouTube deltas between minor feature versions sit inside
  small-sample noise (n = 127 / 342 / 116); the pooled and walk-forward numbers
  on large samples are the reliable measures.
- R2 about 0.17 means roughly 17% of engagement variance is explainable; the
  rest is timing, feed algorithm and noise. This is a prioritisation tool, not
  an exact forecaster.
- The historical "0.244 / 0.395" numbers were artifacts of fabricated labels
  and zero-padded CLIP columns. All current numbers are produced by scripts
  from real artifacts.

See [WALK_FORWARD.md](WALK_FORWARD.md) for the out-of-time validation.
