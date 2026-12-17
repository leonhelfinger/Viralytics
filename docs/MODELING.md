# Modeling guide

This document explains, in detail, why Viralytics is built the way it is: the
data, the label engineering, every feature family, the models, the evaluation
protocol and the engineering decisions that keep the numbers honest.

## 1. Problem framing

Short-form social engagement is dominated by unobserved factors (feed
algorithm, audience state, publish timing, luck). No model can predict exact
view counts. What a model *can* do reliably is **rank**: given ten candidate
videos, which three will perform best? That ranking is the product.

Viralytics therefore predicts a **relative engagement z-score** (how a post
performs against the account's own baseline) and converts it to a percentile.
The Spearman rank correlation is the primary success metric, not R².

## 2. Data

- **Source:** vendor funnel CSV (All Blacks short-form posts, 2020-2026).
- **Clean set:** `data/processed/posts_clean.parquet`, 13,142 rows, platforms
  FB/IG/TT/YT, columns `campaign, year, page, platform, media_type,
  category_l0/l1/l2, url, content, cost_nzd, views, hours, engagement`.
- **Labelled rows:** 11,635. Rows from 2020-2022 have no real engagement data
  and are **unlabelled**, not zero-filled. Fabricating zeros for them produced
  constant targets and silently inflated every metric — that bug is why the
  dataset now keeps `is_labeled` and NaN targets.
- **Publish time:** the vendor data has no timestamp. The video upload
  pipeline recorded the platforms' real publish timestamps (via yt-dlp) in GCS
  manifests; `scripts/backfill_published_at.py` matches them back by URL
  (41.7% coverage, full 24h spread).

## 3. Labels and leakage-free normalisation

1. `engagement_rate = engagement / views` (only for labelled rows).
2. `target_er_log = log10(er * 100 + 1)`.
3. `target_er_zscore` — z-score of the log engagement rate **grouped by
   (platform, page)** with Bayesian shrinkage toward the platform mean.

The critical design point: **the z-score statistics are fitted on the training
split only** and applied to validation/test (`fit_target_normalization` /
`apply_target_normalization` in `src/ml/targets/normalization.py`). The
previous implementation computed z-scores and percentiles over the full
dataset before the chronological split, which embedded future information into
every label. Removing that lookahead changed 2,327 of 2,327 test labels (up to
0.82 z-score units). The percentile targets and the per-platform mean views
used for virality scoring are fitted the same way.

## 4. Feature families

The canonical producer is `MultimodalFeatureExtractor.to_flat_feature_vector`
in `src/ml/features/pipeline.py`. Training (matrix build) and online inference
(predictor) call the same function, so the vocabulary is identical by
construction; any unknown column at inference is dropped by the model's
reindex with a zero fill.

### 4.1 Visual — CLIP ViT-B/32 (`src/ml/features/visual.py`)

- Three 512-dim embeddings per video: mean and max pooling of body frames, and
  the mean of the first ~3 s "hook" frames.
- Dynamics scalars: hook motion (mean L2 distance between consecutive hook
  embeddings), hook visual intensity, scene-cut count (embedding distance
  threshold), average brightness/contrast, sampled frame count, duration.
- A histogram fallback (128-dim) exists for videos where CLIP cannot load; a
  failed CLIP load returns an empty `(0, dim)` array so the fallback is
  detected correctly (a zero vector of the full shape would have been
  indistinguishable from a real embedding).
- Coverage: 12,597 of 13,142 rows carry real CLIP signal (95.9%).

### 4.2 Audio + speech — Whisper (`src/ml/features/audio.py`)

- Model: Whisper `base` (config `WHISPER_MODEL_NAME`), run deterministically
  (temperature 0, fp16 off).
- Features: words-per-minute, speech fraction, transcript word count,
  has-speech-hook, has-transcript, RMS energy mean/std, hook energy,
  audio dynamics in dB, audio duration.
- The 1.5 s hard-coded hook window was replaced by `HOOK_DURATION_SEC = 3.0`.
- The audio upgrade (whisper `tiny` to `base`) re-transcribed all 12,718
  videos as a separate Cloud Run job (`--audio_only`), leaving CLIP untouched.

### 4.3 Text — `src/ml/features/text_meta.py`

- A deterministic 64-dim hashed embedding (MD5-based word and char-trigram
  projections, L2-normalised) — no external model, stable across processes.
- Linguistic scalars: char/word/sentence/hashtag/mention/URL/emoji counts,
  question/exclamation counts, CTA flag, uppercase ratio, Gunning-Fog
  readability, rule-based sentiment.
- The historical bug fixed here: the extractor emitted `text_char_len`,
  `platform_TT` (legacy names) while the flat vector read `char_count`,
  `platform_tt` (canonical names) — every platform one-hot and 17 scalar
  columns were permanently zero in every trained model. The module now emits
  both families.

### 4.4 Temporal (`published_at`)

- Cyclical encodings: `hour_sin/hour_cos`, `day_of_week_sin/cos`, `is_weekend`.
- Rows without a timestamp keep the neutral encoding (`hour_sin=0,
  hour_cos=1, has_published_at=0`) so the model can distinguish "unknown time"
  from "00:00".

### 4.5 Content metadata

- One-hot encodings of `category_l0` (7), `category_l1` (26) and
  `category_l2` (75) plus the `has_published_at` flag — 108 additional
  features. These are known at planning time, so they are usable at inference.
- `page` is deliberately NOT a feature: the target z-score is already
  normalised per page, so the account effect is removed from the label and a
  page one-hot would add little beyond second-order interactions.

### 4.6 Dimensionality reduction

`CLIPPCATransformer` (`src/ml/features/pca.py`) reduces the 1,536 CLIP
dimensions to 48 components, fitted strictly on the pooled training split.
The `transform()` path is guarded: PCA is applied at inference only when the
loaded model actually expects `clip_pca_*` columns.

## 5. Models (`src/ml/models/`)

| Model | Implementation | Notes |
|---|---|---|
| Scoring (config 3, production) | `EngagementScoringModel` — sklearn HistGradientBoostingRegressor | 260 features (text + categories + visual/audio scalars + 48 CLIP-PCA). Trained per platform and pooled. |
| Text-only (config 1) | HistGB on text + categories only | The honest caption-only baseline. |
| Raw-CLIP (config 2) | HistGB with all 1,536 CLIP dims | Used to prove PCA does not lose signal. |
| Ranking (config 4) | `EngagementRankingModel` — XGBoost LambdaMART (`rank:ndcg`), quarterly platform cohorts | Wins for TikTok's small test set. |

Engineering details that matter in production:

- **Crash-safe XGBoost persistence:** the native booster is not pickled; it is
  saved with `booster.save_model` to a `.joblib.ubj` sidecar and reattached by
  `load()`. Pickling the booster produced broken artifacts (segfaults, corrupt
  bytearrays).
- **macOS ARM64 segfault:** XGBoost's OpenMP pool crashes on train/load on
  Apple Silicon. `OMP_NUM_THREADS=1` (plus OPENBLAS/MKL/XGBOOST) is set before
  the `xgboost` import in `ranking.py`; `nthread:1` alone was insufficient.
- **Deterministic training:** seeded HistGB and `np.random.default_rng` for
  permutation importances; `early_stopping` is temporarily disabled on tiny
  fits and restored afterwards.
- **Single-class safety:** if a fit's targets are single-class, the classifier
  is skipped and `predict_top_performer_prob` falls back to the percentile
  heuristic (backwards-compatible via `getattr`).

## 6. Evaluation protocol

1. **Chronological 80/10/10 split** by year (`chronological_split_3way`);
   splits with fewer than 6 rows raise instead of leaking.
2. **Walk-forward:** expanding window, each fold trains only on years before
   the test year, per-fold normalisation fitted on that fold's train
   (`run_walk_forward_validation`).
3. **Metrics:** Spearman ρ (primary), NDCG@K, MAE, RMSE, R², plus deltas vs a
   mean-predictor baseline. Degenerate folds are reported with a reason.
4. **Reproducibility:** `scripts/retrain_real_features.py` reproduces the
   reported numbers; every report is generated from the on-disk artifacts.

## 7. Known limitations (read before trusting a number)

- **R² ≈ 0.17** — 83% of engagement variance is timing/algorithm/audience
  noise. Use the model for ranking, not for exact forecasts.
- **`published_at` 42% coverage** — a large share of rows has no time signal.
- **TikTok test set n=127** — its platform metrics are statistically noisy.
- **NDCG@3 fell from 0.31 to ~0.15** after the leakage fix — that drop is the
  lookahead being removed, not a model regression (Spearman rose).
