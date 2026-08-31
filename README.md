# MinionsOS — Multimodal Short-Form Content Optimisation

MinionsOS predicts the engagement of short-form social video **before it is
published** and gives content teams actionable pre-publishing recommendations.
It ingests a historical social-media funnel dataset, extracts multimodal
features from the actual videos (visual, audio, text, timing, content
category), trains platform-specific engagement models with leakage-free
evaluation, and serves the result through a production REST API on Google
Cloud Run.

The system is built for the All Blacks short-form content operation
(Facebook, Instagram, TikTok, YouTube) and is designed so that every reported
number is auditable: all metrics are produced by scripts that read real
artifacts, with no fabricated labels and no hidden lookahead.

---

## Table of Contents

- [Why this exists](#why-this-exists)
- [Repository layout](#repository-layout)
- [Pipeline overview](#pipeline-overview)
- [Feature engineering](#feature-engineering)
- [Targets and honest evaluation](#targets-and-honest-evaluation)
- [Models](#models)
- [Results](#results)
- [Deployment](#deployment)
- [Quickstart](#quickstart)
- [Known limitations](#known-limitations)

---

## Why this exists

Publishing short-form content is a lottery unless teams can rank candidate
videos before posting. MinionsOS turns the historical performance of 13,142
published posts into a model that answers the practical question:

> "Given the video, the caption, the platform, the planned publish time and the
> content category — where will this post rank in engagement?"

The answer is a percentile score plus interpretable signals (speech rate,
hook motion, transcript, hashtags, sentiment) and concrete hook/caption
recommendations. It is a **decision-support and prioritisation tool**, not a
guarantee of viral success: with ~17% of engagement variance explained, the
remaining variance is timing, feed algorithm and audience noise.

## Repository layout

```
src/
  ml/
    cloud/            Cloud Run batch feature extraction (CLIP + Whisper)
    features/         Feature extractors: visual, audio, text/meta, PCA, pipeline
    models/           HistGB scoring model, XGBoost ranking model, trainer
    inference/        Predictor + REST API server
    targets/          Label engineering + leakage-free normalisation
    evaluation/       Chronological backtest + walk-forward validation
    feedback/         Drift detection (PSI) + performance tracking
  video/              Scraper/upload pipeline (yt-dlp, transcoding, GCS manifests)
utils/                Shared config, GCS helpers
scripts/              One-shot production scripts (retrain, merge, backfill, deploy)
tests/                Pytest suite (78 tests)
docs/                 Model, benchmark, deployment and operations documentation
deploy/serving/       Cloud Run serving image
```

## Pipeline overview

```
raw funnel CSV  ->  clean/dedupe  ->  posts_clean.parquet (13,142 rows)
                                        │
              ┌─────────────────────────┼──────────────────────────┐
              ▼                         ▼                          ▼
      video pipeline              cloud extraction           label engineering
      (yt-dlp -> 480p -> GCS,       (CLIP ViT-B/32 +            (engagement rate,
      manifests with real         Whisper base, 12,718        z-score per platform
      published_at)               videos, idempotent          and page, leak-free)
              │                         │                          │
              └──────────┬──────────────┴────────────┬─────────────┘
                         ▼                           ▼
              feature matrix (13,142 × 1,751)   production models
              (merge_audio_upgrade.py)          (pooled + 4 platform)
                         │
                         ▼
              REST API on Cloud Run  (score + recommendations + drift monitor)
```

## Feature engineering

Every post is represented by a fixed, deterministic feature vector produced by
a single canonical function (`MultimodalFeatureExtractor.to_flat_feature_vector`),
so training and inference always agree on the vocabulary.

| Family | Features | Source |
|---|---|---|
| Visual embeddings | CLIP ViT-B/32 mean, max and hook vectors (3 x 512 dims) | video frames |
| Visual dynamics | hook motion score, scene-cut count, brightness, contrast, sampled frames, duration | video frames |
| Audio + speech | whisper-base: wpm, speech fraction, transcript word count, has-speech-hook, RMS energy, dynamics in dB | audio track |
| Text | 64-dim hashed embedding + char/word/hashtag/mention/URL counts, sentiment, readability (Gunning-Fog), CTA flag, uppercase ratio | caption |
| Temporal | cyclical hour / day-of-week encoding, weekend flag | `published_at` (backfilled from upload manifests, 42% coverage) |
| Content metadata | one-hot `category_l0/l1/l2` (108 values) + `has_published_at` flag | campaign taxonomy |

Design decisions worth knowing:

- **`published_at` is real.** The vendor CSV has no timestamp; the upload
  pipeline recorded the platform's actual publish timestamp (via yt-dlp) in
  GCS manifests, and `scripts/backfill_published_at.py` matches those back onto
  the dataset (41.7% of rows, with full 24h-of-day spread).
- **Unknown values are encoded explicitly.** A missing publish time is
  `has_published_at=0` and a fixed neutral cyclical encoding, so tree models can
  learn to treat "unknown" differently from "00:00".
- **No target leakage in features.** Engagement, views, watch-hours and all
  derived outcome columns are strictly excluded from the feature matrix.

## Targets and honest evaluation

- **Labels** are the engagement rate (total engagement / views), log-transformed
  and z-scored **within platform and page**. Rows without real engagement data
  (2020-2022) are unlabelled (NaN), never fabricated as zero.
- **Leakage-free normalisation:** z-scores and percentiles are fitted on the
  training split only and applied to validation/test. This removed a real
  lookahead that inflated earlier metrics.
- **Chronological splits** (80/10/10 by year) and an **expanding-window
  walk-forward** (each fold trains only on the past) keep evaluation out of
  time.
- **Degenerate folds are reported, not hidden.** Folds without enough labelled
  data are marked `degenerate` with a reason in the report.
- Metrics: Spearman rank correlation (primary), NDCG@K, MAE, R², and deltas
  against a mean-predictor baseline.

## Models

| Model | Type | Purpose |
|---|---|---|
| Pooled scoring (config 3) | HistGradientBoosting regressor | 260 features: text + categories + visual/audio scalars + 48 PCA components of CLIP |
| Platform scoring (FB/IG/TT/YT) | HistGradientBoosting regressor | one model per platform, same feature set |
| Ranking (config 4) | XGBoost LambdaMART | listwise ranking with quarterly cohorts; used where it beats regression |

The XGBoost ranker persists its native booster in a sidecar file (`.joblib.ubj`)
instead of the pickle, so artifacts load reliably across environments. All
training uses a deterministic seed and single-threaded OpenMP to avoid the
macOS ARM64 XGBoost segfault.

## Results

- Pooled (chronological 80/10/10, test n=1,164): **Spearman 0.447**, R² 0.176.
- Platform models: FB **0.522**, IG **0.374**, YT **0.538**, TT 0.161 (n=127, small sample).
- Walk-forward (out-of-time): pooled 0.312; on 2026 data 0.416 with +0.16 R²
  over the baseline predictor.

Full tables: [docs/BENCHMARK.md](docs/BENCHMARK.md) and [docs/WALK_FORWARD.md](docs/WALK_FORWARD.md).

## Deployment

Two Cloud Run components:

1. **Batch extraction job** — downloads the 12,718 videos from GCS, extracts
   CLIP + Whisper features into parquet shards (idempotent, race-free shard
   naming, task-parallel).
2. **Inference API service** — loads the production models and exposes
   `/health`, `/api/v1/predict` and `/api/v1/drift` (PSI-based feature-drift
   monitor on a rolling window of predictions). Authentication is enforced with
   an `X-API-Key` header.

Operational details, the runbook and the live service URL are in
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). The serving image contains no
service-account key; GCS reads use the Cloud Run identity.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Local predictor smoke test
OMP_NUM_THREADS=1 python - <<'PY'
from src.ml.inference.predictor import MinionsOSPredictor
p = MinionsOSPredictor()
print(p.predict_video(caption="Epic try! #rugby", platform="FB",
                      category_l0="Live & Highlights"))
PY

# Full test suite
OMP_NUM_THREADS=1 python -m pytest tests/ -q

# Regenerate the feature matrix and retrain (requires GCS access + .env)
GOOGLE_APPLICATION_CREDENTIALS=config/le-wagon-2303-service-account.json \
    python scripts/merge_audio_upgrade.py
OMP_NUM_THREADS=1 python scripts/retrain_real_features.py
```

## Known limitations

- **R² ≈ 0.17:** most engagement variance is not explainable from content
  alone; the model is a prioritisation tool, not an exact forecaster.
- **`published_at` coverage is 42%** — the remaining rows have an explicit
  "unknown time" encoding.
- **TikTok has only 127 test posts**, so its platform metrics are noisy.
- The Streamlit dashboard (`src/video/web_dashboard.py`) still renders
  hard-coded metrics; wiring it to `/api/v1/predict` is pending.
