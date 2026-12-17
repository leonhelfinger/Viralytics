# Viralytics

[![CI](https://github.com/leonhelfinger/Viralytics/actions/workflows/ci.yml/badge.svg)](https://github.com/leonhelfinger/Viralytics/actions/workflows/ci.yml)

Viralytics is a decision-support system for short-form video teams. It estimates
how a proposed post is likely to rank against an account's historical posts,
explains the signals behind that estimate, and suggests concrete hook and
caption improvements before publication.

The project ingests a historical social-media dataset, extracts multimodal
features from videos and captions, trains platform-specific ranking models with
leakage-aware evaluation, and serves them through a small authenticated HTTP
API. It is a **prioritisation tool**, not a guarantee of virality.

> **Viralytics** is the public project name. Some compatibility identifiers,
> including the `MINIONS_*` environment variables and legacy
> `minions_*.joblib` model artifact names, are retained so existing deployments
> continue to work.

## Contents

- [Key features](#key-features)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Reference results](#reference-results)
- [Deployment](#deployment)
- [Development and quality checks](#development-and-quality-checks)
- [Roadmap](#roadmap)
- [Contributing and security](#contributing-and-security)
- [Known limitations](#known-limitations)
- [License](#license)

## Key features

- **Multimodal features** — CLIP visual embeddings and video dynamics, Whisper
  audio/transcript features, caption/text features, content categories, and
  temporal features from real publish timestamps.
- **Leakage-aware evaluation** — chronological train/validation/test splits and
  expanding-window walk-forward validation. Normalisation statistics are fitted
  on training rows only.
- **Platform-specific scoring** — pooled and Facebook/Instagram/TikTok/YouTube
  models, plus an optional listwise XGBoost ranker.
- **Protected inference API** — required API key, bounded requests, validated
  payloads, CORS allowlist, restricted video sources, and generic error
  responses that do not expose internals.
- **Drift monitoring** — population stability index (PSI) over a rolling window
  of predictions, served at `/api/v1/drift`.
- **Batch pipeline** — GCS-backed video ingestion, transcode, upload manifests,
  feature extraction, retraining, and Cloud Run deployment scripts.
- **Reproducible quality gate** — pinned minimal test dependencies, Ruff, pytest,
  and a read-only-token GitHub Actions workflow. Secret scanning, push
  protection, and Dependabot security alerts are enabled.

## Architecture

```text
raw post data -> clean/dedupe -> processed posts
                                  |
             +--------------------+--------------------+
             |                                         |
       video pipeline                         label engineering
  (download -> transcode -> GCS)        (engagement z-scores, train-only fit)
             |                                         |
             +----------> multimodal feature matrix <--+
                                  |
                      pooled + platform models
                                  |
               authenticated inference API + drift monitor
```

The main runtime components are:

1. **Data and feature pipeline** — `src/ingestion/`, `src/video/`, and
   `src/ml/features/`.
2. **Training and evaluation** — `src/ml/models/`, `src/ml/targets/`, and
   `src/ml/evaluation/`.
3. **Serving** — `src/ml/inference/` and `deploy/serving/`.
4. **Operations** — `scripts/` and `docs/DEPLOYMENT.md`.

## Repository layout

```text
src/
  ingestion/         Dataset cleaning, validation, summaries
  video/             Download, transcode, manifests, upload, dashboards
  ml/
    features/        Visual, audio, text, PCA, feature pipeline
    models/          Scoring, ranking, fusion, trainer, recommendations
    targets/         Target engineering and leakage-free normalisation
    evaluation/      Chronological backtests and walk-forward validation
    feedback/        Drift detection and performance tracking
    inference/       Predictor, hardened HTTP API, CLI
    cloud/           Cloud Run batch extraction
utils/               Typed environment configuration and GCS/ffmpeg helpers
scripts/             Operational and one-off data/retraining scripts
tests/               Unit tests and marked integration checks
docs/                Modelling, evaluation, deployment, and team guides
notebooks/           Sanitised exploratory analysis (not part of the pipeline)
deploy/serving/      Inference container definition
.github/             CI and dependency-update automation
```

## Installation

### Prerequisites

- Python **3.12**
- `ffmpeg` on `PATH` for video/audio processing
- For the full pipeline: Google Cloud credentials with access to your configured
  GCS buckets (Application Default Credentials preferred)
- Optional native dependency: `libgl1` for OpenCV on Debian/Ubuntu containers

### Set up locally

```bash
git clone https://github.com/leonhelfinger/Viralytics.git
cd Viralytics
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# Lint and unit-test environment (fast, pinned)
pip install -r requirements-dev.txt

# Full pipeline / integration environment (large: PyTorch, Whisper, OpenCV, ...)
pip install -r requirements.txt

cp .env.example .env
```

Edit `.env` with your own values. Do not commit it. For the API, generate a
long random key:

```bash
python -c 'import secrets; print(secrets.token_urlsafe(32))'
```

## Configuration

All configuration is read from environment variables through
[`utils/config.py`](utils/config.py); `.env` is loaded by `python-dotenv` and
shell/CI variables take precedence. Start from the documented
[`.env.example`](.env.example).

Important settings:

| Variable | Purpose |
|---|---|
| `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_ZONE` | Google Cloud project and location |
| `GCS_RAW_BUCKET`, `GCS_PROCESSED_BUCKET` | GCS buckets used by the pipeline |
| `GOOGLE_APPLICATION_CREDENTIALS` | Optional local service-account path; prefer ADC |
| `GEMINI_API_KEY` | Optional key for LLM-assisted recommendations |
| `MINIONS_API_KEY` | **Required** for the inference API |
| `MINIONS_CORS_ORIGINS` | Optional comma-separated browser-origin allowlist |
| `MINIONS_VIDEO_ROOT` | Enables local `video_path` input inside this directory |
| `MINIONS_ALLOWED_VIDEO_BUCKETS` | Buckets allowed for `gs://` video input |

The API fails closed: it will not start without `MINIONS_API_KEY`. By default
it binds to `127.0.0.1`, disables local video paths, and sends no CORS headers.
Container deployments explicitly bind to `0.0.0.0`.

## Usage

### Run the test suite

```bash
python -m pytest -m "not integration"
```

Integration tests require the full dependencies and optional private data/model
artifacts:

```bash
pip install -r requirements.txt
python -m pytest -m integration
```

### Start the HTTP API

```bash
export MINIONS_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m src.ml.inference.api
```

In another terminal:

```bash
curl -sS http://127.0.0.1:8600/health

curl -sS -X POST http://127.0.0.1:8600/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $MINIONS_API_KEY" \
  -d '{
    "caption": "Epic try! #rugby",
    "platform": "FB",
    "category_l0": "Live & Highlights",
    "published_at": "2025-05-24T19:00:00Z"
  }'
```

The response contains a predicted engagement z-score, a 0–100 percentile, a
top-performer probability, interpretable signals, and hook/caption
recommendations. Models are loaded from `data/ml/models/`. If those private
artifacts are absent, the predictor falls back to a small synthetic smoke-test
model; its scores are **not meaningful** and must not be used for decisions.

To score a video, use an allowed `gs://` object. Local file input is disabled
unless you explicitly set `MINIONS_VIDEO_ROOT`:

```bash
export GCS_PROCESSED_BUCKET="your-processed-bucket"
export GCP_PROJECT_ID="your-project-id"
export MINIONS_VIDEO_ROOT="data/videos"   # local development only

# The default allowed bucket is GCS_PROCESSED_BUCKET; objects must live under
# VIDEO_GCS_PREFIX (default: videos).
curl -sS -X POST http://127.0.0.1:8600/api/v1/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $MINIONS_API_KEY" \
  -d '{
    "caption": "Epic try!",
    "platform": "IG",
    "video_path": "gs://your-processed-bucket/videos/instagram/<media-id>.mp4"
  }'
```

`GET /health` is public and intentionally minimal. `/api/v1/predict`,
`/api/v1/optimize`, and `/api/v1/drift` require `X-API-Key`; a missing or
incorrect key returns `401`.

### Command-line scoring

```bash
python -m src.ml.inference.cli \
  --caption "Epic try! #rugby" \
  --platform FB \
  --duration 24 \
  --json
```

### Video ingestion and retraining

Configure `.env` first, then follow the full runbook in
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). Typical stages are:

```bash
python scripts/backfill_published_at.py
python scripts/merge_audio_upgrade.py
OMP_NUM_THREADS=1 python scripts/retrain_real_features.py
python scripts/build_drift_baseline.py
```

## How it works

### Feature families

Each post is mapped to a deterministic feature vector through the canonical
`MultimodalFeatureExtractor.to_flat_feature_vector` function, so training and
inference share one vocabulary.

| Family | Examples |
|---|---|
| Visual embeddings | CLIP ViT-B/32 mean, max, and hook vectors |
| Visual dynamics | Hook motion, scene cuts, brightness, contrast, duration |
| Audio and speech | Whisper transcript, WPM, speech fraction, energy dynamics |
| Text | Hashed embedding, hashtag/mention/URL counts, sentiment, readability |
| Temporal | Cyclic hour/day-of-week encoding; explicit missing-time flag |
| Content metadata | Category one-hot features and publish-time availability |

Outcome columns such as views, watch hours, and engagement are excluded from
the feature matrix. Missing publish times are encoded explicitly rather than
filled with midnight.

### Evaluation

- Labels are engagement rate, log-transformed and z-scored within platform and
  page.
- Normalisation statistics and percentiles are fitted on the training split only.
- Evaluation uses chronological splits and expanding-window walk-forward folds.
- Metrics include Spearman rank correlation, NDCG@K, MAE, R², and baseline
  deltas. Degenerate folds are reported with a reason rather than hidden.

See [`docs/MODELING.md`](docs/MODELING.md),
[`docs/BENCHMARK.md`](docs/BENCHMARK.md), and
[`docs/WALK_FORWARD.md`](docs/WALK_FORWARD.md) for methodology and assumptions.

## Reference results

These figures come from a reference evaluation on a **private, organisation-
owned dataset** (13,142 historical posts). The dataset and model artifacts are
not included in this repository, so the numbers are not reproducible from a
fresh clone.

| Evaluation | Spearman | Notes |
|---|---:|---|
| Pooled chronological holdout | 0.447 | R² ≈ 0.176; test n = 1,164 |
| Walk-forward pooled | 0.312 | Out-of-time validation |
| Facebook | 0.522 | Platform model |
| Instagram | 0.374 | Platform model |
| YouTube | 0.538 | Platform model |
| TikTok | 0.161 | Small test set (n = 127); high variance |

## Deployment

The serving image and Cloud Run deployment are covered in
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). In short:

```bash
export PROJECT="your-gcp-project"
export REGION="us-central1"
export MINIONS_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
bash scripts/deploy_api.sh
```

The deployment script stages a minimal build context, refuses credential-like
files, passes the API key through a mode-600 environment file rather than a
shell `eval`, and runs the container as a non-root user. Never copy service
account keys into an image.

## Development and quality checks

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format --check src utils tests scripts
python -m pytest -m "not integration"
```

The GitHub Actions workflow runs the same checks on every pull request and push
to `main`, with read-only repository permissions. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) for expectations and review guidance.

## Roadmap

- Wire the local operations dashboard to real API/evaluation data and remove
  hard-coded prototype metrics.
- Persist drift-window state across Cloud Run instances.
- Publish a versioned dataset/model card and reproducible evaluation bundle
  where data licences permit.
- Add an OpenAPI description and generated client examples.
- Add per-user authentication and rate limiting for multi-tenant deployments.
- Lock the full ML dependency stack and pin container images by digest.

## Contributing and security

Contributions are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before
opening a pull request. For security issues, **do not open a public issue**;
follow [`SECURITY.md`](SECURITY.md) instead.

Never commit credentials, notebook outputs, private datasets, or trained model
artifacts. Clear notebook outputs and run a secret scan before every push.

## Known limitations

- The model explains only part of engagement variance (R² ≈ 0.17 in the
  reference split). Content, timing, distribution, and audience effects remain.
- Publish-time coverage in the reference dataset is about 42%; missing values
  are explicit but still limit temporal signal.
- The TikTok holdout is small and its metrics are noisy.
- The reference dataset and trained artifacts are private; a fresh clone can
  exercise the pipeline and synthetic smoke-test path but not reproduce the
  published metrics.
- The operations dashboard is a local, unauthenticated prototype and is not a
  production surface.
- The API uses one shared static key and has no built-in per-client rate
  limiting. Use infrastructure controls if it becomes a multi-tenant service.

## License

Released under the [MIT License](LICENSE).
