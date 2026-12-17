# Deployment and operations

This guide covers the authenticated inference API, the batch extraction path,
and the retraining workflow. Replace every placeholder with values from your
own Google Cloud project; the repository contains no production URL or
service-account key.

## Configuration

Set these variables in your shell or CI environment. The API reads `.env`
locally through python-dotenv, while Cloud Run receives the values from a
mode-600 environment-variables file.

| Variable | Required | Notes |
|---|---|---|
| `PROJECT` / `GCP_PROJECT_ID` | deploy yes | Google Cloud project ID |
| `REGION` / `GCP_REGION` | deploy yes | Cloud Run and Artifact Registry region |
| `MINIONS_API_KEY` | API yes | At least 16 characters; generate with `secrets.token_urlsafe(32)` |
| `GCS_PROCESSED_BUCKET` | pipeline yes | Bucket containing videos and feature shards |
| `GCS_RAW_BUCKET` | ingestion yes | Bucket for raw source data |
| `MINIONS_ALLOWED_VIDEO_BUCKETS` | optional | Comma-separated allowlist; defaults to `GCS_PROCESSED_BUCKET` |
| `MINIONS_CORS_ORIGINS` | optional | Comma-separated exact origins; empty means no CORS headers |
| `MINIONS_MAX_REQUEST_BYTES` | optional | JSON body limit; default 1,000,000 |
| `MINIONS_MAX_VIDEO_BYTES` | optional | Per-video limit; default 524,288,000 |
| `MINIONS_VIDEO_ROOT` | optional | Enables local video paths only inside this directory |
| `VIDEO_GCS_PREFIX` | optional | Allowed object prefix; default `videos` |
| `DRIFT_BASELINE_PATH` | optional | Overrides the default drift-baseline file |

`MINIONS_HOST` defaults to `127.0.0.1` for local use. The serving container and
deployment script set it to `0.0.0.0`; do not expose a local run to an
untrusted network.

## API contract

| Endpoint | Auth | Description |
|---|---|---|
| `GET /`, `GET /health`, `GET /api/v1/health` | none | Minimal liveness response (`status`, `service`); does not load the model |
| `POST /api/v1/predict` | `X-API-Key` | Validate a post and run inference |
| `POST /api/v1/optimize` | `X-API-Key` | Compatibility alias for the prediction flow |
| `GET /api/v1/drift` | `X-API-Key` | PSI drift status over recorded predictions |

The prediction body accepts:

| Field | Type | Constraints |
|---|---|---|
| `caption` | string | Optional, at most 10,000 characters |
| `platform` | string | `FB`, `IG`, `TT`, or `YT`; long names are accepted |
| `duration_s` | number | Optional, greater than 0 and no more than 86,400 |
| `published_at` | string | Optional ISO-8601 date-time |
| `category_l0` / `category_l1` / `category_l2` | string | Optional, at most 128 characters each |
| `video_path` | string | Optional; a local path inside `MINIONS_VIDEO_ROOT`, or an allowed `gs://` object |

Requests must have `Content-Type: application/json` and a valid
`Content-Length`. Authentication is checked before the body is read. Error
responses are generic (`{"error": "..."}`) and unhandled internal exception
details are only written to server logs.

## Deploy the inference API

Prerequisites:

- authenticated `gcloud` CLI with permission to submit Cloud Builds and deploy
  Cloud Run services
- Artifact Registry repository in the target region (set `REPOSITORY`; default
  is `minions`)
- local `data/ml/models/minions_scoring_model.joblib` and
  `data/processed/posts_clean.parquet` artifacts

```bash
source .venv/bin/activate
export PROJECT="your-gcp-project"
export REGION="us-central1"
export GCS_PROCESSED_BUCKET="your-processed-bucket"
export MINIONS_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"

bash scripts/deploy_api.sh
```

Optional deployment overrides are documented at the top of
`scripts/deploy_api.sh` (`SERVICE`, `REPOSITORY`, `IMAGE`, `MEMORY`, `CPU`,
`MIN_INSTANCES`, `MAX_INSTANCES`). The script:

1. Stages only required source, requirements, model artifacts, processed-post
   fallback data, and the drift baseline.
2. Removes bytecode caches and refuses credential-like files in the context.
3. Writes the runtime environment to a mode-600 temporary file; values are not
   interpolated into a shell command.
4. Builds and pushes the image with Cloud Build, then deploys it to Cloud Run.
   The container runs as an unprivileged user and receives `MINIONS_HOST=0.0.0.0`.

After deployment, query the service URL printed by the script:

```bash
SERVICE_URL="$(gcloud run services describe minions-api \
  --region="${REGION}" --format='value(status.url)')"

curl -sS "${SERVICE_URL}/health"

curl -sS -X POST "${SERVICE_URL}/api/v1/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ${MINIONS_API_KEY}" \
  -d '{"caption":"Epic try! #rugby","platform":"FB","category_l0":"Live & Highlights","published_at":"2025-05-24T19:00:00Z"}'

curl -sS -o /dev/null -w '%{http_code}\n' -X POST "${SERVICE_URL}/api/v1/predict" \
  -H "Content-Type: application/json" -d '{"caption":"no key"}'
# Expected: 401
```

For production, inject `MINIONS_API_KEY` from Secret Manager rather than a
long-lived environment value where your platform permits it. Rotate the key by
deploying a new value and updating clients; never reuse a key after it has
appeared in logs, chat, screenshots, or Git history.

## Batch feature extraction

`src/ml/cloud/main.py` processes videos from `GCS_PROCESSED_BUCKET`, writes
feature shards under `ml/features/shards/`, and is idempotent for already
processed media IDs. Shard names embed the task index and a sequence number so
parallel tasks cannot overwrite each other; task 0 consolidates the output.

Build/deploy helpers:

- `src/ml/cloud/job_runner.sh` uses `GCP_PROJECT_ID`, `GCP_REGION`, and
  `GCS_PROCESSED_BUCKET`; optional `REPOSITORY`, `IMAGE_NAME`, and `JOB_NAME`.
- `src/ml/cloud/cloudbuild.yaml` uses the built-in `$PROJECT_ID` and
  substitutions `_REGION` and `_REPOSITORY`.
- To re-transcribe existing videos during a model upgrade, execute the job with
  `--audio_only` and a Whisper model argument as shown in
  `src/ml/cloud/README.md`.

## Retraining runbook

Install the full runtime stack and configure `.env` first:

```bash
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Use Application Default Credentials (`gcloud auth application-default login`)
or point `GOOGLE_APPLICATION_CREDENTIALS` at a local, git-ignored key.

```bash
# 0. Backfill real publish timestamps from GCS manifests (once per data refresh)
python scripts/backfill_published_at.py

# 1. Rebuild the feature matrix (Whisper-base audio + real text + categories)
python scripts/merge_audio_upgrade.py

# 2. Retrain pooled and platform models; regenerate metadata
OMP_NUM_THREADS=1 python scripts/retrain_real_features.py

# 3. Rebuild the drift baseline from the new train split
python scripts/build_drift_baseline.py

# 4. Verify
OMP_NUM_THREADS=1 python -m pytest -m "not integration"

# 5. Deploy a fresh image through scripts/deploy_api.sh
```

The old one-off `scripts/run_post_m8hnv.py` workflow now reads
`CLOUD_RUN_EXECUTION`, `GCP_REGION`, and optional `CLOUD_RUN_TASK_COUNT` from
the environment and prefers the active Python interpreter and ADC.

## Drift monitoring

`src/ml/feedback/drift.py` implements `PredictionDriftMonitor`. A compact PSI
baseline (bucket edges and expected proportions per feature) is built from the
training split by `scripts/build_drift_baseline.py`. Every successful
prediction records one observation. `GET /api/v1/drift` returns per-feature PSI,
a `retrain_recommended` flag, and the top drifted features. Regenerate the
baseline after every retrain.

The rolling window is currently process-local and in-memory. Multiple Cloud Run
instances therefore do not share one drift history; external persistence is a
roadmap item.

## Cost posture

- Batch extraction and serving use Cloud Run; CPU-only extraction avoids
  accelerator costs.
- `min-instances=0` keeps serving cold-start based. Set `MIN_INSTANCES=1` when
  latency matters and budget for an always-warm instance.
- Caption-only predictions avoid video download and transcription work. Video
  requests consume more CPU and require a Google Cloud service account with
  read access to the allowed bucket.

## Remaining operational work

- Persist drift-window state across instances.
- Replace the local prototype dashboard's illustrative metrics with real
  evaluation/API data or remove it from the production path.
- Lock the full runtime dependency stack and pin container images by digest.
- Add gateway-level rate limiting, audit logging, and per-client credentials
  before offering the API as a multi-tenant service.
