# Deployment and operations

## Live service

| Item | Value |
|---|---|
| Service | `minions-api` (Cloud Run, asia-southeast2) |
| URL | https://minions-api-j3vyuza2cq-et.a.run.app |
| Auth | `X-API-Key` header; key file `deploy/api_key.txt` (git-ignored) |

### Endpoints

| Endpoint | Auth | Description |
|---|---|---|
| `GET /health` | none | Liveness + `model_ready` + `auth_required` |
| `POST /api/v1/predict` | required | Score a post: `{caption, platform, duration_s?, published_at?, category_l0?, category_l1?, category_l2?, video_path?}` — `video_path` is a local path or a `gs://` URI |
| `GET /api/v1/drift` | required | PSI-based feature-drift status over a rolling window of predictions |

Example:

```bash
KEY=$(cat deploy/api_key.txt)
curl -X POST https://minions-api-j3vyuza2cq-et.a.run.app/api/v1/predict \
  -H "Content-Type: application/json" -H "X-API-Key: $KEY" \
  -d '{"caption":"Epic try! #rugby","platform":"FB","category_l0":"Live & Highlights","published_at":"2025-05-24T19:00:00Z"}'
```

## Architecture

Two Cloud Run components:

1. **Batch extraction job** (`src/ml/cloud/main.py`) — processes the 12,718
   videos in GCS, extracts CLIP ViT-B/32 + Whisper features into parquet
   shards. Idempotent (skips already-processed media ids except in
   `--audio_only` upgrade mode), task-parallel with race-free shard naming
   (`features_shard_<task>_<seq>.parquet`), task 0 consolidates.
2. **Inference API service** — the serving image (`deploy/serving/Dockerfile`)
   ships `src/`, `utils/`, the production models, `posts_clean.parquet`
   (fallback) and the drift baseline. CLIP and Whisper weights are baked into
   the image at build time. No service-account key is copied into the image;
   `gs://` reads use the Cloud Run identity.

## Runbook (retrain and redeploy)

```bash
source .venv/bin/activate
export GOOGLE_APPLICATION_CREDENTIALS=config/le-wagon-2303-service-account.json

# 0. Backfill real publish timestamps from GCS manifests (once per data refresh)
python scripts/backfill_published_at.py

# 1. Rebuild the feature matrix (whisper-base audio + real text + categories + timing)
python scripts/merge_audio_upgrade.py

# 2. Retrain pooled + platform models; regenerate metadata
OMP_NUM_THREADS=1 python scripts/retrain_real_features.py

# 3. Rebuild the drift baseline from the new train split
python scripts/build_drift_baseline.py

# 4. Verify
OMP_NUM_THREADS=1 python -m pytest tests/ -q

# 5. Deploy (builds a fresh serving image and rolls out)
export CLOUDSDK_CONFIG=$PWD/.gcloud-config
MINIONS_API_KEY=$(cat deploy/api_key.txt) bash scripts/deploy_api.sh
```

## Drift monitoring

`src/ml/feedback/drift.py` implements a `PredictionDriftMonitor`: a compact PSI
baseline (bucket edges + expected proportions per feature) is built from the
training split (`scripts/build_drift_baseline.py`) and shipped with the image.
Every prediction feeds a rolling window; `GET /api/v1/drift` reports per-feature
PSI, a `retrain_recommended` flag and the top drifted features. Regenerate the
baseline after every retrain.

## Security notes

- The API key is set as a Cloud Run env var and sent by clients as
  `X-API-Key`. The service is publicly reachable; without the key every
  POST and the drift endpoint return 401.
- The service-account JSON key never enters the serving image (verified by the
  staged build context check in `scripts/deploy_api.sh`).
- `deploy/api_key.txt`, `.gcloud-config/` and all `data/` artifacts are
  git-ignored.

## Cost posture

- The extraction job and the serving service run in the Cloud Run free tier
  (180k vCPU-seconds / month); the one-off image build costs about $1-2.
- `min-instances=0` keeps the service cold-start based; set `MIN_INSTANCES=1`
  in `deploy_api.sh` if latency is critical (keeps one instance warm at the
  cost of continuous billing within the free tier).

## Remaining work

- `src/video/web_dashboard.py` still renders hard-coded metrics; it should
  call `/api/v1/predict` before it is considered production.
- Cross-instance persistence of the drift window (currently in-memory,
  per-instance).
