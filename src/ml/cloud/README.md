# Cloud Run multimodal feature extraction

High-throughput batch extraction of multimodal features (CLIP ViT-B/32 visual
embeddings + Whisper speech/audio dynamics) from the 12,718 short-form videos
in `gs://sm-optimizer-processed/videos/<platform>/<id>.mp4`, running as a
serverless Cloud Run job.

## Architecture

- **Streaming, no local disk:** each video is downloaded to ephemeral
  container storage, features are extracted, and the temporary file is deleted
  immediately.
- **Pre-baked weights:** CLIP ViT-B/32 and Whisper `tiny` + `base` weights are
  embedded in the image layer at build time, so containers never download
  model weights at runtime.
- **CPU-only:** the Google Cloud free-tier billing account does not permit
  non-TPU accelerators, so the job is sized CPU-only (2 vCPU / 8 GiB per task,
  8 parallel tasks). The single-threaded OpenMP fix (see below) is what makes
  XGBoost viable on macOS in development and stable in the container.
- **Idempotent and resumable:** records are written to parquet shards under
  `gs://sm-optimizer-processed/ml/features/shards/`. Re-running skips media
  ids already present, except in `--audio_only` upgrade mode, whose purpose is
  to re-transcribe every video with a stronger Whisper model.

## Parallel-task safety

Parallel Cloud Run tasks must never write the same shard filename (a race in
an early run silently lost shards). Shard names now embed the task index and a
local monotonic counter: `features_shard_<task_index>_<seq>.parquet`; only task
0 consolidates. This made re-runs fully deterministic.

## Key scripts

- `src/ml/cloud/main.py` — job entrypoint: `--audio_only` upgrade pass,
  `--whisper_model`, `--limit`, shard size and consolidation.
- `scripts/stream_extract_gcs_features.py` — local streaming equivalent,
  resumes past the highest existing shard sequence on GCS.
- `Dockerfile` — python:3.12-slim with ffmpeg, torch, transformers,
  openai-whisper; pre-bakes CLIP + Whisper `tiny`/`base`.

## Execution (example)

```bash
gcloud beta run jobs execute minions-feature-extraction \
  --region=asia-southeast2 --args="--audio_only,--whisper_model=base" \
  --tasks=8 --parallelism=8
```

## Why single-threaded OpenMP

XGBoost's native runtime segfaults on macOS ARM64 when its OpenMP pool is
initialised with multiple threads (during train, load and predict).
`OMP_NUM_THREADS=1` (plus OPENBLAS/MKL/XGBOOST) is set before the `xgboost`
import in `src/ml/models/ranking.py`; `nthread:1` in training params alone is
not sufficient. The whisper-base audio upgrade job uses the same discipline.
