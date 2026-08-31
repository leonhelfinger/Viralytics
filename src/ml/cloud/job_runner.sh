#!/usr/bin/env bash
# ==============================================================================
# MinionsOS: Build, Deploy & Execute Cloud Run GPU Feature Extraction Job
# ==============================================================================
set -euo pipefail

# Read environment variables from .env if present
if [[ -f ".env" ]]; then
  # shellcheck disable=SC2046
  export $(grep -v '^#' .env | xargs -0 2>/dev/null || true)
fi

GCP_PROJECT_ID="${GCP_PROJECT_ID:-le-wagon-2303}"
GCP_REGION="${GCP_REGION:-asia-southeast2}"
IMAGE_NAME="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/sm-optimizer-repo/feature-extractor:latest"
JOB_NAME="minions-feature-extraction"
BUCKET_NAME="${GCS_PROCESSED_BUCKET:-sm-optimizer-processed}"

echo "=============================================================================="
echo "MinionsOS — Cloud Run Multimodal Feature Extraction Job Orchestration"
echo "=============================================================================="
echo "Project:      ${GCP_PROJECT_ID}"
echo "Region:       ${GCP_REGION}"
echo "Artifact:     ${IMAGE_NAME}"
echo "GCS Bucket:   gs://${BUCKET_NAME}"
echo "=============================================================================="

# 1. Build and push container to Google Artifact Registry
echo "[1/3] Building container image via Google Cloud Build..."
gcloud builds submit \
  --project="${GCP_PROJECT_ID}" \
  --tag="${IMAGE_NAME}" \
  --file="src/ml/cloud/Dockerfile" \
  .

# 2. Deploy Cloud Run Job
echo "[2/3] Creating / Updating Cloud Run Job in ${GCP_REGION}..."
gcloud beta run jobs deploy "${JOB_NAME}" \
  --project="${GCP_PROJECT_ID}" \
  --region="${GCP_REGION}" \
  --image="${IMAGE_NAME}" \
  --memory="16Gi" \
  --cpu="4" \
  --max-retries=3 \
  --task-timeout="28800s" \
  --set-env-vars="GCS_PROCESSED_BUCKET=${BUCKET_NAME},GCP_PROJECT_ID=${GCP_PROJECT_ID}"

# 3. Execute the extraction job
echo "[3/3] Triggering Cloud Run Job execution..."
gcloud run jobs execute "${JOB_NAME}" \
  --project="${GCP_PROJECT_ID}" \
  --region="${GCP_REGION}" \
  --wait

echo "✅ Extraction complete! Features saved to gs://${BUCKET_NAME}/ml/features/features.parquet"
