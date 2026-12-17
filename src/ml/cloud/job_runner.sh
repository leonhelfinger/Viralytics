#!/usr/bin/env bash
# ==============================================================================
# Viralytics: Build, Deploy & Execute Cloud Run GPU Feature Extraction Job
# ==============================================================================
set -euo pipefail

: "${GCP_PROJECT_ID:?Set GCP_PROJECT_ID to your Google Cloud project ID}"
: "${GCP_REGION:?Set GCP_REGION to the Cloud Run region}"
: "${GCS_PROCESSED_BUCKET:?Set GCS_PROCESSED_BUCKET to the processed-data bucket}"
REPOSITORY="${REPOSITORY:-minions}"
IMAGE_NAME="${IMAGE_NAME:-${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/${REPOSITORY}/feature-extractor:latest}"
JOB_NAME="${JOB_NAME:-minions-feature-extraction}"

echo "=============================================================================="
echo "Viralytics — Cloud Run Multimodal Feature Extraction Job Orchestration"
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
  --region="${GCP_REGION}" \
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
  --set-env-vars="GCS_PROCESSED_BUCKET=${GCS_PROCESSED_BUCKET},GCP_PROJECT_ID=${GCP_PROJECT_ID}"

# 3. Execute the extraction job
echo "[3/3] Triggering Cloud Run Job execution..."
gcloud run jobs execute "${JOB_NAME}" \
  --project="${GCP_PROJECT_ID}" \
  --region="${GCP_REGION}" \
  --wait

echo "Extraction complete. Check gs://${GCS_PROCESSED_BUCKET}/ml/features/ for output shards."
