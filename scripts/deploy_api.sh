#!/usr/bin/env bash
# Build and deploy the MinionsOS inference API to Cloud Run.
#
# Stages a MINIMAL build context (src, utils, requirements, model artifacts,
# posts_clean) into deploy/serving/context/ so the image contains no
# service-account key and no multi-GB video/data blobs, then builds and deploys.
#
# Usage:
#   export CLOUDSDK_CONFIG=$PWD/.gcloud-config
#   MINIONS_API_KEY=... bash scripts/deploy_api.sh
#
# Env overrides: PROJECT, REGION, IMAGE, SERVICE, MEMORY, CPU, MIN_INSTANCES.

set -euo pipefail

cd "$(dirname "$0")/.."   # repo root

PROJECT="${PROJECT:-le-wagon-2303}"
REGION="${REGION:-asia-southeast2}"
IMAGE="${IMAGE:-asia-southeast2-docker.pkg.dev/${PROJECT}/sm-optimizer-repo/minions-api:latest}"
SERVICE="${SERVICE:-minions-api}"
MEMORY="${MEMORY:-4G}"
CPU="${CPU:-2}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"
MAX_INSTANCES="${MAX_INSTANCES:-4}"

CTX="deploy/serving/context"
echo "[1/5] Staging build context → ${CTX}/"
rm -rf "${CTX}"
mkdir -p "${CTX}/data/processed" "${CTX}/data/ml/evaluation" "${CTX}/deploy/serving"
cp requirements.txt "${CTX}/"
cp -R src "${CTX}/"
cp -R utils "${CTX}/"
cp -R data/ml/models "${CTX}/data/ml/"
cp data/processed/posts_clean.parquet "${CTX}/data/processed/"
if [[ -f data/ml/evaluation/drift_baseline.json ]]; then
    cp data/ml/evaluation/drift_baseline.json "${CTX}/data/ml/evaluation/"
fi
cp deploy/serving/Dockerfile "${CTX}/Dockerfile"

# .dockerignore for the staged context: nothing else is in there anyway.
cat > "${CTX}/.dockerignore" <<'EOF'
__pycache__/
*.pyc
.git/
EOF

echo "[2/5] Building image ${IMAGE} (Cloud Build) …"
BUILD_YAML="$(mktemp -t cloudbuild_minions_api.XXXXXX.yaml)"
cat > "${BUILD_YAML}" <<EOF
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-t', '${IMAGE}', '.']
images:
  - '${IMAGE}'
EOF
gcloud builds submit "${CTX}" \
    --project="${PROJECT}" \
    --region="${REGION}" \
    --config="${BUILD_YAML}"
rm -f "${BUILD_YAML}"

echo "[3/5] Deploying Cloud Run service ${SERVICE} …"
CMD="gcloud run deploy ${SERVICE} --project=${PROJECT} --region=${REGION} --image=${IMAGE}"
CMD+=" --memory=${MEMORY} --cpu=${CPU}"
CMD+=" --min-instances=${MIN_INSTANCES} --max-instances=${MAX_INSTANCES}"
CMD+=" --allow-unauthenticated"
# NOTE: Cloud Run injects PORT itself (reserved name) — do NOT set it here.
if [[ -n "${MINIONS_API_KEY:-}" ]]; then
    CMD+=" --set-env-vars=MINIONS_API_KEY=${MINIONS_API_KEY}"
fi
eval "${CMD}"

echo "[4/5] Fetching service URL …"
URL="$(gcloud run services describe ${SERVICE} --project=${PROJECT} --region=${REGION} --format='value(status.url)')"
echo "[5/5] Done. Health check:"
echo "  curl ${URL}/health"
echo "  curl -X POST ${URL}/api/v1/predict -H 'Content-Type: application/json' -d '{\"caption\":\"test\",\"platform\":\"IG\"}'"
