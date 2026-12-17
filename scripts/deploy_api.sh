#!/usr/bin/env bash
# Build and deploy the Viralytics inference API to Cloud Run.
#
# The script stages a minimal build context (source, requirements, model
# artifacts, processed-post fallback, drift baseline), so no local environment
# file or service-account key is copied into the container image.
#
# Required environment:
#   PROJECT, REGION           Google Cloud project and region
#   MINIONS_API_KEY           API key (at least 16 characters)
#
# Optional environment:
#   SERVICE, IMAGE, REPOSITORY, MEMORY, CPU, MIN_INSTANCES, MAX_INSTANCES
#   GCS_PROCESSED_BUCKET      Used as the allowed bucket for gs:// video inputs
#   MINIONS_ALLOWED_VIDEO_BUCKETS, MINIONS_CORS_ORIGINS, VIDEO_GCS_PREFIX
#   MINIONS_MAX_REQUEST_BYTES, MINIONS_MAX_VIDEO_BYTES
#
# Example:
#   export PROJECT=my-project REGION=us-central1
#   export MINIONS_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
#   bash scripts/deploy_api.sh

set -euo pipefail

cd "$(dirname "$0")/.."

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

PROJECT="${PROJECT:-${GCP_PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}}"
REGION="${REGION:-${GCP_REGION:-$(gcloud config get-value run/region 2>/dev/null || true)}}"
[[ -n "${PROJECT}" && "${PROJECT}" != "(unset)" ]] || fail "Set PROJECT to your Google Cloud project ID."
[[ -n "${REGION}" && "${REGION}" != "(unset)" ]] || fail "Set REGION to your Cloud Run region."

REPOSITORY="${REPOSITORY:-minions}"
IMAGE="${IMAGE:-${REGION}-docker.pkg.dev/${PROJECT}/${REPOSITORY}/minions-api:latest}"
SERVICE="${SERVICE:-minions-api}"
MEMORY="${MEMORY:-4G}"
CPU="${CPU:-2}"
MIN_INSTANCES="${MIN_INSTANCES:-0}"
MAX_INSTANCES="${MAX_INSTANCES:-4}"

[[ -n "${MINIONS_API_KEY:-}" ]] || fail "Set MINIONS_API_KEY to a long random value."
(( ${#MINIONS_API_KEY} >= 16 )) || fail "MINIONS_API_KEY must be at least 16 characters."

CTX="deploy/serving/context"
for required_file in \
    requirements.txt \
    data/ml/models/minions_scoring_model.joblib \
    data/processed/posts_clean.parquet; do
    [[ -f "${required_file}" ]] || fail "Missing required deployment artifact: ${required_file}"
done

echo "[1/4] Staging build context -> ${CTX}/"
rm -rf -- "${CTX}"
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

# Do not ship local bytecode caches or accidental credential files in the context.
find "${CTX}" -type d -name '__pycache__' -prune -exec rm -rf {} +
find "${CTX}" -type f \( -name '*.pyc' -o -name '.env' -o -name '.env.*' \) -delete
if [[ -n "$(find "${CTX}" -type f \
    \( -name '*.pem' -o -name '*.key' -o -name '*service-account*.json' \) \
    -print -quit)" ]]; then
    fail "Credential-like file found in the staged build context; refusing to deploy."
fi

cat > "${CTX}/.dockerignore" <<'EOF'
__pycache__/
*.pyc
.git/
.env
.env.*
*.pem
*.key
*service-account*.json
EOF

ENV_FILE="$(mktemp -t minions_api_env.XXXXXX)"
chmod 600 "${ENV_FILE}"
trap 'rm -f -- "${ENV_FILE}"' EXIT

# Use a mode-600 YAML file instead of interpolating values into a shell command
# or into gcloud arguments. JSON string quoting is valid YAML for env values.
python3 - "${ENV_FILE}" <<'PY'
import json
import os
import sys

names = (
    "MINIONS_API_KEY",
    "GCS_PROCESSED_BUCKET",
    "MINIONS_ALLOWED_VIDEO_BUCKETS",
    "MINIONS_CORS_ORIGINS",
    "VIDEO_GCS_PREFIX",
    "MINIONS_MAX_REQUEST_BYTES",
    "MINIONS_MAX_VIDEO_BYTES",
)
values = {name: os.environ.get(name, "").strip() for name in names}
values["MINIONS_HOST"] = "0.0.0.0"

with open(sys.argv[1], "w", encoding="utf-8") as handle:
    for name, value in values.items():
        if value:
            handle.write(f"{name}: {json.dumps(value)}\n")
PY

echo "[2/4] Building and pushing ${IMAGE} with Cloud Build"
gcloud builds submit "${CTX}" \
    --tag="${IMAGE}" \
    --project="${PROJECT}" \
    --region="${REGION}"

echo "[3/4] Deploying Cloud Run service ${SERVICE}"
DEPLOY_ARGS=(
    run deploy "${SERVICE}"
    --project="${PROJECT}"
    --region="${REGION}"
    --image="${IMAGE}"
    --memory="${MEMORY}"
    --cpu="${CPU}"
    --min-instances="${MIN_INSTANCES}"
    --max-instances="${MAX_INSTANCES}"
    --allow-unauthenticated
    --env-vars-file="${ENV_FILE}"
)
gcloud "${DEPLOY_ARGS[@]}"

echo "[4/4] Fetching service URL"
URL="$(gcloud run services describe "${SERVICE}" \
    --project="${PROJECT}" \
    --region="${REGION}" \
    --format='value(status.url)')"
printf '\nDeployed: %s\n' "${URL}"
printf 'Health check: curl %s/health\n' "${URL}"
printf 'Authenticated prediction example:\n'
printf "  curl -X POST '%s/api/v1/predict' \\\\\n" "${URL}"
printf "    -H 'Content-Type: application/json' -H \"X-API-Key: \$MINIONS_API_KEY\" \\\\\n"
printf "    -d '{\"caption\":\"test\",\"platform\":\"IG\"}'\n"
