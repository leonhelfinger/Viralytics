# Viralytics Inference API — Cloud Run Serving Container
#
# Built from a STAGED context (see scripts/deploy_api.sh) that contains only
# src/, utils/, requirements.txt, data/ml/models/ and data/processed/posts_clean.parquet.
# No service-account key is copied into this image (serving does not need GCS
# write access; gs:// reads use the Cloud Run service account identity).
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    HF_HOME=/opt/model-cache/huggingface \
    WHISPER_DOWNLOAD_ROOT=/opt/model-cache/whisper \
    CLIP_MODEL_REVISION=3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \
    MINIONS_HOST=0.0.0.0 \
    PORT=8080

# ffmpeg for audio/video decoding; libgl for opencv
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-bake the pinned CLIP revision and Whisper weights into a cache readable by
# the unprivileged runtime user, so cold starts do not hit the network.
RUN mkdir -p "${HF_HOME}" "${WHISPER_DOWNLOAD_ROOT}"
RUN python -c 'import os; from transformers import CLIPVisionModelWithProjection; CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32", revision=os.environ["CLIP_MODEL_REVISION"]); import whisper; root = os.environ["WHISPER_DOWNLOAD_ROOT"]; whisper.load_model("tiny", download_root=root); whisper.load_model("base", download_root=root); print("Pre-baked CLIP ViT-B/32 + Whisper tiny/base")'

# Application source + model artifacts + training-data fallback
COPY src/ ./src/
COPY utils/ ./utils/
COPY data/ml/models/ ./data/ml/models/
COPY data/processed/posts_clean.parquet ./data/processed/
COPY data/ml/evaluation/drift_baseline.json ./data/ml/evaluation/

# Run as an unprivileged user: model loading and request handling do not need
# write access to the application directory.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app /opt/model-cache
USER appuser

EXPOSE 8080

# $PORT is read by src.ml.inference.api. MINIONS_API_KEY is mandatory and is
# injected at deploy time through --env-vars-file by scripts/deploy_api.sh.
CMD ["python", "-m", "src.ml.inference.api"]
