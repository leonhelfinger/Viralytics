# MinionsOS Inference API — Cloud Run Serving Container
#
# Built from a STAGED context (see scripts/deploy_api.sh) that contains only
# src/, utils/, requirements.txt, data/ml/models/ and data/processed/posts_clean.parquet.
# No service-account key is copied into this image (serving does not need GCS
# write access; gs:// reads use the Cloud Run service account identity).
FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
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

# Pre-bake CLIP + Whisper weights so cold starts don't hit the network.
RUN python -c 'import torch; from transformers import CLIPVisionModelWithProjection; CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32"); import whisper; whisper.load_model("tiny"); whisper.load_model("base"); print("Pre-baked CLIP ViT-B/32 + Whisper tiny/base")'

# Application source + model artifacts + training-data fallback
COPY src/ ./src/
COPY utils/ ./utils/
COPY data/ml/models/ ./data/ml/models/
COPY data/processed/posts_clean.parquet ./data/processed/
COPY data/ml/evaluation/drift_baseline.json ./data/ml/evaluation/

EXPOSE 8080

# $PORT is read by src.ml.inference.api; MINIONS_API_KEY enables auth when set.
CMD ["python", "-m", "src.ml.inference.api"]
