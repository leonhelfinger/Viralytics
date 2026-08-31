# MinionsOS Multimodal Feature Extractor — Cloud Run GPU Container
FROM python:3.12-slim

# Prevent interactive prompts during apt install
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HUB_ENABLE_HF_TRANSFER=0

# Install system utilities and ffmpeg for audio/video decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install PyTorch, transformers, openai-whisper, and ML dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download and bake model weights into Docker image cache for instant, reliable startup
RUN python -c 'import torch; import torchvision.transforms as T; from transformers import CLIPVisionModelWithProjection; CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32"); import whisper; whisper.load_model("tiny"); whisper.load_model("base"); print("Pre-baked CLIP ViT-B/32 and Whisper tiny+base weights successfully!")'

# Copy application source
COPY . .

# Set entrypoint to Cloud Run Job runner
ENTRYPOINT ["python", "-m", "src.ml.cloud.main"]
