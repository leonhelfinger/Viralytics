# Viralytics Multimodal Feature Extractor — Cloud Run GPU Container
FROM python:3.12-slim

# Prevent interactive prompts during apt install
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    HF_HOME=/opt/model-cache/huggingface \
    WHISPER_DOWNLOAD_ROOT=/opt/model-cache/whisper \
    CLIP_MODEL_REVISION=3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268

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
RUN mkdir -p "${HF_HOME}" "${WHISPER_DOWNLOAD_ROOT}"
RUN python -c 'import os; import torchvision.transforms; from transformers import CLIPVisionModelWithProjection; CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32", revision=os.environ["CLIP_MODEL_REVISION"]); import whisper; root = os.environ["WHISPER_DOWNLOAD_ROOT"]; whisper.load_model("tiny", download_root=root); whisper.load_model("base", download_root=root); print("Pre-baked CLIP ViT-B/32 and Whisper tiny+base weights successfully!")'

# Copy application source
COPY . .

# Set entrypoint to Cloud Run Job runner
ENTRYPOINT ["python", "-m", "src.ml.cloud.main"]
