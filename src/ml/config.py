"""ML-specific configuration and hyperparameter defaults for Viralytics."""

from __future__ import annotations

from utils.config import PROJECT_ROOT, get_env

# Storage Directories
ML_DATA_DIR = PROJECT_ROOT / "data" / "ml"
FEATURES_DIR = ML_DATA_DIR / "features"
MODELS_DIR = ML_DATA_DIR / "models"
EVALUATION_DIR = ML_DATA_DIR / "evaluation"
FEEDBACK_DIR = ML_DATA_DIR / "feedback"

# Feature Extraction & Versioning
FEATURE_VERSION: str = "v3.0_clip_whisper"
VISUAL_EMBEDDER: str = get_env("VISUAL_EMBEDDER", "clip_vit_b32")  # "clip_vit_b32" or "histogram"
CLIP_MODEL_NAME: str = "openai/clip-vit-base-patch32"
# Pin the Hugging Face Hub revision so retagging a model cannot silently change
# the weights used by training and serving. This commit is the ViT-B/32 snapshot.
CLIP_MODEL_REVISION: str = get_env(
    "CLIP_MODEL_REVISION",
    "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
)
EMBEDDING_DIM_CLIP: int = 512
EMBEDDING_DIM_HISTOGRAM: int = 128
EMBEDDING_DIM_VISUAL: int = 512 if VISUAL_EMBEDDER == "clip_vit_b32" else 128
EMBEDDING_DIM_TEXT: int = 64
AUDIO_SAMPLE_RATE: int = 16000
WHISPER_MODEL_NAME: str = "base"  # production models are trained on whisper-base audio
EXTRACT_AUDIO_DEFAULT: bool = True
KEYFRAME_FPS: float = 1.5
HOOK_DURATION_SEC: float = 3.0
HOOK_FPS: float = 5.0
MAX_VIDEO_FRAMES: int = 60

# Target Engineering & Normalization Defaults
PLATFORMS: list[str] = ["YT", "TT", "IG", "FB"]
MIN_VIEWS_THRESHOLD: int = 10
LOG_EPSILON: float = 1.0

# Validation & Backtesting (80/10/10 Chronological Split)
TRAIN_RATIO: float = 0.80
VAL_RATIO: float = 0.10
TEST_RATIO: float = 0.10
TRAIN_TEST_SPLIT_RATIO: float = 0.80

# Active Learning & Drift Detection
PSI_DRIFT_THRESHOLD: float = 0.25
KS_ALPHA: float = 0.05


def ensure_ml_directories() -> None:
    """Ensure all required ML directories exist on disk."""
    for d in [ML_DATA_DIR, FEATURES_DIR, MODELS_DIR, EVALUATION_DIR, FEEDBACK_DIR]:
        d.mkdir(parents=True, exist_ok=True)
