"""Visual feature extraction, keyframe sampling, and CLIP visual embeddings for short-form videos."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from src.ml.config import (
    CLIP_MODEL_NAME,
    CLIP_MODEL_REVISION,
    EMBEDDING_DIM_CLIP,
    EMBEDDING_DIM_HISTOGRAM,
    HOOK_DURATION_SEC,
    HOOK_FPS,
    KEYFRAME_FPS,
    MAX_VIDEO_FRAMES,
    VISUAL_EMBEDDER,
)

logger = logging.getLogger("minions.features.visual")


class CLIPVisualEmbedder:
    """Lazy-loaded pretrained vision transformer (CLIP ViT-B/32) frame embedder."""

    _instance: CLIPVisualEmbedder | None = None

    def __init__(self, model_name: str = CLIP_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None
        self._transform = None
        self._torch = None
        self._pil_image = None
        self._device = "cpu"

    @classmethod
    def get_instance(cls, model_name: str = CLIP_MODEL_NAME) -> CLIPVisualEmbedder:
        """Return the process-wide CLIP embedder, creating it on first use."""
        if cls._instance is None:
            cls._instance = cls(model_name=model_name)
        return cls._instance

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True

        try:
            import torch
            import torchvision.transforms as T
            from PIL import Image
            from transformers import CLIPVisionModelWithProjection

            self._torch = torch
            self._pil_image = Image
            self._transform = T.Compose(
                [
                    T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                    T.CenterCrop(224),
                    T.ToTensor(),
                    T.Normalize(
                        mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711],
                    ),
                ]
            )

            # Load model
            model = CLIPVisionModelWithProjection.from_pretrained(
                self.model_name,
                revision=CLIP_MODEL_REVISION,
            )
            model.eval()
            if torch.cuda.is_available():
                model = model.to("cuda")
                self._device = "cuda"
                logger.info("CLIP Vision model on CUDA")
            else:
                self._device = "cpu"
            self._model = model
            logger.info("Loaded CLIP Vision model: %s", self.model_name)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to load CLIP Vision model %s: %s. Falling back to histogram.",
                self.model_name,
                exc,
            )
            return False

    def embed_frames(self, frames: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        """Embed a list of BGR OpenCV frames into normalized CLIP vectors."""
        if not frames:
            return np.zeros((0, EMBEDDING_DIM_CLIP), dtype=np.float32)

        if not self._ensure_loaded():
            # Return an EMPTY (0, dim) array instead of zero vectors with the
            # full shape: callers distinguish "no embeddings produced" from
            # "real (but all-zero) embeddings" by shape, and fall back to the
            # histogram embedder accordingly.
            return np.zeros((0, EMBEDDING_DIM_CLIP), dtype=np.float32)

        torch = self._torch
        tensors = []
        for f in frames:
            if f is None or f.size == 0:
                continue
            # Convert BGR to RGB
            if cv2 is not None:
                rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            else:
                rgb = f[..., ::-1]
            pil_img = self._pil_image.fromarray(rgb)
            tensors.append(self._transform(pil_img))

        if not tensors:
            return np.zeros((0, EMBEDDING_DIM_CLIP), dtype=np.float32)

        all_embeds = []
        with torch.no_grad():
            for i in range(0, len(tensors), batch_size):
                batch = torch.stack(tensors[i : i + batch_size])
                if self._device == "cuda":
                    batch = batch.to("cuda")
                outputs = self._model(pixel_values=batch)
                emb = outputs.image_embeds.cpu().numpy()
                # Normalize each vector
                norms = np.linalg.norm(emb, axis=1, keepdims=True)
                norms = np.maximum(norms, 1e-6)
                all_embeds.append(emb / norms)

        return (
            np.vstack(all_embeds).astype(np.float32)
            if all_embeds
            else np.zeros((0, EMBEDDING_DIM_CLIP), dtype=np.float32)
        )


def sample_keyframes(
    video_path: str | Path,
    fps: float = KEYFRAME_FPS,
    hook_duration_sec: float = HOOK_DURATION_SEC,
    hook_fps: float = HOOK_FPS,
    max_frames: int = MAX_VIDEO_FRAMES,
) -> dict[str, list[np.ndarray]]:
    """Extract full-video keyframes and high-density hook frames (first 3s).

    Returns a dict with:
      - 'hook_frames': list of BGR numpy image frames from the hook window (0..hook_duration_sec)
      - 'body_frames': list of BGR numpy image frames sampled across the whole video
      - 'fps': native video fps
      - 'duration_s': total duration in seconds
    """
    p = Path(video_path)
    if not p.is_file() or cv2 is None:
        return {
            "hook_frames": [],
            "body_frames": [],
            "fps": 30.0,
            "duration_s": 0.0,
            "width": 0,
            "height": 0,
        }

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return {
            "hook_frames": [],
            "body_frames": [],
            "fps": 30.0,
            "duration_s": 0.0,
            "width": 0,
            "height": 0,
        }

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not math.isfinite(native_fps) or native_fps <= 0:
        native_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = total_frames / native_fps if native_fps > 0 else 0.0

    hook_frames: list[np.ndarray] = []
    body_frames: list[np.ndarray] = []

    hook_step = max(1, int(round(native_fps / max(0.1, hook_fps))))
    body_step = max(1, int(round(native_fps / max(0.1, fps))))
    hook_max_idx = int(round(hook_duration_sec * native_fps))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if frame_idx <= hook_max_idx and (frame_idx % hook_step == 0):
            hook_frames.append(frame)

        if frame_idx % body_step == 0 and len(body_frames) < max_frames:
            body_frames.append(frame)

        frame_idx += 1

    cap.release()

    return {
        "hook_frames": hook_frames,
        "body_frames": body_frames,
        "fps": float(native_fps),
        "duration_s": float(duration_s),
        "width": width,
        "height": height,
    }


def _compute_frame_descriptor(frame: np.ndarray, dim: int = EMBEDDING_DIM_HISTOGRAM) -> np.ndarray:
    """Compute a deterministic, invariant visual embedding vector for a frame (histogram fallback)."""
    if frame is None or frame.size == 0 or cv2 is None:
        return np.zeros(dim, dtype=np.float32)

    # Resize to standard thumbnail 64x64
    small = cv2.resize(frame, (64, 64))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # 1. Color channel histograms (48 dims: 16 bins per B, G, R)
    hist_b = cv2.calcHist([small], [0], None, [16], [0, 256]).flatten()
    hist_g = cv2.calcHist([small], [1], None, [16], [0, 256]).flatten()
    hist_r = cv2.calcHist([small], [2], None, [16], [0, 256]).flatten()
    color_hist = np.concatenate([hist_b, hist_g, hist_r])
    color_hist /= max(1e-6, np.linalg.norm(color_hist))

    # 2. Spatial gradient / Sobel texture features (32 dims)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, _ = cv2.cartToPolar(grad_x, grad_y)
    spatial_feats = cv2.resize(mag, (8, 4)).flatten()
    spatial_feats /= max(1e-6, np.linalg.norm(spatial_feats))

    # 3. Luminance grid moments (remaining dims)
    remaining = dim - (len(color_hist) + len(spatial_feats))
    grid = (
        cv2.resize(gray, (8, int(np.ceil(remaining / 8.0))))
        .flatten()[:remaining]
        .astype(np.float32)
    )
    grid /= max(1e-6, np.linalg.norm(grid))

    vector = np.concatenate([color_hist, spatial_feats, grid])
    if len(vector) < dim:
        vector = np.pad(vector, (0, dim - len(vector)))
    elif len(vector) > dim:
        vector = vector[:dim]

    norm = np.linalg.norm(vector)
    return (vector / max(1e-6, norm)).astype(np.float32)


def extract_visual_features(
    video_path: str | Path,
    embedder: str | None = None,
    embedding_dim: int | None = None,
) -> dict[str, Any]:
    """Extract multimodal visual embeddings (CLIP or histogram fallback) and hook dynamics."""
    mode = embedder or VISUAL_EMBEDDER
    dim = embedding_dim or (
        EMBEDDING_DIM_CLIP if mode == "clip_vit_b32" else EMBEDDING_DIM_HISTOGRAM
    )

    sampled = sample_keyframes(video_path)
    hook_frames = sampled["hook_frames"]
    body_frames = sampled["body_frames"]

    if not body_frames:
        zero_vec = np.zeros(dim, dtype=np.float32)
        return {
            "visual_embedding_mean": zero_vec.copy(),
            "visual_embedding_max": zero_vec.copy(),
            "hook_visual_embedding": zero_vec.copy(),
            "hook_motion_score": 0.0,
            "hook_visual_intensity": 0.0,
            "scene_cut_count": 0,
            "avg_brightness": 0.0,
            "avg_contrast": 0.0,
            "frame_count_sampled": 0,
            "duration_s": sampled.get("duration_s", 0.0),
            "resolution": f"{sampled.get('width', 0)}x{sampled.get('height', 0)}",
        }

    if mode == "clip_vit_b32":
        clip_embedder = CLIPVisualEmbedder.get_instance()
        body_embeddings = clip_embedder.embed_frames(body_frames)
        if len(body_embeddings) == 0 or body_embeddings.shape[1] != dim:
            # Fall back to histogram if CLIP could not load
            mode = "histogram"
            dim = EMBEDDING_DIM_HISTOGRAM

    if mode == "histogram":
        body_embeddings = np.array([_compute_frame_descriptor(f, dim) for f in body_frames])
        hook_embeddings = (
            np.array([_compute_frame_descriptor(f, dim) for f in hook_frames])
            if hook_frames
            else body_embeddings[:3]
        )
    else:
        hook_embeddings = (
            clip_embedder.embed_frames(hook_frames) if hook_frames else body_embeddings[:3]
        )

    visual_embedding_mean = np.mean(body_embeddings, axis=0)
    visual_embedding_max = np.max(body_embeddings, axis=0)
    hook_visual_embedding = np.mean(hook_embeddings, axis=0)

    # Hook motion score (average L2 distance between consecutive hook frames)
    if len(hook_embeddings) > 1:
        diffs = np.linalg.norm(hook_embeddings[1:] - hook_embeddings[:-1], axis=1)
        hook_motion_score = float(np.mean(diffs))
    else:
        hook_motion_score = 0.0

    # Hook visual intensity & scene cuts across entire video
    hook_visual_intensity = float(np.linalg.norm(hook_visual_embedding))
    scene_cuts = 0
    if len(body_embeddings) > 1:
        body_diffs = np.linalg.norm(body_embeddings[1:] - body_embeddings[:-1], axis=1)
        scene_cuts = int(np.sum(body_diffs > 0.45))

    # Brightness & contrast
    gray_means = []
    gray_stds = []
    if cv2 is not None:
        for f in body_frames:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            gray_means.append(float(np.mean(g)))
            gray_stds.append(float(np.std(g)))

    mean_vec = visual_embedding_mean.astype(np.float32)
    max_vec = visual_embedding_max.astype(np.float32)
    hook_vec = hook_visual_embedding.astype(np.float32)

    return {
        "visual_embedding_mean": mean_vec,
        "visual_embedding_max": max_vec,
        "hook_visual_embedding": hook_vec,
        "hook_motion_score": hook_motion_score,
        "hook_visual_intensity": hook_visual_intensity,
        "scene_cut_count": scene_cuts,
        "avg_brightness": float(np.mean(gray_means)) if gray_means else 128.0,
        "avg_contrast": float(np.mean(gray_stds)) if gray_stds else 30.0,
        "frame_count_sampled": len(body_frames),
        "duration_s": sampled["duration_s"],
        "resolution": f"{sampled['width']}x{sampled['height']}",
    }
