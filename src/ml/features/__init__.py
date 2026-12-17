"""Multimodal feature extraction package for Viralytics."""

from __future__ import annotations

from src.ml.features.audio import extract_audio_features
from src.ml.features.pipeline import MultimodalFeatureExtractor
from src.ml.features.text_meta import extract_text_meta_features
from src.ml.features.visual import extract_visual_features

__all__ = [
    "extract_visual_features",
    "extract_audio_features",
    "extract_text_meta_features",
    "MultimodalFeatureExtractor",
]
