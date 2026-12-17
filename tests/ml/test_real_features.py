"""Tests for the REAL multimodal feature pipeline (CLIP 512d + Whisper + matrix integrity)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ml.config import WHISPER_MODEL_NAME
from src.ml.features import audio as audio_mod
from src.ml.features.visual import CLIPVisualEmbedder, extract_visual_features


@pytest.mark.integration
def test_clip_embedder_produces_512_dim():
    """The CLIP ViT-B/32 embedder returns 512-dim normalized vectors per frame."""
    pytest.importorskip("torchvision")

    embedder = CLIPVisualEmbedder.get_instance()
    frames = [np.full((64, 64, 3), 128, dtype=np.uint8)]
    out = embedder.embed_frames(frames)
    assert out.shape == (1, 512)
    assert np.isfinite(out).all()
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-4)


def test_histogram_fallback_remains_128_dim():
    """The legacy histogram embedder path still returns 128-dim embeddings."""
    feats = extract_visual_features("", embedder="histogram")
    assert feats["visual_embedding_mean"].shape == (128,)
    assert feats["scene_cut_count"] == 0


@pytest.mark.integration
def test_feature_matrix_has_real_clip_coverage():
    """The assembled 13,142-row matrix must contain REAL CLIP/audio features for >90% of rows."""
    matrix_path = Path("data/ml/features/full_feature_matrix.parquet")
    if not matrix_path.is_file():
        pytest.skip("Private feature matrix is not available")
    df = pd.read_parquet(matrix_path)
    assert len(df) >= 13000
    clip = [c for c in df.columns if c.startswith("visual_embedding_mean_")]
    assert len(clip) == 512

    nz = (df[clip].abs().sum(axis=1) > 0).mean()
    assert nz > 0.90, f"CLIP coverage too low: {nz:.1%}"

    assert "wpm" in df.columns
    assert (df["wpm"] > 0).sum() > 5000, "Whisper wpm features missing at scale"
    assert (df["has_audio"] > 0).mean() > 0.90


def test_whisper_model_is_config_driven():
    """audio.py must respect the configurable WHISPER_MODEL_NAME (tiny/base/small)."""
    assert WHISPER_MODEL_NAME in ("tiny", "base", "small")
    assert audio_mod.WHISPER_MODEL_NAME == WHISPER_MODEL_NAME
    assert audio_mod._get_whisper_model.__defaults__[0] == WHISPER_MODEL_NAME


def test_shard_race_fix_filename_layout():
    """Cloud shard names must be task-unique (task_index embedded) to avoid the race."""
    from src.ml.cloud import main as cloud_main

    # The shard writer must never produce the old colliding name pattern
    source = open(cloud_main.__file__, encoding="utf-8").read()
    assert "features_shard_{task_index:03d}" in source
    assert "features_shard_{shard_index:05d}" not in source
