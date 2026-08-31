"""Unit tests for CLIPPCATransformer dimensionality reduction."""

import numpy as np
import pandas as pd
import pytest

from src.ml.features.pca import CLIPPCATransformer


def test_clip_pca_fit_transform():
    np.random.seed(42)
    n_samples = 100
    
    # Generate synthetic 1,536 CLIP embedding features + metadata
    clip_cols = (
        [f"visual_embedding_mean_{i}" for i in range(512)]
        + [f"visual_embedding_max_{i}" for i in range(512)]
        + [f"hook_visual_embedding_{i}" for i in range(512)]
    )
    
    data = {col: np.random.randn(n_samples).astype(np.float32) for col in clip_cols}
    data["char_count"] = np.random.randint(10, 500, size=n_samples).astype(np.float32)
    data["has_audio"] = np.ones(n_samples, dtype=np.float32)
    data["wpm"] = np.random.uniform(100, 200, size=n_samples).astype(np.float32)
    
    df = pd.DataFrame(data)
    
    pca = CLIPPCATransformer(n_components=48, random_state=42)
    assert not pca.is_fitted
    
    # Fit and transform
    df_transformed = pca.fit_transform(df)
    assert pca.is_fitted
    assert len(pca.output_cols_) == 48
    
    # Verify shape and non-CLIP column retention
    assert "char_count" in df_transformed.columns
    assert "has_audio" in df_transformed.columns
    assert "wpm" in df_transformed.columns
    for i in range(48):
        assert f"clip_pca_{i}" in df_transformed.columns
    
    # Ensure raw CLIP columns are replaced
    assert "visual_embedding_mean_0" not in df_transformed.columns
    assert df_transformed.shape[1] == 3 + 48  # 3 metadata + 48 PCA components


def test_clip_pca_persistence(tmp_path):
    np.random.seed(42)
    clip_cols = [f"visual_embedding_mean_{i}" for i in range(512)]
    df = pd.DataFrame({col: np.random.randn(50).astype(np.float32) for col in clip_cols})
    
    pca = CLIPPCATransformer(n_components=16, random_state=42)
    pca.fit(df)
    
    save_path = tmp_path / "test_pca.joblib"
    pca.save(save_path)
    assert save_path.is_file()
    
    loaded_pca = CLIPPCATransformer.load(save_path)
    assert loaded_pca.is_fitted
    assert loaded_pca.n_components == 16
    
    # Verify transform matches
    out1 = pca.transform(df)
    out2 = loaded_pca.transform(df)
    pd.testing.assert_frame_equal(out1, out2)
