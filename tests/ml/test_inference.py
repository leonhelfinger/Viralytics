"""Unit tests for ViralyticsPredictor inference with PCA and multimodal inputs."""

import numpy as np
import pandas as pd
import pytest

from src.ml.features.pca import CLIPPCATransformer
from src.ml.inference.predictor import ViralyticsPredictor
from src.ml.models.scoring import EngagementScoringModel


def test_predictor_with_pca_transformation(tmp_path):
    # 1. Create a dummy model and PCA transformer
    pca = CLIPPCATransformer(n_components=16, random_state=42)
    clip_cols = [f"visual_embedding_mean_{i}" for i in range(512)]
    df_train = pd.DataFrame({col: np.random.randn(20).astype(np.float32) for col in clip_cols})
    df_train["char_count"] = np.random.uniform(10, 100, size=20).astype(np.float32)
    df_train["has_audio"] = np.ones(20, dtype=np.float32)

    df_pca = pca.fit_transform(df_train)
    pca_path = tmp_path / "minions_pca_clip.joblib"
    pca.save(pca_path)

    # 2. Fit a model on the PCA-transformed features
    model = EngagementScoringModel()
    y_train = pd.Series(np.random.randn(20))
    feature_names = list(df_pca.columns)
    model.fit(df_pca, y_train, feature_names=feature_names)
    model_path = tmp_path / "minions_scoring_model.joblib"
    model.save(model_path)

    # 3. Instantiate predictor and perform inference
    predictor = ViralyticsPredictor(model_path=model_path, pca_path=pca_path)
    assert predictor.pca_transformer is not None
    assert predictor.pca_transformer.is_fitted

    result = predictor.predict_video(
        video_path=None,
        caption="Check out this revolutionary new AI product! #innovation #tech",
        platform="IG",
        duration_s=15.0,
    )

    assert "predicted_engagement_zscore" in result
    assert "predicted_virality_percentile" in result
    assert "top_performer_probability" in result
    assert "signals" in result
    assert "recommendations" in result
    assert result["platform"] == "IG"


@pytest.mark.integration
def test_production_predictor_routing():
    """Verify ViralyticsPredictor loads real production artifacts and routes platforms correctly."""
    from src.ml.config import MODELS_DIR

    model_path = MODELS_DIR / "minions_scoring_model.joblib"
    pca_path = MODELS_DIR / "minions_pca_clip.joblib"
    if not model_path.is_file() or not pca_path.is_file():
        pytest.skip("Private production model artifacts are not available")

    predictor = ViralyticsPredictor()
    assert predictor.model is not None
    assert predictor.pca_transformer is not None

    for plat in ["FB", "IG", "TT", "YT"]:
        res = predictor.predict_video(
            video_path=None,
            caption="Transform your social media strategy in 3 easy steps! #growth #tips",
            platform=plat,
            duration_s=30.0,
        )
        assert res["platform"] == plat
        assert "predicted_engagement_zscore" in res
        assert "predicted_virality_percentile" in res
        assert "top_performer_probability" in res
        assert "recommendations" in res
        assert "model_used" in res
