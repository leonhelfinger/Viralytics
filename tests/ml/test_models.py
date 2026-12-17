"""Tests for Model Architectures, Training, and Generative Optimizer (Phase 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ml.models.generative import GenerativeContentOptimizer
from src.ml.models.ranking import EngagementRankingModel
from src.ml.models.scoring import EngagementScoringModel
from src.ml.models.trainer import ViralyticsTrainer


def test_engagement_ranking_model_fit_predict_save_load(tmp_path):
    X = np.random.randn(30, 8).astype(np.float32)
    y_reg = np.random.randn(30).astype(np.float32)
    cohorts = ["FB_2024_01"] * 10 + ["IG_2024_01"] * 10 + ["FB_2024_02"] * 10
    feat_names = [f"feat_{i}" for i in range(8)]

    model = EngagementRankingModel(n_estimators=10)
    model.fit(X, y_reg, cohort_ids=cohorts, feature_names=feat_names)
    assert model.is_fitted

    preds = model.predict(X)
    assert len(preds) == 30

    pcts = model.predict_percentile(X)
    assert len(pcts) == 30
    assert (pcts >= 0.0).all() and (pcts <= 100.0).all()

    probs = model.predict_top_performer_prob(X)
    assert len(probs) == 30
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    importances = model.feature_importances(top_k=5)
    assert len(importances) == 5

    # Test serialization
    save_path = tmp_path / "test_ranking_model.joblib"
    model.save(save_path)
    assert save_path.is_file()

    loaded = EngagementRankingModel.load(save_path)
    assert loaded.is_fitted
    loaded_preds = loaded.predict(X)
    assert np.allclose(preds, loaded_preds, atol=1e-4)


def test_engagement_scoring_model_fit_predict_save_load(tmp_path):
    X = np.random.randn(20, 10).astype(np.float32)
    y_reg = np.random.randn(20).astype(np.float32)
    feat_names = [f"feat_{i}" for i in range(10)]

    model = EngagementScoringModel(n_estimators=10)
    model.fit(X, y_reg, feature_names=feat_names)
    assert model.is_fitted

    preds = model.predict(X)
    assert len(preds) == 20

    pcts = model.predict_percentile(X)
    assert len(pcts) == 20
    assert (pcts >= 0.0).all() and (pcts <= 100.0).all()

    probs = model.predict_top_performer_prob(X)
    assert len(probs) == 20
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    importances = model.feature_importances(top_k=5)
    assert len(importances) == 5

    # Test serialization
    save_path = tmp_path / "test_model.joblib"
    model.save(save_path)
    assert save_path.is_file()

    loaded = EngagementScoringModel.load(save_path)
    assert loaded.is_fitted
    loaded_preds = loaded.predict(X)
    assert np.allclose(preds, loaded_preds, atol=1e-4)


def test_generative_content_optimizer_heuristic():
    optimizer = GenerativeContentOptimizer(api_key=None)
    result = optimizer.optimize_content(
        platform="TikTok",
        caption="Unbelievable match finish!",
        transcript="Watch how this play unfolded in the final minute.",
        duration_s=20.0,
        predicted_percentile=85.0,
        hook_motion_score=0.45,
        wpm=155.0,
        has_speech_hook=True,
    )

    assert isinstance(result, dict)
    assert "hook_analysis" in result
    assert "caption_optimization" in result
    assert "audio_pacing_advice" in result
    assert "verdict" in result
    assert len(result["hook_analysis"]["alternative_hooks"]) == 3
    assert result["hook_analysis"]["rating_1_to_10"] >= 7


def test_minions_trainer_pipeline(tmp_path):
    df_sample = pd.DataFrame(
        {
            "platform": ["YT", "TT", "IG", "FB", "TT", "YT"],
            "content": [
                "Highlight 1",
                "Highlight 2",
                "Highlight 3",
                "Highlight 4",
                "Highlight 5",
                "Highlight 6",
            ],
            "views": [1000, 5000, 800, 300, 12000, 2500],
            "engagement": [80, 600, 60, 20, 1500, 200],
            "hours": [1.0, 5.0, 0.8, 0.3, 10.0, 2.0],
            "year": [2023, 2023, 2024, 2024, 2025, 2025],
        }
    )

    trainer = ViralyticsTrainer(models_dir=tmp_path)
    results = trainer.train_pipeline(df_sample, split_ratio=0.7)

    assert results["status"] == "success"
    assert "metrics" in results
    assert "model_path" in results
    assert (tmp_path / "minions_scoring_model.joblib").is_file()


def test_minions_trainer_platform_models(tmp_path):
    df_sample = pd.DataFrame(
        {
            "platform": ["YT"] * 10 + ["TT"] * 10 + ["IG"] * 10 + ["FB"] * 10,
            "content": [f"Highlight {i}" for i in range(40)],
            "views": [1000 * (i + 1) for i in range(40)],
            "engagement": [80 * (i + 1) for i in range(40)],
            "hours": [1.0 * (i + 1) for i in range(40)],
            "year": [2022, 2023, 2024, 2025, 2026] * 8,
        }
    )

    trainer = ViralyticsTrainer(models_dir=tmp_path)
    plat_results = trainer.train_platform_models(df_sample, time_decay_weight=True)

    assert "FB" in plat_results
    assert "IG" in plat_results
    assert "TT" in plat_results
    assert "YT" in plat_results
    assert (tmp_path / "minions_scoring_model_FB.joblib").is_file()
    assert (tmp_path / "minions_scoring_model_IG.joblib").is_file()
    assert (tmp_path / "minions_scoring_model_TT.joblib").is_file()
    assert (tmp_path / "minions_scoring_model_YT.joblib").is_file()


def test_minions_trainer_ranking_pipeline(tmp_path):
    df_sample = pd.DataFrame(
        {
            "platform": ["YT", "TT", "IG", "FB", "TT", "YT"] * 5,
            "content": [f"Highlight {i}" for i in range(30)],
            "views": [1000 * (i + 1) for i in range(30)],
            "engagement": [80 * (i + 1) for i in range(30)],
            "hours": [1.0 * (i + 1) for i in range(30)],
            "published_at": [
                "2023-01-15T12:00:00Z",
                "2023-06-15T12:00:00Z",
                "2024-01-15T12:00:00Z",
                "2024-06-15T12:00:00Z",
                "2025-01-15T12:00:00Z",
                "2025-06-15T12:00:00Z",
            ]
            * 5,
            "year": [2023, 2023, 2024, 2024, 2025, 2025] * 5,
        }
    )

    trainer = ViralyticsTrainer(models_dir=tmp_path)
    results = trainer.train_pipeline(df_sample, split_ratio=0.7, model_type="ranking")

    assert results["status"] == "success"
    assert "metrics" in results
    assert "model_path" in results
    assert (tmp_path / "minions_scoring_model.joblib").is_file()
