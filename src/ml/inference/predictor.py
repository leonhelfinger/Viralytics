"""Viralytics End-to-End Predictor and Pre-Publish Video Evaluator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.ml.config import MODELS_DIR, ensure_ml_directories
from src.ml.features.pca import CLIPPCATransformer
from src.ml.features.pipeline import MultimodalFeatureExtractor
from src.ml.models.generative import GenerativeContentOptimizer
from src.ml.models.ranking import EngagementRankingModel
from src.ml.models.scoring import EngagementScoringModel
from utils.config import PROJECT_ROOT

logger = logging.getLogger("minions.inference.predictor")


def _as_num(value: Any, default: float = 0.0) -> float:
    """Coerce a feature value to float, mapping None/NaN to ``default``.

    ``value or default`` is NOT enough here: NaN is truthy and would flow
    through into int()/round() (ValueError for int(nan)). Keep every signal
    NaN-safe so a single corrupt feature cannot crash a request.
    """
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


class ViralyticsPredictor:
    """Pre-publishing video analysis & viral optimization engine."""

    def __init__(
        self, model_path: str | Path | None = None, pca_path: str | Path | None = None
    ) -> None:
        ensure_ml_directories()
        self.feature_extractor = MultimodalFeatureExtractor()
        self.generative_optimizer = GenerativeContentOptimizer()

        self.model_path = (
            Path(model_path) if model_path else (MODELS_DIR / "minions_scoring_model.joblib")
        )
        self.pca_path = Path(pca_path) if pca_path else (MODELS_DIR / "minions_pca_clip.joblib")

        self.model: Any | None = None
        self.platform_models: dict[str, Any] = {}
        self.pca_transformer: CLIPPCATransformer | None = None

        # 1. Load PCA transformer if available
        if self.pca_path.is_file():
            try:
                self.pca_transformer = CLIPPCATransformer.load(self.pca_path)
                logger.info("Loaded CLIP PCA transformer from %s", self.pca_path)
            except Exception as exc:
                logger.warning("Could not load PCA transformer from %s: %s", self.pca_path, exc)

        # 2. Load pooled model
        if self.model_path.is_file():
            try:
                self.model = self._load_model_artifact(self.model_path)
            except Exception as exc:
                logger.warning("Could not load model from %s: %s", self.model_path, exc)
                self.model = None

        # 3. Load platform-specific models if available
        for plat in ["FB", "IG", "TT", "YT"]:
            plat_path = MODELS_DIR / f"minions_scoring_model_{plat}.joblib"
            if plat_path.is_file():
                try:
                    self.platform_models[plat] = self._load_model_artifact(plat_path)
                except Exception as exc:
                    logger.warning("Could not load %s platform model: %s", plat, exc)

        if self.model is None or not getattr(self.model, "is_fitted", False):
            self._initialize_default_model()

    @staticmethod
    def _load_model_artifact(path: Path) -> Any:
        """Load a model artifact, restoring the XGBoost booster sidecar for rankers.

        Ranking models are pickled with ``booster=None`` (the booster lives in a
        ``<model>.joblib.ubj`` sidecar written by XGBoost's native save_model);
        loading must go through EngagementRankingModel.load to reattach it.
        """
        obj = joblib.load(str(path))
        if isinstance(obj, EngagementRankingModel):
            return EngagementRankingModel.load(path)
        return obj

    def _normalize_platform(self, platform: str) -> str:
        """Normalize platform name to canonical 2-letter uppercase code (IG, FB, TT, YT)."""
        mapping = {
            "instagram": "IG",
            "ig": "IG",
            "facebook": "FB",
            "fb": "FB",
            "tiktok": "TT",
            "tt": "TT",
            "youtube": "YT",
            "yt": "YT",
        }
        clean = str(platform or "IG").lower().strip()
        return mapping.get(clean, platform.upper())

    def get_model_for_platform(self, platform: str) -> tuple[Any, str]:
        """Select platform-specific model if available, otherwise fall back to pooled model."""
        plat_code = self._normalize_platform(platform)
        if plat_code in self.platform_models and getattr(
            self.platform_models[plat_code], "is_fitted", False
        ):
            return self.platform_models[plat_code], f"platform_{plat_code}"
        if self.model is not None and getattr(self.model, "is_fitted", False):
            return self.model, "pooled"
        return self.model, "fallback"

    def _initialize_default_model(self) -> None:
        """Initialize and fit a baseline model using cleaned historical dataset if available."""
        dataset_path = PROJECT_ROOT / "data" / "processed" / "posts_clean.parquet"
        if dataset_path.is_file():
            try:
                from src.ml.models.trainer import ViralyticsTrainer

                trainer = ViralyticsTrainer(models_dir=MODELS_DIR)
                df = pd.read_parquet(dataset_path)
                trainer.train_pipeline(df.head(100))
                if self.model_path.is_file():
                    self.model = joblib.load(self.model_path)
                    return
            except Exception:
                pass

        # Fallback synthetic fit to ensure predictor is always ready
        dummy_model = EngagementScoringModel()
        feat_dict = self.feature_extractor.extract_single(None, "Sample post", "IG")
        _, names = self.feature_extractor.to_flat_feature_vector(feat_dict)
        X_dummy = pd.DataFrame(
            [dict(zip(names, [0.0] * len(names), strict=True)) for _ in range(5)]
        )
        y_dummy = pd.Series([0.0, 1.0, -0.5, 0.5, 0.0])
        dummy_model.fit(X_dummy, y_dummy, feature_names=names)
        self.model = dummy_model

    def predict_video(
        self,
        video_path: str | Path | None = None,
        caption: str = "",
        platform: str = "IG",
        duration_s: float | None = None,
        published_at: str | None = None,
        include_features: bool = False,
        category_l0: str | None = None,
        category_l1: str | None = None,
        category_l2: str | None = None,
    ) -> dict[str, Any]:
        """Perform multimodal inference and generative optimization.

        ``include_features=True`` also returns ``_feature_vector`` /
        ``_feature_names`` (used by the serving drift monitor); the caller is
        expected to strip them from any public response.
        """
        # 1. Feature Extraction
        features = self.feature_extractor.extract_single(
            video_path=video_path,
            content=caption,
            platform=platform,
            duration_s=duration_s,
            published_at=published_at,
            extract_audio=True if video_path else False,
            category_l0=category_l0,
            category_l1=category_l1,
            category_l2=category_l2,
        )

        flat_vec, col_names = self.feature_extractor.to_flat_feature_vector(features)
        X_df = pd.DataFrame([dict(zip(col_names, flat_vec, strict=True))])

        # Apply PCA dimensionality reduction ONLY if the active model was
        # actually trained on PCA columns. A leftover minions_pca_clip.joblib
        # next to a non-PCA model would otherwise silently zero-fill every CLIP
        # feature via _prepare_input_matrix's reindex.
        active_model, model_used = self.get_model_for_platform(platform)
        model_feats = getattr(active_model, "feature_names_", []) or []
        expects_pca = any(str(c).startswith("clip_pca_") for c in model_feats)
        if (
            expects_pca
            and self.pca_transformer is not None
            and getattr(self.pca_transformer, "is_fitted", False)
        ):
            try:
                X_df = self.pca_transformer.transform(X_df)
            except Exception as exc:
                logger.warning("PCA transform failed during inference: %s", exc)

        # 2. Predictive Scoring (Platform-Specialized or Pooled)
        if active_model:
            pred_zscore = float(active_model.predict(X_df)[0])
            if hasattr(active_model, "predict_percentile"):
                pred_percentile = float(active_model.predict_percentile(X_df)[0])
            else:
                # Normal approximation for z-score to percentile
                from scipy.stats import norm

                pred_percentile = float(norm.cdf(pred_zscore) * 100.0)

            if hasattr(active_model, "predict_top_performer_prob"):
                top_prob = float(active_model.predict_top_performer_prob(X_df)[0])
            else:
                top_prob = float(1.0 if pred_zscore > 1.0 else (0.5 if pred_zscore > 0.0 else 0.1))
        else:
            pred_zscore = 0.0
            pred_percentile = 50.0
            top_prob = 0.2

        # 3. Generative Content Optimization
        hook_motion = float(features.get("hook_motion_score", 0.0) or 0.0)
        wpm = float(features.get("wpm", 0.0) or 0.0)
        has_speech_hook = bool(features.get("has_speech_hook", False))
        transcript = str(features.get("transcript", ""))

        recommendations = self.generative_optimizer.optimize_content(
            platform=platform,
            caption=caption,
            transcript=transcript,
            duration_s=duration_s or float(features.get("duration_s", 30.0) or 30.0),
            predicted_percentile=pred_percentile,
            hook_motion_score=hook_motion,
            wpm=wpm,
            has_speech_hook=has_speech_hook,
        )

        return {
            "platform": platform,
            "model_used": model_used,
            "predicted_engagement_zscore": round(pred_zscore, 3),
            "predicted_virality_percentile": round(pred_percentile, 1),
            "top_performer_probability": round(top_prob, 3),
            "signals": {
                "transcript": transcript,
                "speech_wpm": round(_as_num(wpm), 1),
                "has_speech_hook": has_speech_hook,
                "hook_motion_score": round(_as_num(hook_motion), 3),
                "scene_cuts": int(_as_num(features.get("scene_cut_count"))),
                "avg_brightness": round(_as_num(features.get("avg_brightness"), 128.0), 1),
                "avg_contrast": round(_as_num(features.get("avg_contrast"), 30.0), 1),
                "hashtag_count": int(_as_num(features.get("hashtag_count"))),
            },
            "recommendations": recommendations,
            **(
                {
                    "_feature_vector": flat_vec.tolist(),
                    "_feature_names": col_names,
                }
                if include_features
                else {}
            ),
        }
