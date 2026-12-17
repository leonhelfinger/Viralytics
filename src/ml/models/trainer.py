"""End-to-end Viralytics Model Training Orchestrator with 80/10/10 Chronological Split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ml.config import (
    MODELS_DIR,
    PLATFORMS,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    ensure_ml_directories,
)
from src.ml.evaluation.backtesting import chronological_split_3way
from src.ml.evaluation.metrics import evaluate_predictions
from src.ml.features.pipeline import MultimodalFeatureExtractor
from src.ml.models.ranking import EngagementRankingModel
from src.ml.models.scoring import EngagementScoringModel
from src.ml.targets.normalization import build_target_dataframe, fit_apply_targets


def _build_cohort_id(df: pd.DataFrame, granularity: str = "quarter") -> pd.Series:
    """Build platform-year-quarter query cohort identifier for XGBRanker (ensuring >=20 items/group)."""
    plat = df["platform"].astype(str).str.upper()
    # Robust year handling: nullable Int64 columns contain pd.NA, which would
    # otherwise stringify to "<NA>" and corrupt every cohort id.
    if "year" in df.columns:
        year = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int).astype(str)
    else:
        year = pd.Series("2024", index=df.index)
    if "published_at" in df.columns:
        dt = pd.to_datetime(df["published_at"], errors="coerce")
        if granularity == "quarter":
            q = dt.dt.quarter.fillna(1).astype(int)
            return plat + "_" + year + "_Q" + q.astype(str)
        month = dt.dt.month.fillna(1).astype(int).apply(lambda m: f"{m:02d}")
        return plat + "_" + year + "_" + month
    return plat + "_" + year + "_Q1"


class ViralyticsTrainer:
    """Orchestrates end-to-end dataset preparation, feature extraction, 80/10/10 model fitting, and checkpointing."""

    def __init__(self, models_dir: Path | str | None = None) -> None:
        ensure_ml_directories()
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.feature_extractor = MultimodalFeatureExtractor()

    def train_pipeline(
        self,
        posts_df: pd.DataFrame,
        video_dir: Path | str | None = None,
        target_col: str = "target_er_zscore",
        train_ratio: float = TRAIN_RATIO,
        val_ratio: float = VAL_RATIO,
        test_ratio: float = TEST_RATIO,
        split_ratio: float | None = None,
        model_name: str = "minions_scoring_model",
        model_type: str = "scoring",  # "scoring" (HistGB regression) or "ranking" (XGBRanker LambdaMART)
        time_decay_weight: bool = False,
        time_decay_base: float = 0.95,
        df_features: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Execute full pooled training pipeline with 80/10/10 chronological split (Train/Val/Test)."""
        if split_ratio is not None:
            train_ratio = split_ratio
            rem = max(0.0, 1.0 - train_ratio)
            val_ratio = rem / 2.0
            test_ratio = rem / 2.0

        # 1. Target Engineering (row-local only; cross-row stats fitted on train below)
        df_targets = build_target_dataframe(posts_df, normalize=False)

        # 2. Multimodal Feature Extraction
        if df_features is None:
            df_features = self.feature_extractor.extract_dataframe(df_targets, video_dir=video_dir)

        # Align targets with features
        feature_cols = [c for c in df_features.columns if c not in ["url", "platform"]]
        raw_target_cols = [
            c
            for c in [
                "year",
                "published_at",
                "platform",
                "page",
                "views",
                "is_labeled",
                "target_er_log",
                "target_views_log",
            ]
            if c in df_targets.columns
        ]
        df_merged = pd.concat(
            [
                df_features[feature_cols].reset_index(drop=True),
                df_targets[raw_target_cols].reset_index(drop=True),
            ],
            axis=1,
        )

        # Drop unlabeled rows (missing engagement / non-positive views) before training
        n_before = len(df_merged)
        df_merged = df_merged[df_merged["target_er_log"].notna()].reset_index(drop=True)
        n_labeled = len(df_merged)

        # 3. 80 / 10 / 10 Chronological Time-Based Split
        train_df, val_df, test_df = chronological_split_3way(
            df_merged,
            time_col="year",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
        )

        # 3b. Fit cross-row normalization on TRAIN only (no lookahead), then apply.
        train_df, val_df, test_df = fit_apply_targets(train_df, val_df, test_df)

        X_train = train_df[feature_cols].copy()
        y_train = train_df[target_col].copy()

        X_val = val_df[feature_cols].copy()
        y_val = val_df[target_col].copy()

        X_test = test_df[feature_cols].copy()
        y_test = test_df[target_col].copy()

        # Optional time-decay sample weighting
        sample_weight = None
        if time_decay_weight and "year" in train_df.columns:
            max_year = float(train_df["year"].max())
            sample_weight = np.power(
                time_decay_base,
                np.maximum(0.0, max_year - train_df["year"].to_numpy(dtype=np.float32)),
            )

        # 4. Fit Model on Train Set (80%)
        if model_type == "ranking":
            cohort_train = _build_cohort_id(train_df)
            model = EngagementRankingModel()
            model.fit(
                X_train,
                y_train,
                cohort_ids=cohort_train,
                feature_names=feature_cols,
                sample_weight=sample_weight,
            )
        else:
            model = EngagementScoringModel()
            model.fit(X_train, y_train, feature_names=feature_cols, sample_weight=sample_weight)

        # 5. Evaluate on Validation Set (10%) & Holdout Test Set (10%)
        y_val_pred = model.predict(X_val)
        val_metrics = evaluate_predictions(y_true=y_val.to_numpy(), y_pred=y_val_pred)
        val_metrics["samples"] = len(X_val)

        y_test_pred = model.predict(X_test)
        test_metrics = evaluate_predictions(y_true=y_test.to_numpy(), y_pred=y_test_pred)
        test_metrics["samples"] = len(X_test)

        # 6. Save Model Artifacts & Checkpoints
        model_path = self.models_dir / f"{model_name}.joblib"
        model.save(model_path)

        meta_path = self.models_dir / f"{model_name}_metadata.json"
        meta = {
            "model_name": model_name,
            "model_type": model_type,
            "target_col": target_col,
            "split": {
                "strategy": "Chronological (Time-Based)",
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "train_samples": len(X_train),
                "val_samples": len(X_val),
                "test_samples": len(X_test),
                "total_samples": len(df_merged),
                "labeled_samples": n_labeled,
                "dropped_unlabeled": n_before - n_labeled,
            },
            "metrics": {
                "validation": val_metrics,
                "test": test_metrics,
            },
            "top_features": model.feature_importances(top_k=20),
            "feature_columns": feature_cols,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return {
            "status": "success",
            "model_path": str(model_path),
            "metadata_path": str(meta_path),
            "split": meta["split"],
            "metrics": test_metrics,
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "top_features": meta["top_features"],
            "df_features": df_features,
        }

    def train_platform_models(
        self,
        posts_df: pd.DataFrame,
        video_dir: Path | str | None = None,
        target_col: str = "target_er_zscore",
        train_ratio: float = TRAIN_RATIO,
        val_ratio: float = VAL_RATIO,
        test_ratio: float = TEST_RATIO,
        model_type: str = "scoring",
        time_decay_weight: bool = False,
        time_decay_base: float = 0.95,
        df_features: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Train separate specialized models per platform (FB, IG, TT, YT) with chronological splits."""
        # 1. Target Engineering (row-local only; cross-row stats fitted per platform on train)
        df_targets = build_target_dataframe(posts_df, normalize=False)

        # 2. Multimodal Feature Extraction
        if df_features is None:
            df_features = self.feature_extractor.extract_dataframe(df_targets, video_dir=video_dir)

        feature_cols = [c for c in df_features.columns if c not in ["url", "platform"]]
        raw_target_cols = [
            c
            for c in [
                "year",
                "published_at",
                "platform",
                "page",
                "views",
                "is_labeled",
                "target_er_log",
                "target_views_log",
            ]
            if c in df_targets.columns
        ]
        df_merged = pd.concat(
            [
                df_features[feature_cols].reset_index(drop=True),
                df_targets[raw_target_cols].reset_index(drop=True),
            ],
            axis=1,
        )

        # Drop unlabeled rows (missing engagement / non-positive views) before training
        df_merged = df_merged[df_merged["target_er_log"].notna()].reset_index(drop=True)

        platform_results = {}
        for plat in PLATFORMS:
            df_plat = df_merged[df_merged["platform"].str.upper() == plat.upper()].copy()
            if len(df_plat) < 10:
                continue

            train_df, val_df, test_df = chronological_split_3way(
                df_plat,
                time_col="year",
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
            )

            # Fit cross-row normalization on THIS platform's train only (no lookahead).
            train_df, val_df, test_df = fit_apply_targets(train_df, val_df, test_df)

            X_train = train_df[feature_cols].copy()
            y_train = train_df[target_col].copy()

            X_val = val_df[feature_cols].copy()
            y_val = val_df[target_col].copy()

            X_test = test_df[feature_cols].copy()
            y_test = test_df[target_col].copy()

            sample_weight = None
            if time_decay_weight and "year" in train_df.columns:
                max_year = float(train_df["year"].max())
                sample_weight = np.power(
                    time_decay_base,
                    np.maximum(0.0, max_year - train_df["year"].to_numpy(dtype=np.float32)),
                )

            if model_type == "ranking":
                cohort_plat = _build_cohort_id(train_df)
                model = EngagementRankingModel()
                model.fit(
                    X_train,
                    y_train,
                    cohort_ids=cohort_plat,
                    feature_names=feature_cols,
                    sample_weight=sample_weight,
                )
            else:
                model = EngagementScoringModel()
                model.fit(X_train, y_train, feature_names=feature_cols, sample_weight=sample_weight)

            y_val_pred = model.predict(X_val)
            val_metrics = evaluate_predictions(y_true=y_val.to_numpy(), y_pred=y_val_pred)
            val_metrics["samples"] = len(X_val)

            y_test_pred = model.predict(X_test)
            test_metrics = evaluate_predictions(y_true=y_test.to_numpy(), y_pred=y_test_pred)
            test_metrics["samples"] = len(X_test)

            plat_model_name = f"minions_scoring_model_{plat.upper()}"
            model_path = self.models_dir / f"{plat_model_name}.joblib"
            model.save(model_path)

            meta_path = self.models_dir / f"{plat_model_name}_metadata.json"
            meta = {
                "model_name": plat_model_name,
                "platform": plat.upper(),
                "model_type": model_type,
                "target_col": target_col,
                "split": {
                    "strategy": "Chronological (Time-Based)",
                    "train_ratio": train_ratio,
                    "val_ratio": val_ratio,
                    "test_ratio": test_ratio,
                    "train_samples": len(X_train),
                    "val_samples": len(X_val),
                    "test_samples": len(X_test),
                    "total_samples": len(df_plat),
                    "labeled_samples": len(df_plat),
                },
                "metrics": {
                    "validation": val_metrics,
                    "test": test_metrics,
                },
                "top_features": model.feature_importances(top_k=20),
                "feature_columns": feature_cols,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            platform_results[plat.upper()] = {
                "model_path": str(model_path),
                "metadata_path": str(meta_path),
                "validation_metrics": val_metrics,
                "test_metrics": test_metrics,
                "top_features": meta["top_features"],
                "samples": len(df_plat),
            }

        return platform_results

    def train_all(
        self,
        posts_df: pd.DataFrame,
        video_dir: Path | str | None = None,
        target_col: str = "target_er_zscore",
        model_type: str = "scoring",
        time_decay_weight: bool = False,
        df_features: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Train both pooled model and all platform-specific models."""
        df_targets = build_target_dataframe(posts_df, normalize=False)
        if df_features is None:
            df_features = self.feature_extractor.extract_dataframe(df_targets, video_dir=video_dir)

        pooled = self.train_pipeline(
            posts_df,
            video_dir=video_dir,
            target_col=target_col,
            model_type=model_type,
            time_decay_weight=time_decay_weight,
            df_features=df_features,
        )
        platforms = self.train_platform_models(
            posts_df,
            video_dir=video_dir,
            target_col=target_col,
            model_type=model_type,
            time_decay_weight=time_decay_weight,
            df_features=df_features,
        )
        return {
            "pooled": pooled,
            "platforms": platforms,
            "df_features": df_features,
        }
