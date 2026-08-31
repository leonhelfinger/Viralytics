"""Performance tracking at 24h, 48h, and 7d post-publishing."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd

from src.ml.config import FEEDBACK_DIR, ensure_ml_directories


class PredictionLogger:
    """Logs pre-publish predictions and metadata for downstream tracking."""

    def __init__(self, feedback_dir: Path | str | None = None) -> None:
        ensure_ml_directories()
        self.feedback_dir = Path(feedback_dir or FEEDBACK_DIR)
        self.feedback_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.feedback_dir / "predictions_log.parquet"

    def log_prediction(
        self,
        post_id: str,
        platform: str,
        predicted_zscore: float,
        predicted_percentile: float,
        caption: str = "",
        video_path: str | None = None,
    ) -> dict[str, Any]:
        """Log a new prediction."""
        record = {
            "post_id": post_id,
            "platform": platform,
            "predicted_zscore": predicted_zscore,
            "predicted_percentile": predicted_percentile,
            "caption": caption,
            "video_path": str(video_path) if video_path else None,
            "predicted_at": datetime.now(timezone.utc).isoformat(),
        }
        df_new = pd.DataFrame([record])

        if self.log_file.is_file():
            df_existing = pd.read_parquet(self.log_file)
            df_all = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df_all = df_new

        df_all.to_parquet(self.log_file, index=False)
        return record


class PerformanceTracker:
    """Ingests 24h/48h/7d actual metrics and reconciles against predictions."""

    def __init__(self, feedback_dir: Path | str | None = None) -> None:
        ensure_ml_directories()
        self.feedback_dir = Path(feedback_dir or FEEDBACK_DIR)
        self.feedback_dir.mkdir(parents=True, exist_ok=True)
        self.actuals_file = self.feedback_dir / "actuals_log.parquet"
        self.reconciliation_file = self.feedback_dir / "reconciliation.parquet"

    def record_actuals(
        self,
        post_id: str,
        platform: str,
        window_hours: int,
        views: int,
        likes: int = 0,
        comments: int = 0,
        shares: int = 0,
    ) -> dict[str, Any]:
        """Record post engagement at 24h, 48h, or 7-day checkpoint."""
        total_engagement = likes + comments + shares
        er = (total_engagement / max(1, views)) if views > 0 else 0.0

        record = {
            "post_id": post_id,
            "platform": platform,
            "window_hours": window_hours,
            "views": views,
            "likes": likes,
            "comments": comments,
            "shares": shares,
            "actual_engagement_rate": er,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        df_new = pd.DataFrame([record])

        if self.actuals_file.is_file():
            df_existing = pd.read_parquet(self.actuals_file)
            df_all = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df_all = df_new

        df_all.to_parquet(self.actuals_file, index=False)
        return record

    def reconcile_feedback(self) -> pd.DataFrame:
        """Join predictions with actuals to compute prediction error and residuals."""
        pred_file = self.feedback_dir / "predictions_log.parquet"
        if not pred_file.is_file() or not self.actuals_file.is_file():
            return pd.DataFrame()

        df_preds = pd.read_parquet(pred_file)
        df_acts = pd.read_parquet(self.actuals_file)

        # Merge on post_id and platform
        merged = pd.merge(df_acts, df_preds, on=["post_id", "platform"], how="inner")
        if merged.empty:
            return merged

        merged["residual"] = merged["actual_engagement_rate"] - merged["predicted_zscore"]
        merged["absolute_error"] = merged["residual"].abs()
        merged.to_parquet(self.reconciliation_file, index=False)
        return merged
