"""Target engineering and cross-platform metric normalization package."""

from __future__ import annotations

from src.ml.targets.metrics import (
    compute_engagement_rate,
    compute_retention_proxy,
    compute_virality_score,
)
from src.ml.targets.normalization import (
    build_target_dataframe,
    log_transform_series,
    percentile_rank_target,
    z_score_by_group,
)

__all__ = [
    "compute_engagement_rate",
    "compute_virality_score",
    "compute_retention_proxy",
    "log_transform_series",
    "z_score_by_group",
    "percentile_rank_target",
    "build_target_dataframe",
]
