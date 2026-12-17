"""Target metric computation (Engagement Rate, Virality Score, Retention Proxy)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_engagement_rate(
    views: pd.Series | np.ndarray | float,
    likes: pd.Series | np.ndarray | float = 0.0,
    comments: pd.Series | np.ndarray | float = 0.0,
    shares: pd.Series | np.ndarray | float = 0.0,
    total_engagement: pd.Series | np.ndarray | float | None = None,
) -> pd.Series | np.ndarray | float:
    """Compute Engagement Rate = (Likes + Comments + Shares) / Views or Total Engagement / Views."""
    if total_engagement is not None:
        num = np.asarray(total_engagement, dtype=np.float64)
    else:
        num = (
            np.asarray(likes, dtype=np.float64)
            + np.asarray(comments, dtype=np.float64)
            + np.asarray(shares, dtype=np.float64)
        )

    den = np.asarray(views, dtype=np.float64)
    valid_mask = den > 0
    er = np.zeros_like(den, dtype=np.float64)
    np.divide(num, den, out=er, where=valid_mask)

    if isinstance(views, pd.Series):
        return pd.Series(er, index=views.index, dtype="float64")
    return er if isinstance(views, np.ndarray) else float(er)


def compute_virality_score(
    views: pd.Series | np.ndarray | float,
    platform_avg_views: pd.Series | np.ndarray | float = 1000.0,
) -> pd.Series | np.ndarray | float:
    """Compute Virality Score = Views / Platform Average Views."""
    v = np.asarray(views, dtype=np.float64)
    avg = np.asarray(platform_avg_views, dtype=np.float64)
    valid_mask = avg > 0
    score = np.zeros_like(v, dtype=np.float64)
    np.divide(v, avg, out=score, where=valid_mask)

    if isinstance(views, pd.Series):
        return pd.Series(score, index=views.index, dtype="float64")
    return score if isinstance(views, np.ndarray) else float(score)


def compute_retention_proxy(
    hours: pd.Series | np.ndarray | float,
    views: pd.Series | np.ndarray | float,
    duration_s: pd.Series | np.ndarray | float = 30.0,
) -> pd.Series | np.ndarray | float:
    """Compute Retention Proxy = Watch Time Seconds / (Views * Duration Seconds).

    Represents the estimated average completion/replay ratio of the short-form video.
    """
    total_watch_seconds = np.asarray(hours, dtype=np.float64) * 3600.0
    expected_full_watch_seconds = np.asarray(views, dtype=np.float64) * np.asarray(
        duration_s, dtype=np.float64
    )

    valid_mask = expected_full_watch_seconds > 0
    retention = np.zeros_like(total_watch_seconds, dtype=np.float64)
    np.divide(total_watch_seconds, expected_full_watch_seconds, out=retention, where=valid_mask)

    if isinstance(hours, pd.Series):
        return pd.Series(retention, index=hours.index, dtype="float64")
    return retention if isinstance(hours, np.ndarray) else float(retention)
