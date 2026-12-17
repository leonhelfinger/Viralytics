"""Data & Concept Drift detection (PSI & KS-test) and Automated Retraining triggers."""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.ml.config import KS_ALPHA, PSI_DRIFT_THRESHOLD

# Interpretable scalar features monitored for drift at serving time. Embedding
# columns are deliberately excluded (drift in a single CLIP dimension is not
# actionable); these 40 scalars are the ones a human can read and act on.
DRIFT_MONITOR_FEATURES = [
    "hook_motion_score",
    "hook_visual_intensity",
    "scene_cut_count",
    "avg_brightness",
    "avg_contrast",
    "frame_count_sampled",
    "duration_s",
    "has_audio",
    "has_speech_hook",
    "has_transcript",
    "transcript_word_count",
    "wpm",
    "speech_fraction",
    "rms_energy_mean",
    "rms_energy_std",
    "hook_rms_energy",
    "audio_dynamics_db",
    "audio_duration_s",
    "char_count",
    "word_count",
    "sentence_count",
    "emoji_count",
    "hashtag_count",
    "mention_count",
    "url_count",
    "question_mark_count",
    "exclamation_count",
    "has_cta_flag",
    "uppercase_ratio",
    "readability_fog",
    "sentiment_score",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "platform_fb",
    "platform_ig",
    "platform_tt",
    "platform_yt",
]


def compute_psi(
    expected: np.ndarray | list[float],
    actual: np.ndarray | list[float],
    num_buckets: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between baseline and current distributions."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)

    if len(exp) == 0 or len(act) == 0:
        return 0.0

    # Degenerate baselines (constant or near-constant) cannot produce valid
    # quantile buckets: np.histogram would receive duplicate bin edges, which
    # numpy rejects or silently turns into garbage. Compare point masses instead.
    if np.ptp(exp) < 1e-12:
        if np.ptp(act) < 1e-12:
            return 0.0 if abs(exp[0] - act[0]) < 1e-12 else 1.0
        return 1.0

    # Define quantile buckets from baseline
    quantiles = np.linspace(0, 100, num_buckets + 1)
    bucket_edges = np.percentile(exp, quantiles)
    bucket_edges[0] -= 1e-5
    bucket_edges[-1] += 1e-5
    # Guard against duplicate edges on highly skewed baselines.
    bucket_edges = np.unique(bucket_edges)
    if len(bucket_edges) < 2:
        return 1.0 if np.ptp(act) > 1e-12 else 0.0

    # Count counts in buckets
    exp_counts, _ = np.histogram(exp, bins=bucket_edges)
    act_counts, _ = np.histogram(act, bins=bucket_edges)

    # Convert to proportions with smoothing epsilon
    eps = 1e-4
    exp_pct = (exp_counts / len(exp)) + eps
    act_pct = (act_counts / len(act)) + eps

    # Normalize back to 1
    exp_pct /= np.sum(exp_pct)
    act_pct /= np.sum(act_pct)

    psi_value = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(max(0.0, psi_value))


def detect_feature_drift(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] | None = None,
    psi_threshold: float = PSI_DRIFT_THRESHOLD,
    ks_alpha: float = KS_ALPHA,
) -> dict[str, Any]:
    """Detect distribution shifts across multimodal features using PSI and Kolmogorov-Smirnov tests."""
    numeric_cols = features or [
        c for c in baseline_df.select_dtypes(include=[np.number]).columns if c in current_df.columns
    ]

    drift_report = {}
    drifted_features = []

    for col in numeric_cols:
        b_vals = baseline_df[col].dropna().to_numpy()
        c_vals = current_df[col].dropna().to_numpy()

        if len(b_vals) < 5 or len(c_vals) < 5:
            continue

        psi = compute_psi(b_vals, c_vals)
        ks_stat, p_value = ks_2samp(b_vals, c_vals)

        # Standard industry drift criterion: PSI >= 0.25 or significant distribution divergence
        is_drifted = bool(psi >= psi_threshold or (psi >= 0.10 and p_value < ks_alpha))
        if is_drifted:
            drifted_features.append(col)

        drift_report[col] = {
            "psi": round(psi, 4),
            "ks_statistic": round(float(ks_stat), 4),
            "ks_p_value": round(float(p_value), 4),
            "is_drifted": is_drifted,
        }

    return {
        "num_features_evaluated": len(numeric_cols),
        "drifted_features_count": len(drifted_features),
        "drifted_features": drifted_features,
        "features_detail": drift_report,
    }


def check_retraining_trigger(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    reconciliation_df: pd.DataFrame | None = None,
    max_mae_drift: float = 0.5,
    psi_threshold: float = PSI_DRIFT_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate whether model retraining is required due to data drift or performance degradation."""
    reasons = []

    # 1. Feature Drift Check
    feature_drift = detect_feature_drift(baseline_df, current_df, psi_threshold=psi_threshold)
    if feature_drift["drifted_features_count"] > 0:
        drift_pct = feature_drift["drifted_features_count"] / max(
            1, feature_drift["num_features_evaluated"]
        )
        if drift_pct >= 0.20:
            reasons.append(
                f"Severe feature drift detected in {feature_drift['drifted_features_count']} features ({drift_pct * 100:.1f}%)."
            )

    # 2. Performance Degradation Check
    if (
        reconciliation_df is not None
        and not reconciliation_df.empty
        and "absolute_error" in reconciliation_df.columns
    ):
        mean_mae = float(reconciliation_df["absolute_error"].mean())
        if mean_mae > max_mae_drift:
            reasons.append(
                f"Inference MAE ({mean_mae:.3f}) exceeded error threshold ({max_mae_drift:.3f})."
            )

    retrain_required = len(reasons) > 0
    return {
        "retrain_required": retrain_required,
        "triggers_fired": reasons,
        "feature_drift_summary": feature_drift,
    }


def _psi_edges_and_expected(
    exp: np.ndarray, num_buckets: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Precompute PSI bucket edges and expected proportions from a baseline array."""
    quantiles = np.linspace(0, 100, num_buckets + 1)
    edges = np.percentile(exp, quantiles).astype(np.float64)
    edges[0] -= 1e-5
    edges[-1] += 1e-5
    edges = np.unique(edges)
    if len(edges) < 2:
        return None, None
    exp_counts, _ = np.histogram(exp, bins=edges)
    eps = 1e-4
    exp_pct = (exp_counts / len(exp)) + eps
    exp_pct /= np.sum(exp_pct)
    return edges, exp_pct


def build_psi_baseline(
    df: pd.DataFrame,
    features: list[str] | None = None,
    num_buckets: int = 10,
) -> dict[str, Any]:
    """Build a compact PSI baseline (per-feature edges + expected proportions).

    This is a small JSON-safe artifact that lets serving compute drift against
    the training distribution WITHOUT shipping the full training matrix.
    """
    feats = features or DRIFT_MONITOR_FEATURES
    baseline: dict[str, Any] = {}
    for col in feats:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if len(vals) < 5:
            continue
        if np.ptp(vals) < 1e-12:
            baseline[col] = {"degenerate": True, "value": float(vals[0])}
            continue
        edges, expected = _psi_edges_and_expected(vals, num_buckets)
        if edges is None:
            continue
        baseline[col] = {"edges": edges.tolist(), "expected": expected.tolist()}
    return baseline


def compute_psi_from_baseline(
    actual: np.ndarray | list[float],
    edges: list[float],
    expected: list[float],
) -> float:
    """Compute PSI of ``actual`` against a precomputed baseline (edges + expected)."""
    act = np.asarray(actual, dtype=np.float64)
    act = act[~np.isnan(act)]
    if len(act) == 0:
        return 0.0
    e = np.asarray(edges, dtype=np.float64)
    exp_pct = np.asarray(expected, dtype=np.float64)
    act_counts, _ = np.histogram(act, bins=e)
    eps = 1e-4
    act_pct = (act_counts / len(act)) + eps
    act_pct /= np.sum(act_pct)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


class PredictionDriftMonitor:
    """Thread-safe drift monitor for a single serving instance.

    Holds a compact PSI baseline (see ``build_psi_baseline``) and a bounded
    rolling window of recent prediction feature vectors. ``status()`` reports,
    per monitored feature, the PSI between the recent window and the baseline
    plus a retraining trigger when a large share of features have drifted.

    NOTE: the rolling window is in-memory and per-instance. For cross-instance
    aggregation, persist ``record`` payloads to GCS/DB (out of scope here).
    """

    def __init__(self, baseline_path: str | Path | None = None, window_size: int = 500) -> None:
        self.window_size = window_size
        self.baseline: dict[str, Any] = {}
        self._feature_names: list[str] = []
        self._recent: deque[np.ndarray] = deque(maxlen=window_size)
        self._lock = threading.Lock()
        self._cached_feature_names: list[str] | None = None
        self._cached_indices: np.ndarray | None = None
        if baseline_path:
            self.load_baseline(baseline_path)

    def load_baseline(self, path: str | Path) -> None:
        """Load a JSON PSI baseline and invalidate cached feature indexing."""
        with open(path, encoding="utf-8") as f:
            self.baseline = json.load(f)
        self._feature_names = list(self.baseline.keys())
        self._cached_feature_names = None
        self._cached_indices = None

    @property
    def is_ready(self) -> bool:
        """Return whether a drift baseline has been loaded."""
        return bool(self.baseline)

    def record(self, feature_names: list[str], feature_vector: np.ndarray) -> None:
        """Record one prediction's feature vector (kept aligned to feature names)."""
        if not self.baseline:
            return

        # Perf: Cache index map for identical feature_names schemas across requests,
        # avoiding per-request dict construction and Python string loop overhead.
        # Lock protects shared cache and rolling window in thread-safe serving contexts.
        with self._lock:
            if self._cached_feature_names != feature_names:
                name_to_idx = {n: i for i, n in enumerate(feature_names)}
                self._cached_indices = np.array(
                    [name_to_idx.get(f, -1) for f in self._feature_names], dtype=np.int64
                )
                self._cached_feature_names = list(feature_names)
            indices = self._cached_indices

            valid_mask = indices >= 0
            vals = np.full(len(self._feature_names), np.nan, dtype=np.float64)
            if valid_mask.any():
                vals[valid_mask] = np.asarray(feature_vector, dtype=np.float64)[indices[valid_mask]]

            self._recent.append(vals)

    def status(
        self, psi_threshold: float = PSI_DRIFT_THRESHOLD, min_samples: int = 100
    ) -> dict[str, Any]:
        """Return current drift status vs. the baseline.

        ``min_samples`` guards against noisy PSI on tiny windows: PSI variance
        is large below ~100 samples, so we refuse to report drift until the
        rolling window has enough spread.
        """
        with self._lock:
            n = len(self._recent)
            if not self.baseline:
                return {"available": False, "reason": "no baseline loaded", "samples": n}
            if n < min_samples:
                return {
                    "available": False,
                    "reason": f"insufficient samples ({n} < {min_samples})",
                    "samples": n,
                }

            recent = np.vstack(list(self._recent))
            drifted: list[str] = []
            details: dict[str, float] = {}
            for j, feat in enumerate(self._feature_names):
                entry = self.baseline[feat]
                col = recent[:, j]
                col = col[~np.isnan(col)]
                if len(col) < min_samples:
                    continue
                if entry.get("degenerate"):
                    psi = 0.0 if np.allclose(col, entry["value"], atol=1e-9) else 1.0
                else:
                    psi = compute_psi_from_baseline(col, entry["edges"], entry["expected"])
                details[feat] = round(psi, 4)
                if psi >= psi_threshold:
                    drifted.append(feat)

            drift_pct = len(drifted) / max(1, len(details))
            return {
                "available": True,
                "samples": n,
                "window_size": self.window_size,
                "psi_threshold": psi_threshold,
                "num_features_monitored": len(details),
                "drifted_features_count": len(drifted),
                "drift_share": round(drift_pct, 4),
                "retrain_recommended": bool(drift_pct >= 0.20),
                "top_drifted": sorted(details.items(), key=lambda kv: kv[1], reverse=True)[:10],
                "drifted_features": drifted,
            }
