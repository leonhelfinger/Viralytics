"""Target normalization: Log-transforms, platform/account Z-scores, and percentile ranking.

Leakage-safe design
-------------------
Cross-row statistics (z-score mean/std, percentile reference distribution, and
per-platform mean views) MUST be fitted on the training split only and then
applied to validation/test. Computing them over the full dataset before a
chronological split leaks future information into every label.

This module therefore splits the work in two:

* ``build_target_dataframe(..., normalize=False)`` — computes only per-row
  targets (engagement_rate, logs, retention proxy). No cross-row lookahead.
* ``fit_target_normalization(train_df)`` / ``apply_target_normalization(df, ref)``
  — fit the cross-row statistics on the training rows, then apply them.

``build_target_dataframe(df)`` with its defaults still fits and applies on the
*input* frame (single-shot convenience) — callers that do a chronological split
must pass ``normalize=False`` and use the explicit fit/apply flow.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.ml.config import LOG_EPSILON, MIN_VIEWS_THRESHOLD
from src.ml.targets.metrics import (
    compute_retention_proxy,
    compute_virality_score,
)


def log_transform_series(s: pd.Series, epsilon: float = LOG_EPSILON) -> pd.Series:
    """Apply log10(x + epsilon) transform to suppress extreme viral outliers.

    NaN values are preserved (they represent missing/unknown data and must NOT
    be silently treated as zero engagement).
    """
    arr = pd.to_numeric(s, errors="coerce").clip(lower=0.0)
    return np.log10(arr + epsilon)


def _group_keys(df: pd.DataFrame) -> list[str]:
    """Platform (+ account/page) grouping used for z-score calibration."""
    keys = ["platform"]
    if "page" in df.columns and df["page"].nunique() > 1:
        keys.append("page")
    return keys


def _fit_zscore_stats(
    df: pd.DataFrame,
    target_col: str,
    group_cols: list[str],
    shrinkage_lambda: float = 5.0,
    min_samples: int = 5,
) -> dict[str, Any]:
    """Fit Bayesian-shrunken per-group z-score statistics (mean/std) on ``df``.

    Mirrors the historical ``z_score_by_group`` math so that fitting on the full
    dataset yields identical results, while fitting on train-only removes lookahead.
    """
    if isinstance(group_cols, str):
        group_cols = [group_cols]

    s = pd.to_numeric(df[target_col], errors="coerce")

    # Prior statistics: platform-level when grouping goes beyond platform, else global.
    use_platform_prior = ("platform" in df.columns) and (group_cols != ["platform"])
    if use_platform_prior:
        pg = df.groupby("platform")[target_col]
        prior_mean = pg.mean().to_dict()
        prior_std = pg.std().fillna(1.0).replace(0.0, 1.0).to_dict()
    else:
        gm = float(s.mean()) if s.notna().any() else 0.0
        gs = s.std()
        gs = float(gs) if (pd.notna(gs) and gs > 1e-6) else 1.0
        prior_mean = {"__global__": gm}
        prior_std = {"__global__": gs}

    g = df.groupby(group_cols)[target_col].agg(["count", "mean", "std"])
    g["std"] = g["std"].fillna(0.0)

    lam = float(shrinkage_lambda)
    stats: dict[tuple, tuple[float, float]] = {}
    for idx, row in g.iterrows():
        key = idx if isinstance(idx, tuple) else (idx,)
        plat = key[0]
        n = float(row["count"])
        mu_g = float(row["mean"])
        s_g = float(row["std"])

        if use_platform_prior:
            mu_p = prior_mean.get(plat, prior_mean.get("__global__", 0.0))
            s_p = prior_std.get(plat, 1.0)
        else:
            mu_p = prior_mean["__global__"]
            s_p = prior_std["__global__"]

        reg_mean = (n * mu_g + lam * mu_p) / (n + lam)
        dof = max(0.0, n - 1.0)
        reg_var = (dof * (s_g**2) + lam * (s_p**2)) / (dof + lam)
        reg_std = math.sqrt(max(1e-4, reg_var))

        # Fallback to prior std if group is tiny or has ~0 variance.
        if (n < min_samples) or (s_g < 1e-6):
            reg_std = max(reg_std, s_p)

        stats[key] = (reg_mean, reg_std)

    return {
        "target_col": target_col,
        "group_cols": group_cols,
        "use_platform_prior": use_platform_prior,
        "prior_mean": prior_mean,
        "prior_std": prior_std,
        "stats": stats,
    }


def _apply_zscore(df: pd.DataFrame, zref: dict[str, Any]) -> pd.Series:
    """Apply fitted z-score statistics to ``df`` (with prior fallback for unseen groups)."""
    s = pd.to_numeric(df[zref["target_col"]], errors="coerce").to_numpy(dtype=np.float64)
    keys = list(df[zref["group_cols"]].itertuples(index=False, name=None))
    out = np.full(len(df), np.nan)

    stats = zref["stats"]
    for i, k in enumerate(keys):
        if np.isnan(s[i]):
            continue
        st = stats.get(k)
        if st is None:
            plat = k[0] if isinstance(k, tuple) else k
            if zref["use_platform_prior"]:
                mu = zref["prior_mean"].get(plat, zref["prior_mean"].get("__global__", 0.0))
                sd = zref["prior_std"].get(plat, 1.0)
            else:
                mu = zref["prior_mean"]["__global__"]
                sd = zref["prior_std"]["__global__"]
        else:
            mu, sd = st
        out[i] = (s[i] - mu) / max(1e-4, sd)

    return pd.Series(out, index=df.index, dtype="float64")


def z_score_by_group(
    df: pd.DataFrame,
    target_col: str,
    group_cols: list[str] | str = "platform",
    shrinkage_lambda: float = 5.0,
    min_samples: int = 5,
) -> pd.Series:
    """Fit + apply z-score on the SAME frame (single-shot convenience).

    For chronological splits use ``fit_target_normalization`` + ``apply_target_normalization``
    so the statistics are fitted on train only.
    """
    if isinstance(group_cols, str):
        group_cols = [group_cols]
    zref = _fit_zscore_stats(df, target_col, group_cols, shrinkage_lambda, min_samples)
    return _apply_zscore(df, zref)


def _percentile_rank(v: float, ref: np.ndarray) -> float:
    """Percentile of ``v`` within reference distribution ``ref`` (pandas-average-rank semantics).

    Values outside the reference range are clamped to [0, 100] — a test value
    above the fitted maximum is the 100th percentile, one below the minimum the 0th.
    """
    if np.isnan(v) or len(ref) == 0:
        return np.nan
    pos_less = int(np.searchsorted(ref, v, side="left"))
    pos_eq = int(np.searchsorted(ref, v, side="right")) - pos_less
    avg_rank = pos_less + (pos_eq + 1) / 2.0
    pct = avg_rank / len(ref) * 100.0
    return min(100.0, max(0.0, pct))


def percentile_rank_target(
    df: pd.DataFrame,
    target_col: str,
    group_cols: list[str] | str = "platform",
) -> pd.Series:
    """Compute percentile rank [0.0 - 100.0] within groups (single-shot convenience)."""
    if isinstance(group_cols, str):
        group_cols = [group_cols]
    pct = df.groupby(group_cols)[target_col].rank(pct=True, method="average") * 100.0
    return pct


def fit_target_normalization(df: pd.DataFrame) -> dict[str, Any]:
    """Fit all cross-row target statistics on a TRAIN subset (no lookahead)."""
    group_keys = _group_keys(df)
    z_er = _fit_zscore_stats(df, "target_er_log", group_keys)
    z_views = _fit_zscore_stats(df, "target_views_log", group_keys)

    # Percentile reference: the fitted engagement z-score distribution per platform.
    tmp = pd.DataFrame(
        {
            "platform": df["platform"],
            "z": _apply_zscore(df, z_er),
        }
    )
    pct_ref: dict[str, np.ndarray] = {}
    for plat, grp in tmp.groupby("platform"):
        arr = grp["z"].dropna().to_numpy(dtype=np.float64)
        pct_ref[str(plat)] = np.sort(arr)

    # Per-platform mean views (over positive views) for virality_score.
    plat_views = df.groupby("platform")["views"].apply(lambda x: x[x > 0].mean())
    plat_views = plat_views.replace(0.0, np.nan).fillna(1000.0)

    return {
        "z_er": z_er,
        "z_views": z_views,
        "pct_ref": pct_ref,
        "platform_mean_views": {str(k): float(v) for k, v in plat_views.items()},
    }


def apply_target_normalization(df: pd.DataFrame, ref: dict[str, Any]) -> pd.DataFrame:
    """Apply fitted target statistics to ``df`` (train, val, or test)."""
    out = df.copy()
    out["target_er_zscore"] = _apply_zscore(out, ref["z_er"])
    out["target_virality_zscore"] = _apply_zscore(out, ref["z_views"])

    # Percentile of each row's z-score within its platform's fitted distribution.
    pct = pd.Series(np.nan, index=out.index, dtype="float64")
    for plat, ref_arr in ref["pct_ref"].items():
        mask = out["platform"].astype(str) == plat
        if not mask.any() or len(ref_arr) == 0:
            continue
        vals = out.loc[mask, "target_er_zscore"].to_numpy(dtype=np.float64)
        pct.loc[mask] = [_percentile_rank(v, ref_arr) for v in vals]
    out["target_engagement_percentile"] = pct
    out["is_top_performer"] = (pct >= 80.0).astype(int)

    # Virality score using the fitted per-platform mean views (no lookahead).
    views = pd.to_numeric(out["views"], errors="coerce")
    if "is_labeled" in out.columns:
        views = views.where(out["is_labeled"].astype(bool))
    out["virality_score"] = compute_virality_score(
        views=views,
        platform_avg_views=out["platform"].map(ref["platform_mean_views"]).fillna(1000.0),
    )
    return out


def fit_apply_targets(
    train_df: pd.DataFrame,
    *apply_dfs: pd.DataFrame,
) -> list[pd.DataFrame]:
    """Fit cross-row target statistics on ``train_df`` and apply to all frames.

    Returns ``[train_normed, *apply_dfs_normed]`` in the same order.
    ``train_df`` and each applied frame must already contain the raw columns
    (``platform``, ``page``, ``views``, ``is_labeled``, ``target_er_log``,
    ``target_views_log``) so the statistics can be fitted and applied.
    """
    ref = fit_target_normalization(train_df)
    return [apply_target_normalization(d, ref) for d in (train_df, *apply_dfs)]


def build_target_dataframe(
    df: pd.DataFrame,
    min_views: int = MIN_VIEWS_THRESHOLD,
    normalize: bool = True,
    normalization_ref: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Construct per-row raw targets and (optionally) normalized labels.

    Rows with missing (NaN) engagement or non-positive views are treated as
    UNLABELED: their engagement rate and z-score targets are NaN (not a
    fabricated 0.0), and they are flagged via ``is_labeled``.

    With ``normalize=False`` only row-local targets are produced (no cross-row
    lookahead). Callers that split chronologically must then call
    ``fit_target_normalization`` on the train split and
    ``apply_target_normalization`` on each split.
    """
    out = df.copy()

    views = (
        pd.to_numeric(out["views"], errors="coerce")
        if "views" in out.columns
        else pd.Series(np.nan, index=out.index)
    )
    hours = (
        pd.to_numeric(out["hours"], errors="coerce").fillna(0.0)
        if "hours" in out.columns
        else pd.Series(0.0, index=out.index)
    )
    duration_s = (
        pd.to_numeric(out["duration_s"], errors="coerce").fillna(30.0)
        if "duration_s" in out.columns
        else pd.Series(30.0, index=out.index)
    )

    if "engagement" in out.columns:
        engagement = pd.to_numeric(out["engagement"], errors="coerce")
    else:
        eng_parts = [
            pd.to_numeric(out[col], errors="coerce")
            for col in ["likes", "comments", "shares", "saves"]
            if col in out.columns
        ]
        engagement = sum(eng_parts) if eng_parts else pd.Series(np.nan, index=out.index)

    labeled = engagement.notna() & views.notna() & (views > 0)
    out["is_labeled"] = labeled.astype(int)

    # Row-local base targets (no cross-row statistics here).
    engagement_rate = pd.Series(np.nan, index=out.index, dtype="float64")
    engagement_rate[labeled] = (engagement[labeled] / views[labeled]).astype("float64")
    out["engagement_rate"] = engagement_rate
    out["retention_proxy"] = compute_retention_proxy(
        hours=hours, views=views, duration_s=duration_s
    )
    out["target_views_log"] = log_transform_series(views)
    out["target_engagement_log"] = log_transform_series(engagement)
    out["target_er_log"] = log_transform_series(out["engagement_rate"] * 100.0)

    if normalize:
        ref = normalization_ref if normalization_ref is not None else fit_target_normalization(out)
        out = apply_target_normalization(out, ref)

    return out
