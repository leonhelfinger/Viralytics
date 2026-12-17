"""Full Training and Comprehensive Validation Pipeline for Viralytics."""

from __future__ import annotations

import json
import time

import pandas as pd

from src.ml.config import ensure_ml_directories
from src.ml.evaluation.walk_forward import run_walk_forward_validation
from src.ml.models.trainer import ViralyticsTrainer
from utils.config import PROJECT_ROOT


def main() -> None:
    """Run feature extraction, training, and walk-forward evaluation."""
    ensure_ml_directories()
    t0 = time.time()
    data_path = PROJECT_ROOT / "data" / "processed" / "posts_clean.parquet"
    df_posts = pd.read_parquet(data_path)
    print(
        f"[1/4] Loaded dataset: {len(df_posts):,} rows across platforms {df_posts['platform'].value_counts().to_dict()}"
    )

    trainer = ViralyticsTrainer()

    # 1. Feature Extraction (Done once in memory, cached on disk)
    print(
        "[2/4] Extracting multimodal features (visual metadata from local MP4s + stable text hash)..."
    )
    from src.ml.targets.normalization import build_target_dataframe

    df_targets = build_target_dataframe(df_posts)
    df_features = trainer.feature_extractor.extract_dataframe(df_targets)
    print(
        f"      Extracted {len(df_features):,} feature vectors with {df_features.shape[1]} columns in {time.time() - t0:.1f}s."
    )

    # 2. Train Pooled Baseline (with stable hash fix + visual features)
    print("[3/4] Training pooled 80/10/10 model...")
    t_pool = time.time()
    pooled_res = trainer.train_pipeline(
        df_posts,
        time_decay_weight=False,
        df_features=df_features,
    )
    print(f"      Pooled Model trained in {time.time() - t_pool:.1f}s.")
    print("      Pooled Test Metrics:", json.dumps(pooled_res["test_metrics"], indent=2))

    # 3. Train Platform Models (FB, IG, TT, YT)
    print("[4/4] Training platform-specialized models with time-decayed sample weighting...")
    t_plat = time.time()
    plat_res = trainer.train_platform_models(
        df_posts,
        time_decay_weight=True,
        df_features=df_features,
    )
    print(f"      Platform models trained in {time.time() - t_plat:.1f}s.")
    for p, r in plat_res.items():
        print(f"      Platform {p} (N={r['samples']:,}):", json.dumps(r["test_metrics"], indent=2))

    # 4. Walk-Forward Backtesting
    print("[5/5] Executing expanding-window walk-forward backtest (2021 -> 2026)...")
    t_wf = time.time()
    wf_res = run_walk_forward_validation(
        df_posts,
        time_decay_weight=True,
        df_features=df_features,
    )
    print(f"      Walk-forward backtest completed in {time.time() - t_wf:.1f}s.")
    print("      Pooled Walk-Forward Metrics:", json.dumps(wf_res["pooled_metrics"], indent=2))

    print(f"\nAll tasks completed successfully in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
