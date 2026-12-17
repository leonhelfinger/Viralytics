"""Build the serving drift-monitoring baseline from the TRAIN split of the feature matrix.

Computes, for the interpretable scalar features, a compact PSI baseline
(per-feature bucket edges + expected proportions) and writes it to
``data/ml/evaluation/drift_baseline.json``. The serving ``/api/v1/drift``
endpoint loads this file and compares recent predictions against it.

IMPORTANT: regenerate this file AFTER ``merge_audio_upgrade.py`` / the retrain,
because the matrix (and thus the training distribution) changes.

Usage:
    source .venv/bin/activate
    python scripts/build_drift_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.feedback.drift import DRIFT_MONITOR_FEATURES, build_psi_baseline  # noqa: E402
from src.ml.targets.normalization import build_target_dataframe  # noqa: E402
from utils.config import PROJECT_ROOT  # noqa: E402

MATRIX = PROJECT_ROOT / "data" / "ml" / "features" / "full_feature_matrix.parquet"
POSTS = PROJECT_ROOT / "data" / "processed" / "posts_clean.parquet"
OUT = PROJECT_ROOT / "data" / "ml" / "evaluation" / "drift_baseline.json"


def main() -> None:
    posts = pd.read_parquet(POSTS)
    matrix = pd.read_parquet(MATRIX)
    targets = build_target_dataframe(posts, normalize=False)

    tcols = [c for c in ["year", "platform", "is_labeled"] if c in targets.columns]
    feats = matrix[
        [
            c
            for c in matrix.columns
            if c not in {"url", "platform", "post_id", "media_id", "is_corrupt", "has_video"}
        ]
    ]
    merged = pd.concat(
        [feats.reset_index(drop=True), targets[tcols].reset_index(drop=True)], axis=1
    )
    labeled = merged[merged["is_labeled"].astype(bool)].sort_values("year").reset_index(drop=True)

    n_train = int(len(labeled) * 0.8)
    train = labeled.iloc[:n_train].reset_index(drop=True)

    features = [f for f in DRIFT_MONITOR_FEATURES if f in train.columns]
    baseline = build_psi_baseline(train, features)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(baseline), encoding="utf-8")
    print(f"Drift-Baseline geschrieben: {OUT}")
    print(f"  {len(baseline)} Features überwacht, Train-Split = {len(train):,} Zeilen")


if __name__ == "__main__":
    main()
