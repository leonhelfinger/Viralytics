"""Re-train FB/TT XGBRanker platform models with crash-safe serialization.

Fixes the macOS-ARM64 OpenMP segfault (see src/ml/models/ranking.py) and the
broken bytearray-in-pickle format that made the previous FB/TT artifacts
unloadable. Uses the exact same c3 features / quarterly cohorts / chronological
80/10/10 split as scripts/train_full_scale_multimodal.py (config 4).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from src.ml.evaluation.backtesting import chronological_split_3way
from src.ml.evaluation.metrics import evaluate_predictions
from src.ml.features.pca import CLIPPCATransformer
from src.ml.models.ranking import EngagementRankingModel
from src.ml.models.trainer import _build_cohort_id
from src.ml.targets.normalization import build_target_dataframe, fit_apply_targets
from utils.config import PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "data" / "ml" / "models"
FULL_FEATURES_PATH = PROJECT_ROOT / "data" / "ml" / "features" / "full_feature_matrix.parquet"
TEXT_PREFIXES = (
    "char_",
    "word_",
    "sentence_",
    "emoji_",
    "hashtag_",
    "mention_",
    "url_",
    "question_",
    "exclamation_",
    "has_cta_",
    "uppercase_",
    "readability_",
    "sentiment_",
    "is_weekend",
    "hour_",
    "day_of_week_",
    "platform_",
    "post_age_",
    "category_l0_",
    "category_l1_",
    "category_l2_",
    "has_published_at",
    "text_embedding_",
)
VISUAL_SCALARS = [
    "hook_motion_score",
    "hook_visual_intensity",
    "scene_cut_count",
    "avg_brightness",
    "avg_contrast",
    "frame_count_sampled",
    "duration_s",
]
AUDIO_SCALARS = [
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
]


def build_c3_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Return (train, test, labels, cohort, feature_names) for the c3 feature set."""
    posts = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "posts_clean.parquet")
    targets = build_target_dataframe(posts, normalize=False)
    feats = pd.read_parquet(FULL_FEATURES_PATH)

    exclude = [
        c
        for c in ["url", "platform", "post_id", "media_id", "is_corrupt", "has_video"]
        if c in feats.columns
    ]
    feature_cols_all = [c for c in feats.columns if c not in exclude]
    tcols = [
        c
        for c in [
            "year",
            "platform",
            "page",
            "views",
            "is_labeled",
            "target_er_log",
            "target_views_log",
        ]
        if c in targets.columns
    ]

    merged = pd.concat(
        [feats[feature_cols_all].reset_index(drop=True), targets[tcols].reset_index(drop=True)],
        axis=1,
    )
    labeled = merged[merged["target_er_log"].notna()].reset_index(drop=True)
    labeled["cohort_id"] = _build_cohort_id(labeled, granularity="quarter")

    train_df, _val, test_df = chronological_split_3way(
        labeled, time_col="year", train_ratio=0.8, val_ratio=0.1, test_ratio=0.1
    )
    # Fit cross-row normalization on TRAIN only (no lookahead), then apply.
    train_df, _val, test_df = fit_apply_targets(train_df, _val, test_df)

    text_cols = [c for c in feature_cols_all if c.startswith(TEXT_PREFIXES)]
    clip_emb_cols = [
        c
        for c in feature_cols_all
        if c.startswith(
            ("visual_embedding_mean_", "visual_embedding_max_", "hook_visual_embedding_")
        )
    ]
    vs = [c for c in feature_cols_all if c in VISUAL_SCALARS]
    aus = [c for c in feature_cols_all if c in AUDIO_SCALARS]

    pca = CLIPPCATransformer(n_components=48, random_state=42)
    pca.fit(train_df[clip_emb_cols])
    pca.save(MODELS_DIR / "minions_pca_clip.joblib")
    tr_pca = pca.transform(train_df[clip_emb_cols])
    te_pca = pca.transform(test_df[clip_emb_cols])

    c3_tr = pd.concat(
        [
            train_df[text_cols + vs + aus].reset_index(drop=True),
            tr_pca[pca.output_cols_].reset_index(drop=True),
        ],
        axis=1,
    )
    c3_te = pd.concat(
        [
            test_df[text_cols + vs + aus].reset_index(drop=True),
            te_pca[pca.output_cols_].reset_index(drop=True),
        ],
        axis=1,
    )
    return c3_tr, c3_te, train_df, test_df, list(c3_tr.columns)


def retrain_platform_rankers() -> None:
    t0 = time.time()
    c3_tr, c3_te, train_df, test_df, c3_names = build_c3_features()
    y_train = train_df["target_er_zscore"].to_numpy(dtype=np.float64)
    y_test = test_df["target_er_zscore"].to_numpy(dtype=np.float64)

    for plat in ["FB", "TT"]:
        mtr = train_df["platform"].str.upper() == plat
        mte = test_df["platform"].str.upper() == plat
        if mtr.sum() < 10 or mte.sum() < 5:
            print(f"{plat}: skipped (train={mtr.sum()}, test={mte.sum()})")
            continue

        model = EngagementRankingModel(n_estimators=100, learning_rate=0.03, max_depth=4)
        model.fit(
            c3_tr[mtr],
            y_train[mtr],
            cohort_ids=train_df.loc[mtr, "cohort_id"],
            feature_names=c3_names,
        )
        y_pred = model.predict(c3_te[mte])
        metrics = evaluate_predictions(y_test[mte], y_pred)

        path = MODELS_DIR / f"minions_scoring_model_{plat}.joblib"
        model.save(path)
        meta = {
            "model_name": f"minions_scoring_model_{plat}",
            "platform": plat,
            "model_type": "ranking",
            "split": {
                "strategy": "Chronological 80/10/10 (global split, platform mask)",
                "train_samples": int(mtr.sum()),
                "test_samples": int(mte.sum()),
            },
            "metrics": {"test": {k: round(float(v), 4) for k, v in metrics.items()}},
            "note": "Re-trained with crash-safe serialization (OMP_NUM_THREADS=1 + booster sidecar).",
        }
        (MODELS_DIR / f"minions_scoring_model_{plat}_metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(
            f"{plat}: train={mtr.sum()} test={mte.sum()} "
            f"spearman={metrics['spearman_rho']:.4f} ndcg3={metrics['ndcg_3']:.4f} "
            f"mae={metrics['mae']:.4f}"
        )

    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    retrain_platform_rankers()
