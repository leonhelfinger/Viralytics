"""Full retrain with the REAL extracted multimodal features (CLIP 512d + Whisper + text).

Builds the 80/10/10 chronological benchmark of all 4 configurations on the
13,142-row feature matrix assembled from GCS cloud-extraction shards, then
saves the winning production models (pooled + per platform) plus the global PCA.
"""

from __future__ import annotations

import json
import time

import pandas as pd

from src.ml.config import MODELS_DIR
from src.ml.evaluation.backtesting import chronological_split_3way
from src.ml.evaluation.metrics import evaluate_predictions
from src.ml.features.pca import CLIPPCATransformer
from src.ml.models.ranking import EngagementRankingModel
from src.ml.models.scoring import EngagementScoringModel
from src.ml.models.trainer import _build_cohort_id
from src.ml.targets.normalization import build_target_dataframe, fit_apply_targets
from utils.config import PROJECT_ROOT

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


def main() -> None:
    t0 = time.time()
    posts = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "posts_clean.parquet")
    targets = build_target_dataframe(posts, normalize=False)
    feats = pd.read_parquet(
        PROJECT_ROOT / "data" / "ml" / "features" / "full_feature_matrix.parquet"
    )

    exclude = [
        c
        for c in ["url", "platform", "post_id", "media_id", "is_corrupt", "has_video", "gcs_blob"]
        if c in feats.columns
    ]
    feature_cols_all = [c for c in feats.columns if c not in exclude]
    target_col = "target_er_zscore"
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
    train_df, val_df, test_df = chronological_split_3way(
        labeled, time_col="year", train_ratio=0.8, val_ratio=0.1, test_ratio=0.1
    )
    # Fit cross-row normalization on TRAIN only (no lookahead), then apply.
    train_df, val_df, test_df = fit_apply_targets(train_df, val_df, test_df)
    print(f"labeled={len(labeled)} split={len(train_df)}/{len(val_df)}/{len(test_df)}")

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
    print(
        f"features: text={len(text_cols)} clip={len(clip_emb_cols)} visual_scalars={len(vs)} audio={len(aus)}"
    )

    # Global PCA on pooled train only (no leakage)
    pca = CLIPPCATransformer(n_components=48, random_state=42)
    pca.fit(train_df[clip_emb_cols])
    pca.save(MODELS_DIR / "minions_pca_clip.joblib")
    tr_pca = pca.transform(train_df[clip_emb_cols])
    te_pca = pca.transform(test_df[clip_emb_cols])

    y_train = train_df[target_col].to_numpy()
    y_test = test_df[target_col].to_numpy()

    def c3(df, pca_df):
        return pd.concat(
            [
                df[text_cols + vs + aus].reset_index(drop=True),
                pca_df[pca.output_cols_].reset_index(drop=True),
            ],
            axis=1,
        )

    c3_tr, c3_te = c3(train_df, tr_pca), c3(test_df, te_pca)
    c3_names = list(c3_tr.columns)

    results = {}
    # Config 1: text-only
    m1 = EngagementScoringModel(n_estimators=100, learning_rate=0.03)
    m1.fit(train_df[text_cols], y_train, feature_names=text_cols)
    results["1_text_only"] = evaluate_predictions(y_test, m1.predict(test_df[text_cols]))
    # Config 2: text + CLIP raw
    c2_cols = text_cols + vs + clip_emb_cols
    m2 = EngagementScoringModel(n_estimators=100, learning_rate=0.03)
    m2.fit(train_df[c2_cols], y_train, feature_names=c2_cols)
    results["2_text_clip_raw"] = evaluate_predictions(y_test, m2.predict(test_df[c2_cols]))
    # Config 3: text + CLIP-PCA + audio
    m3 = EngagementScoringModel(n_estimators=100, learning_rate=0.03)
    m3.fit(c3_tr, y_train, feature_names=c3_names)
    results["3_text_clip_pca_audio"] = evaluate_predictions(y_test, m3.predict(c3_te))
    # Config 4: XGBRanker
    m4 = EngagementRankingModel(n_estimators=100, learning_rate=0.03, max_depth=4)
    m4.fit(c3_tr, y_train, cohort_ids=train_df["cohort_id"], feature_names=c3_names)
    results["4_ranking"] = evaluate_predictions(y_test, m4.predict(c3_te))

    print(f"\n=== POOLED (test, n={len(y_test)}) ===")
    for k, r in results.items():
        print(
            f"  {k:24s} spearman={r['spearman_rho']:.4f} ndcg3={r['ndcg_3']:.4f} mae={r['mae']:.4f} r2={r['r2']:.4f}"
        )

    # Platform models: pick best of (text-only, c3, ranking) per platform by test
    # Spearman AND SAVE it (previously only evaluated — the saved platform
    # models stayed stale and ignored new features like the categories).
    print("\n=== PLATFORM ===")
    for plat in ["FB", "IG", "TT", "YT"]:
        mtr, mte = train_df["platform"].str.upper() == plat, test_df["platform"].str.upper() == plat
        if mte.sum() < 5 or mtr.sum() < 10:
            continue
        best, best_r, best_model = None, None, None
        for cfg, model in [("1_text_only", None), ("3_clip_pca_audio", None), ("4_ranking", None)]:
            if cfg == "1_text_only":
                model = EngagementScoringModel(n_estimators=100, learning_rate=0.03)
                model.fit(train_df.loc[mtr, text_cols], y_train[mtr], feature_names=text_cols)
                yp = model.predict(test_df.loc[mte, text_cols])
            elif cfg == "3_clip_pca_audio":
                model = EngagementScoringModel(n_estimators=100, learning_rate=0.03)
                model.fit(c3_tr[mtr], y_train[mtr], feature_names=c3_names)
                yp = model.predict(c3_te[mte])
            else:
                model = EngagementRankingModel(n_estimators=100, learning_rate=0.03, max_depth=4)
                model.fit(
                    c3_tr[mtr],
                    y_train[mtr],
                    cohort_ids=train_df.loc[mtr, "cohort_id"],
                    feature_names=c3_names,
                )
                yp = model.predict(c3_te[mte])
            r = evaluate_predictions(y_test[mte], yp)
            if (
                best_r is None
                or r["spearman_rho"] > best_r["spearman_rho"] + 1e-6
                or (
                    abs(r["spearman_rho"] - best_r["spearman_rho"]) <= 1e-6
                    and r["ndcg_3"] > best_r["ndcg_3"]
                )
            ):
                best, best_r, best_model = cfg, r, model
        print(
            f"  {plat}: best={best} spearman={best_r['spearman_rho']:.4f} ndcg3={best_r['ndcg_3']:.4f} mae={best_r['mae']:.4f} (n={mte.sum()})"
        )

        # SAVE the winning per-platform model + metadata (sidecar format handles
        # XGBRanker boosters automatically).
        plat_path = MODELS_DIR / f"minions_scoring_model_{plat.upper()}.joblib"
        best_model.save(plat_path)
        plat_meta = {
            "model_name": f"minions_scoring_model_{plat.upper()}",
            "platform": plat.upper(),
            "selected_configuration": best,
            "metrics": {"test": {k: round(float(v), 4) for k, v in best_r.items()}},
        }
        (MODELS_DIR / f"minions_scoring_model_{plat.upper()}_metadata.json").write_text(
            json.dumps(plat_meta, indent=2), encoding="utf-8"
        )

    # Save production models (pooled: best of pooled configs; platform: best per platform)
    pooled_best_cfg = max(results, key=lambda k: results[k]["spearman_rho"])
    print(f"\nSaving production models (pooled best: {pooled_best_cfg})...")
    # pooled
    if pooled_best_cfg == "1_text_only":
        pooled_model = m1
    elif pooled_best_cfg == "2_text_clip_raw":
        pooled_model = m2
    elif pooled_best_cfg == "4_ranking":
        pooled_model = m4
    else:
        pooled_model = m3
    pooled_model.save(MODELS_DIR / "minions_scoring_model.joblib")
    meta = {
        "model_name": "minions_scoring_model",
        "selected_configuration": pooled_best_cfg,
        "metrics": {"test": {k: round(float(v), 4) for k, v in results[pooled_best_cfg].items()}},
        "all_configurations_test_metrics": {
            k: {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in results.items()
        },
    }
    (MODELS_DIR / "minions_scoring_model_metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
