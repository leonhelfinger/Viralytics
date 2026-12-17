"""Benchmark Multimodal Features (CLIP + Whisper) & Ranking Objective against Text-Only Baseline."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.ml.evaluation.backtesting import chronological_split_3way
from src.ml.evaluation.metrics import evaluate_predictions
from src.ml.features.audio import extract_audio_features
from src.ml.features.pipeline import VideoFileResolver
from src.ml.features.text_meta import extract_text_meta_features
from src.ml.features.visual import extract_visual_features
from src.ml.models.ranking import EngagementRankingModel
from src.ml.models.scoring import EngagementScoringModel
from src.ml.targets.normalization import build_target_dataframe
from utils.config import PROJECT_ROOT

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def select_stratified_sample(df_targets: pd.DataFrame, n_per_platform: int = 100) -> pd.DataFrame:
    """Select balanced stratified sample of labeled posts with local videos."""
    resolver = VideoFileResolver()
    labeled_with_video = []

    for _, row in df_targets.iterrows():
        vfile = resolver.resolve(row.get("platform"), row.get("url"), row.get("post_id"))
        if vfile and row.get("is_labeled") == 1:
            row_copy = row.copy()
            row_copy["video_file"] = str(vfile)
            labeled_with_video.append(row_copy)

    df_vid = pd.DataFrame(labeled_with_video)

    sample_rows = []
    for plat in ["FB", "IG", "TT", "YT"]:
        df_p = df_vid[df_vid["platform"].str.upper() == plat].sort_values("year")
        if len(df_p) <= n_per_platform:
            sample_rows.append(df_p)
        else:
            indices = np.linspace(0, len(df_p) - 1, n_per_platform, dtype=int)
            sample_rows.append(df_p.iloc[indices])

    sampled_df = (
        pd.concat(sample_rows, ignore_index=True).sort_values("year").reset_index(drop=True)
    )
    return sampled_df


def extract_features_for_configs(df_sample: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Extract features for each experimental configuration."""
    print(f"Extracting features across {len(df_sample)} benchmark sample posts...")
    t0 = time.time()

    text_records = []
    hist_records = []
    clip_records = []
    full_multimodal_records = []

    for idx, row in df_sample.iterrows():
        vpath = Path(row["video_file"]) if pd.notna(row.get("video_file")) else None
        content = row.get("content")
        plat = str(row.get("platform", "IG"))
        year = row.get("year")
        published_at = row.get("published_at")

        # 1. Text-only
        text_feats = extract_text_meta_features(
            content=content, platform=plat, duration_s=15.0, published_at=published_at, year=year
        )
        text_dict = {f"text_emb_{i}": v for i, v in enumerate(text_feats["text_embedding"])}
        for k in [
            "char_count",
            "word_count",
            "emoji_count",
            "hashtag_count",
            "uppercase_ratio",
            "sentiment_score",
            "is_weekend",
        ]:
            text_dict[k] = float(text_feats.get(k, 0.0))
        text_records.append(text_dict)

        # 2. Text + Handcrafted Histogram
        hist_feats = (
            extract_visual_features(vpath, embedder="histogram", embedding_dim=128)
            if vpath
            else extract_visual_features("", embedder="histogram")
        )
        hist_dict = dict(text_dict)
        for k in [
            "hook_motion_score",
            "hook_visual_intensity",
            "scene_cut_count",
            "avg_brightness",
            "avg_contrast",
            "duration_s",
        ]:
            hist_dict[k] = float(hist_feats.get(k, 0.0))
        for i, v in enumerate(hist_feats["visual_embedding_mean"]):
            hist_dict[f"hist_mean_{i}"] = float(v)
        hist_records.append(hist_dict)

        # 3. Text + CLIP ViT-B/32
        clip_feats = (
            extract_visual_features(vpath, embedder="clip_vit_b32", embedding_dim=512)
            if vpath
            else extract_visual_features("", embedder="clip_vit_b32")
        )
        clip_dict = dict(text_dict)
        for k in [
            "hook_motion_score",
            "hook_visual_intensity",
            "scene_cut_count",
            "avg_brightness",
            "avg_contrast",
            "duration_s",
        ]:
            clip_dict[k] = float(clip_feats.get(k, 0.0))
        for i, v in enumerate(clip_feats["visual_embedding_mean"]):
            clip_dict[f"clip_mean_{i}"] = float(v)
        for i, v in enumerate(clip_feats["visual_embedding_max"]):
            clip_dict[f"clip_max_{i}"] = float(v)
        for i, v in enumerate(clip_feats["hook_visual_embedding"]):
            clip_dict[f"clip_hook_{i}"] = float(v)
        clip_records.append(clip_dict)

        # 4. Text + CLIP + Audio (Whisper)
        audio_feats = extract_audio_features(vpath) if vpath else extract_audio_features("")
        full_dict = dict(clip_dict)
        for k in [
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
        ]:
            full_dict[k] = float(audio_feats.get(k, 0.0))
        full_multimodal_records.append(full_dict)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(df_sample):
            print(f"  Processed {idx + 1}/{len(df_sample)} posts in {time.time() - t0:.1f}s")

    return {
        "text_only": pd.DataFrame(text_records),
        "text_histogram": pd.DataFrame(hist_records),
        "text_clip": pd.DataFrame(clip_records),
        "text_clip_audio": pd.DataFrame(full_multimodal_records),
    }


def evaluate_configuration(
    X_df: pd.DataFrame,
    df_sample: pd.DataFrame,
    target_col: str = "target_er_zscore",
    use_ranking_model: bool = False,
) -> dict[str, float]:
    """Train on 80% chronological train set and evaluate on 10% holdout test set."""
    plat = df_sample["platform"].astype(str).str.upper()
    year = df_sample["year"].astype(str)
    if "published_at" in df_sample.columns:
        dt = pd.to_datetime(df_sample["published_at"], errors="coerce")
        month = dt.dt.month.fillna(1).astype(int).apply(lambda m: f"{m:02d}")
    else:
        month = "01"
    cohort_id = plat + "_" + year + "_" + month

    df_eval = X_df.copy()
    df_eval["year"] = df_sample["year"].values
    df_eval["platform"] = df_sample["platform"].values
    df_eval["cohort_id"] = cohort_id.values
    df_eval[target_col] = df_sample[target_col].values

    feature_cols = list(X_df.columns)

    train_df, val_df, test_df = chronological_split_3way(
        df_eval,
        time_col="year",
        train_ratio=0.80,
        val_ratio=0.10,
        test_ratio=0.10,
    )

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

    if use_ranking_model:
        model = EngagementRankingModel(n_estimators=100, learning_rate=0.03, max_depth=4)
        model.fit(X_train, y_train, cohort_ids=train_df["cohort_id"], feature_names=feature_cols)
    else:
        model = EngagementScoringModel(n_estimators=100, learning_rate=0.03)
        model.fit(X_train, y_train, feature_names=feature_cols)

    y_pred = model.predict(X_test)
    metrics = evaluate_predictions(y_true=y_test.to_numpy(), y_pred=y_pred)
    metrics["n_train"] = len(X_train)
    metrics["n_test"] = len(X_test)
    return metrics


def run_full_benchmark():
    cache_path = PROJECT_ROOT / "data" / "ml" / "evaluation" / "benchmark_extracted_features.joblib"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    data_path = PROJECT_ROOT / "data" / "processed" / "posts_clean.parquet"
    df_posts = pd.read_parquet(data_path)
    df_targets = build_target_dataframe(df_posts)

    sampled_df = select_stratified_sample(df_targets, n_per_platform=25)
    print(
        f"Stratified benchmark sample selected: {len(sampled_df)} posts (FB: {sum(sampled_df['platform'] == 'FB')}, IG: {sum(sampled_df['platform'] == 'IG')}, TT: {sum(sampled_df['platform'] == 'TT')}, YT: {sum(sampled_df['platform'] == 'YT')})"
    )

    if cache_path.exists():
        print(f"Loading cached feature extractions from {cache_path}...")
        feat_dfs = joblib.load(cache_path)
    else:
        feat_dfs = extract_features_for_configs(sampled_df)
        joblib.dump(feat_dfs, cache_path)
        print(f"Cached extracted features to {cache_path}")

    results = {}

    print("\n--- Running Evaluation: 1. Text-Only Baseline (HistGB) ---")
    results["1_text_only"] = evaluate_configuration(
        feat_dfs["text_only"], sampled_df, use_ranking_model=False
    )

    print("\n--- Running Evaluation: 2. Text + Handcrafted Visual Histogram (HistGB) ---")
    results["2_text_histogram"] = evaluate_configuration(
        feat_dfs["text_histogram"], sampled_df, use_ranking_model=False
    )

    print("\n--- Running Evaluation: 3. Text + Pretrained CLIP ViT-B/32 (HistGB) ---")
    results["3_text_clip"] = evaluate_configuration(
        feat_dfs["text_clip"], sampled_df, use_ranking_model=False
    )

    print("\n--- Running Evaluation: 4. Text + CLIP + Whisper Audio (HistGB) ---")
    results["4_text_clip_audio"] = evaluate_configuration(
        feat_dfs["text_clip_audio"], sampled_df, use_ranking_model=False
    )

    print("\n--- Running Evaluation: 5. Text + CLIP + Whisper Audio + XGBRanker (LambdaMART) ---")
    results["5_text_clip_audio_ranking"] = evaluate_configuration(
        feat_dfs["text_clip_audio"], sampled_df, use_ranking_model=True
    )

    print("\n" + "=" * 90)
    print("📊 MINIONSOS MULTIMODAL FEATURE & RANKING BENCHMARK RESULTS")
    print("=" * 90)
    print(
        f"{'Configuration':<38} | {'Spearman ρ':<11} | {'NDCG@3':<8} | {'NDCG@5':<8} | {'MAE':<7} | {'R²':<7}"
    )
    print("-" * 90)

    for name, m in results.items():
        disp_name = {
            "1_text_only": "1. Text-Only Baseline (HistGB)",
            "2_text_histogram": "2. Text + Handcrafted Visual (HistGB)",
            "3_text_clip": "3. Text + CLIP ViT-B/32 (HistGB)",
            "4_text_clip_audio": "4. Text + CLIP + Audio (HistGB)",
            "5_text_clip_audio_ranking": "5. Text + CLIP + Audio + XGBRanker",
        }.get(name, name)
        print(
            f"{disp_name:<38} | {m['spearman_rho']:>11.4f} | {m['ndcg_3']:>8.4f} | {m['ndcg_5']:>8.4f} | {m['mae']:>7.4f} | {m['r2']:>7.4f}"
        )
    print("=" * 90)

    out_file = PROJECT_ROOT / "data" / "ml" / "evaluation" / "multimodal_ranking_benchmark.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_file}")


if __name__ == "__main__":
    run_full_benchmark()
