"""Cloud Run Job: High-Throughput Multimodal Feature Extraction streaming from GCS.

Streams videos directly from GCS, extracts CLIP ViT-B/32 visual embeddings,
Whisper audio features & transcripts, and writes feature parquet shards back to GCS.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.video.download import media_id_from_url
from utils.config import gcs_processed_bucket, service_account_credentials

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("minions.cloud.extractor")

PLAT_FOLDER = {"FB": "facebook", "IG": "instagram", "TT": "tiktok", "YT": "youtube"}


def _get_storage_client():
    from google.cloud import storage

    cred_path = service_account_credentials()
    if cred_path and cred_path.is_file():
        return storage.Client.from_service_account_json(str(cred_path))
    return storage.Client()


def process_single_video(
    blob: Any,
    row: dict[str, Any],
    extractor: Any,
) -> dict[str, Any] | None:
    """Download single GCS video blob to a temporary file, extract features, and clean up."""
    suffix = Path(blob.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_f:
        tmp_path = Path(tmp_f.name)

    try:
        blob.download_to_filename(str(tmp_path))
        if not tmp_path.is_file() or tmp_path.stat().st_size < 1000:
            return None

        # Extract multimodal features with CLIP and Whisper
        feats = extractor.extract_single(
            video_path=tmp_path,
            content=row.get("content"),
            platform=str(row.get("platform", "IG")),
            duration_s=float(row.get("duration_s")) if pd.notna(row.get("duration_s")) else None,
            published_at=row.get("published_at"),
            year=row.get("year"),
            use_cache=False,
            extract_audio=True,
        )

        flat_vec, col_names = extractor.to_flat_feature_vector(feats)
        record = dict(zip(col_names, flat_vec, strict=True))
        record["url"] = row.get("url")
        record["platform"] = row.get("platform")
        record["post_id"] = row.get("post_id")
        record["media_id"] = row.get("media_id")
        record["gcs_blob"] = blob.name
        return record
    except Exception as exc:
        logger.warning("Error processing %s: %s", blob.name, exc)
        return None
    finally:
        tmp_path.unlink(missing_ok=True)


AUDIO_COLS = [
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


def process_audio_only(
    blob: Any,
    row: dict[str, Any],
) -> dict[str, Any] | None:
    """Download a video and extract ONLY Whisper/audio features (upgrade pass).

    Used to re-transcribe all videos with a better Whisper model (e.g. base)
    without re-doing the expensive CLIP extraction.
    """
    from src.ml.features.audio import extract_audio_features

    suffix = Path(blob.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_f:
        tmp_path = Path(tmp_f.name)

    try:
        blob.download_to_filename(str(tmp_path))
        if not tmp_path.is_file() or tmp_path.stat().st_size < 1000:
            return None

        feats = extract_audio_features(tmp_path)
        record = {"media_id": row.get("media_id"), "platform": row.get("platform")}
        record.update({c: feats.get(c, 0.0) for c in AUDIO_COLS})
        return record
    except Exception as exc:
        logger.warning("Error in audio-only processing %s: %s", blob.name, exc)
        return None
    finally:
        tmp_path.unlink(missing_ok=True)


def run_cloud_extraction(
    bucket_name: str | None = None,
    posts_parquet_gcs: str = "data/processed/posts_clean.parquet",
    output_gcs_dir: str = "ml/features",
    shard_size: int = 500,
    limit: int | None = None,
    audio_only: bool = False,
    whisper_model: str | None = None,
) -> None:
    """Execute end-to-end cloud extraction job over GCS video deliverables."""
    from src.ml.features.pipeline import MultimodalFeatureExtractor

    if whisper_model:
        import src.ml.features.audio as audio_mod

        # Point the audio module at the upgraded model AND drop the cached
        # singleton so the next transcription actually loads the new model
        # (the previous line alone is a no-op once whisper has been imported).
        audio_mod.WHISPER_MODEL_NAME = whisper_model
        audio_mod._WHISPER_MODEL_INSTANCE = None
    if audio_only:
        logger.info(
            "AUDIO-ONLY UPGRADE mode (whisper=%s): re-transcribing all videos",
            whisper_model or "default",
        )

    t0 = time.time()
    bname = bucket_name or gcs_processed_bucket()
    client = _get_storage_client()
    bucket = client.bucket(bname)

    logger.info("Starting Viralytics Cloud Feature Extraction on bucket: gs://%s", bname)

    # 1. Load posts DataFrame (from GCS or local fallback)
    local_posts = Path("data/processed/posts_clean.parquet")
    if local_posts.is_file():
        df_posts = pd.read_parquet(local_posts)
        logger.info("Loaded local dataset: %d rows", len(df_posts))
    else:
        blob_posts = bucket.blob(posts_parquet_gcs)
        content = blob_posts.download_as_bytes()
        df_posts = pd.read_parquet(io.BytesIO(content))
        logger.info(
            "Loaded GCS dataset: %d rows from gs://%s/%s", len(df_posts), bname, posts_parquet_gcs
        )

    # 2. Check existing processed shard IDs to ensure idempotency
    existing_media_ids: set[str] = set()
    shards_prefix = f"{output_gcs_dir}/shards/"
    for b in bucket.list_blobs(prefix=shards_prefix):
        if b.name.endswith(".parquet"):
            try:
                s_bytes = b.download_as_bytes()
                s_df = pd.read_parquet(io.BytesIO(s_bytes))
                if "media_id" in s_df.columns:
                    existing_media_ids.update(s_df["media_id"].dropna().astype(str).tolist())
            except Exception:
                pass
    logger.info("Discovered %d already-extracted video IDs in GCS shards", len(existing_media_ids))

    # 3. Resolve videos to process
    tasks = []
    for _, row in df_posts.iterrows():
        plat = str(row.get("platform", "IG")).upper()
        folder = PLAT_FOLDER.get(plat, plat.lower())
        url = str(row.get("url", "") or "")
        pid = str(row.get("post_id", "") or "")
        mid = media_id_from_url(url) if url else pid
        if not mid:
            continue

        # Idempotency skip: skip already-extracted videos — EXCEPT in audio-only
        # upgrade mode, whose whole purpose is re-transcribing videos that were
        # already extracted with the previous (weaker) Whisper model.
        if mid in existing_media_ids and not audio_only:
            continue

        blob = bucket.blob(f"videos/{folder}/{mid}.mp4")
        row_dict = row.to_dict()
        row_dict["media_id"] = mid
        tasks.append((blob, row_dict))

    if limit is not None:
        tasks = tasks[:limit]

    # Parallel-task sharding: each Cloud Run task processes a disjoint slice.
    # CLOUD_RUN_TASK_INDEX / CLOUD_RUN_TASK_COUNT are injected by the scheduler.
    try:
        task_index = int(os.environ.get("CLOUD_RUN_TASK_INDEX", "0"))
        task_count = int(os.environ.get("CLOUD_RUN_TASK_COUNT", "1"))
    except ValueError:
        task_index, task_count = 0, 1
    if task_count > 1:
        tasks = tasks[task_index::task_count]
        logger.info("Task %d/%d processing %d videos", task_index, task_count, len(tasks))

    logger.info("Queued %d video extraction tasks to process", len(tasks))
    if not tasks:
        logger.info("No remaining videos to extract. Done!")
        return

    extractor = MultimodalFeatureExtractor()
    records: list[dict[str, Any]] = []
    processed_count = 0
    # Unique shard numbering per parallel task — parallel tasks must never write
    # to the same filename (a race here silently lost shards in a previous run).
    # The counter is task-local and monotonic within a run; the task_index in
    # the name makes re-runs of the same task overwrite *their own* shards only,
    # which is the intended idempotent behaviour.
    shard_counter = 0

    for blob, row_dict in tasks:
        # Check if blob exists
        if not blob.exists():
            continue

        rec = (
            process_audio_only(blob, row_dict)
            if audio_only
            else process_single_video(blob, row_dict, extractor)
        )
        if rec:
            records.append(rec)
            processed_count += 1

            if len(records) >= shard_size:
                shard_df = pd.DataFrame(records)
                shard_counter += 1
                shard_name = f"{output_gcs_dir}/shards/features_shard_{task_index:03d}_{shard_counter:05d}.parquet"
                shard_buf = io.BytesIO()
                shard_df.to_parquet(shard_buf, index=False)
                shard_buf.seek(0)
                bucket.blob(shard_name).upload_from_file(
                    shard_buf, content_type="application/octet-stream"
                )
                logger.info("Uploaded shard %s with %d rows", shard_name, len(shard_df))
                records = []

    # Upload final trailing shard
    if records:
        shard_df = pd.DataFrame(records)
        shard_counter += 1
        shard_name = (
            f"{output_gcs_dir}/shards/features_shard_{task_index:03d}_{shard_counter:05d}.parquet"
        )
        shard_buf = io.BytesIO()
        shard_df.to_parquet(shard_buf, index=False)
        shard_buf.seek(0)
        bucket.blob(shard_name).upload_from_file(shard_buf, content_type="application/octet-stream")
        logger.info("Uploaded final shard %s with %d rows", shard_name, len(shard_df))

    # 4. Merge all shards into consolidated features.parquet (task 0 only — parallel
    #    consolidation would race on the same features.parquet object).
    if task_index != 0:
        logger.info("Task %d skips consolidation (task 0 owns it)", task_index)
        logger.info("Cloud extraction job finished in %.1f seconds.", time.time() - t0)
        return

    logger.info(
        "Consolidating all feature shards into gs://%s/%s/features.parquet...",
        bname,
        output_gcs_dir,
    )
    all_shard_dfs = []
    for b in bucket.list_blobs(prefix=shards_prefix):
        if b.name.endswith(".parquet"):
            try:
                s_bytes = b.download_as_bytes()
                all_shard_dfs.append(pd.read_parquet(io.BytesIO(s_bytes)))
            except Exception as exc:
                logger.warning("Failed to read shard %s: %s", b.name, exc)

    if all_shard_dfs:
        full_df = pd.concat(all_shard_dfs, ignore_index=True).drop_duplicates(subset=["media_id"])
        full_buf = io.BytesIO()
        full_df.to_parquet(full_buf, index=False)
        full_buf.seek(0)
        final_blob_name = f"{output_gcs_dir}/features.parquet"
        bucket.blob(final_blob_name).upload_from_file(
            full_buf, content_type="application/octet-stream"
        )
        logger.info(
            "Successfully merged and published %d feature rows to gs://%s/%s",
            len(full_df),
            bname,
            final_blob_name,
        )

    logger.info("Cloud extraction job finished in %.1f seconds.", time.time() - t0)


def main() -> None:
    """Parse CLI arguments and run the Cloud Run feature-extraction job."""
    parser = argparse.ArgumentParser(
        description="Viralytics Cloud Run Multimodal Feature Extractor"
    )
    parser.add_argument("--bucket", type=str, default=None, help="GCS bucket name")
    parser.add_argument("--posts_parquet", type=str, default="data/processed/posts_clean.parquet")
    parser.add_argument("--output_dir", type=str, default="ml/features")
    parser.add_argument("--shard_size", type=int, default=500)
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of videos (for testing)"
    )
    parser.add_argument(
        "--audio_only",
        action="store_true",
        help="Only re-extract Whisper/audio features (upgrade pass)",
    )
    parser.add_argument(
        "--whisper_model", type=str, default=None, help="Whisper model size (tiny/base/small)"
    )
    args = parser.parse_args()

    run_cloud_extraction(
        bucket_name=args.bucket,
        posts_parquet_gcs=args.posts_parquet,
        output_gcs_dir=args.output_dir,
        shard_size=args.shard_size,
        limit=args.limit,
        audio_only=args.audio_only,
        whisper_model=args.whisper_model,
    )


if __name__ == "__main__":
    main()
