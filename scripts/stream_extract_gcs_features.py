"""Stream video files from GCS, extract multimodal features (CLIP + Whisper), and save shards.

Operates with zero local video disk storage overhead: streams one video blob to a temporary file,
extracts 512-dim CLIP (mean/max/hook) + Whisper STT & audio dynamics + text/meta features,
unlinks the temporary video file immediately, and writes feature parquet shards to disk and GCS.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.ml.config import (
    FEATURES_DIR,
    ensure_ml_directories,
)
from src.ml.features.pipeline import MultimodalFeatureExtractor
from src.video.download import media_id_from_url
from utils.config import PROJECT_ROOT, gcs_processed_bucket, service_account_credentials

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("minions.stream_extractor")

PLAT_FOLDER = {"FB": "facebook", "IG": "instagram", "TT": "tiktok", "YT": "youtube"}


def get_storage_client():
    from google.cloud import storage

    cred_path = service_account_credentials()
    if cred_path and cred_path.is_file():
        return storage.Client.from_service_account_json(str(cred_path))
    return storage.Client()


def run_streaming_extraction(
    limit: int | None = None,
    shard_size: int = 500,
    upload_to_gcs: bool = True,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute end-to-end streaming extraction across all labeled/unlabeled posts."""
    ensure_ml_directories()
    t0 = time.time()
    bname = gcs_processed_bucket()
    client = get_storage_client()
    bucket = client.bucket(bname)

    shards_dir = Path(output_dir or (FEATURES_DIR / "shards"))
    shards_dir.mkdir(parents=True, exist_ok=True)

    posts_file = PROJECT_ROOT / "data" / "processed" / "posts_clean.parquet"
    df_posts = pd.read_parquet(posts_file)
    logger.info("Loaded %d posts from %s", len(df_posts), posts_file)

    # 1. Discover already extracted media IDs across local and GCS shards
    extracted_media_ids: set[str] = set()
    for sp in shards_dir.glob("*.parquet"):
        try:
            sdf = pd.read_parquet(sp)
            if "media_id" in sdf.columns:
                extracted_media_ids.update(sdf["media_id"].dropna().astype(str).tolist())
        except Exception:
            pass

    # Check GCS shards
    if upload_to_gcs:
        try:
            for b in bucket.list_blobs(prefix="ml/features/shards/"):
                if b.name.endswith(".parquet"):
                    s_bytes = b.download_as_bytes()
                    sdf = pd.read_parquet(io.BytesIO(s_bytes))
                    if "media_id" in sdf.columns:
                        extracted_media_ids.update(sdf["media_id"].dropna().astype(str).tolist())
        except Exception as exc:
            logger.warning("Could not list remote GCS shards: %s", exc)

    logger.info("Found %d already-extracted posts in existing shards", len(extracted_media_ids))

    # 2. Build task list
    tasks = []
    stats = {
        "total_posts": len(df_posts),
        "already_extracted": len(extracted_media_ids),
        "platforms": {
            "FB": {"total": 0, "extracted": 0, "corrupt": 0, "missing": 0},
            "IG": {"total": 0, "extracted": 0, "corrupt": 0, "missing": 0},
            "TT": {"total": 0, "extracted": 0, "corrupt": 0, "missing": 0},
            "YT": {"total": 0, "extracted": 0, "corrupt": 0, "missing": 0},
        },
    }

    for _, row in df_posts.iterrows():
        plat = str(row.get("platform", "IG")).upper()
        if plat not in stats["platforms"]:
            plat = "IG"
        stats["platforms"][plat]["total"] += 1

        url = str(row.get("url", "") or "")
        pid = str(row.get("post_id", "") or "")
        mid = media_id_from_url(url) if url else pid

        row_dict = row.to_dict()
        row_dict["media_id"] = mid
        row_dict["platform"] = plat

        if mid and mid in extracted_media_ids:
            stats["platforms"][plat]["extracted"] += 1
            continue

        if not mid:
            stats["platforms"][plat]["missing"] += 1
            continue

        folder = PLAT_FOLDER.get(plat, plat.lower())
        blob = bucket.blob(f"videos/{folder}/{mid}.mp4")
        tasks.append((blob, row_dict))

    if limit is not None:
        tasks = tasks[:limit]

    logger.info("Queued %d video tasks to stream & extract", len(tasks))

    extractor = MultimodalFeatureExtractor()
    records: list[dict[str, Any]] = []
    processed_count = 0
    corrupt_count = 0
    missing_count = 0

    # Continue numbering past the highest shard already present locally OR in
    # GCS; a naive "len(local shards) + 1" collides with remote shards and
    # silently overwrites (data loss) on re-runs.
    def _max_shard_seq(prefix: str) -> int:
        best = 0
        for p in shards_dir.glob(f"{prefix}*.parquet"):
            try:
                best = max(best, int(p.stem.rsplit("_", 1)[1]))
            except (ValueError, IndexError):
                continue
        return best

    shard_idx = _max_shard_seq("features_shard_")
    if upload_to_gcs:
        try:
            for b in bucket.list_blobs(prefix="ml/features/shards/"):
                stem = b.name.rsplit("/", 1)[-1].removesuffix(".parquet")
                if stem.startswith("features_shard_"):
                    try:
                        shard_idx = max(shard_idx, int(stem.rsplit("_", 1)[1]))
                    except ValueError:
                        continue
        except Exception as exc:
            logger.warning("Could not scan remote shard numbering: %s", exc)
    shard_idx += 1

    for idx, (blob, row_dict) in enumerate(tasks):
        plat = row_dict["platform"]
        mid = row_dict["media_id"]

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_f:
            tmp_path = Path(tmp_f.name)

        try:
            if not blob.exists():
                missing_count += 1
                stats["platforms"][plat]["missing"] += 1
                # Zero-padded record
                zero_feats = extractor.extract_single(
                    video_path=None,
                    content=row_dict.get("content"),
                    platform=plat,
                    duration_s=float(row_dict.get("duration_s"))
                    if pd.notna(row_dict.get("duration_s"))
                    else None,
                    published_at=row_dict.get("published_at"),
                    year=row_dict.get("year"),
                    use_cache=False,
                    extract_audio=False,
                )
                vec, cols = extractor.to_flat_feature_vector(zero_feats)
                rec = dict(zip(cols, vec, strict=True))
                rec["url"] = row_dict.get("url")
                rec["platform"] = plat
                rec["post_id"] = row_dict.get("post_id")
                rec["media_id"] = mid
                rec["is_corrupt"] = False
                rec["has_video"] = False
                records.append(rec)
                continue

            # Stream download to temp file
            blob.download_to_filename(str(tmp_path))
            if not tmp_path.is_file() or tmp_path.stat().st_size < 1000:
                corrupt_count += 1
                stats["platforms"][plat]["corrupt"] += 1
                zero_feats = extractor.extract_single(
                    video_path=None,
                    content=row_dict.get("content"),
                    platform=plat,
                    duration_s=float(row_dict.get("duration_s"))
                    if pd.notna(row_dict.get("duration_s"))
                    else None,
                    published_at=row_dict.get("published_at"),
                    year=row_dict.get("year"),
                    use_cache=False,
                    extract_audio=False,
                )
                vec, cols = extractor.to_flat_feature_vector(zero_feats)
                rec = dict(zip(cols, vec, strict=True))
                rec["url"] = row_dict.get("url")
                rec["platform"] = plat
                rec["post_id"] = row_dict.get("post_id")
                rec["media_id"] = mid
                rec["is_corrupt"] = True
                rec["has_video"] = False
                records.append(rec)
                continue

            # Extract multimodal features with CLIP & Whisper
            feats = extractor.extract_single(
                video_path=tmp_path,
                content=row_dict.get("content"),
                platform=plat,
                duration_s=float(row_dict.get("duration_s"))
                if pd.notna(row_dict.get("duration_s"))
                else None,
                published_at=row_dict.get("published_at"),
                year=row_dict.get("year"),
                use_cache=False,
                extract_audio=True,
            )

            vec, cols = extractor.to_flat_feature_vector(feats)
            rec = dict(zip(cols, vec, strict=True))
            rec["url"] = row_dict.get("url")
            rec["platform"] = plat
            rec["post_id"] = row_dict.get("post_id")
            rec["media_id"] = mid
            rec["is_corrupt"] = False
            rec["has_video"] = True

            records.append(rec)
            processed_count += 1
            stats["platforms"][plat]["extracted"] += 1

        except Exception as exc:
            corrupt_count += 1
            stats["platforms"][plat]["corrupt"] += 1
            logger.warning("Error processing %s: %s", blob.name, exc)
        finally:
            tmp_path.unlink(missing_ok=True)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(tasks):
            elapsed = time.time() - t0
            rate = (idx + 1) / max(1, elapsed)
            logger.info(
                "Progress: %d/%d (%.1f%%) in %.1fs (%.2f posts/s)",
                idx + 1,
                len(tasks),
                (idx + 1) / len(tasks) * 100.0,
                elapsed,
                rate,
            )

        # Save shard when buffer reaches shard_size
        if len(records) >= shard_size:
            shard_df = pd.DataFrame(records)
            shard_path = shards_dir / f"features_shard_{shard_idx:05d}.parquet"
            shard_df.to_parquet(shard_path, index=False)
            logger.info("Saved local shard: %s (%d rows)", shard_path, len(shard_df))

            if upload_to_gcs:
                try:
                    s_buf = io.BytesIO()
                    shard_df.to_parquet(s_buf, index=False)
                    s_buf.seek(0)
                    gcs_shard_name = f"ml/features/shards/features_shard_{shard_idx:05d}.parquet"
                    bucket.blob(gcs_shard_name).upload_from_file(
                        s_buf, content_type="application/octet-stream"
                    )
                    logger.info("Uploaded shard to GCS: gs://%s/%s", bname, gcs_shard_name)
                except Exception as exc:
                    logger.warning("Failed to upload shard to GCS: %s", exc)

            records = []
            shard_idx += 1

    # Save final trailing shard
    if records:
        shard_df = pd.DataFrame(records)
        shard_path = shards_dir / f"features_shard_{shard_idx:05d}.parquet"
        shard_df.to_parquet(shard_path, index=False)
        logger.info("Saved final local shard: %s (%d rows)", shard_path, len(shard_df))

        if upload_to_gcs:
            try:
                s_buf = io.BytesIO()
                shard_df.to_parquet(s_buf, index=False)
                s_buf.seek(0)
                gcs_shard_name = f"ml/features/shards/features_shard_{shard_idx:05d}.parquet"
                bucket.blob(gcs_shard_name).upload_from_file(
                    s_buf, content_type="application/octet-stream"
                )
                logger.info("Uploaded final shard to GCS: gs://%s/%s", bname, gcs_shard_name)
            except Exception as exc:
                logger.warning("Failed to upload final shard to GCS: %s", exc)

    stats["duration_seconds"] = round(time.time() - t0, 1)
    stats["newly_extracted"] = processed_count
    stats["corrupt_count"] = corrupt_count
    stats["missing_count"] = missing_count

    report_file = PROJECT_ROOT / "data" / "ml" / "evaluation" / "extraction_summary.json"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Extraction summary saved to %s", report_file)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Stream GCS video files and extract multimodal features"
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of videos to extract")
    parser.add_argument("--shard-size", type=int, default=500, help="Shard size in rows")
    parser.add_argument(
        "--no-gcs-upload", action="store_true", help="Do not upload shards back to GCS"
    )
    args = parser.parse_args()

    run_streaming_extraction(
        limit=args.limit, shard_size=args.shard_size, upload_to_gcs=not args.no_gcs_upload
    )
