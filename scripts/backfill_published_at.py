#!/usr/bin/env python
"""Backfill ``published_at`` (real yt-dlp timestamps) into posts_clean.parquet.

The raw vendor CSV has no timestamp column, but the GCS upload manifests
(``manifests/index_shard_*.parquet``) recorded the platform's real publish
timestamp for every video processed through the pipeline (~96% of rows).

This script:
  1. Downloads all GCS manifests (or reads local ``data/videos/manifests/*``).
  2. Builds a ``url -> published_at`` map (deduped, prefers non-null values).
  3. Adds ``published_at`` to posts_clean.parquet (backup kept) so the temporal
     features (hour_sin, day_of_week, is_weekend) become REAL instead of 0.

Usage:
    source .venv/bin/activate
    python scripts/backfill_published_at.py [--local]
"""

from __future__ import annotations

import argparse
import io
import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.config import (  # noqa: E402
    PROJECT_ROOT,
    gcp_project_id,
    gcs_processed_bucket,
)

POSTS = PROJECT_ROOT / "data" / "processed" / "posts_clean.parquet"

logger = logging.getLogger(__name__)


def load_manifests(local_only: bool) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    local_dir = PROJECT_ROOT / "data" / "videos" / "manifests"
    for p in sorted(local_dir.glob("*.parquet")):
        try:
            frames.append(pd.read_parquet(p))
        except Exception as exc:
            logger.warning("Skipping unreadable local manifest %s: %s", p.name, exc)

    if not local_only:
        from google.cloud import storage

        client = storage.Client(project=gcp_project_id())
        bucket = client.bucket(gcs_processed_bucket())
        for blob in bucket.list_blobs(prefix="manifests/"):
            if not blob.name.endswith(".parquet"):
                continue
            try:
                frames.append(pd.read_parquet(io.BytesIO(blob.download_as_bytes())))
            except Exception as exc:
                logger.warning("Skipping unreadable GCS manifest %s: %s", blob.name, exc)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="Only read local manifests (no GCS)")
    args = parser.parse_args()

    posts = pd.read_parquet(POSTS)
    if "published_at" in posts.columns:
        existing = int(posts["published_at"].notna().sum())
        print(f"posts_clean already has {existing:,} non-null published_at values; merging")

    manifests = load_manifests(local_only=args.local)
    if manifests.empty or "published_at" not in manifests.columns:
        print("No manifest rows with published_at were found.")
        sys.exit(2)

    # Dedupe by URL: prefer non-null published_at.
    m = manifests.dropna(subset=["url"]).copy()
    m["_has_ts"] = m["published_at"].notna()
    m = m.sort_values("_has_ts", ascending=False).drop_duplicates(subset=["url"], keep="first")
    url_map = dict(zip(m["url"], m["published_at"], strict=True))
    print(
        f"Manifest rows: {len(manifests):,} | unique URLs with published_at: "
        f"{sum(1 for v in url_map.values() if pd.notna(v)):,}"
    )

    # Match against posts_clean by URL.
    urls = posts["url"].astype(str)
    matched = urls.map(lambda u: url_map.get(u, pd.NA))
    print(
        f"URL-Matches: {int(matched.notna().sum()):,} / {len(posts):,} "
        f"({matched.notna().sum() / len(posts) * 100:.1f}%)"
    )

    # Backup + write.
    backup = POSTS.with_name("posts_clean_no_published_at.parquet")
    if not backup.is_file():
        shutil.copy2(POSTS, backup)
        print(f"Backup → {backup.name}")

    posts["published_at"] = matched
    posts.to_parquet(POSTS, index=False)

    # Sanity: hour-of-day distribution must be spread across 24h.
    if matched.notna().any():
        ts = pd.to_datetime(posts["published_at"], errors="coerce", utc=True)
        hours = ts.dt.hour.dropna()
        print(
            f"published_at: {len(hours):,} parseable | hours covered: {hours.nunique()}/24 "
            f"(mean {hours.mean():.1f}Z) | weekend share: {(ts.dt.dayofweek >= 5).mean() * 100:.1f}%"
        )
    print(f"Wrote posts_clean: {POSTS}")


if __name__ == "__main__":
    main()
