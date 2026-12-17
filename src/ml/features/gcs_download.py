"""Download GCS videos to local ``data/videos`` for visual/audio feature extraction.

The cloud scraper uploads 480p deliverables to
``gs://<GCS_PROCESSED_BUCKET>/videos/<platform>/<media_id>.mp4``. Feature
extraction (cv2 / ffmpeg) needs local files, so this module resolves each post
URL to its media ID and pulls the matching object down idempotently into the
layout that :class:`VideoFileResolver` already indexes.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.video.download import media_id_from_url
from utils.config import PROJECT_ROOT, gcs_processed_bucket, service_account_credentials

PLAT_FOLDER = {"FB": "facebook", "IG": "instagram", "TT": "tiktok", "YT": "youtube"}


def _client():
    from google.cloud import storage

    return storage.Client.from_service_account_json(str(service_account_credentials()))


def _download_one(
    client, bucket, platform: str, folder: str, media_id: str, out_dir: Path
) -> tuple[str, str]:
    dest = out_dir / folder / f"{media_id}.mp4"
    if dest.is_file() and dest.stat().st_size > 0:
        return media_id, "skip"

    blob = bucket.blob(f"videos/{folder}/{media_id}.mp4")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".mp4.part")
    try:
        blob.download_to_filename(str(tmp))
    except Exception:
        tmp.unlink(missing_ok=True)
        return media_id, "missing"
    tmp.rename(dest)
    return media_id, "ok"


def download_videos(
    posts_df: pd.DataFrame,
    limit_per_platform: int | None = None,
    out_dir: Path | str | None = None,
    workers: int = 8,
) -> dict[str, int]:
    """Download GCS videos for ``posts_df`` rows into ``data/videos/<platform>/``.

    Idempotent: existing non-empty files are skipped. Returns counts keyed by
    ``ok`` / ``skip`` / ``missing``.
    """
    out_dir = Path(out_dir) if out_dir else (PROJECT_ROOT / "data" / "videos")
    client = _client()
    bucket = client.bucket(gcs_processed_bucket())

    tasks: list[tuple[str, str, str]] = []
    for _, row in posts_df.iterrows():
        p = str(row.get("platform", "") or "").strip().upper()
        if p not in PLAT_FOLDER:
            continue
        url = str(row.get("url", "") or "")
        mid = media_id_from_url(url) if url else ""
        if mid:
            tasks.append((p, PLAT_FOLDER[p], mid))

    if limit_per_platform is not None:
        counts: dict[str, int] = defaultdict(int)
        limited: list[tuple[str, str, str]] = []
        for t in tasks:
            if counts[t[0]] < limit_per_platform:
                limited.append(t)
                counts[t[0]] += 1
        tasks = limited

    results: dict[str, int] = {"ok": 0, "skip": 0, "missing": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_download_one, client, bucket, p, folder, mid, out_dir)
            for (p, folder, mid) in tasks
        ]
        for fut in as_completed(futs):
            _, status = fut.result()
            results[status] = results.get(status, 0) + 1

    return results
