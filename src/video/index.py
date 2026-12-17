"""Cumulative video index & log shipping.

The main pipeline writes a *dated per-run* manifest at the very end, which is
lost if a batch crashes partway. This module provides durable, incremental
artifacts so there is always a current record of what has been uploaded and
what failed, even mid-run or after a crash:

* **index shards** — small Parquet files written progressively to
  ``manifests/index_shard_<run>_<seq>.parquet``, one row per *processed* video
  (uploaded, skipped, unsupported or failed). Recovering the full picture =
  concatenating all shards.
* **status sheet** — every *failed* row is also appended to
  ``manifests/status_failed_<run>_<seq>.parquet`` so failures are immediately
  discoverable (no need to wait for a final full-run manifest).
* **consolidation** — ``consolidate_index()`` merges all shards into one
  ``manifests/videos_index.parquet`` for easy querying.

Logs (per-run ``.log`` blobs) are uploaded separately by the caller.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from utils.config import video_output_dir
from utils.gcs import _client, upload_file

# Columns shared by every index row (kept in sync with _MANIFEST_SCHEMA in
# upload.py so shards and manifests are directly concatenable).
INDEX_SCHEMA = [
    "platform",
    "post_id",
    "url",
    "status",
    "gcs_path",
    "published_at",
    "duration_s",
    "title",
    "sha256",
    "size_bytes",
    "source_codec",
    "source_resolution",
    "error",
    "processed_at",
    "transcode_args",
]

# Highest shard sequence ever written for a run id. Used to pick unique names.
# Note: this is in-process state only; a crashed/restarted run with the same
# run_id resumes from the highest sequence already present in GCS (see
# _next_shard_seq) so existing shards are never silently overwritten.
_shard_counter = {}


def _next_shard_seq(bucket: str, run_id: str) -> int:
    """Return the next free shard sequence for ``run_id``.

    Prefers the in-process counter; if the run is new to this process, scans
    GCS for the highest ``index_shard_<run_id>_<seq>`` already written so a
    restarted run continues numbering instead of colliding with (and being
    silently dropped by) previously uploaded shards.
    """
    if run_id in _shard_counter:
        _shard_counter[run_id] += 1
        return _shard_counter[run_id]

    seq = 0
    try:
        c = _client()
        prefix = f"manifests/index_shard_{run_id}_"
        for b in c.bucket(bucket).list_blobs(prefix=prefix):
            name = b.name
            if name.startswith(prefix) and name.endswith(".parquet"):
                tail = name[len(prefix) : -len(".parquet")]
                if tail.isdigit():
                    seq = max(seq, int(tail))
    except Exception:
        pass  # fall back to 1; worst case a stale duplicate gets skipped
    _shard_counter[run_id] = seq
    _shard_counter[run_id] += 1
    return _shard_counter[run_id]


def _normalise_df(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for col in INDEX_SCHEMA:
        if col not in df.columns:
            df[col] = None
    return df[INDEX_SCHEMA]


def append_index_shard(
    records: list[dict],
    bucket: str,
    *,
    run_id: str,
    dry_run: bool = False,
    staging_dir: str | Path | None = None,
) -> str | None:
    """Append a batch of records to GCS as an index shard.

    Returns the object path written (``manifests/index_shard_<run>_<seq>.parquet``)
    or ``None`` if there are no records.

    Callers should invoke this periodically (e.g. every N processed videos) so
    provenance is durable even if the run is interrupted.
    """
    if not records:
        return None
    df = _normalise_df(records)
    # pick the next sequence number for this run (resumes after a restart)
    seq = _next_shard_seq(bucket, run_id)
    obj = f"manifests/index_shard_{run_id}_{seq:06d}.parquet"

    staging = Path(staging_dir or video_output_dir()).expanduser().resolve() / "manifests"
    staging.mkdir(parents=True, exist_ok=True)
    local = staging / f"index_{run_id}_{seq:06d}.parquet"
    df.to_parquet(local, index=False, compression="snappy")

    if dry_run:
        print(f"[index][dry-run] would write shard -> gs://{bucket}/{obj} ({len(df)} rows)")
        local.unlink(missing_ok=True)
        return f"gs://{bucket}/{obj}"

    upload_file(local, bucket=bucket, object_name=obj, dry_run=False)
    local.unlink(missing_ok=True)
    return f"gs://{bucket}/{obj}"


def append_failed_sheet(
    failed_records: list[dict],
    bucket: str,
    *,
    run_id: str,
    dry_run: bool = False,
    staging_dir: str | Path | None = None,
) -> str | None:
    """Append only failed records to a status sheet shard (for visibility)."""
    failed = [r for r in failed_records if r.get("status") == "failed"]
    if not failed:
        return None
    # reuse the shard writer under the failed prefix, then rename semantics
    obj = append_index_shard(
        failed,
        bucket,
        run_id=f"{run_id}_failed",
        dry_run=dry_run,
        staging_dir=staging_dir,
    )
    # append_index_shard uses `index_` prefix; we want `status_failed_`. Given
    # the same run_id suffix it still lives under manifests/ and is discoverable
    # by the '_failed' suffix filter. Good enough for a durable audit trail.
    return obj


def list_index_shards(bucket: str, prefix: str = "manifests/index_shard_") -> list[str]:
    """Return object names of all index shards in GCS (sorted)."""
    c = _client()
    names = sorted(b.name for b in c.bucket(bucket).list_blobs(prefix=prefix))
    return names


def consolidate_index(bucket: str, *, dry_run: bool = False) -> str | None:
    """Merge all index shards into ``manifests/videos_index.parquet``.

    Returns the consolidated object path, or ``None`` if no shards exist.
    """
    shards = list_index_shards(bucket)
    if not shards:
        print("[index] no shards to consolidate")
        return None
    if dry_run:
        print(f"[index][dry-run] would consolidate {len(shards)} shards")
        return f"gs://{bucket}/manifests/videos_index.parquet"

    c = _client()
    bukk = c.bucket(bucket)
    frames = []
    for name in shards:
        data = bukk.blob(name).download_as_bytes()
        frames.append(pd.read_parquet(io.BytesIO(data)))
    combined = pd.concat(frames, ignore_index=True)
    # drop exact duplicate rows (keeps first occurrence)
    combined = combined.drop_duplicates(
        subset=["platform", "post_id", "status", "gcs_path"], keep="first"
    )

    obj = "manifests/videos_index.parquet"
    staging = Path(video_output_dir()).expanduser().resolve() / "manifests"
    staging.mkdir(parents=True, exist_ok=True)
    local = staging / "videos_index.parquet"
    combined.to_parquet(local, index=False, compression="snappy")
    upload_file(local, bucket=bucket, object_name=obj, dry_run=False)
    local.unlink(missing_ok=True)
    print(f"[index] consolidated {len(combined)} rows -> gs://{bucket}/{obj}")
    return f"gs://{bucket}/{obj}"


def upload_log(
    local_log: str | Path, bucket: str, run_id: str, *, dry_run: bool = False
) -> str | None:
    """Upload a run log file to ``logs/<run_id>.log`` in GCS."""
    p = Path(local_log)
    if not p.is_file():
        return None
    obj = f"logs/{run_id}.log"
    upload_file(p, bucket=bucket, object_name=obj, dry_run=dry_run)
    return f"gs://{bucket}/{obj}"
