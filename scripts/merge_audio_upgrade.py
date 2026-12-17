"""Merge whisper-base audio features and REAL text features into the feature matrix.

This is the post-``m8hnv`` step. It rebuilds ``full_feature_matrix.parquet`` from
three sources, keeping the column vocabulary produced by
``MultimodalFeatureExtractor.to_flat_feature_vector`` so the retrain script is
unaffected:

* **Visual (CLIP) + visual scalars**  — copied positionally from the existing
  matrix (those features are already real and were extracted in the cloud).
* **Audio (whisper-base)**            — from the ``ml/features_audio/shards/``
  GCS shards, matched by ``media_id``.
* **Text + temporal + platform one-hot** — freshly computed from
  ``posts_clean.parquet`` content with the CURRENT ``extract_text_meta_features``
  (the old cloud image predated the canonical-key fix, leaving ``char_count``,
  hashtags, sentiment and every platform one-hot permanently zero).

Idempotent: rows without a matching audio shard fall back to zero audio; rows
without a URL mapping keep zero visual features (same convention as before).

Usage:
    source .venv/bin/activate
    python scripts/merge_audio_upgrade.py
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.features.pipeline import MultimodalFeatureExtractor  # noqa: E402
from src.ml.features.text_meta import (  # noqa: E402
    extract_content_meta_features,
    extract_text_meta_features,
)
from src.video.download import media_id_from_url  # noqa: E402
from utils.config import (  # noqa: E402
    PROJECT_ROOT,
    gcp_project_id,
    gcs_processed_bucket,
)

MATRIX_PATH = PROJECT_ROOT / "data" / "ml" / "features" / "full_feature_matrix.parquet"
POSTS_PATH = PROJECT_ROOT / "data" / "processed" / "posts_clean.parquet"
OUT_DIR = PROJECT_ROOT / "data" / "ml" / "features"
SUMMARY_PATH = PROJECT_ROOT / "data" / "ml" / "evaluation" / "audio_upgrade_summary.json"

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
VISUAL_SCALARS = [
    "hook_motion_score",
    "hook_visual_intensity",
    "scene_cut_count",
    "avg_brightness",
    "avg_contrast",
    "frame_count_sampled",
    "duration_s",
]


def _col_groups(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Return (visual scalar cols, mean-emb cols, max-emb cols, hook-emb cols)."""
    mean = [c for c in df.columns if c.startswith("visual_embedding_mean_")]
    max_ = [c for c in df.columns if c.startswith("visual_embedding_max_")]
    hook = [c for c in df.columns if c.startswith("hook_visual_embedding_")]
    return mean, max_, hook


def _load_audio_shards(local_dir: str | None) -> tuple[dict[str, dict], int, int]:
    """Load whisper-base audio records keyed by media_id.

    Prefers ``local_dir`` (already downloaded); otherwise pulls the GCS shards.
    Returns (media_id -> audio dict, total rows, unique media_ids).
    """
    frames = []
    if local_dir:
        shard_files = sorted(Path(local_dir).glob("*.parquet"))
        for p in shard_files:
            frames.append(pd.read_parquet(p))
    else:
        from google.cloud import storage

        client = storage.Client(project=gcp_project_id())
        bucket = client.bucket(gcs_processed_bucket())
        for blob in bucket.list_blobs(prefix="ml/features_audio/shards/"):
            if not blob.name.endswith(".parquet"):
                continue
            frames.append(pd.read_parquet(io.BytesIO(blob.download_as_bytes())))

    if not frames:
        return {}, 0, 0

    df = pd.concat(frames, ignore_index=True)
    total_rows = len(df)
    df = df.drop_duplicates(subset=["media_id"], keep="last") if "media_id" in df.columns else df
    lookup: dict[str, dict] = {}
    for _, row in df.iterrows():
        mid = str(row.get("media_id", "") or "")
        if not mid:
            continue
        lookup[mid] = {c: row.get(c, 0.0) for c in AUDIO_COLS}
    return lookup, total_rows, len(lookup)


def main() -> None:
    local_shards = sys.argv[1] if len(sys.argv) > 1 else None
    if local_shards and not Path(local_shards).is_dir():
        print(f"[!] Shard-Verzeichnis nicht gefunden: {local_shards}")
        sys.exit(2)

    print("Lade posts_clean …")
    posts = pd.read_parquet(POSTS_PATH)
    print("Lade bestehende Matrix …")
    matrix = pd.read_parquet(MATRIX_PATH)

    if len(posts) != len(matrix):
        print(
            f"[!] Zeilen-Mismatch: posts={len(posts)} matrix={len(matrix)}. "
            "Positionsgetreue Zuordnung wäre falsch — Abbruch."
        )
        sys.exit(3)

    # Sanity: platform column must align positionally.
    plat_posts = posts["platform"].astype(str).str.upper()
    plat_matrix = matrix["platform"].astype(str).str.upper()
    mismatches = int((plat_posts.to_numpy() != plat_matrix.to_numpy()).sum())
    print(f"Positions-Validierung: {mismatches} von {len(posts)} Platform-Abweichungen")
    if mismatches > len(posts) * 0.01:
        print("[!] Zu viele Abweichungen — Abbruch (Matrix ist nicht positionsgetreu).")
        sys.exit(4)

    print("Lade whisper-base Audio-Shards …")
    audio_lookup, shard_rows, shard_unique = _load_audio_shards(local_shards)
    print(f"  {shard_rows} Shard-Zeilen, {shard_unique} eindeutige media_ids")

    mean_cols, max_cols, hook_cols = _col_groups(matrix)
    extractor = MultimodalFeatureExtractor()

    # Backup the old (whisper-tiny) matrix before overwriting.
    backup = OUT_DIR / "full_feature_matrix_v1_whisper_tiny.parquet"
    if not backup.is_file():
        shutil.copy2(MATRIX_PATH, backup)
        print(f"Backup der alten Matrix → {backup.name}")

    records = []
    stats = {"total": 0, "audio_base": 0, "clip_real": 0, "text_real": 0}
    for i, (_, row) in enumerate(posts.iterrows()):
        url = str(row.get("url", "") or "")
        platform = str(row.get("platform", "IG"))
        # IMPORTANT: match the cloud job's convention — media_id_from_url(url)
        # WITHOUT the platform argument. The extraction/audio jobs derive the
        # id exactly this way (videos/<folder>/<mid>.mp4), and passing the
        # platform hint produces different ids for ~12% of rows.
        mid = media_id_from_url(url) if url else ""

        old = matrix.iloc[i]

        feat: dict = {}
        # Visual scalars + embeddings (real, from matrix)
        for c in VISUAL_SCALARS:
            v = old.get(c, 0.0)
            feat[c] = 0.0 if pd.isna(v) else float(v)
        feat["visual_embedding_mean"] = old[mean_cols].to_numpy(dtype=np.float32)
        feat["visual_embedding_max"] = old[max_cols].to_numpy(dtype=np.float32)
        feat["hook_visual_embedding"] = old[hook_cols].to_numpy(dtype=np.float32)

        # Audio (whisper-base)
        audio = audio_lookup.get(mid)
        if audio:
            feat.update(audio)
            stats["audio_base"] += 1
        else:
            feat.update({c: 0.0 for c in AUDIO_COLS})

        # Text + platform one-hot + temporal (REAL, current code)
        duration_s = feat.get("duration_s", 0.0)
        text_feats = extract_text_meta_features(
            content=row.get("content"),
            platform=platform,
            duration_s=duration_s if duration_s and not pd.isna(duration_s) else None,
            published_at=row.get("published_at"),
            year=row.get("year"),
        )
        feat.update(text_feats)
        content_meta = extract_content_meta_features(
            category_l0=row.get("category_l0"),
            category_l1=row.get("category_l1"),
            category_l2=row.get("category_l2"),
            published_at=row.get("published_at"),
        )
        feat.update(content_meta)

        vec, names = extractor.to_flat_feature_vector(feat)
        rec = dict(zip(names, vec, strict=True))
        rec["url"] = url
        rec["platform"] = platform
        rec["media_id"] = mid
        records.append(rec)
        stats["total"] += 1

    out_df = pd.DataFrame(records)
    out_df.to_parquet(MATRIX_PATH, index=False)
    print(f"Neue Matrix geschrieben: {out_df.shape} → {MATRIX_PATH.name}")

    # Integrity report
    clip_cols = mean_cols + max_cols + hook_cols
    clip_real = int(np.any(out_df[clip_cols].to_numpy(dtype=np.float32) != 0.0, axis=1).sum())
    text_scalar_cols = [
        c
        for c in out_df.columns
        if c in {"char_count", "word_count", "hashtag_count", "sentiment_score", "readability_fog"}
    ]
    text_real = int(
        np.any(out_df[text_scalar_cols].to_numpy(dtype=np.float32) != 0.0, axis=1).sum()
    )
    stats["clip_real"] = clip_real
    stats["text_real"] = text_real

    summary = {
        "matrix_shape": list(out_df.shape),
        "total_rows": stats["total"],
        "rows_with_whisper_base_audio": stats["audio_base"],
        "rows_with_real_clip": clip_real,
        "rows_with_real_text_scalars": text_real,
        "audio_shard_rows": shard_rows,
        "audio_shard_unique_media_ids": shard_unique,
        "whisper_model": "base",
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Integrität der neuen Matrix ===")
    print(f"  Zeilen gesamt:            {stats['total']:,}")
    print(
        f"  whisper-base Audio:       {stats['audio_base']:,} "
        f"({stats['audio_base'] / stats['total'] * 100:.1f}%)"
    )
    print(f"  echte CLIP-Embeddings:    {clip_real:,} ({clip_real / stats['total'] * 100:.1f}%)")
    print(f"  echte Text-Skalare:       {text_real:,} ({text_real / stats['total'] * 100:.1f}%)")
    print(f"  Summary → {SUMMARY_PATH.name}")


if __name__ == "__main__":
    main()
