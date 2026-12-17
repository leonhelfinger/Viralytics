"""Unified Multimodal Feature Extraction Pipeline with disk caching."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ml.config import (
    EMBEDDING_DIM_TEXT,
    EMBEDDING_DIM_VISUAL,
    EXTRACT_AUDIO_DEFAULT,
    FEATURE_VERSION,
    FEATURES_DIR,
    WHISPER_MODEL_NAME,
    ensure_ml_directories,
)
from src.ml.features.audio import extract_audio_features
from src.ml.features.text_meta import extract_content_meta_features, extract_text_meta_features
from src.ml.features.visual import extract_visual_features

logger = logging.getLogger("minions.features.pipeline")


class VideoFileResolver:
    """Fast hierarchical resolver from DataFrame rows/URLs to local video files.

    Indexes manifests in `data/videos/manifests/` and disk files in `data/videos/{platform}/`.
    Matches by hierarchy:
      1. Manifest exact URL
      2. Manifest exact ID / Post ID
      3. Exact disk file match (stem or clean_stem without _480p / stream tags)
      4. Numeric stem equality
      5. Prefix / substring match of numeric ID
    """

    def __init__(self, video_dir: Path | str | None = None) -> None:
        from utils.config import PROJECT_ROOT

        self.v_base = (
            Path(video_dir)
            if video_dir
            else (
                PROJECT_ROOT / "data" / "videos"
                if (PROJECT_ROOT / "data" / "videos").exists()
                else None
            )
        )
        self.plat_folder_map = {
            "ig": "instagram",
            "instagram": "instagram",
            "fb": "facebook",
            "facebook": "facebook",
            "tt": "tiktok",
            "tiktok": "tiktok",
            "yt": "youtube",
            "youtube": "youtube",
        }
        self.manifest_map: dict[tuple[str, str], Path] = {}
        self.disk_index: dict[str, list[tuple[str, str, list[str], Path]]] = {}
        self.resolution_counts: dict[str, int] = {
            "manifest_url": 0,
            "manifest_id": 0,
            "exact_file": 0,
            "numeric_stem": 0,
            "substring": 0,
            "unmatched": 0,
        }
        self._build_indices()

    def _build_indices(self) -> None:
        if not self.v_base or not self.v_base.is_dir():
            return

        from src.video.download import media_id_from_url

        # 1. Index manifests
        m_dir = self.v_base / "manifests"
        if m_dir.is_dir():
            for p in m_dir.glob("*.parquet"):
                try:
                    mdf = pd.read_parquet(p)
                    for _, row in mdf.iterrows():
                        plat = str(row.get("platform", "")).lower().strip()
                        plat_folder = self.plat_folder_map.get(plat, plat)
                        url = str(row.get("url", "")).strip()
                        pid = str(row.get("post_id", "")).strip()

                        found = None
                        for check_id in [pid, media_id_from_url(url) if url else ""]:
                            if not check_id:
                                continue
                            for fname in [f"{check_id}.mp4", f"{check_id}_480p.mp4"]:
                                cand = self.v_base / plat_folder / fname
                                if cand.is_file():
                                    found = cand
                                    break
                            if found:
                                break
                        if found:
                            if url:
                                self.manifest_map[(plat_folder, url)] = found
                            if pid:
                                self.manifest_map[(plat_folder, pid)] = found
                except Exception:
                    pass

        # 2. Index disk files
        for plat_folder in ["facebook", "instagram", "tiktok", "youtube"]:
            pdir = self.v_base / plat_folder
            if not pdir.is_dir():
                continue
            flist = []
            for f in pdir.glob("*.mp4"):
                stem = f.stem
                clean_stem = re.sub(r"(_480p|\.f[0-9]+)$", "", stem)
                nums = re.findall(r"\d{6,}", stem)
                flist.append((stem, clean_stem, nums, f))
            self.disk_index[plat_folder] = flist

    def resolve(
        self, platform: str, url: str | None = None, post_id: str | None = None
    ) -> Path | None:
        """Resolve a row's platform and identifiers to a local video file path."""
        if not self.v_base:
            self.resolution_counts["unmatched"] += 1
            return None

        from src.video.download import media_id_from_url

        raw_plat = str(platform).lower().strip()
        plat_folder = self.plat_folder_map.get(raw_plat, raw_plat)
        flist = self.disk_index.get(plat_folder, [])

        url_str = str(url).strip() if url and pd.notna(url) else ""
        pid_str = str(post_id).strip() if post_id and pd.notna(post_id) else ""
        mid = media_id_from_url(url_str) if url_str else ""

        # Strategy 1: Manifest exact URL
        if url_str and (plat_folder, url_str) in self.manifest_map:
            self.resolution_counts["manifest_url"] += 1
            return self.manifest_map[(plat_folder, url_str)]

        # Strategy 2: Manifest exact ID / Post ID
        for k in [pid_str, mid]:
            if k and (plat_folder, k) in self.manifest_map:
                self.resolution_counts["manifest_id"] += 1
                return self.manifest_map[(plat_folder, k)]

        # Strategy 3: Exact file match (stem or clean_stem)
        ids_to_try = [i for i in [pid_str, mid] if i]
        for check_id in ids_to_try:
            for stem, clean_stem, _, fpath in flist:
                if check_id == stem or check_id == clean_stem:
                    self.resolution_counts["exact_file"] += 1
                    return fpath

        # Strategy 4: Numeric stem equality
        url_nums = re.findall(r"\d{6,}", url_str) + re.findall(r"\d{6,}", pid_str)
        if url_nums:
            for u_num in url_nums:
                for _, clean_stem, f_nums, fpath in flist:
                    if u_num in f_nums or u_num == clean_stem:
                        self.resolution_counts["numeric_stem"] += 1
                        return fpath

        # Strategy 5: Prefix / Substring match (min length 6)
        for check_id in ids_to_try:
            if len(check_id) >= 6:
                for stem, clean_stem, _, fpath in flist:
                    if (
                        check_id in stem
                        or stem in check_id
                        or check_id in clean_stem
                        or clean_stem in check_id
                    ):
                        self.resolution_counts["substring"] += 1
                        return fpath

        self.resolution_counts["unmatched"] += 1
        return None


class MultimodalFeatureExtractor:
    """Extracts, merges, and caches visual, audio, text, and metadata features."""

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        ensure_ml_directories()
        self.cache_dir = Path(cache_dir or FEATURES_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def extract_single(
        self,
        video_path: str | Path | None,
        content: str | None = None,
        platform: str = "IG",
        duration_s: float | None = None,
        published_at: str | None = None,
        year: int | None = None,
        use_cache: bool = True,
        extract_audio: bool = EXTRACT_AUDIO_DEFAULT,
        category_l0: str | None = None,
        category_l1: str | None = None,
        category_l2: str | None = None,
    ) -> dict[str, Any]:
        """Extract multimodal features for a single post/video."""
        # 1. Generate version-aware cache key
        vpath = Path(video_path) if video_path else None
        v_mtime = vpath.stat().st_mtime if vpath and vpath.is_file() else 0.0
        cache_key_raw = (
            f"{FEATURE_VERSION}_{WHISPER_MODEL_NAME}_{str(video_path)}_{v_mtime}_{content}_{platform}_"
            f"{duration_s}_{published_at}_{year}_{extract_audio}_{category_l0}_{category_l1}_{category_l2}"
        )
        cache_hash = hashlib.sha256(cache_key_raw.encode("utf-8")).hexdigest()[:16]
        cache_file = self.cache_dir / f"feat_{FEATURE_VERSION}_{cache_hash}.npz"

        if use_cache and cache_file.is_file():
            try:
                loaded = np.load(str(cache_file), allow_pickle=True)
                scalars = json.loads(str(loaded["scalars"]))
                result = dict(scalars)
                for k in loaded.files:
                    if k != "scalars":
                        result[k] = loaded[k]
                return result
            except Exception:
                pass

        # 2. Extract features (visual frame embeddings + audio dynamics/STT + text metadata)
        visual_feats = (
            extract_visual_features(vpath)
            if vpath and vpath.is_file()
            else extract_visual_features("")
        )
        audio_feats = (
            extract_audio_features(vpath)
            if (extract_audio and vpath and vpath.is_file())
            else extract_audio_features("")
        )
        text_feats = extract_text_meta_features(
            content=content,
            platform=platform,
            duration_s=duration_s or visual_feats.get("duration_s", 0.0),
            published_at=published_at,
            year=year,
        )
        content_meta = extract_content_meta_features(
            category_l0=category_l0,
            category_l1=category_l1,
            category_l2=category_l2,
            published_at=published_at,
        )

        merged = {}
        merged.update(visual_feats)
        merged.update(audio_feats)
        merged.update(text_feats)
        merged.update(content_meta)

        # 3. Cache to disk
        if use_cache:
            scalars = {}
            arrays = {}
            for k, v in merged.items():
                if isinstance(v, np.ndarray):
                    arrays[k] = v
                else:
                    scalars[k] = v
            arrays["scalars"] = json.dumps(scalars)
            try:
                np.savez_compressed(cache_file, **arrays)
            except Exception:
                pass

        return merged

    def to_flat_feature_vector(self, feat_dict: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
        """Flatten dictionary into unified 1D numerical array for ML algorithms."""
        flat_vals = []
        col_names = []

        scalar_keys = [
            # Visual dynamics
            "hook_motion_score",
            "hook_visual_intensity",
            "scene_cut_count",
            "avg_brightness",
            "avg_contrast",
            "frame_count_sampled",
            "duration_s",
            # Audio & Speech dynamics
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
            # Text & Linguistic metadata
            "char_count",
            "word_count",
            "sentence_count",
            "emoji_count",
            "hashtag_count",
            "mention_count",
            "url_count",
            "question_mark_count",
            "exclamation_count",
            "has_cta_flag",
            "uppercase_ratio",
            "readability_fog",
            "sentiment_score",
            # Temporal & Categorical metadata
            "is_weekend",
            "hour_sin",
            "hour_cos",
            "day_of_week_sin",
            "day_of_week_cos",
            "platform_fb",
            "platform_ig",
            "platform_tt",
            "platform_yt",
        ]

        for k in scalar_keys:
            val = feat_dict.get(k, 0.0)
            if isinstance(val, bool):
                flat_vals.append(1.0 if val else 0.0)
            elif val is None or pd.isna(val):
                flat_vals.append(0.0)
            else:
                try:
                    flat_vals.append(float(val))
                except (ValueError, TypeError):
                    flat_vals.append(0.0)
            col_names.append(k)

        # Content-metadata features (category one-hots + has_published_at flag).
        # Expanded in DETERMINISTIC sorted order so matrix build and online
        # inference agree; unknown values at inference simply produce columns
        # the model does not know (dropped by the model's reindex).
        content_meta_keys = sorted(
            k
            for k in feat_dict
            if k.startswith(("category_l0_", "category_l1_", "category_l2_", "has_published_at"))
        )
        for k in content_meta_keys:
            val = feat_dict.get(k, 0.0)
            flat_vals.append(1.0 if (isinstance(val, bool) and val) else float(val or 0.0))
            col_names.append(k)

        # Multimodal Embeddings (Visual Mean, Visual Max, Hook Visual, Text)
        emb_configs = [
            ("visual_embedding_mean", EMBEDDING_DIM_VISUAL),
            ("visual_embedding_max", EMBEDDING_DIM_VISUAL),
            ("hook_visual_embedding", EMBEDDING_DIM_VISUAL),
            ("text_embedding", EMBEDDING_DIM_TEXT),
        ]

        for emb_key, default_dim in emb_configs:
            arr = feat_dict.get(emb_key)
            if isinstance(arr, np.ndarray) and arr.size > 0:
                flat_arr = arr.flatten().astype(np.float32)
                flat_vals.extend(flat_arr.tolist())
                col_names.extend([f"{emb_key}_{i}" for i in range(len(flat_arr))])
            else:
                dim = default_dim
                flat_vals.extend([0.0] * dim)
                col_names.extend([f"{emb_key}_{i}" for i in range(dim)])

        return np.array(flat_vals, dtype=np.float32), col_names

    def extract_dataframe(
        self,
        df: pd.DataFrame,
        video_dir: Path | str | None = None,
        use_cache: bool = True,
        extract_audio: bool = EXTRACT_AUDIO_DEFAULT,
    ) -> pd.DataFrame:
        """Extract multimodal features for a DataFrame of posts with hierarchical video resolution."""
        resolver = VideoFileResolver(video_dir=video_dir)

        records = []
        for _, row in df.iterrows():
            vfile = resolver.resolve(
                platform=str(row.get("platform", "IG")),
                url=row.get("url"),
                post_id=row.get("post_id"),
            )

            # Resolve duration_s only from true video metadata, never from watch-hours engagement label
            raw_dur = row.get("duration_s")
            dur_s = (
                float(raw_dur)
                if (raw_dur is not None and pd.notna(raw_dur) and float(raw_dur) > 0)
                else None
            )

            feat = self.extract_single(
                video_path=vfile,
                content=row.get("content"),
                platform=str(row.get("platform", "IG")),
                duration_s=dur_s,
                published_at=row.get("published_at"),
                year=row.get("year"),
                use_cache=use_cache,
                extract_audio=extract_audio if vfile else False,
                category_l0=row.get("category_l0"),
                category_l1=row.get("category_l1"),
                category_l2=row.get("category_l2"),
            )
            vec, names = self.to_flat_feature_vector(feat)
            row_dict = dict(zip(names, vec, strict=True))
            row_dict["url"] = row.get("url")
            row_dict["platform"] = row.get("platform")
            records.append(row_dict)

        logger.info(
            "Feature extraction video resolution: %s (matched: %d / %d = %.2f%%)",
            resolver.resolution_counts,
            len(df) - resolver.resolution_counts.get("unmatched", 0),
            len(df),
            (len(df) - resolver.resolution_counts.get("unmatched", 0)) / max(1, len(df)) * 100.0,
        )
        return pd.DataFrame(records)
