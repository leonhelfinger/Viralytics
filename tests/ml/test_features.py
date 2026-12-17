"""Tests for Multimodal Feature Extraction (Phase 1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.features.audio import extract_audio_features
from src.ml.features.pipeline import MultimodalFeatureExtractor
from src.ml.features.text_meta import extract_text_meta_features
from src.ml.features.visual import extract_visual_features


def test_visual_feature_extraction_fallback_on_missing_file():
    feats = extract_visual_features("non_existent_video.mp4")
    assert isinstance(feats, dict)
    assert "visual_embedding_mean" in feats
    assert isinstance(feats["visual_embedding_mean"], np.ndarray)
    assert len(feats["visual_embedding_mean"]) in (128, 512)
    assert "visual_embedding_max" in feats
    assert "hook_visual_embedding" in feats
    assert feats["scene_cut_count"] == 0
    assert feats["hook_motion_score"] == 0.0


def test_visual_feature_extraction_histogram_mode():
    feats = extract_visual_features("non_existent_video.mp4", embedder="histogram")
    assert len(feats["visual_embedding_mean"]) == 128
    assert len(feats["visual_embedding_max"]) == 128


def test_text_meta_feature_extraction():
    feats = extract_text_meta_features(
        content="Epic rugby try against Australia! 🔥🏉 #AllBlacks #Rugby #Viral",
        platform="TT",
        duration_s=15.0,
        published_at="2025-08-15T18:30:00Z",
        year=2025,
    )
    assert feats["text_char_len"] > 0
    assert feats["text_hashtag_count"] == 3
    assert feats["text_emoji_count"] >= 2
    assert feats["platform_TT"] == 1.0
    assert feats["platform_FB"] == 0.0
    assert isinstance(feats["text_embedding"], np.ndarray)
    assert len(feats["text_embedding"]) == 64
    assert np.linalg.norm(feats["text_embedding"]) > 0.9


def test_audio_feature_extraction_graceful_fallback():
    feats = extract_audio_features("non_existent_audio.mp4")
    assert isinstance(feats, dict)
    assert "has_audio" in feats
    assert feats["has_audio"] is False
    assert feats["wpm"] == 0.0
    assert feats["rms_energy_mean"] == 0.0
    assert feats["has_transcript"] == 0.0
    assert feats["transcript_word_count"] == 0
    assert feats["speech_fraction"] == 0.0


def test_multimodal_pipeline_single_and_flatten():
    extractor = MultimodalFeatureExtractor()
    feats = extractor.extract_single(
        video_path=None,
        content="Awesome match highlights #NZvsSA",
        platform="IG",
        duration_s=25.0,
        use_cache=False,
    )
    assert "visual_embedding_mean" in feats
    assert "text_embedding" in feats
    assert feats["platform_IG"] == 1.0

    vec, col_names = extractor.to_flat_feature_vector(feats)
    assert isinstance(vec, np.ndarray)
    assert len(vec) == len(col_names)
    assert len(vec) > 100


def test_pipeline_no_watch_hours_leakage():
    extractor = MultimodalFeatureExtractor()
    df_sample = pd.DataFrame(
        [
            {
                "content": "Sample post #rugby",
                "platform": "IG",
                "hours": 64.5,  # Watch-hours metric, must NOT leak into duration_s
                "published_at": "2024-01-01T12:00:00Z",
                "year": 2024,
            }
        ]
    )
    df_feat = extractor.extract_dataframe(df_sample)
    # Ensure duration_s is 0.0 or not 64.5 * 3600 (232,200s)
    assert df_feat["duration_s"].iloc[0] == 0.0


@pytest.mark.integration
def test_transcribe_audio_whisper_derives_duration_from_wav(tmp_path):
    import wave

    import src.ml.features.audio as audio_mod
    from src.ml.features.audio import transcribe_audio_whisper

    pytest.importorskip("whisper")

    # The unit under test is the WAV-header duration FALLBACK, not the model
    # itself — use the small cached model ("tiny") so the test stays fast; the
    # production config ("base") is exercised by the cloud/serving images.
    orig = audio_mod.WHISPER_MODEL_NAME
    audio_mod.WHISPER_MODEL_NAME = "tiny"
    audio_mod._WHISPER_MODEL_INSTANCE = None
    try:
        # Create a 2-second silent WAV file
        wav_path = tmp_path / "test_tone.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00" * 32000 * 2)

        res = transcribe_audio_whisper(wav_path)
        assert isinstance(res, dict)
        assert "transcript" in res
        assert "audio_duration_s" in res
        assert res["audio_duration_s"] == pytest.approx(2.0, rel=0.1)
    finally:
        audio_mod.WHISPER_MODEL_NAME = orig
        audio_mod._WHISPER_MODEL_INSTANCE = None


def test_text_embedding_subprocess_determinism():
    """Assert the same text yields identical embeddings across two separate Python subprocesses."""
    import subprocess
    import sys

    caption = "Epic rugby try against Australia! 🔥🏉 #AllBlacks #Rugby #Viral"
    code = f"""
import numpy as np
from src.ml.features.text_meta import extract_text_meta_features
feats = extract_text_meta_features(content="{caption}", platform="TT")
print(",".join(map(str, feats["text_embedding"].tolist())))
"""
    res1 = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    res2 = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    arr1 = np.array([float(x) for x in res1.stdout.strip().split(",")])
    arr2 = np.array([float(x) for x in res2.stdout.strip().split(",")])

    np.testing.assert_array_almost_equal(arr1, arr2, decimal=6)


def test_cache_versioning_isolation(tmp_path):
    """Assert feature cache keys respect FEATURE_VERSION."""
    from src.ml.config import FEATURE_VERSION

    extractor = MultimodalFeatureExtractor(cache_dir=tmp_path)
    feats = extractor.extract_single(
        video_path=None,
        content="Testing cache version isolation #rugby",
        platform="FB",
        use_cache=True,
    )
    assert "text_embedding" in feats
    cached_files = list(tmp_path.glob(f"feat_{FEATURE_VERSION}_*.npz"))
    assert len(cached_files) == 1
    assert FEATURE_VERSION in cached_files[0].name


def test_video_file_resolver(tmp_path):
    """Assert VideoFileResolver resolves files across manifests, stems, and URLs."""
    from src.ml.features.pipeline import VideoFileResolver

    # Create dummy video dir structure
    fb_dir = tmp_path / "facebook"
    ig_dir = tmp_path / "instagram"
    m_dir = tmp_path / "manifests"
    fb_dir.mkdir(parents=True)
    ig_dir.mkdir(parents=True)
    m_dir.mkdir(parents=True)

    # Create sample video files
    (fb_dir / "123456789_480p.mp4").write_bytes(b"dummy")
    (ig_dir / "C-R0zoex_pv.mp4").write_bytes(b"dummy")

    # Create manifest
    m_df = pd.DataFrame(
        [
            {
                "platform": "facebook",
                "post_id": "manifest_post_100",
                "url": "https://www.facebook.com/watch/?v=123456789",
                "status": "success",
            }
        ]
    )
    m_df.to_parquet(m_dir / "index_001.parquet")

    resolver = VideoFileResolver(video_dir=tmp_path)

    # 1. Exact manifest match by URL
    res1 = resolver.resolve(platform="FB", url="https://www.facebook.com/watch/?v=123456789")
    assert res1 is not None
    assert res1.name == "123456789_480p.mp4"

    # 2. Exact disk match by media ID (Instagram shortcode)
    res2 = resolver.resolve(platform="IG", url="https://www.instagram.com/reel/C-R0zoex_pv/")
    assert res2 is not None
    assert res2.name == "C-R0zoex_pv.mp4"

    # 3. Numeric stem match
    res3 = resolver.resolve(platform="FB", url="https://www.facebook.com/reel/123456789")
    assert res3 is not None
    assert res3.name == "123456789_480p.mp4"

    # 4. Unmatched
    res4 = resolver.resolve(platform="TT", url="https://www.tiktok.com/@user/video/999999999")
    assert res4 is None
