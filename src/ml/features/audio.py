"""Audio extraction, Speech-to-Text (Whisper), and acoustic dynamics analysis."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

from src.ml.config import AUDIO_SAMPLE_RATE, HOOK_DURATION_SEC, WHISPER_MODEL_NAME


def extract_audio_track(
    video_path: str | Path,
    output_wav: str | Path | None = None,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> Path | None:
    """Extract audio track from video to 16kHz mono WAV using ffmpeg."""
    vpath = Path(video_path)
    if not vpath.is_file():
        return None

    if output_wav is None:
        fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        out = Path(tmp_path)
    else:
        out = Path(output_wav)
        out.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(vpath),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(out),
    ]

    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if res.returncode == 0 and out.is_file() and out.stat().st_size > 44:
            return out
    except Exception:
        pass

    if out.is_file() and output_wav is None:
        out.unlink(missing_ok=True)
    return None


def _compute_audio_dynamics(
    wav_path: Path, hook_sec: float = HOOK_DURATION_SEC
) -> dict[str, float]:
    """Compute RMS energy, dynamic range (dB), and hook-energy metrics from WAV."""
    if not wav_path.is_file():
        return {
            "rms_energy_mean": 0.0,
            "rms_energy_std": 0.0,
            "hook_rms_energy": 0.0,
            "audio_dynamics_db": 0.0,
            "audio_duration_s": 0.0,
        }

    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw_bytes = wf.readframes(n_frames)

        if n_frames == 0 or framerate == 0:
            return {
                "rms_energy_mean": 0.0,
                "rms_energy_std": 0.0,
                "hook_rms_energy": 0.0,
                "audio_dynamics_db": 0.0,
                "audio_duration_s": 0.0,
            }

        # Parse 16-bit PCM
        if sample_width == 2:
            data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            data = np.frombuffer(raw_bytes, dtype=np.int8).astype(np.float32) / 128.0

        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1)

        duration_s = float(len(data) / framerate)
        if len(data) == 0:
            return {
                "rms_energy_mean": 0.0,
                "rms_energy_std": 0.0,
                "hook_rms_energy": 0.0,
                "audio_dynamics_db": 0.0,
                "audio_duration_s": 0.0,
            }

        # Frame RMS over 50ms windows
        hop = max(1, int(framerate * 0.05))
        frames = [data[i : i + hop] for i in range(0, len(data), hop) if len(data[i : i + hop]) > 0]
        rms_vals = np.array([np.sqrt(np.mean(f**2) + 1e-10) for f in frames])

        rms_mean = float(np.mean(rms_vals))
        rms_std = float(np.std(rms_vals))

        # Hook RMS (first hook_sec)
        hook_cutoff_idx = int(framerate * hook_sec)
        hook_data = data[:hook_cutoff_idx]
        hook_rms = float(np.sqrt(np.mean(hook_data**2) + 1e-10)) if len(hook_data) > 0 else rms_mean

        # Dynamics (max dB - min dB)
        db_vals = 20 * np.log10(np.clip(rms_vals, 1e-5, 1.0))
        dynamics_db = float(np.percentile(db_vals, 95) - np.percentile(db_vals, 5))

        return {
            "rms_energy_mean": rms_mean,
            "rms_energy_std": rms_std,
            "hook_rms_energy": hook_rms,
            "audio_dynamics_db": dynamics_db,
            "audio_duration_s": duration_s,
        }
    except Exception:
        return {
            "rms_energy_mean": 0.0,
            "rms_energy_std": 0.0,
            "hook_rms_energy": 0.0,
            "audio_dynamics_db": 0.0,
            "audio_duration_s": 0.0,
        }


_WHISPER_MODEL_INSTANCE = None


def _get_whisper_model(model_name: str = WHISPER_MODEL_NAME):
    """Lazy singleton loader for OpenAI Whisper STT model.

    The download root is configurable via ``WHISPER_DOWNLOAD_ROOT`` so the
    model weights can live in a writable workspace directory (the default
    ``~/.cache/whisper`` is not writable in sandboxed/CI environments).
    """
    global _WHISPER_MODEL_INSTANCE
    if _WHISPER_MODEL_INSTANCE is None:
        try:
            import whisper

            download_root = Path(
                os.environ.get("WHISPER_DOWNLOAD_ROOT", str(Path.home() / ".cache" / "whisper"))
            )
            download_root.mkdir(parents=True, exist_ok=True)
            _WHISPER_MODEL_INSTANCE = whisper.load_model(
                model_name, download_root=str(download_root)
            )
        except Exception as exc:
            logging.warning("Could not load Whisper model '%s': %s", model_name, exc)
            return None
    return _WHISPER_MODEL_INSTANCE


def transcribe_audio_whisper(wav_path: Path) -> dict[str, Any]:
    """Transcribe audio with OpenAI Whisper deterministically (temperature=0, fp16=False)."""
    if not wav_path.is_file():
        return {
            "transcript": "",
            "words": [],
            "wpm": 0.0,
            "has_speech_hook": False,
            "transcript_word_count": 0,
            "has_transcript": 0.0,
            "speech_fraction": 0.0,
            "language": "en",
            "audio_duration_s": 0.0,
        }

    try:
        model = _get_whisper_model(WHISPER_MODEL_NAME)
        if model is None:
            return {
                "transcript": "",
                "words": [],
                "wpm": 0.0,
                "has_speech_hook": False,
                "transcript_word_count": 0,
                "has_transcript": 0.0,
                "speech_fraction": 0.0,
                "language": "en",
                "audio_duration_s": 0.0,
            }

        result = model.transcribe(str(wav_path), word_timestamps=True, fp16=False, temperature=0.0)
        text = result.get("text", "").strip()
        segments = result.get("segments", [])

        words_list = []
        has_speech_hook = False
        duration = 0.0
        speech_duration_s = 0.0

        for seg in segments:
            seg_start = float(seg.get("start", 0.0))
            seg_end = float(seg.get("end", 0.0))
            seg_len = max(0.0, seg_end - seg_start)
            speech_duration_s += seg_len

            if seg_end > duration:
                duration = seg_end
            if seg_start <= HOOK_DURATION_SEC and seg.get("text", "").strip():
                has_speech_hook = True
            for w in seg.get("words", []):
                words_list.append(w)

        # Fallback to WAV file header duration if segments did not provide duration
        if duration <= 0.0:
            try:
                with wave.open(str(wav_path), "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    if rate > 0:
                        duration = frames / float(rate)
            except Exception:
                pass

        word_count = len(text.split())
        wpm = (word_count / (duration / 60.0)) if duration > 0.0 else 0.0
        speech_fraction = (speech_duration_s / duration) if duration > 0.0 else 0.0

        return {
            "transcript": text,
            "words": words_list,
            "wpm": float(wpm),
            "has_speech_hook": has_speech_hook,
            "transcript_word_count": int(word_count),
            "has_transcript": 1.0 if bool(text) else 0.0,
            "speech_fraction": float(min(1.0, speech_fraction)),
            "language": result.get("language", "en"),
            "audio_duration_s": float(duration),
        }
    except Exception as exc:
        logging.warning("Whisper transcription failed for %s: %s", wav_path, exc)
        duration = 0.0
        try:
            with wave.open(str(wav_path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    duration = frames / float(rate)
        except Exception:
            pass

        return {
            "transcript": "",
            "words": [],
            "wpm": 0.0,
            "has_speech_hook": False,
            "transcript_word_count": 0,
            "has_transcript": 0.0,
            "speech_fraction": 0.0,
            "language": "en",
            "audio_duration_s": float(duration),
        }


def extract_audio_features(video_path: str | Path) -> dict[str, Any]:
    """Extract full multimodal audio metrics and transcription from video."""
    wav_path = extract_audio_track(video_path)
    if wav_path is None:
        return {
            "has_audio": False,
            "transcript": "",
            "wpm": 0.0,
            "has_speech_hook": False,
            "transcript_word_count": 0,
            "has_transcript": 0.0,
            "speech_fraction": 0.0,
            "rms_energy_mean": 0.0,
            "rms_energy_std": 0.0,
            "hook_rms_energy": 0.0,
            "audio_dynamics_db": 0.0,
            "audio_duration_s": 0.0,
        }

    try:
        dynamics = _compute_audio_dynamics(wav_path)
        stt = transcribe_audio_whisper(wav_path)
        dur = max(dynamics["audio_duration_s"], stt["audio_duration_s"])
        return {
            "has_audio": True,
            "transcript": stt["transcript"],
            "wpm": stt["wpm"],
            "has_speech_hook": stt["has_speech_hook"],
            "transcript_word_count": stt["transcript_word_count"],
            "has_transcript": stt["has_transcript"],
            "speech_fraction": stt["speech_fraction"],
            "rms_energy_mean": dynamics["rms_energy_mean"],
            "rms_energy_std": dynamics["rms_energy_std"],
            "hook_rms_energy": dynamics["hook_rms_energy"],
            "audio_dynamics_db": dynamics["audio_dynamics_db"],
            "audio_duration_s": dur,
        }
    finally:
        if wav_path.is_file():
            wav_path.unlink(missing_ok=True)
