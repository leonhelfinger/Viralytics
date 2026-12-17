"""Typed access to environment-based configuration.

Values are loaded from the project ``.env`` file through python-dotenv, while
already-exported shell variables take precedence. Keeping environment parsing
in one module makes configuration errors explicit and prevents credentials from
being hard-coded throughout the pipeline.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _missing(name: str) -> None:
    raise RuntimeError(
        f"Missing required environment variable '{name}'. "
        "Copy .env.example to .env and set it, or export it in your shell."
    )


def get_env(name: str, default: str | None = None) -> str:
    """Return a trimmed environment variable or a non-empty default.

    Args:
        name: Environment variable name.
        default: Value returned when the variable is unset or blank.

    Raises:
        RuntimeError: If the variable is missing and no default was supplied.
    """
    raw_value = os.getenv(name)
    value = raw_value.strip() if raw_value is not None else ""
    if value:
        return value
    if default is not None:
        return default
    _missing(name)
    raise AssertionError("unreachable")  # makes the return type explicit to type checkers


def get_optional_env(name: str) -> str | None:
    """Return a trimmed environment variable, or ``None`` when it is unset."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return None
    value = raw_value.strip()
    return value or None


def get_int_env(name: str, default: int | None = None) -> int:
    """Return an environment variable parsed as an integer."""
    raw_value = get_env(name) if default is None else get_env(name, str(default))
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable '{name}' must be an integer, got {raw_value!r}"
        ) from exc


def get_float_env(name: str, default: float | None = None) -> float:
    """Return an environment variable parsed as a floating-point number."""
    raw_value = get_env(name) if default is None else get_env(name, str(default))
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"Environment variable '{name}' must be a number, got {raw_value!r}"
        ) from exc


def get_bool_env(name: str, default: bool = False) -> bool:
    """Return an environment variable parsed as a boolean.

    Unknown values are rejected instead of being silently interpreted as
    ``False``, which avoids accidentally disabling a security control.
    """
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    value = raw_value.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(
        f"Environment variable '{name}' must be a boolean "
        f"(one of {sorted(_TRUE_VALUES | _FALSE_VALUES)}), got {raw_value!r}"
    )


def resolve_project_path(name: str, default: str | None = None) -> Path:
    """Return a path from the environment, resolved relative to the project root."""
    raw_path = get_env(name, default)
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def gcp_project_id() -> str:
    """Return the Google Cloud project ID used by batch and storage commands."""
    return get_env("GCP_PROJECT_ID")


def gcp_region() -> str:
    """Return the Google Cloud region used by batch and storage commands."""
    return get_env("GCP_REGION")


def gcp_zone() -> str:
    """Return the Google Cloud zone, defaulting to the first zone in the region."""
    return get_env("GCP_ZONE", f"{gcp_region()}-a")


def gcs_raw_bucket() -> str:
    """Return the bucket that stores raw source data."""
    return get_env("GCS_RAW_BUCKET")


def gcs_processed_bucket() -> str:
    """Return the bucket that stores processed features, manifests, and videos."""
    return get_env("GCS_PROCESSED_BUCKET")


def service_account_credentials() -> Path | None:
    """Return the optional service-account key path from the environment.

    Application Default Credentials remain the preferred mechanism on Google
    Cloud. A local JSON key is supported for development only and must stay
    outside version control.
    """
    raw_path = get_optional_env("GOOGLE_APPLICATION_CREDENTIALS")
    if raw_path is None:
        return None
    path = Path(raw_path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def gemini_api_key() -> str | None:
    """Return the optional Gemini API key used by recommendation helpers."""
    return get_optional_env("GEMINI_API_KEY")


def gemini_model() -> str:
    """Return the Gemini model identifier used by recommendation helpers."""
    return get_env("GEMINI_MODEL", "models/gemini-2.0-flash")


def video_output_dir() -> str:
    """Return the local directory used for downloaded and transcoded videos."""
    return get_env("VIDEO_OUTPUT_DIR", "data/videos")


def video_gcs_prefix() -> str:
    """Return the GCS object prefix under which processed videos are stored."""
    return get_env("VIDEO_GCS_PREFIX", "videos").strip("/")


def video_target_height() -> int:
    """Return the target height in pixels for ingested videos."""
    value = get_int_env("VIDEO_TARGET_HEIGHT", 480)
    if value <= 0:
        raise ValueError("VIDEO_TARGET_HEIGHT must be greater than zero")
    return value


def video_codec() -> str:
    """Return the configured output video codec."""
    value = get_env("VIDEO_CODEC", "h264").lower()
    if value not in {"h264", "av1"}:
        raise ValueError("VIDEO_CODEC must be either 'h264' or 'av1'")
    return value


def video_crf() -> int:
    """Return the constant-rate-factor quality setting for video encoding."""
    value = get_int_env("VIDEO_CRF", 23)
    if not 0 <= value <= 51:
        raise ValueError("VIDEO_CRF must be between 0 and 51")
    return value


def ytdlp_cookies() -> str | None:
    """Return the optional Netscape-format cookie-file path for yt-dlp."""
    return get_optional_env("YTDLP_COOKIES")


def ytdlp_cookies_from_browser() -> str | None:
    """Return the optional browser name from which yt-dlp should read cookies."""
    return get_optional_env("YTDLP_COOKIES_BROWSER")


def video_concurrency() -> int:
    """Return the number of concurrent video-download workers."""
    value = get_int_env("VIDEO_CONCURRENCY", 1)
    if value < 1:
        raise ValueError("VIDEO_CONCURRENCY must be at least 1")
    return value


def video_retries() -> int:
    """Return the number of retries allowed for a failed video download."""
    value = get_int_env("VIDEO_RETRIES", 2)
    if value < 0:
        raise ValueError("VIDEO_RETRIES cannot be negative")
    return value


def video_request_delay() -> float:
    """Return seconds to wait before each download request."""
    value = get_float_env("VIDEO_REQUEST_DELAY", 0.0)
    if value < 0:
        raise ValueError("VIDEO_REQUEST_DELAY cannot be negative")
    return value
