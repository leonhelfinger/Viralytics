"""HTTP API for pre-publication video scoring and content recommendations.

Security properties:

* ``MINIONS_API_KEY`` is required. Every data-bearing endpoint requires it in
  the ``X-API-Key`` request header; comparisons use a constant-time check.
* CORS is disabled unless ``MINIONS_CORS_ORIGINS`` names explicit origins.
* Request bodies, payload fields, and video inputs are bounded and validated.
* Local ``video_path`` values are disabled unless ``MINIONS_VIDEO_ROOT`` is set,
  and resolved paths must remain inside that directory.
* ``gs://`` inputs must name an allowed bucket and live below
  ``VIDEO_GCS_PREFIX``.
* Handler exceptions are logged server-side and never returned to clients.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import math
import os
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from utils.config import PROJECT_ROOT

logger = logging.getLogger("minions.inference.api")

SERVICE_NAME = "Viralytics Inference API"
_API_KEY_MIN_LENGTH = 16
_DEFAULT_PORT = 8600
_DEFAULT_MAX_REQUEST_BYTES = 1_000_000
_DEFAULT_MAX_VIDEO_BYTES = 500 * 1024 * 1024
_MAX_CAPTION_LENGTH = 10_000
_MAX_VIDEO_PATH_LENGTH = 4_096
_MAX_DURATION_SECONDS = 86_400.0
_ALLOWED_VIDEO_SUFFIXES = frozenset({".mp4", ".m4v", ".mov", ".mkv", ".webm"})
_PLATFORM_ALIASES = {
    "facebook": "FB",
    "fb": "FB",
    "instagram": "IG",
    "ig": "IG",
    "tiktok": "TT",
    "tt": "TT",
    "youtube": "YT",
    "yt": "YT",
}

_predictor: Any | None = None
_drift_monitor: Any | None = None
_predictor_lock = threading.Lock()
_drift_monitor_lock = threading.Lock()


class ApiConfigurationError(ValueError):
    """Raised when a required API setting is missing or invalid."""


class ApiRequestError(ValueError):
    """An invalid client request that can be described safely in a response."""


class ApiHttpError(Exception):
    """An HTTP-layer error with an explicit status code."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class VideoAccessError(ApiRequestError):
    """A video source is disallowed, missing, or otherwise unusable."""


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """Validated runtime settings for the inference API."""

    api_key: str
    host: str = "127.0.0.1"
    port: int = _DEFAULT_PORT
    max_request_bytes: int = _DEFAULT_MAX_REQUEST_BYTES
    max_video_bytes: int = _DEFAULT_MAX_VIDEO_BYTES
    cors_origins: frozenset[str] = frozenset()
    video_root: Path | None = None
    video_buckets: frozenset[str] = frozenset()
    video_prefix: str = "videos"
    drift_baseline_path: str | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ApiSettings:
        """Build settings from environment variables.

        Args:
            environ: Mapping to read instead of ``os.environ`` (useful in tests).

        Raises:
            ApiConfigurationError: If the API key or a numeric setting is invalid.
        """
        values = os.environ if environ is None else environ
        api_key = _env_text(values, "MINIONS_API_KEY")
        if len(api_key) < _API_KEY_MIN_LENGTH:
            raise ApiConfigurationError(
                f"MINIONS_API_KEY must be set to at least {_API_KEY_MIN_LENGTH} characters. "
                "Generate one with: python -c 'import secrets; print(secrets.token_urlsafe(32))'"
            )

        video_root_text = _env_text(values, "MINIONS_VIDEO_ROOT")
        video_root = None
        if video_root_text:
            video_root = Path(video_root_text).expanduser()
            if not video_root.is_absolute():
                video_root = PROJECT_ROOT / video_root
            video_root = video_root.resolve()

        bucket_text = _env_text(values, "MINIONS_ALLOWED_VIDEO_BUCKETS") or _env_text(
            values, "GCS_PROCESSED_BUCKET"
        )
        origins = _csv_values(_env_text(values, "MINIONS_CORS_ORIGINS"))
        buckets = _csv_values(bucket_text)
        video_prefix = _env_text(values, "VIDEO_GCS_PREFIX", "videos").strip("/")

        return cls(
            api_key=api_key,
            host=_env_text(values, "MINIONS_HOST", "127.0.0.1"),
            port=_env_int(values, "PORT", _DEFAULT_PORT, minimum=1, maximum=65_535),
            max_request_bytes=_env_int(
                values,
                "MINIONS_MAX_REQUEST_BYTES",
                _DEFAULT_MAX_REQUEST_BYTES,
                minimum=1,
            ),
            max_video_bytes=_env_int(
                values,
                "MINIONS_MAX_VIDEO_BYTES",
                _DEFAULT_MAX_VIDEO_BYTES,
                minimum=1,
            ),
            cors_origins=frozenset(origin.rstrip("/") for origin in origins),
            video_root=video_root,
            video_buckets=frozenset(buckets),
            video_prefix=video_prefix,
            drift_baseline_path=_env_text(values, "DRIFT_BASELINE_PATH") or None,
        )


@dataclass(frozen=True, slots=True)
class GcsVideo:
    """A validated Google Cloud Storage video reference."""

    bucket: str
    object_name: str

    @property
    def suffix(self) -> str:
        """Return a safe, non-empty suffix for the temporary video file."""
        return Path(self.object_name).suffix.lower() or ".mp4"


VideoSource = Path | GcsVideo


def _env_text(values: Mapping[str, str], name: str, default: str = "") -> str:
    raw_value = values.get(name)
    if raw_value is None:
        return default
    return raw_value.strip() or default


def _env_int(
    values: Mapping[str, str],
    name: str,
    default: int,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    raw_value = _env_text(values, name)
    if not raw_value:
        return default
    try:
        parsed = int(raw_value)
    except ValueError as exc:
        raise ApiConfigurationError(f"{name} must be an integer") from exc
    if parsed < minimum or (maximum is not None and parsed > maximum):
        bounds = (
            f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        )
        raise ApiConfigurationError(f"{name} must be {bounds}")
    return parsed


def _csv_values(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def get_predictor() -> Any:
    """Load and return the process-wide predictor singleton on first use."""
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                from src.ml.inference.predictor import ViralyticsPredictor

                _predictor = ViralyticsPredictor()
    return _predictor


def get_drift_monitor(baseline_path: str | None = None) -> Any:
    """Load and return the process-wide drift monitor on first use."""
    global _drift_monitor
    if _drift_monitor is None:
        with _drift_monitor_lock:
            if _drift_monitor is None:
                from src.ml.feedback.drift import PredictionDriftMonitor

                resolved_path = baseline_path
                if not resolved_path:
                    default_path = (
                        PROJECT_ROOT / "data" / "ml" / "evaluation" / "drift_baseline.json"
                    )
                    resolved_path = str(default_path) if default_path.is_file() else None
                _drift_monitor = PredictionDriftMonitor(baseline_path=resolved_path)
    return _drift_monitor


def _has_allowed_video_suffix(path: str) -> bool:
    return Path(path).suffix.lower() in _ALLOWED_VIDEO_SUFFIXES


def resolve_video_source(video_path: Any, settings: ApiSettings) -> VideoSource | None:
    """Validate and resolve a client-supplied video reference.

    Local paths must resolve inside ``settings.video_root``. GCS URIs must use
    an allowed bucket and stay below the configured object prefix.

    Raises:
        ApiRequestError: If the value is malformed or not permitted.
    """
    if video_path is None:
        return None
    if not isinstance(video_path, str):
        raise ApiRequestError("'video_path' must be a string")
    raw_path = video_path.strip()
    if not raw_path:
        return None
    if len(raw_path) > _MAX_VIDEO_PATH_LENGTH:
        raise ApiRequestError("'video_path' is too long")
    if "\x00" in raw_path:
        raise ApiRequestError("'video_path' contains an invalid character")

    if raw_path.startswith("gs://"):
        parsed = urlparse(raw_path)
        if parsed.scheme != "gs" or not parsed.netloc:
            raise VideoAccessError("'video_path' must be a valid gs://bucket/object URI")
        if parsed.query or parsed.fragment or parsed.params:
            raise VideoAccessError("'video_path' must not contain query or fragment components")
        bucket = parsed.netloc
        object_name = parsed.path.lstrip("/")
        if not object_name:
            raise VideoAccessError("'video_path' must include a GCS object name")
        if bucket not in settings.video_buckets:
            raise VideoAccessError("The requested video bucket is not allowed")
        if not _has_allowed_video_suffix(object_name):
            raise VideoAccessError("The requested video has an unsupported file type")
        if settings.video_prefix and not object_name.startswith(f"{settings.video_prefix}/"):
            raise VideoAccessError("The requested video is outside the allowed GCS prefix")
        return GcsVideo(bucket=bucket, object_name=object_name)

    if settings.video_root is None:
        raise VideoAccessError(
            "Local video inputs are disabled. Set MINIONS_VIDEO_ROOT to enable them."
        )
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = settings.video_root / candidate
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(settings.video_root):
        raise VideoAccessError("The requested video path is outside the allowed directory")
    if not _has_allowed_video_suffix(resolved.name):
        raise VideoAccessError("The requested video has an unsupported file type")
    if not resolved.is_file():
        raise VideoAccessError("The requested video file was not found")
    return resolved


@contextmanager
def materialize_video(
    source: VideoSource | None,
    settings: ApiSettings,
) -> Iterator[Path | None]:
    """Yield a readable local path for a validated source and clean up downloads."""
    if source is None:
        yield None
        return
    if isinstance(source, Path):
        if not source.is_file():
            raise VideoAccessError("The requested video file was not found")
        yield source
        return

    try:
        from google.cloud import storage
    except ImportError as exc:
        raise VideoAccessError("GCS video inputs are not available in this deployment") from exc

    client = storage.Client(project=_env_text(os.environ, "GCP_PROJECT_ID") or None)
    blob = client.bucket(source.bucket).get_blob(source.object_name)
    if blob is None:
        raise VideoAccessError("The requested GCS video was not found")
    if blob.size is not None and blob.size > settings.max_video_bytes:
        raise VideoAccessError("The requested video exceeds the configured size limit")

    descriptor, temporary_name = tempfile.mkstemp(suffix=source.suffix)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        try:
            blob.download_to_filename(str(temporary_path))
        except Exception as exc:
            logger.warning("GCS video download failed (%s)", type(exc).__name__)
            raise VideoAccessError("The requested GCS video could not be retrieved") from exc
        if temporary_path.stat().st_size > settings.max_video_bytes:
            raise VideoAccessError("The requested video exceeds the configured size limit")
        yield temporary_path
    finally:
        temporary_path.unlink(missing_ok=True)


def _optional_text(
    payload: Mapping[str, Any],
    field: str,
    *,
    max_length: int,
    default: str | None = None,
) -> str | None:
    value = payload.get(field)
    if value is None:
        return default
    if not isinstance(value, str):
        raise ApiRequestError(f"'{field}' must be a string")
    if "\x00" in value:
        raise ApiRequestError(f"'{field}' contains an invalid character")
    cleaned = value.strip()
    if len(cleaned) > max_length:
        raise ApiRequestError(f"'{field}' is too long (maximum {max_length} characters)")
    return cleaned or default


def validate_prediction_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalise a prediction request.

    Raises:
        ApiRequestError: With a client-safe description of the invalid field.
    """
    caption = _optional_text(payload, "caption", max_length=_MAX_CAPTION_LENGTH, default="") or ""
    raw_platform = payload.get("platform", "IG")
    if not isinstance(raw_platform, str):
        raise ApiRequestError("'platform' must be a string")
    platform = _PLATFORM_ALIASES.get(raw_platform.strip().lower())
    if platform is None:
        raise ApiRequestError("'platform' must be one of: FB, IG, TT, YT")

    duration_value = payload.get("duration_s")
    duration_seconds: float | None = None
    if duration_value is not None:
        if isinstance(duration_value, bool) or not isinstance(duration_value, (int, float)):
            raise ApiRequestError("'duration_s' must be a number")
        duration_seconds = float(duration_value)
        if not math.isfinite(duration_seconds) or not 0 < duration_seconds <= _MAX_DURATION_SECONDS:
            raise ApiRequestError("'duration_s' must be greater than 0 and at most 86400")

    published_at = _optional_text(payload, "published_at", max_length=64)
    if published_at:
        try:
            datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ApiRequestError("'published_at' must be an ISO-8601 date-time") from exc

    return {
        "caption": caption,
        "platform": platform,
        "duration_s": duration_seconds,
        "published_at": published_at,
        "video_path": _optional_text(payload, "video_path", max_length=_MAX_VIDEO_PATH_LENGTH),
        "category_l0": _optional_text(payload, "category_l0", max_length=128),
        "category_l1": _optional_text(payload, "category_l1", max_length=128),
        "category_l2": _optional_text(payload, "category_l2", max_length=128),
    }


class ViralyticsAPIHandler(BaseHTTPRequestHandler):
    """HTTP request handler for inference, recommendations, and drift status."""

    server_version = "ViralyticsAPI/1.0"
    sys_version = ""

    def _cors_origin(self) -> str | None:
        origin = self.headers.get("Origin")
        if not origin:
            return None
        allowed = self.settings.cors_origins
        if "*" in allowed:
            return "*"
        normalised = origin.rstrip("/")
        return normalised if normalised in allowed else None

    def _send_security_headers(self, content_type: str, content_length: int) -> None:
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(content_length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")

    def _send_cors_headers(self) -> None:
        origin = self._cors_origin()
        if origin is None:
            return
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key")
        if origin != "*":
            self.send_header("Vary", "Origin")

    def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self._send_security_headers("application/json; charset=utf-8", len(body))
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _is_authorized(self) -> bool:
        supplied = self.headers.get("X-API-Key", "")
        if not supplied:
            return False
        return hmac.compare_digest(supplied.encode("utf-8"), self.settings.api_key.encode("utf-8"))

    def _require_authorization(self) -> bool:
        if self._is_authorized():
            return True
        self._send_json(401, {"error": "Unauthorized"})
        return False

    def do_OPTIONS(self) -> None:
        """Answer CORS preflight requests without exposing protected data."""
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        """Serve lightweight health checks and the authenticated drift report."""
        path = urlparse(self.path).path
        if path in ("/", "/health", "/api/v1/health"):
            self._send_json(200, {"status": "ok", "service": SERVICE_NAME})
            return
        if path == "/api/v1/drift":
            if not self._require_authorization():
                return
            try:
                status = self.drift_provider().status()
            except Exception:
                logger.exception("Drift status request failed")
                self._send_json(500, {"error": "Drift status failed"})
                return
            self._send_json(200, status)
            return
        self._send_json(404, {"error": "Endpoint not found"})

    def _read_json_object(self) -> dict[str, Any]:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise ApiHttpError(415, "Content-Type must be application/json")

        content_length_header = self.headers.get("Content-Length")
        if content_length_header is None:
            raise ApiHttpError(411, "Content-Length header is required")
        try:
            content_length = int(content_length_header)
        except ValueError as exc:
            raise ApiHttpError(400, "Invalid Content-Length header") from exc
        if content_length <= 0:
            raise ApiHttpError(400, "Request body must not be empty")
        if content_length > self.settings.max_request_bytes:
            raise ApiHttpError(413, "Request body is too large")
        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiHttpError(400, "Request body must be valid UTF-8 JSON") from exc
        if not isinstance(payload, dict):
            raise ApiHttpError(400, "Request body must be a JSON object")
        return payload

    def _predict(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        request_data = validate_prediction_payload(payload)
        source = resolve_video_source(request_data.pop("video_path"), self.settings)
        with materialize_video(source, self.settings) as local_video:
            result = self.predictor_provider().predict_video(
                video_path=local_video,
                include_features=True,
                **request_data,
            )

        feature_vector = result.pop("_feature_vector", None)
        feature_names = result.pop("_feature_names", None)
        if feature_vector is not None and feature_names is not None:
            try:
                self.drift_provider().record(feature_names, feature_vector)
            except Exception:
                logger.exception("Could not record drift observation")
        return result

    def do_POST(self) -> None:
        """Run validated prediction or optimisation requests."""
        path = urlparse(self.path).path
        if path not in ("/api/v1/predict", "/api/v1/optimize"):
            self._send_json(404, {"error": "Endpoint not found"})
            return
        if not self._require_authorization():
            return
        try:
            result = self._predict(self._read_json_object())
        except ApiHttpError as exc:
            self._send_json(exc.status_code, {"error": exc.message})
            return
        except ApiRequestError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except Exception:
            logger.exception("Inference request failed")
            self._send_json(500, {"error": "Inference failed"})
            return
        self._send_json(200, result)

    def log_message(self, format: str, *args: Any) -> None:
        """Send access logs through the application logger."""
        logger.info("%s - %s", self.address_string(), format % args)


class ViralyticsHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server with daemon worker threads."""

    daemon_threads = True
    allow_reuse_address = True


def build_handler_class(
    settings: ApiSettings,
    predictor_provider: Callable[[], Any] | None = None,
    drift_provider: Callable[[], Any] | None = None,
) -> type[ViralyticsAPIHandler]:
    """Bind validated settings and data providers to a handler subclass."""
    predictor_factory = predictor_provider or get_predictor
    drift_factory = drift_provider or (lambda: get_drift_monitor(settings.drift_baseline_path))

    class BoundViralyticsAPIHandler(ViralyticsAPIHandler):
        def __init__(self, request: Any, client_address: Any, server: Any) -> None:
            self.settings = settings
            self.predictor_provider = predictor_factory
            self.drift_provider = drift_factory
            super().__init__(request, client_address, server)

    return BoundViralyticsAPIHandler


def create_server(
    settings: ApiSettings,
    *,
    host: str | None = None,
    port: int | None = None,
    predictor_provider: Callable[[], Any] | None = None,
    drift_provider: Callable[[], Any] | None = None,
) -> ViralyticsHTTPServer:
    """Create an unstarted inference server bound to the given address."""
    handler_class = build_handler_class(settings, predictor_provider, drift_provider)
    return ViralyticsHTTPServer(
        (host or settings.host, settings.port if port is None else port),
        handler_class,
    )


def run_api_server(
    settings: ApiSettings, *, host: str | None = None, port: int | None = None
) -> None:
    """Start the inference server and serve until interrupted."""
    server = create_server(settings, host=host, port=port)
    bound_host, bound_port = server.server_address[:2]
    logger.info("Starting %s on http://%s:%s", SERVICE_NAME, bound_host, bound_port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopping %s", SERVICE_NAME)
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and start the API server."""
    parser = argparse.ArgumentParser(description=SERVICE_NAME)
    parser.add_argument("--host", help="Bind address (default: MINIONS_HOST or 127.0.0.1)")
    parser.add_argument("--port", type=int, help="Bind port (default: PORT or 8600)")
    args = parser.parse_args(argv)

    try:
        settings = ApiSettings.from_env()
    except ApiConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    run_api_server(
        settings,
        host=args.host or settings.host,
        port=args.port if args.port is not None else settings.port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
