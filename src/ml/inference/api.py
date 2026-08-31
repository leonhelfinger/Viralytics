"""REST API Server for MinionsOS Pre-Publishing Video Optimization.

Production notes
----------------
* The server binds ``0.0.0.0`` and reads the port from ``$PORT`` (Cloud Run
  convention), falling back to the CLI argument or 8600.
* Authentication is OPTIONAL: set ``MINIONS_API_KEY`` to require an
  ``X-API-Key`` header on every request (otherwise the API is open, which is
  fine for local/internal use only).
* ``video_path`` may be a local filesystem path OR a ``gs://`` URI. In the
  latter case the video is streamed to a temporary file, processed, and removed
  immediately — this is what makes the API usable from Cloud Run, where the
  local disk is ephemeral.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.ml.inference.predictor import MinionsOSPredictor
from src.ml.feedback.drift import PredictionDriftMonitor
from utils.config import PROJECT_ROOT

_predictor: MinionsOSPredictor | None = None
_drift_monitor: PredictionDriftMonitor | None = None

# Optional bearer-style API key. Empty string / unset => open (local use only).
_API_KEY: str = os.environ.get("MINIONS_API_KEY", "")


def get_predictor() -> MinionsOSPredictor:
    """Lazy-load singleton predictor."""
    global _predictor
    if _predictor is None:
        _predictor = MinionsOSPredictor()
    return _predictor


def get_drift_monitor() -> PredictionDriftMonitor:
    """Lazy-load singleton drift monitor (baseline loaded from disk if present)."""
    global _drift_monitor
    if _drift_monitor is None:
        baseline_path = os.environ.get("DRIFT_BASELINE_PATH")
        if not baseline_path:
            default = PROJECT_ROOT / "data" / "ml" / "evaluation" / "drift_baseline.json"
            baseline_path = str(default) if default.is_file() else None
        _drift_monitor = PredictionDriftMonitor(baseline_path=baseline_path)
    return _drift_monitor


def _materialize_video(video_path: Any) -> tuple[Path | None, str | None]:
    """Resolve a ``video_path`` to a local file, downloading ``gs://`` inputs.

    Returns ``(local_path, temp_file_to_cleanup)``. ``temp_file_to_cleanup`` is
    a path that the caller must delete after inference, or None for plain local
    paths.
    """
    if not video_path:
        return None, None
    path = str(video_path)
    if path.startswith("gs://"):
        from google.cloud import storage

        bucket_name, _, blob_name = path[len("gs://"):].partition("/")
        client = storage.Client(project=os.environ.get("GCP_PROJECT_ID"))
        blob = client.bucket(bucket_name).blob(blob_name)
        suffix = Path(blob_name).suffix or ".mp4"
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        with open(tmp, "wb") as f:
            blob.download_to_file(f)
        return Path(tmp), tmp
    return Path(path), None


class MinionsAPIHandler(BaseHTTPRequestHandler):
    """HTTP Request handler for MinionsOS inference and optimization API."""

    def _authorized(self) -> bool:
        if not _API_KEY:
            return True
        supplied = self.headers.get("X-API-Key", "")
        return supplied == _API_KEY

    def _send_json(self, status_code: int, data: dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-API-Key")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/health", "/api/v1/health"):
            predictor = get_predictor()
            self._send_json(200, {
                "status": "healthy",
                "service": "MinionsOS Inference Engine",
                "version": "1.0.0",
                "model_ready": bool(predictor.model is not None and getattr(predictor.model, "is_fitted", False)),
                "auth_required": bool(_API_KEY),
                "endpoints": ["/health", "/api/v1/predict", "/api/v1/optimize", "/api/v1/drift"],
            })
        elif parsed.path == "/api/v1/drift":
            if not self._authorized():
                self._send_json(401, {"error": "Invalid or missing X-API-Key"})
                return
            self._send_json(200, get_drift_monitor().status())
        else:
            self._send_json(404, {"error": f"Endpoint not found: {parsed.path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/v1/predict", "/api/v1/optimize"):
            self._send_json(404, {"error": f"Endpoint not found: {parsed.path}"})
            return

        if not self._authorized():
            self._send_json(401, {"error": "Invalid or missing X-API-Key"})
            return

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self._send_json(400, {"error": "Missing JSON request body"})
            return

        try:
            body = self.rfile.read(content_length).decode("utf-8")
            payload = json.loads(body)
        except Exception as e:
            self._send_json(400, {"error": f"Invalid JSON payload: {e}"})
            return

        if not isinstance(payload, dict):
            self._send_json(400, {"error": "Request body must be a JSON object"})
            return

        video_path = payload.get("video_path")
        caption = payload.get("caption", "")
        platform = payload.get("platform", "IG")
        duration_s = payload.get("duration_s")
        category_l0 = payload.get("category_l0")
        category_l1 = payload.get("category_l1")
        category_l2 = payload.get("category_l2")

        local_path, tmp_cleanup = _materialize_video(video_path)
        try:
            predictor = get_predictor()
            result = predictor.predict_video(
                video_path=str(local_path) if local_path else None,
                caption=caption,
                platform=platform,
                duration_s=duration_s,
                include_features=True,
                category_l0=category_l0,
                category_l1=category_l1,
                category_l2=category_l2,
            )
            # Feed the drift monitor, then strip the internal feature payload
            # from the public response.
            fv = result.pop("_feature_vector", None)
            fn = result.pop("_feature_names", None)
            if fv is not None and fn is not None:
                try:
                    get_drift_monitor().record(fn, fv)
                except Exception:
                    pass
            self._send_json(200, result)
        except Exception as e:
            self._send_json(500, {"error": f"Inference failed: {e}"})
        finally:
            if tmp_cleanup:
                try:
                    Path(tmp_cleanup).unlink(missing_ok=True)
                except Exception:
                    pass

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress default verbose logging in non-debug mode."""
        pass


def run_api_server(host: str = "0.0.0.0", port: int = 8600) -> None:
    """Start the MinionsOS Inference API server."""
    # Threading server: feature extraction can take seconds, and a single-
    # threaded HTTPServer would serialize every concurrent request.
    server = ThreadingHTTPServer((host, port), MinionsAPIHandler)
    print(f"⚡️ MinionsOS API running on http://{host}:{port} (Endpoints: /health, /api/v1/predict, /api/v1/optimize)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping MinionsOS API...")
        server.server_close()


if __name__ == "__main__":
    # Cloud Run sets PORT; CLI arg still works for local runs.
    port = int(os.environ.get("PORT", sys.argv[1] if len(sys.argv) > 1 else 8600))
    run_api_server(port=port)
