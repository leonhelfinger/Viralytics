"""Security and contract tests for the inference HTTP API."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from src.ml.inference import api

# Built at runtime so generic secret scanners do not mistake a synthetic test
# value for a real credential.
API_KEY = "-".join(("unit-test", "placeholder", "not-a-real", "credential"))


class FakePredictor:
    """Capture inference calls without loading models or touching external services."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.error = error

    def predict_video(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return {
            "platform": kwargs["platform"],
            "model_used": "fake",
            "predicted_virality_percentile": 50.0,
            "signals": {"caption": kwargs["caption"]},
            "_feature_vector": [0.5],
            "_feature_names": ["test_feature"],
        }


class FakeDriftMonitor:
    """Record feature calls and return a stable synthetic status payload."""

    def __init__(self) -> None:
        self.observations: list[tuple[list[str], list[float]]] = []

    def record(self, feature_names: list[str], feature_vector: list[float]) -> None:
        self.observations.append((list(feature_names), list(feature_vector)))

    def status(self) -> dict[str, Any]:
        return {"status": "collecting", "observations": len(self.observations)}


def make_settings(**overrides: Any) -> api.ApiSettings:
    """Return test settings with the required API key already populated."""
    return api.ApiSettings(api_key=API_KEY, **overrides)


@contextmanager
def running_server(
    settings: api.ApiSettings,
    predictor: FakePredictor | None = None,
    drift: FakeDriftMonitor | None = None,
) -> Iterator[str]:
    """Run the real HTTP handler on an ephemeral loopback port."""
    predictor = predictor or FakePredictor()
    drift = drift or FakeDriftMonitor()
    server = api.create_server(
        settings,
        port=0,
        predictor_provider=lambda: predictor,
        drift_provider=lambda: drift,
    )
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def request_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], Any]:
    """Issue a request and return status, lowercase-safe headers, and decoded JSON."""
    request_headers = dict(headers or {})
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")
    request = Request(base_url + path, data=data, headers=request_headers, method=method)
    try:
        with urlopen(request, timeout=5) as response:
            status = response.status
            response_headers = dict(response.headers.items())
            response_body = response.read()
    except HTTPError as error:
        status = error.code
        response_headers = dict(error.headers.items())
        response_body = error.read()
    return status, response_headers, json.loads(response_body or b"{}")


def test_settings_require_a_key_and_parse_safe_defaults() -> None:
    with pytest.raises(api.ApiConfigurationError, match="MINIONS_API_KEY"):
        api.ApiSettings.from_env({})
    with pytest.raises(api.ApiConfigurationError, match="at least"):
        api.ApiSettings.from_env({"MINIONS_API_KEY": "too-short"})

    settings = api.ApiSettings.from_env(
        {
            "MINIONS_API_KEY": "k" * 32,
            "MINIONS_CORS_ORIGINS": "https://app.example.com/, https://other.example.com",
            "MINIONS_ALLOWED_VIDEO_BUCKETS": "bucket-one, bucket-two",
            "MINIONS_VIDEO_ROOT": "data/videos",
            "MINIONS_MAX_REQUEST_BYTES": "128",
        }
    )
    assert settings.host == "127.0.0.1"
    assert settings.port == 8600
    assert settings.cors_origins == frozenset(
        {"https://app.example.com", "https://other.example.com"}
    )
    assert settings.video_buckets == frozenset({"bucket-one", "bucket-two"})
    assert settings.video_root == (api.PROJECT_ROOT / "data/videos").resolve()
    assert settings.max_request_bytes == 128

    fallback = api.ApiSettings.from_env(
        {"MINIONS_API_KEY": "k" * 32, "GCS_PROCESSED_BUCKET": "fallback-bucket"}
    )
    assert fallback.video_buckets == frozenset({"fallback-bucket"})


def test_health_is_public_minimal_and_does_not_load_models() -> None:
    predictor_calls = 0

    def fail_if_called() -> FakePredictor:
        nonlocal predictor_calls
        predictor_calls += 1
        raise AssertionError("health must not load the predictor")

    settings = make_settings()
    server = api.create_server(
        settings,
        port=0,
        predictor_provider=fail_if_called,
        drift_provider=lambda: FakeDriftMonitor(),
    )
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    host, port = server.server_address[:2]
    try:
        status, _, body = request_json(f"http://{host}:{port}", "/health")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert status == 200
    assert body == {"status": "ok", "service": api.SERVICE_NAME}
    assert predictor_calls == 0


def test_protected_endpoints_require_a_matching_api_key() -> None:
    settings = make_settings()
    with running_server(settings) as base_url:
        assert request_json(base_url, "/api/v1/drift")[0] == 401
        assert request_json(base_url, "/api/v1/drift", headers={"X-API-Key": "wrong"})[0] == 401
        assert request_json(base_url, "/api/v1/predict", method="POST", body={})[0] == 401
        assert (
            request_json(
                base_url, "/api/v1/predict", method="POST", body={}, headers={"X-API-Key": "wrong"}
            )[0]
            == 401
        )

        status, _, body = request_json(base_url, "/api/v1/drift", headers={"X-API-Key": API_KEY})
        assert status == 200
        assert body["status"] == "collecting"


def test_prediction_validates_input_and_strips_internal_features() -> None:
    predictor = FakePredictor()
    drift = FakeDriftMonitor()
    settings = make_settings()
    with running_server(settings, predictor, drift) as base_url:
        status, _, body = request_json(
            base_url,
            "/api/v1/predict",
            method="POST",
            headers={"X-API-Key": API_KEY},
            body={
                "caption": "  Hello world  ",
                "platform": "instagram",
                "duration_s": 12.5,
                "published_at": "2025-05-24T19:00:00Z",
                "category_l0": "Sport",
                "category_l1": "Rugby",
            },
        )

    assert status == 200
    assert body["platform"] == "IG"
    assert "_feature_vector" not in body
    assert "_feature_names" not in body
    assert body["signals"]["caption"] == "Hello world"
    assert len(predictor.calls) == 1
    call = predictor.calls[0]
    assert call["platform"] == "IG"
    assert call["caption"] == "Hello world"
    assert call["duration_s"] == 12.5
    assert call["published_at"] == "2025-05-24T19:00:00Z"
    assert call["category_l0"] == "Sport"
    assert call["category_l1"] == "Rugby"
    assert call["include_features"] is True
    assert call["video_path"] is None
    assert drift.observations == [(["test_feature"], [0.5])]


@pytest.mark.parametrize(
    "payload",
    [
        {"platform": "vimeo"},
        {"duration_s": True},
        {"duration_s": -1},
        {"published_at": "not-a-date"},
        {"caption": 123},
        {"category_l0": ["not", "text"]},
    ],
)
def test_predict_validation_rejects_bad_input_without_loading_the_model(
    payload: dict[str, Any],
) -> None:
    predictor = FakePredictor()
    settings = make_settings()
    with running_server(settings, predictor) as base_url:
        status, _, body = request_json(
            base_url,
            "/api/v1/predict",
            method="POST",
            headers={"X-API-Key": API_KEY},
            body=payload,
        )
    assert status == 400
    assert "error" in body
    assert predictor.calls == []


def test_oversized_body_is_rejected_before_inference() -> None:
    predictor = FakePredictor()
    settings = make_settings(max_request_bytes=64)
    with running_server(settings, predictor) as base_url:
        status, _, body = request_json(
            base_url,
            "/api/v1/predict",
            method="POST",
            headers={"X-API-Key": API_KEY},
            body={"caption": "x" * 200},
        )
    assert status == 413
    assert body == {"error": "Request body is too large"}
    assert predictor.calls == []


def test_inference_errors_do_not_leak_internal_details() -> None:
    predictor = FakePredictor(error=RuntimeError("internal-secret-value"))
    settings = make_settings()
    with running_server(settings, predictor) as base_url:
        status, _, body = request_json(
            base_url,
            "/api/v1/predict",
            method="POST",
            headers={"X-API-Key": API_KEY},
            body={"caption": "hello"},
        )
    assert status == 500
    assert body == {"error": "Inference failed"}
    assert "internal-secret-value" not in json.dumps(body)


def test_invalid_json_is_rejected() -> None:
    settings = make_settings()
    with running_server(settings) as base_url:
        status, _, body = request_json(
            base_url,
            "/api/v1/predict",
            method="POST",
            headers={"X-API-Key": API_KEY},
            body=b"{not-json",
        )
    assert status == 400
    assert body == {"error": "Request body must be valid UTF-8 JSON"}


def test_cors_headers_only_apply_to_configured_origins() -> None:
    settings = make_settings(cors_origins=frozenset({"https://allowed.example"}))
    with running_server(settings) as base_url:
        status, headers, _ = request_json(
            base_url,
            "/health",
            headers={"Origin": "https://allowed.example"},
        )
        assert status == 200
        assert headers["Access-Control-Allow-Origin"] == "https://allowed.example"

        status, headers, _ = request_json(
            base_url,
            "/health",
            headers={"Origin": "https://evil.example"},
        )
        assert status == 200
        assert "Access-Control-Allow-Origin" not in headers

        status, headers, _ = request_json(
            base_url,
            "/api/v1/predict",
            method="OPTIONS",
            headers={
                "Origin": "https://allowed.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert status == 204
        assert headers["Access-Control-Allow-Origin"] == "https://allowed.example"


def test_local_video_paths_are_confined_to_the_configured_root(
    tmp_path: Path,
) -> None:
    video_root = tmp_path / "videos"
    video_root.mkdir()
    allowed_video = video_root / "allowed.mp4"
    allowed_video.write_bytes(b"video")
    outside_video = tmp_path / "outside.mp4"
    outside_video.write_bytes(b"private")

    settings = make_settings(video_root=video_root.resolve())
    assert api.resolve_video_source("allowed.mp4", settings) == allowed_video.resolve()
    with pytest.raises(api.VideoAccessError, match="outside"):
        api.resolve_video_source(str(outside_video), settings)
    with pytest.raises(api.VideoAccessError, match="outside"):
        api.resolve_video_source("../outside.mp4", settings)

    link = video_root / "link.mp4"
    link.symlink_to(outside_video)
    with pytest.raises(api.VideoAccessError, match="outside"):
        api.resolve_video_source(str(link), settings)

    with pytest.raises(api.VideoAccessError, match="disabled"):
        api.resolve_video_source(str(allowed_video), make_settings())


def test_gcs_video_paths_require_an_allowed_bucket_and_prefix() -> None:
    settings = make_settings(
        video_buckets=frozenset({"allowed-bucket"}),
        video_prefix="videos",
    )
    source = api.resolve_video_source("gs://allowed-bucket/videos/post.mp4", settings)
    assert source == api.GcsVideo("allowed-bucket", "videos/post.mp4")

    with pytest.raises(api.VideoAccessError, match="bucket"):
        api.resolve_video_source("gs://other-bucket/videos/post.mp4", settings)
    with pytest.raises(api.VideoAccessError, match="prefix"):
        api.resolve_video_source("gs://allowed-bucket/private/post.mp4", settings)
    with pytest.raises(api.VideoAccessError, match="file type"):
        api.resolve_video_source("gs://allowed-bucket/videos/post.exe", settings)


def test_disallowed_video_path_is_rejected_by_the_endpoint(tmp_path: Path) -> None:
    video_root = tmp_path / "videos"
    video_root.mkdir()
    outside_video = tmp_path / "outside.mp4"
    outside_video.write_bytes(b"private")
    predictor = FakePredictor()
    settings = make_settings(video_root=video_root.resolve())
    with running_server(settings, predictor) as base_url:
        status, _, body = request_json(
            base_url,
            "/api/v1/predict",
            method="POST",
            headers={"X-API-Key": API_KEY},
            body={"caption": "hello", "video_path": str(outside_video)},
        )
    assert status == 400
    assert "outside" in body["error"]
    assert predictor.calls == []
