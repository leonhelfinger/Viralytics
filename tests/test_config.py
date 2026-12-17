"""Tests for typed, fail-closed environment configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from utils import config


def test_get_env_trims_and_uses_explicit_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINONSLM_TEST_VALUE", "  configured  ")
    assert config.get_env("MINONSLM_TEST_VALUE") == "configured"
    assert config.get_env("MINONSLM_TEST_VALUE", "fallback") == "configured"

    monkeypatch.setenv("MINONSLM_TEST_VALUE", "   ")
    assert config.get_env("MINONSLM_TEST_VALUE", "fallback") == "fallback"
    with pytest.raises(RuntimeError, match="MINONSLM_TEST_VALUE"):
        config.get_env("MINONSLM_TEST_VALUE")


def test_typed_getters_reject_malformed_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINONSLM_INT", "42")
    monkeypatch.setenv("MINONSLM_FLOAT", "0.25")
    monkeypatch.setenv("MINONSLM_BOOL", "yes")
    assert config.get_int_env("MINONSLM_INT") == 42
    assert config.get_float_env("MINONSLM_FLOAT") == 0.25
    assert config.get_bool_env("MINONSLM_BOOL") is True

    monkeypatch.setenv("MINONSLM_INT", "not-an-int")
    monkeypatch.setenv("MINONSLM_FLOAT", "not-a-float")
    monkeypatch.setenv("MINONSLM_BOOL", "sometimes")
    with pytest.raises(ValueError, match="MINONSLM_INT"):
        config.get_int_env("MINONSLM_INT")
    with pytest.raises(ValueError, match="MINONSLM_FLOAT"):
        config.get_float_env("MINONSLM_FLOAT")
    with pytest.raises(ValueError, match="MINONSLM_BOOL"):
        config.get_bool_env("MINONSLM_BOOL")


def test_service_account_path_uses_standard_environment_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    assert config.service_account_credentials() is None

    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/tmp/minonslm-key.json")
    assert config.service_account_credentials() == Path("/tmp/minonslm-key.json")

    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "config/local-key.json")
    assert config.service_account_credentials() == config.PROJECT_ROOT / "config/local-key.json"


def test_cloud_settings_are_required_instead_of_using_org_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
    monkeypatch.delenv("GCS_PROCESSED_BUCKET", raising=False)
    with pytest.raises(RuntimeError, match="GCP_PROJECT_ID"):
        config.gcp_project_id()
    with pytest.raises(RuntimeError, match="GCS_PROCESSED_BUCKET"):
        config.gcs_processed_bucket()

    monkeypatch.setenv("GCP_PROJECT_ID", "example-project")
    monkeypatch.setenv("GCS_PROCESSED_BUCKET", "example-bucket")
    assert config.gcp_project_id() == "example-project"
    assert config.gcs_processed_bucket() == "example-bucket"


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("VIDEO_TARGET_HEIGHT", "0"),
        ("VIDEO_CRF", "52"),
        ("VIDEO_CONCURRENCY", "0"),
        ("VIDEO_RETRIES", "-1"),
        ("VIDEO_REQUEST_DELAY", "-0.1"),
    ],
)
def test_invalid_video_settings_fail_early(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    value: str,
) -> None:
    monkeypatch.setenv(variable, value)
    getter = {
        "VIDEO_TARGET_HEIGHT": config.video_target_height,
        "VIDEO_CRF": config.video_crf,
        "VIDEO_CONCURRENCY": config.video_concurrency,
        "VIDEO_RETRIES": config.video_retries,
        "VIDEO_REQUEST_DELAY": config.video_request_delay,
    }[variable]
    with pytest.raises(ValueError, match=variable):
        getter()
