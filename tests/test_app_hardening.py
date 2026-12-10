"""App hardening: password gate, quotas, rate limits, provider mode.

Also covers the ALLOW_CLOUD_FALLBACK policy surface and the UI session
index location (DATA_DIR/sessions/<id>/chroma regardless of
CHROMA_DIR/CHROMA_COLLECTION).
"""
from __future__ import annotations

from pathlib import Path

import pytest

import app
from config import ConfigurationError, get_settings


# --- password gate -------------------------------------------------------


def test_password_matches_open_when_unset() -> None:
    assert app._password_matches(None, None)
    assert app._password_matches("", "anything")
    assert app._password_matches(None, "anything")


def test_password_matches_requires_exact_password() -> None:
    assert app._password_matches("s3cret", "s3cret")
    assert not app._password_matches("s3cret", "S3cret")
    assert not app._password_matches("s3cret", "s3cret ")
    assert not app._password_matches("s3cret", "")
    assert not app._password_matches("s3cret", None)


def test_password_gate_blocks_ui_until_correct(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("APP_PASSWORD", "open-sesame")
    monkeypatch.setenv("UI_LANGUAGE", "english")
    at = AppTest.from_file(str(Path(app.__file__))).run(timeout=60)
    assert not at.exception
    # Gate is up: password field present, main UI (chat) absent.
    assert len(at.text_input) == 1
    assert len(at.chat_input) == 0
    assert not (
        "authenticated" in at.session_state
        and at.session_state["authenticated"]
    )

    # Wrong password: still gated, failure counted.
    at.text_input[0].set_value("wrong").run(timeout=60)
    at.button[0].click().run(timeout=60)
    assert not (
        "authenticated" in at.session_state
        and at.session_state["authenticated"]
    )
    assert len(at.chat_input) == 0

    # Correct password: gate opens, main UI renders.
    at.text_input[0].set_value("open-sesame").run(timeout=60)
    at.button[0].click().run(timeout=60)
    assert "authenticated" in at.session_state and at.session_state["authenticated"]
    assert len(at.chat_input) == 1


def test_no_gate_when_password_unset(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("APP_PASSWORD", "")
    at = AppTest.from_file(str(Path(app.__file__))).run(timeout=60)
    assert not at.exception
    assert len(at.chat_input) == 1


# --- rate limits ---------------------------------------------------------


def test_rate_limit_allows_under_limit_and_prunes() -> None:
    events = [100.0, 110.0]
    assert app._rate_limit_wait(events, 3, now=120.0) == 0.0
    # Events older than 60 s are pruned in place.
    assert app._rate_limit_wait(events, 1, now=1000.0) == 0.0
    assert events == []


def test_rate_limit_reports_wait() -> None:
    events = [100.0, 130.0]
    wait = app._rate_limit_wait(events, 2, now=140.0)
    assert wait == pytest.approx(20.0)


def test_rate_limit_zero_means_unlimited() -> None:
    events = [100.0] * 1000
    assert app._rate_limit_wait(events, 0, now=101.0) == 0.0


# --- upload quotas -------------------------------------------------------


def test_quota_refuses_beyond_file_limit() -> None:
    refusal = app._upload_quota_refusal(
        existing_files=20,
        existing_bytes=0,
        incoming_bytes=10,
        is_new_file=True,
        max_files=20,
        max_upload_mb=200,
    )
    assert refusal == "quota_files"


def test_quota_refuses_beyond_size_limit() -> None:
    refusal = app._upload_quota_refusal(
        existing_files=1,
        existing_bytes=199 * 1024 * 1024,
        incoming_bytes=2 * 1024 * 1024,
        is_new_file=True,
        max_files=20,
        max_upload_mb=200,
    )
    assert refusal == "quota_size"


def test_quota_allows_within_limits_and_reuploads() -> None:
    assert (
        app._upload_quota_refusal(
            existing_files=19,
            existing_bytes=0,
            incoming_bytes=10,
            is_new_file=True,
            max_files=20,
            max_upload_mb=200,
        )
        is None
    )
    # Re-upload of an already-indexed file never counts against quotas.
    assert (
        app._upload_quota_refusal(
            existing_files=20,
            existing_bytes=500 * 1024 * 1024,
            incoming_bytes=10,
            is_new_file=False,
            max_files=20,
            max_upload_mb=200,
        )
        is None
    )
    # 0 = unlimited.
    assert (
        app._upload_quota_refusal(
            existing_files=10_000,
            existing_bytes=10**12,
            incoming_bytes=10**9,
            is_new_file=True,
            max_files=0,
            max_upload_mb=0,
        )
        is None
    )


# --- config contract -----------------------------------------------------


def test_new_settings_defaults(monkeypatch) -> None:
    for name in (
        "APP_PASSWORD",
        "ALLOW_CLOUD_FALLBACK",
        "VERIFY_SUPPORT_WITH_LLM",
        "SESSION_MAX_FILES",
        "SESSION_MAX_UPLOAD_MB",
        "SESSION_MAX_QUESTIONS",
        "RATE_LIMIT_UPLOADS_PER_MINUTE",
        "RATE_LIMIT_QUESTIONS_PER_MINUTE",
        "OCR_MAX_PAGE_PIXELS",
        "OCR_TIME_BUDGET_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)
    settings = get_settings()
    assert settings.app_password is None
    assert settings.allow_cloud_fallback is True
    assert settings.verify_support_with_llm is False
    assert settings.session_max_files == 20
    assert settings.session_max_upload_mb == 200
    assert settings.session_max_questions == 100
    assert settings.rate_limit_uploads_per_minute == 10
    assert settings.rate_limit_questions_per_minute == 20
    assert settings.ocr_max_page_pixels == 40_000_000
    assert settings.ocr_time_budget_seconds == 600.0


def test_new_settings_from_env(monkeypatch) -> None:
    monkeypatch.setenv("APP_PASSWORD", "pw")
    monkeypatch.setenv("ALLOW_CLOUD_FALLBACK", "false")
    monkeypatch.setenv("VERIFY_SUPPORT_WITH_LLM", "true")
    monkeypatch.setenv("SESSION_MAX_FILES", "0")  # unlimited
    settings = get_settings()
    assert settings.app_password == "pw"
    assert settings.allow_cloud_fallback is False
    assert settings.verify_support_with_llm is True
    assert settings.session_max_files == 0
    # Password never leaks via repr.
    assert "pw" not in repr(settings).replace("app_password=None", "")


def test_negative_quota_rejected(monkeypatch) -> None:
    monkeypatch.setenv("SESSION_MAX_QUESTIONS", "-1")
    with pytest.raises(ConfigurationError):
        get_settings()


# --- UI session index location ------------------------------------


def test_ui_session_index_ignores_chroma_settings(tmp_path, monkeypatch) -> None:
    """Documented behaviour: UI sessions live under DATA_DIR/sessions/<id>/
    chroma; CHROMA_DIR/CHROMA_COLLECTION only affect programmatic use."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("CHROMA_COLLECTION", "programmatic_only")
    settings = get_settings()
    session_id = "a" * 32
    namespace = app._session_paths(settings.data_dir, session_id)
    assert namespace.chroma_dir == (
        tmp_path / "data" / "sessions" / session_id / "chroma"
    )
    assert namespace.upload_dir == (
        tmp_path / "data" / "sessions" / session_id / "uploads"
    )
    assert namespace.collection_name == "session_" + session_id
    # The programmatic settings still parse and point where configured.
    assert settings.chroma_dir == (tmp_path / "elsewhere").resolve()
    assert settings.collection_name == "programmatic_only"


def test_provider_mode_defaults_to_ollama_primary_without_cloud_toggle(
    monkeypatch,
) -> None:
    """Standbys are always on; the only control is the mode selector."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("APP_PASSWORD", "")
    monkeypatch.setenv("UI_LANGUAGE", "english")
    at = AppTest.from_file(str(Path(app.__file__))).run(timeout=60)
    assert not at.exception
    assert at.session_state["provider_mode"] == "ollama_primary"
    assert "allow_cloud_fallback" not in at.session_state
    assert not any(
        "cloud" in str(toggle.label).casefold() for toggle in at.toggle
    )
    provider_radios = [
        radio for radio in at.radio if radio.label == "Answer provider mode"
    ]
    assert len(provider_radios) == 1
    assert provider_radios[0].value == "ollama_primary"
    assert list(provider_radios[0].options) == [
        "Ollama primary + Groq standby + Gemini standby",
        "Groq primary + Gemini standby (no Ollama)",
    ]
