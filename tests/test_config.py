from __future__ import annotations

import pytest

import os
import subprocess
import sys

import config

from config import ConfigurationError, get_settings


def test_cpu_friendly_generation_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("OLLAMA_MAX_RETRIES", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_PREDICT", raising=False)
    monkeypatch.delenv("RETRIEVAL_TOP_K", raising=False)

    settings = get_settings()

    assert settings.ollama_model == "qwen2.5:7b-instruct"
    assert settings.ollama_timeout_seconds == 180.0
    assert settings.ollama_max_retries == 0
    assert settings.ollama_num_predict == 800
    assert settings.retrieval_top_k == 6


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("OLLAMA_NUM_PREDICT", "0", "OLLAMA_NUM_PREDICT"),
        ("ABSTENTION_THRESHOLD", "nan", "ABSTENTION_THRESHOLD"),
        ("OLLAMA_BASE_URL", "localhost:11434", "OLLAMA_BASE_URL"),
        ("UI_LANGUAGE", "bilingual", "UI_LANGUAGE"),
    ],
)
def test_rejects_invalid_runtime_settings(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    value: str,
    message: str,
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ConfigurationError, match=message):
        get_settings()


# ---------------------------------------------------------------------------
# Audit #16 + fallback-chain settings
# ---------------------------------------------------------------------------


def test_empty_env_values_are_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "")
    monkeypatch.setenv("UI_LANGUAGE", "   ")
    monkeypatch.setenv("OLLAMA_MODEL", "")
    settings = get_settings()
    assert settings.ollama_base_url == "http://localhost:11434"
    assert settings.ui_language == "arabic"  # matches .env.example
    assert settings.ollama_model == "qwen2.5:7b-instruct"


def test_non_string_streamlit_secrets_are_coerced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RETRIEVAL_TOP_K", raising=False)
    monkeypatch.delenv("RERANKER_ENABLED", raising=False)
    monkeypatch.delenv("ABSTENTION_THRESHOLD", raising=False)
    secrets = {"RETRIEVAL_TOP_K": 6, "RERANKER_ENABLED": True,
               "ABSTENTION_THRESHOLD": 0.4}
    monkeypatch.setattr(config, "_streamlit_secret", secrets.get)
    settings = get_settings()
    assert settings.retrieval_top_k == 6
    assert settings.reranker_enabled is True
    assert settings.abstention_threshold == 0.4


def test_fallback_and_context_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OLLAMA_NUM_CTX", "GROQ_API_KEY", "GROQ_MODEL",
                 "GEMINI_API_KEY", "GEMINI_MODEL", "OLLAMA_API_KEY",
                 "RERANKER_ABSTENTION_THRESHOLD"):
        monkeypatch.delenv(name, raising=False)
    settings = get_settings()
    assert settings.ollama_num_ctx == 8192
    assert settings.groq_api_key is None
    assert settings.groq_model == "openai/gpt-oss-120b"
    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-3.6-flash"
    assert settings.ollama_api_key is None
    assert settings.reranker_abstention_threshold == 0.5


def test_api_keys_never_appear_in_settings_repr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-secret-value")
    assert "test-secret-value" not in repr(get_settings())


def test_importing_config_does_not_crash_on_bad_env() -> None:
    env = dict(os.environ, OLLAMA_BASE_URL="not-a-url")
    code = (
        "import config; print('imported');\n"
        "try:\n"
        "    config.settings\n"
        "except config.ConfigurationError as exc:\n"
        "    print('friendly:', exc)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False, capture_output=True, text=True, env=env,
        cwd=str(config.PROJECT_DIR), timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert "imported" in completed.stdout
    assert "friendly:" in completed.stdout
    assert "OLLAMA_BASE_URL" in completed.stdout
