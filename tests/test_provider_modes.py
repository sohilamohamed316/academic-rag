"""Provider modes: always-on standbys, selectable primary, no cloud toggle."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

import app
import llm
from llm import (
    PROVIDER_MODE_GROQ_PRIMARY,
    PROVIDER_MODE_OLLAMA_PRIMARY,
    CloudPolicyDisabledError,
    LLMConnectionError,
    OllamaAdapter,
    build_llm_adapter,
)

MESSAGES = [{"role": "user", "content": "question"}]
ANSWER_JSON = (
    '{"answer": "Graph vertices connect through edges.", '
    '"cited_chunk_ids": ["C1"]}'
)


class FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def _cloud_ok() -> FakeHTTPResponse:
    return FakeHTTPResponse(
        {"choices": [{"message": {"content": ANSWER_JSON}}]}
    )


def _down(request: Any) -> Any:
    raise urllib.error.URLError(ConnectionRefusedError("refused"))


def _http_error(request: Any, code: int = 429) -> Any:
    raise urllib.error.HTTPError(
        request.full_url, code, "error", {}, io.BytesIO(b"provider error")
    )


def _install(
    monkeypatch: pytest.MonkeyPatch,
    behaviors: dict[str, Callable[[Any], Any]],
) -> list[str]:
    calls: list[str] = []

    def fake_urlopen(request: Any, *, timeout: float) -> Any:
        url = request.full_url
        if "api.groq.com" in url:
            provider = "groq"
        elif "generativelanguage.googleapis.com" in url:
            provider = "gemini"
        else:
            provider = "ollama"
        calls.append(provider)
        return behaviors[provider](request)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    return calls


def _adapter(**overrides: Any) -> OllamaAdapter:
    values: dict[str, Any] = dict(
        base_url="http://localhost:11434",
        model="qwen2.5:7b-instruct",
        max_retries=0,
        groq_api_key="test-groq-key",
        gemini_api_key="test-gemini-key",
    )
    values.update(overrides)
    return OllamaAdapter(**values)


def _settings(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = dict(
        allow_cloud_fallback=True,
        verify_support_with_llm=False,
        groq_api_key="test-groq-key",
        gemini_api_key="test-gemini-key",
        groq_model="groq-test-model",
        gemini_model="gemini-test-model",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen2.5:7b-instruct",
        ollama_timeout_seconds=5,
        ollama_max_retries=0,
        ollama_num_predict=128,
        ollama_num_ctx=8192,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_default_mode_standby_answers_when_ollama_down_no_opt_in(
    monkeypatch,
) -> None:
    """Default session mode needs no toggle flip for Groq standby."""
    calls = _install(
        monkeypatch,
        {
            "ollama": _down,
            "groq": lambda req: _cloud_ok(),
            "gemini": lambda req: pytest.fail("gemini must not be called"),
        },
    )
    adapter = _adapter()  # no allow_cloud_fallback argument, no opt-in
    assert adapter.provider_mode == PROVIDER_MODE_OLLAMA_PRIMARY
    assert adapter.allow_cloud_fallback is True
    assert adapter.configured_providers == ("ollama", "groq", "gemini")
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["ollama", "groq"]
    assert adapter.last_provider == "groq"


def test_default_mode_full_chain_order(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": _down,
            "groq": _http_error,
            "gemini": lambda req: _cloud_ok(),
        },
    )
    adapter = _adapter(provider_mode=PROVIDER_MODE_OLLAMA_PRIMARY)
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["ollama", "groq", "gemini"]
    assert adapter.last_provider == "gemini"


def test_groq_primary_never_calls_ollama(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: pytest.fail("ollama must not be called"),
            "groq": lambda req: _cloud_ok(),
            "gemini": lambda req: pytest.fail("gemini must not be called"),
        },
    )
    adapter = _adapter(provider_mode=PROVIDER_MODE_GROQ_PRIMARY)
    assert adapter.configured_providers == ("groq", "gemini")
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["groq"]
    assert adapter.last_provider == "groq"


def test_groq_primary_falls_through_to_gemini(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: pytest.fail("ollama must not be called"),
            "groq": _http_error,
            "gemini": lambda req: _cloud_ok(),
        },
    )
    adapter = _adapter(provider_mode=PROVIDER_MODE_GROQ_PRIMARY)
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["groq", "gemini"]
    assert adapter.last_provider == "gemini"


def test_groq_primary_missing_groq_key_uses_gemini(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: pytest.fail("ollama must not be called"),
            "groq": lambda req: pytest.fail("groq has no key"),
            "gemini": lambda req: _cloud_ok(),
        },
    )
    adapter = _adapter(
        provider_mode=PROVIDER_MODE_GROQ_PRIMARY, groq_api_key=""
    )
    assert adapter.configured_providers == ("gemini",)
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["gemini"]


def test_groq_primary_without_cloud_keys_clear_error_no_calls(
    monkeypatch,
) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: pytest.fail("ollama must not be called"),
            "groq": lambda req: pytest.fail("groq has no key"),
            "gemini": lambda req: pytest.fail("gemini has no key"),
        },
    )
    adapter = _adapter(
        provider_mode=PROVIDER_MODE_GROQ_PRIMARY,
        groq_api_key="",
        gemini_api_key="",
    )
    with pytest.raises(LLMConnectionError, match="No cloud provider"):
        adapter.generate(MESSAGES)
    assert calls == []


def test_server_policy_off_ollama_primary_is_ollama_only(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": _down,
            "groq": lambda req: pytest.fail("cloud forbidden by policy"),
            "gemini": lambda req: pytest.fail("cloud forbidden by policy"),
        },
    )
    adapter = _adapter(
        settings=_settings(allow_cloud_fallback=False),
        provider_mode=PROVIDER_MODE_OLLAMA_PRIMARY,
    )
    assert adapter.allow_cloud_fallback is False
    with pytest.raises(LLMConnectionError, match="Start Ollama"):
        adapter.generate(MESSAGES)
    assert calls == ["ollama"]


def test_server_policy_off_groq_primary_clear_error_no_calls(
    monkeypatch,
) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: pytest.fail("ollama excluded"),
            "groq": lambda req: pytest.fail("cloud forbidden by policy"),
            "gemini": lambda req: pytest.fail("cloud forbidden by policy"),
        },
    )
    adapter = _adapter(
        settings=_settings(allow_cloud_fallback=False),
        provider_mode=PROVIDER_MODE_GROQ_PRIMARY,
    )
    with pytest.raises(CloudPolicyDisabledError, match="server policy"):
        adapter.generate(MESSAGES)
    assert calls == []


def test_programmatic_allow_cloud_false_still_works_in_groq_mode(
    monkeypatch,
) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: pytest.fail("ollama excluded"),
            "groq": lambda req: pytest.fail("cloud disabled by caller"),
            "gemini": lambda req: pytest.fail("cloud disabled by caller"),
        },
    )
    adapter = _adapter(
        provider_mode=PROVIDER_MODE_GROQ_PRIMARY,
        allow_cloud_fallback=False,
    )
    with pytest.raises(LLMConnectionError, match="allow_cloud_fallback=False"):
        adapter.generate(MESSAGES)
    assert calls == []


def test_build_llm_adapter_threads_provider_mode(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: pytest.fail("ollama must not be called"),
            "groq": lambda req: _cloud_ok(),
            "gemini": lambda req: pytest.fail("gemini must not be called"),
        },
    )
    adapter = build_llm_adapter(
        _settings(), provider_mode=PROVIDER_MODE_GROQ_PRIMARY
    )
    assert adapter.provider_mode == PROVIDER_MODE_GROQ_PRIMARY
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["groq"]


def test_invalid_provider_mode_rejected() -> None:
    with pytest.raises(ValueError, match="provider_mode"):
        _adapter(provider_mode="gemini_primary")


def test_localized_provider_mode_labels() -> None:
    assert app._TEXT["english"]["provider_mode_ollama"] == (
        "Ollama primary + Groq standby + Gemini standby"
    )
    assert app._TEXT["english"]["provider_mode_groq"] == (
        "Groq primary + Gemini standby (no Ollama)"
    )
    assert app._TEXT["arabic"]["provider_mode_ollama"] == (
        "Ollama أساسي + Groq احتياطي + Gemini احتياطي"
    )
    assert app._TEXT["arabic"]["provider_mode_groq"] == (
        "Groq أساسي + Gemini احتياطي (بدون Ollama)"
    )
    assert "allow_cloud" not in app._TEXT["english"]
    assert "allow_cloud" not in app._TEXT["arabic"]


def test_groq_mode_health_marks_ollama_unused() -> None:
    health = {"ollama": "offline", "groq": "ready", "gemini": "ready"}
    display = app._display_health(health, PROVIDER_MODE_GROQ_PRIMARY)
    assert display["ollama"] == "unused"
    assert app._PROVIDER_STATUS_LABELS["arabic"]["unused"] == "غير مستخدم"
    assert app._any_provider_ready(health, PROVIDER_MODE_GROQ_PRIMARY)
    assert not app._any_provider_ready(
        {"ollama": "ready", "groq": "offline", "gemini": "offline"},
        PROVIDER_MODE_GROQ_PRIMARY,
    )


def test_arabic_ui_default_mode_and_labels(monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("APP_PASSWORD", "")
    monkeypatch.setenv("UI_LANGUAGE", "arabic")
    at = AppTest.from_file(str(Path(app.__file__))).run(timeout=60)
    assert not at.exception
    assert at.session_state["provider_mode"] == "ollama_primary"
    assert "allow_cloud_fallback" not in at.session_state
    radios = [
        radio for radio in at.radio if radio.label == "وضع مزوّد الإجابة"
    ]
    assert len(radios) == 1
    assert radios[0].value == "ollama_primary"
    assert list(radios[0].options) == [
        "Ollama أساسي + Groq احتياطي + Gemini احتياطي",
        "Groq أساسي + Gemini احتياطي (بدون Ollama)",
    ]
