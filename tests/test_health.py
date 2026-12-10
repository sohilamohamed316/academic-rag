from __future__ import annotations

import urllib.error

import json
from types import SimpleNamespace

import pytest

import health
from health import check_assistant_health, check_provider_health


@pytest.fixture(autouse=True)
def _clear_health_cache():
    health.clear_health_cache()
    yield
    health.clear_health_cache()


class _Response:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def test_health_reports_ready_when_configured_model_exists(monkeypatch) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *args, **kwargs: _Response(b'{"models":[{"name":"qwen2.5:7b-instruct"}]}'),
    )
    assert check_assistant_health("http://localhost:11434", "qwen2.5:7b-instruct") == "ready"


def test_health_reports_missing_model(monkeypatch) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *args, **kwargs: _Response(b'{"models":[{"name":"llama3:8b"}]}'),
    )
    assert check_assistant_health("http://localhost:11434", "qwen2.5:7b-instruct") == "model_missing"


def test_health_never_raises_when_service_is_offline(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", fail)
    assert check_assistant_health("http://localhost:11434", "qwen2.5:7b-instruct") == "offline"


def test_health_handles_invalid_response(monkeypatch) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *args, **kwargs: _Response(b"not-json")
    )
    assert check_assistant_health("http://localhost:11434", "qwen2.5:7b-instruct") == "offline"


# ---------------------------------------------------------------------------
# Provider health
# ---------------------------------------------------------------------------


def _mock_tags(monkeypatch, payload: bytes) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *args, **kwargs: _Response(payload)
    )


def test_health_wrong_tag_of_same_model_is_not_ready(monkeypatch) -> None:
    _mock_tags(monkeypatch, b'{"models":[{"name":"qwen2.5:72b"}]}')
    assert check_assistant_health("http://localhost:11434", "qwen2.5:7b-instruct") == "model_missing"


def test_health_latest_tag_equivalence(monkeypatch) -> None:
    _mock_tags(monkeypatch, b'{"models":[{"name":"qwen2.5:latest"}]}')
    assert check_assistant_health("http://localhost:11434", "qwen2.5") == "ready"
    _mock_tags(monkeypatch, b'{"models":[{"name":"qwen2.5"}]}')
    assert check_assistant_health("http://localhost:11434", "qwen2.5:latest") == "ready"


def test_health_non_dict_json_does_not_raise(monkeypatch) -> None:
    for payload in (b'["qwen2.5:7b-instruct"]', b"42", b'"ready"', b"null"):
        _mock_tags(monkeypatch, payload)
        assert check_assistant_health("http://localhost:11434", "qwen2.5:7b-instruct") == "offline"


def _provider_settings(**overrides):
    values = dict(
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen2.5:7b-instruct",
        ollama_api_key=None,
        groq_api_key="test-groq-key",
        groq_model="openai/gpt-oss-120b",
        gemini_api_key=None,
        gemini_model="gemini-3.6-flash",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_provider_health_reports_each_provider_without_keys(monkeypatch) -> None:
    def fake_urlopen(request, *, timeout):
        url = request.full_url
        if "localhost" in url:
            return _Response(b'{"models":[{"name":"qwen2.5:7b-instruct"}]}')
        assert "api.groq.com" in url
        assert request.get_header("Authorization") == "Bearer test-groq-key"
        return _Response(
            json.dumps({"data": [{"id": "openai/gpt-oss-120b"}]}).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    result = check_provider_health(_provider_settings())
    assert result == {
        "ollama": "ready",
        "groq": "ready",
        "gemini": "not_configured",
    }
    assert "test-groq-key" not in str(result)


def test_provider_health_unauthorized_and_configured_only(monkeypatch) -> None:
    def unauthorized(request, *, timeout):
        if "localhost" in request.full_url:
            return _Response(b'{"models":[]}')
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", unauthorized)
    result = check_provider_health(
        _provider_settings(gemini_api_key="test-gemini-key")
    )
    assert result["ollama"] == "model_missing"
    assert result["groq"] == "unauthorized"
    assert result["gemini"] == "unauthorized"

    result = check_provider_health(_provider_settings(), probe_cloud=False)
    assert result["groq"] == "configured"
    assert result["gemini"] == "not_configured"


def test_health_probes_send_explicit_user_agent(monkeypatch) -> None:
    """Cloudflare blocks urllib's default UA in front of api.groq.com.

    Regression test for the live HTTP 403 / Cloudflare error 1010: the
    Ollama, Groq, and Gemini health probes must all send the app's
    explicit User-Agent.
    """
    from config import HTTP_USER_AGENT

    captured: dict[str, object] = {}

    def fake_urlopen(request, *, timeout):
        url = request.full_url
        if "localhost" in url:
            captured["ollama"] = request
            return _Response(b'{"models":[{"name":"qwen2.5:7b-instruct"}]}')
        if "api.groq.com" in url:
            captured["groq"] = request
            return _Response(
                json.dumps({"data": [{"id": "openai/gpt-oss-120b"}]}).encode()
            )
        captured["gemini"] = request
        return _Response(
            json.dumps({"data": [{"id": "gemini-3.6-flash"}]}).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    result = check_provider_health(
        _provider_settings(gemini_api_key="test-gemini-key")
    )
    assert result == {"ollama": "ready", "groq": "ready", "gemini": "ready"}
    assert set(captured) == {"ollama", "groq", "gemini"}
    for provider, request in captured.items():
        assert request.get_header("User-agent") == HTTP_USER_AGENT, provider
