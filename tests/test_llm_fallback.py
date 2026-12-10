"""Fallback chain tests: Ollama -> Groq -> Gemini, fully mocked HTTP."""
from __future__ import annotations

import io
import json
import urllib.error
from typing import Any, Callable

import pytest

import llm
from llm import (
    LLMConnectionError,
    OllamaAdapter,
    generate_answer,
    generate_suggested_questions,
)
from retriever import RetrievedChunk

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


def _ollama_ok(content: str = ANSWER_JSON) -> FakeHTTPResponse:
    return FakeHTTPResponse({"message": {"content": content}})


def _cloud_ok(content: str = ANSWER_JSON) -> FakeHTTPResponse:
    return FakeHTTPResponse(
        {"choices": [{"message": {"content": content}}]}
    )


def _http_error(
    url: str, code: int, detail: bytes = b"provider error detail"
) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "error", {}, io.BytesIO(detail))


def _install(
    monkeypatch: pytest.MonkeyPatch,
    behaviors: dict[str, Callable[[Any], Any]],
) -> list[str]:
    """Mock urlopen dispatching by provider; returns the call-order list."""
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
        behavior = behaviors[provider]
        return behavior(request)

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


def test_fallback_order_ollama_then_groq_then_gemini(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                urllib.error.URLError(ConnectionRefusedError("refused"))
            ),
            "groq": lambda req: (_ for _ in ()).throw(
                _http_error(req.full_url, 429)
            ),
            "gemini": lambda req: _cloud_ok(),
        },
    )
    adapter = _adapter()
    assert adapter.configured_providers == ("ollama", "groq", "gemini")
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["ollama", "groq", "gemini"]
    assert adapter.last_provider == "gemini"


def test_every_provider_request_sends_explicit_user_agent(monkeypatch) -> None:
    """Cloudflare blocks urllib's default UA in front of api.groq.com.

    Regression test for the live HTTP 403 / Cloudflare error 1010: every
    provider request (Ollama, Groq, Gemini) must carry the app's explicit
    User-Agent instead of ``Python-urllib/x.y``.
    """
    from config import HTTP_USER_AGENT

    captured: dict[str, Any] = {}

    def behavior(provider: str) -> Callable[[Any], Any]:
        def run(request: Any) -> Any:
            captured[provider] = request
            if provider == "gemini":
                return _cloud_ok()
            raise urllib.error.URLError(ConnectionRefusedError("refused"))

        return run

    _install(
        monkeypatch,
        {provider: behavior(provider) for provider in ("ollama", "groq", "gemini")},
    )
    assert _adapter().generate(MESSAGES) == ANSWER_JSON
    assert set(captured) == {"ollama", "groq", "gemini"}
    for provider, request in captured.items():
        assert request.get_header("User-agent") == HTTP_USER_AGENT, provider
        assert "Python-urllib" not in request.get_header("User-agent")


def test_groq_answers_when_ollama_down_and_gemini_not_called(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                _http_error(req.full_url, 503)
            ),
            "groq": lambda req: _cloud_ok(),
            "gemini": lambda req: pytest.fail("gemini must not be called"),
        },
    )
    adapter = _adapter()
    chunk = RetrievedChunk(
        "c1", "Graph vertices connect through edges.", {}, 0.8, 0.1
    )
    result = generate_answer("What connects vertices?", [chunk], adapter=adapter)
    assert calls == ["ollama", "groq"]
    assert result.provider == "groq"
    assert not result.unsupported


def test_providers_without_keys_are_skipped(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                urllib.error.URLError(ConnectionRefusedError("refused"))
            ),
            "groq": lambda req: pytest.fail("groq has no key and must be skipped"),
            "gemini": lambda req: _cloud_ok(),
        },
    )
    adapter = _adapter(groq_api_key="")
    assert adapter.configured_providers == ("ollama", "gemini")
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["ollama", "gemini"]


def test_auth_and_model_errors_fall_through(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                _http_error(req.full_url, 401)
            ),
            "groq": lambda req: (_ for _ in ()).throw(
                _http_error(req.full_url, 404)
            ),
            "gemini": lambda req: _cloud_ok(),
        },
    )
    assert _adapter().generate(MESSAGES) == ANSWER_JSON
    assert calls == ["ollama", "groq", "gemini"]


def test_all_providers_fail_aggregates_errors_without_keys(monkeypatch) -> None:
    _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                _http_error(req.full_url, 500)
            ),
            "groq": lambda req: (_ for _ in ()).throw(
                _http_error(req.full_url, 401)
            ),
            "gemini": lambda req: (_ for _ in ()).throw(
                urllib.error.URLError(TimeoutError("timed out"))
            ),
        },
    )
    with pytest.raises(LLMConnectionError) as excinfo:
        _adapter().generate(MESSAGES)
    message = str(excinfo.value)
    assert "ollama" in message and "groq" in message and "gemini" in message
    assert "test-groq-key" not in message
    assert "test-gemini-key" not in message


def test_local_only_behaviour_is_identical_without_cloud_keys(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                urllib.error.URLError(ConnectionRefusedError("refused"))
            ),
            "groq": lambda req: pytest.fail("no cloud call without keys"),
            "gemini": lambda req: pytest.fail("no cloud call without keys"),
        },
    )
    adapter = _adapter(groq_api_key="", gemini_api_key="")
    assert adapter.configured_providers == ("ollama",)
    with pytest.raises(LLMConnectionError, match="Start Ollama"):
        adapter.generate(MESSAGES)
    assert calls == ["ollama"]


def test_local_success_never_touches_cloud(monkeypatch) -> None:
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: _ollama_ok(),
            "groq": lambda req: pytest.fail("cloud must not be called"),
            "gemini": lambda req: pytest.fail("cloud must not be called"),
        },
    )
    adapter = _adapter()
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["ollama"]
    assert adapter.last_provider == "ollama"


def test_cloud_payload_uses_openai_shape_and_json_mode(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def groq(request: Any) -> FakeHTTPResponse:
        captured["request"] = request
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return _cloud_ok()

    _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                urllib.error.URLError(ConnectionRefusedError("refused"))
            ),
            "groq": groq,
            "gemini": lambda req: pytest.fail("gemini must not be called"),
        },
    )
    _adapter().generate(MESSAGES)
    assert captured["payload"]["model"] == "openai/gpt-oss-120b"
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert captured["payload"]["messages"] == MESSAGES
    assert (
        captured["request"].get_header("Authorization")
        == "Bearer test-groq-key"
    )


def test_response_format_rejection_retries_without_it(monkeypatch) -> None:
    payloads: list[dict[str, Any]] = []

    def groq(request: Any) -> FakeHTTPResponse:
        payload = json.loads(request.data.decode("utf-8"))
        payloads.append(payload)
        if "response_format" in payload:
            raise _http_error(
                request.full_url,
                400,
                b'{"error": {"message": "response_format is not supported"}}',
            )
        return _cloud_ok()

    _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                urllib.error.URLError(ConnectionRefusedError("refused"))
            ),
            "groq": groq,
            "gemini": lambda req: pytest.fail("gemini must not be called"),
        },
    )
    assert _adapter().generate(MESSAGES) == ANSWER_JSON
    assert len(payloads) == 2
    assert "response_format" not in payloads[1]


def test_suggestion_generation_also_uses_fallback(monkeypatch) -> None:
    questions = json.dumps(
        {"questions": ["What is a graph?", "Define vertices.", "Explain edges."]}
    )
    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                urllib.error.URLError(ConnectionRefusedError("refused"))
            ),
            "groq": lambda req: _cloud_ok(questions),
            "gemini": lambda req: pytest.fail("gemini must not be called"),
        },
    )
    chunk = RetrievedChunk(
        "c1", "Graph vertices connect through edges.", {}, 0.8, 0.1
    )
    result = generate_suggested_questions(
        [chunk], adapter=_adapter(), language="english"
    )
    assert result == ["What is a graph?", "Define vertices.", "Explain edges."]
    assert calls == ["ollama", "groq"]


# ---------------------------------------------------------------------------
# Error-text-driven HTTP 400 parameter retries
# ---------------------------------------------------------------------------


def _cloud_adapter(provider: str = "groq", model: str = "test-model"):
    return llm.OpenAICompatibleAdapter(
        provider=provider,
        endpoint=(
            llm.GEMINI_CHAT_URL if provider == "gemini" else llm.GROQ_CHAT_URL
        ),
        api_key="test-key-not-real",
        model=model,
        timeout_seconds=5,
        num_predict=800,
    )


def _capture_payloads(monkeypatch, behavior):
    payloads: list[dict[str, Any]] = []

    def fake_urlopen(request: Any, *, timeout: float) -> Any:
        payload = json.loads(request.data.decode("utf-8"))
        payloads.append(payload)
        return behavior(payload, len(payloads))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    return payloads


@pytest.mark.parametrize(
    ("detail", "expected"),
    [
        (b"temperature is deprecated", ("temperature",)),
        (b"Invalid argument: top_p", ("top_p",)),
        (b"Unknown name \"topK\"", ("top_k",)),
        (b"responseFormat is not supported", ("response_format",)),
        (b"reasoning effort is not supported", ("reasoning_effort",)),
        (
            b"temperature and response_format are not supported",
            ("temperature", "response_format"),
        ),
        (b"model is overloaded", ()),
    ],
)
def test_parameters_named_in_error(detail: bytes, expected: tuple[str, ...]) -> None:
    payload = {
        "temperature": 0.1,
        "top_p": 0.9,
        "top_k": 40,
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
    }
    assert llm._parameters_named_in_error(detail.decode(), payload) == expected


def test_temperature_400_strips_only_temperature(monkeypatch) -> None:
    def behavior(payload: dict[str, Any], _attempt: int) -> Any:
        if "temperature" in payload:
            raise _http_error(
                llm.GROQ_CHAT_URL,
                400,
                b'{"error": {"message": "temperature is deprecated"}}',
            )
        return _cloud_ok()

    payloads = _capture_payloads(monkeypatch, behavior)
    assert _cloud_adapter().generate(MESSAGES) == ANSWER_JSON
    assert len(payloads) == 2
    assert "temperature" not in payloads[1]
    assert payloads[1]["response_format"] == {"type": "json_object"}


def test_sequential_400s_strip_each_named_parameter_once(monkeypatch) -> None:
    def behavior(payload: dict[str, Any], _attempt: int) -> Any:
        if "temperature" in payload:
            raise _http_error(
                llm.GROQ_CHAT_URL, 400, b"temperature is deprecated"
            )
        if "response_format" in payload:
            raise _http_error(
                llm.GROQ_CHAT_URL, 400, b"response_format is unsupported"
            )
        return _cloud_ok()

    payloads = _capture_payloads(monkeypatch, behavior)
    assert _cloud_adapter().generate(MESSAGES) == ANSWER_JSON
    assert len(payloads) == 3
    assert "temperature" in payloads[0]
    assert "temperature" not in payloads[1]
    assert "response_format" in payloads[1]
    assert "response_format" not in payloads[2]


def test_one_400_naming_two_parameters_strips_both(monkeypatch) -> None:
    def behavior(payload: dict[str, Any], _attempt: int) -> Any:
        if "temperature" in payload or "response_format" in payload:
            raise _http_error(
                llm.GROQ_CHAT_URL,
                400,
                b"temperature and response_format are not supported",
            )
        return _cloud_ok()

    payloads = _capture_payloads(monkeypatch, behavior)
    assert _cloud_adapter().generate(MESSAGES) == ANSWER_JSON
    assert len(payloads) == 2
    assert "temperature" not in payloads[1]
    assert "response_format" not in payloads[1]


def test_unfixable_400_does_not_retry_and_falls_through(monkeypatch) -> None:
    groq_payloads: list[dict[str, Any]] = []

    def groq(request: Any) -> Any:
        groq_payloads.append(json.loads(request.data.decode("utf-8")))
        raise _http_error(
            request.full_url,
            400,
            b'{"error": {"message": "messages are malformed"}}',
        )

    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                urllib.error.URLError(ConnectionRefusedError("refused"))
            ),
            "groq": groq,
            "gemini": lambda req: _cloud_ok(),
        },
    )
    adapter = _adapter()
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["ollama", "groq", "gemini"]
    assert len(groq_payloads) == 1
    assert groq_payloads[0]["temperature"] == 0.1
    assert groq_payloads[0]["response_format"] == {"type": "json_object"}
    assert adapter.last_provider == "gemini"


def test_gemini_payload_omits_sampling_parameters(monkeypatch) -> None:
    payloads = _capture_payloads(
        monkeypatch, lambda _payload, _attempt: _cloud_ok()
    )
    adapter = _cloud_adapter(provider="gemini", model="gemini-3.6-flash")
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert "temperature" not in payloads[0]
    assert "top_p" not in payloads[0]
    assert "top_k" not in payloads[0]


def test_groq_403_falls_through_to_gemini_without_retry(monkeypatch) -> None:
    """Live-found: Groq can return 403 for an inaccessible model/key.

    403 is not a parameter error, so there must be no parameter-strip
    retry -- the chain falls through to Gemini cleanly, once.
    """
    groq_payloads: list[dict[str, Any]] = []

    def groq(request: Any) -> Any:
        groq_payloads.append(json.loads(request.data.decode("utf-8")))
        raise _http_error(
            request.full_url,
            403,
            b'{"error": {"message": "model not accessible for this account"}}',
        )

    calls = _install(
        monkeypatch,
        {
            "ollama": lambda req: (_ for _ in ()).throw(
                urllib.error.URLError(ConnectionRefusedError("refused"))
            ),
            "groq": groq,
            "gemini": lambda req: _cloud_ok(),
        },
    )
    adapter = _adapter()
    assert adapter.generate(MESSAGES) == ANSWER_JSON
    assert calls == ["ollama", "groq", "gemini"]
    assert len(groq_payloads) == 1
    assert adapter.last_provider == "gemini"
