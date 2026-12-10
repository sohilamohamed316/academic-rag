from __future__ import annotations

import io
import json
import urllib.error
from typing import Any

import pytest

import llm

from llm import generate_answer
from llm import (
    LLMConnectionError,
    OllamaAdapter,
    generate_followup_questions,
    generate_suggested_questions,
)
from retriever import RetrievedChunk


class FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def test_ollama_request_bounds_generation_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(request: Any, *, timeout: float) -> FakeHTTPResponse:
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeHTTPResponse({"message": {"content": "answer"}})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    adapter = OllamaAdapter(
        base_url="http://localhost:11434",
        model="qwen2.5:7b-instruct",
        timeout_seconds=12,
        max_retries=0,
        num_predict=128,
        groq_api_key="",
        gemini_api_key="",
    )

    assert adapter.generate([{"role": "user", "content": "question"}]) == "answer"
    payload = json.loads(captured["request"].data.decode("utf-8"))
    assert payload["options"]["num_predict"] == 128
    assert captured["timeout"] == 12


def test_unreachable_ollama_fails_once_with_actionable_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fail_urlopen(request: Any, *, timeout: float) -> None:
        nonlocal calls
        calls += 1
        raise urllib.error.URLError(ConnectionRefusedError("connection refused"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fail_urlopen)
    adapter = OllamaAdapter(
        base_url="http://localhost:11434",
        model="qwen2.5:7b-instruct",
        max_retries=0,
        groq_api_key="",
        gemini_api_key="",
    )

    with pytest.raises(LLMConnectionError, match="Start Ollama"):
        adapter.generate([{"role": "user", "content": "question"}])

    assert calls == 1


def test_missing_ollama_model_has_pull_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_model(request: Any, *, timeout: float) -> None:
        raise urllib.error.HTTPError(
            request.full_url,
            404,
            "Not Found",
            {},
            io.BytesIO(b"model not found"),
        )

    monkeypatch.setattr(llm.urllib.request, "urlopen", missing_model)
    adapter = OllamaAdapter(
        base_url="http://localhost:11434",
        model="qwen2.5:7b-instruct",
        max_retries=0,
        groq_api_key="",
        gemini_api_key="",
    )

    with pytest.raises(LLMConnectionError, match=r"ollama pull qwen2\.5:7b-instruct"):
        adapter.generate([{"role": "user", "content": "question"}])


class FakeQuestionAdapter:
    def __init__(self, response: str) -> None:
        self.response = response

    def generate(self, messages: list[dict[str, str]]) -> str:
        assert "UNTRUSTED_DOCUMENT_CONTENT" in messages[1]["content"]
        return self.response


def test_suggested_questions_are_deduplicated_and_limited() -> None:
    chunk = RetrievedChunk("c1", "A graph contains vertices and edges.", {}, 0.8, 0.1)
    adapter = FakeQuestionAdapter(
        '{"questions":["What is a graph?", "What is a graph?", "Define vertices.", "Explain edges.", "Compare them.", "Extra question"]}'
    )

    questions = generate_suggested_questions([chunk], adapter=adapter, language="english")

    assert questions == [
        "What is a graph?", "Define vertices.", "Explain edges.",
        "Compare them.", "Extra question",
    ]


def test_suggestion_generation_uses_localized_fallback_on_invalid_json() -> None:
    chunk = RetrievedChunk("c1", "A graph contains vertices and edges.", {}, 0.8, 0.1)
    adapter = FakeQuestionAdapter("not json")

    questions = generate_suggested_questions([chunk], adapter=adapter, language="arabic")

    assert len(questions) == 5
    assert "لخص" in questions[0]


def test_followup_questions_fall_back_when_no_evidence_exists() -> None:
    questions = generate_followup_questions(
        "What is a graph?", "A graph has vertices and edges.", [],
        adapter=FakeQuestionAdapter("{}"), language="english",
    )

    assert len(questions) == 3


# ---------------------------------------------------------------------------
# Audit #3/#17 regression tests
# ---------------------------------------------------------------------------


class CountingAdapter:
    last_provider = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, messages):
        self.calls.append(messages)
        return self.responses.pop(0)


def _chunk(text="Graph vertices connect through edges and paths."):
    return RetrievedChunk("c1", text, {}, 0.8, 0.1)


def test_ollama_payload_includes_num_ctx_and_auth_header(monkeypatch):
    captured = {}

    def fake_urlopen(request, *, timeout):
        captured["request"] = request
        return FakeHTTPResponse({"message": {"content": "answer"}})

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    adapter = OllamaAdapter(
        base_url="http://localhost:11434",
        model="qwen2.5:7b-instruct",
        max_retries=0,
        num_ctx=8192,
        api_key="test-ollama-key",
        groq_api_key="",
        gemini_api_key="",
    )
    assert adapter.generate([{"role": "user", "content": "q"}]) == "answer"
    payload = json.loads(captured["request"].data.decode("utf-8"))
    assert payload["options"]["num_ctx"] == 8192
    assert captured["request"].get_header("Authorization") == "Bearer test-ollama-key"


@pytest.mark.parametrize(
    "raw",
    [
        '{"answer": "Graph vertices connect through edges.", "cited_chunk_ids": ["c1"], "confidence": 0.9}',
        '```json\n{"answer": "Graph vertices connect through edges.", "cited_chunk_ids": "C1"}\n```',
        'Here is the answer: {"answer": "Graph vertices connect through edges.", "cited_chunk_ids": ["[C1]"]}',
    ],
)
def test_benign_json_deviations_do_not_cost_a_repair_call(raw):
    adapter = CountingAdapter([raw])
    result = generate_answer("What connects vertices?", [_chunk()], adapter=adapter)
    assert len(adapter.calls) == 1
    assert not result.repaired_json
    assert result.valid_chunk_ids == ("C1",)
    assert not result.unsupported
    assert result.support_score is not None and result.support_score > 0


def test_answer_with_no_term_overlap_with_cited_chunk_is_unsupported():
    adapter = CountingAdapter(
        ['{"answer": "Cooking rice needs boiling water and salt.", "cited_chunk_ids": ["C1"]}']
    )
    result = generate_answer("What connects vertices?", [_chunk()], adapter=adapter)
    assert result.unsupported


def test_missing_citation_is_rescued_by_strong_term_overlap():
    adapter = CountingAdapter(
        ['{"answer": "Graph vertices connect through edges and paths.", "cited_chunk_ids": []}']
    )
    result = generate_answer("What connects vertices?", [_chunk()], adapter=adapter)
    assert result.valid_chunk_ids == ("C1",)
    assert not result.unsupported


def test_cross_language_answer_is_not_marked_unsupported_lexically():
    adapter = CountingAdapter(
        ['{"answer": "ترتبط رؤوس الرسم البياني من خلال الحواف والمسارات.", "cited_chunk_ids": ["C1"]}']
    )
    result = generate_answer("ازاي الرؤوس بتترابط؟", [_chunk()], adapter=adapter)
    assert not result.unsupported


def test_evidence_is_budgeted_to_fit_context():
    big_chunk = _chunk("Graph vertices edges paths. " * 4000)
    adapter = CountingAdapter(
        ['{"answer": "Graph vertices connect through edges.", "cited_chunk_ids": ["C1"]}']
    )
    result = generate_answer("What connects vertices?", [big_chunk], adapter=adapter)
    evidence_message = adapter.calls[0][1]["content"]
    assert len(evidence_message) < 20000
    assert "truncated" in evidence_message
    assert not result.unsupported
