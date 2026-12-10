"""Reviewer-regression tests: cloud models, refusals, retrieval, UI."""
from __future__ import annotations

import io
import json
import os
import time
import urllib.error
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import app
import health
import ingestion
import llm
import parser as parser_module
from config import get_settings
from eval import EVALUATION_CASES
from ingestion import (
    IngestionError,
    _check_embedding_context,
    bump_index_version,
    ingest_pdf,
    is_e5_model,
    prefix_passage_texts,
    prefix_query_text,
)
from llm import (
    LLMConnectionError,
    OllamaAdapter,
    OpenAICompatibleAdapter,
    _looks_like_refusal,
    _parse_answer,
    generate_answer,
)
from prompts import build_messages
from retriever import (
    RetrievedChunk,
    _clear_bm25_cache,
    retrieve,
    rewrite_followup_query,
    tokenize_for_bm25,
)

MESSAGES = [{"role": "user", "content": "question"}]


class FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.body


def _cloud_ok(content: str = '{"answer": "ok", "cited_chunk_ids": []}'):
    return FakeHTTPResponse({"choices": [{"message": {"content": content}}]})


def _chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="x",
        text=text,
        metadata={},
        dense_cosine_similarity=0.9,
        rrf_score=0.03,
    )


class StaticAdapter:
    last_provider = "ollama"

    def __init__(self, response: str) -> None:
        self.response = response
        self.seen_messages: list[Any] = []

    def generate(self, messages, *, json_schema=None) -> str:
        self.seen_messages.append(messages)
        return self.response


# ---------------------------------------------------------------------------
# 1. Dead default models + reasoning_effort
# ---------------------------------------------------------------------------


def test_default_cloud_models_are_current(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    settings = get_settings()
    assert settings.groq_model == "openai/gpt-oss-120b"
    assert settings.gemini_model == "gemini-3.6-flash"


def _capture_cloud(monkeypatch, behavior):
    payloads: list[dict[str, Any]] = []

    def fake_urlopen(request, *, timeout):
        payloads.append(json.loads(request.data.decode("utf-8")))
        return behavior(len(payloads))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    return payloads


def test_gpt_oss_sends_low_reasoning_effort(monkeypatch) -> None:
    payloads = _capture_cloud(monkeypatch, lambda n: _cloud_ok())
    adapter = OpenAICompatibleAdapter(
        provider="groq",
        endpoint=llm.GROQ_CHAT_URL,
        api_key="test-key",
        model="openai/gpt-oss-120b",
        timeout_seconds=5,
        num_predict=800,
    )
    adapter.generate(MESSAGES)
    assert payloads[0]["reasoning_effort"] == "low"


def test_non_reasoning_model_omits_reasoning_effort(monkeypatch) -> None:
    payloads = _capture_cloud(monkeypatch, lambda n: _cloud_ok())
    adapter = OpenAICompatibleAdapter(
        provider="gemini",
        endpoint=llm.GEMINI_CHAT_URL,
        api_key="test-key",
        model="gemini-3.6-flash",
        timeout_seconds=5,
        num_predict=800,
    )
    adapter.generate(MESSAGES)
    assert "reasoning_effort" not in payloads[0]


def test_reasoning_effort_dropped_on_400_mentioning_it(monkeypatch) -> None:
    def behavior(attempt: int):
        if attempt == 1:
            raise urllib.error.HTTPError(
                llm.GROQ_CHAT_URL,
                400,
                "bad request",
                {},
                io.BytesIO(b"reasoning_effort is not supported"),
            )
        return _cloud_ok()

    payloads = _capture_cloud(monkeypatch, behavior)
    adapter = OpenAICompatibleAdapter(
        provider="groq",
        endpoint=llm.GROQ_CHAT_URL,
        api_key="test-key",
        model="openai/gpt-oss-120b",
        timeout_seconds=5,
        num_predict=800,
    )
    assert adapter.generate(MESSAGES)
    assert "reasoning_effort" in payloads[0]
    assert "reasoning_effort" not in payloads[1]


# ---------------------------------------------------------------------------
# 2. Correct answers deleted as refusals
# ---------------------------------------------------------------------------

_EVIDENCE = (
    "Binary search halves the sorted array each step and runs in "
    "logarithmic time. It requires sorted input and random access. "
    "لا توجد حالة خاصة عند غياب العنصر سوى إرجاع -1."
)
_LONG_GROUNDED = (
    "Binary search halves the sorted array each step, so it runs in "
    "logarithmic time and requires sorted input with random access. "
    "لا توجد حالة خاصة أخرى مذكورة في المادة غير إرجاع -1 عند غياب "
    "العنصر، وهذا هو كل ما تغطيه المصادر عن هذه النقطة تحديدًا."
)


def test_long_grounded_answer_with_refusal_phrase_survives() -> None:
    adapter = StaticAdapter(
        json.dumps(
            {
                "answer": _LONG_GROUNDED,
                "answerable": True,
                "cited_chunk_ids": ["C1"],
            },
            ensure_ascii=False,
        )
    )
    result = generate_answer("Explain binary search", [_chunk(_EVIDENCE)], adapter=adapter)
    assert not result.unsupported
    assert result.answer == _LONG_GROUNDED


def test_long_grounded_answer_survives_without_answerable_flag() -> None:
    adapter = StaticAdapter(
        json.dumps(
            {"answer": _LONG_GROUNDED, "cited_chunk_ids": ["C1"]},
            ensure_ascii=False,
        )
    )
    result = generate_answer("Explain binary search", [_chunk(_EVIDENCE)], adapter=adapter)
    assert not result.unsupported


def test_short_refusal_is_still_caught() -> None:
    assert _looks_like_refusal("The material does not contain this information.")
    assert _looks_like_refusal("لا توجد معلومات كافية في المادة للإجابة.")
    adapter = StaticAdapter(
        '{"answer": "The material does not contain this.", '
        '"cited_chunk_ids": ["C1"]}'
    )
    result = generate_answer("Anything?", [_chunk(_EVIDENCE)], adapter=adapter)
    assert result.unsupported


def test_explicit_unanswerable_flag_wins() -> None:
    adapter = StaticAdapter(
        json.dumps(
            {
                "answer": _LONG_GROUNDED,
                "answerable": False,
                "cited_chunk_ids": ["C1"],
            },
            ensure_ascii=False,
        )
    )
    result = generate_answer("Explain binary search", [_chunk(_EVIDENCE)], adapter=adapter)
    assert result.unsupported


def test_parse_answer_answerable_backward_compatible() -> None:
    assert _parse_answer('{"answer": "x", "cited_chunk_ids": ["C1"]}')[2] is None
    parsed = _parse_answer(
        '{"answer": "x", "answerable": false, "cited_chunk_ids": []}'
    )
    assert parsed is not None and parsed[2] is False


# ---------------------------------------------------------------------------
# 3. Query-rewrite pollution
# ---------------------------------------------------------------------------


def test_rewrite_ignores_relative_that_in_standalone_question() -> None:
    history = [{"question": "Explain binary search", "answer": "It halves."}]
    question = "What is the algorithm that sorts in O(n log n)?"
    assert rewrite_followup_query(question, history) == question


def test_rewrite_ignores_late_pronoun_in_long_question() -> None:
    history = [{"question": "Graph theory", "answer": "Vertices and edges."}]
    question = (
        "In the context of sorting networks and parallel comparisons, "
        "how many stages does it need for sixteen inputs?"
    )
    assert rewrite_followup_query(question, history) == question


def test_rewrite_still_catches_early_pronoun_and_arabic() -> None:
    history = [{"question": "Explain binary search", "answer": "It halves."}]
    assert "It halves" in rewrite_followup_query(
        "What does it return when the element is missing?", history
    )
    assert "It halves" in rewrite_followup_query("اشرح ده اكتر", history)
    assert "It halves" in rewrite_followup_query("What does that mean?", history)


def test_rewrite_ignores_late_arabic_demonstrative() -> None:
    history = [{"question": "Graph theory", "answer": "Vertices and edges."}]
    question = "ما هي الخوارزمية المستخدمة في ترتيب المصفوفات وهل ده مذكور في المحاضرة؟"
    assert rewrite_followup_query(question, history) == question


# ---------------------------------------------------------------------------
# 4. Silent cloud fallback: toggle + known-offline skip
# ---------------------------------------------------------------------------


def _chain_adapter(monkeypatch, behaviors, **overrides):
    calls: list[str] = []

    def fake_urlopen(request, *, timeout):
        url = request.full_url
        provider = (
            "groq"
            if "api.groq.com" in url
            else "gemini"
            if "generativelanguage" in url
            else "ollama"
        )
        calls.append(provider)
        return behaviors[provider]()

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    kwargs: dict[str, Any] = dict(
        base_url="http://localhost:11434",
        model="qwen2.5:7b-instruct",
        groq_api_key="test-groq-key",
        gemini_api_key="",
    )
    kwargs.update(overrides)
    return OllamaAdapter(**kwargs), calls


def _ollama_down():
    raise urllib.error.URLError("connection refused")


def test_cloud_toggle_off_never_calls_cloud(monkeypatch) -> None:
    adapter, calls = _chain_adapter(
        monkeypatch,
        {"ollama": _ollama_down, "groq": lambda: _cloud_ok()},
        allow_cloud_fallback=False,
    )
    with pytest.raises(LLMConnectionError):
        adapter.generate(MESSAGES)
    assert calls == ["ollama"]


def test_known_offline_skips_straight_to_cloud(monkeypatch) -> None:
    adapter, calls = _chain_adapter(
        monkeypatch,
        {"ollama": _ollama_down, "groq": lambda: _cloud_ok()},
        ollama_known_offline=True,
    )
    adapter.generate(MESSAGES)
    assert calls == ["groq"]
    assert adapter.last_provider == "groq"


def test_known_offline_without_cloud_keys_still_tries_ollama(monkeypatch) -> None:
    adapter, calls = _chain_adapter(
        monkeypatch,
        {
            "ollama": lambda: FakeHTTPResponse(
                {"message": {"content": '{"answer": "ok", "cited_chunk_ids": []}'}}
            )
        },
        groq_api_key="",
        ollama_known_offline=True,
    )
    adapter.generate(MESSAGES)
    assert calls == ["ollama"]


def test_provider_badge_distinguishes_local_and_cloud() -> None:
    text = app._TEXT["english"]
    assert "locally" in (app._provider_badge("ollama", text) or "")
    badge = app._provider_badge("groq", text) or ""
    assert "Groq" in badge and "cloud" in badge
    assert app._provider_badge(None, text) is None


# ---------------------------------------------------------------------------
# 5. Internal details leak + localized ingestion messages
# ---------------------------------------------------------------------------


class _EmptyCollection:
    metadata: dict[str, Any] = {}

    def get(self, **kwargs):
        return {"ids": [], "metadatas": [], "documents": []}


def test_ingest_not_pdf_message_code_and_no_path_leak(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        ingestion, "open_collection", lambda config, **kw: _EmptyCollection()
    )
    bad = tmp_path / "lecture.pdf"
    bad.write_bytes(b"this is not a pdf at all, really")
    summary = ingest_pdf(bad)
    assert summary.status == "error"
    assert summary.message_code == "not_pdf"
    assert str(tmp_path) not in summary.message


def test_ingest_missing_file_message_code(tmp_path: Path) -> None:
    summary = ingest_pdf(tmp_path / "nope.pdf")
    assert summary.message_code == "missing_file"
    assert str(tmp_path) not in summary.message


def test_ingestion_message_localized_from_code() -> None:
    arabic = app._ingestion_message(
        "too_large", {"limit_mb": 100}, "arabic"
    )
    assert "100" in arabic and "ميجابايت" in arabic
    english = app._ingestion_message("duplicate", {"other_name": "a.pdf"}, "english")
    assert "a.pdf" in english
    # Unknown codes degrade to the generic localized failure, never raw text.
    assert app._ingestion_message("???", {}, "english") == app._ingestion_message(
        "failed", {}, "english"
    )


# ---------------------------------------------------------------------------
# 6. Embedding context guard + e5 prefixes
# ---------------------------------------------------------------------------


def test_embedding_context_guard_rejects_short_context_model() -> None:
    model = SimpleNamespace(max_seq_length=128)
    with pytest.raises(IngestionError, match="silently truncated"):
        _check_embedding_context(
            model,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            800,
        )


def test_embedding_context_guard_accepts_fitting_model() -> None:
    _check_embedding_context(
        SimpleNamespace(max_seq_length=512),
        "intfloat/multilingual-e5-small",
        400,
    )
    _check_embedding_context(SimpleNamespace(max_seq_length=8192), "BAAI/bge-m3", 800)
    _check_embedding_context(SimpleNamespace(), "unknown/model", 800)


def test_e5_prefixes() -> None:
    assert is_e5_model("intfloat/multilingual-e5-small")
    assert not is_e5_model("BAAI/bge-m3")
    assert prefix_query_text("hello", "intfloat/multilingual-e5-small") == "query: hello"
    assert prefix_query_text("hello", "BAAI/bge-m3") == "hello"
    assert prefix_passage_texts(["a", "passage: b"], "intfloat/e5-base") == [
        "passage: a",
        "passage: b",
    ]


# ---------------------------------------------------------------------------
# Smaller notes
# ---------------------------------------------------------------------------


def test_tokenizer_keeps_accents_and_greek() -> None:
    tokens = tokenize_for_bm25("café naïve α β σ λ résumé")
    for expected in ("café", "cafe", "naïve", "α", "β", "σ", "λ", "résumé"):
        assert expected in tokens


def test_language_resolver_keeps_language_on_none() -> None:
    assert app._resolve_language(None, "arabic", "english") == "arabic"
    assert app._resolve_language(None, None, "arabic") == "arabic"
    assert app._resolve_language("English", "arabic", "arabic") == "english"
    assert app._resolve_language("العربية", "english", "english") == "arabic"


def test_count_phrase_arabic_pluralization() -> None:
    assert app._count_phrase("arabic", 1, "files") == "ملف واحد"
    assert app._count_phrase("arabic", 2, "files") == "ملفان"
    assert app._count_phrase("arabic", 3, "files") == "3 ملفات"
    assert app._count_phrase("arabic", 11, "files") == "11 ملفًا"
    assert app._count_phrase("english", 1, "pages") == "1 page"
    assert app._count_phrase("english", 2, "pages") == "2 pages"


def test_visible_labels_hide_hash_only_when_unambiguous() -> None:
    files = [
        {"source_file": "lecture [a1b2c3d4].pdf", "source_path": "/x/1"},
        {"source_file": "graphs [e5f6a7b8].pdf", "source_path": "/x/2"},
        {"source_file": "graphs [00112233].pdf", "source_path": "/x/3"},
    ]
    labels = app._visible_file_labels(files)
    assert labels["/x/1"] == "lecture.pdf"
    assert labels["/x/2"] == "graphs [e5f6a7b8].pdf"
    assert labels["/x/3"] == "graphs [00112233].pdf"


def test_cleanup_stale_sessions(tmp_path: Path, monkeypatch) -> None:
    sessions = tmp_path / "sessions"
    old = sessions / ("a" * 32)
    fresh = sessions / ("b" * 32)
    active_old = sessions / ("c" * 32)
    other = sessions / "not-a-session"
    for folder in (old, fresh, active_old, other):
        (folder / "uploads").mkdir(parents=True)
    long_ago = time.time() - 30 * 86400
    for folder in (old, active_old, other):
        os.utime(folder, (long_ago, long_ago))
    forgotten: list[Path] = []
    monkeypatch.setattr(app, "forget_chroma_dir", forgotten.append)

    removed = app._cleanup_stale_sessions(
        tmp_path, active_session_ids={"c" * 32}
    )
    assert removed == 1
    assert not old.exists()
    assert fresh.exists() and active_old.exists() and other.exists()
    assert forgotten == [old / "chroma"]


def test_parser_page_failure_flags_and_continues(
    tmp_path: Path, monkeypatch
) -> None:
    pdf = tmp_path / "lecture.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake content for header check")

    class FakePage:
        rect = SimpleNamespace(width=612.0, height=792.0)

        def get_text(self, kind, sort=False):
            return {
                "width": 612.0,
                "height": 792.0,
                "blocks": [
                    {
                        "type": 0,
                        "bbox": (0, 0, 612, 100),
                        "lines": [
                            {
                                "bbox": (0, 0, 612, 20),
                                "spans": [
                                    {
                                        "text": "Graph vertices and edges.",
                                        "size": 11.0,
                                        "font": "Helvetica",
                                        "bbox": (0, 0, 300, 20),
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }

        def get_images(self, full=True):
            return []

    class FakeDocument:
        needs_pass = False
        page_count = 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def load_page(self, index):
            if index == 1:
                raise RuntimeError("corrupt page")
            return FakePage()

    monkeypatch.setattr(parser_module.fitz, "open", lambda path: FakeDocument())
    pages = parser_module.parse_pdf(pdf)
    assert len(pages) == 2
    assert "vertices" in pages[0].text
    assert pages[1].flags == ["extract_failed"]


def test_health_cache_avoids_repeat_probes(monkeypatch) -> None:
    health.clear_health_cache()
    calls = {"count": 0}

    def fake_urlopen(request, *, timeout):
        calls["count"] += 1
        if "localhost" in request.full_url:
            return FakeHTTPResponse({"models": [{"name": "qwen2.5:7b-instruct"}]})
        return FakeHTTPResponse({"data": [{"id": "openai/gpt-oss-120b"}]})

    monkeypatch.setattr(health.urllib.request, "urlopen", fake_urlopen)
    settings = SimpleNamespace(
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen2.5:7b-instruct",
        ollama_api_key=None,
        groq_api_key="test-key",
        groq_model="openai/gpt-oss-120b",
        gemini_api_key=None,
        gemini_model="gemini-3.6-flash",
    )
    first = health.check_provider_health(settings)
    probed = calls["count"]
    second = health.check_provider_health(settings)
    assert first == second == {
        "ollama": "ready",
        "groq": "ready",
        "gemini": "not_configured",
    }
    assert probed == 2  # ollama + groq, in parallel
    assert calls["count"] == probed  # second call served from cache
    health.clear_health_cache()


def test_chroma_client_cache_is_bounded(monkeypatch, tmp_path: Path) -> None:
    created: list[Any] = []

    class FakeClient:
        def __init__(self, path, settings):
            self.path = path
            self.closed = False
            created.append(self)

        def close(self):
            self.closed = True

    fake_config = SimpleNamespace(Settings=lambda **kw: SimpleNamespace(**kw))
    import sys
    import types

    chromadb_module = types.ModuleType("chromadb")
    chromadb_module.PersistentClient = FakeClient  # type: ignore[attr-defined]
    config_module = types.ModuleType("chromadb.config")
    config_module.Settings = fake_config.Settings  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "chromadb", chromadb_module)
    monkeypatch.setitem(sys.modules, "chromadb.config", config_module)
    monkeypatch.setattr(ingestion, "_CLIENT_CACHE_MAX", 2)
    ingestion.clear_chroma_client_cache()
    try:
        for index in range(3):
            ingestion._get_chroma_client(tmp_path / f"dir{index}")
        assert len(ingestion._CLIENT_CACHE) == 2
        assert created[0].closed  # LRU evicted and closed
        assert not created[-1].closed
    finally:
        ingestion.clear_chroma_client_cache()


# ---------------------------------------------------------------------------
# Improvements
# ---------------------------------------------------------------------------


def test_ollama_structured_output_schema_sent_and_downgraded(monkeypatch) -> None:
    payloads: list[dict[str, Any]] = []

    def behavior(attempt: int):
        if attempt == 1:
            raise urllib.error.HTTPError(
                "http://localhost:11434/api/chat",
                400,
                "bad request",
                {},
                io.BytesIO(b"format must be a string"),
            )
        return FakeHTTPResponse(
            {"message": {"content": '{"answer": "ok", "cited_chunk_ids": ["C1"]}'}}
        )

    def fake_urlopen(request, *, timeout):
        payloads.append(json.loads(request.data.decode("utf-8")))
        return behavior(len(payloads))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    adapter = OllamaAdapter(
        base_url="http://localhost:11434",
        model="qwen2.5:7b-instruct",
        groq_api_key="",
        gemini_api_key="",
    )
    result = generate_answer(
        "What is a graph?",
        [_chunk("Graph vertices connect through edges.")],
        adapter=adapter,
    )
    assert not result.unsupported
    assert isinstance(payloads[0]["format"], dict)
    assert payloads[0]["format"]["required"] == [
        "answer",
        "answerable",
        "cited_chunk_ids",
    ]
    assert payloads[1]["format"] == "json"


def test_history_reaches_llm_prompt_bounded() -> None:
    history = [
        {"question": f"q{i}", "answer": f"a{i}"} for i in range(6)
    ]
    messages = build_messages(
        "Explain more", [_chunk("evidence")], history=history
    )
    payload = json.loads(messages[1]["content"])
    recent = payload["recent_conversation"]
    assert [turn["question"] for turn in recent] == ["q3", "q4", "q5"]


def test_inline_citations_count_as_citations() -> None:
    adapter = StaticAdapter(
        '{"answer": "Graph vertices connect through edges [C1].", '
        '"answerable": true, "cited_chunk_ids": []}'
    )
    result = generate_answer(
        "What is a graph?",
        [_chunk("Graph vertices connect through edges.")],
        adapter=adapter,
    )
    assert result.valid_chunk_ids == ("C1",)
    assert not result.unsupported


def test_inline_citation_labels_rendered_in_app(monkeypatch) -> None:
    from llm import AnswerResult
    from retriever import RetrievalResult

    chunk = RetrievedChunk(
        chunk_id="x",
        text="Graph vertices connect through edges.",
        metadata={
            "source_file": "graphs.pdf",
            "page_start": 3,
            "page_end": 3,
            "content_type": "text",
        },
        dense_cosine_similarity=0.9,
        rrf_score=0.03,
    )
    retrieval = RetrievalResult(
        query="What is a graph?",
        chunks=(chunk,),
        abstained=False,
        abstention_reason=None,
        best_relevance_score=0.9,
        score_type="combined_dense_bm25_score",
        dense_best_cosine_similarity=0.9,
    )
    monkeypatch.setattr(app, "_adapter_for", lambda config, **kw: object())
    monkeypatch.setattr(
        app,
        "generate_answer",
        lambda *a, **kw: AnswerResult(
            answer="Vertices connect [C1] and this is invented [C9].",
            cited_chunk_ids=("C1",),
            valid_chunk_ids=("C1",),
            invalid_chunk_ids=(),
            unsupported=False,
            repaired_json=False,
            provider="groq",
        ),
    )
    response = app._answer_from_retrieval(
        retrieval, SimpleNamespace(), app._TEXT["english"], question="q"
    )
    assert "[graphs.pdf, p. 3]" in response["answer"]
    assert "[C9]" not in response["answer"]
    assert response["provider"] == "groq"


class _VersionedCollection:
    """Fake collection carrying an index-version counter."""

    metadata: dict[str, Any] = {}

    def __init__(self, records):
        self.records = records
        self._academic_rag_version = 0
        self.get_calls = 0

    def get(self, *, where=None, include=None):
        self.get_calls += 1
        return {
            "ids": [record_id for record_id, _ in self.records],
            "documents": [document for _, document in self.records],
            "metadatas": [{} for _ in self.records],
        }

    def query(self, *, query_embeddings, n_results, where=None, include=None):
        ids = [record_id for record_id, _ in self.records][:n_results]
        docs = dict(self.records)
        return {
            "ids": [ids],
            "documents": [[docs[record_id] for record_id in ids]],
            "metadatas": [[{} for _ in ids]],
            "distances": [[0.05] * len(ids)],
        }


class _FakeEmbedding:
    def encode(self, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]


def test_bm25_corpus_cached_against_index_version() -> None:
    _clear_bm25_cache()
    collection = _VersionedCollection(
        [("c1", "Graph vertices connect through edges.")]
    )
    settings = replace(get_settings(), abstention_threshold=0.35)
    for _ in range(2):
        result = retrieve(
            "graph vertices",
            settings=settings,
            embedding_model=_FakeEmbedding(),
            collection=collection,
        )
        assert not result.abstained
    assert collection.get_calls == 1  # second query served from cache
    bump_index_version(collection)
    retrieve(
        "graph vertices",
        settings=settings,
        embedding_model=_FakeEmbedding(),
        collection=collection,
    )
    assert collection.get_calls == 2  # version bump invalidates
    _clear_bm25_cache()


def test_relative_chunk_filtering_drops_weak_chunks() -> None:
    _clear_bm25_cache()

    class Collection(_VersionedCollection):
        def query(self, *, query_embeddings, n_results, where=None, include=None):
            distances = {"strong": 0.05, "weak": 0.75, "also": 0.2}
            ids = list(distances)[:n_results]
            docs = dict(self.records)
            return {
                "ids": [ids],
                "documents": [[docs[record_id] for record_id in ids]],
                "metadatas": [[{} for _ in ids]],
                "distances": [[distances[record_id] for record_id in ids]],
            }

    collection = Collection(
        [
            ("strong", "alpha beta gamma delta together"),
            ("weak", "alpha mentioned once in passing"),
            ("also", "alpha beta gamma delta again"),
        ]
    )
    # No index version: exercise the fingerprint path.
    del collection._academic_rag_version
    result = retrieve(
        "alpha beta gamma delta",
        settings=replace(get_settings(), abstention_threshold=0.35),
        embedding_model=_FakeEmbedding(),
        collection=collection,
    )
    assert not result.abstained
    assert {chunk.chunk_id for chunk in result.chunks} == {"strong", "also"}
    _clear_bm25_cache()


def test_eval_cases_include_near_topic_and_arabic() -> None:
    unanswerable = [case for case in EVALUATION_CASES if not case.answerable]
    assert any("quicksort" in case.question for case in unanswerable)
    assert any("البحث الخطي" in case.question for case in unanswerable)
    arabic = [
        case
        for case in EVALUATION_CASES
        if any("\u0600" <= char <= "\u06ff" for char in case.question)
    ]
    assert len(arabic) >= 6
