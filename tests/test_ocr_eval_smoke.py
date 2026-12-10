"""OCR resource limits, eval ranking metrics, provider smoke script."""
from __future__ import annotations

import importlib.util
import io
import sys
import json
import time
import urllib.error
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf as fitz
import pytest

import eval as eval_module
import parser as parser_module
from config import get_settings
from eval import CaseResult, EvaluationCase, compute_metrics
from parser import OcrResourceLimitError, _ocr_page, _ocr_render_dpi, parse_pdf


# ---------------------------------------------------------------------------
# OCR pixel cap / adaptive DPI
# ---------------------------------------------------------------------------

class _RectPage:
    """Fake page recording the render matrix instead of allocating pixels."""

    def __init__(self, width: float, height: float) -> None:
        self.rect = SimpleNamespace(width=width, height=height)
        self.matrix: Any = None

    def get_pixmap(self, *, matrix: Any, alpha: bool) -> SimpleNamespace:
        self.matrix = matrix
        return SimpleNamespace(tobytes=lambda fmt: b"png-bytes")


def _settings(**overrides: Any) -> Any:
    return replace(get_settings(), **overrides)


def test_ocr_render_dpi_normal_page_uses_300() -> None:
    page = _RectPage(612, 792)  # letter
    assert _ocr_render_dpi(page, 40_000_000) == 300  # type: ignore[arg-type]


def test_ocr_render_dpi_reduces_for_huge_page_within_cap() -> None:
    # 1000x1000 pt at 300 DPI would be ~17.4M pixels; cap at 4M.
    page = _RectPage(1000, 1000)
    dpi = _ocr_render_dpi(page, 4_000_000)  # type: ignore[arg-type]
    assert 100 <= dpi < 300
    pixels = (1000 * dpi / 72) ** 2
    assert pixels <= 4_000_000


def test_ocr_render_dpi_flags_page_too_large_for_cap() -> None:
    # Even 100 DPI on a 10000x10000 pt page is ~193M pixels >> cap.
    page = _RectPage(10_000, 10_000)
    with pytest.raises(OcrResourceLimitError) as excinfo:
        _ocr_render_dpi(page, 40_000_000)  # type: ignore[arg-type]
    assert excinfo.value.flag == "ocr_page_too_large"


def test_ocr_page_renders_capped_pixmap(monkeypatch: Any) -> None:
    import PIL.Image
    import pytesseract

    class FakeImage:
        def __enter__(self) -> "FakeImage":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(PIL.Image, "open", lambda stream: FakeImage())
    monkeypatch.setattr(
        pytesseract,
        "image_to_string",
        lambda image, *, lang, timeout: "ocr text",
    )
    page = _RectPage(1000, 1000)
    settings = _settings(tesseract_cmd=None, ocr_max_page_pixels=4_000_000)
    assert _ocr_page(page, settings) == "ocr text"  # type: ignore[arg-type]
    rendered_dpi = page.matrix.a * 72
    assert rendered_dpi < 300
    assert (1000 * rendered_dpi / 72) ** 2 <= 4_000_000


def _make_huge_image_pdf(path: Path, size: float = 10_000) -> None:
    document = fitz.open()
    page = document.new_page(width=size, height=size)
    pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20))
    pixmap.clear_with(220)
    page.insert_image(fitz.Rect(0, 0, size, size), pixmap=pixmap)
    document.save(path)
    document.close()


def test_parse_pdf_flags_huge_page_instead_of_rendering(
    tmp_path: Path, monkeypatch: Any
) -> None:
    pdf_path = tmp_path / "huge.pdf"
    _make_huge_image_pdf(pdf_path)
    # Real _ocr_page must refuse before get_pixmap; if it rendered at
    # 300 DPI this would try to allocate a ~1.7 gigapixel pixmap.
    pages = parse_pdf(pdf_path, enable_ocr=True, settings=_settings())
    assert "ocr_page_too_large" in pages[0].flags
    assert pages[0].ocr_used is False


# ---------------------------------------------------------------------------
# Cumulative OCR time budget
# ---------------------------------------------------------------------------

def _make_scan_pdf(path: Path, page_count: int) -> None:
    document = fitz.open()
    for _ in range(page_count):
        page = document.new_page(width=600, height=800)
        pixmap = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 80))
        pixmap.clear_with(220)
        page.insert_image(fitz.Rect(0, 0, 600, 800), pixmap=pixmap)
    document.save(path)
    document.close()


def test_ocr_budget_exhaustion_flags_remaining_pages(
    tmp_path: Path, monkeypatch: Any
) -> None:
    pdf_path = tmp_path / "scan.pdf"
    _make_scan_pdf(pdf_path, page_count=3)
    calls: list[int] = []

    def slow_ocr(page: Any, cfg: Any) -> str:
        calls.append(1)
        time.sleep(0.05)
        return " ".join(["Graph theory studies vertices edges paths."] * 10)

    monkeypatch.setattr(parser_module, "_ocr_page", slow_ocr)
    settings = _settings(ocr_time_budget_seconds=0.01)
    pages = parse_pdf(pdf_path, enable_ocr=True, settings=settings)

    # First page OCRs (budget checked before it, elapsed still 0); after
    # it the budget is blown, so pages 2-3 are flagged, never OCR'd.
    assert len(calls) == 1
    assert pages[0].ocr_used is True
    assert "ocr_budget_exceeded" in pages[1].flags
    assert "ocr_budget_exceeded" in pages[2].flags
    assert pages[1].ocr_used is False


def test_ocr_budget_zero_means_unlimited(
    tmp_path: Path, monkeypatch: Any
) -> None:
    pdf_path = tmp_path / "scan.pdf"
    _make_scan_pdf(pdf_path, page_count=2)
    monkeypatch.setattr(
        parser_module,
        "_ocr_page",
        lambda page, cfg: " ".join(["Graph vertices edges paths."] * 10),
    )
    settings = _settings(ocr_time_budget_seconds=0)
    pages = parse_pdf(pdf_path, enable_ocr=True, settings=settings)
    assert all(page.ocr_used for page in pages)
    assert all("ocr_budget_exceeded" not in page.flags for page in pages)


def test_ocr_timeout_capped_at_remaining_budget(monkeypatch: Any) -> None:
    seen: dict[str, Any] = {}

    def fake_ocr(page: Any, cfg: Any, *, timeout_seconds: float) -> str:
        seen["timeout"] = timeout_seconds
        return "text"

    monkeypatch.setattr(parser_module, "_ocr_page", fake_ocr)
    parser_module._call_ocr_page(object(), _settings(), 5.0)  # type: ignore[arg-type]
    assert seen["timeout"] == 5.0
    # A legacy two-argument callable keeps working even with a budget.
    monkeypatch.setattr(
        parser_module, "_ocr_page", lambda page, cfg: "legacy"
    )
    assert (
        parser_module._call_ocr_page(object(), _settings(), 5.0)  # type: ignore[arg-type]
        == "legacy"
    )


# ---------------------------------------------------------------------------
# Recall@k / MRR / per-language metrics
# ---------------------------------------------------------------------------

def test_recall_at_k_and_mrr() -> None:
    cases = [
        CaseResult("q1", True, retrieval_hit=True, first_relevant_rank=1),
        CaseResult("q2", True, retrieval_hit=True, first_relevant_rank=2),
        CaseResult("q3", True, retrieval_hit=True, first_relevant_rank=5),
        CaseResult("q4", True, retrieval_hit=False, first_relevant_rank=None),
        CaseResult("q5", False, abstained=True),
    ]
    metrics = compute_metrics(cases)
    assert metrics["recall_at_1"] == pytest.approx(1 / 4)
    assert metrics["recall_at_3"] == pytest.approx(2 / 4)
    assert metrics["recall_at_5"] == pytest.approx(3 / 4)
    assert metrics["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 5) / 4)


def test_metrics_split_by_language() -> None:
    cases = [
        CaseResult(
            "en q", True, retrieval_hit=True, answer_correct=True,
            language="en", first_relevant_rank=1,
        ),
        CaseResult(
            "ar q", True, retrieval_hit=False, language="ar",
            first_relevant_rank=None,
        ),
        CaseResult("ar unanswerable", False, abstained=True, language="ar"),
        CaseResult("en unanswerable", False, abstained=False, language="en"),
    ]
    metrics = compute_metrics(cases)
    assert metrics["en_answerable_cases"] == 1
    assert metrics["ar_answerable_cases"] == 1
    assert metrics["en_retrieval_hit_rate"] == 1.0
    assert metrics["ar_retrieval_hit_rate"] == 0.0
    assert metrics["en_mrr"] == 1.0
    assert metrics["ar_mrr"] == 0.0
    assert metrics["ar_abstention_rate"] == 1.0
    assert metrics["en_abstention_rate"] == 0.0
    # Original aggregate keys unchanged.
    assert metrics["retrieval_hit_rate"] == 0.5


def test_eval_corpus_expanded_and_categorized() -> None:
    cases = eval_module.EVALUATION_CASES
    assert len(cases) >= 44
    categories = {case.category for case in cases}
    assert {"table", "equation", "ocr_noise", "arabic"} <= categories
    near_topic = [
        case for case in cases if case.category == "near_topic_unanswerable"
    ]
    assert len(near_topic) >= 6
    assert all(not case.answerable for case in near_topic)
    arabic = [case for case in cases if case.resolved_language == "ar"]
    assert len(arabic) >= 10
    # Answerable cases must declare what a correct answer contains.
    assert all(
        case.expected_terms for case in cases if case.answerable
    )


def test_case_language_derivation() -> None:
    assert EvaluationCase("What is a graph?").resolved_language == "en"
    assert EvaluationCase("ما الرسم البياني؟").resolved_language == "ar"
    assert (
        EvaluationCase("Mixed سؤال", language="en").resolved_language == "en"
    )


def test_run_evaluation_reports_rank(tmp_path: Path) -> None:
    pdf = tmp_path / "input.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    cases = (EvaluationCase("What does a graph contain?", ("vertices",)),)

    def fake_ingest(path: Path, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            source_file=path.name, status="indexed", message="",
            page_count=1, pages_indexed=1, pages_skipped=0, pages_ocr=0,
            pages_flagged=0, chunks_indexed=2, flags={}, partial=False,
        )

    def fake_retrieve(question: str, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            chunks=(
                SimpleNamespace(text="Unrelated chunk.", metadata={}),
                SimpleNamespace(text="A graph has vertices.", metadata={}),
            ),
            abstained=False,
            dense_best_cosine_similarity=0.9,
            best_relevance_score=0.9,
            score_type="combined_dense_bm25_score",
        )

    def fake_answer(question: str, chunks: Any, *, adapter: Any) -> SimpleNamespace:
        return SimpleNamespace(
            answer="Vertices.",
            cited_chunk_ids=("C2",),
            valid_chunk_ids=("C2",),
            invalid_chunk_ids=(),
            unsupported=False,
        )

    report = eval_module.run_evaluation(
        pdf,
        settings=SimpleNamespace(
            data_dir=tmp_path, embedding_model="fake",
            embedding_device="cpu", reranker_enabled=False,
        ),
        cases=cases,
        ingest_fn=fake_ingest,
        retrieve_fn=fake_retrieve,
        answer_fn=fake_answer,
        collection=object(),
        embedding_model=object(),
        adapter=object(),
    )
    assert report.cases[0].first_relevant_rank == 2
    assert report.metrics["recall_at_1"] == 0.0
    assert report.metrics["recall_at_3"] == 1.0
    assert report.metrics["mrr"] == 0.5


# ---------------------------------------------------------------------------
# Provider smoke script (mocked HTTP, no real endpoints)
# ---------------------------------------------------------------------------

def _load_smoke_module() -> Any:
    script = (
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "smoke_providers.py"
    )
    spec = importlib.util.spec_from_file_location("smoke_providers", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses in the script resolve annotations via sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    status = 200

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return b'{"choices": [{"message": {"content": "secret-content"}}]}'


def test_smoke_no_keys_configured() -> None:
    smoke = _load_smoke_module()
    lines: list[str] = []
    assert smoke.run(env={}, out=lines.append) == 2
    assert "No provider keys configured" in lines[0]


def test_smoke_success_never_logs_key_or_content() -> None:
    smoke = _load_smoke_module()
    requests: list[Any] = []

    def fake_opener(request: Any, timeout: float) -> _FakeResponse:
        requests.append(request)
        return _FakeResponse()

    lines: list[str] = []
    code = smoke.run(
        env={"GROQ_API_KEY": "test-key-not-real", "GROQ_MODEL": "m1"},
        opener=fake_opener,
        out=lines.append,
    )
    assert code == 0
    assert len(requests) == 1
    # Key went in the Authorization header only...
    assert requests[0].headers["Authorization"] == "Bearer test-key-not-real"
    # Explicit UA: Cloudflare blocks urllib's default in front of Groq.
    assert requests[0].get_header("User-agent") == smoke.HTTP_USER_AGENT
    payload = json.loads(requests[0].data.decode("utf-8"))
    assert payload["messages"][0]["content"] == smoke.FIXED_PROMPT
    assert "temperature" not in payload
    assert "top_p" not in payload
    assert "top_k" not in payload
    # ...and neither key, prompt, nor response content reached the output.
    output = "\n".join(lines)
    assert "test-key-not-real" not in output
    assert "secret-content" not in output
    assert smoke.FIXED_PROMPT not in output
    assert "groq" in output and "model=m1" in output and "status=200" in output


def test_smoke_failure_exit_nonzero() -> None:
    smoke = _load_smoke_module()

    def failing_opener(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(
            request.full_url, 401, "unauthorized", hdrs=None, fp=io.BytesIO(b"x")
        )

    lines: list[str] = []
    code = smoke.run(
        env={"GEMINI_API_KEY": "test-key-not-real"},
        opener=failing_opener,
        out=lines.append,
    )
    assert code == 1
    assert "status=401" in lines[0] and "FAILED" in lines[0]
    assert "test-key-not-real" not in lines[0]
