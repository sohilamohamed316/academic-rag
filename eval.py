"""Offline evaluation harness for Academic RAG.

Safety contract: the PDF given via ``--pdf`` is an input and is
never overwritten or regenerated.  Fixture generation writes only to an
explicit ``--generate-fixture`` output path and refuses to overwrite an
existing file.  Metrics score answer correctness (not only terms in
retrieved chunks), citation validity keeps abstained answerable cases in
the denominator, abstention counts LLM-level refusals, and the process
exits nonzero when any metric is below its threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from config import ConfigurationError, get_settings
from ingestion import (
    FileIngestionSummary,
    IngestionError,
    open_collection,
    ingest_pdf,
    load_embedding_model,
)
from llm import LLMError, OllamaAdapter, generate_answer
from retriever import RetrievalError, retrieve


logger = logging.getLogger("academic_rag.eval")


@dataclass(frozen=True)
class EvaluationCase:
    question: str
    expected_terms: tuple[str, ...] = ()
    answerable: bool = True
    # "ar" / "en"; empty means derive from the question script.
    language: str = ""
    # Coverage bucket: general / table / equation / ocr_noise / arabic /
    # near_topic_unanswerable / unanswerable.
    category: str = "general"

    @property
    def resolved_language(self) -> str:
        if self.language:
            return self.language
        return "ar" if re.search(r"[\u0600-\u06ff]", self.question) else "en"


EVALUATION_CASES = (
    EvaluationCase("What does a graph contain?", ("vertices", "edges")),
    EvaluationCase(
        "What does the Arabic sentence say the graph contains?",
        ("رؤوس", "حواف"),
    ),
    EvaluationCase("What is the complexity of binary search?", ("o(log n)",)),
    EvaluationCase("Which Python loop is shown in the notes?", ("range(5)",)),
    EvaluationCase("What are the two columns in the complexity table?", ("algorithm", "complexity")),
    EvaluationCase("What is the merge sort complexity in the sample?", ("o(n log n)",)),
    EvaluationCase("What do the notes say about a path?", ("connects", "vertices")),
    EvaluationCase("How many vertices are stated in the graph example?", ("four",)),
    EvaluationCase("What is the professor's office number?", answerable=False),
    EvaluationCase("In what year was this course taught?", answerable=False),
    EvaluationCase("Define a graph using the notes.", ("vertices", "edges")),
    EvaluationCase("Name the parts of a graph.", ("vertices", "edges")),
    EvaluationCase("What is the running time of merge sort?", ("o(n log n)",)),
    EvaluationCase("State the complexity of binary search in Big O notation.", ("o(log n)",)),
    EvaluationCase("Which data structure concept connects vertices?", ("path",)),
    EvaluationCase("ما مكونات الرسم البياني؟", ("رؤوس", "حواف")),
    EvaluationCase("ماذا تقول المذكرة عن المسار؟", ("connects", "vertices")),
    EvaluationCase("ما تعقيد خوارزمية merge sort؟", ("o(n log n)",)),
    EvaluationCase("What is the university's grading policy?", answerable=False),
    EvaluationCase("Who authored the textbook?", answerable=False),
    EvaluationCase("What is the student's phone number?", answerable=False),
    # Near-topic but not in the file: retrieval will find topically close
    # chunks, so these test abstention/refusal rather than topic distance.
    EvaluationCase(
        "What is the complexity of quicksort in the sample?",
        answerable=False,
    ),
    EvaluationCase(
        "How many edges are stated in the graph example?",
        answerable=False,
    ),
    EvaluationCase(
        "What does the sample say about depth-first search?",
        answerable=False,
    ),
    EvaluationCase("ما تعقيد خوارزمية البحث الخطي؟", answerable=False),
    EvaluationCase("كم عدد الحواف في مثال الرسم البياني؟", answerable=False),
    # Arabic-page cases (the fixture's Arabic page covers both facts).
    EvaluationCase("مم يتكون الرسم البياني؟", ("رؤوس", "حواف")),
    EvaluationCase(
        "ما تعقيد البحث الثنائي المذكور بالعربية؟", ("o(log n)",)
    ),
    # --- Round-3 expansion.  Answerable cases below are backed by the
    # fixture pages added in generate_sample_pdf (second table, equations,
    # OCR-noise page, extra Arabic sentences); keep the two in sync. ---
    # Table content: values that only appear as table cells.
    EvaluationCase(
        "In the complexity table, which algorithm is listed with O(n log n)?",
        ("merge sort",),
        category="table",
    ),
    EvaluationCase(
        "What complexity does the table give for binary search?",
        ("o(log n)",),
        category="table",
    ),
    EvaluationCase(
        "According to the table, what operations does a stack support?",
        ("push", "pop"),
        category="table",
    ),
    EvaluationCase(
        "Which structure uses enqueue and dequeue in the table?",
        ("queue",),
        category="table",
    ),
    # Equation-like content.
    EvaluationCase(
        "What is the derivative of x^2 according to the notes?",
        ("2x",),
        category="equation",
    ),
    EvaluationCase(
        "In the quadratic formula in the notes, what term is subtracted "
        "from b^2 under the square root?",
        ("4ac",),
        category="equation",
    ),
    EvaluationCase(
        "What does the equation E = mc^2 relate in the notes?",
        ("energy", "mass"),
        category="equation",
    ),
    # Scanned/OCR-like noisy text: surrounding tokens are garbled, the
    # answer terms survive, as in a mediocre OCR pass.
    EvaluationCase(
        "According to the scanned notes, what order does a queue use?",
        ("queue", "first in first out"),
        category="ocr_noise",
    ),
    EvaluationCase(
        "What do the scanned notes say a tree is?",
        ("connected", "acyclic"),
        category="ocr_noise",
    ),
    # More Arabic answerable cases (Arabic fixture page).
    EvaluationCase(
        "مم تتكون الشجرة في المذكرة؟",
        ("متصل", "دورات"),
        category="arabic",
    ),
    EvaluationCase(
        "ما تعقيد خوارزمية الفرز بالدمج المذكور بالعربية؟",
        ("o(n log n)",),
        category="arabic",
    ),
    EvaluationCase(
        "ماذا يربط المسار في الرسم البياني؟",
        ("العقد",),
        category="arabic",
    ),
    # More near-topic unanswerable: close to fixture content, not in it.
    # (Nothing below may be added to the fixture PDF.)
    EvaluationCase(
        "What is the complexity of heap sort in the sample?",
        answerable=False,
        category="near_topic_unanswerable",
    ),
    EvaluationCase(
        "What does the sample say about Dijkstra's algorithm?",
        answerable=False,
        category="near_topic_unanswerable",
    ),
    EvaluationCase(
        "What is the derivative of x^3 in the notes?",
        answerable=False,
        category="near_topic_unanswerable",
    ),
    EvaluationCase(
        "How many edges does the tree example have?",
        answerable=False,
        category="near_topic_unanswerable",
    ),
    EvaluationCase(
        "What operations does the table list for a linked list?",
        answerable=False,
        category="near_topic_unanswerable",
    ),
    EvaluationCase(
        "ما تعقيد خوارزمية الفرز السريع؟",
        answerable=False,
        category="near_topic_unanswerable",
    ),
    EvaluationCase(
        "من هو أستاذ المادة؟",
        answerable=False,
        category="near_topic_unanswerable",
    ),
    EvaluationCase(
        "ما موعد الامتحان النهائي؟",
        answerable=False,
        category="near_topic_unanswerable",
    ),
)


def generate_sample_pdf(output_path: str | Path) -> Path:
    """Create a small mixed-language fixture with structured and image-only content.

    Refuses to overwrite an existing file: pointing fixture
    generation at a real PDF must never destroy it.  Choose a new,
    explicit output path instead.

    Known limitation: the Arabic sentence is inserted unshaped (no
    arabic-reshaper/python-bidi dependency), so extraction may return
    it reversed; Arabic cases exercise that repair path rather than a
    perfectly shaped Arabic PDF.
    """
    path = Path(output_path).expanduser().resolve()
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {path}. "
            "Choose a different --generate-fixture output path."
        )
    import pymupdf

    path.parent.mkdir(parents=True, exist_ok=True)
    font_path = _find_unicode_font()
    document = pymupdf.open()
    try:
        page_one = document.new_page(width=612, height=792)
        page_one.insert_font(fontname="studyfont", fontfile=str(font_path))
        _insert_header_footer(page_one, 1, "studyfont")
        page_one.insert_text((55, 105), "Graph Theory", fontname="studyfont", fontsize=18)
        page_one.insert_text(
            (55, 140),
            "A graph contains vertices and edges. A path connects vertices.",
            fontname="studyfont",
            fontsize=11,
        )
        page_one.insert_text(
            (55, 220),
            "Example: The graph has four vertices connected by edges.",
            fontname="studyfont",
            fontsize=11,
        )
        page_one.insert_text((55, 270), "Binary Search", fontname="studyfont", fontsize=15)
        page_one.insert_text(
            (55, 295),
            "Binary search has time complexity O(log n).",
            fontname="studyfont",
            fontsize=11,
        )
        page_one.insert_text(
            (55, 335),
            "for i in range(5):\n    print(i)",
            fontname="cour",
            fontsize=11,
            lineheight=1.2,
        )

        page_two = document.new_page(width=612, height=792)
        page_two.insert_font(fontname="studyfont", fontfile=str(font_path))
        _insert_header_footer(page_two, 2, "studyfont")
        page_two.insert_text((55, 105), "Complexity Table", fontname="studyfont", fontsize=18)
        _draw_table(page_two, "studyfont")
        page_two.insert_text(
            (55, 275),
            "Merge sort runs in O(n log n) time.",
            fontname="studyfont",
            fontsize=12,
        )
        page_two.insert_text(
            (55, 320),
            "The path connects vertices in the graph.",
            fontname="studyfont",
            fontsize=11,
        )

        arabic_page = document.new_page(width=612, height=792)
        arabic_page.insert_font(fontname="studyfont", fontfile=str(font_path))
        arabic_text = "يتكون الرسم البياني من رؤوس وحواف."
        arabic_page.insert_text(
            (55, 120),
            arabic_text,
            fontname="studyfont",
            fontsize=16,
        )
        arabic_page.insert_text(
            (55, 170),
            "تعقيد البحث الثنائي هو O(log n).",
            fontname="studyfont",
            fontsize=16,
        )
        arabic_page.insert_text(
            (55, 220),
            "الشجرة رسم بياني متصل بدون دورات.",
            fontname="studyfont",
            fontsize=16,
        )
        arabic_page.insert_text(
            (55, 270),
            "تعقيد خوارزمية الفرز بالدمج هو O(n log n).",
            fontname="studyfont",
            fontsize=16,
        )
        arabic_page.insert_text(
            (55, 320),
            "المسار يربط بين العقد في الرسم البياني.",
            fontname="studyfont",
            fontsize=16,
        )

        structures_page = document.new_page(width=612, height=792)
        structures_page.insert_font(fontname="studyfont", fontfile=str(font_path))
        _insert_header_footer(structures_page, 4, "studyfont")
        structures_page.insert_text(
            (55, 105), "Data Structures Table", fontname="studyfont", fontsize=18
        )
        _draw_rows_table(
            structures_page,
            "studyfont",
            (
                ("Structure", "Operations"),
                ("Stack", "push and pop"),
                ("Queue", "enqueue and dequeue"),
            ),
        )

        equations_page = document.new_page(width=612, height=792)
        equations_page.insert_font(fontname="studyfont", fontfile=str(font_path))
        _insert_header_footer(equations_page, 5, "studyfont")
        equations_page.insert_text(
            (55, 105), "Equations", fontname="studyfont", fontsize=18
        )
        equations_page.insert_text(
            (55, 150),
            "The derivative of x^2 is 2x.",
            fontname="studyfont",
            fontsize=12,
        )
        equations_page.insert_text(
            (55, 190),
            "The quadratic formula is x = (-b + sqrt(b^2 - 4ac)) / (2a).",
            fontname="studyfont",
            fontsize=12,
        )
        equations_page.insert_text(
            (55, 230),
            "The equation E = mc^2 relates energy and mass.",
            fontname="studyfont",
            fontsize=12,
        )

        # Scanned/OCR-like page: garbled surrounding tokens, answer terms
        # intact, mimicking a mediocre OCR pass over a scan.
        ocr_page = document.new_page(width=612, height=792)
        ocr_page.insert_font(fontname="studyfont", fontfile=str(font_path))
        _insert_header_footer(ocr_page, 6, "studyfont")
        ocr_page.insert_text(
            (55, 105), "Scanned Lecture Notes", fontname="studyfont", fontsize=18
        )
        ocr_page.insert_text(
            (55, 150),
            "Sc4nned lectur3 notes: a queue uses first in first out order.",
            fontname="studyfont",
            fontsize=12,
        )
        ocr_page.insert_text(
            (55, 190),
            "Fr0m the sc4n: a tree is a connected acyclic graph.",
            fontname="studyfont",
            fontsize=12,
        )

        image_page = document.new_page(width=612, height=792)
        image_page.insert_image(
            pymupdf.Rect(90, 120, 520, 560),
            stream=_build_image_page(),
        )
        document.save(path, garbage=4, deflate=True)
    finally:
        document.close()
    return path


def _build_image_page() -> bytes:
    from io import BytesIO

    from PIL import Image, ImageDraw

    image = Image.new("RGB", (860, 880), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 30, 830, 850), outline=(25, 75, 170), width=8)
    draw.line((150, 700, 430, 180, 710, 700), fill=(170, 35, 35), width=12)
    for center in ((150, 700), (430, 180), (710, 700)):
        x, y = center
        draw.ellipse((x - 34, y - 34, x + 34, y + 34), fill=(165, 195, 245), outline=(20, 50, 140), width=8)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _find_unicode_font() -> Path:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial Unicode.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(
        "A Unicode font was not found. Install DejaVu Sans, Noto Sans Arabic, "
        "or Arial and rerun sample generation."
    )


def _insert_header_footer(page: Any, page_number: int, fontname: str) -> None:
    page.insert_text(
        (55, 32),
        "CS101 | University Study Notes",
        fontname=fontname,
        fontsize=9,
    )
    page.insert_text(
        (535, 770),
        f"Slide {page_number}",
        fontname=fontname,
        fontsize=9,
    )


def _draw_table(page: Any, fontname: str) -> None:
    _draw_rows_table(
        page,
        fontname,
        (
            ("Algorithm", "Complexity"),
            ("Binary search", "O(log n)"),
            ("Merge sort", "O(n log n)"),
        ),
    )


def _draw_rows_table(
    page: Any, fontname: str, cells: tuple[tuple[str, str], ...]
) -> None:
    x_positions = (55, 280, 500)
    y_positions = tuple(140 + 40 * index for index in range(len(cells) + 1))
    for x in x_positions:
        page.draw_line((x, y_positions[0]), (x, y_positions[-1]), color=(0.2, 0.2, 0.2))
    for y in y_positions:
        page.draw_line((x_positions[0], y), (x_positions[-1], y), color=(0.2, 0.2, 0.2))
    for row_index, row in enumerate(cells):
        baseline = y_positions[row_index] + 25
        page.insert_text((70, baseline), row[0], fontname=fontname, fontsize=11)
        page.insert_text((300, baseline), row[1], fontname=fontname, fontsize=11)


# ---------------------------------------------------------------------------
# Scoring (score the answer, honest denominators, fail loudly)
# ---------------------------------------------------------------------------

_REFUSAL_PHRASES = (
    "not found in",
    "not mentioned in",
    "not provided in",
    "cannot answer",
    "can't answer",
    "can not answer",
    "unable to answer",
    "insufficient evidence",
    "not enough evidence",
    "not enough information",
    "no information",
    "غير موجود",
    "لا توجد معلومات",
    "لا أستطيع الإجابة",
    "لا يمكنني الإجابة",
    "لا أعرف",
)


@dataclass(frozen=True)
class CaseResult:
    question: str
    answerable: bool
    retrieval_hit: bool = False
    answer_correct: bool = False
    citation_valid: bool = False
    # Abstention counts both retrieval-level abstention and LLM-level
    # refusals (unsupported answers / refusal wording).
    abstained: bool = False
    error: str | None = None
    language: str = "en"
    category: str = "general"
    # 1-based rank of the first retrieved chunk containing all expected
    # terms; None when no single chunk does (or the case is unanswerable).
    # Recall@k / MRR are computed from this rank only.
    first_relevant_rank: int | None = None


@dataclass(frozen=True)
class EvalReport:
    cases: tuple[CaseResult, ...]
    metrics: dict[str, float]
    exit_code: int


@dataclass(frozen=True)
class EvalThresholds:
    min_retrieval_hit_rate: float = 0.7
    min_answer_accuracy: float = 0.6
    min_citation_validity: float = 0.7
    min_abstention_rate: float = 0.8


def _normalize_match_term(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def _contains_all_terms(text: str, expected_terms: tuple[str, ...]) -> bool:
    normalized = _normalize_match_term(text)
    return bool(expected_terms) and all(
        _normalize_match_term(term) in normalized for term in expected_terms
    )


def _first_relevant_rank(
    chunks: Sequence[Any], expected_terms: tuple[str, ...]
) -> int | None:
    """1-based rank of the first chunk containing all expected terms.

    Stricter than retrieval_hit (which joins chunks): terms split across
    chunks give a hit but no relevant rank, so Recall@k/MRR stay honest
    about single-chunk relevance.
    """
    for rank, chunk in enumerate(chunks, start=1):
        if _contains_all_terms(str(getattr(chunk, "text", "")), expected_terms):
            return rank
    return None


def is_llm_refusal(answer: Any) -> bool:
    """True when the LLM level refused, even if retrieval did not abstain."""
    if getattr(answer, "unsupported", False):
        return True
    text = _normalize_match_term(str(getattr(answer, "answer", "") or ""))
    return any(phrase in text for phrase in _REFUSAL_PHRASES)


RECALL_KS = (1, 3, 5)


def _ranking_metrics(answerable: Sequence[CaseResult]) -> dict[str, float]:
    """Recall@k and MRR over answerable cases, from first_relevant_rank.

    A case with no relevant chunk (rank None) contributes 0 to every
    recall and to MRR; it is never dropped from the denominator.
    """
    metrics: dict[str, float] = {}
    total = len(answerable)
    for k in RECALL_KS:
        hits = sum(
            1
            for case in answerable
            if case.first_relevant_rank is not None
            and case.first_relevant_rank <= k
        )
        metrics[f"recall_at_{k}"] = hits / total if total else 0.0
    metrics["mrr"] = (
        sum(
            1.0 / case.first_relevant_rank
            for case in answerable
            if case.first_relevant_rank
        )
        / total
        if total
        else 0.0
    )
    return metrics


def compute_metrics(cases: Sequence[CaseResult]) -> dict[str, float]:
    """Rates with honest denominators.

    Citation validity is over *all* answerable cases: an abstained or
    errored answerable case counts as an invalid citation, not as an
    excluded attempt.  Answer accuracy likewise counts abstentions,
    refusals and errors on answerable cases as incorrect.

    Additive ranking metrics (recall_at_1/3/5, mrr) and per-language
    splits ("ar_..."/"en_..." keys) are reported alongside; thresholds
    and exit codes still use only the original four rates.
    """
    answerable = [case for case in cases if case.answerable]
    unanswerable = [case for case in cases if not case.answerable]

    def rate(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    metrics = {
        "retrieval_hit_rate": rate(
            sum(case.retrieval_hit for case in answerable), len(answerable)
        ),
        "answer_accuracy": rate(
            sum(case.answer_correct for case in answerable), len(answerable)
        ),
        "citation_validity": rate(
            sum(case.citation_valid for case in answerable), len(answerable)
        ),
        "abstention_rate": rate(
            sum(case.abstained for case in unanswerable), len(unanswerable)
        ),
        "answerable_cases": float(len(answerable)),
        "unanswerable_cases": float(len(unanswerable)),
    }
    metrics.update(_ranking_metrics(answerable))
    for language in sorted({case.language for case in cases}):
        lang_answerable = [
            case for case in answerable if case.language == language
        ]
        lang_unanswerable = [
            case for case in unanswerable if case.language == language
        ]
        prefix = f"{language}_"
        metrics[prefix + "answerable_cases"] = float(len(lang_answerable))
        metrics[prefix + "unanswerable_cases"] = float(len(lang_unanswerable))
        metrics[prefix + "retrieval_hit_rate"] = rate(
            sum(case.retrieval_hit for case in lang_answerable),
            len(lang_answerable),
        )
        metrics[prefix + "answer_accuracy"] = rate(
            sum(case.answer_correct for case in lang_answerable),
            len(lang_answerable),
        )
        metrics[prefix + "abstention_rate"] = rate(
            sum(case.abstained for case in lang_unanswerable),
            len(lang_unanswerable),
        )
        for key, value in _ranking_metrics(lang_answerable).items():
            metrics[prefix + key] = value
    return metrics


def exit_code_for_metrics(
    metrics: dict[str, float], thresholds: EvalThresholds
) -> int:
    checks = (
        (metrics["retrieval_hit_rate"], thresholds.min_retrieval_hit_rate),
        (metrics["answer_accuracy"], thresholds.min_answer_accuracy),
        (metrics["citation_validity"], thresholds.min_citation_validity),
        (metrics["abstention_rate"], thresholds.min_abstention_rate),
    )
    return 0 if all(value >= minimum for value, minimum in checks) else 1


_SCORE_TYPE_LABELS = {
    "combined_dense_bm25_score": "combined dense+BM25",
    "reranker_sigmoid_score": "reranker sigmoid",
}


def run_evaluation(
    pdf_path: str | Path,
    *,
    enable_ocr: bool = False,
    settings: Any | None = None,
    cases: Sequence[EvaluationCase] = EVALUATION_CASES,
    thresholds: EvalThresholds = EvalThresholds(),
    ingest_fn: Callable[..., Any] | None = None,
    retrieve_fn: Callable[..., Any] | None = None,
    answer_fn: Callable[..., Any] | None = None,
    collection: Any | None = None,
    embedding_model: Any | None = None,
    adapter: Any | None = None,
) -> EvalReport:
    """Evaluate an existing PDF.  Never writes to ``pdf_path``.

    Dependencies are injectable so unit tests can run the full scoring
    path with mocks and light dependencies (no torch / Chroma / Ollama).
    Exit codes: 0 = thresholds met, 1 = below threshold, 2 = setup error.
    """
    config = settings if settings is not None else get_settings()
    resolved_pdf_path = Path(pdf_path).expanduser().resolve()
    if not resolved_pdf_path.is_file():
        print(f"Evaluation PDF does not exist: {resolved_pdf_path}")
        return EvalReport((), compute_metrics(()), 2)

    collection_suffix = hashlib.sha256(
        str(resolved_pdf_path).encode("utf-8")
    ).hexdigest()[:12]
    eval_collection = f"academic_rag_eval_{collection_suffix}"
    eval_chroma_dir = Path(config.data_dir) / "eval_chroma"

    ingest = ingest_fn if ingest_fn is not None else ingest_pdf
    try:
        summary = ingest(
            resolved_pdf_path,
            enable_ocr=enable_ocr,
            settings=config,
            collection_name=eval_collection,
            chroma_dir=eval_chroma_dir,
        )
    except (IngestionError, OSError, RuntimeError, ValueError) as exc:
        logger.exception("Evaluation ingestion failed")
        print(f"Evaluation setup failed: {exc}")
        return EvalReport((), compute_metrics(()), 2)
    _print_ingestion_summary(summary)
    if summary.status in {"error", "indexed_empty"}:
        logger.error("PDF could not be indexed: %s", summary.message)
        print(f"Evaluation setup failed: {summary.message}")
        return EvalReport((), compute_metrics(()), 2)

    retrieve_impl = retrieve_fn if retrieve_fn is not None else retrieve
    answer_impl = answer_fn if answer_fn is not None else generate_answer
    try:
        active_collection = (
            collection
            if collection is not None
            else open_collection(
                config,
                collection_name=eval_collection,
                chroma_dir=eval_chroma_dir,
            )
        )
        active_embedding = (
            embedding_model
            if embedding_model is not None
            else load_embedding_model(
                config.embedding_model,
                config.embedding_device,
                config.chunk_max_tokens,
            )
        )
        active_adapter = adapter if adapter is not None else _build_adapter(config)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.exception("Could not load evaluation models")
        print(f"Evaluation setup failed: {exc}")
        return EvalReport((), compute_metrics(()), 2)

    results: list[CaseResult] = []
    for number, case in enumerate(cases, start=1):
        try:
            result = retrieve_impl(
                case.question,
                settings=config,
                embedding_model=active_embedding,
                collection=active_collection,
                reranker_enabled=config.reranker_enabled,
            )
        except (RetrievalError, OSError, RuntimeError, ValueError) as exc:
            logger.exception("Retrieval failed for case %d", number)
            print(f"{number:02d}. Retrieval error: {exc}")
            results.append(
                CaseResult(
                    case.question,
                    case.answerable,
                    error=str(exc),
                    language=case.resolved_language,
                    category=case.category,
                )
            )
            continue

        cosine = getattr(result, "dense_best_cosine_similarity", None)
        cosine_label = (
            f"{cosine:.3f}"
            if isinstance(cosine, (int, float)) and math.isfinite(cosine)
            else "n/a"
        )
        gate = getattr(result, "best_relevance_score", None)
        gate_label = f"{gate:.3f}" if isinstance(gate, (int, float)) else "n/a"
        score_type = str(getattr(result, "score_type", "score"))
        score_label = _SCORE_TYPE_LABELS.get(score_type, score_type)
        print(
            f"{number:02d}. cosine={cosine_label} "
            f"{score_label}={gate_label} "
            f"abstained={result.abstained} | {case.question}"
        )

        chunks = tuple(getattr(result, "chunks", ()) or ())
        retrieval_hit = bool(chunks) and _contains_all_terms(
            " ".join(chunk.text for chunk in chunks), case.expected_terms
        ) if case.answerable else False
        first_relevant_rank = (
            _first_relevant_rank(chunks, case.expected_terms)
            if case.answerable
            else None
        )

        if result.abstained or not chunks:
            # Answerable + abstained = wrong answer and invalid citation
            # (kept in both denominators).  Unanswerable + abstained is a
            # correct abstention.
            results.append(
                CaseResult(
                    case.question,
                    case.answerable,
                    retrieval_hit=retrieval_hit,
                    abstained=True,
                    language=case.resolved_language,
                    category=case.category,
                    first_relevant_rank=first_relevant_rank,
                )
            )
            continue

        try:
            answer = answer_impl(case.question, chunks, adapter=active_adapter)
        except (LLMError, OSError, RuntimeError, ValueError) as exc:
            print(f"    Generation error: {exc}")
            results.append(
                CaseResult(
                    case.question,
                    case.answerable,
                    retrieval_hit=retrieval_hit,
                    error=str(exc),
                    language=case.resolved_language,
                    category=case.category,
                    first_relevant_rank=first_relevant_rank,
                )
            )
            continue

        refused = is_llm_refusal(answer)
        answer_correct = (
            case.answerable
            and not refused
            and _contains_all_terms(
                str(getattr(answer, "answer", "") or ""), case.expected_terms
            )
        )
        citation_valid = (
            case.answerable
            and not refused
            and bool(getattr(answer, "valid_chunk_ids", ()))
            and not getattr(answer, "invalid_chunk_ids", ())
        )
        print(
            f"    retrieval_hit={retrieval_hit} answer_correct={answer_correct} "
            f"citation_valid={citation_valid} refused={refused} "
            f"cited={list(getattr(answer, 'cited_chunk_ids', ()))}"
        )
        results.append(
            CaseResult(
                case.question,
                case.answerable,
                retrieval_hit=retrieval_hit,
                answer_correct=answer_correct,
                citation_valid=citation_valid,
                abstained=refused,
                language=case.resolved_language,
                category=case.category,
                first_relevant_rank=first_relevant_rank,
            )
        )

    metrics = compute_metrics(results)
    _print_metrics(metrics, thresholds)
    return EvalReport(
        tuple(results), metrics, exit_code_for_metrics(metrics, thresholds)
    )


def _build_adapter(config: Any) -> Any:
    try:
        from llm import build_llm_adapter

        return build_llm_adapter(config)
    except ImportError:
        return OllamaAdapter(settings=config)


def _print_metrics(metrics: dict[str, float], thresholds: EvalThresholds) -> None:
    answerable = int(metrics["answerable_cases"])
    unanswerable = int(metrics["unanswerable_cases"])
    print("\nEvaluation summary")
    print(
        f"Retrieval hit rate: {metrics['retrieval_hit_rate']:.1%} "
        f"of {answerable} answerable (min {thresholds.min_retrieval_hit_rate:.0%})"
    )
    print(
        f"Answer accuracy: {metrics['answer_accuracy']:.1%} "
        f"of {answerable} answerable (min {thresholds.min_answer_accuracy:.0%})"
    )
    print(
        f"Citation validity: {metrics['citation_validity']:.1%} "
        f"of {answerable} answerable, abstentions included "
        f"(min {thresholds.min_citation_validity:.0%})"
    )
    print(
        f"Correct-abstention rate: {metrics['abstention_rate']:.1%} "
        f"of {unanswerable} unanswerable (min {thresholds.min_abstention_rate:.0%})"
    )
    # Additive ranking + per-language reporting (not threshold-gated).
    if "mrr" in metrics:
        recalls = " ".join(
            f"Recall@{k}={metrics[f'recall_at_{k}']:.1%}" for k in RECALL_KS
        )
        print(f"Ranking (answerable): {recalls} MRR={metrics['mrr']:.3f}")
    for language in ("ar", "en"):
        prefix = f"{language}_"
        if prefix + "answerable_cases" not in metrics:
            continue
        print(
            f"[{language}] answerable={int(metrics[prefix + 'answerable_cases'])} "
            f"unanswerable={int(metrics[prefix + 'unanswerable_cases'])} "
            f"retrieval_hit={metrics[prefix + 'retrieval_hit_rate']:.1%} "
            f"answer_accuracy={metrics[prefix + 'answer_accuracy']:.1%} "
            f"Recall@5={metrics[prefix + 'recall_at_5']:.1%} "
            f"MRR={metrics[prefix + 'mrr']:.3f} "
            f"abstention={metrics[prefix + 'abstention_rate']:.1%}"
        )


def evaluate(pdf_path: str | Path, *, enable_ocr: bool = False) -> int:
    """Backward-compatible wrapper returning only the exit code."""
    return run_evaluation(pdf_path, enable_ocr=enable_ocr).exit_code


def _print_ingestion_summary(summary: FileIngestionSummary) -> None:
    print(
        f"Ingestion: {summary.source_file} status={summary.status} "
        f"pages={summary.page_count} indexed={summary.pages_indexed} "
        f"skipped={summary.pages_skipped} OCR={summary.pages_ocr} "
        f"flagged={summary.pages_flagged} chunks={summary.chunks_indexed}"
        + (" partial" if getattr(summary, "partial", False) else "")
    )
    if summary.flags:
        for page_number, flags in sorted(summary.flags.items()):
            print(f"  page {page_number}: {', '.join(flags)}")


def _rate_argument(value: str) -> float:
    try:
        rate = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from exc
    if not 0.0 <= rate <= 1.0:
        raise argparse.ArgumentTypeError("rate must be between 0 and 1")
    return rate


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Academic RAG against an existing PDF.  The --pdf "
            "input is never overwritten; fixture generation writes only "
            "to the explicit --generate-fixture path."
        )
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help=(
            "Existing PDF to evaluate (used as-is, never regenerated or "
            "overwritten).  Default: the generated fixture under the data "
            "directory, created only if it does not already exist."
        ),
    )
    parser.add_argument(
        "--generate-fixture",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Generate the sample fixture PDF at this explicit output path "
            "(refuses to overwrite an existing file) and evaluate it, "
            "unless --generate-only is given."
        ),
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Generate the fixture (requires --generate-fixture) and exit.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write a JSON metrics report to this separate path.",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable Tesseract OCR while indexing the image-only test page.",
    )
    parser.add_argument("--min-retrieval-hit-rate", type=_rate_argument, default=0.7)
    parser.add_argument("--min-answer-accuracy", type=_rate_argument, default=0.6)
    parser.add_argument("--min-citation-validity", type=_rate_argument, default=0.7)
    parser.add_argument("--min-abstention-rate", type=_rate_argument, default=0.8)
    args = parser.parse_args(argv)

    try:
        config = get_settings()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2

    if args.generate_only and args.generate_fixture is None:
        parser.error("--generate-only requires --generate-fixture PATH")

    pdf_path: Path
    if args.generate_fixture is not None:
        fixture_path = args.generate_fixture.expanduser().resolve()
        if args.pdf is not None and fixture_path == args.pdf.expanduser().resolve():
            print("Refusing to generate a fixture over the --pdf input path.")
            return 2
        try:
            pdf_path = generate_sample_pdf(fixture_path)
        except FileExistsError as exc:
            print(str(exc))
            return 2
        except (OSError, RuntimeError, ValueError) as exc:
            logger.exception("Could not generate the sample PDF")
            print(f"Could not generate sample PDF: {exc}")
            return 2
        print(f"Generated sample PDF: {pdf_path}")
        if args.generate_only:
            return 0
    elif args.pdf is not None:
        pdf_path = args.pdf.expanduser().resolve()
        if not pdf_path.is_file():
            print(
                f"Evaluation PDF does not exist: {pdf_path}.  "
                "Use --generate-fixture PATH to create the sample fixture."
            )
            return 2
    else:
        pdf_path = (Path(config.data_dir) / "eval_sample.pdf").resolve()
        if not pdf_path.is_file():
            try:
                pdf_path = generate_sample_pdf(pdf_path)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.exception("Could not generate the sample PDF")
                print(f"Could not generate sample PDF: {exc}")
                return 2
            print(f"Generated sample PDF: {pdf_path}")

    if args.output is not None:
        output_path = args.output.expanduser().resolve()
        if output_path == pdf_path:
            print("Refusing to write the report over the evaluation PDF.")
            return 2
    else:
        output_path = None

    thresholds = EvalThresholds(
        min_retrieval_hit_rate=args.min_retrieval_hit_rate,
        min_answer_accuracy=args.min_answer_accuracy,
        min_citation_validity=args.min_citation_validity,
        min_abstention_rate=args.min_abstention_rate,
    )
    report = run_evaluation(
        pdf_path,
        enable_ocr=args.ocr,
        settings=config,
        thresholds=thresholds,
    )
    if output_path is not None:
        payload = {
            "pdf": str(pdf_path),
            "metrics": report.metrics,
            "exit_code": report.exit_code,
            "cases": [asdict(case) for case in report.cases],
        }
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError as exc:
            print(f"Could not write report to {output_path}: {exc}")
            return 2
        print(f"Wrote report: {output_path}")
    if report.exit_code == 1:
        print("Evaluation FAILED: one or more metrics below threshold.")
    return report.exit_code


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    raise SystemExit(main())
