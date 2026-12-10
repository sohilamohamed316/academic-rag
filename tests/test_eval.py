from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import eval as eval_module
from eval import (
    CaseResult,
    EvalThresholds,
    EvaluationCase,
    compute_metrics,
    exit_code_for_metrics,
    generate_sample_pdf,
    is_llm_refusal,
    main,
    run_evaluation,
)


def test_generate_sample_pdf_refuses_to_overwrite(tmp_path: Path) -> None:
    real_pdf = tmp_path / "my-lecture.pdf"
    original = b"%PDF-1.4 precious original bytes"
    real_pdf.write_bytes(original)

    with pytest.raises(FileExistsError):
        generate_sample_pdf(real_pdf)
    assert real_pdf.read_bytes() == original


def test_main_never_overwrites_the_pdf_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_pdf = tmp_path / "input.pdf"
    original = b"%PDF-1.4 do not touch"
    real_pdf.write_bytes(original)

    # Pointing fixture generation at the input path is refused outright.
    assert (
        main(["--pdf", str(real_pdf), "--generate-fixture", str(real_pdf)])
        == 2
    )
    assert real_pdf.read_bytes() == original

    # A missing --pdf is an error, not a silent generation over that path.
    missing = tmp_path / "missing.pdf"
    assert main(["--pdf", str(missing)]) == 2
    assert not missing.exists()

    # The report output may not replace the input either.
    monkeypatch.setattr(
        eval_module,
        "run_evaluation",
        lambda *args, **kwargs: pytest.fail("must refuse before evaluating"),
    )
    assert main(["--pdf", str(real_pdf), "--output", str(real_pdf)]) == 2
    assert real_pdf.read_bytes() == original


def test_metrics_keep_abstained_answerable_cases_in_denominators() -> None:
    cases = [
        CaseResult("q1", True, retrieval_hit=True, answer_correct=True,
                   citation_valid=True),
        # Answerable but abstained: wrong answer + invalid citation, and it
        # stays in both denominators.
        CaseResult("q2", True, retrieval_hit=False, abstained=True),
        CaseResult("q3", False, abstained=True),
        CaseResult("q4", False, abstained=False),
    ]
    metrics = compute_metrics(cases)
    assert metrics["retrieval_hit_rate"] == 0.5
    assert metrics["answer_accuracy"] == 0.5
    assert metrics["citation_validity"] == 0.5
    assert metrics["abstention_rate"] == 0.5
    assert exit_code_for_metrics(metrics, EvalThresholds()) == 1
    assert (
        exit_code_for_metrics(
            metrics,
            EvalThresholds(
                min_retrieval_hit_rate=0.5,
                min_answer_accuracy=0.5,
                min_citation_validity=0.5,
                min_abstention_rate=0.5,
            ),
        )
        == 0
    )


def test_llm_refusal_detection() -> None:
    assert is_llm_refusal(SimpleNamespace(answer="...", unsupported=True))
    assert is_llm_refusal(
        SimpleNamespace(
            answer="This is not found in the materials.", unsupported=False
        )
    )
    assert is_llm_refusal(
        SimpleNamespace(answer="لا توجد معلومات عن ذلك.", unsupported=False)
    )
    assert not is_llm_refusal(
        SimpleNamespace(answer="A graph contains vertices.", unsupported=False)
    )


def _fake_settings(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        data_dir=tmp_path,
        embedding_model="fake",
        embedding_device="cpu",
        reranker_enabled=False,
    )


def _chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(text=text, metadata={})


def test_run_evaluation_scores_answers_and_exits_nonzero_below_threshold(
    tmp_path: Path,
) -> None:
    pdf = tmp_path / "input.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    cases = (
        EvaluationCase("What does a graph contain?", ("vertices", "edges")),
        EvaluationCase("Unanswerable?", answerable=False),
        EvaluationCase("Also unanswerable?", answerable=False),
    )

    def fake_ingest(path: Path, **kwargs: Any) -> SimpleNamespace:
        # Per-session style kwargs are used; the input is never written.
        assert kwargs["collection_name"].startswith("academic_rag_eval_")
        return SimpleNamespace(
            source_file=path.name, status="indexed", message="",
            page_count=1, pages_indexed=1, pages_skipped=0, pages_ocr=0,
            pages_flagged=0, chunks_indexed=1, flags={}, partial=False,
        )

    def fake_retrieve(question: str, **kwargs: Any) -> SimpleNamespace:
        if question.startswith("What"):
            return SimpleNamespace(
                chunks=(_chunk("A graph contains vertices and edges."),),
                abstained=False,
                dense_best_cosine_similarity=0.9,
                best_relevance_score=0.9,
                score_type="combined_dense_bm25_score",
            )
        if question.startswith("Also"):
            # Retrieval does not abstain; the LLM refusal must still count.
            return SimpleNamespace(
                chunks=(_chunk("Unrelated text."),),
                abstained=False,
                dense_best_cosine_similarity=0.4,
                best_relevance_score=0.4,
                score_type="reranker_sigmoid_score",
            )
        return SimpleNamespace(
            chunks=(),
            abstained=True,
            dense_best_cosine_similarity=0.1,
            best_relevance_score=0.1,
            score_type="combined_dense_bm25_score",
        )

    def fake_answer(question: str, chunks: Any, *, adapter: Any) -> SimpleNamespace:
        if question.startswith("What"):
            # Terms are in the chunks but NOT in the answer: answer
            # correctness must fail even though retrieval hit.
            return SimpleNamespace(
                answer="It contains some things.",
                cited_chunk_ids=("C1",),
                valid_chunk_ids=("C1",),
                invalid_chunk_ids=(),
                unsupported=False,
            )
        return SimpleNamespace(
            answer="That is not found in the materials.",
            cited_chunk_ids=(),
            valid_chunk_ids=(),
            invalid_chunk_ids=(),
            unsupported=True,
        )

    report = run_evaluation(
        pdf,
        settings=_fake_settings(tmp_path),
        cases=cases,
        ingest_fn=fake_ingest,
        retrieve_fn=fake_retrieve,
        answer_fn=fake_answer,
        collection=object(),
        embedding_model=object(),
        adapter=object(),
    )

    assert report.metrics["retrieval_hit_rate"] == 1.0
    assert report.metrics["answer_accuracy"] == 0.0  # scored on the answer
    assert report.metrics["citation_validity"] == 1.0
    # Both unanswerable cases abstained (one retrieval, one LLM refusal).
    assert report.metrics["abstention_rate"] == 1.0
    assert report.exit_code == 1  # below the answer-accuracy threshold
    assert pdf.read_bytes() == b"%PDF-1.4 fake"


def test_run_evaluation_missing_pdf_is_setup_error(tmp_path: Path) -> None:
    report = run_evaluation(
        tmp_path / "nope.pdf", settings=_fake_settings(tmp_path)
    )
    assert report.exit_code == 2
