from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

import retriever
from config import get_settings
from retriever import (
    RetrievalError,
    RetrievalResult,
    retrieve,
    rewrite_followup_query,
    tokenize_for_bm25,
)


class FakeEmbeddingModel:
    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeCollection:
    def __init__(self) -> None:
        self.records = [
            {
                "id": "allowed-chunk",
                "document": "Graph vertices connect through edges.",
                "metadata": {
                    "source_file": "graphs.pdf",
                    "source_path": "graphs.pdf",
                    "page_start": 1,
                    "page_end": 1,
                    "content_type": "text",
                },
            },
            {
                "id": "foreign-chunk",
                "document": "Private unrelated material.",
                "metadata": {
                    "source_file": "private.pdf",
                    "source_path": "private.pdf",
                    "page_start": 1,
                    "page_end": 1,
                    "content_type": "text",
                },
            },
        ]
        self.get_filter: dict[str, str] | None = None
        self.query_filter: dict[str, str] | None = None

    def get(
        self,
        *,
        where: dict[str, str] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, list[Any]]:
        self.get_filter = where
        records = [
            record
            for record in self.records
            if where is None
            or all(record["metadata"].get(key) == value for key, value in where.items())
        ]
        return {
            "ids": [record["id"] for record in records],
            "documents": [record["document"] for record in records],
            "metadatas": [record["metadata"] for record in records],
        }

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, str] | None,
        include: list[str],
    ) -> dict[str, list[list[Any]]]:
        self.query_filter = where
        allowed_record = next(
            record
            for record in self.records
            if record["metadata"]["source_path"] == "graphs.pdf"
        )
        foreign_record = next(
            record
            for record in self.records
            if record["metadata"]["source_path"] == "private.pdf"
        )
        return {
            "ids": [[foreign_record["id"], allowed_record["id"]]],
            "documents": [
                [foreign_record["document"], allowed_record["document"]]
            ],
            "metadatas": [
                [
                    foreign_record["metadata"],
                    allowed_record["metadata"],
                ]
            ],
            "distances": [[0.01, 0.2]],
        }


def test_file_filter_is_applied_and_foreign_dense_results_are_discarded() -> None:
    collection = FakeCollection()
    result = retrieve(
        "quantum entanglement basics",
        settings=replace(get_settings(), abstention_threshold=0.81),
        source_path="graphs.pdf",
        threshold=0.81,
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
    )

    assert collection.get_filter == {"source_path": "graphs.pdf"}
    assert collection.query_filter == {"source_path": "graphs.pdf"}
    assert isinstance(result, RetrievalResult)
    assert result.abstained
    assert result.dense_best_cosine_similarity == pytest.approx(0.8)
    assert result.chunks == ()


def test_threshold_boundary_is_inclusive_and_bm25_index_is_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collection = FakeCollection()
    collection.records[0]["id"] = "cache-test-allowed"
    tokenizer_calls = 0
    original_tokenizer = retriever.tokenize_for_bm25

    def count_tokenizer_calls(text: str) -> list[str]:
        nonlocal tokenizer_calls
        tokenizer_calls += 1
        return original_tokenizer(text)

    monkeypatch.setattr(retriever, "tokenize_for_bm25", count_tokenizer_calls)
    settings = replace(get_settings(), abstention_threshold=0.8)
    first = retrieve(
        "graph edges",
        settings=settings,
        source_path="graphs.pdf",
        threshold=0.8,
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
    )
    second = retrieve(
        "graph vertices",
        settings=settings,
        source_path="graphs.pdf",
        threshold=0.8,
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
    )

    assert not first.abstained
    assert not second.abstained
    assert [chunk.chunk_id for chunk in first.chunks] == ["cache-test-allowed"]
    assert first.chunks[0].text == "Graph vertices connect through edges."
    assert tokenizer_calls == 3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"source_path": ""}, "source_path cannot be empty"),
        ({"source_file": "x.pdf", "source_path": "x.pdf"}, "either source_file or source_path"),
        ({"top_k": True}, "top_k must be greater than zero"),
        ({"threshold": float("nan")}, "threshold must be between 0 and 1"),
    ],
)
def test_retrieve_rejects_invalid_filter_and_threshold_inputs(
    kwargs: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        retrieve("valid query", **kwargs)


def test_followup_query_includes_recent_context_without_replacing_question() -> None:
    history = [
        {"question": "What is a graph?", "answer": "A graph contains vertices and edges."},
        {"question": "Explain vertices.", "answer": "Vertices are the nodes of a graph."},
    ]

    rewritten = rewrite_followup_query("And the second one?", history)

    assert rewritten.startswith("And the second one?")
    assert "vertices and edges" in rewritten
    assert "Vertices are the nodes" in rewritten


def test_standalone_question_is_not_rewritten() -> None:
    history = [{"question": "Graph theory", "answer": "Vertices and edges."}]

    assert rewrite_followup_query("Define binary search algorithm", history) == (
        "Define binary search algorithm"
    )


# ---------------------------------------------------------------------------
# Audit #6/#13/#15/#21/#22 regression tests
# ---------------------------------------------------------------------------


class FlexibleCollection:
    """Collection whose dense results/distances/space are test-controlled."""

    def __init__(self, records, distances, metadata=None):
        # records: list of (id, document); distances: {id: distance}
        self.records = records
        self.distances = distances
        self.metadata = metadata

    def get(self, *, where=None, include=None):
        return {
            "ids": [record_id for record_id, _ in self.records],
            "documents": [document for _, document in self.records],
            "metadatas": [{"source_file": "x.pdf"} for _ in self.records],
        }

    def query(self, *, query_embeddings, n_results, where, include):
        ids = [record_id for record_id in self.distances]
        documents = dict(self.records)
        return {
            "ids": [ids],
            "documents": [[documents[record_id] for record_id in ids]],
            "metadatas": [[{"source_file": "x.pdf"} for _ in ids]],
            "distances": [[self.distances[record_id] for record_id in ids]],
        }


def _settings(**overrides):
    return replace(get_settings(), **overrides)


def test_exact_lexical_match_does_not_abstain_with_low_dense_similarity():
    collection = FlexibleCollection(
        [
            ("zebra", "The Zebraquark flux capacitor stores temporal energy."),
            ("other", "Cooking rice requires water and patience."),
        ],
        {"zebra": 0.9, "other": 0.95},  # dense similarities 0.1 / 0.05
    )
    result = retrieve(
        "Zebraquark flux capacitor",
        settings=_settings(abstention_threshold=0.35),
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
    )
    assert not result.abstained
    assert result.chunks[0].chunk_id == "zebra"
    assert result.dense_best_cosine_similarity == pytest.approx(0.1)
    assert result.score_type == "combined_dense_bm25_score"


def test_irrelevant_bm25_only_chunk_is_filtered_by_per_chunk_floor():
    collection = FlexibleCollection(
        [
            ("relevant", "Graph vertices edges paths cycles trees explained."),
            ("junk", "Graph paper is useful for cooking measurements and recipes."),
            ("filler1", "Photosynthesis converts sunlight into chemical energy."),
            ("filler2", "The French revolution reshaped European politics."),
        ],
        {"relevant": 0.2},  # junk is BM25-only (dense similarity marker -1)
    )
    result = retrieve(
        "graph vertices edges paths cycles trees",
        settings=_settings(abstention_threshold=0.35),
        top_k=6,
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
    )
    assert not result.abstained
    assert [chunk.chunk_id for chunk in result.chunks] == ["relevant"]


def test_reranker_score_uses_its_own_threshold_not_dense_threshold():
    collection = FlexibleCollection(
        [("chunk", "Graph vertices connect through edges.")],
        {"chunk": 0.8},  # dense similarity 0.2, no lexical match below
    )

    class FakeReranker:
        def __init__(self, logit):
            self.logit = logit

        def predict(self, pairs, show_progress_bar=False):
            return [self.logit] * len(pairs)

    # Sigmoid ~0.40: above the dense threshold 0.35 (old bug: answered) but
    # below the reranker threshold 0.5, so it must abstain.
    result = retrieve(
        "quantum entanglement",
        settings=_settings(abstention_threshold=0.35),
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
        reranker_enabled=True,
        reranker=FakeReranker(-0.405),
    )
    assert result.abstained
    assert result.score_type == "reranker_sigmoid_score"

    # Sigmoid ~0.45 passes a reranker threshold of 0.4 even though dense
    # similarity (0.2) is below the dense threshold.
    result = retrieve(
        "quantum entanglement",
        settings=_settings(abstention_threshold=0.35),
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
        reranker_enabled=True,
        reranker_threshold=0.4,
        reranker=FakeReranker(-0.2),
    )
    assert not result.abstained


def test_bm25_cache_invalidates_when_text_changes_under_same_ids():
    collection = FlexibleCollection(
        [("chunk", "Cooking rice requires water.")],
        {"chunk": 0.9},
    )
    first = retrieve(
        "zebraquark flux",
        settings=_settings(abstention_threshold=0.35),
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
    )
    assert first.abstained
    collection.records = [("chunk", "Zebraquark flux capacitor details.")]
    second = retrieve(
        "zebraquark flux",
        settings=_settings(abstention_threshold=0.35),
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
    )
    assert not second.abstained
    assert "Zebraquark" in second.chunks[0].text


def test_l2_collection_space_converts_distance_to_cosine():
    collection = FlexibleCollection(
        [("chunk", "Graph vertices connect through edges.")],
        {"chunk": 0.4},  # squared L2 0.4 -> cosine 0.8 for unit vectors
        metadata={"hnsw:space": "l2"},
    )
    result = retrieve(
        "quantum entanglement",
        settings=_settings(abstention_threshold=0.81),
        threshold=0.81,
        embedding_model=FakeEmbeddingModel(),
        collection=collection,
    )
    assert result.dense_best_cosine_similarity == pytest.approx(0.8)
    assert result.abstained


def test_unknown_collection_space_fails_clearly():
    collection = FlexibleCollection(
        [("chunk", "Graph vertices.")],
        {"chunk": 0.4},
        metadata={"hnsw:space": "manhattan"},
    )
    with pytest.raises(RetrievalError, match="hnsw:space"):
        retrieve(
            "graph",
            settings=_settings(),
            embedding_model=FakeEmbeddingModel(),
            collection=collection,
        )


@pytest.mark.parametrize(
    "question",
    [
        "Why does gradient descent converge?",
        "Explain binary search with an example",
        "What is more efficient, quicksort or mergesort?",
        "ما هو التكامل؟",
        "اشرح خوارزمية البحث الثنائي مع مثال",
    ],
)
def test_standalone_questions_are_not_polluted_with_history(question):
    history = [{"question": "Graph theory", "answer": "Vertices and edges."}]
    assert rewrite_followup_query(question, history) == question


@pytest.mark.parametrize(
    "question",
    ["Give an example", "Explain more", "اشرح ده", "طيب والمثال؟", "And the second one?"],
)
def test_true_followups_still_get_context(question):
    history = [{"question": "Graph theory", "answer": "Vertices and edges."}]
    assert "Vertices and edges" in rewrite_followup_query(question, history)


def test_arabic_cue_does_not_match_inside_unrelated_word():
    history = [{"question": "Graph theory", "answer": "Vertices and edges."}]
    question = "ما هدف الخوارزمية؟"  # contains ده inside هدف
    assert rewrite_followup_query(question, history) == question


def test_bm25_tokenization_arabic_normalization_and_punctuation():
    assert "مدرسه" in tokenize_for_bm25("المدرسة")
    assert "مدرسه" in tokenize_for_bm25("مدرسه")
    assert tokenize_for_bm25("سؤال") == tokenize_for_bm25("سوال")
    assert tokenize_for_bm25("مسئول") == ["مسيول"]
    tokens = tokenize_for_bm25("الكتاب، القلم؟ الدفتر؛")
    assert "كتاب" in tokens and "قلم" in tokens and "دفتر" in tokens
    assert all("،" not in token and "؟" not in token for token in tokens)


def test_bm25_tokenization_keeps_technical_tokens():
    tokens = tokenize_for_bm25("C++ and C# differ from C")
    assert "c++" in tokens
    assert "c#" in tokens
