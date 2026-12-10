"""Real-Chroma integration test for atomic generation indexing.

The unit suite fakes Chroma, but generation commit relies on real
chromadb ``collection.modify()`` metadata behaviour and pointer
persistence across client reopen.  This single heavy test exercises that
path with the real library while keeping PDF parsing and embeddings
deterministic/local (no model download): create/index, reopen,
re-index (generation flip), retrieval visibility, and delete-all.

Skips cleanly when chromadb is not installed (light CI job); the heavy
CI job installs the full stack and runs it via the ``heavy`` marker.
"""
from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import ingestion
from config import get_settings
from ingestion import (
    active_generation_map,
    clear_chroma_client_cache,
    delete_indexed_file,
    ingest_pdf,
    list_indexed_files,
    open_collection,
)
from parser import ParsedBlock, ParsedPage
from retriever import _clear_bm25_cache, retrieve

# Project modules import chromadb lazily, so importing them above is safe
# in the light environment; skip the whole module without real chromadb.
chromadb = pytest.importorskip("chromadb")

pytestmark = pytest.mark.heavy


class WordTokenizer:
    def encode(self, text: str, **kwargs: Any) -> list[str]:
        return re.findall(r"\S+", text)

    def decode(self, token_ids: list[str], **kwargs: Any) -> str:
        return " ".join(token_ids)


class EmbeddingMatrix(list[list[float]]):
    def tolist(self) -> list[list[float]]:
        return list(self)


class FakeEmbeddingModel:
    """Deterministic vectors; Chroma itself is the system under test."""

    def encode(self, texts: list[str], **kwargs: Any) -> EmbeddingMatrix:
        return EmbeddingMatrix([[1.0, 0.0] for _ in texts])


def test_real_chroma_generation_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = tmp_path / "lecture.pdf"
    pdf.write_bytes(b"lecture bytes v1")
    chroma_dir = tmp_path / "chroma"
    collection_name = "integration_atomic"
    settings = replace(
        get_settings(),
        data_dir=tmp_path / "data",
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        chunk_max_tokens=5,
        chunk_overlap_tokens=0,
        abstention_threshold=0.35,
        reranker_enabled=False,
    )
    page_text = {"value": "oldalpha common words here now " * 4}
    monkeypatch.setattr(
        ingestion,
        "parse_pdf",
        lambda *args, **kwargs: [
            ParsedPage(1, 600, 800, [ParsedBlock(page_text["value"], 1)])
        ],
    )
    model = FakeEmbeddingModel()
    tokenizer = WordTokenizer()

    def ingest() -> Any:
        return ingest_pdf(
            pdf,
            settings=settings,
            tokenizer=tokenizer,
            embedding_model=model,
            collection_name=collection_name,
            chroma_dir=chroma_dir,
        )

    def collection() -> Any:
        return open_collection(
            settings,
            collection_name=collection_name,
            chroma_dir=chroma_dir,
        )

    def active_generation(coll: Any) -> str | None:
        pointers = active_generation_map(getattr(coll, "metadata", None))
        source_hash = ingestion._source_path_hash(str(pdf.resolve()))
        return pointers.get(source_hash)

    clear_chroma_client_cache()
    _clear_bm25_cache()
    try:
        first = ingest()
        assert first.status == "indexed", first.message
        assert first.chunks_indexed > 0

        coll = collection()
        first_generation = active_generation(coll)
        assert first_generation
        stored = coll.get(include=["documents", "metadatas"])
        assert stored["ids"]
        assert all("oldalpha" in doc for doc in stored["documents"])
        assert {
            metadata["generation_id"] for metadata in stored["metadatas"]
        } == {first_generation}

        # Reopen through a fresh client: the modify()-written pointer and
        # records must persist in real Chroma storage.
        clear_chroma_client_cache()
        _clear_bm25_cache()
        reopened = collection()
        assert active_generation(reopened) == first_generation
        result = retrieve(
            "oldalpha common",
            settings=settings,
            embedding_model=model,
            collection=reopened,
        )
        assert not result.abstained
        assert any("oldalpha" in chunk.text for chunk in result.chunks)

        # Re-index changed content: generation flips, old records are
        # removed, and retrieval sees only the new generation.
        pdf.write_bytes(b"lecture bytes v2")
        page_text["value"] = "newbeta common words here now " * 4
        second = ingest()
        assert second.status == "indexed", second.message

        coll = collection()
        second_generation = active_generation(coll)
        assert second_generation
        assert second_generation != first_generation
        stored = coll.get(include=["documents", "metadatas"])
        assert stored["ids"]
        assert all("newbeta" in doc for doc in stored["documents"])
        assert all("oldalpha" not in doc for doc in stored["documents"])
        assert {
            metadata["generation_id"] for metadata in stored["metadatas"]
        } == {second_generation}

        _clear_bm25_cache()
        result = retrieve(
            "newbeta common",
            settings=settings,
            embedding_model=model,
            collection=coll,
        )
        assert not result.abstained
        assert any("newbeta" in chunk.text for chunk in result.chunks)
        assert all("oldalpha" not in chunk.text for chunk in result.chunks)
        files = list_indexed_files(
            settings,
            collection_name=collection_name,
            chroma_dir=chroma_dir,
        )
        assert len(files) == 1
        assert files[0]["chunks"] == len(stored["ids"])

        # Delete removes every generation and the pointer entry.
        delete_indexed_file(
            str(pdf.resolve()),
            settings,
            collection_name=collection_name,
            chroma_dir=chroma_dir,
        )
        coll = collection()
        assert coll.get(include=["documents", "metadatas"])["ids"] == []
        assert active_generation(coll) is None
        assert (
            list_indexed_files(
                settings,
                collection_name=collection_name,
                chroma_dir=chroma_dir,
            )
            == []
        )
    finally:
        clear_chroma_client_cache()
        _clear_bm25_cache()
