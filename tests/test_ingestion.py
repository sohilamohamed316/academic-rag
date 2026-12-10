from __future__ import annotations

import re

import pytest
from dataclasses import replace
from typing import Any

from config import get_settings
from ingestion import (
    IngestionError,
    open_collection,
    clear_chroma_client_cache,
    ingest_pdf,
    list_indexed_files,
)
from parser import (
    PDFParseError, ParsedBlock, ParsedPage, _correct_reversed_arabic_words, parse_pdf,
)


class WordTokenizer:
    def encode(self, text: str, **kwargs: Any) -> list[str]:
        return re.findall(r"\S+", text)

    def decode(self, token_ids: list[str], **kwargs: Any) -> str:
        return " ".join(token_ids)


class EmbeddingMatrix(list[list[float]]):
    def tolist(self) -> list[list[float]]:
        return list(self)


class FakeEmbeddingModel:
    def __init__(self, dimension: int = 2) -> None:
        self.calls = 0
        self.batch_sizes: list[int] = []
        self.dimension = dimension

    def encode(self, texts: list[str], **kwargs: Any) -> EmbeddingMatrix:
        self.calls += 1
        self.batch_sizes.append(len(texts))
        return EmbeddingMatrix([[1.0] * self.dimension for _ in texts])


class FakeCollection:
    def __init__(self) -> None:
        self.items: dict[str, tuple[str, dict[str, Any]]] = {}
        self.embeddings: dict[str, list[float]] = {}
        self.metadata: dict[str, Any] = {"hnsw:space": "cosine"}
        self.upsert_sizes: list[int] = []

    def modify(self, *, metadata: dict[str, Any]) -> None:
        # Real chromadb rejects hnsw:* keys in modify() payloads.
        if any(key.startswith("hnsw:") for key in metadata):
            raise ValueError("Changing the distance function is not supported")
        immutable = {
            key: value
            for key, value in self.metadata.items()
            if key.startswith("hnsw:")
        }
        self.metadata = {**immutable, **metadata}

    def get(
        self,
        *,
        where: dict[str, str] | None = None,
        include: list[str] | None = None,
        limit: int | None = None,
    ) -> dict[str, list[Any]]:
        matching = [
            (chunk_id, document, metadata)
            for chunk_id, (document, metadata) in self.items.items()
            if where is None
            or all(metadata.get(key) == value for key, value in where.items())
        ]
        if limit is not None:
            matching = matching[:limit]
        return {
            "ids": [item[0] for item in matching],
            "documents": [item[1] for item in matching],
            "metadatas": [item[2] for item in matching],
            "embeddings": [self.embeddings.get(item[0], [1.0, 0.0]) for item in matching],
        }

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        self.upsert_sizes.append(len(ids))
        for chunk_id, document, metadata, vector in zip(
            ids, documents, metadatas, embeddings
        ):
            self.items[chunk_id] = (document, metadata)
            self.embeddings[chunk_id] = list(vector)

    def delete(self, *, ids: list[str]) -> None:
        for chunk_id in ids:
            self.items.pop(chunk_id, None)
            self.embeddings.pop(chunk_id, None)


def test_ingestion_uses_display_name_and_replaces_changed_hash(
    tmp_path: Any,
    monkeypatch: Any,
) -> None:
    pdf_path = tmp_path / "sha-prefix-lecture.pdf"
    pdf_path.write_bytes(b"version one")
    settings = replace(
        get_settings(),
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma",
    )
    page = ParsedPage(
        page_number=1,
        width=600,
        height=800,
        blocks=[ParsedBlock("Graph details are recorded.", 1)],
    )
    collection = FakeCollection()
    model = FakeEmbeddingModel()
    monkeypatch.setattr("ingestion.open_collection", lambda config: collection)
    monkeypatch.setattr(
        "ingestion.parse_pdf",
        lambda *args, **kwargs: [page],
    )

    first = ingest_pdf(
        pdf_path,
        settings=settings,
        display_name="Lecture.pdf",
        tokenizer=WordTokenizer(),
        embedding_model=model,
    )
    unchanged = ingest_pdf(
        pdf_path,
        settings=settings,
        display_name="Lecture.pdf",
        tokenizer=WordTokenizer(),
        embedding_model=model,
    )

    assert first.status == "indexed"
    assert first.source_file == "Lecture.pdf"
    assert unchanged.status == "skipped"
    assert model.calls == 1
    assert len(collection.items) == 1
    assert next(iter(collection.items.values()))[1]["source_file"] == "Lecture.pdf"

    pdf_path.write_bytes(b"version two")
    changed = ingest_pdf(
        pdf_path,
        settings=settings,
        display_name="Lecture.pdf",
        tokenizer=WordTokenizer(),
        embedding_model=model,
    )

    assert changed.status == "indexed"
    assert model.calls == 2
    assert len(collection.items) == 1


def test_parse_pdf_rejects_non_pdf_content_before_opening(tmp_path: Any) -> None:
    path = tmp_path / "not-a-pdf.pdf"
    path.write_bytes(b"This is not a PDF document")

    with pytest.raises(PDFParseError, match="not a valid PDF"):
        parse_pdf(path, settings=get_settings())


def test_repairs_known_reversed_arabic_pdf_words() -> None:
    source = ".فاوحو سوؤر نم ينايبلا مسرلا نوكتي"

    corrected = _correct_reversed_arabic_words(source)

    assert corrected == "يتكون الرسم البياني من رؤوس وحواف."


def _ingest_setup(tmp_path: Any, monkeypatch: Any, page: ParsedPage, **overrides: Any):
    pdf_path = tmp_path / "lecture.pdf"
    pdf_path.write_bytes(b"lecture bytes")
    settings = replace(
        get_settings(),
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "chroma",
        **overrides,
    )
    collection = FakeCollection()
    model = FakeEmbeddingModel()
    monkeypatch.setattr("ingestion.open_collection", lambda config, **kw: collection)
    monkeypatch.setattr("ingestion.parse_pdf", lambda *args, **kwargs: [page])
    return pdf_path, settings, collection, model


def _page(text: str = "Graph details are recorded here.") -> ParsedPage:
    return ParsedPage(1, 600, 800, [ParsedBlock(text, 1)])


def test_config_change_invalidates_hash_skip(tmp_path: Any, monkeypatch: Any) -> None:
    pdf_path, settings, collection, model = _ingest_setup(
        tmp_path, monkeypatch, _page()
    )
    kwargs = dict(settings=settings, tokenizer=WordTokenizer(), embedding_model=model)
    assert ingest_pdf(pdf_path, **kwargs).status == "indexed"
    assert ingest_pdf(pdf_path, **kwargs).status == "skipped"
    assert model.calls == 1

    changed = replace(settings, chunk_max_tokens=settings.chunk_max_tokens + 10)
    result = ingest_pdf(
        pdf_path, settings=changed,
        tokenizer=WordTokenizer(), embedding_model=model,
    )
    assert result.status == "indexed"
    assert model.calls == 2

    ocr_result = ingest_pdf(pdf_path, enable_ocr=True, **kwargs)
    assert ocr_result.status == "indexed"
    assert model.calls == 3
    metadata = next(iter(collection.items.values()))[1]
    assert metadata["embedding_model"] == settings.embedding_model
    assert metadata["index_config"]


def test_same_content_at_different_path_is_not_duplicated(
    tmp_path: Any, monkeypatch: Any
) -> None:
    pdf_path, settings, collection, model = _ingest_setup(
        tmp_path, monkeypatch, _page()
    )
    kwargs = dict(settings=settings, tokenizer=WordTokenizer(), embedding_model=model)
    assert ingest_pdf(pdf_path, **kwargs).status == "indexed"

    copy_path = tmp_path / "copy-of-lecture.pdf"
    copy_path.write_bytes(pdf_path.read_bytes())
    result = ingest_pdf(copy_path, **kwargs)

    assert result.status == "skipped"
    assert "already indexed" in result.message
    assert len(collection.items) == 1
    assert model.calls == 1


def test_manually_deleted_chunk_is_healed(tmp_path: Any, monkeypatch: Any) -> None:
    long_text = " ".join(f"word{index}" for index in range(30))
    pdf_path, settings, collection, model = _ingest_setup(
        tmp_path, monkeypatch, _page(long_text),
        chunk_max_tokens=5, chunk_overlap_tokens=1,
    )
    kwargs = dict(settings=settings, tokenizer=WordTokenizer(), embedding_model=model)
    first = ingest_pdf(pdf_path, **kwargs)
    assert first.chunks_indexed > 1
    collection.items.pop(next(iter(collection.items)))

    result = ingest_pdf(pdf_path, **kwargs)

    assert result.status == "indexed"
    assert len(collection.items) == first.chunks_indexed


def test_encode_and_upsert_are_batched(tmp_path: Any, monkeypatch: Any) -> None:
    long_text = " ".join(f"word{index}" for index in range(2000))
    pdf_path, settings, collection, model = _ingest_setup(
        tmp_path, monkeypatch, _page(long_text),
        chunk_max_tokens=5, chunk_overlap_tokens=0,
    )

    result = ingest_pdf(
        pdf_path, settings=settings,
        tokenizer=WordTokenizer(), embedding_model=model,
    )

    assert result.chunks_indexed > 256
    assert model.batch_sizes and max(model.batch_sizes) <= 256
    assert collection.upsert_sizes and max(collection.upsert_sizes) <= 256
    assert len(model.batch_sizes) >= 2


def test_dimension_mismatch_fails_clearly(tmp_path: Any, monkeypatch: Any) -> None:
    pdf_path, settings, collection, model = _ingest_setup(
        tmp_path, monkeypatch, _page()
    )
    collection.items["old"] = ("old text", {"source_path": "/elsewhere.pdf"})
    collection.embeddings["old"] = [1.0, 0.0, 0.0]

    result = ingest_pdf(
        pdf_path, settings=settings,
        tokenizer=WordTokenizer(), embedding_model=model,
    )

    assert result.status == "error"
    assert "3-dimensional" in result.message
    assert "2-dimensional" in result.message
    assert len(collection.items) == 1


def test_recorded_model_mismatch_fails_clearly(
    tmp_path: Any, monkeypatch: Any
) -> None:
    pdf_path, settings, collection, model = _ingest_setup(
        tmp_path, monkeypatch, _page()
    )
    collection.metadata = {
        "hnsw:space": "cosine",
        "embedding_model": "some/other-model",
    }

    result = ingest_pdf(
        pdf_path, settings=settings,
        tokenizer=WordTokenizer(), embedding_model=model,
    )

    assert result.status == "error"
    assert "some/other-model" in result.message


def test_partial_status_and_page_flags_are_exposed(
    tmp_path: Any, monkeypatch: Any
) -> None:
    pdf_path = tmp_path / "mixed.pdf"
    pdf_path.write_bytes(b"mixed bytes")
    settings = replace(
        get_settings(), data_dir=tmp_path / "data", chroma_dir=tmp_path / "chroma"
    )
    pages = [
        ParsedPage(1, 600, 800, [ParsedBlock("Readable English page one.", 1)]),
        ParsedPage(
            2, 600, 800,
            [ParsedBlock("Readable English on garbled page.", 2)],
            flags=["garbled_arabic"],
        ),
    ]
    collection = FakeCollection()
    monkeypatch.setattr("ingestion.open_collection", lambda config, **kw: collection)
    monkeypatch.setattr("ingestion.parse_pdf", lambda *args, **kwargs: pages)

    result = ingest_pdf(
        pdf_path, settings=settings,
        tokenizer=WordTokenizer(), embedding_model=FakeEmbeddingModel(),
    )

    assert result.status == "indexed"
    assert result.partial is True
    assert result.flagged_page_numbers == (2,)
    assert result.indexed_page_numbers == (1, 2)
    assert result.pages_indexed == 2
    assert result.flags[2] == ["garbled_arabic"]


def test_list_indexed_files_counts_distinct_pages(
    tmp_path: Any, monkeypatch: Any
) -> None:
    collection = FakeCollection()
    for index, (start, end) in enumerate([(1, 2), (2, 3), (5, 5)]):
        collection.items[f"c{index}"] = (
            "text",
            {
                "source_file": "book.pdf",
                "source_path": "/book.pdf",
                "file_hash": "a" * 64,
                "page_start": start,
                "page_end": end,
            },
        )
    monkeypatch.setattr("ingestion.open_collection", lambda config, **kw: collection)

    files = list_indexed_files(get_settings())

    assert files[0]["pages"] == 4
    assert files[0]["page_numbers"] == [1, 2, 3, 5]
    assert files[0]["chunks"] == 3


def test_per_session_collection_parameters_are_forwarded(
    tmp_path: Any, monkeypatch: Any
) -> None:
    pdf_path, settings, collection, model = _ingest_setup(
        tmp_path, monkeypatch, _page()
    )
    captured: dict[str, Any] = {}

    def fake_open(config: Any, **kwargs: Any) -> FakeCollection:
        captured.update(kwargs)
        return collection

    monkeypatch.setattr("ingestion.open_collection", fake_open)
    result = ingest_pdf(
        pdf_path, settings=settings, tokenizer=WordTokenizer(),
        embedding_model=model, collection_name="session-a",
        chroma_dir=tmp_path / "session-a-chroma",
    )

    assert result.status == "indexed"
    assert captured["collection_name"] == "session-a"
    assert captured["chroma_dir"] == tmp_path / "session-a-chroma"


def test_shared_chroma_client_cache_and_hnsw_check(
    tmp_path: Any, monkeypatch: Any
) -> None:
    import sys
    import types

    created_clients: list[Any] = []

    class FakeChromaCollection:
        def __init__(self, name: str, metadata: dict[str, Any]) -> None:
            self.name = name
            self.metadata = metadata

    class FakeClient:
        def __init__(self, *, path: str, settings: Any) -> None:
            created_clients.append(self)
            self.collections: dict[str, FakeChromaCollection] = {}

        def get_collection(self, *, name: str) -> FakeChromaCollection:
            if name not in self.collections:
                raise ValueError("not found")
            return self.collections[name]

        def create_collection(
            self, *, name: str, metadata: dict[str, Any]
        ) -> FakeChromaCollection:
            collection = FakeChromaCollection(name, metadata)
            self.collections[name] = collection
            return collection

    chromadb_module = types.ModuleType("chromadb")
    chromadb_module.PersistentClient = FakeClient  # type: ignore[attr-defined]
    config_module = types.ModuleType("chromadb.config")
    config_module.Settings = lambda **kwargs: kwargs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "chromadb", chromadb_module)
    monkeypatch.setitem(sys.modules, "chromadb.config", config_module)

    settings = replace(get_settings(), chroma_dir=tmp_path / "chroma")
    clear_chroma_client_cache()
    try:
        first = open_collection(settings)
        second = open_collection(settings)
        other = open_collection(settings, collection_name="session-b")
        assert first is second
        assert other is not first
        assert len(created_clients) == 1
        assert first.metadata["hnsw:space"] == "cosine"
        assert first.metadata["embedding_model"] == settings.embedding_model

        # A pre-existing L2 collection must be rejected, not silently used.
        created_clients[0].collections["l2"] = FakeChromaCollection(
            "l2", {"hnsw:space": "l2"}
        )
        with pytest.raises(IngestionError, match="hnsw space"):
            open_collection(settings, collection_name="l2")
    finally:
        clear_chroma_client_cache()
