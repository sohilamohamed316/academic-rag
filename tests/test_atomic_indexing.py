"""Atomic indexing: generation-based commit must never half-apply.

A failure in any encode/upsert batch, or in the commit write, must leave
either the previous index fully intact (re-index) or no records at all
(new file) -- never a partial/orphan generation.  Staging/superseded
records left behind by a crash must be invisible to retrieval and file
listing, and reconciled on the next ingest/delete of that file.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import ingestion
from config import get_settings
from ingestion import (
    active_generation_map,
    delete_indexed_file,
    filter_active_records,
    ingest_pdf,
    list_indexed_files,
)
from parser import ParsedBlock, ParsedPage
from retriever import _clear_bm25_cache, retrieve

CHUNKS = 300  # > 256, so encode/upsert span two batches


class WordTokenizer:
    def encode(self, text: str, **kwargs: Any) -> list[str]:
        return re.findall(r"\S+", text)

    def decode(self, token_ids: list[str], **kwargs: Any) -> str:
        return " ".join(token_ids)


class EmbeddingMatrix(list[list[float]]):
    def tolist(self) -> list[list[float]]:
        return list(self)


class FakeEmbeddingModel:
    def __init__(self) -> None:
        self.calls = 0
        self.fail_on_call: int | None = None

    def encode(self, texts: list[str], **kwargs: Any) -> EmbeddingMatrix:
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("encode boom")
        return EmbeddingMatrix([[1.0, 0.0] for _ in texts])


class FakeCollection:
    """Chroma-like collection with failure injection.

    ``modify`` replaces collection metadata (as Chroma does); ``query``
    returns nearest records by cosine distance in insertion order for
    ties, honouring the metadata filter and n_results.
    """

    def __init__(self) -> None:
        self.items: dict[str, tuple[str, dict[str, Any]]] = {}
        self.embeddings: dict[str, list[float]] = {}
        self.metadata: dict[str, Any] = {"hnsw:space": "cosine"}
        self._academic_rag_version = 0
        self.upsert_calls = 0
        self.fail_upsert_on_call: int | None = None
        self.partial_upsert_failure = False
        self.fail_modify = False
        self.fail_delete = False
        self.last_query_n_results: int | None = None

    def modify(self, *, metadata: dict[str, Any]) -> None:
        if self.fail_modify:
            raise RuntimeError("modify boom")
        # Real chromadb rejects hnsw:* keys in modify() payloads, even
        # unchanged; creation-time hnsw config survives modify().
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
            "embeddings": [
                self.embeddings.get(item[0], [1.0, 0.0]) for item in matching
            ],
        }

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        self.upsert_calls += 1
        failing = (
            self.fail_upsert_on_call is not None
            and self.upsert_calls == self.fail_upsert_on_call
        )
        rows = list(zip(ids, documents, metadatas, embeddings))
        if failing and self.partial_upsert_failure:
            rows = rows[:10]  # batch partially applied, then failure
        for chunk_id, document, metadata, vector in rows:
            self.items[chunk_id] = (document, metadata)
            self.embeddings[chunk_id] = list(vector)
        if failing:
            raise RuntimeError("upsert boom")

    def delete(self, *, ids: list[str]) -> None:
        if self.fail_delete:
            raise RuntimeError("delete boom")
        for chunk_id in ids:
            self.items.pop(chunk_id, None)
            self.embeddings.pop(chunk_id, None)

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, str] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, list[list[Any]]]:
        self.last_query_n_results = n_results
        query_vector = query_embeddings[0]

        def distance(chunk_id: str) -> float:
            vector = self.embeddings.get(chunk_id, [1.0, 0.0])
            dot = sum(a * b for a, b in zip(query_vector, vector))
            norms = math.sqrt(sum(a * a for a in query_vector)) * math.sqrt(
                sum(b * b for b in vector)
            )
            return 1.0 - (dot / norms if norms else 0.0)

        matching = [
            chunk_id
            for chunk_id, (_, metadata) in self.items.items()
            if where is None
            or all(metadata.get(key) == value for key, value in where.items())
        ]
        # Stable sort: insertion order breaks distance ties.
        matching.sort(key=distance)
        selected = matching[:n_results]
        return {
            "ids": [selected],
            "documents": [[self.items[cid][0] for cid in selected]],
            "metadatas": [[self.items[cid][1] for cid in selected]],
            "distances": [[distance(cid) for cid in selected]],
        }


def _text(marker: str, chunks: int = CHUNKS) -> str:
    # Five words per chunk at chunk_max_tokens=5, overlap=0.
    return " ".join(
        f"{marker}{index} common words here now" for index in range(chunks)
    )


class Env:
    def __init__(self, tmp_path: Path, monkeypatch: Any) -> None:
        self.tmp_path = tmp_path
        self.pdf = tmp_path / "lecture.pdf"
        self.pdf.write_bytes(b"lecture bytes v1")
        self.settings = replace(
            get_settings(),
            data_dir=tmp_path / "data",
            chroma_dir=tmp_path / "chroma",
            chunk_max_tokens=5,
            chunk_overlap_tokens=0,
            abstention_threshold=0.35,
            reranker_enabled=False,
        )
        self.collection = FakeCollection()
        self.model = FakeEmbeddingModel()
        self.page_text = _text("old")
        monkeypatch.setattr(
            ingestion, "open_collection", lambda config, **kw: self.collection
        )
        monkeypatch.setattr(
            ingestion,
            "parse_pdf",
            lambda *args, **kwargs: [
                ParsedPage(1, 600, 800, [ParsedBlock(self.page_text, 1)])
            ],
        )

    def ingest(self, pdf: Path | None = None, **overrides: Any) -> Any:
        return ingest_pdf(
            pdf or self.pdf,
            settings=overrides.pop("settings", self.settings),
            tokenizer=WordTokenizer(),
            embedding_model=self.model,
            **overrides,
        )

    def source_path(self, pdf: Path | None = None) -> str:
        return str((pdf or self.pdf).resolve())

    def records_for(self, pdf: Path | None = None) -> dict[str, Any]:
        path = self.source_path(pdf)
        return {
            chunk_id: value
            for chunk_id, value in self.collection.items.items()
            if value[1].get("source_path") == path
        }

    def active_generation(self, pdf: Path | None = None) -> str | None:
        pointers = active_generation_map(self.collection.metadata)
        return pointers.get(ingestion._source_path_hash(self.source_path(pdf)))

    def retrieve(self, query: str, **kwargs: Any) -> Any:
        return retrieve(
            query,
            settings=self.settings,
            embedding_model=self.model,
            collection=self.collection,
            **kwargs,
        )


@pytest.fixture(autouse=True)
def _clear_caches() -> Any:
    _clear_bm25_cache()
    yield
    _clear_bm25_cache()


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: Any) -> Env:
    return Env(tmp_path, monkeypatch)


# ---------------------------------------------------------------------------
# Acceptance: failures on a NEW file leave zero records
# ---------------------------------------------------------------------------


def test_encode_failure_batch2_new_file_leaves_zero_records(env: Env) -> None:
    env.model.fail_on_call = 2  # second of two encode batches
    result = env.ingest()

    assert result.status == "error"
    assert env.collection.items == {}
    assert env.active_generation() is None
    assert list_indexed_files(env.settings) == []
    assert env.retrieve("old7 common").abstained


def test_upsert_failure_batch2_new_file_leaves_zero_records(env: Env) -> None:
    env.collection.fail_upsert_on_call = 2
    env.collection.partial_upsert_failure = True
    result = env.ingest()

    assert result.status == "error"
    # Batch 1 (256) and the partially applied batch 2 are rolled back.
    assert env.collection.items == {}
    assert env.active_generation() is None
    assert list_indexed_files(env.settings) == []


def test_commit_failure_new_file_leaves_zero_records(env: Env) -> None:
    env.collection.fail_modify = True
    result = env.ingest()

    assert result.status == "error"
    assert env.collection.items == {}
    assert env.active_generation() is None


def test_failed_new_ingest_pdf_contract(env: Env) -> None:
    """App contract: on error for a new upload it unlinks the PDF; the
    index must not reference the deleted file afterwards."""
    env.model.fail_on_call = 2
    result = env.ingest()
    assert result.status == "error"

    env.pdf.unlink()  # what app.py does for a non-indexed new upload
    assert not env.pdf.exists()
    assert env.records_for() == {}
    assert list_indexed_files(env.settings) == []


# ---------------------------------------------------------------------------
# Acceptance: failures during RE-index keep the old generation intact
# ---------------------------------------------------------------------------


def _index_old_then_fail(env: Env, *, fail: str) -> str:
    first = env.ingest()
    assert first.status == "indexed"
    assert first.chunks_indexed == CHUNKS
    old_generation = env.active_generation()
    assert old_generation

    env.pdf.write_bytes(b"lecture bytes v2")
    env.page_text = _text("new")
    if fail == "encode":
        env.model.fail_on_call = env.model.calls + 2
    elif fail == "upsert":
        env.collection.fail_upsert_on_call = env.collection.upsert_calls + 2
        env.collection.partial_upsert_failure = True
    elif fail == "commit":
        env.collection.fail_modify = True
    result = env.ingest()
    assert result.status == "error"
    return old_generation


@pytest.mark.parametrize("fail", ["encode", "upsert", "commit"])
def test_failure_during_reindex_keeps_old_generation(env: Env, fail: str) -> None:
    old_generation = _index_old_then_fail(env, fail=fail)

    records = env.records_for()
    assert len(records) == CHUNKS
    assert {
        metadata["generation_id"] for _, metadata in records.values()
    } == {old_generation}
    assert env.active_generation() == old_generation
    # The PDF still exists (app keeps an already-indexed upload) and the
    # index references exactly that file.
    assert env.pdf.exists()
    assert {
        metadata["source_path"] for _, metadata in records.values()
    } == {env.source_path()}

    result = env.retrieve("old7 common")
    assert not result.abstained
    assert any("old7" in chunk.text for chunk in result.chunks)
    assert all("new" not in chunk.text for chunk in result.chunks)
    # No partial new generation is visible even for a new-only term.
    result = env.retrieve("new7 common")
    assert all("new" not in chunk.text for chunk in result.chunks)
    files = list_indexed_files(env.settings)
    assert len(files) == 1
    assert files[0]["chunks"] == CHUNKS


def test_successful_reindex_replaces_old_generation(env: Env) -> None:
    assert env.ingest().status == "indexed"
    old_ids = set(env.collection.items)
    old_generation = env.active_generation()

    env.pdf.write_bytes(b"lecture bytes v2")
    env.page_text = _text("new")
    result = env.ingest()

    assert result.status == "indexed"
    assert result.chunks_indexed == CHUNKS
    new_generation = env.active_generation()
    assert new_generation and new_generation != old_generation
    # Exactly one generation remains; chunk IDs embed the generation.
    assert len(env.collection.items) == CHUNKS
    assert not (old_ids & set(env.collection.items))
    assert all(new_generation[:16] in cid for cid in env.collection.items)

    retrieved = env.retrieve("common", top_k=6)
    assert not retrieved.abstained
    assert retrieved.chunks
    assert all(chunk.text.startswith("new") for chunk in retrieved.chunks)
    assert {
        chunk.metadata["generation_id"] for chunk in retrieved.chunks
    } == {new_generation}
    files = list_indexed_files(env.settings)
    assert len(files) == 1 and files[0]["chunks"] == CHUNKS

    # Hash-skip still applies to the committed generation.
    calls = env.model.calls
    assert env.ingest().status == "skipped"
    assert env.model.calls == calls


def test_manually_deleted_active_chunk_heals_with_new_generation(
    env: Env,
) -> None:
    assert env.ingest().status == "indexed"
    old_generation = env.active_generation()
    env.collection.items.pop(next(iter(env.collection.items)))

    result = env.ingest()
    assert result.status == "indexed"
    assert len(env.collection.items) == CHUNKS
    assert env.active_generation() != old_generation


# ---------------------------------------------------------------------------
# Acceptance: delete removes all generations
# ---------------------------------------------------------------------------


def test_delete_removes_all_generations_including_staging(env: Env) -> None:
    assert env.ingest().status == "indexed"
    path = env.source_path()
    # Crash leftovers: a staging generation and a legacy record.
    for chunk_id, metadata in [
        ("staging-1", {"source_path": path, "source_file": "lecture.pdf",
                       "generation_id": "staging-gen", "file_hash": "x"}),
        ("legacy-1", {"source_path": path, "source_file": "lecture.pdf",
                      "file_hash": "y"}),
    ]:
        env.collection.items[chunk_id] = ("leftover text", metadata)
    other = env.tmp_path / "other.pdf"
    other.write_bytes(b"other")
    env.collection.items["other-1"] = (
        "other text",
        {"source_path": str(other.resolve()), "source_file": "other.pdf"},
    )

    delete_indexed_file(path, env.settings)

    assert env.records_for() == {}
    assert env.active_generation() is None
    assert set(env.collection.items) == {"other-1"}
    assert env.retrieve("old7 common", source_path=path).abstained


def test_delete_after_empty_generation_clears_pointer(env: Env) -> None:
    assert env.ingest().status == "indexed"
    # The file changed to a version with no usable text.
    env.pdf.write_bytes(b"lecture bytes v2 empty")
    env.page_text = "   "
    result = env.ingest()
    assert result.status == "indexed_empty"
    assert env.collection.items == {}
    assert env.active_generation() is not None  # empty generation pointer
    assert list_indexed_files(env.settings) == []
    assert env.retrieve("old7 common").abstained

    delete_indexed_file(env.source_path(), env.settings)
    assert env.active_generation() is None


def test_empty_reindex_commit_failure_keeps_old_generation(env: Env) -> None:
    assert env.ingest().status == "indexed"
    old_generation = env.active_generation()
    env.pdf.write_bytes(b"lecture bytes v2 empty")
    env.page_text = "   "
    env.collection.fail_modify = True

    result = env.ingest()
    assert result.status == "error"
    assert len(env.records_for()) == CHUNKS
    assert env.active_generation() == old_generation
    assert not env.retrieve("old7 common").abstained


# ---------------------------------------------------------------------------
# Crash leftovers: invisible, then reconciled
# ---------------------------------------------------------------------------


def test_staging_leftover_invisible_and_reconciled_on_skip(env: Env) -> None:
    assert env.ingest().status == "indexed"
    path = env.source_path()
    env.collection.items["staging-1"] = (
        "stagingterm unique leftover",
        {"source_path": path, "source_file": "lecture.pdf",
         "generation_id": "crashed-gen", "file_hash": "z",
         "page_start": 1, "page_end": 1},
    )

    result = env.retrieve("stagingterm")
    assert all("stagingterm" not in chunk.text for chunk in result.chunks)
    files = list_indexed_files(env.settings)
    assert files[0]["chunks"] == CHUNKS

    # Next ingest of the same file reconciles the leftover, even when
    # the active generation is hash-skipped.
    assert env.ingest().status == "skipped"
    assert "staging-1" not in env.collection.items
    assert len(env.collection.items) == CHUNKS


def test_rollback_delete_failure_leaves_invisible_staging(env: Env) -> None:
    env.model.fail_on_call = 2
    env.collection.fail_delete = True
    result = env.ingest()
    assert result.status == "error"
    # Rollback could not delete batch 1, but it is staging: invisible.
    assert len(env.collection.items) == 256
    assert env.active_generation() is None
    assert list_indexed_files(env.settings) == []
    assert env.retrieve("old7 common").abstained

    # Next ingest reconciles it and indexes cleanly.
    env.collection.fail_delete = False
    env.model.fail_on_call = None
    assert env.ingest().status == "indexed"
    assert len(env.collection.items) == CHUNKS


def test_cleanup_failure_after_commit_still_succeeds(env: Env) -> None:
    assert env.ingest().status == "indexed"
    env.pdf.write_bytes(b"lecture bytes v2")
    env.page_text = _text("new")
    env.collection.fail_delete = True

    result = env.ingest()
    # Committed: an error here would make the UI delete the PDF while
    # the index references it.
    assert result.status == "indexed"
    retrieved = env.retrieve("new7 common")
    assert any("new7" in chunk.text for chunk in retrieved.chunks)
    assert all("old" not in chunk.text for chunk in retrieved.chunks)
    assert list_indexed_files(env.settings)[0]["chunks"] == CHUNKS

    env.collection.fail_delete = False
    assert env.ingest().status == "skipped"  # reconciles old generation
    assert len(env.collection.items) == CHUNKS


def test_dense_search_oversamples_past_inactive_records(env: Env) -> None:
    path = env.source_path()
    env.collection.metadata[
        ingestion._active_generation_key(path)
    ] = "active-gen"
    # 15 staging records inserted first would fill the dense pool
    # (max(top_k*3, 10) = 10) if retrieval did not oversample.
    for index in range(15):
        env.collection.items[f"staging-{index}"] = (
            "filler staging text",
            {"source_path": path, "source_file": "lecture.pdf",
             "generation_id": "staging-gen"},
        )
        env.collection.embeddings[f"staging-{index}"] = [1.0, 0.0]
    for index in range(3):
        env.collection.items[f"active-{index}"] = (
            f"active chunk {index} text",
            {"source_path": path, "source_file": "lecture.pdf",
             "generation_id": "active-gen"},
        )
        env.collection.embeddings[f"active-{index}"] = [1.0, 0.0]

    # Lexically absent query: only the dense signal can answer.
    result = env.retrieve("zebraquark", top_k=2)
    assert not result.abstained
    assert {chunk.chunk_id for chunk in result.chunks} <= {
        "active-0", "active-1", "active-2"
    }
    assert env.collection.last_query_n_results == 18


def test_bm25_corpus_excludes_staging_records(env: Env) -> None:
    path = env.source_path()
    env.collection.metadata[
        ingestion._active_generation_key(path)
    ] = "active-gen"
    env.collection.items["staging-1"] = (
        "stagingterm only here",
        {"source_path": path, "source_file": "lecture.pdf",
         "generation_id": "staging-gen"},
    )
    env.collection.embeddings["staging-1"] = [1.0, 0.0]
    env.collection.items["active-1"] = (
        "ordinary active text",
        {"source_path": path, "source_file": "lecture.pdf",
         "generation_id": "active-gen"},
    )
    env.collection.embeddings["active-1"] = [0.0, 1.0]  # dense sim 0

    result = env.retrieve("stagingterm")
    assert result.abstained
    assert result.chunks == ()


# ---------------------------------------------------------------------------
# Legacy records (no generation_id, no pointer)
# ---------------------------------------------------------------------------


def _insert_legacy(env: Env, *, current: bool) -> str:
    file_hash = hashlib.sha256(env.pdf.read_bytes()).hexdigest()
    metadata: dict[str, Any] = {
        "source_file": "lecture.pdf",
        "source_path": env.source_path(),
        "file_hash": file_hash,
        "page_start": 1,
        "page_end": 1,
        "page_numbers": "1",
        "chunk_index": 0,
        "section_heading": "",
        "content_type": "text",
    }
    if current:
        metadata.update({
            "embedding_model": env.settings.embedding_model,
            "index_config": ingestion._config_fingerprint(env.settings, False),
            "chunk_count": 1,
            "page_count": 1,
        })
    env.collection.items["legacy-chunk"] = (
        "legacyterm graph vertices edges", metadata
    )
    env.collection.embeddings["legacy-chunk"] = [1.0, 0.0]
    return file_hash


def test_legacy_records_retrievable_and_hash_skipped(env: Env) -> None:
    _insert_legacy(env, current=True)
    result = env.retrieve("legacyterm graph")
    assert not result.abstained
    assert result.chunks[0].chunk_id == "legacy-chunk"
    assert list_indexed_files(env.settings)[0]["chunks"] == 1

    calls = env.model.calls  # query encode above
    assert env.ingest().status == "skipped"
    assert env.model.calls == calls
    assert set(env.collection.items) == {"legacy-chunk"}


def test_legacy_records_replaced_on_reindex_and_removed_on_delete(
    env: Env,
) -> None:
    _insert_legacy(env, current=False)  # stale config: must re-index
    env.page_text = _text("new", chunks=3)
    result = env.ingest()
    assert result.status == "indexed"
    assert "legacy-chunk" not in env.collection.items
    assert len(env.collection.items) == 3
    assert env.active_generation() is not None

    delete_indexed_file(env.source_path(), env.settings)
    assert env.collection.items == {}
    assert env.active_generation() is None


# ---------------------------------------------------------------------------
# Duplicate content under another path
# ---------------------------------------------------------------------------


def test_duplicate_content_not_duplicated_and_staging_cleaned(
    env: Env,
) -> None:
    assert env.ingest().status == "indexed"
    copy = env.tmp_path / "copy.pdf"
    copy.write_bytes(env.pdf.read_bytes())
    # A crashed staging leftover for the copy path must not block the
    # duplicate detection, and is reconciled by the ingest.
    env.collection.items["copy-staging"] = (
        "leftover",
        {"source_path": str(copy.resolve()), "source_file": "copy.pdf",
         "generation_id": "crashed-gen",
         "file_hash": hashlib.sha256(copy.read_bytes()).hexdigest()},
    )

    result = env.ingest(copy)
    assert result.status == "skipped"
    assert result.message_code == "duplicate"
    assert "copy-staging" not in env.collection.items
    assert len(env.collection.items) == CHUNKS
    assert env.active_generation(copy) is None


def test_stale_duplicate_replaced_by_new_path(env: Env) -> None:
    assert env.ingest().status == "indexed"
    copy = env.tmp_path / "copy.pdf"
    copy.write_bytes(env.pdf.read_bytes())

    # Config change: the copy is indexed under its own path and the
    # original path's active copy is removed instead of duplicated.
    changed = replace(env.settings, chunk_max_tokens=15)
    env.page_text = _text("old")
    result = env.ingest(copy, settings=changed)
    assert result.status == "indexed"
    assert env.records_for() == {}  # original path
    assert len(env.records_for(copy)) == result.chunks_indexed
    assert len(env.collection.items) == result.chunks_indexed
    files = list_indexed_files(env.settings)
    assert len(files) == 1
    assert files[0]["source_path"] == str(copy.resolve())


def test_concurrent_ingest_same_file_serializes(env: Env) -> None:
    import threading

    results: list[Any] = []
    threads = [
        threading.Thread(target=lambda: results.append(env.ingest()))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(result.status for result in results) == [
        "indexed",
        "skipped",
    ]
    assert len(env.collection.items) == CHUNKS
    assert list_indexed_files(env.settings)[0]["chunks"] == CHUNKS


def test_filter_active_records_helper(env: Env) -> None:
    path = env.source_path()
    metadata = {ingestion._active_generation_key(path): "gen-2"}
    ids = ["a", "b", "c"]
    docs = ["active", "staging", "legacy"]
    metadatas = [
        {"source_path": path, "generation_id": "gen-2"},
        {"source_path": path, "generation_id": "gen-1"},
        {"source_path": "/elsewhere.pdf"},
    ]
    kept_ids, kept_docs, _ = filter_active_records(
        ids, docs, metadatas, metadata
    )
    assert kept_ids == ["a", "c"]
    assert kept_docs == ["active", "legacy"]
