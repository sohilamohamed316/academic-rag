from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import uuid
from collections.abc import Callable, Sequence
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from cleaner import clean_pages
from config import Settings, get_settings
from parser import (
    PARSER_VERSION,
    PDFParseError,
    ParsedBlock,
    ParsedPage,
    is_garbled_arabic_text,
    parse_pdf,
)


logger = logging.getLogger(__name__)

# Bump when chunking/metadata semantics change; mixed into the index-config
# fingerprint so previously indexed files are re-ingested instead of skipped.
INDEX_SCHEMA_VERSION = 2

# Hard cap on chunks per encode/upsert/delete call, regardless of book size.
_ENCODE_BATCH_SIZE = 256
_UPSERT_BATCH_SIZE = 256

# --------------------------------------------------------------------------
# Atomic indexing via generations.
#
# Every indexing run writes its chunks under a fresh generation_id (part of
# both the chunk ID and the metadata), so staging records can never
# overwrite the currently active index.  The active generation of each
# file is named by a pointer entry in the collection metadata
# (``active_generation_<hash of source_path>`` -> generation_id):
#
#   1. encode + upsert all staging batches,
#   2. commit: one collection.modify() that records the collection
#      metadata (model/dimension/fingerprint) and flips the pointer,
#   3. delete the previous generation / stale leftovers (best effort;
#      anything left behind is invisible and reconciled by the next
#      ingest/delete of that file).
#
# Any failure before step 2 rolls back only the staging generation,
# leaving the previous index fully intact.  Retrieval and file listing
# only ever see the active generation, so staging records left behind by
# a crash are invisible even before they are cleaned up.  A pointer in
# collection metadata (rather than a status flip on every chunk, which
# is many batched updates and can half-apply, or a synthetic pointer
# record, which would pollute record counts and dense search) makes the
# commit a single metadata write.
#
# Legacy records (indexed before generations existed) carry no
# generation_id and their file has no pointer; they are treated as the
# active generation until a re-index flips a pointer (after which they
# are stale) or the file is deleted.
#
# Pointer read-modify-write is serialized with a process lock.  Like the
# index-version counter (see open_collection), this assumes writers go
# through this process; external writers are not observed.
# --------------------------------------------------------------------------
_ACTIVE_GENERATION_KEY_PREFIX = "active_generation_"
_COLLECTION_METADATA_LOCK = threading.Lock()

# Striped locks serializing ingest/delete of the same file in the same
# collection within this process.  Without them, a second run's stale
# cleanup could delete the first run's staging records before it
# commits, leaving the pointer naming a generation with no records.
# Stripes bound memory; unrelated files only collide occasionally.
_FILE_LOCK_STRIPES = tuple(threading.Lock() for _ in range(128))


def _file_lock(
    config: Settings,
    *,
    collection_name: str | None,
    chroma_dir: str | Path | None,
    source_path: str,
) -> threading.Lock:
    directory = Path(chroma_dir).expanduser() if chroma_dir else config.chroma_dir
    key = "|".join([
        str(directory.resolve()),
        collection_name or config.collection_name,
        source_path,
    ])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return _FILE_LOCK_STRIPES[digest[0] % len(_FILE_LOCK_STRIPES)]


def _source_path_hash(source_path: str) -> str:
    return hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:16]


def _active_generation_key(source_path: str) -> str:
    return f"{_ACTIVE_GENERATION_KEY_PREFIX}{_source_path_hash(source_path)}"


def active_generation_map(
    collection_metadata: dict[str, Any] | None,
) -> dict[str, str]:
    """Map hash(source_path) -> active generation_id from collection metadata."""
    pointers: dict[str, str] = {}
    for key, value in (collection_metadata or {}).items():
        if key.startswith(_ACTIVE_GENERATION_KEY_PREFIX) and value:
            pointers[key[len(_ACTIVE_GENERATION_KEY_PREFIX):]] = str(value)
    return pointers


def is_active_chunk_metadata(
    metadata: dict[str, Any] | None,
    active_generations: dict[str, str],
) -> bool:
    """True when a record is a chunk of its file's active generation.

    Records without a generation_id are legacy records and count as
    active (see the design note above).  Generation-tagged records are
    active only when their file's pointer names their generation, so
    staging and superseded records are invisible.
    """
    generation_id = str((metadata or {}).get("generation_id") or "")
    if not generation_id:
        return True
    source_path = str((metadata or {}).get("source_path") or "")
    if not source_path:
        return False
    return active_generations.get(_source_path_hash(source_path)) == generation_id


def filter_active_records(
    ids: Sequence[str],
    documents: Sequence[str | None] | None,
    metadatas: Sequence[dict[str, Any] | None],
    collection_metadata: dict[str, Any] | None,
) -> tuple[list[str], list[str] | None, list[dict[str, Any]]]:
    """Drop staging/superseded records from a collection fetch.

    ``collection_metadata`` is the collection's metadata dict (it holds
    the per-file active-generation pointers).  Returns aligned
    (ids, documents, metadatas); documents is None when the fetch did
    not include documents.
    """
    active_generations = active_generation_map(collection_metadata)
    kept_ids: list[str] = []
    kept_documents: list[str] | None = [] if documents is not None else None
    kept_metadatas: list[dict[str, Any]] = []
    for index, record_id in enumerate(ids):
        metadata = metadatas[index] if index < len(metadatas) else None
        if not is_active_chunk_metadata(metadata, active_generations):
            continue
        kept_ids.append(record_id)
        if kept_documents is not None:
            document = (
                documents[index]
                if documents is not None and index < len(documents)
                else ""
            )
            kept_documents.append(document or "")
        kept_metadatas.append(metadata or {})
    return kept_ids, kept_documents, kept_metadatas



class IngestionError(RuntimeError):
    """An uploaded PDF could not be indexed.

    ``code``/``params`` let the UI render a localized message without
    showing the raw exception text.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str = "failed",
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.params = params or {}


class Tokenizer(Protocol):
    def encode(self, text: str, **kwargs: Any) -> list[int]: ...

    def decode(self, token_ids: Sequence[int], **kwargs: Any) -> str: ...


@dataclass(frozen=True)
class ProgressEvent:
    source_file: str
    stage: str
    current: int
    total: int
    message: str


@dataclass(frozen=True)
class Chunk:
    text: str
    source_file: str
    file_hash: str
    page_start: int
    page_end: int
    chunk_index: int
    section_heading: str
    content_type: str
    source_path: str
    page_numbers: tuple[int, ...]
    # Indexing generation this chunk belongs to (assigned by ingest_pdf;
    # empty for chunks that were never staged into an index).  Part of the
    # chunk ID so a staging generation can never overwrite active records.
    generation_id: str = ""

    @property
    def chunk_id(self) -> str:
        path_hash = hashlib.sha256(self.source_path.encode("utf-8")).hexdigest()[:8]
        if self.generation_id:
            return (
                f"{self.file_hash[:16]}-{path_hash}-"
                f"{self.generation_id[:16]}-{self.chunk_index:06d}"
            )
        return f"{self.file_hash[:16]}-{path_hash}-{self.chunk_index:06d}"

    def chroma_metadata(self) -> dict[str, str | int]:
        metadata: dict[str, str | int] = {
            "source_file": self.source_file,
            "source_path": self.source_path,
            "file_hash": self.file_hash,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "page_numbers": ",".join(str(page) for page in self.page_numbers),
            "chunk_index": self.chunk_index,
            "section_heading": self.section_heading,
            "content_type": self.content_type,
        }
        if self.generation_id:
            metadata["generation_id"] = self.generation_id
        return metadata


@dataclass
class FileIngestionSummary:
    source_file: str
    file_hash: str = ""
    page_count: int = 0
    pages_indexed: int = 0
    pages_skipped: int = 0
    pages_ocr: int = 0
    pages_flagged: int = 0
    chunks_indexed: int = 0
    status: str = "pending"
    message: str = ""
    # Stable machine-readable outcome code (indexed / duplicate /
    # already_indexed / empty_text / too_large / not_pdf / failed / ...).
    # The UI renders localized text from the code + message_params and
    # never displays ``message`` verbatim, so exception text (which can
    # contain server paths) cannot leak into the browser.  ``message``
    # remains for CLI/logs/tests.
    message_code: str = ""
    message_params: dict[str, Any] = field(default_factory=dict)
    flags: dict[int, list[str]] = field(default_factory=dict)
    # True when some pages were flagged/skipped but the file still indexed;
    # the UI can show this instead of treating "partial" as fully ready.
    partial: bool = False
    indexed_page_numbers: tuple[int, ...] = ()
    flagged_page_numbers: tuple[int, ...] = ()


@dataclass
class IngestionSummary:
    files: list[FileIngestionSummary]

    @property
    def pages_indexed(self) -> int:
        return sum(item.pages_indexed for item in self.files)

    @property
    def pages_skipped(self) -> int:
        return sum(item.pages_skipped for item in self.files)

    @property
    def pages_ocr(self) -> int:
        return sum(item.pages_ocr for item in self.files)

    @property
    def pages_flagged(self) -> int:
        return sum(item.pages_flagged for item in self.files)

    @property
    def partial(self) -> bool:
        return any(item.partial for item in self.files)


@dataclass(frozen=True)
class _Unit:
    text: str
    page_number: int
    content_type: str
    overlap_from_previous: bool = False
    page_end: int | None = None
    token_count: int = 0


@dataclass(frozen=True)
class _Section:
    heading: str
    blocks: tuple[ParsedBlock, ...]
    heading_page: int = 0


ProgressCallback = Callable[[ProgressEvent], None]

_ARABIC = r"\u0600-\u06ff"
# Arabic triggers must be whole words (allowing و/ال prefixes): تحليل
# ("analysis") contains حل as a substring but is not a worked example.
_ARABIC_EXAMPLE = (
    rf"(?<![{_ARABIC}])(?:وال|ال|و)?"
    rf"(?:أمثلة|تمارين|مسائل|حلول|مثال|تمرين|مسألة|حل)"
    rf"(?![{_ARABIC}])"
)
_WORKED_EXAMPLE_HEADING = re.compile(
    r"(?:^|[—\-:]\s*)(?:worked\s+example|example|solution|exercise|problem)\b"
    rf"|{_ARABIC_EXAMPLE}",
    re.IGNORECASE,
)
_WORKED_EXAMPLE_START = re.compile(
    r"^\s*(?:\d{1,3}[.)]\s*)?(?:worked\s+example|example|solution|exercise|problem)\b"
    rf"|^\s*(?:\d{{1,3}}[.)]\s*)?{_ARABIC_EXAMPLE}",
    re.IGNORECASE,
)


@lru_cache(maxsize=2)
def load_bge_tokenizer(model_name: str) -> Tokenizer:
    """Chunking tokenizer for the embedding model (any HF tokenizer)."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise IngestionError(
            "Chunking requires transformers. Install the pinned project requirements."
        ) from exc
    return AutoTokenizer.from_pretrained(model_name)


_E5_MODEL_RE = re.compile(r"(?:^|[/_-])e5(?:[/_-]|$)", re.IGNORECASE)


def is_e5_model(model_name: str) -> bool:
    """True for the e5 embedding family (intfloat/multilingual-e5-*, ...)."""
    return bool(_E5_MODEL_RE.search(model_name or ""))


def prefix_query_text(text: str, model_name: str) -> str:
    """e5 models are trained with asymmetric prefixes; without them both
    queries and passages embed off-distribution and search silently
    degrades.  Other models get the text unchanged."""
    if is_e5_model(model_name) and not text.startswith("query: "):
        return f"query: {text}"
    return text


def prefix_passage_texts(texts: Sequence[str], model_name: str) -> list[str]:
    if not is_e5_model(model_name):
        return list(texts)
    return [
        text if text.startswith("passage: ") else f"passage: {text}"
        for text in texts
    ]


def _check_embedding_context(
    model: Any, model_name: str, chunk_max_tokens: int | None
) -> None:
    """Fail loudly when chunks cannot fit the model's context window.

    Lighter models suggested for small deployments truncate silently:
    paraphrase-multilingual-MiniLM-L12-v2 accepts 128 tokens and
    multilingual-e5-small 512, while the default chunk size is 800 — the
    tail of every chunk would simply never be searchable.
    """
    if chunk_max_tokens is None:
        return
    max_seq_length = getattr(model, "max_seq_length", None)
    if not isinstance(max_seq_length, int) or max_seq_length <= 0:
        return
    # e5 prefixes add a token or two on top of the chunk itself.
    needed = chunk_max_tokens + (2 if is_e5_model(model_name) else 0)
    if max_seq_length < needed:
        raise IngestionError(
            f"Embedding model {model_name!r} accepts at most "
            f"{max_seq_length} tokens per text, but CHUNK_MAX_TOKENS is "
            f"{chunk_max_tokens}: chunks would be silently truncated and "
            f"their tails unsearchable. Either lower CHUNK_MAX_TOKENS to "
            f"{max(32, max_seq_length - 2)} or less (and re-index), or use "
            "a model with a longer context such as BAAI/bge-m3.",
            code="embedding_context",
            params={
                "model": model_name,
                "max_seq_length": max_seq_length,
                "chunk_max_tokens": chunk_max_tokens,
            },
        )


@lru_cache(maxsize=2)
def load_embedding_model(
    model_name: str, device: str, chunk_max_tokens: int | None = None
) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise IngestionError(
            "Embedding requires sentence-transformers. Install the pinned project requirements."
        ) from exc
    try:
        model = SentenceTransformer(model_name, device=device)
    except (OSError, ValueError, RuntimeError) as exc:
        raise IngestionError(
            f"Unable to load embedding model {model_name!r} on {device!r}: {exc}"
        ) from exc
    _check_embedding_context(model, model_name, chunk_max_tokens)
    return model


# --------------------------------------------------------------------------
# Chunking. Invariant: every chunk, heading included, fits max_tokens.
# Worked examples, code, and tables are kept whole only while they fit;
# oversize units are split (by line/row first, then by tokens).
# --------------------------------------------------------------------------

def chunk_pages(
    pages: Sequence[ParsedPage],
    *,
    source_file: str,
    source_path: str,
    file_hash: str,
    tokenizer: Tokenizer,
    max_tokens: int = 800,
    overlap_tokens: int = 120,
) -> list[Chunk]:
    """Build token-sized chunks; no chunk exceeds ``max_tokens``."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero.")
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must be non-negative and smaller than max_tokens.")

    count_cache: dict[str, int] = {}

    def count(text: str) -> int:
        if text not in count_cache:
            count_cache[text] = len(tokenizer.encode(text, add_special_tokens=False))
        return count_cache[text]

    cleaned_pages = clean_pages(pages)
    sections = _collect_sections(cleaned_pages)
    chunks: list[Chunk] = []
    for section in sections:
        heading = section.heading.strip()
        prepend, budget = _heading_budget(heading, tokenizer, count, max_tokens)
        overlap = min(overlap_tokens, budget - 1) if budget > 1 else 0

        if not section.blocks:
            # Heading-only section: emit the heading itself rather than
            # silently losing it (it may be the only trace of a topic).
            if not heading:
                continue
            for unit in _split_text(
                heading, section.heading_page or 1, "text",
                tokenizer, count, budget=max_tokens, overlap=0,
            ):
                chunks.append(_make_chunk(
                    [unit], heading, "", source_file, source_path,
                    file_hash, len(chunks),
                ))
            continue

        units = _section_units(section, tokenizer, count, budget, overlap)
        chunks.extend(_pack_units(
            units, heading, prepend, source_file, source_path, file_hash,
            tokenizer, count, budget, overlap, start_index=len(chunks),
        ))
    return chunks


def _heading_budget(
    heading: str,
    tokenizer: Tokenizer,
    count: Callable[[str], int],
    max_tokens: int,
) -> tuple[str, int]:
    """Return (heading text to prepend, remaining content budget).

    The heading counts against the token budget. A very long heading is
    truncated for prepending (the full heading stays in metadata) so content
    always keeps at least half the budget.
    """
    if not heading:
        return "", max_tokens
    heading_tokens = count(heading)
    if heading_tokens <= max_tokens // 2:
        return heading, max_tokens - heading_tokens
    keep = max(1, max_tokens // 4)
    truncated = tokenizer.decode(
        tokenizer.encode(heading, add_special_tokens=False)[:keep],
        skip_special_tokens=True,
    ).strip()
    # +1 for the ellipsis token.
    return f"{truncated} …", max(1, max_tokens - keep - 1)


def _collect_sections(pages: Sequence[ParsedPage]) -> list[_Section]:
    sections: list[_Section] = []
    heading = ""
    heading_page = 0
    blocks: list[ParsedBlock] = []

    for page in pages:
        for block in page.blocks:
            if "garbled_arabic" in page.flags and not page.ocr_used:
                # Drop only the garbled-Arabic lines; readable English (or
                # readable Arabic) on the same page is still indexed.
                kept_lines = [
                    line for line in block.text.splitlines()
                    if line.strip() and not is_garbled_arabic_text(line)
                ]
                if not kept_lines:
                    continue
                if len(kept_lines) != len(block.text.splitlines()):
                    block = replace(block, text="\n".join(kept_lines))
            example_start = (
                not block.is_heading
                and bool(_WORKED_EXAMPLE_START.match(block.text))
            )
            if block.is_heading or example_start:
                new_heading = (
                    block.text.strip()
                    if block.is_heading
                    else block.text.splitlines()[0].strip()
                )
                if blocks:
                    sections.append(_Section(heading, tuple(blocks), heading_page))
                    heading, heading_page = new_heading, block.page_number
                    blocks = [] if block.is_heading else [block]
                elif heading:
                    # Consecutive headings accumulate instead of the earlier
                    # heading-only section vanishing.
                    heading = f"{heading} — {new_heading}"
                    blocks = [] if block.is_heading else [block]
                else:
                    heading, heading_page = new_heading, block.page_number
                    blocks = [] if block.is_heading else [block]
            else:
                blocks.append(block)
    if blocks or heading:
        sections.append(_Section(heading, tuple(blocks), heading_page))
    return sections


def _section_units(
    section: _Section,
    tokenizer: Tokenizer,
    count: Callable[[str], int],
    budget: int,
    overlap: int,
) -> list[_Unit]:
    units: list[_Unit] = []
    index = 0
    blocks = section.blocks
    while index < len(blocks):
        block = blocks[index]
        if not block.text.strip():
            index += 1
            continue
        if block.content_type == "table":
            table_blocks = [block]
            index += 1
            while index < len(blocks) and blocks[index].content_type == "table":
                table_blocks.append(blocks[index])
                index += 1
            lines = [
                (line, item.page_number)
                for item in table_blocks
                for line in item.text.splitlines()
                if line.strip()
            ]
            units.extend(_split_lines(lines, "table", tokenizer, count, budget))
        elif block.content_type == "code":
            lines = [
                (line, block.page_number)
                for line in block.text.splitlines()
                if line.strip()
            ]
            units.extend(_split_lines(lines, "code", tokenizer, count, budget))
            index += 1
        else:
            units.extend(_split_text(
                block.text, block.page_number, "text",
                tokenizer, count, budget=budget, overlap=overlap,
            ))
            index += 1
    return units


def _make_unit(
    text: str,
    page_number: int,
    content_type: str,
    count: Callable[[str], int],
    *,
    overlap_from_previous: bool = False,
    page_end: int | None = None,
) -> _Unit:
    return _Unit(
        text=text,
        page_number=page_number,
        content_type=content_type,
        overlap_from_previous=overlap_from_previous,
        page_end=page_end,
        token_count=count(text),
    )


def _split_text(
    text: str,
    page_number: int,
    content_type: str,
    tokenizer: Tokenizer,
    count: Callable[[str], int],
    *,
    budget: int,
    overlap: int,
) -> list[_Unit]:
    if count(text) <= budget:
        return [_make_unit(text, page_number, content_type, count)]
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    step = max(1, budget - overlap)
    result: list[_Unit] = []
    for start in range(0, len(token_ids), step):
        window = token_ids[start:start + budget]
        if not window:
            break
        piece = tokenizer.decode(window, skip_special_tokens=True).strip()
        if piece:
            result.append(_make_unit(
                piece, page_number, content_type, count,
                overlap_from_previous=bool(result),
            ))
        if start + budget >= len(token_ids):
            break
    return result


def _split_lines(
    lines: Sequence[tuple[str, int]],
    content_type: str,
    tokenizer: Tokenizer,
    count: Callable[[str], int],
    budget: int,
) -> list[_Unit]:
    """Pack code/table lines into units of at most ``budget`` tokens."""
    units: list[_Unit] = []
    current: list[tuple[str, int]] = []
    current_tokens = 0

    def flush() -> None:
        if not current:
            return
        text = "\n".join(line for line, _ in current)
        pages = [page for _, page in current]
        units.append(_make_unit(
            text, min(pages), content_type, count, page_end=max(pages),
        ))
        current.clear()

    for line, page in lines:
        line_tokens = count(line)
        if line_tokens > budget:
            flush()
            units.extend(_split_text(
                line, page, content_type, tokenizer, count,
                budget=budget, overlap=0,
            ))
            current_tokens = 0
            continue
        if current and current_tokens + line_tokens > budget:
            flush()
            current_tokens = 0
        current.append((line, page))
        current_tokens += line_tokens
    flush()
    return units


def _pack_units(
    units: Sequence[_Unit],
    heading: str,
    prepend: str,
    source_file: str,
    source_path: str,
    file_hash: str,
    tokenizer: Tokenizer,
    count: Callable[[str], int],
    budget: int,
    overlap_tokens: int,
    *,
    start_index: int,
) -> list[Chunk]:
    result: list[Chunk] = []
    current: list[_Unit] = []
    current_tokens = 0

    for unit in units:
        if current and current_tokens + unit.token_count > budget:
            completed = current
            result.append(_make_chunk(
                completed, heading, prepend, source_file, source_path,
                file_hash, start_index + len(result),
            ))
            if unit.overlap_from_previous or overlap_tokens == 0:
                carry: list[_Unit] = []
            else:
                carry = _overlap_units(completed, overlap_tokens, tokenizer, count)
                allowed = budget - unit.token_count
                carry = _trim_carry(carry, allowed, tokenizer, count) if allowed > 0 else []
            current = carry
            current_tokens = sum(item.token_count for item in current)
        current.append(unit)
        current_tokens += unit.token_count

    if current:
        result.append(_make_chunk(
            current, heading, prepend, source_file, source_path,
            file_hash, start_index + len(result),
        ))
    return result


def _overlap_units(
    units: Sequence[_Unit],
    overlap_tokens: int,
    tokenizer: Tokenizer,
    count: Callable[[str], int],
) -> list[_Unit]:
    """Tail of the completed chunk, spanning units, up to overlap_tokens."""
    if overlap_tokens <= 0:
        return []
    carry: list[_Unit] = []
    remaining = overlap_tokens
    for unit in reversed(units):
        if unit.content_type != "text" or remaining <= 0:
            break
        if unit.token_count <= remaining:
            carry.append(unit)
            remaining -= unit.token_count
        else:
            token_ids = tokenizer.encode(unit.text, add_special_tokens=False)
            tail = tokenizer.decode(
                token_ids[-remaining:], skip_special_tokens=True
            ).strip()
            if tail:
                carry.append(_make_unit(tail, unit.page_number, "text", count))
            remaining = 0
    carry.reverse()
    return carry


def _trim_carry(
    carry: list[_Unit],
    allowed: int,
    tokenizer: Tokenizer,
    count: Callable[[str], int],
) -> list[_Unit]:
    """Shrink overlap carry from the front so the next unit still fits."""
    total = sum(unit.token_count for unit in carry)
    while carry and total > allowed:
        first = carry[0]
        excess = total - allowed
        if first.token_count <= excess:
            total -= first.token_count
            carry.pop(0)
        else:
            token_ids = tokenizer.encode(first.text, add_special_tokens=False)
            kept = tokenizer.decode(
                token_ids[excess:], skip_special_tokens=True
            ).strip()
            if kept:
                carry[0] = _make_unit(kept, first.page_number, "text", count)
                total = sum(unit.token_count for unit in carry)
            else:
                total -= first.token_count
                carry.pop(0)
    return carry


def _make_chunk(
    units: Sequence[_Unit],
    heading: str,
    prepend: str,
    source_file: str,
    source_path: str,
    file_hash: str,
    chunk_index: int,
) -> Chunk:
    content = "\n\n".join(unit.text.strip() for unit in units if unit.text.strip())
    if prepend and not content.startswith(heading) and not content.startswith(prepend):
        content = f"{prepend}\n\n{content}"
    kinds = {unit.content_type for unit in units}
    content_type = next(iter(kinds)) if len(kinds) == 1 else "text"
    page_numbers = tuple(sorted({
        page_number
        for unit in units
        for page_number in range(
            unit.page_number,
            (unit.page_end if unit.page_end is not None else unit.page_number) + 1,
        )
    }))
    return Chunk(
        text=content,
        source_file=source_file,
        file_hash=file_hash,
        page_start=min(page_numbers),
        page_end=max(page_numbers),
        chunk_index=chunk_index,
        section_heading=heading,
        content_type=content_type,
        source_path=source_path,
        page_numbers=page_numbers,
    )


# --------------------------------------------------------------------------
# Index-config fingerprint (staleness) and collection handling
# --------------------------------------------------------------------------

def _index_config(config: Settings, enable_ocr: bool) -> dict[str, Any]:
    return {
        "schema": INDEX_SCHEMA_VERSION,
        "parser_version": PARSER_VERSION,
        "embedding_model": config.embedding_model,
        "embedding_prefixes": "e5" if is_e5_model(config.embedding_model) else "",
        "chunk_max_tokens": config.chunk_max_tokens,
        "chunk_overlap_tokens": config.chunk_overlap_tokens,
        "ocr_enabled": bool(enable_ocr),
        "ocr_languages": config.ocr_languages if enable_ocr else "",
        "hnsw_space": "cosine",
    }


def _config_fingerprint(config: Settings, enable_ocr: bool) -> str:
    payload = json.dumps(_index_config(config, enable_ocr), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _metadata_is_current(
    metadata: dict[str, Any] | None,
    *,
    file_hash: str,
    fingerprint: str,
    embedding_model: str,
) -> bool:
    return bool(
        metadata
        and metadata.get("file_hash") == file_hash
        and metadata.get("index_config") == fingerprint
        and metadata.get("embedding_model") == embedding_model
    )


def _pages_from_metadata(metadatas: Sequence[dict[str, Any] | None]) -> tuple[int, ...]:
    pages: set[int] = set()
    for metadata in metadatas:
        if not metadata:
            continue
        recorded = str(metadata.get("page_numbers") or "")
        if recorded:
            pages.update(
                int(part) for part in recorded.split(",") if part.strip().isdigit()
            )
        else:
            start = int(metadata.get("page_start", 0) or 0)
            end = int(metadata.get("page_end", start) or start)
            pages.update(range(start, end + 1))
    return tuple(sorted(page for page in pages if page > 0))


# Bounded LRU caches: every browser session has its own Chroma directory,
# so an unbounded cache would accumulate one PersistentClient (open files,
# memory) per visitor forever on a long-lived server.  Evicted clients are
# closed best-effort; a session that returns simply reopens its index.
_CLIENT_CACHE: OrderedDict[str, Any] = OrderedDict()
_COLLECTION_CACHE: OrderedDict[tuple[str, str], Any] = OrderedDict()
_CACHE_LOCK = threading.Lock()
_CLIENT_CACHE_MAX = 32
_COLLECTION_CACHE_MAX = 64


def _close_quietly(client: Any) -> None:
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 - eviction must never raise
            logger.debug("Closing evicted Chroma client failed", exc_info=True)


def clear_chroma_client_cache() -> None:
    """Drop cached Chroma clients/collections (tests, deleted index dirs)."""
    with _CACHE_LOCK:
        clients = list(_CLIENT_CACHE.values())
        _CLIENT_CACHE.clear()
        _COLLECTION_CACHE.clear()
    for client in clients:
        _close_quietly(client)


def _get_chroma_client(chroma_dir: Path) -> Any:
    """One shared PersistentClient per directory, created thread-safely."""
    key = str(Path(chroma_dir).expanduser().resolve())
    with _CACHE_LOCK:
        client = _CLIENT_CACHE.get(key)
        if client is not None:
            _CLIENT_CACHE.move_to_end(key)
            return client
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError as exc:
            raise IngestionError(
                "Indexing requires chromadb. Install the pinned project requirements."
            ) from exc
        Path(key).mkdir(parents=True, exist_ok=True)
        try:
            client = chromadb.PersistentClient(
                path=key,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            raise IngestionError(f"Unable to open the Chroma index: {exc}") from exc
        _CLIENT_CACHE[key] = client
        evicted = []
        while len(_CLIENT_CACHE) > _CLIENT_CACHE_MAX:
            evicted_key, evicted_client = _CLIENT_CACHE.popitem(last=False)
            evicted.append(evicted_client)
            for cache_key in [
                item for item in _COLLECTION_CACHE if item[0] == evicted_key
            ]:
                del _COLLECTION_CACHE[cache_key]
        # Close outside the lock would race with a concurrent reopen of the
        # same directory; closing under the lock is brief and safe.
        for evicted_client in evicted:
            _close_quietly(evicted_client)
        return client


def open_collection(
    settings: Settings,
    *,
    collection_name: str | None = None,
    chroma_dir: str | Path | None = None,
) -> Any:
    """Open (creating if needed) the collection via the shared client.

    ``collection_name`` / ``chroma_dir`` override the settings so callers can
    isolate sessions/users without mutating global config. An existing
    collection whose recorded hnsw space is not cosine is rejected loudly:
    similarity math elsewhere assumes cosine distances.
    """
    name = collection_name or settings.collection_name
    directory = Path(chroma_dir).expanduser() if chroma_dir else settings.chroma_dir
    cache_key = (str(directory.resolve()), name)
    with _CACHE_LOCK:
        cached = _COLLECTION_CACHE.get(cache_key)
        if cached is not None:
            _COLLECTION_CACHE.move_to_end(cache_key)
            return cached

    client = _get_chroma_client(directory)
    creation_metadata = {
        "hnsw:space": "cosine",
        "embedding_model": settings.embedding_model,
        "chunk_max_tokens": settings.chunk_max_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        "index_schema": INDEX_SCHEMA_VERSION,
    }
    try:
        if hasattr(client, "get_collection") and hasattr(client, "create_collection"):
            try:
                collection = client.get_collection(name=name)
            except Exception:  # chromadb raises varied not-found types
                collection = client.create_collection(
                    name=name, metadata=creation_metadata
                )
        else:
            collection = client.get_or_create_collection(
                name=name, metadata=creation_metadata
            )
    except (OSError, ValueError, RuntimeError) as exc:
        raise IngestionError(f"Unable to open the Chroma index: {exc}") from exc

    metadata = getattr(collection, "metadata", None) or {}
    space = metadata.get("hnsw:space")
    if space is not None and space != "cosine":
        raise IngestionError(
            f"Chroma collection {name!r} uses hnsw space {space!r}, but this "
            "app requires 'cosine'. Use a different collection name or "
            "Chroma directory, or delete the existing collection."
        )
    # Index-version counter: ingestion bumps it on every index/delete so
    # retrieval can cache the corpus against the version instead of
    # pulling and hashing every document on every question.  In-process
    # only; external writers are not observed (documented in README).
    try:
        if not isinstance(
            getattr(collection, "_academic_rag_version", None), int
        ):
            collection._academic_rag_version = 0
    except Exception:  # noqa: BLE001 - versioning is an optimization
        pass
    with _CACHE_LOCK:
        _COLLECTION_CACHE[cache_key] = collection
        while len(_COLLECTION_CACHE) > _COLLECTION_CACHE_MAX:
            _COLLECTION_CACHE.popitem(last=False)
    return collection


# Backwards-compatible private alias (older imports/tests).
_open_collection = open_collection


def forget_chroma_dir(chroma_dir: str | Path) -> None:
    """Evict and close the cached client/collections for one directory.

    Used by stale-session cleanup before the directory is deleted, so no
    open client keeps files locked or resurrects the folder.
    """
    key = str(Path(chroma_dir).expanduser().resolve())
    with _CACHE_LOCK:
        client = _CLIENT_CACHE.pop(key, None)
        for cache_key in [item for item in _COLLECTION_CACHE if item[0] == key]:
            del _COLLECTION_CACHE[cache_key]
    if client is not None:
        _close_quietly(client)


def bump_index_version(collection: Any) -> None:
    """Mark a collection's contents as changed (see open_collection)."""
    try:
        current = getattr(collection, "_academic_rag_version", None)
        collection._academic_rag_version = (
            current + 1 if isinstance(current, int) else 1
        )
    except Exception:  # noqa: BLE001 - versioning is an optimization
        pass


def _check_collection_model(collection: Any, config: Settings) -> None:
    """Fail clearly instead of mixing vectors from two embedding models."""
    metadata = getattr(collection, "metadata", None) or {}
    recorded = metadata.get("embedding_model")
    if recorded and recorded != config.embedding_model:
        raise IngestionError(
            f"This index was built with embedding model {recorded!r}, but the "
            f"configured model is {config.embedding_model!r}. Mixing models "
            "in one collection corrupts retrieval. Use a different "
            "collection name / Chroma directory for the new model, or delete "
            "the existing collection and re-index."
        )


def _existing_dimension(collection: Any) -> int | None:
    try:
        result = collection.get(include=["embeddings"], limit=1)
    except (TypeError, ValueError, RuntimeError):
        return None
    embeddings = result.get("embeddings") if isinstance(result, dict) else None
    if embeddings is None or len(embeddings) == 0:
        return None
    first = embeddings[0]
    return len(first) if first is not None else None


def _collection_metadata_updates(
    config: Settings,
    *,
    dimension: int,
    fingerprint: str,
) -> dict[str, Any]:
    """Collection-level model/fingerprint record, written at commit time."""
    return {
        "embedding_model": config.embedding_model,
        "embedding_dimension": dimension,
        "chunk_max_tokens": config.chunk_max_tokens,
        "chunk_overlap_tokens": config.chunk_overlap_tokens,
        "index_config": fingerprint,
        "index_schema": INDEX_SCHEMA_VERSION,
    }

def _collection_get(collection: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        result = collection.get(**kwargs)
    except (OSError, ValueError, RuntimeError) as exc:
        raise IngestionError(f"Unable to read the index: {exc}") from exc
    return result if isinstance(result, dict) else {}


def _delete_ids(collection: Any, ids: Sequence[str]) -> None:
    """Delete records in bounded batches; failures raise IngestionError."""
    unique_ids = list(dict.fromkeys(ids))
    for start in range(0, len(unique_ids), _UPSERT_BATCH_SIZE):
        batch = unique_ids[start:start + _UPSERT_BATCH_SIZE]
        try:
            collection.delete(ids=batch)
        except (OSError, ValueError, RuntimeError) as exc:
            raise IngestionError(f"Unable to delete index records: {exc}") from exc


def _delete_ids_best_effort(
    collection: Any, ids: Sequence[str], *, what: str
) -> bool:
    """Delete invisible records (staging/stale); never fail the ingest.

    Leftovers are invisible to retrieval and reconciled by the next
    ingest/delete of the file, so a cleanup failure must not turn a
    committed index into an error (the UI would delete the PDF while the
    index references it).
    """
    if not ids:
        return True
    try:
        _delete_ids(collection, ids)
    except IngestionError:
        logger.warning(
            "Could not delete %s (%d record(s)); they stay invisible and "
            "will be reconciled on the next ingest/delete of the file.",
            what,
            len(set(ids)),
            exc_info=True,
        )
        return False
    return True


def _modify_collection_metadata(
    collection: Any, updates: dict[str, Any], *, remove_keys: Sequence[str] = ()
) -> None:
    """Merge updates into collection metadata under the metadata lock.

    Re-reading inside the lock keeps concurrent commits for different
    files in this process from clobbering each other's pointer entries.
    Failures raise IngestionError: a generation must not become active
    when its commit write did not succeed.
    """
    modify = getattr(collection, "modify", None)
    if not callable(modify):
        raise IngestionError(
            "This index collection does not support metadata updates, so "
            "an index generation cannot be committed atomically."
        )
    with _COLLECTION_METADATA_LOCK:
        metadata = dict(getattr(collection, "metadata", None) or {})
        metadata.update(updates)
        for key in remove_keys:
            metadata.pop(key, None)
        # Real chromadb rejects modify() payloads containing hnsw:*
        # creation settings -- even with their unchanged values ("Changing
        # the distance function ... is not supported").  Send only mutable
        # metadata; hnsw configuration stays as created.  The local view
        # below still preserves it for space checks in this process.
        mutable_metadata = {
            key: value
            for key, value in metadata.items()
            if not key.startswith("hnsw:")
        }
        try:
            modify(metadata=mutable_metadata)
        except (OSError, ValueError, RuntimeError) as exc:
            raise IngestionError(
                f"Unable to record collection metadata: {exc}"
            ) from exc
        # Keep the local view in sync even if this Chroma version's
        # modify() does not refresh collection.metadata itself; pointer
        # visibility in this process must not depend on that detail.
        try:
            collection.metadata = dict(metadata)
        except Exception:  # noqa: BLE001 - best-effort local sync
            logger.debug("Could not sync local collection metadata", exc_info=True)


def _activate_generation(
    collection: Any,
    *,
    source_path: str,
    generation_id: str,
    metadata_updates: dict[str, Any] | None = None,
) -> None:
    """Commit a staged generation: flip its pointer in one metadata write.

    The collection-level model/fingerprint record rides along in the
    same modify(), so the new generation becomes active only when that
    record was written too -- both, or neither.
    """
    updates = dict(metadata_updates or {})
    updates[_active_generation_key(source_path)] = generation_id
    _modify_collection_metadata(collection, updates)


def _clear_active_generation(collection: Any, source_path: str) -> bool:
    """Remove a file's pointer entry; True when one was present."""
    key = _active_generation_key(source_path)
    if key not in (getattr(collection, "metadata", None) or {}):
        return False
    if not callable(getattr(collection, "modify", None)):
        # Degraded collection-like object: the stale pointer names a
        # generation whose records are gone, so it stays inert and the
        # next ingest of the path flips it.
        logger.warning(
            "Cannot clear active-generation pointer for %s: collection "
            "has no modify().",
            Path(source_path).name,
        )
        return False
    _modify_collection_metadata(collection, {}, remove_keys=[key])
    return True

# --------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------

def ingest_pdf(
    pdf_path: str | Path,
    *,
    enable_ocr: bool = False,
    settings: Settings | None = None,
    display_name: str | None = None,
    progress_callback: ProgressCallback | None = None,
    tokenizer: Tokenizer | None = None,
    embedding_model: Any | None = None,
    collection_name: str | None = None,
    chroma_dir: str | Path | None = None,
) -> FileIngestionSummary:
    """Parse, chunk, and persist one PDF to Chroma, replacing changed contents.

    Per-session isolation: pass ``collection_name`` and/or ``chroma_dir`` to
    keep one user's index separate from another's (defaults come from
    settings). Hash-skip only applies when the file *and* the chunking/OCR/
    embedding configuration are unchanged.  Indexing is atomic: a failure
    leaves the previous generation (or no records, for a new file)
    intact; see the generation design note above.
    """
    config = settings or get_settings()
    lock = _file_lock(
        config,
        collection_name=collection_name,
        chroma_dir=chroma_dir,
        source_path=str(Path(pdf_path).expanduser().resolve()),
    )
    with lock:
        return _ingest_pdf_locked(
            pdf_path,
            enable_ocr=enable_ocr,
            settings=config,
            display_name=display_name,
            progress_callback=progress_callback,
            tokenizer=tokenizer,
            embedding_model=embedding_model,
            collection_name=collection_name,
            chroma_dir=chroma_dir,
        )


def _ingest_pdf_locked(
    pdf_path: str | Path,
    *,
    enable_ocr: bool = False,
    settings: Settings | None = None,
    display_name: str | None = None,
    progress_callback: ProgressCallback | None = None,
    tokenizer: Tokenizer | None = None,
    embedding_model: Any | None = None,
    collection_name: str | None = None,
    chroma_dir: str | Path | None = None,
) -> FileIngestionSummary:
    config = settings or get_settings()
    path = Path(pdf_path).expanduser()
    source_name = display_name or path.name
    summary = FileIngestionSummary(source_file=source_name)
    if not path.is_file():
        summary.status = "error"
        summary.message_code = "missing_file"
        summary.message = f"PDF file does not exist: {path.name}"
        return summary

    try:
        file_hash = _sha256_file(path)
        summary.file_hash = file_hash
        source_path = str(path.resolve())
        fingerprint = _config_fingerprint(config, enable_ocr)
        if collection_name is None and chroma_dir is None:
            collection = open_collection(config)
        else:
            collection = open_collection(
                config, collection_name=collection_name, chroma_dir=chroma_dir
            )
        _check_collection_model(collection, config)

        existing = _collection_get(
            collection,
            where={"source_path": source_path},
            include=["metadatas"],
        )
        existing_metadata = existing.get("metadatas") or []
        existing_ids = existing.get("ids") or []

        # Per-file active-generation pointers live in collection metadata.
        active_generations = active_generation_map(
            getattr(collection, "metadata", None)
        )
        active_ids: list[str] = []
        active_metadata: list[dict[str, Any]] = []
        stale_ids: list[str] = []
        for record_id, metadata in zip(existing_ids, existing_metadata):
            if is_active_chunk_metadata(metadata, active_generations):
                active_ids.append(record_id)
                active_metadata.append(metadata or {})
            else:
                # Staging/superseded chunks: invisible already, safe to
                # reconcile away before doing any work (a later failure
                # still leaves the active index intact).
                stale_ids.append(record_id)
        if stale_ids and _delete_ids_best_effort(
            collection, stale_ids, what="stale index records"
        ):
            # Active corpus unchanged, but retrieval caches the inactive
            # record count for dense oversampling; keep it accurate.
            bump_index_version(collection)

        same_hash = _collection_get(
            collection,
            where={"file_hash": file_hash},
            include=["metadatas"],
        )
        same_hash_ids = same_hash.get("ids") or []
        same_hash_metadata = same_hash.get("metadatas") or []
        # Active copies of this content under other paths, grouped by
        # path.  Inactive (staging/superseded) copies are that file's
        # leftovers and are reconciled on its own ingest/delete.
        duplicate_groups: dict[str, tuple[list[str], list[dict[str, Any]]]] = {}
        for chunk_id, metadata in zip(same_hash_ids, same_hash_metadata):
            if not metadata:
                continue
            other_path = str(metadata.get("source_path") or "")
            if not other_path or other_path == source_path:
                continue
            if not is_active_chunk_metadata(metadata, active_generations):
                continue
            group_ids, group_metadata = duplicate_groups.setdefault(
                other_path, ([], [])
            )
            group_ids.append(chunk_id)
            group_metadata.append(metadata)
        duplicate_ids = [
            chunk_id
            for group_ids, _ in duplicate_groups.values()
            for chunk_id in group_ids
        ]

        def _is_current(ids: list, metadatas: list) -> bool:
            if not ids or len(metadatas) != len(ids):
                return False
            if not all(
                _metadata_is_current(
                    metadata,
                    file_hash=file_hash,
                    fingerprint=fingerprint,
                    embedding_model=config.embedding_model,
                )
                for metadata in metadatas
            ):
                return False
            recorded_count = (metadatas[0] or {}).get("chunk_count")
            # A manually deleted chunk must not be masked by hash-skip.
            return recorded_count is not None and int(recorded_count) == len(ids)

        if _is_current(active_ids, active_metadata):
            # Reconcile a crash leftover: this file committed but the
            # duplicate copy under another path was never removed.  The
            # other path's pointer is left in place (now naming an empty
            # generation) so its stale records stay invisible.
            if duplicate_ids and _delete_ids_best_effort(
                collection, duplicate_ids, what="duplicate index records"
            ):
                bump_index_version(collection)
            indexed_pages = _pages_from_metadata(active_metadata)
            summary.page_count = int(
                (active_metadata[0] or {}).get("page_count") or len(indexed_pages)
            )
            summary.pages_indexed = len(indexed_pages)
            summary.indexed_page_numbers = indexed_pages
            summary.chunks_indexed = len(active_ids)
            summary.status = "skipped"
            summary.message_code = "already_indexed"
            summary.message = "This exact file version is already indexed."
            return summary

        current_duplicate = next(
            (
                (group_ids, group_metadata)
                for group_ids, group_metadata in duplicate_groups.values()
                if _is_current(group_ids, group_metadata)
            ),
            None,
        )
        if not active_ids and current_duplicate is not None:
            duplicate_group_ids, duplicate_group_metadata = current_duplicate
            indexed_pages = _pages_from_metadata(duplicate_group_metadata)
            summary.page_count = int(
                (duplicate_group_metadata[0] or {}).get("page_count")
                or len(indexed_pages)
            )
            summary.pages_indexed = len(indexed_pages)
            summary.indexed_page_numbers = indexed_pages
            summary.chunks_indexed = len(duplicate_group_ids)
            summary.status = "skipped"
            summary.message_code = "duplicate"
            other_name = (duplicate_group_metadata[0] or {}).get(
                "source_file", "another file"
            )
            summary.message_params = {"other_name": str(other_name)}
            summary.message = (
                f"Identical content is already indexed as {other_name!r}; "
                "not duplicating it."
            )
            return summary

        parser_progress = None
        if progress_callback is not None:
            def parser_progress(event: Any) -> None:
                progress_callback(
                    ProgressEvent(
                        source_file=source_name,
                        stage="parsing",
                        current=event.current_page,
                        total=event.total_pages,
                        message=event.message,
                    )
                )
        pages = parse_pdf(
            path,
            enable_ocr=enable_ocr,
            settings=config,
            progress_callback=parser_progress,
        )
        summary.page_count = len(pages)
        summary.pages_ocr = sum(page.ocr_used for page in pages)
        summary.flags = {
            page.page_number: list(page.flags) for page in pages if page.flags
        }
        summary.flagged_page_numbers = tuple(
            page.page_number
            for page in pages
            if any(flag != "ocr" for flag in page.flags)
        )
        summary.pages_flagged = len(summary.flagged_page_numbers)

        active_tokenizer = (
            tokenizer
            if tokenizer is not None
            else load_bge_tokenizer(config.embedding_model)
        )
        chunks = chunk_pages(
            pages,
            source_file=source_name,
            source_path=source_path,
            file_hash=file_hash,
            tokenizer=active_tokenizer,
            max_tokens=config.chunk_max_tokens,
            overlap_tokens=config.chunk_overlap_tokens,
        )
        # Stage under a fresh generation, commit by flipping the pointer
        # only after every batch and the collection metadata succeeded,
        # then remove the previous generation.  Any failure before the
        # flip rolls back the staging records and leaves the previous
        # index (or no index, for a new file) exactly as it was, so an
        # error summary never leaves records referencing a PDF the UI
        # is about to delete.
        generation_id = uuid.uuid4().hex
        chunks = [
            replace(chunk, generation_id=generation_id) for chunk in chunks
        ]
        staged_ids: list[str] = []
        committed = False
        try:
            if chunks:
                model = (
                    embedding_model
                    if embedding_model is not None
                    else load_embedding_model(
                        config.embedding_model,
                        config.embedding_device,
                        config.chunk_max_tokens,
                    )
                )
                dimension = _encode_and_upsert(
                    collection,
                    chunks,
                    model,
                    config,
                    extra_metadata={
                        "embedding_model": config.embedding_model,
                        "index_config": fingerprint,
                        "chunk_count": len(chunks),
                        "page_count": summary.page_count,
                        "chunk_max_tokens": config.chunk_max_tokens,
                        "chunk_overlap_tokens": config.chunk_overlap_tokens,
                        "ocr_enabled": int(bool(enable_ocr)),
                    },
                    attempted_ids=staged_ids,
                )
                # Commit: collection metadata record + pointer flip in
                # one modify(), after every staging batch succeeded.
                _activate_generation(
                    collection,
                    source_path=source_path,
                    generation_id=generation_id,
                    metadata_updates=_collection_metadata_updates(
                        config, dimension=dimension, fingerprint=fingerprint
                    ),
                )
                committed = True
            elif active_ids:
                # The file now has no usable text: atomically replace the
                # active generation with an empty one instead of deleting
                # records in place.
                _activate_generation(
                    collection,
                    source_path=source_path,
                    generation_id=generation_id,
                )
                committed = True
        except BaseException:
            if not committed:
                _delete_ids_best_effort(
                    collection, staged_ids, what="staging index records"
                )
            raise

        if committed:
            # Previous generation and any stale leftovers whose early
            # cleanup failed.  Same content under another path: the copy
            # just committed replaces it instead of duplicating content;
            # that path's pointer stays, naming a now-empty generation,
            # so its remaining records stay invisible.
            cleanup_ids = list(existing_ids)
            if chunks:
                cleanup_ids.extend(duplicate_ids)
            _delete_ids_best_effort(
                collection, cleanup_ids, what="superseded index records"
            )
            bump_index_version(collection)

        indexed_pages = tuple(sorted({
            page for chunk in chunks for page in chunk.page_numbers
        }))
        summary.indexed_page_numbers = indexed_pages
        summary.pages_indexed = len(indexed_pages)
        summary.pages_skipped = max(0, summary.page_count - summary.pages_indexed)
        summary.chunks_indexed = len(chunks)
        summary.partial = bool(chunks) and bool(
            summary.pages_flagged or summary.pages_skipped
        )
        summary.status = "indexed" if chunks else "indexed_empty"
        summary.message_code = "indexed" if chunks else "empty_text"
        summary.message_params = {
            "chunks": len(chunks),
            "pages": len(indexed_pages),
            "flagged": summary.pages_flagged,
            "skipped": summary.pages_skipped,
            "partial": summary.partial,
        }
        summary.message = (
            f"Indexed {len(chunks)} chunks from {len(indexed_pages)} pages."
            if chunks
            else "No usable text was found; no chunks were indexed."
        )
        if summary.partial:
            summary.message += (
                f" {summary.pages_flagged} page(s) flagged, "
                f"{summary.pages_skipped} page(s) without indexed text."
            )
        if progress_callback is not None:
            try:
                progress_callback(
                    ProgressEvent(
                        source_file=source_name,
                        stage="indexing",
                        current=len(chunks),
                        total=len(chunks),
                        message=summary.message,
                    )
                )
            except Exception:  # noqa: BLE001 - progress must not fail a commit
                # The generation is already committed; letting a UI
                # callback failure escape would make the caller treat
                # this as a failed upload and delete the PDF while the
                # index references it.
                logger.warning("Ingestion progress callback failed", exc_info=True)
        return summary
    except (PDFParseError, IngestionError, OSError, ValueError) as exc:
        # Full detail (with traceback) stays in the server log; the UI
        # renders localized text from message_code, never str(exc), which
        # can contain server filesystem paths.
        logger.exception("Failed to ingest %s", path.name)
        summary.status = "error"
        summary.message_code = str(getattr(exc, "code", "") or "failed")
        summary.message_params = dict(getattr(exc, "params", {}) or {})
        summary.message = str(exc)
        return summary


def _encode_and_upsert(
    collection: Any,
    chunks: Sequence[Chunk],
    model: Any,
    config: Settings,
    *,
    extra_metadata: dict[str, Any],
    attempted_ids: list[str] | None = None,
) -> int:
    """Encode and upsert staging chunks in bounded batches.

    Returns the embedding dimension.  IDs are appended to
    ``attempted_ids`` *before* each upsert call so the caller can roll
    back the whole staging generation even if an upsert fails after
    partially applying its batch (deleting a never-written ID is a
    no-op in Chroma).
    """
    existing_dimension = _existing_dimension(collection)
    dimension: int | None = None
    for start in range(0, len(chunks), _ENCODE_BATCH_SIZE):
        batch = chunks[start:start + _ENCODE_BATCH_SIZE]
        try:
            embeddings = model.encode(
                prefix_passage_texts(
                    [chunk.text for chunk in batch], config.embedding_model
                ),
                batch_size=config.embedding_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise IngestionError(f"Unable to encode chunks: {exc}") from exc
        vectors = embeddings.tolist() if hasattr(embeddings, "tolist") else list(embeddings)
        if len(vectors) != len(batch):
            raise IngestionError(
                f"Embedding model returned {len(vectors)} vectors for "
                f"{len(batch)} chunks."
            )
        batch_dimension = len(vectors[0]) if vectors else 0
        if any(len(vector) != batch_dimension for vector in vectors):
            raise IngestionError("Embedding model returned inconsistent dimensions.")
        if dimension is None:
            dimension = batch_dimension
            if existing_dimension is not None and existing_dimension != dimension:
                raise IngestionError(
                    f"This index holds {existing_dimension}-dimensional "
                    f"vectors, but embedding model {config.embedding_model!r} "
                    f"produces {dimension}-dimensional vectors. Use a "
                    "different collection name / Chroma directory for the "
                    "new model, or delete the existing collection and "
                    "re-index.",
                    code="embedding_mismatch",
                )
        elif batch_dimension != dimension:
            raise IngestionError("Embedding model returned inconsistent dimensions.")
        metadatas = [
            {**chunk.chroma_metadata(), **extra_metadata} for chunk in batch
        ]
        for upsert_start in range(0, len(batch), _UPSERT_BATCH_SIZE):
            end = upsert_start + _UPSERT_BATCH_SIZE
            if attempted_ids is not None:
                attempted_ids.extend(
                    chunk.chunk_id for chunk in batch[upsert_start:end]
                )
            try:
                collection.upsert(
                    ids=[chunk.chunk_id for chunk in batch[upsert_start:end]],
                    documents=[chunk.text for chunk in batch[upsert_start:end]],
                    metadatas=metadatas[upsert_start:end],
                    embeddings=vectors[upsert_start:end],
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise IngestionError(f"Unable to store chunks: {exc}") from exc
    return dimension or 0


def ingest_files(
    pdf_paths: Sequence[str | Path],
    *,
    enable_ocr: bool = False,
    settings: Settings | None = None,
    progress_callback: ProgressCallback | None = None,
    collection_name: str | None = None,
    chroma_dir: str | Path | None = None,
) -> IngestionSummary:
    config = settings or get_settings()
    summaries: list[FileIngestionSummary] = []
    total = len(pdf_paths)
    for index, pdf_path in enumerate(pdf_paths, start=1):
        if progress_callback is not None:
            progress_callback(
                ProgressEvent(
                    source_file=Path(pdf_path).name,
                    stage="file",
                    current=index,
                    total=total,
                    message=f"Processing file {index} of {total}",
                )
            )
        summaries.append(
            ingest_pdf(
                pdf_path,
                enable_ocr=enable_ocr,
                settings=config,
                progress_callback=progress_callback,
                collection_name=collection_name,
                chroma_dir=chroma_dir,
            )
        )
    return IngestionSummary(files=summaries)


def list_indexed_files(
    settings: Settings | None = None,
    *,
    collection_name: str | None = None,
    chroma_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    config = settings or get_settings()
    if collection_name is None and chroma_dir is None:
        collection = open_collection(config)
    else:
        collection = open_collection(
            config, collection_name=collection_name, chroma_dir=chroma_dir
        )
    result = _collection_get(collection, include=["metadatas"])
    # Only the active generation of each file is listed: staging or
    # superseded leftovers must not inflate counts or resurrect a file
    # whose active generation is empty.
    _, _, active_metadatas = filter_active_records(
        result.get("ids") or [],
        None,
        result.get("metadatas") or [],
        getattr(collection, "metadata", None),
    )
    grouped: dict[str, dict[str, Any]] = {}
    page_sets: dict[str, set[int]] = {}
    for metadata in active_metadatas:
        if not metadata:
            continue
        source_path = str(metadata.get("source_path", ""))
        record = grouped.setdefault(
            source_path,
            {
                "source_file": str(metadata.get("source_file", "")),
                "source_path": source_path,
                "file_hash": str(metadata.get("file_hash", "")),
                "embedding_model": str(metadata.get("embedding_model", "")),
                "chunks": 0,
                "pages": 0,
                "page_numbers": [],
            },
        )
        record["chunks"] += 1
        # Distinct indexed pages, not merely the largest page_end seen.
        page_sets.setdefault(source_path, set()).update(
            _pages_from_metadata([metadata])
        )
    for source_path, record in grouped.items():
        pages = sorted(page_sets.get(source_path, set()))
        record["pages"] = len(pages)
        record["page_numbers"] = pages
    return sorted(grouped.values(), key=lambda item: item["source_file"].casefold())


def delete_indexed_file(
    source_path: str,
    settings: Settings | None = None,
    *,
    collection_name: str | None = None,
    chroma_dir: str | Path | None = None,
) -> None:
    """Delete every generation of one file plus its pointer entry."""
    config = settings or get_settings()
    lock = _file_lock(
        config,
        collection_name=collection_name,
        chroma_dir=chroma_dir,
        source_path=str(Path(source_path).expanduser().resolve()),
    )
    with lock:
        _delete_indexed_file_locked(
            source_path,
            config,
            collection_name=collection_name,
            chroma_dir=chroma_dir,
        )


def _delete_indexed_file_locked(
    source_path: str,
    settings: Settings | None = None,
    *,
    collection_name: str | None = None,
    chroma_dir: str | Path | None = None,
) -> None:
    config = settings or get_settings()
    if collection_name is None and chroma_dir is None:
        collection = open_collection(config)
    else:
        collection = open_collection(
            config, collection_name=collection_name, chroma_dir=chroma_dir
        )
    result = _collection_get(
        collection,
        where={"source_path": str(Path(source_path).resolve())},
        include=["metadatas"],
    )
    ids = result.get("ids") or []
    # Remove every generation of the file (active, staging, superseded,
    # legacy), then its pointer entry.  The pointer goes last: if
    # deletion fails or crashes midway, it still names the active
    # generation, so no stale/legacy records become visible again, and
    # the caller (which unlinks the PDF only after this returns) can
    # simply retry the delete.  The pointer is cleared even when no
    # records remain (e.g. an empty active generation).
    _delete_ids(collection, ids)
    pointer_removed = _clear_active_generation(
        collection, str(Path(source_path).resolve())
    )
    if ids or pointer_removed:
        bump_index_version(collection)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as file_handle:
            for block in iter(lambda: file_handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise IngestionError(f"Unable to read {path.name}.") from exc
    return digest.hexdigest()
