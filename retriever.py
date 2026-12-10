from __future__ import annotations

import hashlib
import heapq
import logging
import math
import re
import threading
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

from config import Settings, get_settings
from ingestion import (
    IngestionError,
    filter_active_records,
    load_embedding_model,
    open_collection,
    prefix_query_text,
)


logger = logging.getLogger(__name__)

# BM25 cache: keyed by (collection identity, metadata filter, content
# fingerprint) so changed text under the same chunk IDs, or alternating file
# filters, never serve a stale/thrashed index.  A few entries are kept so
# switching between files reuses each file's index.  When the collection
# carries an index-version counter (bumped by ingestion on every
# index/delete), the whole corpus fetch is cached against that version
# instead of pulling and hashing every document on every question.
_BM25_CACHE: dict[tuple[Any, ...], tuple[Any, list[list[str]], Any]] = {}
_BM25_CACHE_LOCK = threading.Lock()
_BM25_CACHE_MAX_ENTRIES = 4
# Whole-corpus cache for collections carrying an index-version counter
# (see ingestion.open_collection): key -> (active ids, docs, metadatas,
# bm25, tokenized, collection, inactive record count in scope for dense
# oversampling).  Bounded like the BM25 cache.
_CORPUS_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_CORPUS_CACHE_MAX_ENTRIES = 4


class RetrievalError(RuntimeError):
    """Raised when retrieval cannot query or score the indexed materials."""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    dense_cosine_similarity: float
    rrf_score: float
    reranker_score: float | None = None


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    chunks: tuple[RetrievedChunk, ...]
    abstained: bool
    abstention_reason: str | None
    best_relevance_score: float | None
    score_type: str
    dense_best_cosine_similarity: float | None


# ---------------------------------------------------------------------------
# Follow-up rewriting (rule-based; no LLM call is involved)
# ---------------------------------------------------------------------------

# Strong pronoun cues: a reference to something only the conversation
# defines ("What does it return?").  "this"/"that" are weak cues: they are
# usually relative pronouns or determiners in standalone questions ("What
# is the algorithm that sorts in O(n log n)?"), so they only count near
# the start of the question, before "one", or in very short questions.
_EN_PRONOUN_CUES = {"it", "its", "them", "they", "these", "those"}
_EN_DEMONSTRATIVE_CUES = {"this", "that"}
# Bare elaboration requests are only contextual when the question is short
# and carries no topic of its own ("Explain more", "Give an example").
# Standalone questions that merely contain why/explain/example/more
# ("Why does gradient descent converge?", "Explain binary search with an
# example") must not be polluted with history.
_BARE_ELABORATION_RE = re.compile(
    r"^(why|explain( more| further| again)?|elaborate( more)?|"
    r"give (me )?(an? )?(another )?example|more( details| info)?|"
    r"اشرح( اكتر| أكثر| كمان)?|وضح( اكتر| أكثر)?|مثال( تاني| آخر)?|"
    r"ليه|لماذا|اكتر|أكثر|كمل)[?.!؟\s]*$"
)
_AR_DEMONSTRATIVE_CUES = {
    "ده", "دي", "دول", "ذلك", "تلك", "هذا", "هذه", "هؤلاء",
}
_AR_ORDINAL_CUES = {"الثاني", "التاني", "الثالث", "التالت", "الأول", "الاول"}
_FOLLOWUP_OPENERS = (
    "and ", "also ", "what about", "how about", "then ",
    "طيب", "وكمان", "وماذا عن", "وماذا", "ثم ", "وبعدين", "كمان ",
)


def _cue_in_words(words: list[str], cues: set[str], *, arabic: bool = False) -> bool:
    """Whole-word cue match over pre-tokenized words.

    Token-based matching means ده inside هدف or "that" inside "thatched"
    can never trigger; an attached Arabic و/ف prefix (وده، فده) still
    counts as the cue word.
    """
    for word in words:
        if word in cues:
            return True
        if arabic and len(word) > 1 and word[0] in "وف" and word[1:] in cues:
            return True
    return False


def rewrite_followup_query(
    question: str, history: Sequence[dict[str, str]], *, max_turns: int = 3
) -> str:
    """Add concise recent context to context-dependent follow-up questions.

    Rule-based (no LLM).  Triggers are deliberately tight: an explicit
    follow-up opener, a pronoun/demonstrative reference near the start of
    the question (roughly the first six words, or anywhere in a very
    short question), an ordinal reference in a short question, or a short
    bare elaboration request.  A pronoun buried later in a long,
    topic-bearing question ("What is the algorithm that sorts...?") does
    not glue the previous topic onto it.
    """
    current = question.strip()
    if not current or not history or max_turns <= 0:
        return current
    normalized = current.casefold()
    words = re.findall(r"\w+", normalized)
    short = len(words) <= 5
    very_short = len(words) <= 4
    head = words if very_short else words[:6]
    demonstrative_head = words if very_short else words[:3]
    demonstrative_one = any(
        words[index] in _EN_DEMONSTRATIVE_CUES
        and index + 1 < len(words)
        and words[index + 1] == "one"
        for index in range(min(len(words), 6))
    )
    is_contextual = (
        normalized.startswith(_FOLLOWUP_OPENERS)
        or _cue_in_words(head, _EN_PRONOUN_CUES)
        or _cue_in_words(demonstrative_head, _EN_DEMONSTRATIVE_CUES)
        or demonstrative_one
        or _cue_in_words(head, _AR_DEMONSTRATIVE_CUES, arabic=True)
        or _BARE_ELABORATION_RE.match(normalized) is not None
        or (short and _cue_in_words(words, _AR_ORDINAL_CUES, arabic=True))
        or (
            short
            and re.search(r"\b(second|third|first|last) one\b", normalized)
            is not None
        )
        or normalized in {"why?", "why", "ليه؟", "ليه", "ازاي؟", "إزاي؟"}
    )
    if not is_contextual:
        return current
    recent = history[-max_turns:]
    context_parts: list[str] = []
    for turn in recent:
        previous_question = str(turn.get("question", "")).strip()
        previous_answer = str(turn.get("answer", "")).strip()
        if previous_question:
            context_parts.append(f"Question: {previous_question[:300]}")
        if previous_answer:
            context_parts.append(f"Answer context: {previous_answer[:400]}")
    if not context_parts:
        return current
    return current + "\nRecent study context: " + "\n".join(context_parts)


# ---------------------------------------------------------------------------
# BM25 tokenization (Arabic-aware)
# ---------------------------------------------------------------------------

# Unicode word characters (letters/digits in any script, underscore
# excluded so snake_case splits into searchable parts), with internal
# separators kept for technical identifiers (node.js, 192.168.0.1) and a
# trailing ++/# for C++/C#.  Arabic punctuation (، ؟ ؛ « ») is not a word
# character, so it splits tokens instead of gluing to words.  Accented
# Latin (café) and Greek letters (α σ λ) survive as themselves.
_TOKEN_RE = re.compile(
    r"[^\W_]+(?:[./:#-][^\W_]+)*(?:\+\+|#)?",
    re.UNICODE,
)
_ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


def _ascii_fold(token: str) -> str:
    """café -> cafe, naïve -> naive (recall variant, indexed alongside)."""
    decomposed = unicodedata.normalize("NFKD", token)
    return "".join(
        character
        for character in decomposed
        if unicodedata.category(character) != "Mn"
    )


def tokenize_for_bm25(text: str) -> list[str]:
    """Normalize Arabic and retain technical identifiers as searchable tokens.

    Normalization folds ة/ه, ؤ/و, ئ/ي, ى/ي and hamza-on-alef variants, strips
    diacritics/tatweel, splits on Arabic punctuation, keeps ``C++``/``C#`` as
    single tokens, and emits an ال-prefix-stripped variant alongside the
    original token (الكتاب also indexed as كتاب) for lexical recall.
    Accented Latin and Greek letters are kept (café, α, σ, λ); an
    ASCII-folded variant (cafe) is emitted alongside accented tokens so
    unaccented queries still match.
    """
    # NFKC folds compatibility forms; the NFC pass recomposes accents so
    # café written as e + combining acute still tokenizes as one word.
    normalized = unicodedata.normalize(
        "NFC", unicodedata.normalize("NFKC", text).replace("\u0640", "")
    )
    characters: list[str] = []
    for character in normalized:
        if (
            unicodedata.category(character) == "Mn"
            and _is_arabic_codepoint(ord(character))
        ):
            continue
        characters.append(character)
    # casefold maps Σ -> σ; fold final sigma ς -> σ so word-final and
    # word-internal sigma match.
    normalized = "".join(characters).casefold().replace("ς", "σ")

    tokens: list[str] = []
    for token in _TOKEN_RE.findall(normalized):
        if any(_is_arabic_codepoint(ord(character)) for character in token):
            token = _normalize_arabic_token(token)
            if not token:
                continue
            tokens.append(token)
            stripped = _strip_arabic_prefix(token)
            if stripped and stripped != token:
                tokens.append(stripped)
        elif token:
            tokens.append(token)
            folded = _ascii_fold(token)
            if folded and folded != token:
                tokens.append(folded)
    return tokens


def _is_arabic_codepoint(codepoint: int) -> bool:
    return (
        0x0600 <= codepoint <= 0x06FF
        or 0x0750 <= codepoint <= 0x077F
        or 0x08A0 <= codepoint <= 0x08FF
        or 0xFB50 <= codepoint <= 0xFDFF
        or 0xFE70 <= codepoint <= 0xFEFF
    )


def _normalize_arabic_token(token: str) -> str:
    return (
        token.replace("\u0622", "\u0627")  # آ -> ا
        .replace("\u0623", "\u0627")  # أ -> ا
        .replace("\u0625", "\u0627")  # إ -> ا
        .replace("\u0671", "\u0627")  # ٱ -> ا
        .replace("\u0649", "\u064a")  # ى -> ي
        .replace("\u0629", "\u0647")  # ة -> ه
        .replace("\u0624", "\u0648")  # ؤ -> و
        .replace("\u0626", "\u064a")  # ئ -> ي
    )


def _strip_arabic_prefix(token: str) -> str | None:
    for prefix in _ARABIC_PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            return token[len(prefix):]
    return None


# Content-term stopwords for the lexical-coverage signal (not for BM25).
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "why", "how",
    "when", "where", "which", "who", "whom", "does", "do", "did", "can",
    "could", "explain", "describe", "define", "give", "example", "examples",
    "please", "in", "on", "of", "to", "for", "and", "or", "with", "between",
    "difference", "compare", "this", "that", "it", "its", "from", "by", "as",
    "at", "be", "been", "has", "have", "had", "will", "would", "should",
    "ما", "ماذا", "لماذا", "كيف", "متى", "اين", "أين", "هو", "هي", "في",
    "من", "الى", "إلى", "على", "عن", "ان", "أن", "إن", "هل", "اشرح",
    "وضح", "عرف", "اذكر", "قارن", "الفرق", "بين", "مثال", "امثله",
    "أمثلة", "ده", "دي", "ذلك", "هذا", "هذه", "مع", "او", "أو", "ثم",
}


def _content_terms(tokens: Sequence[str]) -> set[str]:
    return {
        token
        for token in tokens
        if token not in _STOPWORDS and (len(token) >= 2 or token in {"c++", "c#"})
    }


@lru_cache(maxsize=1)
def load_reranker_model(model_name: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RetrievalError(
            "Reranking requires sentence-transformers. Install the pinned requirements."
        ) from exc
    try:
        return CrossEncoder(model_name)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RetrievalError(f"Unable to load reranker {model_name!r}: {exc}") from exc


# ---------------------------------------------------------------------------
# Collection distance space
# ---------------------------------------------------------------------------


def _collection_space(collection: Any) -> str:
    """Return the collection's hnsw space, failing clearly on unknown spaces.

    ``get_or_create_collection(metadata={"hnsw:space": ...})`` silently keeps
    the original space of an existing collection, so the recorded metadata —
    not the requested value — decides how distances convert to similarity.
    Collections without recorded metadata (legacy/fakes) are assumed cosine,
    which is what this app creates.
    """
    metadata = getattr(collection, "metadata", None)
    if isinstance(metadata, dict):
        space = metadata.get("hnsw:space")
        if space is not None:
            space = str(space).strip().lower()
            if space in {"cosine", "l2", "ip"}:
                return space
            raise RetrievalError(
                f"Unsupported Chroma hnsw:space {space!r}; expected cosine, "
                "l2 or ip. Rebuild the index with a cosine collection."
            )
    return "cosine"


def _distance_to_similarity(distance: float, space: str) -> float:
    if space == "l2":
        # Chroma l2 distance is squared Euclidean; embeddings are normalized
        # at encode time, so cos = 1 - d/2 for unit vectors.
        similarity = 1.0 - distance / 2.0
    else:
        # cosine: d = 1 - cos; ip: d = 1 - dot (unit vectors => cos).
        similarity = 1.0 - distance
    return min(1.0, max(-1.0, similarity))


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def retrieve(
    query: str,
    *,
    settings: Settings | None = None,
    top_k: int | None = None,
    threshold: float | None = None,
    source_file: str | None = None,
    source_path: str | None = None,
    reranker_enabled: bool | None = None,
    reranker_threshold: float | None = None,
    embedding_model: Any | None = None,
    collection: Any | None = None,
    reranker: Any | None = None,
) -> RetrievalResult:
    """Retrieve with dense + BM25 RRF and abstain on a combined signal.

    The abstention gate combines dense cosine with lexical
    (BM25-side) query-term coverage, so an exact lexical match answers even
    when dense similarity is low.  Selected chunks must individually clear a
    relevance floor, so BM25-only chunks with no real match never pass
    through.  With the reranker on, its sigmoid score is gated against a
    separately calibrated threshold (``RERANKER_ABSTENTION_THRESHOLD``),
    not the dense threshold; a strong combined dense+lexical signal can
    still rescue an answer the reranker scores low.
    """
    config = settings or get_settings()
    query = query.strip()
    if not query:
        raise ValueError("Query cannot be empty.")
    if source_file is not None and source_path is not None:
        raise ValueError("Provide either source_file or source_path, not both.")
    if source_file is not None and not source_file.strip():
        raise ValueError("source_file cannot be empty.")
    if source_path is not None and not source_path.strip():
        raise ValueError("source_path cannot be empty.")
    result_limit = top_k if top_k is not None else config.retrieval_top_k
    if isinstance(result_limit, bool) or not isinstance(result_limit, int) or result_limit <= 0:
        raise ValueError("top_k must be greater than zero.")
    minimum_score = threshold if threshold is not None else config.abstention_threshold
    if (
        isinstance(minimum_score, bool)
        or not isinstance(minimum_score, (int, float))
        or not math.isfinite(minimum_score)
        or not 0 <= minimum_score <= 1
    ):
        raise ValueError("threshold must be between 0 and 1.")
    reranker_minimum = (
        reranker_threshold
        if reranker_threshold is not None
        else getattr(config, "reranker_abstention_threshold", 0.5)
    )
    if (
        isinstance(reranker_minimum, bool)
        or not isinstance(reranker_minimum, (int, float))
        or not math.isfinite(reranker_minimum)
        or not 0 <= reranker_minimum <= 1
    ):
        raise ValueError("reranker_threshold must be between 0 and 1.")
    use_reranker = (
        reranker_enabled
        if reranker_enabled is not None
        else config.reranker_enabled
    )

    active_collection = (
        collection if collection is not None else open_collection(config)
    )
    space = _collection_space(active_collection)
    metadata_filter = (
        {"source_path": source_path}
        if source_path
        else {"source_file": source_file}
        if source_file
        else None
    )
    index_version = getattr(active_collection, "_academic_rag_version", None)
    if not isinstance(index_version, int):
        index_version = None
    filter_key = (
        tuple(sorted(metadata_filter.items())) if metadata_filter else ()
    )
    corpus_cache_key = (id(active_collection), filter_key, index_version)
    cached_corpus = None
    if index_version is not None:
        with _BM25_CACHE_LOCK:
            cached_corpus = _CORPUS_CACHE.get(corpus_cache_key)
    if cached_corpus is not None:
        corpus_ids, corpus_docs, corpus_metadata = (
            list(cached_corpus[0]),
            list(cached_corpus[1]),
            list(cached_corpus[2]),
        )
        inactive_count = cached_corpus[6]
    else:
        try:
            if metadata_filter:
                corpus = active_collection.get(
                    where=metadata_filter,
                    include=["documents", "metadatas"],
                )
            else:
                corpus = active_collection.get(
                    include=["documents", "metadatas"]
                )
            raw_ids = list(corpus.get("ids") or [])
            raw_docs = list(corpus.get("documents") or [])
            raw_metadata = list(corpus.get("metadatas") or [])
        except (OSError, RuntimeError, ValueError) as exc:
            raise RetrievalError(
                f"Unable to read indexed documents: {exc}"
            ) from exc
        # Only each file's active generation is retrievable.  Staging or
        # superseded records (e.g. left by a crashed re-index) are
        # filtered out in Python: Chroma where-clauses cannot express
        # "generation matches the per-file pointer, or legacy record".
        # inactive_count is how many such records share this scope; the
        # dense query below oversamples past them so they cannot crowd
        # active chunks out of the dense candidate pool.
        corpus_ids, corpus_docs, corpus_metadata = filter_active_records(
            raw_ids,
            raw_docs,
            raw_metadata,
            getattr(active_collection, "metadata", None),
        )
        assert corpus_docs is not None
        inactive_count = len(raw_ids) - len(corpus_ids)

    if not corpus_ids:
        return RetrievalResult(
            query=query,
            chunks=(),
            abstained=True,
            abstention_reason="No indexed material matches this filter.",
            best_relevance_score=None,
            score_type="combined_dense_bm25_score",
            dense_best_cosine_similarity=None,
        )

    corpus_index = {chunk_id: index for index, chunk_id in enumerate(corpus_ids)}
    candidate_pool = min(len(corpus_ids), max(result_limit * 4, 20))

    try:
        active_embedding_model = (
            embedding_model
            if embedding_model is not None
            else load_embedding_model(
                config.embedding_model,
                config.embedding_device,
                config.chunk_max_tokens,
            )
        )
        query_vector = active_embedding_model.encode(
            [prefix_query_text(query, config.embedding_model)],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        query_embedding = (
            query_vector.tolist()
            if hasattr(query_vector, "tolist")
            else list(query_vector)
        )
        dense_result = active_collection.query(
            query_embeddings=[query_embedding],
            # Oversample past inactive (staging/superseded) records in
            # this scope; they are discarded by the corpus_index check
            # below and must not crowd out active dense candidates.
            n_results=min(
                max(result_limit * 3, 10) + inactive_count,
                len(corpus_ids) + inactive_count,
            ),
            where=metadata_filter,
            include=["documents", "metadatas", "distances"],
        )
    except (IngestionError, OSError, RuntimeError, ValueError) as exc:
        raise RetrievalError(f"Dense retrieval failed: {exc}") from exc

    dense_ids = _first_result_list(dense_result, "ids")
    dense_documents = _first_result_list(dense_result, "documents")
    dense_metadata = _first_result_list(dense_result, "metadatas")
    dense_distances = _first_result_list(dense_result, "distances")
    dense_rank: dict[str, int] = {}
    dense_similarity: dict[str, float] = {}
    # Payloads are built only for candidate chunks, not the whole corpus.
    payload: dict[str, tuple[str, dict[str, Any]]] = {}
    for position, chunk_id in enumerate(dense_ids):
        if chunk_id not in corpus_index or chunk_id in dense_rank:
            continue
        distance = _finite_float(
            dense_distances[position]
            if position < len(dense_distances)
            else 1.0,
            default=1.0,
        )
        dense_rank[chunk_id] = len(dense_rank) + 1
        dense_similarity[chunk_id] = _distance_to_similarity(distance, space)
        document = (
            dense_documents[position]
            if position < len(dense_documents)
            else ""
        )
        metadata = (
            dense_metadata[position]
            if position < len(dense_metadata)
            else {}
        )
        payload[chunk_id] = (document or "", metadata or {})

    # BM25 over the selected file scope. RRF merges ranks, avoiding
    # incomparable raw BM25 and cosine score scales.
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise RetrievalError(
            "Hybrid retrieval requires rank-bm25. Install the pinned requirements."
        ) from exc
    if cached_corpus is not None:
        bm25, tokenized_corpus = cached_corpus[3], cached_corpus[4]
    else:
        bm25, tokenized_corpus = _cached_bm25(
            BM25Okapi,
            active_collection,
            metadata_filter,
            corpus_ids,
            corpus_docs,
        )
        if index_version is not None:
            with _BM25_CACHE_LOCK:
                # Keep a reference to the collection so its id() cannot be
                # recycled for a different collection while cached.
                _CORPUS_CACHE[corpus_cache_key] = (
                    tuple(corpus_ids),
                    tuple(corpus_docs),
                    tuple(corpus_metadata),
                    bm25,
                    tokenized_corpus,
                    active_collection,
                    inactive_count,
                )
                while len(_CORPUS_CACHE) > _CORPUS_CACHE_MAX_ENTRIES:
                    _CORPUS_CACHE.pop(next(iter(_CORPUS_CACHE)))
    query_tokens = tokenize_for_bm25(query)
    bm25_scores = bm25.get_scores(query_tokens)
    positive = [
        index for index in range(len(bm25_scores)) if float(bm25_scores[index]) > 0
    ]
    bm25_top = heapq.nlargest(
        candidate_pool, positive, key=lambda index: float(bm25_scores[index])
    )
    bm25_rank: dict[str, int] = {
        corpus_ids[index]: rank for rank, index in enumerate(bm25_top, start=1)
    }

    ranked_ids = set(dense_rank) | set(bm25_rank)
    rrf_scores = {
        chunk_id: (
            (1.0 / (60 + dense_rank[chunk_id]) if chunk_id in dense_rank else 0.0)
            + (1.0 / (60 + bm25_rank[chunk_id]) if chunk_id in bm25_rank else 0.0)
        )
        for chunk_id in ranked_ids
    }
    ordered_ids = sorted(ranked_ids, key=lambda item: rrf_scores[item], reverse=True)
    candidate_ids = ordered_ids[:candidate_pool]

    # Combined per-chunk relevance: probabilistic OR of the dense signal and
    # idf-weighted lexical coverage of the query's content terms.  A chunk
    # outside the dense top-N has unknown (not -1) dense similarity, so its
    # dense component is 0 and lexical evidence decides.
    query_terms = _content_terms(query_tokens)
    idf = getattr(bm25, "idf", {}) or {}
    default_idf = max(idf.values(), default=1.0) if idf else 1.0
    term_weights = {
        term: max(float(idf.get(term, default_idf)), 0.05) for term in query_terms
    }
    total_weight = sum(term_weights.values())

    def lexical_coverage(chunk_id: str) -> float:
        if not query_terms or total_weight <= 0:
            return 0.0
        doc_tokens = set(tokenized_corpus[corpus_index[chunk_id]])
        matched = sum(
            weight for term, weight in term_weights.items() if term in doc_tokens
        )
        return matched / total_weight

    combined_scores: dict[str, float] = {}
    for chunk_id in candidate_ids:
        dense_component = max(0.0, dense_similarity.get(chunk_id, 0.0))
        lexical_component = lexical_coverage(chunk_id)
        combined_scores[chunk_id] = 1.0 - (1.0 - dense_component) * (
            1.0 - lexical_component
        )

    best_dense_score = max(
        (dense_similarity[item] for item in dense_rank), default=-1.0
    )
    best_combined_score = max(combined_scores.values(), default=0.0)

    score_type = "combined_dense_bm25_score"
    reranker_scores: dict[str, float] = {}
    if use_reranker and candidate_ids:
        for chunk_id in candidate_ids:
            if chunk_id not in payload:
                index = corpus_index[chunk_id]
                document = corpus_docs[index] if index < len(corpus_docs) else ""
                metadata = (
                    corpus_metadata[index] if index < len(corpus_metadata) else {}
                )
                payload[chunk_id] = (document or "", metadata or {})
        active_reranker = (
            reranker
            if reranker is not None
            else load_reranker_model(config.reranker_model)
        )
        pairs = [(query, payload[chunk_id][0]) for chunk_id in candidate_ids]
        try:
            raw_scores = active_reranker.predict(pairs, show_progress_bar=False)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RetrievalError(f"Cross-encoder reranking failed: {exc}") from exc
        for chunk_id, raw_score in zip(candidate_ids, raw_scores):
            numeric_score = _finite_float(raw_score, default=float("-inf"))
            reranker_scores[chunk_id] = _sigmoid(numeric_score)
        candidate_ids.sort(
            key=lambda item: reranker_scores.get(item, 0.0),
            reverse=True,
        )
        best_reranker_score = max(reranker_scores.values(), default=0.0)
        score_type = "reranker_sigmoid_score"
        best_score = best_reranker_score
        gate_passed = (
            best_reranker_score >= reranker_minimum
            or best_combined_score >= minimum_score
        )
        abstention_reason = (
            f"Best reranker sigmoid score {best_reranker_score:.3f} is below "
            f"the reranker threshold {reranker_minimum:.3f} and best combined "
            f"dense+BM25 score {best_combined_score:.3f} is below the "
            f"threshold {minimum_score:.3f}."
        )
    else:
        best_score = best_combined_score
        gate_passed = best_combined_score >= minimum_score
        abstention_reason = (
            f"Best combined dense+BM25 score {best_combined_score:.3f} "
            f"(dense cosine {best_dense_score:.3f}) is below the configured "
            f"threshold {minimum_score:.3f}."
        )

    if not gate_passed:
        return RetrievalResult(
            query=query,
            chunks=(),
            abstained=True,
            abstention_reason=abstention_reason,
            best_relevance_score=best_score,
            score_type=score_type,
            dense_best_cosine_similarity=best_dense_score,
        )

    # Per-chunk relevance floor: chunks that only rode along in the RRF pool
    # (e.g. BM25-only with a stray term match) are dropped instead of being
    # handed to the LLM as evidence.
    chunk_floor = min(minimum_score, max(0.15, minimum_score * 0.6))
    reranker_floor = min(reranker_minimum, max(0.1, reranker_minimum * 0.4))

    def chunk_is_relevant(chunk_id: str) -> bool:
        if combined_scores.get(chunk_id, 0.0) >= chunk_floor:
            return True
        return reranker_scores.get(chunk_id, 0.0) >= reranker_floor and bool(
            reranker_scores
        )

    selected_ids = [
        chunk_id for chunk_id in candidate_ids if chunk_is_relevant(chunk_id)
    ][:result_limit]
    if not selected_ids and candidate_ids:
        # The gate passed, so the single best chunk is evidence by definition.
        selected_ids = candidate_ids[:1]
    if len(selected_ids) > 1:
        # Relative filtering: chunks far weaker than the best match are
        # usually topical noise that dilutes the evidence (and the
        # context budget).  Drop anything below 60% of the best selected
        # score, always keeping the best chunk itself.
        relative_scores = (
            reranker_scores
            if use_reranker and reranker_scores
            else combined_scores
        )
        best_selected = max(
            relative_scores.get(chunk_id, 0.0) for chunk_id in selected_ids
        )
        if best_selected > 0:
            kept = [
                chunk_id
                for chunk_id in selected_ids
                if relative_scores.get(chunk_id, 0.0) >= 0.6 * best_selected
            ]
            selected_ids = kept or selected_ids[:1]

    retrieved = []
    for chunk_id in selected_ids:
        if chunk_id not in payload:
            index = corpus_index[chunk_id]
            document = corpus_docs[index] if index < len(corpus_docs) else ""
            metadata = corpus_metadata[index] if index < len(corpus_metadata) else {}
            payload[chunk_id] = (document or "", metadata or {})
        retrieved.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                text=payload[chunk_id][0],
                metadata=payload[chunk_id][1],
                # -1.0 remains the "not in dense results" marker for display;
                # it no longer drives the gate or the per-chunk floor.
                dense_cosine_similarity=dense_similarity.get(chunk_id, -1.0),
                rrf_score=rrf_scores[chunk_id],
                reranker_score=reranker_scores.get(chunk_id),
            )
        )
    return RetrievalResult(
        query=query,
        chunks=tuple(retrieved),
        abstained=False,
        abstention_reason=None,
        best_relevance_score=best_score,
        score_type=score_type,
        dense_best_cosine_similarity=best_dense_score,
    )


def _corpus_fingerprint(
    corpus_ids: Sequence[str], corpus_documents: Sequence[str | None]
) -> str:
    digest = hashlib.blake2b(digest_size=16)
    for index, chunk_id in enumerate(corpus_ids):
        document = corpus_documents[index] if index < len(corpus_documents) else ""
        digest.update(str(chunk_id).encode("utf-8"))
        digest.update(b"\x00")
        digest.update((document or "").encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _cached_bm25(
    bm25_type: Any,
    collection: Any,
    metadata_filter: dict[str, str] | None,
    corpus_ids: Sequence[str],
    corpus_documents: Sequence[str | None],
) -> tuple[Any, list[list[str]]]:
    """Reuse the lexical index until the corpus content actually changes.

    Keyed by collection identity + filter + content fingerprint (not IDs
    alone).  Tokenization happens outside the lock so one session building
    an index does not block others.
    """
    filter_key = (
        tuple(sorted(metadata_filter.items())) if metadata_filter else ()
    )
    cache_key = (
        id(collection),
        str(getattr(collection, "name", "")),
        filter_key,
        _corpus_fingerprint(corpus_ids, corpus_documents),
    )
    with _BM25_CACHE_LOCK:
        cached = _BM25_CACHE.get(cache_key)
        if cached is not None:
            return cached[0], cached[1]

    tokenized_corpus = [
        tokenize_for_bm25(document or "") for document in corpus_documents
    ]
    model = bm25_type(tokenized_corpus)

    with _BM25_CACHE_LOCK:
        cached = _BM25_CACHE.get(cache_key)
        if cached is not None:
            return cached[0], cached[1]
        # Keep a reference to the collection so its id() cannot be recycled
        # for a different collection while this entry lives.
        _BM25_CACHE[cache_key] = (model, tokenized_corpus, collection)
        while len(_BM25_CACHE) > _BM25_CACHE_MAX_ENTRIES:
            _BM25_CACHE.pop(next(iter(_BM25_CACHE)))
    return model, tokenized_corpus


def _clear_bm25_cache() -> None:
    """Drop cached BM25 indexes (tests / explicit invalidation)."""
    with _BM25_CACHE_LOCK:
        _BM25_CACHE.clear()
        _CORPUS_CACHE.clear()


def _first_result_list(result: dict[str, Any], key: str) -> list[Any]:
    value = result.get(key)
    if not value:
        return []
    first = value[0]
    return list(first) if first is not None else []


def _finite_float(value: Any, *, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _sigmoid(score: float) -> float:
    if score >= 0:
        z = math.exp(-score)
        return 1.0 / (1.0 + z)
    z = math.exp(score)
    return z / (1.0 + z)
