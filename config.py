from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=False)

# Explicit User-Agent for every outbound HTTP request.  Python urllib's
# default ("Python-urllib/x.y") is blocked by Cloudflare bot rules in
# front of api.groq.com (error 1010 -> HTTP 403), which silently broke
# the Groq fallback even with a valid key/model.  Standalone scripts
# (scripts/smoke_providers.py, shell health probes) duplicate this exact
# value because they intentionally avoid importing the app stack.
HTTP_USER_AGENT = "academic-rag/1.0"


class ConfigurationError(ValueError):
    """Raised when an environment setting has an invalid value."""


def _coerce_to_str(value: Any) -> str | None:
    """Coerce env/secret values to ``str``; empty means unset.

    Streamlit secrets are TOML, so values may arrive as ``bool``/``int``/
    ``float`` (e.g. ``RETRIEVAL_TOP_K = 6``).  An empty or whitespace-only
    value is treated as unset everywhere, so ``OLLAMA_BASE_URL=`` falls back
    to the default instead of crashing validation.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value).strip()
    return text or None


_SECRETS_CACHE: dict[str, Any] | None = None
_SECRETS_PROBED = False


def _secrets_file_exists() -> bool:
    return (PROJECT_DIR / ".streamlit" / "secrets.toml").is_file() or (
        Path.home() / ".streamlit" / "secrets.toml"
    ).is_file()


def _streamlit_secret(name: str) -> Any:
    """Return a Streamlit secret, but only inside a Streamlit runtime.

    Probing ``st.secrets`` from the CLI/tests imports Streamlit and can raise
    or emit warnings, so it is skipped unless Streamlit is already imported
    *and* a script runtime exists (the app imports Streamlit before config).
    With no secrets.toml present, Streamlit enqueues a "No secrets found"
    error banner on *every* probe even though the exception is caught, so
    probing is skipped entirely when no secrets file exists locally; on
    Streamlit Cloud (secrets injected without a visible file) the first
    probe result is cached so at most one banner can appear.
    """
    global _SECRETS_CACHE, _SECRETS_PROBED
    streamlit = sys.modules.get("streamlit")
    if streamlit is None:
        return None
    try:
        runtime = getattr(streamlit, "runtime", None)
        exists = getattr(runtime, "exists", None)
        if callable(exists) and not exists():
            return None
        if _SECRETS_PROBED:
            return (_SECRETS_CACHE or {}).get(name)
        if not _secrets_file_exists():
            # Local run without secrets: don't probe (avoids banner spam),
            # but remember we checked. Cloud-injected secrets still work
            # because Streamlit Cloud provides the file in the container;
            # if a future platform injects differently, env vars remain
            # the primary path and are checked before secrets.
            _SECRETS_PROBED = True
            _SECRETS_CACHE = {}
            return None
        _SECRETS_CACHE = dict(streamlit.secrets)
        _SECRETS_PROBED = True
        return _SECRETS_CACHE.get(name)
    except Exception:  # noqa: BLE001 - must never raise
        _SECRETS_PROBED = True
        _SECRETS_CACHE = {}
        return None


def _get_value(name: str, default: str | None = None) -> str | None:
    """Read environment variables first, then Streamlit Cloud secrets."""
    value = _coerce_to_str(os.getenv(name))
    if value is not None:
        return value
    value = _coerce_to_str(_streamlit_secret(name))
    if value is not None:
        return value
    return _coerce_to_str(default)


def _read_bool(name: str, default: bool) -> bool:
    value = _get_value(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} must be a boolean value.")


def _read_int(name: str, default: int) -> int:
    value = _get_value(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        pass
    try:
        number = float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer.") from exc
    if not number.is_integer():
        raise ConfigurationError(f"{name} must be an integer.")
    return int(number)


def _read_float(name: str, default: float) -> float:
    value = _get_value(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number.") from exc


def _read_path(name: str, default: Path) -> Path:
    value = _get_value(name)
    path = Path(value).expanduser() if value else default
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return path.resolve()


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    chroma_dir: Path
    collection_name: str
    embedding_model: str
    embedding_device: str
    embedding_batch_size: int
    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: float
    ollama_max_retries: int
    ollama_num_predict: int
    retrieval_top_k: int
    abstention_threshold: float
    reranker_enabled: bool
    reranker_model: str
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    max_pdf_size_mb: int
    max_pdf_pages: int
    ocr_enabled_by_default: bool
    ocr_languages: str
    tesseract_cmd: str | None
    ui_language: str
    # Added later; defaults keep older positional construction working.
    # API keys use repr=False so they never leak into logs/tracebacks.
    ollama_num_ctx: int = 8192
    ollama_api_key: str | None = field(default=None, repr=False)
    groq_api_key: str | None = field(default=None, repr=False)
    groq_model: str = "openai/gpt-oss-120b"
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = "gemini-3.6-flash"
    reranker_abstention_threshold: float = 0.5
    # Deployment hardening (round 3).  All optional: with none of these
    # set, local single-user behaviour is unchanged.  Quotas/rates use
    # 0 = unlimited.
    app_password: str | None = field(default=None, repr=False)
    allow_cloud_fallback: bool = True
    verify_support_with_llm: bool = False
    session_max_files: int = 20
    session_max_upload_mb: int = 200
    session_max_questions: int = 100
    rate_limit_uploads_per_minute: int = 10
    rate_limit_questions_per_minute: int = 20
    ocr_max_page_pixels: int = 40_000_000
    ocr_time_budget_seconds: float = 600.0


def get_settings() -> Settings:
    """Read the application configuration from `.env` and validated defaults.

    Raises :class:`ConfigurationError` with a friendly, setting-specific
    message on invalid values; callers that render UI should catch it and
    show the message instead of a traceback.
    """
    settings = Settings(
        data_dir=_read_path("DATA_DIR", PROJECT_DIR / "data"),
        chroma_dir=_read_path("CHROMA_DIR", PROJECT_DIR / "data" / "chroma"),
        collection_name=_get_value("CHROMA_COLLECTION", "academic_materials").strip(),
        embedding_model=_get_value("EMBEDDING_MODEL", "BAAI/bge-m3").strip(),
        embedding_device=_get_value("EMBEDDING_DEVICE", "cpu").strip(),
        embedding_batch_size=_read_int("EMBEDDING_BATCH_SIZE", 4),
        ollama_base_url=_get_value(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        ).rstrip("/"),
        ollama_model=_get_value("OLLAMA_MODEL", "qwen2.5:7b-instruct").strip(),
        ollama_timeout_seconds=_read_float("OLLAMA_TIMEOUT_SECONDS", 180.0),
        ollama_max_retries=_read_int("OLLAMA_MAX_RETRIES", 0),
        ollama_num_predict=_read_int("OLLAMA_NUM_PREDICT", 800),
        retrieval_top_k=_read_int("RETRIEVAL_TOP_K", 6),
        abstention_threshold=_read_float("ABSTENTION_THRESHOLD", 0.35),
        reranker_enabled=_read_bool("RERANKER_ENABLED", False),
        reranker_model=_get_value(
            "RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"
        ).strip(),
        chunk_max_tokens=_read_int("CHUNK_MAX_TOKENS", 800),
        chunk_overlap_tokens=_read_int("CHUNK_OVERLAP_TOKENS", 120),
        max_pdf_size_mb=_read_int("MAX_PDF_SIZE_MB", 100),
        max_pdf_pages=_read_int("MAX_PDF_PAGES", 300),
        ocr_enabled_by_default=_read_bool("OCR_ENABLED_BY_DEFAULT", True),
        ocr_languages=_get_value("OCR_LANGUAGES", "ara+eng").strip(),
        tesseract_cmd=_get_value("TESSERACT_CMD") or None,
        # Default matches .env.example (arabic); previously english here.
        ui_language=_get_value("UI_LANGUAGE", "arabic").strip().lower(),
        ollama_num_ctx=_read_int("OLLAMA_NUM_CTX", 8192),
        ollama_api_key=_get_value("OLLAMA_API_KEY") or None,
        groq_api_key=_get_value("GROQ_API_KEY") or None,
        groq_model=_get_value("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
        gemini_api_key=_get_value("GEMINI_API_KEY") or None,
        gemini_model=_get_value("GEMINI_MODEL", "gemini-3.6-flash").strip(),
        reranker_abstention_threshold=_read_float(
            "RERANKER_ABSTENTION_THRESHOLD", 0.5
        ),
        app_password=_get_value("APP_PASSWORD") or None,
        allow_cloud_fallback=_read_bool("ALLOW_CLOUD_FALLBACK", True),
        verify_support_with_llm=_read_bool("VERIFY_SUPPORT_WITH_LLM", False),
        session_max_files=_read_int("SESSION_MAX_FILES", 20),
        session_max_upload_mb=_read_int("SESSION_MAX_UPLOAD_MB", 200),
        session_max_questions=_read_int("SESSION_MAX_QUESTIONS", 100),
        rate_limit_uploads_per_minute=_read_int(
            "RATE_LIMIT_UPLOADS_PER_MINUTE", 10
        ),
        rate_limit_questions_per_minute=_read_int(
            "RATE_LIMIT_QUESTIONS_PER_MINUTE", 20
        ),
        ocr_max_page_pixels=_read_int("OCR_MAX_PAGE_PIXELS", 40_000_000),
        ocr_time_budget_seconds=_read_float("OCR_TIME_BUDGET_SECONDS", 600.0),
    )
    _validate_settings(settings)
    return settings


def _validate_settings(settings: Settings) -> None:
    positive_values = {
        "EMBEDDING_BATCH_SIZE": settings.embedding_batch_size,
        "OLLAMA_TIMEOUT_SECONDS": settings.ollama_timeout_seconds,
        "RETRIEVAL_TOP_K": settings.retrieval_top_k,
        "CHUNK_MAX_TOKENS": settings.chunk_max_tokens,
        "MAX_PDF_SIZE_MB": settings.max_pdf_size_mb,
        "MAX_PDF_PAGES": settings.max_pdf_pages,
    }
    for name, value in positive_values.items():
        if value <= 0:
            raise ConfigurationError(f"{name} must be greater than zero.")
    if not math.isfinite(settings.ollama_timeout_seconds):
        raise ConfigurationError("OLLAMA_TIMEOUT_SECONDS must be finite.")
    if settings.ollama_num_predict <= 0:
        raise ConfigurationError("OLLAMA_NUM_PREDICT must be greater than zero.")
    if settings.ollama_num_ctx < 2048:
        raise ConfigurationError(
            "OLLAMA_NUM_CTX must be at least 2048 so evidence fits the context."
        )
    if settings.ollama_num_ctx <= settings.ollama_num_predict + 512:
        raise ConfigurationError(
            "OLLAMA_NUM_CTX must exceed OLLAMA_NUM_PREDICT by at least 512 "
            "tokens for the system prompt, question and evidence."
        )
    if settings.ollama_max_retries < 0:
        raise ConfigurationError("OLLAMA_MAX_RETRIES cannot be negative.")
    if not 0 <= settings.chunk_overlap_tokens < settings.chunk_max_tokens:
        raise ConfigurationError(
            "CHUNK_OVERLAP_TOKENS must be non-negative and smaller than CHUNK_MAX_TOKENS."
        )
    if not math.isfinite(settings.abstention_threshold) or not (
        0 <= settings.abstention_threshold <= 1
    ):
        raise ConfigurationError("ABSTENTION_THRESHOLD must be between 0 and 1.")
    if not math.isfinite(settings.reranker_abstention_threshold) or not (
        0 <= settings.reranker_abstention_threshold <= 1
    ):
        raise ConfigurationError(
            "RERANKER_ABSTENTION_THRESHOLD must be between 0 and 1."
        )
    if not settings.collection_name:
        raise ConfigurationError("CHROMA_COLLECTION cannot be empty.")
    if not settings.embedding_model or not settings.ollama_model:
        raise ConfigurationError("EMBEDDING_MODEL and OLLAMA_MODEL cannot be empty.")
    if not settings.groq_model or not settings.gemini_model:
        raise ConfigurationError("GROQ_MODEL and GEMINI_MODEL cannot be empty.")
    parsed_base_url = urlsplit(settings.ollama_base_url)
    if parsed_base_url.scheme not in {"http", "https"} or not parsed_base_url.netloc:
        raise ConfigurationError("OLLAMA_BASE_URL must be an absolute HTTP or HTTPS URL.")
    if settings.ui_language not in {"arabic", "english"}:
        raise ConfigurationError("UI_LANGUAGE must be arabic or english.")
    # Quotas/rates: 0 means unlimited, negative is a config error.
    for name, value in {
        "SESSION_MAX_FILES": settings.session_max_files,
        "SESSION_MAX_UPLOAD_MB": settings.session_max_upload_mb,
        "SESSION_MAX_QUESTIONS": settings.session_max_questions,
        "RATE_LIMIT_UPLOADS_PER_MINUTE": settings.rate_limit_uploads_per_minute,
        "RATE_LIMIT_QUESTIONS_PER_MINUTE": (
            settings.rate_limit_questions_per_minute
        ),
    }.items():
        if value < 0:
            raise ConfigurationError(
                f"{name} cannot be negative (use 0 for unlimited)."
            )
    if settings.ocr_max_page_pixels <= 0:
        raise ConfigurationError("OCR_MAX_PAGE_PIXELS must be greater than zero.")
    if not math.isfinite(settings.ocr_time_budget_seconds) or (
        settings.ocr_time_budget_seconds < 0
    ):
        raise ConfigurationError(
            "OCR_TIME_BUDGET_SECONDS must be a finite number >= 0 "
            "(0 means no cumulative budget)."
        )


_cached_settings: Settings | None = None


def __getattr__(name: str) -> Any:
    """Lazily provide ``config.settings`` without crashing at import time.

    ``from config import settings`` still works, but importing this module
    (CLI, tests, tooling) no longer validates the environment up front.
    """
    global _cached_settings
    if name == "settings":
        if _cached_settings is None:
            _cached_settings = get_settings()
        return _cached_settings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
