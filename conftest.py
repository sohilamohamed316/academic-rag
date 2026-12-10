"""Test bootstrap: import path + environment isolation.

Placed at the project root so plain ``pytest`` (not only
``python -m pytest``) can import the flat modules (``app``, ``config``,
...) from the root, and so the suite never depends on the developer's
local ``.env``.

Isolation approach: every setting ``config.py`` reads is pinned to a safe
test value in ``os.environ`` *before* any project module is imported.
``config.py`` loads ``.env`` with ``override=False``, so values already in
the environment win and no developer ``.env`` value (including API keys)
ever enters the test process.  This file never reads ``.env`` itself.
Tests that need a different value use ``monkeypatch.setenv``; tests that
``delenv`` a name fall back to ``config.py``'s built-in defaults, because
``load_dotenv`` runs only once at import.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="academic-rag-tests-"))

# Safe, deterministic values for every environment variable config.py reads.
# Empty string means "unset" to config.py, which is how the optional API
# keys are kept out of the test process even if .env defines them.
_TEST_ENV = {
    "DATA_DIR": str(_TEST_DATA_DIR / "data"),
    "CHROMA_DIR": str(_TEST_DATA_DIR / "data" / "chroma"),
    "CHROMA_COLLECTION": "academic_materials",
    "EMBEDDING_MODEL": "BAAI/bge-m3",
    "EMBEDDING_DEVICE": "cpu",
    "EMBEDDING_BATCH_SIZE": "4",
    "OLLAMA_BASE_URL": "http://localhost:11434",
    "OLLAMA_MODEL": "qwen2.5:7b-instruct",
    "OLLAMA_TIMEOUT_SECONDS": "180",
    "OLLAMA_MAX_RETRIES": "0",
    "OLLAMA_NUM_PREDICT": "800",
    "OLLAMA_NUM_CTX": "8192",
    "OLLAMA_API_KEY": "",
    "GROQ_API_KEY": "",
    "GROQ_MODEL": "openai/gpt-oss-120b",
    "GEMINI_API_KEY": "",
    "GEMINI_MODEL": "gemini-3.6-flash",
    "RETRIEVAL_TOP_K": "6",
    "ABSTENTION_THRESHOLD": "0.35",
    "RERANKER_ENABLED": "false",
    "RERANKER_MODEL": "BAAI/bge-reranker-v2-m3",
    "RERANKER_ABSTENTION_THRESHOLD": "0.5",
    "CHUNK_MAX_TOKENS": "800",
    "CHUNK_OVERLAP_TOKENS": "120",
    "MAX_PDF_SIZE_MB": "100",
    "MAX_PDF_PAGES": "300",
    "OCR_ENABLED_BY_DEFAULT": "true",
    "OCR_LANGUAGES": "ara+eng",
    "TESSERACT_CMD": "",
    "UI_LANGUAGE": "arabic",
    "APP_PASSWORD": "",
    "ALLOW_CLOUD_FALLBACK": "true",
    "VERIFY_SUPPORT_WITH_LLM": "false",
    "SESSION_MAX_FILES": "20",
    "SESSION_MAX_UPLOAD_MB": "200",
    "SESSION_MAX_QUESTIONS": "100",
    "RATE_LIMIT_UPLOADS_PER_MINUTE": "10",
    "RATE_LIMIT_QUESTIONS_PER_MINUTE": "20",
    "OCR_MAX_PAGE_PIXELS": "40000000",
    "OCR_TIME_BUDGET_SECONDS": "600",
}

for _name, _value in _TEST_ENV.items():
    os.environ[_name] = _value
