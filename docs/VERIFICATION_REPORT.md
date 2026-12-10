# Verification report

Current state of verification for this project. Only claims checked against
the present code are kept; anything not actually run is listed under
"Not verified" rather than implied.

## What the code does (summary)

Bilingual (Arabic / English) Streamlit RAG over uploaded university PDFs:
parse/clean → structure-aware chunking → Chroma + BM25 hybrid retrieval
with a combined-score abstention gate → grounded answers with citation
validation. Inference is Ollama-first with optional Groq then Gemini
standby fallback. The default local model is `qwen2.5:7b-instruct`
(Apache-2.0, ~4.7 GB, practical on ~8 GB RAM) for stronger Arabic and
instruction/JSON following; Arabic questions carry an explicit
Arabic-answer instruction in both the answer and JSON-repair prompts.
Standby providers are always enabled when keys are configured; the only
provider UI control is the mode selector (Ollama primary by default, or
Groq primary with Ollama excluded). `ALLOW_CLOUD_FALLBACK=false` remains
an admin/server policy disabling cloud in both modes, every answer is
badged with its provider, and cloud use is
audit-logged with provider/model/timestamp/chunk IDs only. Sessions are
isolated per browser session; abandoned session folders are cleaned up
after 7 days. Optional `APP_PASSWORD` gate plus per-session
quotas/rate limits exist for small shared deployments (not user
accounts). Indexing is atomic per file via generations: a failed
(re-)index never leaves partial records and never damages the previous
version.

## Checks actually run (2026-12-10, provider-mode round)

Environment: Python 3.12, light dependency set (pytest, ruff, streamlit,
PyMuPDF, python-dotenv, rank-bm25, pytesseract, Pillow — the same set CI's
gating job installs). sentence-transformers / torch are mocked in the
light suite. The real-Chroma integration test was additionally run with
chromadb 0.6.3 installed into an isolated target directory (transitive
versions resolved fresh, not the constraints snapshot), with deterministic
fake embeddings/parser so no model download was needed.

| Check | Result |
|---|---|
| `pytest -q` from project root (plain pytest, env-isolated by conftest) | **310 passed, 1 skipped** in the light suite (`-m "not heavy"`) |
| `pytest -q tests/test_chroma_integration.py -m heavy` with real chromadb 0.6.3 | **1 passed** — create/index, client reopen (pointer persistence), re-index generation flip, retrieval sees only the new generation, delete removes all |
| `ruff check .` (pinned rule set in `pyproject.toml`) | clean |
| `python -m py_compile` on all sources, scripts and tests | OK |
| Cloud HTTP 400 retries | error-text-driven only: mocked 400s naming temperature / top_p / top_k / response_format / reasoning_effort strip exactly the named parameter(s); sequential and multi-parameter 400s covered; an unrelated 400 does not retry and falls through to the next provider; Gemini payloads omit sampling parameters |
| Arabic prompting | Arabic questions carry the Arabic answer instruction (clear Arabic, MSA default, dialect terms preserved, citation markers/JSON unchanged, numbers/dates unambiguous) in answer, repair, and suggestion prompts; English questions do not |
| Provider mode default | headless Streamlit AppTest: session starts in `ollama_primary`, exact English/Arabic mode labels render, and no cloud opt-in toggle/session key exists |
| Model-missing messaging | UI message and Ollama 404 error both give the exact ``ollama pull qwen2.5:7b-instruct`` command for the default model |
| Real-Chroma `modify()` behaviour | first real run exposed that chromadb rejects `hnsw:*` keys in `modify()` payloads even unchanged; fixed by sending only mutable metadata, fakes updated to mimic the rejection, integration test then passed |
| Codespaces provisioning | `devcontainer.json` parses as strict JSON (Python 3.12 image, port 8501 forwarded/labelled, postCreate/postStart wired); setup/start shell scripts pass `bash -n`; contract tests assert the standalone `start.sh` installer (venv + Python 3.11/3.12 detection, requirements, Tesseract, Ollama install/start/pull respecting `OLLAMA_MODEL`, `.env` loading with key presence reported yes/no only, slow-pull background fallback) and proxy-friendly Streamlit binding in `start.sh` / `.streamlit/config.toml` |
| `scripts/smoke_providers.py` | mocked-HTTP unit tests assert no key/content leakage and no sampling parameters in the payload. Not run against real endpoints in this round (no keys in the test environment) |

Test files are named by subject: atomic generations
(`tests/test_atomic_indexing.py`), real-Chroma lifecycle
(`tests/test_chroma_integration.py`, `heavy` marker), LLM/prompt hardening
(`tests/test_llm_hardening.py`), Arabic prompts
(`tests/test_arabic_prompts.py`), app hardening
(`tests/test_app_hardening.py`), OCR/eval/smoke
(`tests/test_ocr_eval_smoke.py`), reviewer regressions
(`tests/test_review_regressions.py`), Codespaces contract
(`tests/test_codespaces_config.py`).

## Not verified

- Live answer quality with a real `qwen2.5:7b-instruct` Ollama install
  (Arabic fluency, JSON adherence on real course PDFs) and live
  Groq/Gemini endpoints — HTTP is mocked in this round's tests; run
  `scripts/smoke_providers.py` with real keys before relying on the
  cloud fallback, and try the default model on representative Arabic
  material.
- Full end-to-end behaviour with real sentence-transformers/torch
  embeddings (the real-Chroma test injects deterministic embeddings).
- A fresh Codespace creation from the new devcontainer (provisioning is
  contract-tested and shell-syntax-checked, but first-create timing and
  the forwarded-port UI were not re-run in this round).
- Streamlit Community Cloud deployment. Note: Streamlit Cloud ignores
  `runtime.txt` (a Heroku convention; this repo no longer ships one) —
  choose Python 3.11/3.12 in Advanced settings at deploy time.
- Python 3.13 with the heavy stack (light deps are CI-tested on
  3.11/3.12/3.13; heavy is verified on 3.11 in CI and was run on 3.12).
- Answer quality / abstention-threshold calibration: `0.35` remains an
  uncalibrated starting guess. Calibrate on representative course PDFs
  (see README, "Calibrating the abstention threshold") before relying on
  abstention behaviour.
- OCR quality with a real Tesseract install and scanned Arabic pages.
- Upload/ingestion latency on large books (ingestion runs on Streamlit's
  main thread; see README known limitations) and retriever corpus reads
  at large scale (whole-corpus BM25 build, cached by index version).

## How to verify locally

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
pytest -q tests -m heavy   # real-Chroma integration test
ruff check .
ollama pull qwen2.5:7b-instruct
streamlit run app.py
# Optional, with Ollama running:
python eval.py --generate-fixture /tmp/eval_fixture.pdf
# Optional live cloud key/model check (keys from environment only):
python scripts/smoke_providers.py
```
