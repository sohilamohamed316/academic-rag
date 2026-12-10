# Academic Study Assistant · RAG

A bilingual (Arabic / English) Streamlit app for asking questions grounded in university PDFs. It parses and cleans PDF pages, creates structure-aware chunks, indexes them in Chroma, combines dense retrieval with BM25, and validates citations before displaying answers.

> **⚠️ Never share a zip/folder copy that contains `.env` or `data/`.**
> `.env` holds your API keys; `data/` holds uploaded PDFs and the search
> index (including per-session uploads). Both are gitignored, so pushing
> this folder to GitHub is safe *only* if git actually honors `.gitignore`
> — check `git status` before the first push, and strip `.env` and `data/`
> from any archive you send anyone.

## Features
- Upload one or more PDF lecture notes and books (Arabic filenames are preserved and never collide; same-named different files coexist, distinguished by a short content-hash suffix shown only when names actually collide).
- Arabic / English interface with RTL support; each message's direction follows its own language.
- Dense + BM25 hybrid retrieval with optional reranking. The abstention threshold gates a combined dense+BM25 score (with the reranker on, a separate reranker threshold applies).
- Optional Arabic + English OCR for scanned or garbled pages (needs the system Tesseract binary, see below).
- Starter questions after upload and follow-up questions after answers. When an answer service is reachable they are generated from your material; when none is reachable, generic starter questions are shown instead and labelled as general — they are not evidence-grounded.
- Per-session isolation: every browser session gets its own upload folder, Chroma index and collection, so visitors cannot see, query, or delete each other's files. Deleting a file removes both its index rows and the PDF on disk.
- Atomic indexing: each (re-)index writes a new generation of chunks and flips an active-generation pointer in the collection metadata only after every batch succeeds. A failure mid-index leaves the previous version fully intact and retrievable — never a half-written file in search results.
- File filtering (same-named files are distinguishable), ingestion status per file including partial/flagged pages, and source excerpts with page references.
- Prompt-injection-resistant evidence handling, and document text is sanitized before rendering so Markdown images/links planted in a PDF cannot load in your browser.
- Selectable provider mode: Ollama primary with always-on Groq/Gemini standby (default), or Groq primary with Gemini standby and no Ollama.

## Answer services: provider modes

Every LLM call (answers, citation repair, starter/follow-up questions) goes
through one adapter. The sidebar **Answer provider mode** selector is the
only provider UI control; standby providers are always enabled when their
keys are configured — there is no cloud opt-in toggle. The two modes are:

- **Ollama primary + Groq standby + Gemini standby** (default):
  Ollama → Groq → Gemini.
- **Groq primary + Gemini standby (no Ollama)**: Groq → Gemini; Ollama is
  never called and is shown as unused in the provider status.

In the default mode the order is:

1. **Ollama (primary, local by default)** — `OLLAMA_BASE_URL`, `OLLAMA_MODEL`.
   If your Ollama endpoint is behind a gateway, set `OLLAMA_API_KEY` and it
   is sent as an `Authorization: Bearer …` header.
2. **Groq (standby)** — used only if Ollama fails *and* `GROQ_API_KEY` is
   set. Model: `GROQ_MODEL` (default `openai/gpt-oss-120b`).
3. **Gemini (third)** — used only if both above fail *and* `GEMINI_API_KEY`
   is set. Model: `GEMINI_MODEL` (default `gemini-3.6-flash`).

Providers without a key are skipped. **With no cloud keys set, behavior is
exactly the previous local-only behavior** — nothing leaves your machine.

**Privacy:** when a cloud provider answers, the question *and the
retrieved evidence chunks from your PDFs* are sent to Groq/Gemini. Only set
cloud keys if that is acceptable for your material. Standbys work
immediately with no per-session opt-in, but this is never silent: every
answer is badged with where it came from ("Answered locally by Ollama" vs
"Answered via Groq (cloud)…"). Every cloud use is logged server-side with
provider, model, timestamp and evidence chunk IDs (never
question/evidence content or keys). `ALLOW_CLOUD_FALLBACK=false` remains
an admin/server policy only: it disables cloud providers in both modes
(Ollama-primary becomes Ollama-only; Groq-primary cannot answer because
Ollama is excluded there).

Getting keys (placeholders only — never commit real keys):

- Groq: create a key at <https://console.groq.com/keys>, then set
  `GROQ_API_KEY=your-groq-key-here` in `.env` (or Streamlit Cloud Secrets).
- Gemini: create a key at <https://aistudio.google.com/apikey>, then set
  `GEMINI_API_KEY=your-gemini-key-here`.

## Run on GitHub Codespaces (primary path)

This project is set up to run in GitHub Codespaces. The devcontainer
(`.devcontainer/devcontainer.json`) provisions Python 3.12, installs the
runtime + dev requirements, installs Tesseract OCR (Arabic + English) and
Ollama, pulls the default `qwen2.5:7b-instruct` model, and forwards port
8501 labelled "Academic RAG (Streamlit)".

1. On the GitHub repository page, choose **Code → Codespaces → Create
   codespace on main** (use the `...` / "New with options" menu to pick a
   machine type first).
2. **Machine type:** 4-core / 16 GB RAM is recommended for comfortable
   7B-model answers. A 2-core / 8 GB machine works but answers are
   slower; on that size you can instead set the `OLLAMA_MODEL` Codespaces
   secret/variable to `qwen2.5:3b` (weaker Arabic, much lighter) — see
   hardware tiers below.
3. Run the single command:

   ```bash
   ./start.sh
   ```

   That is the whole quickstart: **open Codespace → `./start.sh` → open
   forwarded port 8501.** `start.sh` is idempotent and standalone — it
   works in a plain Codespace without a devcontainer rebuild. It loads
   `.env` if present (values never printed; cloud-key presence is
   reported as yes/no only), creates/reuses `.venv` (Python 3.12
   preferred, then 3.11), installs `requirements.txt`, installs
   Tesseract and Ollama if missing, starts `ollama serve` if needed,
   pulls the configured model (`OLLAMA_MODEL`, default
   `qwen2.5:7b-instruct`) if absent, then serves Streamlit on
   `0.0.0.0:8501` with the CORS/XSRF settings the Codespaces
   port-forwarding proxy needs. Re-running it reuses everything already
   installed. With the devcontainer, most of this is already provisioned
   at create time (setup delegates to `./start.sh --install-only` plus
   dev/test dependencies), so `./start.sh` starts quickly. First run
   downloads Python packages, the embedding model on first use, and the
   ~4.7 GB Ollama model, so it takes a while; if the model pull is slow
   it continues in the background and the UI still opens, with the health
   banner showing the exact `ollama pull qwen2.5:7b-instruct` command
   until it is ready.
5. Open the forwarded port: in the **Ports** tab, click the globe icon
   for port 8501 ("Academic RAG (Streamlit)"), or accept the popup when
   Streamlit starts. Forwarded ports are **private by default — only
   you, signed in to GitHub, can open them**. Do not change the port
   visibility to public without setting `APP_PASSWORD` first (and even
   then, treat it as a demo: quotas/rate limits are speed bumps, not
   user accounts, and `start.sh` disables XSRF checks for the proxy).

**Secrets:** `GROQ_API_KEY` and `GEMINI_API_KEY` set as Codespaces
secrets (repository **Settings → Secrets and variables → Codespaces**,
or your user Codespaces secrets) are injected as environment variables
automatically — no `.env` file is needed in Codespaces. Restart the
codespace after adding/changing a secret so it is picked up. Standby
providers then work immediately in the default Ollama-primary mode.

**Data lifetime:** uploads and the Chroma index live in the codespace
filesystem (`data/sessions/...`) and persist across stop/start restarts
of the same codespace (subject to the 7-day abandoned-session cleanup).
Deleting the codespace deletes that data and the downloaded Ollama model;
a rebuild may also require re-pulling the model (setup/start scripts do
this automatically in the background). Commit code changes to GitHub as
usual — codespace files are not a backup.

## Run locally (secondary)


**Requirements:** Python (see the support note below),
[Ollama](https://ollama.com/download) (or a Groq/Gemini key), and
(optional, for OCR) the system Tesseract binary with Arabic and English
language packs.

**Python support, precisely:** the light dependency set is tested in CI on
Python 3.11, 3.12, and 3.13. The full/heavy stack (chromadb 0.6.3 +
sentence-transformers/torch) is verified on Python 3.11 in the heavy CI job
and was run on Python 3.12 in a Codespace; Python 3.13 with the heavy stack
is **not yet verified**, so use 3.11 or 3.12 for a full local install.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
ollama pull qwen2.5:7b-instruct
streamlit run app.py
```

On Windows, use `Copy-Item .env.example .env` instead of `cp`. The first run downloads the embedding model from Hugging Face.

### Choosing the local answer model (Arabic quality)

The default is **`qwen2.5:7b-instruct`**: Qwen2.5 is a strong local family
for Arabic, and the 7B instruct model balances Arabic fluency with the
instruction/JSON following this app's citation schema needs. It is
Apache-2.0 licensed, about 4.7 GB to download, and practical on roughly
8 GB RAM. Arabic questions also get an explicit Arabic-answer instruction
(clear Arabic, Modern Standard Arabic by default, dialect terms preserved,
citation markers/JSON unchanged, numbers and dates unambiguous) in both
the answer and JSON-repair prompts.

| Tier | Model | Approx. download | Practical RAM | Trade-off |
|---|---|---:|---:|---|
| Light / weak hardware | `qwen2.5:3b` | ~1.9 GB | ~4 GB | Fastest; noticeably weaker Arabic |
| **Default** | `qwen2.5:7b-instruct` | ~4.7 GB | ~8 GB | Best Arabic/JSON balance for most machines |
| Stronger machine | `qwen2.5:14b` | ~9 GB | ~16 GB | Better still; noticeably slower on CPU |

Arabic-specialized alternatives exist in the same size class (roughly
8 GB RAM; check the exact Ollama tag size before pulling):
`command-r7b-arabic` (optimized for RAG/citation-style use) and
`aya-expanse:8b`. **Both are CC Non-Commercial licensed** — unlike the
Apache-2.0 Qwen default, do not use them for commercial deployment without
checking the license terms. Validate JSON/citation behaviour on your own
materials before adopting either.

RAM figures are rough (model + context + app/embedding model) and CPU-only
generation slows roughly with model size; a GPU changes the picture. The
default Ollama timeout is 180 s so the 7B model has room on slower CPUs.
Switching models is only an env change — no re-indexing, because the
embedding model is unchanged:

```bash
ollama pull qwen2.5:7b-instruct
# .env already defaults to:
# OLLAMA_MODEL=qwen2.5:7b-instruct
# OLLAMA_TIMEOUT_SECONDS=180
```

Restart the app after changing `OLLAMA_MODEL`; the health check verifies
that exact model tag is present in Ollama and, when it is missing, shows
the exact `ollama pull <model>` command to run.

### OCR / Tesseract

`pytesseract` (installed by pip) is only a wrapper — OCR also needs the
**system Tesseract binary**, which pip cannot provide:

- **Windows:** install Tesseract manually (e.g. the UB-Mannheim build),
  include the Arabic language data, and set `TESSERACT_CMD` in `.env` if
  `tesseract` is not on your `PATH`.
- **macOS:** `brew install tesseract tesseract-lang`.
- **Linux:** `sudo apt install tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng`.
- **GitHub Codespaces:** the devcontainer setup installs Tesseract with
  Arabic + English data automatically.
- **Streamlit Community Cloud:** `packages.txt` already lists the apt
  packages, so OCR works there without extra steps.

Without Tesseract the app still runs; scanned/garbled pages simply cannot
be OCR'd and are reported as flagged/partial in the file summary.

## Sessions and data lifetime (honest limits)

Each Streamlit session is isolated under `data/sessions/<session-id>/`
(`uploads/` + `chroma/`, with its own collection). That prevents
cross-visitor leaks on a shared deployment, but it is **not** a durable
multi-user system:

- Sessions are **ephemeral**: a new browser session starts empty, and
  uploads/index may be lost when the session, app, or host restarts.
- There are no user accounts. What exists for a small shared deployment:
  an optional shared-password gate (`APP_PASSWORD`; empty = no gate, for
  local use), per-session quotas (`SESSION_MAX_FILES`,
  `SESSION_MAX_UPLOAD_MB`, `SESSION_MAX_QUESTIONS`; 0 = unlimited), and
  per-session sliding-window rate limits
  (`RATE_LIMIT_UPLOADS_PER_MINUTE`, `RATE_LIMIT_QUESTIONS_PER_MINUTE`).
  These are speed bumps, not security boundaries — the password is shared
  by everyone, quotas reset with a new session, and brute-force throttling
  is per-session only. Abandoned session folders are cleaned up
  automatically: once per process start, folders untouched for more than
  7 days are deleted (sessions active in the running process are never
  touched).
- Anyone with the app URL (and the shared password, if set) can use it
  and your configured LLM quota. A real multi-user deployment still needs
  SSO or a reverse proxy with authentication, per-user persistent
  storage, and server-side rate limiting — none of which this app
  provides.
- Indexing assumes a **single writer process** per index (the Streamlit
  app). Active-generation pointers live in collection metadata
  (`active_generation_*` keys); running two app processes against the
  same Chroma directory concurrently is not supported.

## Deploy from GitHub with Streamlit Community Cloud (demo-only)

Treat Streamlit Community Cloud as a **demo**, not production hosting:

1. Push this project folder's contents to a GitHub repository (the `app.py` file must be at the repository root). Verify `.env` and `data/` are not in the push (see the warning at the top).
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app and select that repository, branch, and `app.py`.
3. The repository includes `packages.txt`, `.streamlit/config.toml` (upload cap + theme), and a GitHub Actions test workflow. Streamlit Community Cloud does **not** honor a `runtime.txt` file (that is a Heroku convention, so this repo does not ship one): choose the Python version in the app's **Advanced settings** when deploying — pick 3.11 or 3.12 for the heavy stack (see the Python support note above).
4. Configure the deployment's **Secrets** with the same setting names used in `.env`. You need a reachable answer service — either a secured Ollama endpoint or cloud standby keys:

   ```toml
   # Option A: secured, reachable Ollama endpoint (localhost on Cloud is
   # the cloud container, NOT your computer):
   OLLAMA_BASE_URL = "https://YOUR-SECURE-OLLAMA-ENDPOINT"
   OLLAMA_MODEL = "qwen2.5:7b-instruct"
   OLLAMA_API_KEY = "your-gateway-token-here"
   # Option B (and/or): cloud standby keys.  With these set, Ollama may be
   # unreachable and answers come from Groq, then Gemini — remember the
   # privacy note above: questions + evidence chunks go to that provider.
   GROQ_API_KEY = "your-groq-key-here"
   GEMINI_API_KEY = "your-gemini-key-here"
   ```

   Do not expose an unauthenticated Ollama server to the public internet;
   use a secured private endpoint/gateway and `OLLAMA_API_KEY` auth.

**Hosting limits you must plan around:**

- **Ephemeral disk:** uploads and the Chroma index vanish on restart/redeploy. Per-session isolation still applies while the instance lives, but nothing is permanent user data.
- **Embedding-model memory:** the default `BAAI/bge-m3` is ~2.3 GB to download and load (the optional reranker is another ~2.3 GB — leave `RERANKER_ENABLED=false` on Cloud). Cold starts are slow and small instances can OOM. For Cloud demos a lighter multilingual model such as `intfloat/multilingual-e5-small` works, **but** lighter models have short context windows (e5-small: 512 tokens; `paraphrase-multilingual-MiniLM-L12-v2`: 128) versus the default 800-token chunks — you must also lower `CHUNK_MAX_TOKENS` below the model's limit (e.g. `CHUNK_MAX_TOKENS=400` for e5-small) and re-index. The app checks this at model load and refuses with an explanatory error instead of silently truncating chunks. e5 `query:`/`passage:` prefixes are added automatically. Note: changing the embedding model against an existing index is rejected with an explanatory error rather than silently mixing vectors — use a fresh data directory/collection for a new model.
- **Upload cap:** `.streamlit/config.toml` sets `maxUploadSize = 100` (MB), matching the default `MAX_PDF_SIZE_MB=100`. If you change one, change the other.
- GitHub stores the code; it does not run the app.

## Configuration

Copy `.env.example` to `.env` locally, or add the same keys to Streamlit Cloud Secrets. Environment variables take precedence over Streamlit secrets. Empty values are treated as unset. Common settings:

- `UI_LANGUAGE`: `arabic` (default) or `english`.
- `EMBEDDING_MODEL`: default `BAAI/bge-m3` (multilingual Arabic / English); see the memory warning above for a lighter option.
- `EMBEDDING_DEVICE`: default `cpu`.
- `OLLAMA_BASE_URL`, `OLLAMA_MODEL` (default `qwen2.5:7b-instruct`):
  primary inference endpoint and model; see hardware tiers above.
- `OLLAMA_TIMEOUT_SECONDS` (default `180`): local generation timeout,
  sized for the 7B default on CPU.
- `OLLAMA_API_KEY`: optional Bearer token for a secured Ollama gateway.
- `OLLAMA_NUM_CTX`: Ollama context window (default `8192`); evidence prompts need more than Ollama's 4096 default.
- `OLLAMA_NUM_PREDICT`: answer-generation token budget (default `800`).
- `GROQ_API_KEY`, `GROQ_MODEL` (default `openai/gpt-oss-120b`): first standby.
- `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-3.6-flash`): second standby.
- `RETRIEVAL_TOP_K`: number of passages to retrieve (default `6`).
- `ABSTENTION_THRESHOLD`: minimum combined dense+BM25 relevance score (default `0.35`). **This value is not calibrated for your materials** — see "Calibrating the abstention threshold" below.
- `RERANKER_ENABLED`: optional cross-encoder reranking; `RERANKER_ABSTENTION_THRESHOLD` (default `0.5`) gates its sigmoid score separately.
- `MAX_PDF_SIZE_MB`: per-file upload limit (default `100`; keep `.streamlit/config.toml`'s `maxUploadSize` in sync).
- `OCR_ENABLED_BY_DEFAULT`, `OCR_LANGUAGES`, `TESSERACT_CMD`: OCR defaults.
- `OCR_MAX_PAGE_PIXELS` (default `40000000`), `OCR_TIME_BUDGET_SECONDS`
  (default `600`, 0 = no budget): OCR resource limits — huge pages are
  rendered at reduced DPI and pages past the per-file OCR time budget are
  flagged instead of exhausting memory/time.
- `DATA_DIR`: where session data lives. The UI index for a session is
  always `DATA_DIR/sessions/<session-id>/chroma` with collection
  `session_<session-id>`. `CHROMA_DIR` / `CHROMA_COLLECTION` apply only
  to direct/programmatic use of `ingestion.py`/`retriever.py` (scripts,
  eval) and do **not** control the UI's per-session index.
- `APP_PASSWORD`: optional shared-password gate for the UI (empty = no
  gate). `SESSION_MAX_FILES` (20), `SESSION_MAX_UPLOAD_MB` (200),
  `SESSION_MAX_QUESTIONS` (100), `RATE_LIMIT_UPLOADS_PER_MINUTE` (10),
  `RATE_LIMIT_QUESTIONS_PER_MINUTE` (20): per-session quotas/rate limits,
  0 = unlimited. See "Sessions and data lifetime" for honest limits.
- `ALLOW_CLOUD_FALLBACK` (default `true`): admin/server policy for cloud
  providers. `true` lets the always-on standby chain work in both
  provider modes. `false` disables cloud entirely in both modes
  (Ollama-primary becomes Ollama-only; Groq-primary cannot answer).
- `VERIFY_SUPPORT_WITH_LLM` (default `false`): optional extra LLM call
  verifying each answer against its cited evidence.

See `.env.example` for all options. Keep `.env` and `secrets.toml` private. A bad setting shows a friendly configuration error page in the app instead of a traceback.

### Calibrating the abstention threshold

`ABSTENTION_THRESHOLD=0.35` is a starting guess, not a measured optimum —
the right value depends on your PDFs, language mix, and embedding model,
so it cannot be calibrated without real course material. To calibrate:

1. Collect ~20 questions your files definitely answer and ~20 they
   definitely do not (include near-topic questions, not just unrelated
   ones — those are the hard cases).
2. For each question, note whether the app answered or abstained. The
   sidebar slider ("Minimum answer relevance") changes the threshold
   live without restarting.
3. If answerable questions abstain, lower the threshold in ~0.05 steps;
   if unanswerable ones get confident answers, raise it. Pick the value
   where both error kinds are rare, then set it in `.env`.

`eval.py` automates the same idea against its fixture (including
near-topic unanswerable cases); extend its case list with your own
questions for a repeatable check after changing models or chunking.

### Known UI limitation: uploads run on the main thread

Parsing/embedding runs inside the Streamlit script run, so the session
shows a progress bar but cannot answer questions until ingestion
finishes, and very large books take a while. This is a Streamlit
execution-model limitation; moving ingestion to a background worker with
a job queue is future work, not a setting.

## Evaluation

`eval.py` scores retrieval (hit rate, Recall@1/3/5, MRR), **answer
correctness**, citation validity (abstained answerable cases stay in the
denominator), and abstention (including LLM-level refusals), split by
language (Arabic/English), and exits nonzero below thresholds. The
built-in fixture has 48 cases (30 answerable / 18 unanswerable, 13
Arabic), including table-content, equation-like, OCR-noise, and
near-topic unanswerable questions:

```bash
# Evaluate an existing PDF (used as-is, NEVER overwritten):
python eval.py --pdf path/to/lecture.pdf --output eval_report.json
# Or generate the sample fixture to an explicit new path and evaluate it
# (refuses to overwrite an existing file):
python eval.py --generate-fixture /tmp/eval_fixture.pdf
```

Known limitation: the fixture's Arabic sentence is inserted unshaped, so
Arabic cases exercise the reversed-text repair path rather than a perfectly
shaped Arabic PDF.

## Tests

The unit tests mock chromadb / sentence-transformers / torch, so the light
install is enough (this is what CI's gating job uses, on Python 3.11,
3.12 and 3.13 for the light dependency set; the heavy stack is verified on
3.11 in CI and was run on 3.12 in a Codespace, while 3.13 heavy is
unverified). One `heavy`-marked integration test uses real chromadb and is
excluded from the light job:

```bash
pip install pytest ruff streamlit PyMuPDF python-dotenv rank-bm25 pytesseract Pillow
pytest -q
ruff check .
```

Plain `pytest` from the project root works: `conftest.py` puts the root on
`sys.path` and pins every config environment variable to a safe test value
before any project module imports, so results never depend on your local
`.env` (and no `.env` values enter the test process).

For the full runtime stack (also installs torch etc.):

```bash
pip install -r requirements-dev.txt
pytest -q
```

GitHub Actions runs the light job (`-m "not heavy"`) on pushes/PRs and a
heavy full-stack job weekly/on demand; the heavy job runs the real-Chroma
integration test (`-m heavy`) plus the full suite. Dependabot proposes
weekly pip and GitHub Actions updates (`.github/dependabot.yml`); major
streamlit/chromadb upgrades still need deliberate review and a heavy run.

To check live Groq/Gemini keys/models without running the app (opt-in;
reads keys from the environment only, sends one tiny fixed prompt per
configured provider, prints provider/model/status/latency only — never
content or keys):

```bash
GROQ_API_KEY=... GEMINI_API_KEY=... python scripts/smoke_providers.py
```

## Dependency reproducibility

Direct dependencies in `requirements.txt` are pinned. Transitive ones
(torch, numpy, tokenizers, ...) are resolved by pip at install time; a
`constraints.txt` snapshot of one full resolution is included for
reproducible installs:

```bash
pip install -r requirements.txt -c constraints.txt
```

Honest caveats: `constraints.txt` was generated with pip-tools
(`pip-compile`) on CPython 3.12 / Linux x86_64. It is a platform/Python
snapshot, not a universal lock — Linux-only pins (nvidia-*/cuda-*/
triton/uvloop) are inert elsewhere (a constraint only binds packages
actually being installed), but on a different Python version some pins
may have no matching wheel. Regenerate it on the target platform/Python
(`pip-compile --output-file=constraints.txt requirements.txt`, then strip
extras from pin lines — pip rejects extras in constraints) instead of
forcing this file. `requirements.txt` remains the source of truth for
direct dependencies.

One pin needs explanation: `posthog==3.5.0` is not imported by this
project — chromadb depends on it for telemetry, and newer posthog releases
broke chromadb 0.6.3's telemetry client. Telemetry is disabled in code;
remove the pin only together with a chromadb upgrade that no longer needs
it.

## Project structure

```text
.devcontainer/      Codespaces provisioning (Python 3.12, Ollama, model pull)
start.sh            One-command installer + runner (venv, deps, Ollama, UI)
app.py              Streamlit UI (per-session isolation, sanitized rendering)
config.py           Environment / secrets configuration
parser.py           PDF extraction
cleaner.py          Text cleanup
ingestion.py        Chunking, embeddings, Chroma indexing
retriever.py        Dense + BM25 hybrid retrieval
llm.py              Ollama/Groq/Gemini fallback adapter, citation validation
health.py           Provider health checks
prompts.py          Grounded-answer prompts
eval.py             Offline evaluation harness (never overwrites its input)
scripts/smoke_providers.py  Opt-in live Groq/Gemini key/model smoke test
docs/VERIFICATION_REPORT.md  What has actually been verified, and how
constraints.txt     Transitive-dependency constraints snapshot (see above)
conftest.py         Test bootstrap (path + env isolation)
.streamlit/         Streamlit server/theme config (config.toml)
tests/              Unit tests
```
