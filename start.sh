#!/usr/bin/env bash
# One-command installer + runner for Academic RAG.
#
#   ./start.sh                install everything needed, then run the UI
#   ./start.sh --install-only install everything, do not run the UI
#
# Idempotent: safe to run repeatedly in GitHub Codespaces (with or
# without the devcontainer) or locally.  Existing .venv, installed
# packages, a running Ollama, and a pulled model are all reused.
set -euo pipefail

cd "$(dirname "$0")"

INSTALL_ONLY=0
case "${1:-}" in
  "") ;;
  --install-only) INSTALL_ONLY=1 ;;
  -h|--help)
    echo "Usage: ./start.sh [--install-only]"
    echo "Installs Python deps, Tesseract, Ollama + model, then runs the UI."
    exit 0
    ;;
  *)
    echo "ERROR: unknown argument: $1" >&2
    echo "Usage: ./start.sh [--install-only]" >&2
    exit 2
    ;;
esac

step() { printf '\n==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

echo "Academic RAG — one-command setup + run"
echo "أهلاً بيك — هنجهز كل حاجة ونشغل المشروع"

# ---------------------------------------------------------------------------
# 1. Load .env if present (existing environment / Codespaces secrets win).
#    Values are never printed; only key presence is reported below.
# ---------------------------------------------------------------------------
if [ -f .env ]; then
  step "Loading .env (values are not printed)"
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    # Trim leading whitespace; skip blanks and comments.
    line="${line#"${line%%[![:space:]]*}"}"
    case "$line" in
      ""|\#*) continue ;;
      export\ *) line="${line#export }" ;;
    esac
    case "$line" in
      *=*) ;;
      *) continue ;;
    esac
    key="${line%%=*}"
    value="${line#*=}"
    # Only accept valid environment variable names.
    case "$key" in
      *[!A-Za-z0-9_]*|[0-9]*|"") continue ;;
    esac
    # Strip one pair of surrounding quotes, if present.
    case "$value" in
      \"*\") value="${value#\"}"; value="${value%\"}" ;;
      \'*\') value="${value#\'}"; value="${value%\'}" ;;
    esac
    if [ -z "${!key:-}" ]; then
      export "$key=$value"
    fi
  done < .env
fi

MODEL="${OLLAMA_MODEL:-qwen2.5:7b-instruct}"
export OLLAMA_MODEL="$MODEL"
if [ -n "${GROQ_API_KEY:-}" ]; then groq_present="yes"; else groq_present="no"; fi
if [ -n "${GEMINI_API_KEY:-}" ]; then gemini_present="yes"; else gemini_present="no"; fi
echo "Cloud keys configured: GROQ_API_KEY=$groq_present GEMINI_API_KEY=$gemini_present"
echo "Ollama model: $MODEL"

# ---------------------------------------------------------------------------
# 2. Python venv (3.12 preferred, then 3.11, then python3 if compatible).
# ---------------------------------------------------------------------------
step "Checking Python and virtual environment (.venv)"
python_version_ok() {
  "$1" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, 12) else 1)' \
    >/dev/null 2>&1
}

PYTHON_BIN=""
for candidate in python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && python_version_ok "$candidate"; then
    PYTHON_BIN="$candidate"
    break
  fi
done
if [ -z "$PYTHON_BIN" ]; then
  fail "Python 3.11 or 3.12 is required for the verified heavy stack. Install Python 3.12 (or rebuild the Codespace with the devcontainer) and re-run ./start.sh"
fi
echo "Using $PYTHON_BIN ($($PYTHON_BIN --version 2>&1))"

if [ -x .venv/bin/python ] && python_version_ok .venv/bin/python; then
  echo "Reusing existing .venv ($(.venv/bin/python --version 2>&1))"
else
  if [ -e .venv ]; then
    fail ".venv exists but is not a working Python 3.11/3.12 venv. Remove it (rm -rf .venv) and re-run ./start.sh"
  fi
  echo "Creating .venv ..."
  "$PYTHON_BIN" -m venv .venv || fail "Could not create .venv with $PYTHON_BIN"
fi
VENV_PYTHON=".venv/bin/python"
# Activate for any child tools that expect VIRTUAL_ENV/PATH.
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"

step "Installing Python dependencies (requirements.txt)"
"$VENV_PYTHON" -m pip install --disable-pip-version-check --upgrade pip \
  || fail "pip upgrade failed; check network access and re-run ./start.sh"
"$VENV_PYTHON" -m pip install --disable-pip-version-check -r requirements.txt \
  || fail "Python dependency installation failed; see the pip output above"

# ---------------------------------------------------------------------------
# 3. Tesseract OCR (Arabic + English), if missing.
# ---------------------------------------------------------------------------
step "Checking Tesseract OCR (Arabic + English)"
if command -v tesseract >/dev/null 2>&1; then
  echo "Tesseract already installed: $(tesseract --version 2>/dev/null | head -n 1)"
elif command -v apt-get >/dev/null 2>&1 && command -v sudo >/dev/null 2>&1; then
  if sudo apt-get update && sudo apt-get install -y \
      tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng; then
    echo "Tesseract installed."
  else
    warn "Tesseract install failed; OCR will be unavailable, but text-based PDFs still work."
  fi
else
  warn "Tesseract is missing and apt-get/sudo are unavailable; OCR will be unavailable, but text-based PDFs still work."
fi

# ---------------------------------------------------------------------------
# 4. Ollama: install if missing, start if not running, pull the model.
# ---------------------------------------------------------------------------
step "Checking Ollama"
if ! command -v ollama >/dev/null 2>&1 && [ -x "$HOME/.local/bin/ollama" ]; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if command -v ollama >/dev/null 2>&1; then
  echo "Ollama already installed: $(ollama --version 2>/dev/null || echo present)"
else
  command -v curl >/dev/null 2>&1 \
    || fail "curl is required to install Ollama; install curl and re-run ./start.sh"
  echo "Installing Ollama (official install script) ..."
  curl -fsSL -A "academic-rag/1.0" https://ollama.com/install.sh | sh \
    || fail "Ollama installation failed; see https://ollama.com/download"
  hash -r 2>/dev/null || true
  if ! command -v ollama >/dev/null 2>&1 && [ -x "$HOME/.local/bin/ollama" ]; then
    export PATH="$HOME/.local/bin:$PATH"
  fi
  command -v ollama >/dev/null 2>&1 \
    || fail "Ollama installed but the ollama binary is not on PATH; open a new terminal and re-run ./start.sh"
fi

OLLAMA_LOG="${TMPDIR:-/tmp}/academic-rag-ollama.log"
PULL_LOG="${TMPDIR:-/tmp}/academic-rag-ollama-pull.log"

ollama_ready() {
  "$VENV_PYTHON" - <<'PY' >/dev/null 2>&1
import urllib.request

# Explicit UA: urllib's default is blocked by some CDNs (Cloudflare 1010).
request = urllib.request.Request(
    "http://127.0.0.1:11434/api/tags",
    headers={"User-Agent": "academic-rag/1.0"},
)
try:
    with urllib.request.urlopen(request, timeout=2) as response:
        raise SystemExit(0 if response.status == 200 else 1)
except Exception:
    raise SystemExit(1)
PY
}

if ollama_ready; then
  echo "Ollama is already running."
else
  step "Starting Ollama in the background (log: $OLLAMA_LOG)"
  nohup ollama serve >>"$OLLAMA_LOG" 2>&1 &
  for _ in $(seq 1 30); do
    if ollama_ready; then
      break
    fi
    sleep 1
  done
  if ! ollama_ready; then
    echo "Last Ollama log lines:" >&2
    tail -n 20 "$OLLAMA_LOG" >&2 2>/dev/null || true
    fail "Ollama did not become ready on http://127.0.0.1:11434; see $OLLAMA_LOG"
  fi
  echo "Ollama is running."
fi

step "Checking model $MODEL"
if ollama list 2>/dev/null | awk 'NR > 1 {print $1}' | grep -Fxq "$MODEL"; then
  echo "Model $MODEL is already present."
else
  echo "Pulling $MODEL (first time downloads several GB; please wait) ..."
  pull_ok=0
  if command -v timeout >/dev/null 2>&1; then
    if timeout 1200 ollama pull "$MODEL"; then pull_ok=1; fi
  else
    if ollama pull "$MODEL"; then pull_ok=1; fi
  fi
  if [ "$pull_ok" -eq 1 ]; then
    echo "Model $MODEL ready."
  else
    # A slow network must not block the UI forever: keep pulling in the
    # background; the health banner shows the exact pull command and
    # cloud fallback (if configured + enabled) works meanwhile.
    warn "Model pull did not finish; continuing it in the background (log: $PULL_LOG)."
    warn "The UI will open now; local answers work once the pull completes."
    nohup ollama pull "$MODEL" >>"$PULL_LOG" 2>&1 &
  fi
fi

if [ "$INSTALL_ONLY" -eq 1 ]; then
  step "Install complete (--install-only). Run ./start.sh to open the UI."
  exit 0
fi

# ---------------------------------------------------------------------------
# 5. Run the UI.  Bind all interfaces on 8501 for the Codespaces forwarded
#    port; CORS/XSRF checks are disabled for that proxy URL, so keep the
#    forwarded port PRIVATE (the default) -- set APP_PASSWORD before ever
#    making it public.
# ---------------------------------------------------------------------------
step "Starting Academic RAG UI on port 8501"
echo "In Codespaces: open the Ports tab and click the globe for port 8501."
exec "$VENV_PYTHON" -m streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false \
  --browser.gatherUsageStats false
