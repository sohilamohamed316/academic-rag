#!/usr/bin/env bash
# Idempotently start Ollama in the background.  Never fail Codespaces
# startup: if Ollama is missing or slow, the app still opens and its
# health banner explains what to run.
set -u

MODEL="${OLLAMA_MODEL:-qwen2.5:7b-instruct}"
LOG_FILE="${TMPDIR:-/tmp}/academic-rag-ollama.log"
PULL_LOG_FILE="${TMPDIR:-/tmp}/academic-rag-ollama-pull.log"

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed yet; run bash .devcontainer/setup.sh" >&2
  exit 0
fi

ollama_ready() {
  python3 - <<'PY' >/dev/null 2>&1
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

if ! ollama_ready; then
  nohup ollama serve >>"$LOG_FILE" 2>&1 &
  for _ in $(seq 1 30); do
    if ollama_ready; then
      break
    fi
    sleep 1
  done
fi

if ollama_ready; then
  echo "Ollama is running on http://127.0.0.1:11434"
  # After a rebuild the model may be gone even though the workspace
  # survived.  Pull in the background so startup is never blocked; the
  # app health banner shows the exact pull command meanwhile.
  if ! ollama list 2>/dev/null | awk 'NR > 1 {print $1}' | grep -Fxq "$MODEL"; then
    echo "Model $MODEL is missing; pulling it in the background."
    echo "Progress log: $PULL_LOG_FILE"
    nohup ollama pull "$MODEL" >>"$PULL_LOG_FILE" 2>&1 &
  fi
else
  echo "Ollama did not become ready yet; see $LOG_FILE" >&2
fi

exit 0
