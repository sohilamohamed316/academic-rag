#!/usr/bin/env bash
# Codespaces provisioning (postCreate).  Delegates runtime installation
# to the standalone ./start.sh --install-only so both paths install the
# exact same stack, then adds dev/test dependencies into the same .venv.
# Idempotent; a slow model pull continues in the background (see start.sh)
# instead of failing setup.
set -u

cd "$(dirname "$0")/.." || exit 1

if ! bash ./start.sh --install-only; then
  echo "ERROR: runtime installation failed; see output above." >&2
  exit 1
fi

echo "==> Installing dev/test dependencies into .venv"
if ! .venv/bin/python -m pip install --disable-pip-version-check \
    -r requirements-dev.txt; then
  echo "ERROR: dev/test dependency installation failed." >&2
  exit 1
fi

echo "==> Codespaces setup complete. Start the app with: ./start.sh"
exit 0
