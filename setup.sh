#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python 3.11 or newer is required." >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))'; then
  echo "Python 3.11 or newer is required." >&2
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Creating the local Python environment..."
  "$PYTHON_BIN" -m venv .venv
fi

echo "Installing CY-Scout and inference dependencies..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[inference]"

echo "Installing the verified V4 model..."
.venv/bin/cy-scout setup

echo "Preparing optional Foundry Local support..."
./scripts/setup_foundry_local.sh

echo
echo "CY-Scout is ready. Start it with: ./run.sh"
