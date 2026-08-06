#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

if [ ! -x ".venv/bin/cy-scout" ] || \
   [ ! -x ".venv/bin/streamlit" ] || \
   ! .venv/bin/python -c 'import torch' >/dev/null 2>&1; then
  ./setup.sh
else
  .venv/bin/cy-scout setup
  ./scripts/setup_foundry_local.sh
fi

exec .venv/bin/streamlit run src/cy_scout/app/streamlit_app.py
