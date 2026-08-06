#!/usr/bin/env bash
set -u

PROJECT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$PROJECT_DIR"

FOUNDRY_MODEL_ALIAS="${FOUNDRY_LOCAL_MODEL_ALIAS:-qwen3-4b}"
if [ -n "${FOUNDRY_LOCAL_MODEL_DEVICE:-}" ]; then
  FOUNDRY_MODEL_DEVICE="$FOUNDRY_LOCAL_MODEL_DEVICE"
elif [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
  FOUNDRY_MODEL_DEVICE="GPU"
else
  FOUNDRY_MODEL_DEVICE="Auto"
fi

warn() {
  printf 'Foundry Local warning: %s\n' "$1" >&2
}

write_env_value() {
  key="$1"
  value="$2"
  env_file="$PROJECT_DIR/.env"

  if [ ! -f "$env_file" ]; then
    cp "$PROJECT_DIR/.env.example" "$env_file"
  fi

  temp_file="$(mktemp "${TMPDIR:-/tmp}/cy-scout-env.XXXXXX")" || return 1
  awk -v key="$key" -v value="$value" '
    BEGIN { updated = 0 }
    index($0, key "=") == 1 {
      print key "=" value
      updated = 1
      next
    }
    { print }
    END {
      if (!updated) {
        print key "=" value
      }
    }
  ' "$env_file" > "$temp_file"
  mv "$temp_file" "$env_file"
}

install_python_sdk() {
  if [ ! -x "$PROJECT_DIR/.venv/bin/python" ]; then
    return 0
  fi
  if "$PROJECT_DIR/.venv/bin/python" -c 'import foundry_local_sdk' \
      >/dev/null 2>&1; then
    return 0
  fi
  echo "Installing the optional Foundry Local Python SDK..."
  if ! "$PROJECT_DIR/.venv/bin/python" -m pip install -e ".[rag]"; then
    warn "Python SDK installation failed; deterministic explanations remain available."
  fi
}

install_foundry_cli() {
  if command -v foundry >/dev/null 2>&1; then
    return 0
  fi
  if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    warn "automatic CLI installation currently supports Apple-silicon macOS only."
    return 1
  fi
  if ! command -v brew >/dev/null 2>&1; then
    warn "Homebrew is required for automatic Foundry Local installation."
    return 1
  fi

  echo "Installing Foundry Local with Homebrew..."
  if ! brew tap microsoft/foundrylocal; then
    warn "the Microsoft Foundry Local Homebrew tap could not be added."
    return 1
  fi
  if ! brew install foundrylocal; then
    warn "the Foundry Local CLI could not be installed."
    return 1
  fi
}

prepare_scientific_rag() {
  if [ "${CY_SCOUT_SKIP_RAG_BUILD:-0}" = "1" ]; then
    echo "Skipping optional scientific RAG index setup."
    return 0
  fi
  if [ ! -x "$PROJECT_DIR/.venv/bin/cy-scout" ]; then
    warn "CY-Scout CLI is unavailable; the scientific RAG index was not built."
    return 0
  fi
  if "$PROJECT_DIR/.venv/bin/cy-scout" rag-status >/dev/null 2>&1; then
    echo "Reusing the existing scientific RAG index."
    return 0
  fi

  echo "Building the optional scientific RAG index..."
  if ! "$PROJECT_DIR/.venv/bin/cy-scout" rag-build; then
    warn "scientific RAG setup failed; bounded Foundry Q&A remains available."
  fi
}

resolve_loaded_model_id() {
  endpoint="$1"
  alias="$2"
  device="$3"
  "$PROJECT_DIR/.venv/bin/python" - "$endpoint" "$alias" "$device" <<'PY'
import json
import sys
import urllib.request

endpoint = sys.argv[1].rstrip("/")
alias = sys.argv[2]
device = sys.argv[3].lower()
with urllib.request.urlopen(f"{endpoint}/v1/models", timeout=5) as response:
    payload = json.load(response)
model_ids = [
    item.get("id")
    for item in payload.get("data", [])
    if isinstance(item, dict) and isinstance(item.get("id"), str)
]
normalized_alias = alias.lower()
device_token = f"-{device}" if device in {"cpu", "gpu", "npu"} else None
selected = next(
    (model_id for model_id in model_ids if model_id.lower() == normalized_alias),
    None,
)
if selected is None and device_token is not None:
    selected = next(
        (
            model_id
            for model_id in model_ids
            if normalized_alias in model_id.lower()
            and device_token in model_id.lower()
        ),
        None,
    )
if selected is None:
    selected = next(
        (model_id for model_id in model_ids if normalized_alias in model_id.lower()),
        None,
    )
if selected is None:
    raise SystemExit(1)
print(selected)
PY
}

if [ "${CY_SCOUT_SKIP_FOUNDRY_LOCAL:-0}" = "1" ]; then
  echo "Skipping optional Foundry Local setup."
  exit 0
fi

install_python_sdk
if ! install_foundry_cli; then
  exit 0
fi

echo "Preparing Foundry Local model '$FOUNDRY_MODEL_ALIAS' on $FOUNDRY_MODEL_DEVICE..."
if ! foundry service start; then
  if ! foundry service restart; then
    warn "the local service could not be started."
    exit 0
  fi
fi

if ! foundry model download "$FOUNDRY_MODEL_ALIAS" --device "$FOUNDRY_MODEL_DEVICE"; then
  warn "model download failed; deterministic explanations remain available."
  exit 0
fi

prepare_scientific_rag

if ! foundry model load "$FOUNDRY_MODEL_ALIAS" --device "$FOUNDRY_MODEL_DEVICE"; then
  warn "the model could not be loaded; it may already be active."
fi

status_output="$(foundry service status 2>&1)"
endpoint="$(printf '%s\n' "$status_output" | sed -nE \
  's#.*(https?://(127\.0\.0\.1|localhost):[0-9]+)/?.*#\1#p' | sed -n '1p')"
if [ -z "$endpoint" ]; then
  warn "the service endpoint could not be read from 'foundry service status'."
  exit 0
fi

loaded_model_id="$FOUNDRY_MODEL_ALIAS"
if resolved_model_id="$(
  resolve_loaded_model_id \
    "$endpoint" \
    "$FOUNDRY_MODEL_ALIAS" \
    "$FOUNDRY_MODEL_DEVICE" \
    2>/dev/null
)"; then
  loaded_model_id="$resolved_model_id"
fi

write_env_value "FOUNDRY_LOCAL_BASE_URL" "$endpoint"
write_env_value "FOUNDRY_LOCAL_MODEL" "$loaded_model_id"
write_env_value "FOUNDRY_LOCAL_MODEL_ALIAS" "$FOUNDRY_MODEL_ALIAS"

echo "Foundry Local is ready."
echo "Endpoint: $endpoint"
echo "Chat model: $loaded_model_id"
