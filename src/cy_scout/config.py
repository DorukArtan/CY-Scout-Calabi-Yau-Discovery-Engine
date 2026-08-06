from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_BUNDLE_PATH = Path(
    os.getenv("CY_SCOUT_BUNDLE_PATH", "artifacts/models/cy_scout_model_bundle.joblib")
)
DEFAULT_V4_LANDSCAPE_PATH = Path(
    os.getenv(
        "CY_SCOUT_V4_LANDSCAPE_PATH",
        "artifacts/models/cy_scout_model_bundle_v4.zip",
    )
)
DEFAULT_V4_MODEL_PATH = Path(
    os.getenv("CY_SCOUT_V4_MODEL_PATH", str(DEFAULT_V4_LANDSCAPE_PATH))
)
DEFAULT_MODEL_PATH = DEFAULT_V4_MODEL_PATH
DEFAULT_INDEX_PATH = None
DEFAULT_FOUNDRY_CHAT_MODEL = "phi-4-mini"
FOUNDRY_LOCAL_BASE_URL = os.getenv("FOUNDRY_LOCAL_BASE_URL", "")
FOUNDRY_LOCAL_MODEL = os.getenv("FOUNDRY_LOCAL_MODEL", DEFAULT_FOUNDRY_CHAT_MODEL)
FOUNDRY_LOCAL_EMBEDDING_MODEL = os.getenv(
    "FOUNDRY_LOCAL_EMBEDDING_MODEL",
    "qwen3-embedding-0.6b",
)
DEFAULT_RAG_MANIFEST_PATH = Path(
    os.getenv("CY_SCOUT_RAG_MANIFEST_PATH", "knowledge/sources.json")
)
DEFAULT_RAG_INDEX_PATH = Path(
    os.getenv(
        "CY_SCOUT_RAG_INDEX_PATH",
        "artifacts/indexes/scientific_rag.sqlite3",
    )
)
