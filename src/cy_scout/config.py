from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_BUNDLE_PATH = Path(
    os.getenv("CY_SCOUT_BUNDLE_PATH", "artifacts/models/cy_scout_model_bundle.joblib")
)
DEFAULT_MODEL_PATH = DEFAULT_BUNDLE_PATH
DEFAULT_INDEX_PATH = None
FOUNDRY_LOCAL_BASE_URL = os.getenv("FOUNDRY_LOCAL_BASE_URL", "")
FOUNDRY_LOCAL_MODEL = os.getenv("FOUNDRY_LOCAL_MODEL", "")
