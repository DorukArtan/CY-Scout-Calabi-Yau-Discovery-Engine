from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL_PATH = Path(os.getenv("CY_SCOUT_MODEL_PATH", "artifacts/models/baseline.joblib"))
DEFAULT_INDEX_PATH = Path(os.getenv("CY_SCOUT_INDEX_PATH", "artifacts/indexes/nearest.joblib"))
FOUNDRY_LOCAL_BASE_URL = os.getenv("FOUNDRY_LOCAL_BASE_URL", "")
FOUNDRY_LOCAL_MODEL = os.getenv("FOUNDRY_LOCAL_MODEL", "")
