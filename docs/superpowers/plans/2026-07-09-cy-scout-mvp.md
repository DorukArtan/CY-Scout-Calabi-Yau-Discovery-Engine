# CY-Scout MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first Python MVP foundation for CY-Scout with deterministic validation, feature extraction, Colab-callable training helpers, safe missing-model prediction behavior, API/UI skeletons, notebooks, and tests.

**Architecture:** Use a standard Python `src` layout. Keep deterministic CICY-style validation in `domain/`, ML feature/model code in `features/` and `models/`, optional explanation integrations in `explain/` and `foundry/`, and user interfaces in `cli.py`, `api/`, and `app/`. Prediction orchestration validates first, returns structured invalid or missing-artifact responses when appropriate, and only loads trained artifacts when files exist.

**Tech Stack:** Python 3.11+, Pydantic, NumPy, pandas, scikit-learn, joblib, FastAPI, uvicorn, Streamlit, python-dotenv, pytest, ruff, Jupyter notebooks.

## Global Constraints

- Project name: `cy-scout`.
- Python: `>=3.11`.
- Runtime dependencies: `numpy`, `pandas`, `pydantic`, `scikit-learn`, `joblib`, `fastapi`, `uvicorn`, `streamlit`, `python-dotenv`.
- Dev optional dependencies: `pytest`, `ruff`.
- Notebook optional dependencies: `jupyter`, `ipykernel`, `matplotlib`.
- CLI entry point: `cy-scout = cy_scout.cli:main`.
- Install command must work: `pip install -e ".[dev,notebook]"`.
- Do not run training locally during implementation.
- Do not run `cy-scout train`.
- Do not execute notebooks during implementation.
- Do not create real trained model artifacts by executing training.
- Tests must not require internet, Google Colab, Foundry Local, GPU, PyTorch, or pre-trained artifacts.
- Keep deterministic validation separate from ML prediction.
- Keep scientific claims conservative.
- Never call ML predictions mathematical proofs.
- Keep Foundry Local optional.
- Keep fixture data synthetic and small.
- Do not overwrite raw data.
- Reusable logic belongs in `src/cy_scout/`.

---

## File Structure

Create or modify these files:

- `pyproject.toml`: package metadata, dependencies, optional extras, CLI entry point, pytest/ruff config.
- `.gitignore`: Python, virtualenv, cache, notebook checkpoints, environment, generated artifacts, and OS metadata ignores.
- `.env.example`: Foundry and artifact path environment variables.
- `AGENTS.md`: durable future-agent guidance.
- `README.md`: user-facing setup, architecture, CLI/API/UI/notebook/Colab workflow, limitations.
- `data/fixtures/sample_cicy.csv`: synthetic toy fixture dataset.
- `data/raw/README.md`, `data/processed/README.md`, `data/papers/cicy_notes.md`: data-area documentation.
- `artifacts/models/.gitkeep`, `artifacts/indexes/.gitkeep`, `artifacts/reports/.gitkeep`: tracked artifact directories without model files.
- `src/cy_scout/__init__.py`: package version export.
- `src/cy_scout/config.py`: environment-backed artifact/default settings.
- `src/cy_scout/schemas.py`: Pydantic request/result models.
- `src/cy_scout/domain/matrix_io.py`: text matrix parsing.
- `src/cy_scout/domain/cicy.py`: deterministic validation.
- `src/cy_scout/data/loader.py`: CSV and fixture loading.
- `src/cy_scout/data/parser.py`: re-export or small parsing helpers for data ingestion.
- `src/cy_scout/data/splits.py`: small deterministic train/test split helper.
- `src/cy_scout/features/tabular.py`: `TabularFeatureExtractor`.
- `src/cy_scout/models/base.py`: protocol/base helpers for prediction-capable models.
- `src/cy_scout/models/baseline.py`: baseline Hodge model.
- `src/cy_scout/models/train.py`: Colab-callable training helpers.
- `src/cy_scout/models/predict.py`: prediction orchestration.
- `src/cy_scout/uncertainty/scoring.py`: entropy and confidence helpers.
- `src/cy_scout/similarity/nearest.py`: nearest-neighbor index.
- `src/cy_scout/explain/deterministic.py`: conservative Turkish deterministic explanation.
- `src/cy_scout/foundry/client.py`: optional Foundry Local client.
- `src/cy_scout/foundry/explainer.py`: Foundry-or-fallback explanation.
- `src/cy_scout/foundry/rag.py`: future RAG skeleton.
- `src/cy_scout/cli.py`: argparse CLI.
- `src/cy_scout/api/main.py`: FastAPI app.
- `src/cy_scout/app/streamlit_app.py`: Streamlit app.
- `notebooks/00_project_overview.ipynb`: overview notebook.
- `notebooks/01_data_exploration.ipynb`: fixture exploration notebook.
- `notebooks/02_colab_train_baseline_model.ipynb`: Colab training notebook.
- `notebooks/03_prediction_and_explanation_demo.ipynb`: local prediction/explanation demo notebook.
- `notebooks/04_error_analysis_colab.ipynb`: Colab error analysis notebook.
- `notebooks/05_gnn_experiment_placeholder.ipynb`: future graph experiment placeholder notebook.
- `tests/test_matrix_io.py`: parser tests.
- `tests/test_validator.py`: deterministic validation tests.
- `tests/test_features.py`: feature extractor tests.
- `tests/test_loader.py`: fixture loader tests.
- `tests/test_prediction_missing_model.py`: missing-artifact prediction tests.
- `tests/test_api.py`: API tests.
- `tests/test_foundry_fallback.py`: optional Foundry fallback tests.
- `tests/test_notebooks_exist.py`: notebook existence and JSON tests.

Every package directory must have an `__init__.py`.

---

### Task 1: Project Metadata, Docs, Directories, And Fixture Data

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Modify: `README.md`
- Create: `AGENTS.md`
- Create: `data/fixtures/sample_cicy.csv`
- Create: `data/raw/README.md`
- Create: `data/processed/README.md`
- Create: `data/papers/cicy_notes.md`
- Create: `artifacts/models/.gitkeep`
- Create: `artifacts/indexes/.gitkeep`
- Create: `artifacts/reports/.gitkeep`

**Interfaces:**
- Produces package metadata consumed by all later tasks.
- Produces fixture CSV consumed by `load_fixture_dataset()`.
- Produces documented commands used by final verification.

- [ ] **Step 1: Create project metadata and ignores**

Create `pyproject.toml` with this content:

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "cy-scout"
version = "0.1.0"
description = "Python MVP foundation for CY-Scout CICY-style matrix analysis"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
  "numpy",
  "pandas",
  "pydantic",
  "scikit-learn",
  "joblib",
  "fastapi",
  "uvicorn",
  "streamlit",
  "python-dotenv",
]

[project.optional-dependencies]
dev = ["pytest", "ruff"]
notebook = ["jupyter", "ipykernel", "matplotlib"]

[project.scripts]
cy-scout = "cy_scout.cli:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]
ignore = []
```

Create `.gitignore` with this content:

```gitignore
.DS_Store
.env
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
.ipynb_checkpoints/
*.egg-info/
build/
dist/
artifacts/models/*.joblib
artifacts/indexes/*.joblib
artifacts/reports/*
!artifacts/reports/.gitkeep
!artifacts/models/.gitkeep
!artifacts/indexes/.gitkeep
data/raw/*
!data/raw/README.md
data/processed/*
!data/processed/README.md
```

Create `.env.example` with this content:

```dotenv
FOUNDRY_LOCAL_BASE_URL=
FOUNDRY_LOCAL_MODEL=
CY_SCOUT_MODEL_PATH=artifacts/models/baseline.joblib
CY_SCOUT_INDEX_PATH=artifacts/indexes/nearest.joblib
```

- [ ] **Step 2: Create data and artifact directories**

Create:

```text
data/fixtures/
data/raw/
data/processed/
data/papers/
artifacts/models/
artifacts/indexes/
artifacts/reports/
```

Add empty `.gitkeep` files under the three artifact subdirectories.

- [ ] **Step 3: Add synthetic fixture CSV**

Create `data/fixtures/sample_cicy.csv` with exactly these columns and at least these 12 synthetic rows:

```csv
cicy_id,matrix_json,h11,h21,euler,representation_type,paired_cicy_id,is_favorable,is_product
toy_001,"[[3,0,1],[0,3,1]]",2,83,-162,canonical,,true,false
toy_002,"[[2,1,1],[1,2,1]]",3,75,-144,variant,toy_003,true,false
toy_003,"[[1,2,1],[2,1,1]]",3,75,-144,variant,toy_002,true,false
toy_004,"[[4,1],[1,4]]",1,89,-176,canonical,,false,false
toy_005,"[[2,0,1,1],[0,2,1,1]]",4,68,-128,canonical,,true,false
toy_006,"[[1,1,1],[2,1,0],[0,1,2]]",5,61,-112,split,,false,false
toy_007,"[[3,1],[0,2],[1,1]]",2,50,-96,split,,true,false
toy_008,"[[1,0,2],[1,2,0],[2,0,1]]",6,48,-84,canonical,,false,false
toy_009,"[[2,2,1],[1,0,2]]",3,45,-84,canonical,,true,false
toy_010,"[[1,1,0,1],[0,1,1,1],[1,0,1,1]]",7,39,-64,split,,false,false
toy_011,"[[5,1],[1,1],[0,2]]",2,34,-64,canonical,,false,true
toy_012,"[[2,0,1],[1,1,1],[0,2,1]]",8,30,-44,canonical,,true,false
```

All `euler` values must equal `2 * (h11 - h21)`.

- [ ] **Step 4: Add future-agent guidance**

Create `AGENTS.md` with these rules:

```markdown
# CY-Scout Agent Guidance

- Keep scientific claims conservative.
- Never call ML predictions mathematical proofs.
- Keep deterministic validation separate from ML prediction.
- Keep Foundry Local optional.
- Add tests for new core functionality.
- Keep fixture data synthetic and small.
- Do not overwrite raw data.
- Reusable logic belongs in `src/cy_scout/`.
- Notebooks are for demos and Colab training workflows.
- Do not run training locally unless explicitly requested by the user.
- Always try to run `pytest` before finishing.
```

- [ ] **Step 5: Add data-area documentation**

Create `data/raw/README.md`:

```markdown
# Raw Data

Place real CICY datasets here in a future phase. Do not overwrite or rewrite raw data in automated workflows.
```

Create `data/processed/README.md`:

```markdown
# Processed Data

Processed datasets can be written here in later phases. The MVP tests do not require this directory.
```

Create `data/papers/cicy_notes.md`:

```markdown
# CICY Notes

This directory is reserved for local notes and papers used in future retrieval experiments. The MVP does not require RAG or external network access.
```

- [ ] **Step 6: Replace README with MVP documentation**

Write `README.md` with sections covering:

```markdown
# CY-Scout

CY-Scout is a local research-oriented Python MVP for analyzing CICY-style Calabi-Yau configuration matrices. This first phase is a working foundation, not a final scientific model.

## What This MVP Does

- Validates CICY-style matrix inputs deterministically.
- Extracts reusable tabular features from matrices.
- Provides baseline model and training helpers for Google Colab.
- Loads trained artifacts only when they exist.
- Returns helpful missing-model messages before artifacts exist.
- Exposes CLI, FastAPI, Streamlit, and notebook workflows.

## What It Does Not Do Yet

- It does not train a model locally as part of setup.
- It does not provide mathematical proofs.
- It does not claim to discover new Calabi-Yau manifolds.
- It does not treat fixture metrics as scientifically meaningful.

## Architecture

```text
input matrix
  -> deterministic validation
  -> feature extraction
  -> optional trained artifacts
  -> prediction result and conservative explanation
```

Deterministic validation is separate from ML prediction.

## Setup

```bash
pip install -e ".[dev,notebook]"
```

## Tests

```bash
pytest
```

## CLI

```bash
cy-scout validate --matrix "[[3,0,1],[0,3,1]]"
cy-scout predict --matrix "[[3,0,1],[0,3,1]]"
cy-scout train-info
```

Prediction before training should return a structured warning instead of crashing.

## API

```bash
uvicorn cy_scout.api.main:app --reload
```

Endpoints:

- `GET /health`
- `POST /predict`

## Streamlit

```bash
streamlit run src/cy_scout/app/streamlit_app.py
```

## Google Colab Training Workflow

Training is intended to be run in Google Colab using:

```text
notebooks/02_colab_train_baseline_model.ipynb
```

After Colab training, download or copy artifacts to:

```text
artifacts/models/baseline.joblib
artifacts/indexes/nearest.joblib
```

Only after artifacts exist should local prediction produce ML estimates:

```bash
cy-scout predict --matrix "[[3,0,1],[0,3,1]]"
```

Do not use `cy-scout train` as a required local command.

## Notebooks

```bash
jupyter notebook
```

The notebooks are lightweight demos and Colab workflows. They call package code from `src/cy_scout/`.

## Optional Foundry Local

Copy `.env.example` to `.env` and configure:

```dotenv
FOUNDRY_LOCAL_BASE_URL=
FOUNDRY_LOCAL_MODEL=
CY_SCOUT_MODEL_PATH=artifacts/models/baseline.joblib
CY_SCOUT_INDEX_PATH=artifacts/indexes/nearest.joblib
```

Foundry Local is optional. If it is not configured or unavailable, CY-Scout uses deterministic fallback explanations.

## Data Notice

`data/fixtures/sample_cicy.csv` is synthetic toy data for tests and demos. It is not a real scientific CICY dataset and is not scientifically meaningful.

Real CICY data should later be placed under `data/raw/`.
```

- [ ] **Step 7: Run metadata sanity checks**

Run:

```bash
python - <<'PY'
from pathlib import Path
import tomllib
tomllib.loads(Path("pyproject.toml").read_text())
print("pyproject ok")
PY
```

Expected: prints `pyproject ok`.

Run:

```bash
python - <<'PY'
import csv
from pathlib import Path
rows = list(csv.DictReader(Path("data/fixtures/sample_cicy.csv").open()))
assert len(rows) >= 12
for row in rows:
    assert int(row["euler"]) == 2 * (int(row["h11"]) - int(row["h21"]))
print("fixture ok")
PY
```

Expected: prints `fixture ok`.

- [ ] **Step 8: Commit**

Run:

```bash
git add pyproject.toml .gitignore .env.example README.md AGENTS.md data artifacts
git commit -m "chore: add project metadata and fixture data"
```

---

### Task 2: Schemas, Matrix Parsing, And Deterministic Validation

**Files:**
- Create: `src/cy_scout/__init__.py`
- Create: `src/cy_scout/config.py`
- Create: `src/cy_scout/schemas.py`
- Create: `src/cy_scout/domain/__init__.py`
- Create: `src/cy_scout/domain/matrix_io.py`
- Create: `src/cy_scout/domain/cicy.py`
- Create: `tests/test_matrix_io.py`
- Create: `tests/test_validator.py`

**Interfaces:**
- Produces `parse_matrix_text(text: str) -> list[list[int]]`.
- Produces `validate_cicy_matrix(matrix: list[list[int]], ambient_dimensions: list[int] | None = None) -> ValidationResult`.
- Produces Pydantic models used by all later tasks: `ValidationResult`, `HodgeDistributionItem`, `HodgePrediction`, `NearestExample`, `PredictionResult`, `PredictRequest`.

- [ ] **Step 1: Write parser tests**

Create `tests/test_matrix_io.py`:

```python
import pytest

from cy_scout.domain.matrix_io import parse_matrix_text


def test_json_matrix_parsing_works():
    assert parse_matrix_text("[[3,0,1],[0,3,1]]") == [[3, 0, 1], [0, 3, 1]]


def test_whitespace_matrix_parsing_works():
    assert parse_matrix_text("3 0 1\n0 3 1") == [[3, 0, 1], [0, 3, 1]]


def test_non_rectangular_input_raises_value_error():
    with pytest.raises(ValueError, match="rectangular"):
        parse_matrix_text("[[1, 2], [3]]")


def test_empty_input_raises_value_error():
    with pytest.raises(ValueError, match="empty"):
        parse_matrix_text("   ")
```

- [ ] **Step 2: Write validation tests**

Create `tests/test_validator.py`:

```python
from cy_scout.domain.cicy import validate_cicy_matrix


def test_sample_matrix_is_valid():
    result = validate_cicy_matrix([[3, 0, 1], [0, 3, 1]])

    assert result.valid is True
    assert result.matrix_shape == (2, 3)
    assert result.ambient_dimensions == [3, 3]
    assert result.num_polynomials == 3
    assert result.complex_dimension == 3
    assert result.errors == []


def test_negative_entries_are_invalid():
    result = validate_cicy_matrix([[3, -1, 1], [0, 3, 1]])

    assert result.valid is False
    assert any("nonnegative" in error for error in result.errors)


def test_all_zero_column_is_invalid():
    result = validate_cicy_matrix([[3, 0, 1], [0, 0, 1]])

    assert result.valid is False
    assert any("zero column" in error for error in result.errors)


def test_wrong_dimension_is_invalid():
    result = validate_cicy_matrix([[1, 1], [1, 1]])

    assert result.valid is False
    assert result.complex_dimension == 0
    assert any("complex dimension" in error for error in result.errors)
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
pytest tests/test_matrix_io.py tests/test_validator.py -v
```

Expected: FAIL because `cy_scout` modules do not exist yet.

- [ ] **Step 4: Implement package initialization and config**

Create `src/cy_scout/__init__.py`:

```python
"""CY-Scout Python MVP package."""

__version__ = "0.1.0"
```

Create `src/cy_scout/config.py`:

```python
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL_PATH = Path(os.getenv("CY_SCOUT_MODEL_PATH", "artifacts/models/baseline.joblib"))
DEFAULT_INDEX_PATH = Path(os.getenv("CY_SCOUT_INDEX_PATH", "artifacts/indexes/nearest.joblib"))
FOUNDRY_LOCAL_BASE_URL = os.getenv("FOUNDRY_LOCAL_BASE_URL", "")
FOUNDRY_LOCAL_MODEL = os.getenv("FOUNDRY_LOCAL_MODEL", "")
```

- [ ] **Step 5: Implement schemas**

Create `src/cy_scout/schemas.py` with Pydantic models:

```python
from __future__ import annotations

from pydantic import BaseModel, Field


class HodgeDistributionItem(BaseModel):
    value: int
    probability: float


class HodgePrediction(BaseModel):
    prediction: int
    confidence: float
    top_k: list[HodgeDistributionItem]


class ValidationResult(BaseModel):
    valid: bool
    matrix_shape: tuple[int, int] | None
    ambient_dimensions: list[int] | None
    num_polynomials: int | None
    complex_dimension: int | None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class NearestExample(BaseModel):
    cicy_id: str
    similarity: float
    h11: int | None
    h21: int | None


class PredictionResult(BaseModel):
    valid: bool
    validation: ValidationResult
    h11: HodgePrediction | None
    h21: HodgePrediction | None
    euler: int | None
    uncertainty: dict
    nearest_examples: list[NearestExample] = Field(default_factory=list)
    explanation: str | None
    warnings: list[str] = Field(default_factory=list)


class PredictRequest(BaseModel):
    matrix: list[list[int]]
    include_explanation: bool = True
    top_k: int = 3
```

- [ ] **Step 6: Implement matrix parsing**

Create `src/cy_scout/domain/__init__.py`:

```python
"""Domain logic for CICY-style matrices."""
```

Create `src/cy_scout/domain/matrix_io.py`:

```python
from __future__ import annotations

import json
from typing import Any


def parse_matrix_text(text: str) -> list[list[int]]:
    """Parse a matrix from JSON-style or whitespace-style text."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Matrix input is empty.")

    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON matrix: {exc.msg}") from exc
        return _coerce_matrix(parsed)

    rows: list[list[int]] = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append([int(value) for value in line.split()])
        except ValueError as exc:
            raise ValueError("Whitespace matrix rows must contain only integers.") from exc
    return _coerce_matrix(rows)


def _coerce_matrix(value: Any) -> list[list[int]]:
    if not isinstance(value, list) or not value:
        raise ValueError("Matrix must be a non-empty list of rows.")
    if not all(isinstance(row, list) and row for row in value):
        raise ValueError("Matrix rows must be non-empty lists.")

    width = len(value[0])
    matrix: list[list[int]] = []
    for row in value:
        if len(row) != width:
            raise ValueError("Matrix must be rectangular.")
        coerced_row: list[int] = []
        for entry in row:
            if isinstance(entry, bool) or not isinstance(entry, int):
                raise ValueError("Matrix entries must be integers.")
            coerced_row.append(entry)
        matrix.append(coerced_row)
    return matrix
```

- [ ] **Step 7: Implement deterministic validation**

Create `src/cy_scout/domain/cicy.py`:

```python
from __future__ import annotations

from cy_scout.schemas import ValidationResult


def validate_cicy_matrix(
    matrix: list[list[int]],
    ambient_dimensions: list[int] | None = None,
) -> ValidationResult:
    """Validate a CICY-style configuration matrix using deterministic checks."""
    warnings: list[str] = []
    errors: list[str] = []

    if not matrix:
        return ValidationResult(
            valid=False,
            matrix_shape=None,
            ambient_dimensions=None,
            num_polynomials=None,
            complex_dimension=None,
            warnings=warnings,
            errors=["Matrix must be non-empty."],
        )

    if not all(isinstance(row, list) and row for row in matrix):
        return ValidationResult(
            valid=False,
            matrix_shape=None,
            ambient_dimensions=None,
            num_polynomials=None,
            complex_dimension=None,
            warnings=warnings,
            errors=["Matrix rows must be non-empty lists."],
        )

    row_count = len(matrix)
    col_count = len(matrix[0])
    if any(len(row) != col_count for row in matrix):
        errors.append("Matrix must be rectangular.")

    for row in matrix:
        for entry in row:
            if isinstance(entry, bool) or not isinstance(entry, int):
                errors.append("Matrix entries must be integers.")
                break
        if errors and errors[-1] == "Matrix entries must be integers.":
            break

    if not errors and any(entry < 0 for row in matrix for entry in row):
        errors.append("Matrix entries must be nonnegative.")

    if not errors:
        if any(sum(row) == 0 for row in matrix):
            errors.append("Matrix must not contain an all-zero row.")
        for col_index in range(col_count):
            if sum(matrix[row_index][col_index] for row_index in range(row_count)) == 0:
                errors.append("Matrix must not contain an all-zero column.")
                break

    derived_dimensions: list[int] | None = None
    if not errors:
        row_sums = [sum(row) for row in matrix]
        if ambient_dimensions is None:
            derived_dimensions = [row_sum - 1 for row_sum in row_sums]
        else:
            if len(ambient_dimensions) != row_count:
                errors.append("Ambient dimensions must have one value per matrix row.")
            elif any(dim < 0 for dim in ambient_dimensions):
                errors.append("Ambient dimensions must be nonnegative.")
            else:
                derived_dimensions = list(ambient_dimensions)
                for index, row_sum in enumerate(row_sums):
                    if row_sum != derived_dimensions[index] + 1:
                        errors.append(
                            "Each row sum must equal the corresponding ambient dimension plus 1."
                        )
                        break

    complex_dimension: int | None = None
    if derived_dimensions is not None:
        complex_dimension = sum(derived_dimensions) - col_count
        if complex_dimension != 3:
            errors.append(f"Expected complex dimension 3, got complex dimension {complex_dimension}.")

    return ValidationResult(
        valid=not errors,
        matrix_shape=(row_count, col_count),
        ambient_dimensions=derived_dimensions,
        num_polynomials=col_count,
        complex_dimension=complex_dimension,
        warnings=warnings,
        errors=errors,
    )
```

- [ ] **Step 8: Run validation tests**

Run:

```bash
pytest tests/test_matrix_io.py tests/test_validator.py -v
```

Expected: PASS.

- [ ] **Step 9: Commit**

Run:

```bash
git add src/cy_scout tests/test_matrix_io.py tests/test_validator.py
git commit -m "feat: add matrix parsing and validation"
```

---

### Task 3: Data Loading And Tabular Feature Extraction

**Files:**
- Create: `src/cy_scout/data/__init__.py`
- Create: `src/cy_scout/data/loader.py`
- Create: `src/cy_scout/data/parser.py`
- Create: `src/cy_scout/data/splits.py`
- Create: `src/cy_scout/features/__init__.py`
- Create: `src/cy_scout/features/tabular.py`
- Create: `tests/test_loader.py`
- Create: `tests/test_features.py`

**Interfaces:**
- Consumes `parse_matrix_text(text: str) -> list[list[int]]`.
- Produces `load_cicy_csv(path: str | Path) -> pandas.DataFrame`.
- Produces `load_fixture_dataset() -> pandas.DataFrame`.
- Produces `TabularFeatureExtractor.fit/transform/fit_transform`.

- [ ] **Step 1: Write loader tests**

Create `tests/test_loader.py`:

```python
from pathlib import Path

import pandas as pd
import pytest

from cy_scout.data.loader import load_cicy_csv, load_fixture_dataset


def test_fixture_data_loads():
    df = load_fixture_dataset()

    assert len(df) >= 12
    assert "matrix" in df.columns
    assert isinstance(df.iloc[0]["matrix"], list)


def test_matrix_json_is_parsed_into_matrix_column():
    df = load_fixture_dataset()

    assert df.loc[df["cicy_id"] == "toy_001", "matrix"].iloc[0] == [[3, 0, 1], [0, 3, 1]]


def test_euler_consistency_is_checked(tmp_path: Path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame(
        [
            {
                "cicy_id": "bad",
                "matrix_json": "[[3,0,1],[0,3,1]]",
                "h11": 2,
                "h21": 83,
                "euler": 0,
                "representation_type": "canonical",
                "paired_cicy_id": "",
                "is_favorable": True,
                "is_product": False,
            }
        ]
    ).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Euler"):
        load_cicy_csv(bad_csv)
```

- [ ] **Step 2: Write feature tests**

Create `tests/test_features.py`:

```python
import numpy as np

from cy_scout.features.tabular import TabularFeatureExtractor


def test_fit_transform_returns_numeric_array():
    matrices = [[[3, 0, 1], [0, 3, 1]], [[1, 1], [1, 1], [1, 1]]]
    features = TabularFeatureExtractor().fit_transform(matrices)

    assert isinstance(features, np.ndarray)
    assert np.issubdtype(features.dtype, np.number)
    assert features.shape[0] == 2


def test_transform_shape_is_stable():
    extractor = TabularFeatureExtractor().fit([[[3, 0, 1], [0, 3, 1]]])
    first = extractor.transform([[[3, 0, 1], [0, 3, 1]]])
    second = extractor.transform([[[2, 1, 1], [1, 2, 1]]])

    assert first.shape == second.shape


def test_row_permutation_does_not_change_sorted_row_sum_features():
    extractor = TabularFeatureExtractor().fit([[[3, 0, 1], [0, 3, 1]]])
    first = extractor.transform([[[3, 0, 1], [0, 3, 1]]])[0]
    second = extractor.transform([[[0, 3, 1], [3, 0, 1]]])[0]
    indexes = [i for i, name in enumerate(extractor.feature_names_) if name.startswith("row_sum_")]

    assert np.allclose(first[indexes], second[indexes])


def test_column_permutation_does_not_change_sorted_column_sum_features():
    extractor = TabularFeatureExtractor().fit([[[3, 0, 1], [0, 3, 1]]])
    first = extractor.transform([[[3, 0, 1], [0, 3, 1]]])[0]
    second = extractor.transform([[[1, 3, 0], [1, 0, 3]]])[0]
    indexes = [i for i, name in enumerate(extractor.feature_names_) if name.startswith("col_sum_")]

    assert np.allclose(first[indexes], second[indexes])
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
pytest tests/test_loader.py tests/test_features.py -v
```

Expected: FAIL because loader and feature modules do not exist yet.

- [ ] **Step 4: Implement data loading**

Create `src/cy_scout/data/__init__.py`:

```python
"""Data loading helpers for CY-Scout."""
```

Create `src/cy_scout/data/parser.py`:

```python
from __future__ import annotations

from cy_scout.domain.matrix_io import parse_matrix_text

__all__ = ["parse_matrix_text"]
```

Create `src/cy_scout/data/splits.py`:

```python
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def make_train_test_split(
    records_df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return deterministic train/test splits for notebooks."""
    train_df, test_df = train_test_split(
        records_df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
```

Create `src/cy_scout/data/loader.py`:

```python
from __future__ import annotations

from pathlib import Path

import pandas as pd

from cy_scout.domain.matrix_io import parse_matrix_text

REQUIRED_COLUMNS = {
    "cicy_id",
    "matrix_json",
    "h11",
    "h21",
    "euler",
    "representation_type",
    "paired_cicy_id",
    "is_favorable",
    "is_product",
}


def load_cicy_csv(path: str | Path) -> pd.DataFrame:
    """Load CICY-style records from CSV and parse the matrix JSON column."""
    csv_path = Path(path)
    records_df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS.difference(records_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    records_df = records_df.copy()
    records_df["matrix"] = records_df["matrix_json"].apply(parse_matrix_text)

    expected_euler = 2 * (records_df["h11"].astype(int) - records_df["h21"].astype(int))
    inconsistent = records_df["euler"].astype(int) != expected_euler
    if inconsistent.any():
        bad_ids = records_df.loc[inconsistent, "cicy_id"].astype(str).tolist()
        raise ValueError(f"Euler consistency check failed for records: {bad_ids}")

    return records_df


def load_fixture_dataset() -> pd.DataFrame:
    """Load the bundled synthetic toy fixture dataset."""
    fixture_path = Path(__file__).resolve().parents[3] / "data" / "fixtures" / "sample_cicy.csv"
    return load_cicy_csv(fixture_path)
```

- [ ] **Step 5: Implement feature extraction**

Create `src/cy_scout/features/__init__.py`:

```python
"""Feature extraction for CY-Scout models."""
```

Create `src/cy_scout/features/tabular.py`:

```python
from __future__ import annotations

import numpy as np


class TabularFeatureExtractor:
    """Extract numeric features from CICY-style matrices with varying shapes."""

    def __init__(self) -> None:
        self.max_rows_: int | None = None
        self.max_cols_: int | None = None
        self.max_degree_: int | None = None
        self.feature_names_: list[str] = []

    def fit(self, matrices: list[list[list[int]]]) -> "TabularFeatureExtractor":
        if not matrices:
            raise ValueError("At least one matrix is required to fit features.")
        self.max_rows_ = max(len(matrix) for matrix in matrices)
        self.max_cols_ = max(len(matrix[0]) for matrix in matrices)
        self.max_degree_ = max(max(max(row) for row in matrix) for matrix in matrices)
        self.feature_names_ = self._build_feature_names()
        return self

    def transform(self, matrices: list[list[list[int]]]) -> np.ndarray:
        if self.max_rows_ is None or self.max_cols_ is None or self.max_degree_ is None:
            raise ValueError("TabularFeatureExtractor must be fitted before transform.")
        return np.asarray([self._features_for_matrix(matrix) for matrix in matrices], dtype=float)

    def fit_transform(self, matrices: list[list[list[int]]]) -> np.ndarray:
        return self.fit(matrices).transform(matrices)

    def _build_feature_names(self) -> list[str]:
        assert self.max_rows_ is not None
        assert self.max_cols_ is not None
        assert self.max_degree_ is not None
        names = [
            "row_count",
            "col_count",
            "total_sum",
            "nonzero_count",
            "sparsity",
            "matrix_rank",
            "frobenius_norm",
        ]
        names.extend(f"row_sum_{index}" for index in range(self.max_rows_))
        names.extend(f"col_sum_{index}" for index in range(self.max_cols_))
        names.extend(f"ambient_dimension_{index}" for index in range(self.max_rows_))
        names.extend(f"degree_count_{degree}" for degree in range(self.max_degree_ + 1))
        names.append("complex_dimension")
        return names

    def _features_for_matrix(self, matrix: list[list[int]]) -> list[float]:
        assert self.max_rows_ is not None
        assert self.max_cols_ is not None
        assert self.max_degree_ is not None
        array = np.asarray(matrix, dtype=float)
        row_count, col_count = array.shape
        total_cells = row_count * col_count
        nonzero_count = int(np.count_nonzero(array))
        row_sums = sorted(array.sum(axis=1).tolist())
        col_sums = sorted(array.sum(axis=0).tolist())
        ambient_dimensions = sorted((array.sum(axis=1) - 1).tolist())
        degree_histogram = [int(np.count_nonzero(array == degree)) for degree in range(self.max_degree_ + 1)]
        complex_dimension = float(sum(ambient_dimensions) - col_count)

        features: list[float] = [
            float(row_count),
            float(col_count),
            float(array.sum()),
            float(nonzero_count),
            float(1.0 - nonzero_count / total_cells),
            float(np.linalg.matrix_rank(array)),
            float(np.linalg.norm(array)),
        ]
        features.extend(_pad(row_sums, self.max_rows_))
        features.extend(_pad(col_sums, self.max_cols_))
        features.extend(_pad(ambient_dimensions, self.max_rows_))
        features.extend(float(value) for value in degree_histogram)
        features.append(complex_dimension)
        return features


def _pad(values: list[float], width: int) -> list[float]:
    padded = list(values[:width])
    padded.extend([0.0] * (width - len(padded)))
    return [float(value) for value in padded]
```

- [ ] **Step 6: Run loader and feature tests**

Run:

```bash
pytest tests/test_loader.py tests/test_features.py -v
```

Expected: PASS.

- [ ] **Step 7: Run validation tests for regression**

Run:

```bash
pytest tests/test_matrix_io.py tests/test_validator.py tests/test_loader.py tests/test_features.py -v
```

Expected: PASS.

- [ ] **Step 8: Commit**

Run:

```bash
git add src/cy_scout/data src/cy_scout/features tests/test_loader.py tests/test_features.py
git commit -m "feat: add data loading and tabular features"
```

---

### Task 4: Baseline Model, Training Helpers, Uncertainty, And Similarity Index

**Files:**
- Create: `src/cy_scout/models/__init__.py`
- Create: `src/cy_scout/models/base.py`
- Create: `src/cy_scout/models/baseline.py`
- Create: `src/cy_scout/models/train.py`
- Create: `src/cy_scout/uncertainty/__init__.py`
- Create: `src/cy_scout/uncertainty/scoring.py`
- Create: `src/cy_scout/similarity/__init__.py`
- Create: `src/cy_scout/similarity/nearest.py`

**Interfaces:**
- Consumes `TabularFeatureExtractor`.
- Produces `BaselineHodgeModel.fit(records_df)`.
- Produces `BaselineHodgeModel.predict_matrix(matrix, top_k=3) -> tuple[HodgePrediction, HodgePrediction]`.
- Produces `BaselineHodgeModel.save(path)` and `BaselineHodgeModel.load(path)`.
- Produces `train_baseline_from_dataframe(records_df, output_path, index_path) -> tuple[Path, Path]`.
- Produces `train_baseline_from_fixture(output_path="artifacts/models/baseline.joblib", index_path="artifacts/indexes/nearest.joblib") -> tuple[Path, Path]`.
- Produces `NearestCICYIndex.fit(records_df, feature_extractor)`, `query(matrix, k=3)`, `save(path)`, `load(path)`.

- [ ] **Step 1: Implement uncertainty helpers**

Create `src/cy_scout/uncertainty/__init__.py`:

```python
"""Uncertainty helpers."""
```

Create `src/cy_scout/uncertainty/scoring.py`:

```python
from __future__ import annotations

import math

from cy_scout.schemas import HodgeDistributionItem


def probability_entropy(items: list[HodgeDistributionItem]) -> float:
    """Compute Shannon entropy for a probability distribution."""
    entropy = 0.0
    for item in items:
        if item.probability > 0:
            entropy -= item.probability * math.log2(item.probability)
    return entropy


def confidence_level(confidence: float) -> str:
    if confidence >= 0.80:
        return "high"
    if confidence >= 0.50:
        return "medium"
    return "low"
```

- [ ] **Step 2: Implement model package base**

Create `src/cy_scout/models/__init__.py`:

```python
"""Model helpers for CY-Scout."""
```

Create `src/cy_scout/models/base.py`:

```python
from __future__ import annotations

from typing import Protocol

from cy_scout.schemas import HodgePrediction


class MatrixPredictor(Protocol):
    def predict_matrix(
        self,
        matrix: list[list[int]],
        top_k: int = 3,
    ) -> tuple[HodgePrediction, HodgePrediction]:
        """Predict h11 and h21 distributions for one matrix."""
```

- [ ] **Step 3: Implement baseline model**

Create `src/cy_scout/models/baseline.py` with:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from cy_scout.features.tabular import TabularFeatureExtractor
from cy_scout.schemas import HodgeDistributionItem, HodgePrediction


class BaselineHodgeModel:
    """Baseline tabular model for toy Hodge number prediction."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.feature_extractor = TabularFeatureExtractor()
        self.h11_classifier: ExtraTreesClassifier | None = None
        self.h21_classifier: ExtraTreesClassifier | None = None
        self.h11_single_class_: int | None = None
        self.h21_single_class_: int | None = None

    def fit(self, records_df: pd.DataFrame) -> "BaselineHodgeModel":
        matrices = records_df["matrix"].tolist()
        features = self.feature_extractor.fit_transform(matrices)
        self.h11_single_class_, self.h11_classifier = self._fit_target(features, records_df["h11"])
        self.h21_single_class_, self.h21_classifier = self._fit_target(features, records_df["h21"])
        return self

    def predict_matrix(
        self,
        matrix: list[list[int]],
        top_k: int = 3,
    ) -> tuple[HodgePrediction, HodgePrediction]:
        features = self.feature_extractor.transform([matrix])
        return (
            self._predict_target(features, self.h11_single_class_, self.h11_classifier, top_k),
            self._predict_target(features, self.h21_single_class_, self.h21_classifier, top_k),
        )

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, output_path)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "BaselineHodgeModel":
        loaded: Any = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError("Loaded artifact is not a BaselineHodgeModel.")
        return loaded

    def _fit_target(
        self,
        features,
        target: pd.Series,
    ) -> tuple[int | None, ExtraTreesClassifier | None]:
        unique_values = sorted(int(value) for value in target.unique())
        if len(unique_values) == 1:
            return unique_values[0], None
        classifier = ExtraTreesClassifier(n_estimators=100, random_state=self.random_state)
        classifier.fit(features, target.astype(int))
        return None, classifier

    def _predict_target(
        self,
        features,
        single_class: int | None,
        classifier: ExtraTreesClassifier | None,
        top_k: int,
    ) -> HodgePrediction:
        if single_class is not None:
            items = [HodgeDistributionItem(value=single_class, probability=1.0)]
            return HodgePrediction(prediction=single_class, confidence=1.0, top_k=items)
        if classifier is None:
            raise ValueError("Model target is not fitted.")
        probabilities = classifier.predict_proba(features)[0]
        classes = [int(value) for value in classifier.classes_]
        items = [
            HodgeDistributionItem(value=value, probability=float(probability))
            for value, probability in zip(classes, probabilities, strict=True)
        ]
        items.sort(key=lambda item: item.probability, reverse=True)
        selected = items[: max(1, top_k)]
        return HodgePrediction(
            prediction=selected[0].value,
            confidence=selected[0].probability,
            top_k=selected,
        )
```

- [ ] **Step 4: Implement nearest index**

Create `src/cy_scout/similarity/__init__.py`:

```python
"""Nearest-neighbor similarity helpers."""
```

Create `src/cy_scout/similarity/nearest.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from cy_scout.features.tabular import TabularFeatureExtractor
from cy_scout.schemas import NearestExample


class NearestCICYIndex:
    """Nearest-neighbor index over tabular CICY matrix features."""

    def __init__(self) -> None:
        self.neighbors: NearestNeighbors | None = None
        self.records_: pd.DataFrame | None = None
        self.feature_extractor: TabularFeatureExtractor | None = None

    def fit(
        self,
        records_df: pd.DataFrame,
        feature_extractor: TabularFeatureExtractor,
    ) -> "NearestCICYIndex":
        self.feature_extractor = feature_extractor
        features = feature_extractor.transform(records_df["matrix"].tolist())
        metric = "cosine" if len(records_df) > 1 else "euclidean"
        self.neighbors = NearestNeighbors(metric=metric)
        self.neighbors.fit(features)
        self.records_ = records_df.reset_index(drop=True).copy()
        return self

    def query(self, matrix: list[list[int]], k: int = 3) -> list[NearestExample]:
        if self.neighbors is None or self.records_ is None or self.feature_extractor is None:
            raise ValueError("NearestCICYIndex must be fitted before query.")
        features = self.feature_extractor.transform([matrix])
        count = min(max(1, k), len(self.records_))
        distances, indexes = self.neighbors.kneighbors(features, n_neighbors=count)
        examples: list[NearestExample] = []
        for distance, index in zip(distances[0], indexes[0], strict=True):
            record = self.records_.iloc[int(index)]
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            examples.append(
                NearestExample(
                    cicy_id=str(record["cicy_id"]),
                    similarity=similarity,
                    h11=int(record["h11"]) if pd.notna(record["h11"]) else None,
                    h21=int(record["h21"]) if pd.notna(record["h21"]) else None,
                )
            )
        return examples

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, output_path)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "NearestCICYIndex":
        loaded: Any = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError("Loaded artifact is not a NearestCICYIndex.")
        return loaded
```

- [ ] **Step 5: Implement Colab-callable training helpers**

Create `src/cy_scout/models/train.py`:

```python
from __future__ import annotations

from pathlib import Path

import pandas as pd

from cy_scout.data.loader import load_fixture_dataset
from cy_scout.models.baseline import BaselineHodgeModel
from cy_scout.similarity.nearest import NearestCICYIndex


def train_baseline_from_dataframe(
    records_df: pd.DataFrame,
    output_path: str | Path,
    index_path: str | Path,
) -> tuple[Path, Path]:
    """Train baseline model and nearest index for Colab workflows."""
    model_path = Path(output_path)
    nearest_path = Path(index_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    nearest_path.parent.mkdir(parents=True, exist_ok=True)

    model = BaselineHodgeModel().fit(records_df)
    model.save(model_path)

    index = NearestCICYIndex().fit(records_df, model.feature_extractor)
    index.save(nearest_path)
    return model_path, nearest_path


def train_baseline_from_fixture(
    output_path: str | Path = "artifacts/models/baseline.joblib",
    index_path: str | Path = "artifacts/indexes/nearest.joblib",
) -> tuple[Path, Path]:
    """Train from synthetic fixture data when explicitly called by a developer or notebook."""
    return train_baseline_from_dataframe(load_fixture_dataset(), output_path, index_path)
```

- [ ] **Step 6: Run existing tests**

Run:

```bash
pytest tests/test_matrix_io.py tests/test_validator.py tests/test_loader.py tests/test_features.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

Run:

```bash
git add src/cy_scout/models src/cy_scout/uncertainty src/cy_scout/similarity
git commit -m "feat: add baseline model and similarity helpers"
```

---

### Task 5: Prediction Orchestration, Deterministic Explanation, Foundry Fallback, And RAG Skeleton

**Files:**
- Create: `src/cy_scout/models/predict.py`
- Create: `src/cy_scout/explain/__init__.py`
- Create: `src/cy_scout/explain/deterministic.py`
- Create: `src/cy_scout/foundry/__init__.py`
- Create: `src/cy_scout/foundry/client.py`
- Create: `src/cy_scout/foundry/explainer.py`
- Create: `src/cy_scout/foundry/rag.py`
- Create: `tests/test_prediction_missing_model.py`
- Create: `tests/test_foundry_fallback.py`

**Interfaces:**
- Consumes `validate_cicy_matrix`, `BaselineHodgeModel`, `NearestCICYIndex`, schemas, and uncertainty helpers.
- Produces `predict(matrix, model_path="artifacts/models/baseline.joblib", index_path="artifacts/indexes/nearest.joblib", include_explanation=True, top_k=3) -> PredictionResult`.
- Produces `build_deterministic_explanation(result: PredictionResult) -> str`.
- Produces `explain_with_foundry_or_fallback(result: PredictionResult) -> str`.

- [ ] **Step 1: Write missing-model prediction tests**

Create `tests/test_prediction_missing_model.py`:

```python
from pathlib import Path

from cy_scout.models.predict import predict


def test_missing_model_returns_structured_result(tmp_path: Path):
    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=tmp_path / "missing.joblib",
        index_path=tmp_path / "missing-index.joblib",
    )

    assert result.valid is True
    assert result.h11 is None
    assert result.h21 is None
    assert result.euler is None
    assert any("Colab" in warning for warning in result.warnings)
    assert any("notebooks/02_colab_train_baseline_model.ipynb" in warning for warning in result.warnings)


def test_invalid_matrix_returns_no_hodge_predictions(tmp_path: Path):
    result = predict(
        [[1, 1], [1, 1]],
        model_path=tmp_path / "missing.joblib",
        index_path=None,
    )

    assert result.valid is False
    assert result.h11 is None
    assert result.h21 is None
    assert result.euler is None
    assert result.validation.errors
```

- [ ] **Step 2: Write Foundry fallback tests**

Create `tests/test_foundry_fallback.py`:

```python
from pathlib import Path

from cy_scout.foundry.explainer import explain_with_foundry_or_fallback
from cy_scout.models.predict import predict


def test_without_foundry_env_vars_uses_deterministic_fallback(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("FOUNDRY_LOCAL_BASE_URL", raising=False)
    monkeypatch.delenv("FOUNDRY_LOCAL_MODEL", raising=False)
    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=tmp_path / "missing.joblib",
        index_path=None,
        include_explanation=False,
    )

    explanation = explain_with_foundry_or_fallback(result)

    assert "matematiksel kanit" in explanation.lower() or "matematiksel kanıt" in explanation.lower()
    assert "ML" in explanation


def test_foundry_fallback_does_not_crash(tmp_path: Path):
    result = predict(
        [[1, 1], [1, 1]],
        model_path=tmp_path / "missing.joblib",
        index_path=None,
    )

    assert isinstance(result.explanation, str)
    assert result.explanation
```

- [ ] **Step 3: Run tests to verify they fail**

Run:

```bash
pytest tests/test_prediction_missing_model.py tests/test_foundry_fallback.py -v
```

Expected: FAIL because prediction and foundry modules do not exist yet.

- [ ] **Step 4: Implement deterministic explanation**

Create `src/cy_scout/explain/__init__.py`:

```python
"""Explanation helpers."""
```

Create `src/cy_scout/explain/deterministic.py`:

```python
from __future__ import annotations

from cy_scout.schemas import PredictionResult
from cy_scout.uncertainty.scoring import confidence_level


def build_deterministic_explanation(result: PredictionResult) -> str:
    """Build a conservative Turkish explanation for a prediction result."""
    if not result.valid:
        errors = "; ".join(result.validation.errors) or "girdi gecersiz."
        return (
            "Bu matris deterministik CICY tarzı doğrulama kontrollerinden geçmedi. "
            f"Hatalar: {errors} Bu nedenle ML ya da fiziksel yorum amaçlı bir tahmin "
            "döndürülmedi. Bu çıktı matematiksel kanıt değildir."
        )

    if result.h11 is None or result.h21 is None:
        warning_text = " ".join(result.warnings)
        return (
            "Matris deterministik kontrollerden geçti, ancak egitilmiş model artefaktı "
            f"bulunmadığı için h11/h21 ML tahmini üretilmedi. {warning_text} "
            "Bu sistemin tahminleri gelecekte artefaktlar eklendiğinde de matematiksel kanıt "
            "olarak yorumlanmamalıdır."
        )

    h11_level = confidence_level(result.h11.confidence)
    h21_level = confidence_level(result.h21.confidence)
    nearest = ", ".join(
        f"{example.cicy_id} (benzerlik {example.similarity:.2f})"
        for example in result.nearest_examples
    )
    nearest_text = f" En yakın örnekler: {nearest}." if nearest else ""
    return (
        f"Model h11={result.h11.prediction} için {h11_level} güven "
        f"({result.h11.confidence:.2f}), h21={result.h21.prediction} için {h21_level} "
        f"güven ({result.h21.confidence:.2f}) verdi. Euler değeri {result.euler} olarak "
        f"hesaplandı.{nearest_text} Bu bir ML tahminidir; matematiksel kanıt değildir ve "
        "bilimsel doğrulama yerine geçmez."
    )
```

- [ ] **Step 5: Implement optional Foundry client and fallback**

Create `src/cy_scout/foundry/__init__.py`:

```python
"""Optional Foundry Local integration."""
```

Create `src/cy_scout/foundry/client.py`:

```python
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class FoundryUnavailable(RuntimeError):
    """Raised when Foundry Local is not configured or cannot be reached."""


class FoundryLocalClient:
    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        self.base_url = (base_url or os.getenv("FOUNDRY_LOCAL_BASE_URL", "")).rstrip("/")
        self.model = model or os.getenv("FOUNDRY_LOCAL_MODEL", "")
        if not self.base_url or not self.model:
            raise FoundryUnavailable("Foundry Local environment variables are not configured.")

    def chat(self, messages: list[dict], temperature: float = 0.2) -> str:
        payload = json.dumps(
            {"model": self.model, "messages": messages, "temperature": temperature}
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise FoundryUnavailable(str(exc)) from exc
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise FoundryUnavailable("Foundry response did not match chat completion format.") from exc
```

Create `src/cy_scout/foundry/explainer.py`:

```python
from __future__ import annotations

from cy_scout.explain.deterministic import build_deterministic_explanation
from cy_scout.foundry.client import FoundryLocalClient, FoundryUnavailable
from cy_scout.schemas import PredictionResult


def explain_with_foundry_or_fallback(result: PredictionResult) -> str:
    """Use Foundry Local when available; otherwise return deterministic Turkish text."""
    fallback = build_deterministic_explanation(result)
    try:
        client = FoundryLocalClient()
        return client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Turkce yanit ver. Asiri iddia kullanma. Belirsizligi belirt. "
                        "Girdi gecersizse hatalari acikla. Atif uydurma. "
                        "Tahminlere matematiksel kanit deme."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "CY-Scout sonucunu kisa ve temkinli acikla. "
                        f"Yapisal sonuc: {result.model_dump()}"
                    ),
                },
            ],
            temperature=0.2,
        )
    except FoundryUnavailable:
        return fallback
```

- [ ] **Step 6: Implement RAG skeleton**

Create `src/cy_scout/foundry/rag.py`:

```python
from __future__ import annotations

from pathlib import Path


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks for future local retrieval experiments."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be nonnegative and smaller than chunk_size.")
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def load_papers(directory: str | Path) -> list[dict]:
    """Load local markdown/text paper notes without network access."""
    root = Path(directory)
    if not root.exists():
        return []
    papers: list[dict] = []
    for path in sorted(root.glob("**/*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        papers.append({"path": str(path), "text": path.read_text(encoding="utf-8")})
    return papers


class LocalRAGIndex:
    """Future local retrieval index placeholder.

    This MVP does not require embeddings, vector databases, or network calls. A future
    phase can replace this skeleton with a local-only retrieval implementation.
    """

    def __init__(self) -> None:
        self.documents: list[dict] = []

    def fit(self, documents: list[dict]) -> "LocalRAGIndex":
        self.documents = list(documents)
        return self

    def query(self, query_text: str, k: int = 3) -> list[dict]:
        del query_text
        return self.documents[: max(1, k)]
```

- [ ] **Step 7: Implement prediction orchestration**

Create `src/cy_scout/models/predict.py`:

```python
from __future__ import annotations

from pathlib import Path

from cy_scout.config import DEFAULT_INDEX_PATH, DEFAULT_MODEL_PATH
from cy_scout.domain.cicy import validate_cicy_matrix
from cy_scout.foundry.explainer import explain_with_foundry_or_fallback
from cy_scout.models.baseline import BaselineHodgeModel
from cy_scout.schemas import PredictionResult
from cy_scout.similarity.nearest import NearestCICYIndex
from cy_scout.uncertainty.scoring import probability_entropy

COLAB_TRAINING_MESSAGE = (
    "No trained model artifact was found. Train in Colab using "
    "notebooks/02_colab_train_baseline_model.ipynb, then copy artifacts to "
    "artifacts/models/baseline.joblib and artifacts/indexes/nearest.joblib."
)


def predict(
    matrix: list[list[int]],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    index_path: str | Path | None = DEFAULT_INDEX_PATH,
    include_explanation: bool = True,
    top_k: int = 3,
) -> PredictionResult:
    """Validate a matrix and predict Hodge numbers only when artifacts exist."""
    validation = validate_cicy_matrix(matrix)
    if not validation.valid:
        result = PredictionResult(
            valid=False,
            validation=validation,
            h11=None,
            h21=None,
            euler=None,
            uncertainty={},
            nearest_examples=[],
            explanation=None,
            warnings=[],
        )
        if include_explanation:
            result.explanation = explain_with_foundry_or_fallback(result)
        return result

    resolved_model_path = Path(model_path)
    if not resolved_model_path.exists():
        result = PredictionResult(
            valid=True,
            validation=validation,
            h11=None,
            h21=None,
            euler=None,
            uncertainty={"status": "missing_model"},
            nearest_examples=[],
            explanation=None,
            warnings=[COLAB_TRAINING_MESSAGE],
        )
        if include_explanation:
            result.explanation = explain_with_foundry_or_fallback(result)
        return result

    model = BaselineHodgeModel.load(resolved_model_path)
    h11, h21 = model.predict_matrix(matrix, top_k=top_k)
    euler = 2 * (h11.prediction - h21.prediction)
    nearest_examples = []
    if index_path is not None and Path(index_path).exists():
        nearest_examples = NearestCICYIndex.load(index_path).query(matrix, k=top_k)

    result = PredictionResult(
        valid=True,
        validation=validation,
        h11=h11,
        h21=h21,
        euler=euler,
        uncertainty={
            "h11_entropy": probability_entropy(h11.top_k),
            "h21_entropy": probability_entropy(h21.top_k),
        },
        nearest_examples=nearest_examples,
        explanation=None,
        warnings=[],
    )
    if include_explanation:
        result.explanation = explain_with_foundry_or_fallback(result)
    return result
```

- [ ] **Step 8: Run prediction and fallback tests**

Run:

```bash
pytest tests/test_prediction_missing_model.py tests/test_foundry_fallback.py -v
```

Expected: PASS.

- [ ] **Step 9: Run core regression tests**

Run:

```bash
pytest tests/test_matrix_io.py tests/test_validator.py tests/test_loader.py tests/test_features.py tests/test_prediction_missing_model.py tests/test_foundry_fallback.py -v
```

Expected: PASS.

- [ ] **Step 10: Commit**

Run:

```bash
git add src/cy_scout/models/predict.py src/cy_scout/explain src/cy_scout/foundry tests/test_prediction_missing_model.py tests/test_foundry_fallback.py
git commit -m "feat: add prediction fallback and explanations"
```

---

### Task 6: CLI, FastAPI, And Streamlit Interfaces

**Files:**
- Create: `src/cy_scout/cli.py`
- Create: `src/cy_scout/api/__init__.py`
- Create: `src/cy_scout/api/main.py`
- Create: `src/cy_scout/app/__init__.py`
- Create: `src/cy_scout/app/streamlit_app.py`
- Create: `tests/test_api.py`

**Interfaces:**
- Consumes `parse_matrix_text`, `validate_cicy_matrix`, `predict`, `PredictRequest`, and `PredictionResult`.
- Produces CLI commands `validate`, `predict`, and `train-info`.
- Produces FastAPI app object `cy_scout.api.main:app`.
- Produces Streamlit app that calls local package code directly.

- [ ] **Step 1: Write API tests**

Create `tests/test_api.py`:

```python
from fastapi.testclient import TestClient

from cy_scout.api.main import app


def test_health_works():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_works_without_trained_model():
    client = TestClient(app)

    response = client.post(
        "/predict",
        json={"matrix": [[3, 0, 1], [0, 3, 1]], "include_explanation": True, "top_k": 3},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is True
    assert body["h11"] is None
    assert any("Colab" in warning for warning in body["warnings"])
```

- [ ] **Step 2: Run API tests to verify they fail**

Run:

```bash
pytest tests/test_api.py -v
```

Expected: FAIL because API module does not exist yet.

- [ ] **Step 3: Implement CLI**

Create `src/cy_scout/cli.py`:

```python
from __future__ import annotations

import argparse
import json
import sys

from cy_scout.domain.cicy import validate_cicy_matrix
from cy_scout.domain.matrix_io import parse_matrix_text
from cy_scout.models.predict import predict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cy-scout")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--matrix", required=True)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--matrix", required=True)
    predict_parser.add_argument("--top-k", type=int, default=3)
    predict_parser.add_argument("--no-explanation", action="store_true")

    subparsers.add_parser("train-info")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            matrix = parse_matrix_text(args.matrix)
            result = validate_cicy_matrix(matrix)
            print(json.dumps(result.model_dump(), indent=2))
            return 0
        if args.command == "predict":
            matrix = parse_matrix_text(args.matrix)
            result = predict(
                matrix,
                include_explanation=not args.no_explanation,
                top_k=args.top_k,
            )
            print(json.dumps(result.model_dump(), indent=2))
            return 0
        if args.command == "train-info":
            print(
                "Training is intended to be run in Google Colab using "
                "notebooks/02_colab_train_baseline_model.ipynb. After training, copy "
                "artifacts to artifacts/models/baseline.joblib and "
                "artifacts/indexes/nearest.joblib."
            )
            return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Implement FastAPI app**

Create `src/cy_scout/api/__init__.py`:

```python
"""FastAPI application package."""
```

Create `src/cy_scout/api/main.py`:

```python
from __future__ import annotations

from fastapi import FastAPI

from cy_scout.models.predict import predict
from cy_scout.schemas import PredictRequest, PredictionResult

app = FastAPI(title="CY-Scout")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResult)
def predict_endpoint(request: PredictRequest) -> PredictionResult:
    return predict(
        request.matrix,
        include_explanation=request.include_explanation,
        top_k=request.top_k,
    )
```

- [ ] **Step 5: Implement Streamlit app**

Create `src/cy_scout/app/__init__.py`:

```python
"""Streamlit application package."""
```

Create `src/cy_scout/app/streamlit_app.py`:

```python
from __future__ import annotations

import streamlit as st

from cy_scout.domain.matrix_io import parse_matrix_text
from cy_scout.models.predict import predict

st.set_page_config(page_title="CY-Scout", page_icon="CY")
st.title("CY-Scout")

matrix_text = st.text_area("Matrix input", value="[[3,0,1],[0,3,1]]")
include_explanation = st.checkbox("Include explanation", value=True)
top_k = st.slider("Top K", min_value=1, max_value=10, value=3)

if st.button("Analyze"):
    try:
        matrix = parse_matrix_text(matrix_text)
        result = predict(matrix, include_explanation=include_explanation, top_k=top_k)
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.subheader("Validation")
        st.write("Valid:", result.valid)
        st.write("Ambient dimensions:", result.validation.ambient_dimensions)
        st.write("Complex dimension:", result.validation.complex_dimension)
        if result.h11 and result.h21:
            st.subheader("Predictions")
            st.write("h11:", result.h11.prediction)
            st.write("h21:", result.h21.prediction)
            st.write("Euler:", result.euler)
            st.write("h11 confidence:", result.h11.confidence)
            st.write("h21 confidence:", result.h21.confidence)
        if result.nearest_examples:
            st.subheader("Nearest examples")
            st.dataframe([example.model_dump() for example in result.nearest_examples])
        if result.explanation:
            st.subheader("Explanation")
            st.write(result.explanation)
        if result.warnings:
            st.warning(
                "Train in Google Colab with `notebooks/02_colab_train_baseline_model.ipynb`, "
                "then copy artifacts to `artifacts/models/` and `artifacts/indexes/`."
            )
            for warning in result.warnings:
                st.write(warning)
```

- [ ] **Step 6: Run API tests**

Run:

```bash
pytest tests/test_api.py -v
```

Expected: PASS.

- [ ] **Step 7: Run CLI smoke checks**

Run:

```bash
python -m cy_scout.cli validate --matrix "[[3,0,1],[0,3,1]]"
```

Expected: JSON with `"valid": true`.

Run:

```bash
python -m cy_scout.cli predict --matrix "[[3,0,1],[0,3,1]]"
```

Expected: JSON response with a missing-model warning unless artifacts already exist.

Run:

```bash
python -m cy_scout.cli train-info
```

Expected: mentions Google Colab and `notebooks/02_colab_train_baseline_model.ipynb`.

- [ ] **Step 8: Commit**

Run:

```bash
git add src/cy_scout/cli.py src/cy_scout/api src/cy_scout/app tests/test_api.py
git commit -m "feat: add cli api and streamlit interfaces"
```

---

### Task 7: Notebooks

**Files:**
- Create: `notebooks/00_project_overview.ipynb`
- Create: `notebooks/01_data_exploration.ipynb`
- Create: `notebooks/02_colab_train_baseline_model.ipynb`
- Create: `notebooks/03_prediction_and_explanation_demo.ipynb`
- Create: `notebooks/04_error_analysis_colab.ipynb`
- Create: `notebooks/05_gnn_experiment_placeholder.ipynb`
- Create: `tests/test_notebooks_exist.py`

**Interfaces:**
- Consumes package functions from `cy_scout`.
- Produces valid JSON notebooks that are not executed during implementation.
- Produces tests that confirm all required notebooks exist and parse as notebooks.

- [ ] **Step 1: Write notebook existence tests**

Create `tests/test_notebooks_exist.py`:

```python
import json
from pathlib import Path

REQUIRED_NOTEBOOKS = [
    "00_project_overview.ipynb",
    "01_data_exploration.ipynb",
    "02_colab_train_baseline_model.ipynb",
    "03_prediction_and_explanation_demo.ipynb",
    "04_error_analysis_colab.ipynb",
    "05_gnn_experiment_placeholder.ipynb",
]


def test_required_notebooks_exist():
    for notebook in REQUIRED_NOTEBOOKS:
        assert (Path("notebooks") / notebook).exists()


def test_colab_training_notebook_exists():
    assert Path("notebooks/02_colab_train_baseline_model.ipynb").exists()


def test_notebooks_are_valid_json_notebook_files():
    for notebook in REQUIRED_NOTEBOOKS:
        data = json.loads((Path("notebooks") / notebook).read_text(encoding="utf-8"))
        assert data["nbformat"] >= 4
        assert isinstance(data["cells"], list)
```

- [ ] **Step 2: Run notebook tests to verify they fail**

Run:

```bash
pytest tests/test_notebooks_exist.py -v
```

Expected: FAIL because notebooks do not exist yet.

- [ ] **Step 3: Create notebooks as valid JSON**

Create each notebook with `nbformat: 4`, `nbformat_minor: 5`, Python 3 kernelspec metadata, and cells matching these requirements:

- `00_project_overview.ipynb`: markdown overview, architecture diagram, synthetic-data warning, deterministic validation vs ML prediction note, training in Colab note; code imports `validate_cicy_matrix` and validates `[[3,0,1],[0,3,1]]`.
- `01_data_exploration.ipynb`: markdown synthetic-data warning; code imports `load_fixture_dataset`, displays head, record count, `h11` distribution, `h21` distribution, matrix shapes, and matplotlib histograms.
- `02_colab_train_baseline_model.ipynb`: markdown title "CY-Scout Colab Training Notebook"; markdown says "This notebook trains a baseline model outside the local development environment.", fixture data is synthetic/toy, artifacts must be downloaded/copied back; code detects Colab, has optional Google Drive mount guarded by Colab check, `%pip install -e ".[dev,notebook]"`, loads fixture data, shows custom CSV hook, trains via `train_baseline_from_dataframe`, saves to `/content/cy_scout_artifacts`, smoke predicts after training, downloads artifacts through `google.colab.files` only in Colab, and lists local copy destinations.
- `03_prediction_and_explanation_demo.ipynb`: code validates example matrix, calls `predict`, prints structured result, displays deterministic explanation, and notes missing artifacts mean training in Colab first.
- `04_error_analysis_colab.ipynb`: markdown says intended for Colab after training and fixture metrics are not scientifically meaningful; code train/test splits fixture data, trains temporary model inside notebook, computes toy h11/h21 accuracy, and shows mispredicted examples.
- `05_gnn_experiment_placeholder.ipynb`: markdown explains future PI-CY Encoder; code shows a matrix converted into row nodes, column nodes, and weighted edges using plain Python data structures; no PyTorch Geometric dependency.

Use a small helper script during implementation if useful, but commit only the notebooks and tests.

- [ ] **Step 4: Run notebook tests**

Run:

```bash
pytest tests/test_notebooks_exist.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add notebooks tests/test_notebooks_exist.py
git commit -m "docs: add cy scout notebooks"
```

---

### Task 8: Full Verification And Final Polish

**Files:**
- Modify as needed: `README.md`
- Modify as needed: `AGENTS.md`
- Modify as needed: any files from previous tasks only for test or lint fixes.

**Interfaces:**
- Consumes the complete project.
- Produces a verified MVP scaffold with all requested finish commands run except prohibited training/notebook execution.

- [ ] **Step 1: Install editable package with extras**

Run:

```bash
pip install -e ".[dev,notebook]"
```

Expected: package installs successfully.

- [ ] **Step 2: Run all tests**

Run:

```bash
pytest
```

Expected: PASS.

- [ ] **Step 3: Run validation CLI**

Run:

```bash
cy-scout validate --matrix "[[3,0,1],[0,3,1]]"
```

Expected: JSON with `"valid": true`, `"ambient_dimensions": [3, 3]`, and `"complex_dimension": 3`.

- [ ] **Step 4: Run prediction CLI**

Run:

```bash
cy-scout predict --matrix "[[3,0,1],[0,3,1]]"
```

Expected: command does not crash. If model artifacts do not exist, JSON has `"h11": null`, `"h21": null`, `"euler": null`, and a warning telling the user to train in Colab using `notebooks/02_colab_train_baseline_model.ipynb`.

- [ ] **Step 5: Run train-info CLI**

Run:

```bash
cy-scout train-info
```

Expected: explains Google Colab workflow and artifact destinations.

- [ ] **Step 6: Confirm prohibited commands were not run**

Confirm no local training artifacts exist:

```bash
find artifacts -type f ! -name ".gitkeep" -print
```

Expected: no output.

Do not run:

```bash
cy-scout train
```

Do not execute any notebook.

- [ ] **Step 7: Check git status**

Run:

```bash
git status --short
```

Expected: only intended files changed. Existing `.DS_Store` may remain untracked if it was present before this work.

- [ ] **Step 8: Commit final polish if needed**

If verification required any small fixes, commit them:

```bash
git add README.md AGENTS.md pyproject.toml src tests notebooks data artifacts .gitignore .env.example
git commit -m "test: verify cy scout mvp foundation"
```

Skip this commit if no files changed after the previous task commits.

---

## Self-Review

- Spec coverage: The plan covers metadata, guidance docs, README, environment variables, synthetic fixture data, schemas, matrix parsing, deterministic validation, loaders, features, baseline model, training helpers, prediction, uncertainty, nearest neighbors, deterministic Turkish explanations, optional Foundry fallback, RAG skeleton, CLI, FastAPI, Streamlit, all required notebooks, all requested tests, and final finish commands.
- Placeholder scan: No incomplete markers or vague "write tests" steps are used. The GNN and RAG placeholder concepts are explicitly scoped future skeletons requested by the spec.
- Type consistency: Public signatures match the approved design: `parse_matrix_text`, `validate_cicy_matrix`, `load_cicy_csv`, `load_fixture_dataset`, `TabularFeatureExtractor`, `BaselineHodgeModel`, `NearestCICYIndex`, `train_baseline_from_dataframe`, `train_baseline_from_fixture`, `predict`, `build_deterministic_explanation`, and `explain_with_foundry_or_fallback`.
