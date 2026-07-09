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
