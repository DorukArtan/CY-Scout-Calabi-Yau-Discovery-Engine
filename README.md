# CY-Scout

CY-Scout is a local research-oriented Python MVP for analyzing CICY-style Calabi-Yau configuration matrices. This first phase is a working foundation, not a final scientific model.

## What This MVP Does

- Validates CICY-style matrix inputs deterministically.
- Extracts reusable tabular features from matrices.
- Provides a standalone baseline training workflow for Google Colab.
- Loads trained artifacts only when they exist.
- Returns helpful missing-model messages before artifacts exist.
- Exposes CLI, FastAPI, Streamlit, and a standalone Colab notebook.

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

## Google Colab Training

Open `notebooks/cy_scout_colab_training.ipynb` directly in Google Colab. The notebook is standalone: it does not clone this repository or install CY-Scout.

Upload `cy_scout_cicy3_dataset.zip` to Google Drive, set `ZIP_PATH` and `OUTPUT_DIR` in the notebook, then use **Run all**. The notebook writes:

- `cy_scout_model_bundle.joblib`
- `metrics.json`
- `split_manifest.json`

The standalone bundle is not yet connected to local Streamlit/API prediction.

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

Real scientific data is not stored in this repository. The only bundled CSV is the synthetic test fixture under `tests/fixtures/`; it is not scientifically meaningful.
