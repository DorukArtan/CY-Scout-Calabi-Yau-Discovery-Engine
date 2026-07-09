# CY-Scout Python MVP Design

Date: 2026-07-09

## Goal

Build the first Python MVP foundation for CY-Scout inside the nested repository root. This phase creates reusable package code, deterministic CICY-style matrix validation, feature extraction, Colab-callable training helpers, prediction behavior that is safe when artifacts are missing, a FastAPI skeleton, a Streamlit skeleton, lightweight notebooks, and tests.

This phase does not train a real model locally, does not create trained artifacts, and does not claim scientific discovery or proof.

## Scope

The implementation will create a `src/cy_scout` package with these responsibilities:

- Parse matrix input from JSON-style or whitespace-style text.
- Validate CICY-style configuration matrices deterministically.
- Extract stable tabular features from varying matrix shapes.
- Define a baseline Hodge prediction model that can be trained later in Google Colab.
- Return structured prediction results, including graceful missing-model warnings.
- Provide optional Foundry Local explanation support with deterministic fallback.
- Expose CLI, FastAPI, and Streamlit entry points.
- Provide small synthetic fixture data and Colab-ready notebooks.
- Add tests that do not require internet, Foundry Local, Colab, GPU, notebooks execution, or trained model artifacts.

Out of scope:

- Local training during this implementation.
- Running notebooks during verification.
- Creating `artifacts/models/baseline.joblib` or `artifacts/indexes/nearest.joblib`.
- Scientific claims that ML output is proof or that the MVP discovers new Calabi-Yau manifolds.

## Architecture

The MVP will use a standard Python `src` layout:

```text
README / AGENTS / pyproject
        |
        v
src/cy_scout/
  domain/       deterministic matrix parsing and validation
  data/         fixture and CSV loading
  features/     tabular feature extraction
  models/       baseline model, Colab training helpers, prediction orchestration
  uncertainty/  confidence helpers
  similarity/   nearest-neighbor index
  explain/      deterministic Turkish explanations
  foundry/      optional Foundry Local fallback and future RAG skeleton
  api/          FastAPI app
  app/          Streamlit app
  cli.py        command line interface
```

The data flow is:

```text
matrix text/API/UI input
 -> parse matrix
 -> deterministic validation
 -> if invalid: structured result with no ML prediction
 -> if valid and artifacts missing: structured warning result
 -> if valid and artifacts exist: load model/index, predict h11/h21, compute Euler, explain
```

Deterministic validation remains separate from ML prediction throughout the package.

## Components

### Project Metadata And Docs

`pyproject.toml` will define `cy-scout`, Python `>=3.11`, runtime dependencies, optional development and notebook dependencies, and the `cy-scout` CLI entry point. `README.md`, `AGENTS.md`, `.gitignore`, and `.env.example` will document conservative scientific usage, setup, verification, Colab training, API/UI commands, and artifact placement.

### Domain Validation

`domain/matrix_io.py` will parse JSON-style and whitespace-style matrix input. `domain/cicy.py` will return a `ValidationResult` rather than throwing for normal invalid matrices. It will check rectangular shape, integer and nonnegative entries, nonzero rows and columns, derived or provided ambient dimensions, and complex dimension equal to 3.

### Data And Features

`data/loader.py` will load CSV records, parse `matrix_json`, require expected columns, and strictly check Euler consistency. `features/tabular.py` will build stable numeric arrays across different matrix shapes using shape counts, sums, rank, norm, sorted row/column/ambient features, degree histograms, and complex dimension.

### Models And Prediction

`models/baseline.py` will provide a scikit-learn baseline model with one classifier for `h11` and one for `h21`, including tiny-data handling and joblib persistence. `models/train.py` will expose Colab-callable helpers that train and save the baseline model and nearest-neighbor index, but these helpers will not be executed locally during implementation.

`models/predict.py` will be the main orchestration layer. It will validate first, then either return invalid results, return a missing-model warning, or load artifacts and predict. If an index is available, it will include nearest examples. If explanations are requested, it will use Foundry Local only when configured and fall back deterministically.

### Explanations, Foundry, And RAG

`explain/deterministic.py` will generate conservative Turkish explanations and explicitly state that predictions are ML estimates, not mathematical proofs. `foundry/client.py` and `foundry/explainer.py` will keep Foundry Local optional and failure-safe. `foundry/rag.py` will contain lightweight future-facing helpers without external network calls.

### Interfaces

The CLI will support:

- `cy-scout validate --matrix "..."`
- `cy-scout predict --matrix "..."`
- `cy-scout train-info`

There will be no required local `cy-scout train` workflow.

FastAPI will expose `GET /health` and `POST /predict` without requiring model artifacts at startup. Streamlit will call package prediction code directly and show validation, predictions when available, warnings, nearest examples, and explanations.

### Notebooks

Six lightweight notebooks will demonstrate overview, fixture exploration, Colab training, prediction/explanation, Colab error analysis, and a future GNN placeholder. The notebooks will call package code and include explicit warnings that fixture data is synthetic and not scientifically meaningful. They will not be executed as part of this implementation.

## Error Handling

Normal user input problems produce structured results or clear CLI errors. Missing trained artifacts produce a successful structured prediction response with warnings that point to `notebooks/02_colab_train_baseline_model.ipynb` and artifact destinations:

- `artifacts/models/baseline.joblib`
- `artifacts/indexes/nearest.joblib`

Foundry Local configuration or connection failures fall back to deterministic explanations. Tests avoid external services and artifacts.

## Testing And Verification

Tests will cover matrix parsing, deterministic validation, feature extraction stability, fixture loading, missing-model prediction behavior, API behavior without artifacts, Foundry fallback, and notebook existence/valid JSON. Verification will run:

```bash
pip install -e ".[dev,notebook]"
pytest
cy-scout validate --matrix "[[3,0,1],[0,3,1]]"
cy-scout predict --matrix "[[3,0,1],[0,3,1]]"
cy-scout train-info
```

Verification will not run `cy-scout train` and will not execute notebooks.

## Risks And Mitigations

- Large scaffold risk: keep modules focused and verify incrementally with tests.
- Artifact absence risk: make missing-model behavior a first-class tested path.
- Scientific overclaim risk: document limitations and encode conservative wording in explanations and docs.
- Notebook drift risk: keep notebooks lightweight and have tests validate that required notebooks exist and parse as JSON.
- Tiny dataset risk: use deterministic or graceful model behavior for single-class labels and clearly label fixture data as toy.
