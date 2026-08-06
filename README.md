# CY-Scout

CY-Scout is a local research-oriented Python MVP for analyzing CICY-style Calabi-Yau configuration matrices. This first phase is a working foundation, not a final scientific model.

<p align="center">
  <img
    src="docs/screenshots/landscape-overview.png"
    alt="CY-Scout interactive 3D PCA landscape with the user matrix and nearest CICY records highlighted"
    width="100%"
  >
</p>

<p align="center">
  <em>Interactive 3D PCA projection of 7,868 CICY reference records, with the analyzed matrix and nearest records highlighted.</em>
</p>

## Interface Preview

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Matrix analysis</strong><br><br>
      Enter a CICY-style configuration, control Top-K and neighbor count, and run the local analysis.
      <br><br>
      <img src="docs/screenshots/analysis-input.png" alt="CY-Scout matrix analysis input">
    </td>
    <td width="50%" valign="top">
      <strong>Predictions and uncertainty</strong><br><br>
      Review deterministic structure, ensemble predictions, confidence bars, and ranked alternatives.
      <br><br>
      <img src="docs/screenshots/predictions-and-top-k.png" alt="CY-Scout Hodge predictions and Top-K candidates">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Interactive record inspection</strong><br><br>
      Rotate and inspect the landscape while reading known CICY metadata through Plotly hover details.
      <br><br>
      <img src="docs/screenshots/landscape-record-hover.png" alt="CICY landscape record hover details">
    </td>
    <td width="50%" valign="top">
      <strong>User and neighbor focus</strong><br><br>
      Distinguish the user matrix, nearest records, and a near-exact embedding match in the same view.
      <br><br>
      <img src="docs/screenshots/landscape-neighbor-focus.png" alt="CICY landscape focused on the user matrix and nearest records">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Grounded local explanation</strong><br><br>
      Present verified analysis evidence through Foundry Local without allowing it to alter predictions.
      <br><br>
      <img src="docs/screenshots/foundry-explanation.png" alt="Foundry Local grounded CY-Scout explanation">
    </td>
    <td width="50%" valign="top">
      <strong>Ask about the current analysis</strong><br><br>
      Ask bounded follow-up questions using only the evidence produced for the current matrix.
      <br><br>
      <img src="docs/screenshots/foundry-analysis-qa.png" alt="Foundry Local analysis question and answer">
    </td>
  </tr>
</table>

> Screenshots show one example analysis. Model outputs and embedding similarities are
> empirical signals, not mathematical proofs.

## What This MVP Does

- Validates CICY-style matrix inputs deterministically.
- Extracts reusable tabular features from matrices.
- Provides a standalone V4 ensemble training workflow for Google Colab.
- Runs all three exported V4 checkpoints locally when the inference extra is installed.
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

### Quick start

Requirements:

- Python 3.11 or newer.
- Internet access during the first setup.
- Homebrew on Apple-silicon macOS if Foundry Local is not already installed.

```bash
git clone https://github.com/DorukArtan/CY-Scout-Calabi-Yau-Discovery-Engine.git
cd CY-Scout-Calabi-Yau-Discovery-Engine
./run.sh
```

`./run.sh` is the canonical project entry point. It performs the following steps
before starting Streamlit:

1. Creates `.venv` and installs the inference dependencies when needed.
2. Downloads the official V4 model bundle and verifies its pinned SHA-256 checksum.
3. Runs `scripts/setup_foundry_local.sh`.
4. On Apple-silicon macOS, installs a missing Foundry Local CLI through Homebrew.
5. Starts the Foundry Local service and downloads `qwen3-4b` when needed.
6. Builds the optional scientific RAG index with the configured embedding model when
   the index does not already exist.
7. Loads `qwen3-4b`, resolves its
   hardware-specific model ID, and writes the local connection settings to `.env`.
8. Starts the Streamlit application.

The setup is reusable: existing verified artifacts and installed components are
reused on later runs. Foundry Local remains optional and failure-safe. If its CLI,
service, model download, or optional Python SDK cannot be prepared, CY-Scout still
starts and uses deterministic fallback explanations.

To skip the optional Foundry preparation explicitly:

```bash
CY_SCOUT_SKIP_FOUNDRY_LOCAL=1 ./run.sh
```

To prepare the project without launching Streamlit:

```bash
./setup.sh
```

`./setup.sh` performs the same environment, V4 model, and Foundry Local preparation
as `./run.sh`, but stops before launching the application.

For development and notebook dependencies:

```bash
.venv/bin/python -m pip install -e ".[dev,notebook,inference,rag]"
```

## Tests

```bash
pytest
```

## CLI

```bash
cy-scout validate --matrix "[[3,0,1],[0,3,1]]"
cy-scout predict --matrix "[[3,0,1],[0,3,1]]"
cy-scout setup
cy-scout rag-build
cy-scout rag-status
cy-scout train-info
```

`cy-scout setup` downloads the official V4 release to
`artifacts/models/cy_scout_model_bundle_v4.zip` and verifies its pinned checksum.
Missing or incompatible artifacts return a structured warning instead of silently
using another model.

## API

```bash
uvicorn cy_scout.api.main:app --reload
```

Endpoints:

- `GET /health`
- `POST /predict`

## Streamlit

```bash
./run.sh
```

### V4 CICY Landscape

The quick-start flow prepares both the V4 model and optional Foundry Local support.
To launch Streamlit manually from an already prepared checkout without rerunning
the setup checks:

```bash
.venv/bin/streamlit run src/cy_scout/app/streamlit_app.py
```

The direct Streamlit command does not run the Foundry setup script. Use `./run.sh`
when the local service or `qwen3-4b` may not have been prepared yet.

Open **CICY Landscape** from the Streamlit sidebar. The page validates the V4 ZIP and
shows the known catalog as an interactive three-dimensional PCA projection. It can
color records by `h11`, `h21`, or Euler value and search for an exact Hodge pair. If
the pair is absent, it lists the five nearest distinct catalog pairs using
`abs(Δh11) + abs(Δh21)` and highlights the first three.

This view is a catalog visualization, not physical space, moduli space, a model
prediction, or mathematical proof. The landscape page itself remains PyTorch-free
and does not position a newly entered matrix.

On the main analysis page, a valid user matrix can be projected with the live V4
model and compared with known records in the full 192-dimensional scaled embedding.
The selected result count controls the number of highlighted and tabulated
neighbors. The nearest distance is compared with the bundle's different-group p90
and p99 reference thresholds to show a conservative `Familiar`, `Edge`, or `Outside`
model-familiarity label. A distance within the documented float32 tolerance is
reported as a near-exact catalog embedding match, not as configuration-matrix
identity, mathematical equivalence, or proof.

## Google Colab Training

Open `notebooks/cy_scout_colab_training.ipynb` directly in Google Colab. The notebook is standalone: it does not clone this repository or install CY-Scout.

Upload `cy_scout_cicy3_dataset.zip` to Google Drive, set `ZIP_PATH` and `OUTPUT_DIR` in the notebook, then use **Run all**. The notebook writes:

- `cy_scout_model_bundle_v4.zip`
- `metrics_v4.json`
- `split_manifest_v4.json`

The V4 bundle's known-catalog landscape and three-checkpoint neural ensemble are
connected to the existing Streamlit, API, and CLI prediction boundary. Predictions
are empirical ML estimates, not mathematical proofs.

## Optional Foundry Local

### Automatic setup

Both `./setup.sh` and `./run.sh` call:

```bash
./scripts/setup_foundry_local.sh
```

The Foundry setup script:

- Can be rerun safely.
- Defaults to the `qwen3-4b` model alias.
- Installs a missing Foundry Local CLI through Homebrew on Apple-silicon macOS.
- Attempts to install the optional Foundry Local Python SDK in `.venv`.
- Starts or restarts the local service when necessary.
- Builds the local scientific RAG index when it is missing, downloading the
  configured `qwen3-embedding-0.6b` embedding model on the first build.
- Downloads and loads `qwen3-4b`.
- Uses the GPU model on Apple-silicon macOS; other platforms keep Foundry's
  automatic device choice.
- Reads the current loopback service URL and loaded hardware-specific model ID.
- Creates `.env` from `.env.example` when needed and updates only the three Foundry
  chat keys, preserving all other settings.

The resulting values look like this; the port and full model ID are machine-specific:

```dotenv
FOUNDRY_LOCAL_BASE_URL=http://127.0.0.1:<PORT>
FOUNDRY_LOCAL_MODEL=<LOADED_QWEN3_4B_MODEL_ID>
FOUNDRY_LOCAL_MODEL_ALIAS=qwen3-4b
```

To skip Foundry preparation while keeping the rest of project setup enabled:

```bash
CY_SCOUT_SKIP_FOUNDRY_LOCAL=1 ./run.sh
```

The automatic device choice can be overridden explicitly to use the CPU fallback:

```bash
FOUNDRY_LOCAL_MODEL_DEVICE=CPU ./run.sh
```

To prepare Foundry Local but skip only the scientific RAG index build:

```bash
CY_SCOUT_SKIP_RAG_BUILD=1 ./run.sh
```

### Manual installation

On Apple-silicon macOS, install and prepare Foundry Local manually with:

```bash
brew tap microsoft/foundrylocal
brew install foundrylocal
foundry --version
foundry service status
foundry model info qwen3-4b
foundry model download qwen3-4b --device GPU
foundry model load qwen3-4b --device GPU
```

To open an optional interactive terminal chat with the model:

```bash
foundry model run qwen3-4b
```

Type `/exit` to leave the interactive model session. If the service cannot be
reached, restart it and rerun the project setup:

```bash
foundry service restart
./scripts/setup_foundry_local.sh
```

### Environment configuration

The automation creates and configures `.env`; copying it manually is not required.
For a fully manual setup, copy `.env.example` to `.env` and configure:

```dotenv
FOUNDRY_LOCAL_BASE_URL=
FOUNDRY_LOCAL_MODEL=qwen3-4b
FOUNDRY_LOCAL_MODEL_ALIAS=qwen3-4b
FOUNDRY_LOCAL_EMBEDDING_MODEL=qwen3-embedding-0.6b
CY_SCOUT_V4_MODEL_PATH=artifacts/models/cy_scout_model_bundle_v4.zip
CY_SCOUT_V4_LANDSCAPE_PATH=artifacts/models/cy_scout_model_bundle_v4.zip
CY_SCOUT_RAG_MANIFEST_PATH=knowledge/sources.json
CY_SCOUT_RAG_INDEX_PATH=artifacts/indexes/scientific_rag.sqlite3
```

Foundry Local is optional and restricted to a loopback HTTP(S) endpoint. If it is
not configured, unavailable, or returns an explanation outside the evidence
contract, CY-Scout uses deterministic fallback explanations.

For manual configuration, use the service root from `foundry service status`
without `/v1` or `/openai/status` and the exact loaded model ID reported by the
local `/v1/models` endpoint:

```dotenv
FOUNDRY_LOCAL_BASE_URL=http://127.0.0.1:<YOUR_PORT>
FOUNDRY_LOCAL_MODEL=<YOUR_LOADED_QWEN3_4B_MODEL_ID>
FOUNDRY_LOCAL_MODEL_ALIAS=qwen3-4b
```

### Optional Scientific RAG

The controlled RAG layer is separate from the V4 prediction model and its
192-dimensional landscape embedding. It uses a Foundry Local text-embedding model
only to retrieve relevant passages from the tracked source allowlist in
`knowledge/sources.json`; it cannot change predictions or 3D coordinates.

The normal `./setup.sh` and `./run.sh` flows install the optional Microsoft SDK and
build this index automatically when it is missing. The same operations can be run
or inspected manually with:

```bash
.venv/bin/python -m pip install -e ".[rag]"
.venv/bin/cy-scout rag-build
.venv/bin/cy-scout rag-status
```

The first automatic or manual build may download and load the configured
`qwen3-embedding-0.6b` model. If that alias is not available for the machine's
Foundry catalog, set `FOUNDRY_LOCAL_EMBEDDING_MODEL` to the embedding alias reported
locally and rebuild the index. The generated SQLite index remains local under
`artifacts/indexes/` and is ignored by Git; the small project-authored summaries and
their public HTTPS source links remain reviewable in the repository.

Existing valid indexes are reused on later application launches. Delete the local
index or run `cy-scout rag-build` manually when the tracked scientific summaries or
embedding configuration intentionally changes.

RAG is used only for supported scientific concept questions. Matrix recommendations
remain refused, retrieved text is treated as untrusted data, URLs are never supplied
to the language model, and accepted answers still pass the existing number,
classification, and proof-claim checks. When relevant retrieval is unavailable,
the original bounded analysis Q&A behavior remains in effect.

### Matrix-Type Classification

The deterministic domain layer now canonicalizes equivalent row and column
permutations before matching a small, source-qualified registry. It recognizes
Quintic, Bicubic, Tetraquadric, two explicitly distinguished Split Quintic
configurations, and Schoen / Split Bicubic only when an exact pattern matches.
Otherwise it returns a structural description containing the ambient product,
codimension, and polynomial multi-degrees. Invalid matrices receive no type. Analyze
shows this deterministic classification separately from the ML predictions.

The explanation layer sends Foundry Local a bounded, versioned evidence contract:
deterministic validation and matrix classification, ML predictions and Top-K
probabilities, plus available similarity/familiarity facts without embeddings or 3D
coordinates. A deterministic safe draft defines the factual boundary while allowing
Qwen3-4B to phrase the explanation naturally in Turkish. Foundry cannot alter stored
validation or prediction values.
Responses that omit required facts, introduce unknown numbers or citations, or
overstate ML output are rejected in favor of the deterministic fallback. Analyze
labels the displayed explanation source.

Every valid explained analysis shows a **Bu analiz hakkında sor** section. The
section reports whether Foundry Local is configured; unavailable requests return a
clear warning instead of disappearing. This first-version Q&A is limited to the
current result. A topic router groups varied wording into a small set of
question families: catalog records, Top-K, confidence, Hodge concepts, predictions,
deterministic classification, embedding similarity, scientific limitations,
overview, allowlisted scientific knowledge, and unsupported requests. For Hodge and
general CICY concept questions, the optional local RAG index contributes up to three
relevant source passages and the UI shows their tracked links. Foundry receives only
the selected family's
evidence slice, scope-specific term guide, and an approved safe answer draft instead
of the complete analysis for every question. Simple definitions, identifiers, and
lookups use Qwen3's direct `/no_think` mode. Questions that ask why, how, for a
comparison, or for a relationship can use `/think`; internal thinking text is never
shown and only the final answer is validated. The answer may use natural wording and
does not need to repeat a fixed disclaimer after every response. If its first
response violates the semantic contract, one direct local repair attempt uses the
safe draft. Previous
turns remain visible in the Streamlit session but are not sent back to Foundry, so
an earlier topic cannot contaminate the next answer. User questions remain
untrusted input. The answer cannot change `h11`, `h21`, Euler, matrix
classification, or introduce unsupported numbers, citations, or proof claims.
Questions and answers are cleared when a new matrix is analyzed. If Foundry is
unavailable or both responses fail the contract, the UI shows a warning instead of
presenting an unverified answer. Each accepted answer is labelled
**Source · Foundry Local**.

## Data Notice

Real scientific data is not stored in this repository. The only bundled CSV is the
synthetic test fixture under `tests/fixtures/`; it is not scientifically meaningful.
Apache-2.0 does not relicense external scientific data. See
[`DATA_LICENSE.md`](DATA_LICENSE.md) for the data boundary and
[`MODEL_LICENSE.md`](MODEL_LICENSE.md) for the scope of CY-Scout model artifacts.

The separately published V4 Release artifact contains model weights and the derived
reference material required by the 3D catalog experience. Its source boundary,
attribution, checksum, and scientific limitations are documented in
[`MODEL_RELEASE.md`](MODEL_RELEASE.md).

## Author and Citation

CY-Scout was created and is primarily authored by **Mehmet Doruk Artan**. If the
project supports research or a publication, use the preferred metadata in
[`CITATION.cff`](CITATION.cff). Contributor attribution is recorded in
[`AUTHORS.md`](AUTHORS.md) and the Git history.

## License

Original CY-Scout software and documentation are licensed under the
[Apache License 2.0](LICENSE). Redistributions must preserve applicable copyright,
license, and attribution notices and identify modified files as required by the
license. See [`NOTICE`](NOTICE), [`MODEL_LICENSE.md`](MODEL_LICENSE.md), and
[`DATA_LICENSE.md`](DATA_LICENSE.md) for attribution and scope details.
