# Standalone Colab Training And Data Cleanup Design

Date: 2026-07-13

## Goal

Replace the six demonstration notebooks with one standalone Google Colab training notebook and remove the repository-level `data/` directory. The user will upload `cy_scout_cicy3_dataset.zip` to Google Drive and open the notebook directly in Colab.

The notebook must not clone the GitHub repository, install CY-Scout from GitHub, download the dataset from the internet, or require source files from this repository at runtime.

## Scope

The implementation will:

- Create one standalone Colab notebook at `notebooks/cy_scout_colab_training.ipynb`.
- Remove the six existing notebooks.
- Remove `data/raw/`, `data/processed/`, `data/papers/`, and `data/fixtures/`.
- Move the small synthetic fixture needed by automated tests to `tests/fixtures/sample_cicy.csv`.
- Update only the package references, tests, ignores, and documentation that would otherwise break because of those moves.
- Keep real datasets and generated model artifacts out of Git.

Out of scope:

- Cloning or installing the GitHub repository in Colab.
- Downloading data from Oxford or another internet source inside the notebook.
- Uploading the local project to Google Drive.
- Training a model locally during implementation or verification.
- Adding another Calabi-Yau dataset.
- Adding a GNN experiment.

## Colab Notebook

The notebook will be self-contained and organized as a linear Run All workflow:

1. Install only public Python dependencies needed for training.
2. Mount Google Drive.
3. Set editable `ZIP_PATH`, `OUTPUT_DIR`, and random seed values near the top.
4. Copy the ZIP from Drive to Colab's temporary `/content` storage.
5. Read `cicy3folds_ml_clean_7868.jsonl` directly with Python's ZIP and JSON APIs.
6. Validate required fields, matrix shape, CICY dimension constraints, Hodge labels, Euler consistency, record IDs, and expected archive member.
7. Build deterministic train, validation, and test sets while keeping records connected by nonzero `redun` references in the same split.
8. Train the tabular baseline for `h11` and `h21`.
9. Report exact accuracy, mean absolute error, joint Hodge-pair accuracy, split sizes, and leakage checks.
10. Export a versioned `joblib` model bundle, metrics JSON, and split manifest to `OUTPUT_DIR` in Google Drive.

The notebook will not silently fall back to toy data. A missing Drive mount, missing ZIP, missing archive member, invalid schema, failed scientific consistency check, or unwritable output directory will stop execution with a clear message.

## Data Contract

The authoritative input is the user's Google Drive copy of:

```text
cy_scout_cicy3_dataset.zip
```

The inspected archive has SHA-256:

```text
89fa73037d744fb13645f69cb02755df68aced081e88fd785473aafff0a448ad
```

The notebook will display the observed hash and warn when it differs. It will use the clean archive member containing 7,868 recommended ML records and will not concatenate the CSV, JSON, JSONL, or pre-split variants because they represent the same underlying dataset.

Required record fields are `id`, `num_projective_spaces`, `num_polynomials`, `ambient_dims`, `matrix`, `h11`, `h21`, `euler`, `c2`, `redun`, and `ml_use_recommended`.

## Split Safety

The pre-generated archive split will not be used. Inspection found that redundancy relationships cross its train, validation, and test boundaries.

The notebook will treat connected components formed by nonzero `redun` references as indivisible groups. It will target a deterministic 70/15/15 record split with seed 42, allow at most one percentage point of deviation per split because groups are indivisible, and verify:

- No record ID occurs in more than one split.
- No exact matrix occurs in more than one split.
- No redundancy component occurs in more than one split.
- Every marginal `h11` and `h21` class used for classifier evaluation is represented in training.

The exact assigned IDs and the configuration used to create the split will be written to `split_manifest.json` for reproducibility.

## Model Artifact

Because the notebook cannot import CY-Scout package classes, it will not serialize notebook-defined custom classes. It will export `cy_scout_model_bundle.joblib`, a versioned plain dictionary containing fitted scikit-learn estimators, feature-extraction metadata, class labels, training metadata, dataset hash, and split seed.

Nearest-neighbor generation and integration of this bundle with the local Streamlit/API application are outside this narrowed change.

## Repository Cleanup

The production `data/` directory will be deleted. Automated tests will use `tests/fixtures/sample_cicy.csv`; this file remains explicitly synthetic and scientifically meaningless.

README and agent guidance will describe Google Drive as the real dataset location and the single standalone notebook as the training entry point. Notebook tests will require exactly the new notebook and verify that it is valid notebook JSON and contains no GitHub clone or CY-Scout package installation commands.

## Testing And Verification

Automated verification will cover:

- The moved synthetic fixture still loads in package tests.
- The removed `data/` path is no longer referenced by runtime code or documentation.
- Exactly one notebook exists and parses as notebook format 4 or later.
- The notebook does not clone GitHub or install the local CY-Scout package.
- Existing matrix validation, prediction fallback, API, and explanation tests still pass.

The notebook will not be executed and no real model artifacts will be created during implementation. Final verification will run the repository test suite and lint checks locally.

## Risks And Mitigations

- **Standalone notebook drift:** Keep the notebook orchestration linear and test its required markers and prohibited commands.
- **Data leakage:** Rebuild splits from redundancy components and export the exact split manifest.
- **Drive path mistakes:** Put all editable paths in one configuration cell and fail with a precise path message.
- **Incompatible model serialization:** Export only standard scikit-learn objects and primitive metadata in a versioned bundle, then test the local compatibility loader.
- **Accidental scientific overclaim:** Label all metrics as performance on the known CICY threefold dataset, not proof of new manifold discovery.
