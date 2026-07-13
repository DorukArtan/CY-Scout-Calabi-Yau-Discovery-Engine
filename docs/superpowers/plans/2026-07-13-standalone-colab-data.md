# Standalone Colab Training And Data Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace six demo notebooks with one standalone Google Colab training notebook and remove the repository-level production `data/` directory.

**Architecture:** The single notebook is a self-contained Run All workflow that reads the user's ZIP from Google Drive, validates the clean JSONL member, creates redundancy-group-safe splits, trains scikit-learn baselines, evaluates them, and writes a portable model bundle plus JSON reports back to Drive. The repository keeps only a synthetic test fixture under `tests/fixtures`; the notebook neither clones GitHub nor imports CY-Scout package code.

**Tech Stack:** Python 3.11+, Jupyter notebook format 4, Google Colab, Google Drive mount, NumPy, pandas, scikit-learn, joblib, pytest, ruff.

## Global Constraints

- Create exactly one notebook: `notebooks/cy_scout_colab_training.ipynb`.
- The notebook must not clone GitHub, install CY-Scout, download the scientific dataset, or require repository source files at runtime.
- The authoritative input is a Google Drive copy of `cy_scout_cicy3_dataset.zip`.
- Read only `cicy3folds_ml_clean_7868.jsonl` from the ZIP for training.
- Expected ZIP SHA-256 is `89fa73037d744fb13645f69cb02755df68aced081e88fd785473aafff0a448ad`; display a warning rather than silently accepting a mismatch.
- Keep nonzero `redun` connected components within one split.
- Target 70/15/15 train/validation/test records with seed 42 and at most one percentage point deviation per split.
- Ensure every marginal `h11` and `h21` class evaluated is represented in training.
- Export `cy_scout_model_bundle.joblib`, `metrics.json`, and `split_manifest.json` to the configured Drive output directory.
- Do not create or train real model artifacts locally during implementation.
- Remove the repository-level `data/` directory.
- Keep scientific claims conservative; notebook metrics describe known-list performance, not mathematical proof or new-manifold discovery.

---

## File Structure

- Create `notebooks/cy_scout_colab_training.ipynb`: the only notebook and the complete standalone Colab workflow.
- Delete the six current files under `notebooks/`: obsolete overview, fixture exploration, package-dependent training, prediction demo, error analysis, and GNN placeholder.
- Move `data/fixtures/sample_cicy.csv` to `tests/fixtures/sample_cicy.csv`: synthetic data used only by tests and the existing fixture training helper.
- Delete `data/raw/README.md`, `data/processed/README.md`, and `data/papers/cicy_notes.md`: obsolete placeholders.
- Modify `src/cy_scout/data/loader.py`: resolve the fixture from `tests/fixtures`.
- Modify `tests/test_loader.py`: preserve fixture loading coverage.
- Create `tests/test_repository_layout.py`: enforce absence of repository `data/` and the new fixture location.
- Replace `tests/test_notebooks_exist.py`: enforce the one-notebook contract and prohibited Colab commands.
- Modify `.gitignore`: replace raw/processed exceptions with a repository-level `/data/` ignore.
- Modify `README.md`, `AGENTS.md`, `src/cy_scout/models/predict.py`, `src/cy_scout/cli.py`, `src/cy_scout/app/streamlit_app.py`, and `tests/test_prediction_missing_model.py`: remove stale notebook/data references without integrating the new bundle into the app.

---

### Task 1: Remove Production Data Layout And Relocate Test Fixture

**Files:**
- Create: `tests/test_repository_layout.py`
- Create: `tests/fixtures/sample_cicy.csv` by moving the existing fixture unchanged
- Modify: `src/cy_scout/data/loader.py`
- Modify: `.gitignore`
- Modify: `AGENTS.md`
- Delete: `data/fixtures/sample_cicy.csv`
- Delete: `data/raw/README.md`
- Delete: `data/processed/README.md`
- Delete: `data/papers/cicy_notes.md`
- Test: `tests/test_loader.py`
- Test: `tests/test_repository_layout.py`

**Interfaces:**
- Consumes: Existing `load_cicy_csv(path: str | Path) -> pd.DataFrame` and fixture CSV schema.
- Produces: `load_fixture_dataset() -> pd.DataFrame` backed by `tests/fixtures/sample_cicy.csv`; a repository with no tracked `data/` directory.

- [ ] **Step 1: Write the failing repository-layout test**

Create `tests/test_repository_layout.py`:

```python
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_production_data_directory_is_absent():
    assert not (ROOT / "data").exists()


def test_synthetic_fixture_lives_with_tests():
    fixture = ROOT / "tests" / "fixtures" / "sample_cicy.csv"
    assert fixture.is_file()
```

- [ ] **Step 2: Run the layout test and verify it fails**

Run: `pytest tests/test_repository_layout.py -v`

Expected: FAIL because `data/` exists and `tests/fixtures/sample_cicy.csv` does not.

- [ ] **Step 3: Move the fixture and update its loader path**

Move `data/fixtures/sample_cicy.csv` byte-for-byte to `tests/fixtures/sample_cicy.csv`. In `src/cy_scout/data/loader.py`, replace `load_fixture_dataset` with:

```python
def load_fixture_dataset() -> pd.DataFrame:
    """Load the synthetic fixture used only by tests and explicit demos."""
    fixture_path = (
        Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "sample_cicy.csv"
    )
    return load_cicy_csv(fixture_path)
```

Delete the remaining tracked files under `data/`. In `.gitignore`, replace the four `data/raw` and `data/processed` rules with:

```gitignore
/data/
```

In `AGENTS.md`, replace the raw-data and notebook guidance with:

```markdown
- Keep real scientific datasets outside the repository.
- The standalone Colab notebook reads the user-provided ZIP from Google Drive.
- Keep synthetic fixtures under `tests/fixtures/` and scientifically meaningless.
```

- [ ] **Step 4: Run fixture and layout tests**

Run: `pytest tests/test_loader.py tests/test_repository_layout.py -v`

Expected: 5 tests PASS.

- [ ] **Step 5: Run lint for changed Python files**

Run: `ruff check src/cy_scout/data/loader.py tests/test_loader.py tests/test_repository_layout.py`

Expected: PASS with no diagnostics.

- [ ] **Step 6: Commit the data-layout change**

```bash
git add .gitignore AGENTS.md src/cy_scout/data/loader.py tests/test_loader.py tests/test_repository_layout.py tests/fixtures/sample_cicy.csv data
git commit -m "chore: remove repository data placeholders"
```

---

### Task 2: Replace Six Notebooks With One Standalone Colab Workflow

**Files:**
- Create: `notebooks/cy_scout_colab_training.ipynb`
- Modify: `tests/test_notebooks_exist.py`
- Delete: `notebooks/00_project_overview.ipynb`
- Delete: `notebooks/01_data_exploration.ipynb`
- Delete: `notebooks/02_colab_train_baseline_model.ipynb`
- Delete: `notebooks/03_prediction_and_explanation_demo.ipynb`
- Delete: `notebooks/04_error_analysis_colab.ipynb`
- Delete: `notebooks/05_gnn_experiment_placeholder.ipynb`

**Interfaces:**
- Consumes: Drive paths `ZIP_PATH` and `OUTPUT_DIR`; ZIP member `cicy3folds_ml_clean_7868.jsonl`.
- Produces: `cy_scout_model_bundle.joblib`, `metrics.json`, and `split_manifest.json` in `OUTPUT_DIR`.

- [ ] **Step 1: Replace notebook contract tests and verify they fail**

Replace `tests/test_notebooks_exist.py` with:

```python
import json
from pathlib import Path


NOTEBOOK_DIR = Path("notebooks")
NOTEBOOK_PATH = NOTEBOOK_DIR / "cy_scout_colab_training.ipynb"


def _notebook_source() -> str:
    data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    chunks = []
    for cell in data["cells"]:
        source = cell.get("source", [])
        chunks.append("".join(source) if isinstance(source, list) else source)
    return "\n".join(chunks)


def test_exactly_one_standalone_notebook_exists():
    notebooks = sorted(path.name for path in NOTEBOOK_DIR.glob("*.ipynb"))
    assert notebooks == ["cy_scout_colab_training.ipynb"]


def test_standalone_notebook_is_valid_json():
    data = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert data["nbformat"] >= 4
    assert isinstance(data["cells"], list)


def test_notebook_has_drive_data_and_export_contract():
    source = _notebook_source()
    required = [
        "drive.mount",
        "ZIP_PATH",
        "OUTPUT_DIR",
        "cicy3folds_ml_clean_7868.jsonl",
        "cy_scout_model_bundle.joblib",
        "metrics.json",
        "split_manifest.json",
        "redun",
    ]
    for marker in required:
        assert marker in source


def test_notebook_does_not_clone_or_install_cy_scout():
    source = _notebook_source().lower()
    forbidden = ["git clone", "github.com", "pip install -e", "pip install cy-scout"]
    for marker in forbidden:
        assert marker not in source
```

Run: `pytest tests/test_notebooks_exist.py -v`

Expected: FAIL because six old notebooks exist and the standalone notebook is absent.

- [ ] **Step 2: Create notebook setup, Drive, and configuration cells**

Create a valid notebook-format-4 JSON document. Its first cells must contain these exact responsibilities and executable source:

```python
%pip install -q numpy pandas scikit-learn joblib
```

```python
from google.colab import drive

drive.mount("/content/drive")
```

```python
from pathlib import Path

ZIP_PATH = Path("/content/drive/MyDrive/CY-Scout/data/cy_scout_cicy3_dataset.zip")
OUTPUT_DIR = Path("/content/drive/MyDrive/CY-Scout/artifacts")
RANDOM_SEED = 42
EXPECTED_SHA256 = "89fa73037d744fb13645f69cb02755df68aced081e88fd785473aafff0a448ad"
ARCHIVE_MEMBER = "cicy3folds_ml_clean_7868.jsonl"
LOCAL_ZIP_PATH = Path("/content/cy_scout_cicy3_dataset.zip")
```

The title markdown must state that the workflow trains on the known CICY threefold list and does not constitute mathematical proof or discovery of a new manifold.

- [ ] **Step 3: Add ZIP copy, hashing, loading, and validation cells**

Add this import cell:

```python
import hashlib
import json
import shutil
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error
```

Then implement:

```python
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_clean_records(zip_path: Path) -> list[dict]:
    with zipfile.ZipFile(zip_path) as archive:
        if ARCHIVE_MEMBER not in archive.namelist():
            raise FileNotFoundError(f"Archive member not found: {ARCHIVE_MEMBER}")
        lines = archive.read(ARCHIVE_MEMBER).decode("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
```

Copy and inspect the archive with:

```python
if not ZIP_PATH.is_file():
    raise FileNotFoundError(f"Dataset ZIP was not found: {ZIP_PATH}")

shutil.copy2(ZIP_PATH, LOCAL_ZIP_PATH)
observed_sha256 = sha256_file(LOCAL_ZIP_PATH)
if observed_sha256 != EXPECTED_SHA256:
    warnings.warn(
        "Dataset ZIP hash differs from the inspected CY-Scout archive. "
        f"Expected {EXPECTED_SHA256}, observed {observed_sha256}."
    )

records = load_clean_records(LOCAL_ZIP_PATH)
```

Implement validation with this complete cell:

```python
REQUIRED_FIELDS = {
    "id",
    "num_projective_spaces",
    "num_polynomials",
    "ambient_dims",
    "matrix",
    "h11",
    "h21",
    "euler",
    "c2",
    "redun",
    "ml_use_recommended",
}


def validate_records(records: list[dict]) -> pd.DataFrame:
    if len(records) != 7868:
        raise ValueError(f"Expected 7868 clean records, found {len(records)}")

    seen_ids: set[int] = set()
    for position, record in enumerate(records, start=1):
        missing = REQUIRED_FIELDS.difference(record)
        if missing:
            raise ValueError(f"Record {position} is missing fields: {sorted(missing)}")

        record_id = record["id"]
        if type(record_id) is not int or record_id in seen_ids:
            raise ValueError(f"Record {position} has an invalid or duplicate id: {record_id}")
        seen_ids.add(record_id)

        matrix = record["matrix"]
        if not isinstance(matrix, list) or not matrix:
            raise ValueError(f"Record {record_id} has an empty matrix")
        if not all(isinstance(row, list) and row for row in matrix):
            raise ValueError(f"Record {record_id} has an invalid matrix row")
        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError(f"Record {record_id} has a nonrectangular matrix")
        if any(type(value) is not int or value < 0 for row in matrix for value in row):
            raise ValueError(f"Record {record_id} has a noninteger or negative matrix entry")

        if len(matrix) != record["num_projective_spaces"] or width != record["num_polynomials"]:
            raise ValueError(f"Record {record_id} has inconsistent matrix dimensions")

        ambient_dims = [sum(row) - 1 for row in matrix]
        if ambient_dims != record["ambient_dims"]:
            raise ValueError(f"Record {record_id} has inconsistent ambient dimensions")
        if sum(ambient_dims) - width != 3:
            raise ValueError(f"Record {record_id} is not a CICY threefold configuration")

        h11, h21, euler = record["h11"], record["h21"], record["euler"]
        if any(type(value) is not int for value in (h11, h21, euler)):
            raise ValueError(f"Record {record_id} has noninteger Hodge/Euler labels")
        if euler != 2 * (h11 - h21):
            raise ValueError(f"Record {record_id} fails Euler consistency")
        if record["ml_use_recommended"] is not True:
            raise ValueError(f"Record {record_id} is not recommended for ML use")
        if not isinstance(record["redun"], list) or any(
            type(value) is not int or value < 0 for value in record["redun"]
        ):
            raise ValueError(f"Record {record_id} has invalid redun metadata")

    records_df = pd.DataFrame(records).sort_values("id").reset_index(drop=True)
    records_df["matrix_key"] = records_df["matrix"].apply(
        lambda matrix: json.dumps(matrix, separators=(",", ":"))
    )
    return records_df


records_df = validate_records(records)
print(f"Validated {len(records_df):,} clean CICY records")
```

- [ ] **Step 4: Add redundancy-group-safe split cells**

Implement grouping and splitting with this complete cell:

```python
def build_redundancy_groups(records_df: pd.DataFrame) -> dict[int, int]:
    record_ids = {int(value) for value in records_df["id"]}
    parent = {record_id: record_id for record_id in record_ids}

    def find(record_id: int) -> int:
        while parent[record_id] != record_id:
            parent[record_id] = parent[parent[record_id]]
            record_id = parent[record_id]
        return record_id

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for row in records_df.itertuples(index=False):
        for linked_id in row.redun:
            if linked_id and linked_id in record_ids:
                union(int(row.id), int(linked_id))

    return {record_id: find(record_id) for record_id in sorted(record_ids)}


def make_group_safe_split(
    records_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    group_by_id = build_redundancy_groups(records_df)
    frame = records_df.copy()
    frame["group_id"] = frame["id"].map(group_by_id)
    group_sizes = frame.groupby("group_id").size().astype(int).to_dict()

    training_groups: set[int] = set()
    for column in ("h11", "h21"):
        for value in sorted(frame[column].unique()):
            candidates = set(frame.loc[frame[column] == value, "group_id"].astype(int))
            selected = min(candidates, key=lambda group_id: (group_sizes[group_id], group_id))
            training_groups.add(selected)

    all_groups = sorted(int(value) for value in frame["group_id"].unique())
    remaining_groups = [group_id for group_id in all_groups if group_id not in training_groups]
    np.random.default_rng(seed).shuffle(remaining_groups)

    targets = {"train": 0.70 * len(frame), "validation": 0.15 * len(frame), "test": 0.15 * len(frame)}
    assigned = {"train": set(training_groups), "validation": set(), "test": set()}
    counts = {
        "train": sum(group_sizes[group_id] for group_id in training_groups),
        "validation": 0,
        "test": 0,
    }

    for group_id in remaining_groups:
        split_name = max(
            ("train", "validation", "test"),
            key=lambda name: targets[name] - counts[name],
        )
        assigned[split_name].add(group_id)
        counts[split_name] += group_sizes[group_id]

    def select(groups: set[int]) -> pd.DataFrame:
        return (
            frame.loc[frame["group_id"].isin(groups)]
            .sort_values("id")
            .reset_index(drop=True)
        )

    train_df = select(assigned["train"])
    validation_df = select(assigned["validation"])
    test_df = select(assigned["test"])
    split_frames = {"train": train_df, "validation": validation_df, "test": test_df}

    for left_name, right_name in (("train", "validation"), ("train", "test"), ("validation", "test")):
        left, right = split_frames[left_name], split_frames[right_name]
        assert set(left["id"]).isdisjoint(right["id"])
        assert set(left["matrix_key"]).isdisjoint(right["matrix_key"])
        assert set(left["group_id"]).isdisjoint(right["group_id"])

    for column in ("h11", "h21"):
        training_labels = set(train_df[column])
        assert set(validation_df[column]).issubset(training_labels)
        assert set(test_df[column]).issubset(training_labels)

    target_fractions = {"train": 0.70, "validation": 0.15, "test": 0.15}
    for name, split_frame in split_frames.items():
        observed_fraction = len(split_frame) / len(frame)
        assert abs(observed_fraction - target_fractions[name]) <= 0.01

    manifest = {
        "random_seed": seed,
        "target_fractions": target_fractions,
        "actual_counts": {name: len(split_frame) for name, split_frame in split_frames.items()},
        "record_ids": {
            name: [int(value) for value in split_frame["id"]]
            for name, split_frame in split_frames.items()
        },
    }
    return train_df, validation_df, test_df, manifest


train_df, validation_df, test_df, split_manifest = make_group_safe_split(records_df)
pd.DataFrame(
    {"records": [len(train_df), len(validation_df), len(test_df)]},
    index=["train", "validation", "test"],
)
```

- [ ] **Step 5: Add feature extraction and baseline training cells**

Use this complete portable feature implementation:

```python
def fit_feature_spec(matrices: list[list[list[int]]]) -> dict[str, int]:
    return {
        "max_rows": max(len(matrix) for matrix in matrices),
        "max_cols": max(len(matrix[0]) for matrix in matrices),
        "max_degree": max(max(max(row) for row in matrix) for matrix in matrices),
    }


def transform_matrices(matrices: list[list[list[int]]], spec: dict[str, int]) -> np.ndarray:
    rows = []
    for matrix in matrices:
        array = np.asarray(matrix, dtype=float)
        row_count, col_count = array.shape
        nonzero_count = int(np.count_nonzero(array))
        total_cells = row_count * col_count

        row_sums = sorted(array.sum(axis=1).tolist())
        col_sums = sorted(array.sum(axis=0).tolist())
        ambient_dims = sorted((array.sum(axis=1) - 1).tolist())

        row_sums.extend([0.0] * (spec["max_rows"] - len(row_sums)))
        col_sums.extend([0.0] * (spec["max_cols"] - len(col_sums)))
        ambient_dims.extend([0.0] * (spec["max_rows"] - len(ambient_dims)))
        degree_counts = [
            int(np.count_nonzero(array == degree))
            for degree in range(spec["max_degree"] + 1)
        ]

        rows.append(
            [
                float(row_count),
                float(col_count),
                float(array.sum()),
                float(nonzero_count),
                float(1.0 - nonzero_count / total_cells),
                float(np.linalg.matrix_rank(array)),
                float(np.linalg.norm(array)),
                *map(float, row_sums),
                *map(float, col_sums),
                *map(float, ambient_dims),
                *map(float, degree_counts),
                float(sum(ambient_dims[:row_count]) - col_count),
            ]
        )
    return np.asarray(rows, dtype=float)
```

Fit features only on `train_df`, transform validation and test using the training spec, and train with this cell:

```python
feature_spec = fit_feature_spec(train_df["matrix"].tolist())
train_features = transform_matrices(train_df["matrix"].tolist(), feature_spec)
validation_features = transform_matrices(validation_df["matrix"].tolist(), feature_spec)
test_features = transform_matrices(test_df["matrix"].tolist(), feature_spec)

h11_model = ExtraTreesClassifier(
    n_estimators=500,
    class_weight="balanced",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)
h21_model = ExtraTreesClassifier(
    n_estimators=500,
    class_weight="balanced",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

h11_model.fit(train_features, train_df["h11"].astype(int))
h21_model.fit(train_features, train_df["h21"].astype(int))
```

- [ ] **Step 6: Add evaluation and Drive export cells**

Implement:

```python
def evaluate_split(name, records_df, features, h11_model, h21_model) -> dict:
    h11_pred = h11_model.predict(features).astype(int)
    h21_pred = h21_model.predict(features).astype(int)
    return {
        "split": name,
        "records": len(records_df),
        "h11_accuracy": float(accuracy_score(records_df["h11"], h11_pred)),
        "h21_accuracy": float(accuracy_score(records_df["h21"], h21_pred)),
        "h11_mae": float(mean_absolute_error(records_df["h11"], h11_pred)),
        "h21_mae": float(mean_absolute_error(records_df["h21"], h21_pred)),
        "joint_pair_accuracy": float(
            np.mean(
                (records_df["h11"].to_numpy() == h11_pred)
                & (records_df["h21"].to_numpy() == h21_pred)
            )
        ),
    }
```

Evaluate validation and test, show a compact DataFrame, and export with:

```python
metrics = {
    "dataset_sha256": observed_sha256,
    "archive_member": ARCHIVE_MEMBER,
    "validation": evaluate_split(
        "validation", validation_df, validation_features, h11_model, h21_model
    ),
    "test": evaluate_split("test", test_df, test_features, h11_model, h21_model),
}
display(pd.DataFrame([metrics["validation"], metrics["test"]]).set_index("split"))

bundle = {
    "artifact_version": 1,
    "artifact_type": "cy_scout_standalone_extra_trees",
    "dataset_sha256": observed_sha256,
    "archive_member": ARCHIVE_MEMBER,
    "random_seed": RANDOM_SEED,
    "feature_spec": feature_spec,
    "h11_model": h11_model,
    "h21_model": h21_model,
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(bundle, OUTPUT_DIR / "cy_scout_model_bundle.joblib")
(OUTPUT_DIR / "metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)
(OUTPUT_DIR / "split_manifest.json").write_text(
    json.dumps(split_manifest, indent=2), encoding="utf-8"
)

for filename in ("cy_scout_model_bundle.joblib", "metrics.json", "split_manifest.json"):
    print(OUTPUT_DIR / filename)
print("These outputs are ML estimates on the known CICY dataset, not mathematical proofs.")
```

- [ ] **Step 7: Delete the six obsolete notebooks and run notebook tests**

Delete all old `.ipynb` files listed in this task, leaving only `cy_scout_colab_training.ipynb`.

Run: `pytest tests/test_notebooks_exist.py -v`

Expected: 4 tests PASS.

- [ ] **Step 8: Validate notebook JSON independently**

Run:

```bash
python3 -m json.tool notebooks/cy_scout_colab_training.ipynb
```

Expected: exit code 0 and valid formatted JSON output.

- [ ] **Step 9: Commit the notebook replacement**

```bash
git add notebooks tests/test_notebooks_exist.py
git commit -m "feat: add standalone Colab training notebook"
```

---

### Task 3: Remove Stale Notebook And Data References

**Files:**
- Modify: `README.md`
- Modify: `src/cy_scout/models/predict.py`
- Modify: `src/cy_scout/cli.py`
- Modify: `src/cy_scout/app/streamlit_app.py`
- Modify: `tests/test_prediction_missing_model.py`

**Interfaces:**
- Consumes: New notebook path and Drive artifact names from Task 2.
- Produces: Accurate user-facing guidance without claiming that the standalone bundle is already integrated with local prediction.

- [ ] **Step 1: Update the missing-model test and verify it fails**

In `tests/test_prediction_missing_model.py`, replace the old notebook assertion with:

```python
assert "notebooks/cy_scout_colab_training.ipynb" in warning
assert "cy_scout_model_bundle.joblib" in warning
assert "not yet connected to local prediction" in warning
```

Run: `pytest tests/test_prediction_missing_model.py -v`

Expected: FAIL because the current warning still references the old notebook and local artifact paths.

- [ ] **Step 2: Update prediction, CLI, and Streamlit messages**

Set `COLAB_TRAINING_MESSAGE` in `src/cy_scout/models/predict.py` to:

```python
COLAB_TRAINING_MESSAGE = (
    "No trained local model artifact was found. Use "
    "notebooks/cy_scout_colab_training.ipynb in Google Colab. It exports "
    "cy_scout_model_bundle.joblib to Google Drive; that standalone bundle is "
    "not yet connected to local prediction."
)
```

Use the same factual message in `cy-scout train-info` and the Streamlit missing-model guidance. Do not instruct users to copy the bundle to `artifacts/models/baseline.joblib`.

- [ ] **Step 3: Rewrite README notebook and data sections**

Replace the six-notebook/local-data guidance with:

```markdown
## Google Colab Training

Open `notebooks/cy_scout_colab_training.ipynb` directly in Google Colab. The notebook is standalone: it does not clone this repository or install CY-Scout.

Upload `cy_scout_cicy3_dataset.zip` to Google Drive, set `ZIP_PATH` and `OUTPUT_DIR` in the notebook, then use **Run all**. The notebook writes:

- `cy_scout_model_bundle.joblib`
- `metrics.json`
- `split_manifest.json`

The standalone bundle is not yet connected to local Streamlit/API prediction.

## Data Notice

Real scientific data is not stored in this repository. The only bundled CSV is the synthetic test fixture under `tests/fixtures/`; it is not scientifically meaningful.
```

Remove references to `data/raw/`, `data/processed/`, the six old notebooks, and copying `baseline.joblib` or `nearest.joblib` from Colab.

- [ ] **Step 4: Run focused tests and stale-reference scan**

Run: `pytest tests/test_prediction_missing_model.py tests/test_api.py tests/test_notebooks_exist.py tests/test_repository_layout.py -v`

Expected: all focused tests PASS.

Run:

```bash
rg -n "data/(raw|processed|fixtures|papers)|00_project_overview|01_data_exploration|02_colab_train_baseline_model|03_prediction_and_explanation_demo|04_error_analysis_colab|05_gnn_experiment_placeholder" README.md AGENTS.md src tests notebooks
```

Expected: no matches.

- [ ] **Step 5: Run lint and commit reference cleanup**

Run: `ruff check src tests`

Expected: PASS with no diagnostics.

```bash
git add README.md src/cy_scout/models/predict.py src/cy_scout/cli.py src/cy_scout/app/streamlit_app.py tests/test_prediction_missing_model.py
git commit -m "docs: align guidance with standalone Colab workflow"
```

---

### Task 4: Final Verification

**Files:**
- Verify all files changed in Tasks 1-3.

**Interfaces:**
- Consumes: Completed standalone notebook and cleaned repository layout.
- Produces: Evidence that the repository remains healthy without running Colab training locally.

- [ ] **Step 1: Run the complete test suite**

Run: `pytest`

Expected: all tests PASS; the existing FastAPI/Starlette deprecation warning may remain.

- [ ] **Step 2: Run complete lint**

Run: `ruff check src tests`

Expected: PASS with no diagnostics.

- [ ] **Step 3: Validate notebook and repository layout**

Run: `python3 -m json.tool notebooks/cy_scout_colab_training.ipynb`

Expected: exit code 0.

Run: `find notebooks -maxdepth 1 -name '*.ipynb' -print`

Expected: only `notebooks/cy_scout_colab_training.ipynb`.

Run: `test ! -d data`

Expected: exit code 0.

- [ ] **Step 4: Verify no artifacts or unrelated changes were introduced**

Run: `find artifacts -type f ! -name '.gitkeep' -print`

Expected: no output.

Run: `git status --short`

Expected: clean working tree after all task commits.
