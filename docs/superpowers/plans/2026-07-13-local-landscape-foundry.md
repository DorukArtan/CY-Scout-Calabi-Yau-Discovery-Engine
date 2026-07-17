# Local CICY Landscape And Foundry Local Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Connect the standalone Colab model bundle to local prediction, position entered matrices in an interactive 3D CICY feature landscape, and explain verified results with Foundry Local plus a deterministic fallback.

**Architecture:** Colab exports a versioned plain-dictionary bundle containing the Extra Trees models, portable feature metadata, a fitted scaler/PCA projection, and the known CICY reference landscape. Local package services validate and load the bundle, calculate predictions and full-feature-space neighbors, and give Streamlit a compact result plus a cached Plotly reference frame. Foundry Local receives only bounded evidence after deterministic and ML processing.

**Tech Stack:** Python 3.11+, NumPy, pandas, scikit-learn, joblib, Pydantic, Streamlit, Plotly, pytest, Ruff, Foundry Local OpenAI-compatible REST API.

## Global Constraints

- Keep the real CICY ZIP in Google Drive; do not recreate a repository `data/` directory.
- Keep `notebooks/cy_scout_colab_training.ipynb` standalone; it must not clone or install this repository.
- Export only standard library, NumPy, pandas, and scikit-learn objects in the joblib dictionary.
- Label the projection `CICY Feature Landscape`; never call it moduli space or physical space.
- Compute neighbor and familiarity distances in the scaled full feature space, never from the three plotted PCA coordinates.
- Foundry Local may explain results but may not validate matrices, predict Hodge values, select neighbors, or change numerical outputs.
- The application must remain usable when Foundry Local is missing, stopped, slow, or malformed.
- Do not add Azure cloud deployment, storage, registry, endpoint, or authentication code.
- Do not execute real Colab training or download the real dataset during local verification.
- Preserve deterministic invalid-input behavior and conservative non-proof wording.

---

## File Map

**Create:**

- `src/cy_scout/models/bundle.py`: version-2 artifact validation and typed runtime adapter.
- `src/cy_scout/landscape/__init__.py`: landscape package exports.
- `src/cy_scout/landscape/service.py`: PCA positioning, full-space neighbors, familiarity, and reference frame.
- `src/cy_scout/app/landscape_plot.py`: testable Plotly figure construction.
- `tests/__init__.py`: make shared test helpers importable.
- `tests/bundle_factory.py`: deterministic synthetic version-2 artifact factory.
- `tests/test_model_bundle.py`: artifact contract tests.
- `tests/test_landscape.py`: positioning and retrieval tests.
- `tests/test_prediction_with_bundle.py`: end-to-end local prediction tests.
- `tests/test_landscape_plot.py`: Plotly trace and labeling tests.

**Modify:**

- `src/cy_scout/features/tabular.py`: import/export the notebook-compatible feature specification.
- `src/cy_scout/config.py`: configure the version-2 bundle path.
- `src/cy_scout/schemas.py`: add landscape and explanation-source fields.
- `src/cy_scout/models/predict.py`: use the standalone bundle and landscape service.
- `src/cy_scout/foundry/client.py`: bound local chat responses and harden failure handling.
- `src/cy_scout/foundry/explainer.py`: build bounded evidence and return explanation source.
- `src/cy_scout/explain/deterministic.py`: include familiarity without overclaiming.
- `src/cy_scout/app/streamlit_app.py`: build the wide local explorer.
- `notebooks/cy_scout_colab_training.ipynb`: export artifact version 2 and landscape arrays.
- `tests/test_features.py`: cover portable feature specification parity.
- `tests/test_notebooks_exist.py`: enforce version-2 notebook markers.
- `tests/test_prediction_missing_model.py`: update the connected-artifact message.
- `tests/test_foundry_fallback.py`: cover evidence, source, and fallback.
- `pyproject.toml`: add Plotly.
- `README.md`: document the local model, landscape, and Foundry workflow.

## Task 1: Portable Feature Contract And Bundle Loader

**Files:**

- Create: `tests/__init__.py`
- Create: `tests/bundle_factory.py`
- Create: `tests/test_model_bundle.py`
- Create: `src/cy_scout/models/bundle.py`
- Modify: `src/cy_scout/features/tabular.py`
- Modify: `src/cy_scout/config.py`
- Modify: `tests/test_features.py`

**Interfaces:**

- Produces: `TabularFeatureExtractor.from_spec(spec: dict[str, int]) -> TabularFeatureExtractor`
- Produces: `TabularFeatureExtractor.to_spec() -> dict[str, int]`
- Produces: `load_model_bundle(path: str | Path) -> ModelBundle`
- Produces: `ModelBundle.feature_extractor`, classifiers, landscape transformers, arrays, records, quantiles, and evaluation summary.
- Produces for tests: `write_test_bundle(path: Path) -> Path`

- [ ] **Step 1: Add failing feature-contract and bundle-validation tests**

Add these assertions to `tests/test_features.py`:

```python
def test_feature_spec_round_trip_preserves_transform():
    matrices = [[[3, 0, 1], [0, 3, 1]], [[1, 1], [1, 1], [1, 1]]]
    fitted = TabularFeatureExtractor().fit(matrices)
    restored = TabularFeatureExtractor.from_spec(fitted.to_spec())

    assert restored.to_spec() == fitted.to_spec()
    assert np.allclose(restored.transform(matrices), fitted.transform(matrices))
```

Create `tests/test_model_bundle.py`:

```python
from pathlib import Path

import joblib
import pytest

from cy_scout.models.bundle import BundleCompatibilityError, load_model_bundle
from tests.bundle_factory import write_test_bundle


def test_loads_version_two_bundle(tmp_path: Path):
    path = write_test_bundle(tmp_path / "bundle.joblib")

    bundle = load_model_bundle(path)

    assert bundle.artifact_version == 2
    assert bundle.reference_coordinates_3d.shape == (12, 3)
    assert len(bundle.reference_records) == 12


def test_rejects_unknown_artifact_version(tmp_path: Path):
    path = write_test_bundle(tmp_path / "bundle.joblib")
    payload = joblib.load(path)
    payload["artifact_version"] = 99
    joblib.dump(payload, path)

    with pytest.raises(BundleCompatibilityError, match="artifact_version"):
        load_model_bundle(path)


def test_rejects_reference_shape_mismatch(tmp_path: Path):
    path = write_test_bundle(tmp_path / "bundle.joblib")
    payload = joblib.load(path)
    payload["reference_records"] = payload["reference_records"][:-1]
    joblib.dump(payload, path)

    with pytest.raises(BundleCompatibilityError, match="reference"):
        load_model_bundle(path)
```

- [ ] **Step 2: Run the focused tests and confirm the missing interfaces fail**

Run:

```bash
pytest tests/test_features.py::test_feature_spec_round_trip_preserves_transform tests/test_model_bundle.py -v
```

Expected: collection or import failure because `from_spec`, `to_spec`, `models.bundle`, and `tests.bundle_factory` do not exist.

- [ ] **Step 3: Implement the portable feature methods and synthetic bundle factory**

Add to `TabularFeatureExtractor` in `src/cy_scout/features/tabular.py`:

```python
    @classmethod
    def from_spec(cls, spec: dict[str, int]) -> TabularFeatureExtractor:
        required = {"max_rows", "max_cols", "max_degree"}
        if set(spec) != required or any(type(spec[key]) is not int for key in required):
            raise ValueError("Feature spec must contain integer max_rows, max_cols, max_degree.")
        if any(spec[key] < 1 for key in required):
            raise ValueError("Feature spec values must be positive.")
        extractor = cls()
        extractor.max_rows_ = spec["max_rows"]
        extractor.max_cols_ = spec["max_cols"]
        extractor.max_degree_ = spec["max_degree"]
        extractor.feature_names_ = extractor._build_feature_names()
        return extractor

    def to_spec(self) -> dict[str, int]:
        if self.max_rows_ is None or self.max_cols_ is None or self.max_degree_ is None:
            raise ValueError("TabularFeatureExtractor must be fitted before exporting a spec.")
        return {
            "max_rows": self.max_rows_,
            "max_cols": self.max_cols_,
            "max_degree": self.max_degree_,
        }
```

Create an empty `tests/__init__.py`, then create `tests/bundle_factory.py` with a deterministic factory using the existing test fixture:

```python
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from cy_scout.data.loader import load_fixture_dataset
from cy_scout.features.tabular import TabularFeatureExtractor


def write_test_bundle(path: Path) -> Path:
    records = load_fixture_dataset()
    extractor = TabularFeatureExtractor().fit(records["matrix"].tolist())
    features = extractor.transform(records["matrix"].tolist())
    h11_model = ExtraTreesClassifier(n_estimators=20, random_state=42).fit(
        features, records["h11"].astype(int)
    )
    h21_model = ExtraTreesClassifier(n_estimators=20, random_state=42).fit(
        features, records["h21"].astype(int)
    )
    scaler = StandardScaler().fit(features)
    scaled = scaler.transform(features).astype(np.float32)
    pca = PCA(n_components=3).fit(scaled)
    coordinates = pca.transform(scaled).astype(np.float32)
    nearest = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(scaled)
    self_distances = nearest.kneighbors(scaled)[0][:, 1]
    reference_records = [
        {
            "cicy_id": str(row.cicy_id),
            "matrix_shape": tuple(np.asarray(row.matrix).shape),
            "h11": int(row.h11),
            "h21": int(row.h21),
            "euler": int(row.euler),
        }
        for row in records.itertuples(index=False)
    ]
    payload = {
        "artifact_version": 2,
        "artifact_type": "cy_scout_landscape_extra_trees",
        "dataset_sha256": "synthetic-test-fixture",
        "archive_member": "tests/fixtures/sample_cicy.csv",
        "random_seed": 42,
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "feature_spec": extractor.to_spec(),
        "h11_model": h11_model,
        "h21_model": h21_model,
        "landscape_scaler": scaler,
        "landscape_pca": pca,
        "reference_features_scaled": scaled,
        "reference_coordinates_3d": coordinates,
        "reference_records": reference_records,
        "neighbor_distance_quantiles": {
            "p90": float(np.quantile(self_distances, 0.90)),
            "p99": float(np.quantile(self_distances, 0.99)),
        },
        "evaluation_summary": {"fixture": True},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)
    return path
```

- [ ] **Step 4: Implement strict version-2 bundle loading and configuration**

Create `src/cy_scout/models/bundle.py` with `ARTIFACT_VERSION = 2`, `ARTIFACT_TYPE = "cy_scout_landscape_extra_trees"`, a `BundleCompatibilityError(ValueError)`, and this frozen adapter shape:

```python
@dataclass(frozen=True)
class ModelBundle:
    artifact_version: int
    artifact_type: str
    dataset_sha256: str
    feature_extractor: TabularFeatureExtractor
    h11_model: Any
    h21_model: Any
    landscape_scaler: Any
    landscape_pca: Any
    reference_features_scaled: np.ndarray
    reference_coordinates_3d: np.ndarray
    reference_records: list[dict[str, Any]]
    neighbor_distance_quantiles: dict[str, float]
    evaluation_summary: dict[str, Any]
```

Implement `load_model_bundle` to load a dictionary, require every contract key listed in the design, build `TabularFeatureExtractor.from_spec`, convert both reference arrays with `np.asarray`, require finite 2D arrays, require three PCA coordinate columns, require equal reference counts, require `p90 <= p99`, and require `predict_proba`/`transform` on the relevant estimators. Raise `BundleCompatibilityError` with the failing key or invariant in every rejection path.

Modify `src/cy_scout/config.py`:

```python
DEFAULT_BUNDLE_PATH = Path(
    os.getenv("CY_SCOUT_BUNDLE_PATH", "artifacts/models/cy_scout_model_bundle.joblib")
)
DEFAULT_MODEL_PATH = DEFAULT_BUNDLE_PATH
DEFAULT_INDEX_PATH = None
```

- [ ] **Step 5: Run focused and full regression tests**

Run:

```bash
pytest tests/test_features.py tests/test_model_bundle.py -v
pytest -q
```

Expected: focused tests pass; the existing suite remains green before prediction is switched to the bundle.

- [ ] **Step 6: Commit the artifact contract**

```bash
git add src/cy_scout/features/tabular.py src/cy_scout/models/bundle.py src/cy_scout/config.py tests/__init__.py tests/bundle_factory.py tests/test_features.py tests/test_model_bundle.py
git commit -m "feat: add portable landscape bundle contract"
```

## Task 2: Landscape Positioning And Familiarity

**Files:**

- Create: `src/cy_scout/landscape/__init__.py`
- Create: `src/cy_scout/landscape/service.py`
- Create: `tests/test_landscape.py`
- Modify: `src/cy_scout/schemas.py`

**Interfaces:**

- Consumes: `ModelBundle` from Task 1.
- Produces: `LandscapePosition` and enriched `NearestExample` schemas.
- Produces: `analyze_landscape(bundle: ModelBundle, matrix: list[list[int]], k: int) -> LandscapeAnalysis`
- Produces: `reference_frame(bundle: ModelBundle) -> pandas.DataFrame`

- [ ] **Step 1: Write failing positioning, exact-match, and outside-range tests**

Create `tests/test_landscape.py`:

```python
from pathlib import Path

import numpy as np

from cy_scout.landscape.service import analyze_landscape, reference_frame
from cy_scout.models.bundle import load_model_bundle
from tests.bundle_factory import write_test_bundle


def test_exact_known_matrix_is_positioned_and_matched(tmp_path: Path):
    bundle = load_model_bundle(write_test_bundle(tmp_path / "bundle.joblib"))
    matrix = [[3, 0, 1], [0, 3, 1]]

    analysis = analyze_landscape(bundle, matrix, k=3)

    assert np.isfinite([analysis.position.x, analysis.position.y, analysis.position.z]).all()
    assert analysis.position.familiarity == "known_match"
    assert analysis.nearest_examples[0].exact_match is True
    assert analysis.nearest_examples[0].cicy_id == "toy_001"


def test_far_feature_vector_is_marked_outside(tmp_path: Path):
    bundle = load_model_bundle(write_test_bundle(tmp_path / "bundle.joblib"))

    analysis = analyze_landscape(bundle, [[30, 0, 1], [0, 30, 1]], k=2)

    assert analysis.position.familiarity == "outside"
    assert analysis.position.nearest_distance > bundle.neighbor_distance_quantiles["p99"]


def test_reference_frame_has_one_row_per_coordinate(tmp_path: Path):
    bundle = load_model_bundle(write_test_bundle(tmp_path / "bundle.joblib"))

    frame = reference_frame(bundle)

    assert list(frame.columns) == ["cicy_id", "matrix_shape", "h11", "h21", "euler", "x", "y", "z"]
    assert len(frame) == len(bundle.reference_records)
```

- [ ] **Step 2: Run the focused test and confirm imports fail**

Run:

```bash
pytest tests/test_landscape.py -v
```

Expected: FAIL because `cy_scout.landscape` and `LandscapePosition` do not exist.

- [ ] **Step 3: Add landscape schemas**

Extend `NearestExample` in `src/cy_scout/schemas.py` with backward-compatible defaults:

```python
    distance: float | None = None
    euler: int | None = None
    matrix_shape: tuple[int, int] | None = None
    exact_match: bool = False
```

Add:

```python
class LandscapePosition(BaseModel):
    x: float
    y: float
    z: float
    familiarity: Literal["known_match", "familiar", "edge", "outside"]
    nearest_distance: float
    projection: str = "PCA"
    disclaimer: str = (
        "CICY feature projection; not physical space, moduli space, or mathematical proof."
    )
```

Import `Literal` from `typing` and later add `landscape: LandscapePosition | None = None` to `PredictionResult`.

- [ ] **Step 4: Implement full-feature-space analysis**

Create `src/cy_scout/landscape/service.py` with:

```python
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cy_scout.models.bundle import ModelBundle
from cy_scout.schemas import LandscapePosition, NearestExample


@dataclass(frozen=True)
class LandscapeAnalysis:
    position: LandscapePosition
    nearest_examples: list[NearestExample]


def analyze_landscape(
    bundle: ModelBundle,
    matrix: list[list[int]],
    k: int = 3,
) -> LandscapeAnalysis:
    raw = bundle.feature_extractor.transform([matrix])
    scaled = np.asarray(bundle.landscape_scaler.transform(raw), dtype=float)
    coordinates = np.asarray(bundle.landscape_pca.transform(scaled), dtype=float)[0]
    if coordinates.shape != (3,) or not np.isfinite(coordinates).all():
        raise ValueError("Landscape projection returned invalid coordinates.")
    distances = np.linalg.norm(bundle.reference_features_scaled - scaled[0], axis=1)
    order = np.argsort(distances)[: min(max(1, k), len(distances))]
    nearest_distance = float(distances[order[0]])
    p90 = bundle.neighbor_distance_quantiles["p90"]
    p99 = bundle.neighbor_distance_quantiles["p99"]
    if nearest_distance <= 1e-9:
        familiarity = "known_match"
    elif nearest_distance <= p90:
        familiarity = "familiar"
    elif nearest_distance <= p99:
        familiarity = "edge"
    else:
        familiarity = "outside"
    examples = []
    for index in order:
        record = bundle.reference_records[int(index)]
        distance = float(distances[int(index)])
        examples.append(
            NearestExample(
                cicy_id=str(record["cicy_id"]),
                similarity=1.0 / (1.0 + distance),
                distance=distance,
                h11=int(record["h11"]),
                h21=int(record["h21"]),
                euler=int(record["euler"]),
                matrix_shape=tuple(record["matrix_shape"]),
                exact_match=distance <= 1e-9,
            )
        )
    return LandscapeAnalysis(
        position=LandscapePosition(
            x=float(coordinates[0]),
            y=float(coordinates[1]),
            z=float(coordinates[2]),
            familiarity=familiarity,
            nearest_distance=nearest_distance,
        ),
        nearest_examples=examples,
    )


def reference_frame(bundle: ModelBundle) -> pd.DataFrame:
    frame = pd.DataFrame(bundle.reference_records).copy()
    frame[["x", "y", "z"]] = bundle.reference_coordinates_3d
    return frame[["cicy_id", "matrix_shape", "h11", "h21", "euler", "x", "y", "z"]]
```

Export these names from `src/cy_scout/landscape/__init__.py`.

- [ ] **Step 5: Run landscape and schema regressions**

```bash
pytest tests/test_landscape.py tests/test_api.py -v
```

Expected: PASS, including API serialization with `landscape=None` before Task 3.

- [ ] **Step 6: Commit positioning**

```bash
git add src/cy_scout/landscape src/cy_scout/schemas.py tests/test_landscape.py
git commit -m "feat: position matrices in CICY feature landscape"
```

## Task 3: Connect Local Prediction To The Colab Bundle

**Files:**

- Create: `tests/test_prediction_with_bundle.py`
- Modify: `src/cy_scout/models/predict.py`
- Modify: `tests/test_prediction_missing_model.py`

**Interfaces:**

- Consumes: `load_model_bundle`, `analyze_landscape`, and Task 2 schemas.
- Preserves: `predict(matrix, model_path, index_path, include_explanation, top_k)` so CLI/API callers do not break.
- Produces: populated Hodge distributions, Euler, uncertainty, nearest examples, and landscape position from a version-2 bundle.

- [ ] **Step 1: Write failing connected-prediction tests**

Create `tests/test_prediction_with_bundle.py`:

```python
from pathlib import Path

from cy_scout.models.predict import predict
from tests.bundle_factory import write_test_bundle


def test_predict_uses_standalone_bundle(tmp_path: Path):
    path = write_test_bundle(tmp_path / "cy_scout_model_bundle.joblib")

    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=path,
        index_path=None,
        include_explanation=False,
        top_k=3,
    )

    assert result.valid is True
    assert result.h11 is not None
    assert result.h21 is not None
    assert result.euler == 2 * (result.h11.prediction - result.h21.prediction)
    assert result.landscape is not None
    assert result.landscape.familiarity == "known_match"
    assert result.nearest_examples[0].cicy_id == "toy_001"


def test_predict_reports_incompatible_bundle(tmp_path: Path):
    path = tmp_path / "broken.joblib"
    path.write_text("not a joblib artifact", encoding="utf-8")

    result = predict([[3, 0, 1], [0, 3, 1]], model_path=path, include_explanation=False)

    assert result.h11 is None
    assert result.uncertainty["status"] == "incompatible_bundle"
    assert any("compatible" in warning.lower() for warning in result.warnings)
```

- [ ] **Step 2: Run the test and verify the old class loader fails**

```bash
pytest tests/test_prediction_with_bundle.py -v
```

Expected: FAIL because `predict` still calls `BaselineHodgeModel.load` and does not populate `landscape`.

- [ ] **Step 3: Replace baseline-instance loading with version-2 prediction**

In `src/cy_scout/models/predict.py`, keep the public parameters but use `DEFAULT_BUNDLE_PATH` as the default `model_path`. Add a helper that converts classifier probabilities to the existing schema:

```python
def _predict_target(model, features, top_k: int) -> HodgePrediction:
    probabilities = model.predict_proba(features)[0]
    items = [
        HodgeDistributionItem(value=int(value), probability=float(probability))
        for value, probability in zip(model.classes_, probabilities, strict=True)
    ]
    items.sort(key=lambda item: item.probability, reverse=True)
    selected = items[: max(1, top_k)]
    return HodgePrediction(
        prediction=selected[0].value,
        confidence=selected[0].probability,
        top_k=selected,
    )
```

After deterministic validation, implement these branches:

1. Missing path: return status `missing_model`, `landscape=None`, and a warning that says to run the standalone Colab notebook and place `cy_scout_model_bundle.joblib` under `artifacts/models/`.
2. `BundleCompatibilityError`, joblib deserialization, or required transformer failure: return status `incompatible_bundle`, `landscape=None`, and a concise compatibility warning.
3. Valid bundle: transform raw features once, predict both targets, calculate Euler and entropy, call `analyze_landscape`, and copy its nearest examples and position into `PredictionResult`.

Keep `index_path` accepted but unused so existing API and test callers remain source-compatible.

- [ ] **Step 4: Update the missing-model test contract**

In `tests/test_prediction_missing_model.py`, replace the obsolete assertion:

```python
assert "not yet connected to local prediction" in warning
```

with:

```python
assert "artifacts/models" in warning
assert "download" in warning.lower() or "place" in warning.lower()
```

- [ ] **Step 5: Run prediction, API, and CLI regressions**

```bash
pytest tests/test_prediction_with_bundle.py tests/test_prediction_missing_model.py tests/test_api.py -v
pytest -q
```

Expected: all tests pass; API remains usable with no artifact installed.

- [ ] **Step 6: Commit bundle-backed prediction**

```bash
git add src/cy_scout/models/predict.py tests/test_prediction_with_bundle.py tests/test_prediction_missing_model.py
git commit -m "feat: connect prediction to Colab bundle"
```

## Task 4: Export The Version-2 Landscape Bundle From Colab

**Files:**

- Modify: `notebooks/cy_scout_colab_training.ipynb`
- Modify: `tests/test_notebooks_exist.py`

**Interfaces:**

- Produces: the exact version-2 dictionary consumed by `load_model_bundle`.
- Preserves: standalone Drive mount, ZIP validation, redundancy-safe split, evaluation metrics, and three output files.

- [ ] **Step 1: Strengthen the static notebook contract test**

Extend the required markers in `tests/test_notebooks_exist.py`:

```python
required.extend(
    [
        '"artifact_version": 2',
        '"artifact_type": "cy_scout_landscape_extra_trees"',
        "StandardScaler",
        "PCA(n_components=3)",
        "reference_features_scaled",
        "reference_coordinates_3d",
        "neighbor_distance_quantiles",
        "reference_records",
        "library_versions",
    ]
)
```

- [ ] **Step 2: Run the notebook contract test and verify it fails**

```bash
pytest tests/test_notebooks_exist.py::test_notebook_has_drive_data_and_export_contract -v
```

Expected: FAIL on the first version-2 marker.

- [ ] **Step 3: Add landscape imports and make feature padding match package behavior**

In the notebook import cell, add `import sklearn`, `from sklearn.decomposition import PCA`, `from sklearn.neighbors import NearestNeighbors`, and `from sklearn.preprocessing import StandardScaler`.

In `transform_matrices`, replace the three sorted vectors with bounded forms before padding:

```python
row_sums = sorted(array.sum(axis=1).tolist())[: spec["max_rows"]]
col_sums = sorted(array.sum(axis=0).tolist())[: spec["max_cols"]]
ambient_dims = sorted((array.sum(axis=1) - 1).tolist())[: spec["max_rows"]]
```

This exactly matches the package `_pad` truncation contract for future matrices larger than the fitted feature widths.

- [ ] **Step 4: Add the full landscape build cell after evaluation**

Insert a markdown heading `## 8. Build the known CICY feature landscape`, then a code cell containing:

```python
all_features = transform_matrices(records_df["matrix"].tolist(), feature_spec)
landscape_scaler = StandardScaler().fit(all_features)
reference_features_scaled = landscape_scaler.transform(all_features).astype(np.float32)
landscape_pca = PCA(n_components=3).fit(reference_features_scaled)
reference_coordinates_3d = landscape_pca.transform(reference_features_scaled).astype(
    np.float32
)

neighbor_model = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(
    reference_features_scaled
)
self_distances = neighbor_model.kneighbors(reference_features_scaled)[0][:, 1]
neighbor_distance_quantiles = {
    "p90": float(np.quantile(self_distances, 0.90)),
    "p99": float(np.quantile(self_distances, 0.99)),
}
reference_records = [
    {
        "cicy_id": str(row.id),
        "matrix_shape": (int(row.num_projective_spaces), int(row.num_polynomials)),
        "h11": int(row.h11),
        "h21": int(row.h21),
        "euler": int(row.euler),
    }
    for row in records_df.itertuples(index=False)
]

print(f"Landscape points: {len(reference_records):,}")
print(f"PCA explained variance: {landscape_pca.explained_variance_ratio_.sum():.3f}")
```

- [ ] **Step 5: Replace the export dictionary with artifact version 2**

Renumber the export heading and set the bundle dictionary to:

```python
bundle = {
    "artifact_version": 2,
    "artifact_type": "cy_scout_landscape_extra_trees",
    "dataset_sha256": observed_sha256,
    "archive_member": ARCHIVE_MEMBER,
    "random_seed": RANDOM_SEED,
    "library_versions": {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    },
    "feature_spec": feature_spec,
    "h11_model": h11_model,
    "h21_model": h21_model,
    "landscape_scaler": landscape_scaler,
    "landscape_pca": landscape_pca,
    "reference_features_scaled": reference_features_scaled,
    "reference_coordinates_3d": reference_coordinates_3d,
    "reference_records": reference_records,
    "neighbor_distance_quantiles": neighbor_distance_quantiles,
    "evaluation_summary": metrics,
}
```

- [ ] **Step 6: Validate notebook JSON and every code cell without running Colab**

```bash
python -m json.tool notebooks/cy_scout_colab_training.ipynb >/dev/null
python -c 'import ast,json; p=json.load(open("notebooks/cy_scout_colab_training.ipynb")); [ast.parse("".join(c.get("source",[])).replace("%pip install -q numpy pandas scikit-learn joblib", "pass")) for c in p["cells"] if c["cell_type"]=="code"]'
pytest tests/test_notebooks_exist.py -v
```

Expected: valid JSON, no Python syntax failures, and all notebook tests pass. Do not execute training locally.

- [ ] **Step 7: Commit the Colab exporter**

```bash
git add notebooks/cy_scout_colab_training.ipynb tests/test_notebooks_exist.py
git commit -m "feat: export 3D landscape from Colab"
```

## Task 5: Bounded Foundry Local Explanation

**Files:**

- Modify: `src/cy_scout/foundry/client.py`
- Modify: `src/cy_scout/foundry/explainer.py`
- Modify: `src/cy_scout/models/predict.py`
- Modify: `src/cy_scout/schemas.py`
- Modify: `src/cy_scout/explain/deterministic.py`
- Modify: `tests/test_foundry_fallback.py`

**Interfaces:**

- Produces: `ExplanationOutcome(text: str, source: Literal["foundry_local", "deterministic"])`.
- Produces: `build_explanation_evidence(result: PredictionResult) -> dict[str, object]`.
- Adds: `PredictionResult.explanation_source`.

- [ ] **Step 1: Replace fallback-only tests with evidence and source tests**

Add tests that create a bundle-backed prediction with `include_explanation=False`, then assert:

```python
evidence = build_explanation_evidence(result)
assert set(evidence) == {
    "validation",
    "prediction",
    "uncertainty",
    "landscape",
    "nearest_examples",
    "warnings",
    "scientific_notice",
}
assert "reference_features_scaled" not in str(evidence)
assert "mathematical proof" in evidence["scientific_notice"]
```

Mock `FoundryLocalClient.chat` to return `"Yerel aciklama"` and assert the outcome source is `foundry_local`. Remove both Foundry environment variables and assert fallback source is `deterministic`. For an invalid matrix, monkeypatch `FoundryLocalClient.chat` to raise if called and assert prediction still returns deterministic text.

- [ ] **Step 2: Run Foundry tests and verify the new contract fails**

```bash
pytest tests/test_foundry_fallback.py -v
```

Expected: FAIL because evidence construction, outcome source, and invalid-input bypass do not exist.

- [ ] **Step 3: Implement bounded evidence and explanation outcome**

In `src/cy_scout/foundry/explainer.py`, define:

```python
@dataclass(frozen=True)
class ExplanationOutcome:
    text: str
    source: Literal["foundry_local", "deterministic"]
```

Implement `build_explanation_evidence` with the seven exact top-level keys from the test. Include compact `model_dump()` values for validation, Hodge predictions, landscape, and at most five nearest examples. Set `scientific_notice` to `"ML estimate and feature-space comparison; not mathematical proof."`.

Change `explain_with_foundry_or_fallback` to:

1. Build deterministic text first.
2. Return deterministic immediately when `result.valid` is false or Hodge predictions are absent.
3. Serialize only `build_explanation_evidence(result)` into the user message.
4. Use a Turkish conservative system prompt, temperature `0.1`, and return an `ExplanationOutcome`.
5. Catch `FoundryUnavailable` and return the deterministic outcome.

In `src/cy_scout/foundry/client.py`, add `max_tokens: int = 350` to `chat`, include it in the JSON payload, and convert `OSError`, URL errors, timeouts, decode errors, and malformed response shapes to `FoundryUnavailable`.

- [ ] **Step 4: Store explanation text and source in prediction results**

Add to `PredictionResult`:

```python
explanation_source: Literal["foundry_local", "deterministic"] | None = None
```

In every `PredictionResult` constructor, initialize `explanation_source=None`. When explanation is requested:

```python
outcome = explain_with_foundry_or_fallback(result)
result.explanation = outcome.text
result.explanation_source = outcome.source
```

Update the deterministic explanation to mention `landscape.familiarity` when present and repeat that the PCA location is a feature projection, not a physical or moduli-space statement.

- [ ] **Step 5: Run Foundry and full regression tests**

```bash
pytest tests/test_foundry_fallback.py tests/test_prediction_with_bundle.py tests/test_api.py -v
pytest -q
```

Expected: all tests pass without a running Foundry Local process.

- [ ] **Step 6: Commit explanation hardening**

```bash
git add src/cy_scout/foundry src/cy_scout/models/predict.py src/cy_scout/schemas.py src/cy_scout/explain/deterministic.py tests/test_foundry_fallback.py
git commit -m "feat: explain verified results with Foundry Local"
```

## Task 6: Plotly Landscape And Streamlit Explorer

**Files:**

- Create: `src/cy_scout/app/landscape_plot.py`
- Create: `tests/test_landscape_plot.py`
- Modify: `src/cy_scout/app/streamlit_app.py`
- Modify: `pyproject.toml`

**Interfaces:**

- Consumes: `reference_frame`, `PredictionResult`, and nearest CICY IDs.
- Produces: `build_landscape_figure(frame: pd.DataFrame, result: PredictionResult | None, color_by: str) -> go.Figure`.
- Produces: local Streamlit workflow that loads the bundle once and renders reference data before and after analysis.

- [ ] **Step 1: Add Plotly and write failing figure tests**

Add `"plotly"` to project runtime dependencies. Create `tests/test_landscape_plot.py`:

```python
from pathlib import Path

from cy_scout.app.landscape_plot import build_landscape_figure
from cy_scout.landscape.service import reference_frame
from cy_scout.models.bundle import load_model_bundle
from cy_scout.models.predict import predict
from tests.bundle_factory import write_test_bundle


def test_figure_contains_reference_query_and_neighbor_traces(tmp_path: Path):
    path = write_test_bundle(tmp_path / "bundle.joblib")
    bundle = load_model_bundle(path)
    result = predict([[3, 0, 1], [0, 3, 1]], model_path=path, include_explanation=False)

    figure = build_landscape_figure(reference_frame(bundle), result, "h11")

    names = [trace.name for trace in figure.data]
    assert names == ["Known CICYs", "Nearest neighbors", "Entered geometry", "Connections"]
    assert figure.layout.scene.xaxis.title.text == "PCA 1"
    assert figure.layout.height == 680


def test_euler_mode_uses_diverging_color_scale(tmp_path: Path):
    bundle = load_model_bundle(write_test_bundle(tmp_path / "bundle.joblib"))

    figure = build_landscape_figure(reference_frame(bundle), None, "euler")

    assert figure.data[0].marker.colorscale is not None
    assert figure.data[0].marker.cmid == 0
```

- [ ] **Step 2: Run the figure tests and verify the module is missing**

```bash
pytest tests/test_landscape_plot.py -v
```

Expected: import failure for `cy_scout.app.landscape_plot`.

- [ ] **Step 3: Implement the stable four-trace figure builder**

Create `src/cy_scout/app/landscape_plot.py`. Build a `go.Scatter3d` reference trace with size `3`, opacity `0.55`, `Turbo` for `h11`/`h21`, and `RdBu` centered at zero for Euler. Use custom hover data for ID, Hodge values, Euler, and shape.

When `result.landscape` exists, select neighbor rows by `result.nearest_examples` IDs and add these traces in exact order:

```python
go.Scatter3d(name="Nearest neighbors", mode="markers", marker={"size": 7, "color": "#f4c95d"})
go.Scatter3d(name="Entered geometry", mode="markers", marker={"size": 10, "color": "#e63946", "symbol": "diamond"})
go.Scatter3d(name="Connections", mode="lines", line={"width": 3, "color": "rgba(230,57,70,0.55)"})
```

Always set axis titles `PCA 1`, `PCA 2`, `PCA 3`, `height=680`, `margin=dict(l=0, r=0, t=40, b=0)`, `uirevision="cy-scout-landscape"`, and title `CICY Feature Landscape`.

- [ ] **Step 4: Replace the Streamlit skeleton with the local explorer**

Use `st.set_page_config(page_title="CY-Scout", layout="wide")`. Add an `@st.cache_resource(show_spinner=False)` bundle loader and an `@st.cache_data(show_spinner=False)` reference-frame cache keyed by the artifact path and modification time.

The visible flow must be:

1. Load `DEFAULT_BUNDLE_PATH`; if absent or incompatible, show the notebook and expected artifact path without crashing.
2. Render a left input column with matrix text, top-k slider, explanation toggle, color select (`h11`, `h21`, `euler`), and `Analyze` button.
3. Render the landscape in the wider right column even before analysis when the bundle exists.
4. On analysis, call `predict` with the same bundle path and retain the result in `st.session_state`.
5. Show deterministic validation first; show predictions only for valid model-backed results.
6. Display confidence and entropy separately from familiarity.
7. Show an exact-match notice or an outside-range warning based on `result.landscape.familiarity`.
8. Show nearest examples as a dataframe and the explanation with a `Foundry Local` or `Deterministic fallback` source caption.
9. Keep the projection disclaimer directly below the plot.

Do not add marketing copy, nested cards, Azure controls, upload widgets, or training controls.

- [ ] **Step 5: Run figure, package, and complete test suites**

```bash
pytest tests/test_landscape_plot.py tests/test_prediction_with_bundle.py -v
pytest -q
ruff check .
```

Expected: all tests pass and Ruff reports no errors.

- [ ] **Step 6: Commit the explorer**

```bash
git add src/cy_scout/app/landscape_plot.py src/cy_scout/app/streamlit_app.py pyproject.toml tests/test_landscape_plot.py
git commit -m "feat: add local 3D CICY explorer"
```

## Task 7: Documentation, Visual Verification, And Final Regression

**Files:**

- Modify: `README.md`
- Modify: `.env.example` only if the current variable names differ from the implemented client.

**Interfaces:**

- Documents the complete local user path from Colab export to Streamlit and Foundry Local.
- Produces final verification evidence without a real dataset or cloud account.

- [ ] **Step 1: Update README with the exact local workflow**

Document these steps and paths:

```text
1. Run notebooks/cy_scout_colab_training.ipynb in Colab.
2. Download cy_scout_model_bundle.joblib from Google Drive.
3. Place it at artifacts/models/cy_scout_model_bundle.joblib.
4. Optionally configure FOUNDRY_LOCAL_BASE_URL and FOUNDRY_LOCAL_MODEL.
5. Run streamlit run src/cy_scout/app/streamlit_app.py.
```

List the resulting UI behavior: deterministic validation, `h11`/`h21` ML estimates, Euler, CICY Feature Landscape, nearest known records, familiarity heuristic, and Foundry Local fallback. State explicitly that no Azure cloud deployment is used and the 3D projection is not moduli space or mathematical proof.

- [ ] **Step 2: Run static artifact and source checks**

```bash
python -m json.tool notebooks/cy_scout_colab_training.ipynb >/dev/null
python -m compileall -q src
git diff --check
rg -n "moduli space|physical space|mathematical proof|Azure" README.md src notebooks/cy_scout_colab_training.ipynb
```

Expected: JSON and compilation succeed; diff check is empty; every matched scientific/Azure phrase is a boundary or disclaimer, not an unsupported claim.

- [ ] **Step 3: Run the complete automated verification**

```bash
pytest -q
ruff check .
```

Expected: all tests pass and Ruff reports no errors.

- [ ] **Step 4: Create a temporary synthetic bundle for UI verification**

```bash
PYTHONPATH=src:. python -c 'from pathlib import Path; from tests.bundle_factory import write_test_bundle; write_test_bundle(Path("/tmp/cy_scout_model_bundle.joblib"))'
```

Expected: `/tmp/cy_scout_model_bundle.joblib` exists and contains only synthetic fixture data.

- [ ] **Step 5: Start Streamlit with the synthetic bundle**

```bash
CY_SCOUT_BUNDLE_PATH=/tmp/cy_scout_model_bundle.joblib streamlit run src/cy_scout/app/streamlit_app.py --server.headless true --server.port 8501
```

Expected: Streamlit reports `http://localhost:8501`. Keep the server running for browser verification.

- [ ] **Step 6: Verify desktop and mobile behavior in the browser**

At `1440x1000`, verify the canvas is nonblank, the 7,868-production label is not falsely shown for the 12-row synthetic artifact, the 3D plot is dominant and rotatable, analysis adds query/neighbor markers without shifting the layout, and explanatory text does not overlap controls.

At `390x844`, verify matrix input, Analyze button, plot, predictions, neighbor table, and explanation remain reachable in a coherent order with no horizontal text clipping. Inspect browser console output and fix any runtime error before continuing.

- [ ] **Step 7: Stop the server and rerun the final checks**

Stop the foreground Streamlit process, then run:

```bash
pytest -q
ruff check .
git diff --check
git status --short
```

Expected: tests and lint pass, diff check is empty, and status contains only intended project changes.

- [ ] **Step 8: Commit documentation and final integration**

```bash
git add README.md .env.example
git commit -m "docs: document local landscape workflow"
```

If `.env.example` did not need a change, omit it from `git add`.

## Self-Review Results

- Spec coverage: every design section maps to a task; Azure cloud remains explicitly excluded.
- Placeholder scan: no deferred implementation markers are present.
- Type consistency: `ModelBundle`, `LandscapeAnalysis`, `LandscapePosition`, `PredictionResult`, and `ExplanationOutcome` names and fields match across producer and consumer tasks.
- Test isolation: all local tests use `tests/fixtures/sample_cicy.csv`; no task downloads or trains on the real dataset.
- Scientific boundary: classifier prediction, full-space similarity, PCA visualization, and LLM explanation stay distinct in code, UI, and documentation.
