# User Matrix Landscape Placement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Place a successfully analyzed matrix in the full 7,868-record CICY feature landscape on the Streamlit prediction page by projecting the existing single-pass V4 embedding through the artifact's exported PCA state.

**Architecture:** Extend the validated landscape bundle with PCA mean/components, add a pure NumPy projection service, and attach an optional private landscape context to `PredictionResult` without changing serialized API/CLI output. Extend the shared Plotly builder with a query halo, coral marker, and bounded camera focus, then render the cached catalog automatically below Top-K on successful Streamlit analyses.

**Tech Stack:** Python 3.11+, NumPy, Pydantic v2 private attributes, Streamlit, Plotly, pytest, Ruff, optional PyTorch V4 inference runtime.

## Global Constraints

- Run the V4 three-checkpoint ensemble exactly once per `Analyze` action.
- Project `InferenceOutput.scaled_embedding`, never the unscaled embedding.
- Use `coordinate = (scaled_embedding - pca_mean) @ pca_components.T` with the PCA state from the same resolved V4 ZIP used for inference.
- Keep all 7,868 known CICY records in the query scene.
- Never serialize or display either 192-dimensional embedding.
- Keep CLI, FastAPI, Foundry payloads, the dedicated catalog explorer, and default `predict()` behavior compatible.
- Preserve successful h11, h21, Euler, confidence, and Top-K results if placement fails.
- Add no nearest-neighbor lines, familiarity/OOD labels, Hodge-pair fallback, Foundry changes, retraining, or new dependency.
- Label the query `User matrix`; never assign it a CICY ID or call it a catalog record.
- Follow TDD for every behavior change.

## File Structure

- `tests/v4_landscape_factory.py`: generate valid and intentionally invalid PCA arrays in synthetic V4 landscape ZIPs.
- `src/cy_scout/landscape/v4_bundle.py`: validate, freeze, and expose exported PCA components and mean.
- `src/cy_scout/landscape/projection.py`: own pure query-embedding validation and PCA projection.
- `src/cy_scout/landscape/__init__.py`: export the projection API.
- `src/cy_scout/schemas.py`: expose finite `LandscapePosition` values as private, serialization-invisible prediction context.
- `src/cy_scout/models/predict.py`: optionally compose the single inference output with landscape projection.
- `src/cy_scout/app/landscape_plot.py`: own query view-model, marker traces, camera focus, and transition.
- `src/cy_scout/app/streamlit_app.py`: request placement, cache the catalog frame, and render the same-page map.
- `src/cy_scout/app/assets/cy_scout.css`: give the prediction-page Plotly region a stable responsive height.
- `tests/test_v4_landscape_bundle.py`: cover PCA artifact validation.
- `tests/test_landscape_projection.py`: cover exact projection math and query validation.
- `tests/test_v4_prediction.py`: cover single inference, private context, failure isolation, and default compatibility.
- `tests/test_landscape_plot.py`: cover query traces and camera behavior.
- `tests/test_streamlit_app.py`: cover same-page wiring and unchanged slider/prediction contract.

---

### Task 1: Validate And Expose Exported PCA State

**Files:**
- Modify: `tests/v4_landscape_factory.py:65-123`
- Modify: `tests/test_v4_landscape_bundle.py:17-54`
- Modify: `src/cy_scout/landscape/v4_bundle.py:20-195`

**Interfaces:**
- Consumes: `pca_components` and `pca_mean` arrays from `landscape.npz`.
- Produces: `V4LandscapeBundle.pca_components: np.ndarray` with shape `(3, 192)` and `V4LandscapeBundle.pca_mean: np.ndarray` with shape `(192,)`.
- Guarantees: both arrays are numeric, finite, copied, and read-only.

- [ ] **Step 1: Extend the synthetic ZIP factory with valid PCA state and mutations**

In `tests/v4_landscape_factory.py`, create identity-like PCA state after `variance`:

```python
pca_components = np.zeros((3, 192), dtype=np.float32)
pca_components[:, :3] = np.eye(3, dtype=np.float32)
pca_mean = np.zeros(192, dtype=np.float32)
```

Extend the mutation chain with:

```python
elif mutation == "wrong_pca_components_shape":
    pca_components = pca_components[:, :-1]
elif mutation == "wrong_pca_mean_shape":
    pca_mean = pca_mean[:-1]
elif mutation == "non_finite_pca":
    pca_components[0, 0] = np.nan
elif mutation == "object_pca":
    pca_components = pca_components.astype(object)
```

Replace the direct `np.savez_compressed()` arguments with an explicit mapping so a required member can be omitted:

```python
landscape_arrays = {
    "reference_embeddings": embeddings,
    "reference_coordinates_3d": coordinates,
    "reference_group_ids": group_ids,
    "pca_components": pca_components,
    "pca_mean": pca_mean,
    "pca_explained_variance_ratio": variance,
}
if mutation == "missing_pca_components":
    landscape_arrays.pop("pca_components")
elif mutation == "missing_pca_mean":
    landscape_arrays.pop("pca_mean")

landscape_buffer = io.BytesIO()
np.savez_compressed(landscape_buffer, **landscape_arrays)
```

- [ ] **Step 2: Write failing landscape-loader tests**

Extend `test_loads_valid_v4_landscape_bundle()`:

```python
assert bundle.pca_components.shape == (3, 192)
assert bundle.pca_mean.shape == (192,)
np.testing.assert_allclose(bundle.pca_components[:, :3], np.eye(3))
np.testing.assert_allclose(bundle.pca_mean, np.zeros(192))
assert bundle.pca_components.flags.writeable is False
assert bundle.pca_mean.flags.writeable is False
```

Add these cases to the existing incompatibility parameterization:

```python
("missing_pca_components", "missing required array"),
("missing_pca_mean", "missing required array"),
("wrong_pca_components_shape", "pca_components"),
("wrong_pca_mean_shape", "pca_mean"),
("non_finite_pca", "finite"),
("object_pca", "pickle"),
```

- [ ] **Step 3: Run the focused loader tests to prove RED**

Run:

```bash
.venv/bin/pytest -q tests/test_v4_landscape_bundle.py
```

Expected: failures because `V4LandscapeBundle` does not expose PCA mean/components and the loader does not require or validate them.

- [ ] **Step 4: Extend the loader contract and validation**

Add both names to `REQUIRED_ARRAYS` in `src/cy_scout/landscape/v4_bundle.py`:

```python
"pca_components",
"pca_mean",
```

Extend `V4LandscapeBundle`:

```python
pca_components: np.ndarray
pca_mean: np.ndarray
```

Populate the fields in `load_v4_landscape_bundle()`:

```python
pca_components=arrays["pca_components"],
pca_mean=arrays["pca_mean"],
```

Inside `_load_landscape_arrays()`, bind and validate the arrays before the generic numeric/finite loop:

```python
pca_components = arrays["pca_components"]
pca_mean = arrays["pca_mean"]

if pca_components.shape != (3, 192):
    raise V4LandscapeCompatibilityError(
        "pca_components must have shape (3, 192); "
        f"got {pca_components.shape}"
    )
if pca_mean.shape != (192,):
    raise V4LandscapeCompatibilityError(
        f"pca_mean must have shape (192,); got {pca_mean.shape}"
    )
```

Keep the existing `allow_pickle=False`, numeric-dtype, finite-value, and read-only loops unchanged so they also apply to the new arrays.

- [ ] **Step 5: Verify the loader and commit**

Run:

```bash
.venv/bin/pytest -q tests/test_v4_landscape_bundle.py tests/test_landscape_catalog.py
.venv/bin/ruff check src/cy_scout/landscape/v4_bundle.py tests/v4_landscape_factory.py tests/test_v4_landscape_bundle.py
```

Expected: all focused tests pass and Ruff reports `All checks passed!`.

Commit:

```bash
git add src/cy_scout/landscape/v4_bundle.py tests/v4_landscape_factory.py tests/test_v4_landscape_bundle.py
git commit -m "feat: load V4 landscape PCA state"
```

---

### Task 2: Add The Pure Scaled-Embedding Projection Service

**Files:**
- Create: `src/cy_scout/landscape/projection.py`
- Create: `tests/test_landscape_projection.py`
- Modify: `src/cy_scout/landscape/__init__.py:1-25`

**Interfaces:**
- Consumes: `project_scaled_embedding(scaled_embedding, pca_components, pca_mean)` array-like values.
- Produces: `tuple[float, float, float]` in PCA coordinate order.
- Raises: `LandscapeProjectionError` for wrong shapes, nonnumeric values, or non-finite inputs/results.

- [ ] **Step 1: Write failing projection tests without importing a missing symbol directly**

Create `tests/test_landscape_projection.py`:

```python
from __future__ import annotations

import importlib

import numpy as np
import pytest


def _projection_api():
    module = importlib.import_module("cy_scout.landscape.projection")
    assert hasattr(module, "LandscapeProjectionError")
    assert hasattr(module, "project_scaled_embedding")
    return module.LandscapeProjectionError, module.project_scaled_embedding


def test_projects_scaled_embedding_with_exported_pca_formula():
    _, project_scaled_embedding = _projection_api()
    embedding = np.zeros(192)
    embedding[:4] = [3.0, 5.0, 7.0, 11.0]
    mean = np.zeros(192)
    mean[:4] = [1.0, 2.0, 3.0, 4.0]
    components = np.zeros((3, 192))
    components[0, 0] = 1.0
    components[1, 1] = 0.5
    components[2, 2] = 0.25

    coordinate = project_scaled_embedding(embedding, components, mean)

    assert coordinate == pytest.approx((2.0, 1.5, 1.0))
    assert all(isinstance(value, float) for value in coordinate)


@pytest.mark.parametrize(
    ("embedding", "components", "mean", "message"),
    [
        (np.zeros(191), np.zeros((3, 192)), np.zeros(192), "scaled_embedding"),
        (np.zeros(192), np.zeros((2, 192)), np.zeros(192), "pca_components"),
        (np.zeros(192), np.zeros((3, 192)), np.zeros(191), "pca_mean"),
        (
            np.concatenate((np.asarray([np.nan]), np.zeros(191))),
            np.zeros((3, 192)),
            np.zeros(192),
            "finite",
        ),
    ],
)
def test_rejects_invalid_projection_inputs(embedding, components, mean, message):
    error_type, project_scaled_embedding = _projection_api()

    with pytest.raises(error_type, match=message):
        project_scaled_embedding(embedding, components, mean)


def test_rejects_non_finite_projection_result():
    error_type, project_scaled_embedding = _projection_api()
    embedding = np.zeros(192)
    embedding[0] = 1e308
    components = np.zeros((3, 192))
    components[0, 0] = 1e308

    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(error_type, match="projection result"):
            project_scaled_embedding(
                embedding,
                components,
                np.zeros(192),
            )
```

- [ ] **Step 2: Run the projection tests to prove RED**

Run:

```bash
.venv/bin/pytest -q tests/test_landscape_projection.py
```

Expected: failures because `cy_scout.landscape.projection` does not exist.

- [ ] **Step 3: Implement exact validation and projection**

Create `src/cy_scout/landscape/projection.py`:

```python
from __future__ import annotations

import numpy as np


class LandscapeProjectionError(ValueError):
    """Raised when a query embedding cannot be projected safely."""


def project_scaled_embedding(
    scaled_embedding,
    pca_components,
    pca_mean,
) -> tuple[float, float, float]:
    """Project one scaled embedding with exported non-whitened PCA state."""
    embedding = _finite_array(scaled_embedding, "scaled_embedding")
    components = _finite_array(pca_components, "pca_components")
    mean = _finite_array(pca_mean, "pca_mean")

    if embedding.shape != (192,):
        raise LandscapeProjectionError(
            f"scaled_embedding must have shape (192,); got {embedding.shape}"
        )
    if components.shape != (3, 192):
        raise LandscapeProjectionError(
            f"pca_components must have shape (3, 192); got {components.shape}"
        )
    if mean.shape != (192,):
        raise LandscapeProjectionError(
            f"pca_mean must have shape (192,); got {mean.shape}"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        coordinate = (embedding - mean) @ components.T
    if coordinate.shape != (3,) or not np.isfinite(coordinate).all():
        raise LandscapeProjectionError("projection result must contain three finite values")
    return tuple(float(value) for value in coordinate)


def _finite_array(value, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise LandscapeProjectionError(f"{name} must be numeric") from exc
    if not np.isfinite(array).all():
        raise LandscapeProjectionError(f"{name} must contain only finite values")
    return array
```

Export both names from `src/cy_scout/landscape/__init__.py`:

```python
from cy_scout.landscape.projection import (
    LandscapeProjectionError,
    project_scaled_embedding,
)
```

Add them to `__all__`.

- [ ] **Step 4: Verify the projection service and commit**

Run:

```bash
.venv/bin/pytest -q tests/test_landscape_projection.py tests/test_v4_landscape_bundle.py
.venv/bin/ruff check src/cy_scout/landscape/projection.py src/cy_scout/landscape/__init__.py tests/test_landscape_projection.py
```

Expected: all focused tests pass and Ruff reports `All checks passed!`.

Commit:

```bash
git add src/cy_scout/landscape/projection.py src/cy_scout/landscape/__init__.py tests/test_landscape_projection.py
git commit -m "feat: project V4 embeddings into landscape coordinates"
```

---

### Task 3: Attach Optional Private Landscape Context During Prediction

**Files:**
- Modify: `src/cy_scout/schemas.py:1-49`
- Modify: `src/cy_scout/models/predict.py:1-169`
- Modify: `tests/test_v4_prediction.py:1-157`
- Modify: `tests/test_api.py:17-36`

**Interfaces:**
- Consumes: `predict(..., include_landscape_position: bool = False)` and the Task 1/2 landscape APIs.
- Produces: read-only `PredictionResult.landscape_position: LandscapePosition | None` and `PredictionResult.landscape_warning: str | None` properties stored in Pydantic private attributes.
- Preserves: `PredictionResult.model_dump()`, FastAPI/OpenAPI fields, CLI JSON, Foundry evidence, and default prediction execution.

- [ ] **Step 1: Write failing private-context and single-inference tests**

In `tests/test_v4_prediction.py`, import `replace`, `numpy as np`, and the
`cy_scout.schemas` module without importing the not-yet-created class directly:

```python
from dataclasses import replace

import numpy as np
from cy_scout import schemas
from cy_scout.landscape import V4LandscapeCompatibilityError
```

Add:

```python
def test_default_prediction_does_not_load_landscape_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "v4.zip"
    path.write_bytes(b"synthetic")
    output = _fake_output()
    monkeypatch.setattr(
        "cy_scout.models.v4_inference.load_v4_inference_engine",
        lambda received: SimpleNamespace(infer=lambda matrix, top_k: output),
    )
    monkeypatch.setattr(
        "cy_scout.models.predict.load_v4_landscape_bundle",
        lambda *_: pytest.fail("default predict must not load landscape data"),
        raising=False,
    )

    result = predict(
        [[5]], model_path=path, index_path=None, include_explanation=False
    )

    assert result.landscape_position is None
    assert result.landscape_warning is None


def test_requested_landscape_position_reuses_one_scaled_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert hasattr(schemas, "LandscapePosition")
    path = tmp_path / "v4.zip"
    path.write_bytes(b"synthetic")
    output = replace(
        _fake_output(),
        embedding=np.full(192, -99.0, dtype=np.float32),
        scaled_embedding=np.arange(192, dtype=np.float32) / 10.0,
    )
    calls = {"infer": 0}

    def infer(matrix, top_k):
        calls["infer"] += 1
        return output

    pca_components = np.zeros((3, 192), dtype=np.float32)
    pca_components[:, :3] = np.eye(3, dtype=np.float32)
    monkeypatch.setattr(
        "cy_scout.models.v4_inference.load_v4_inference_engine",
        lambda received: SimpleNamespace(infer=infer),
    )
    monkeypatch.setattr(
        "cy_scout.models.predict.load_v4_landscape_bundle",
        lambda received: SimpleNamespace(
            pca_components=pca_components,
            pca_mean=np.zeros(192, dtype=np.float32),
        ),
        raising=False,
    )

    result = predict(
        [[5]],
        model_path=path,
        index_path=None,
        include_explanation=False,
        include_landscape_position=True,
    )

    assert calls["infer"] == 1
    assert result.landscape_position is not None
    assert result.landscape_position.x == pytest.approx(float(output.scaled_embedding[0]))
    assert result.landscape_position.y == pytest.approx(float(output.scaled_embedding[1]))
    assert result.landscape_position.z == pytest.approx(float(output.scaled_embedding[2]))
    assert "landscape_position" not in result.model_dump()
    assert "landscape_warning" not in result.model_dump()


def test_landscape_failure_preserves_successful_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "v4.zip"
    path.write_bytes(b"synthetic")
    output = _fake_output()
    monkeypatch.setattr(
        "cy_scout.models.v4_inference.load_v4_inference_engine",
        lambda received: SimpleNamespace(infer=lambda matrix, top_k: output),
    )
    monkeypatch.setattr(
        "cy_scout.models.predict.load_v4_landscape_bundle",
        lambda received: (_ for _ in ()).throw(
            V4LandscapeCompatibilityError("broken landscape")
        ),
        raising=False,
    )

    result = predict(
        [[5]],
        model_path=path,
        index_path=None,
        include_explanation=False,
        include_landscape_position=True,
    )

    assert result.h11 is not None and result.h11.prediction == output.h11.prediction
    assert result.h21 is not None and result.h21.prediction == output.h21.prediction
    assert result.h11.confidence == output.h11.confidence
    assert result.h21.confidence == output.h21.confidence
    assert [
        (candidate.value, candidate.probability) for candidate in result.h11.top_k
    ] == list(output.h11.top_k)
    assert [
        (candidate.value, candidate.probability) for candidate in result.h21.top_k
    ] == list(output.h21.top_k)
    assert result.euler == output.euler
    assert result.landscape_position is None
    assert "broken landscape" in result.landscape_warning
```

Extend `tests/test_api.py` after reading `body`:

```python
assert "landscape_position" not in body
assert "landscape_warning" not in body
```

Also add an OpenAPI compatibility test:

```python
def test_prediction_schema_does_not_expose_private_landscape_context():
    client = TestClient(app)

    properties = client.get("/openapi.json").json()["components"]["schemas"][
        "PredictionResult"
    ]["properties"]

    assert "landscape_position" not in properties
    assert "landscape_warning" not in properties
```

- [ ] **Step 2: Run prediction and API tests to prove RED**

Run:

```bash
.venv/bin/pytest -q tests/test_v4_prediction.py tests/test_api.py
```

Expected: failures because `PredictionResult` has no landscape accessors, `predict()` has no placement flag, and the prediction module does not load/project landscape state.

- [ ] **Step 3: Add finite private landscape context to the schema**

Modify `src/cy_scout/schemas.py` imports and add the value object:

```python
from dataclasses import dataclass
from math import isfinite

from pydantic import BaseModel, Field, PrivateAttr


@dataclass(frozen=True)
class LandscapePosition:
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        coordinates = tuple(float(value) for value in (self.x, self.y, self.z))
        if not all(isfinite(value) for value in coordinates):
            raise ValueError("landscape position must contain only finite values")
        object.__setattr__(self, "x", coordinates[0])
        object.__setattr__(self, "y", coordinates[1])
        object.__setattr__(self, "z", coordinates[2])
```

Extend `PredictionResult` without adding Pydantic fields:

```python
_landscape_position: LandscapePosition | None = PrivateAttr(default=None)
_landscape_warning: str | None = PrivateAttr(default=None)

@property
def landscape_position(self) -> LandscapePosition | None:
    return self._landscape_position

@property
def landscape_warning(self) -> str | None:
    return self._landscape_warning

def _set_landscape_context(
    self,
    position: LandscapePosition | None,
    warning: str | None = None,
) -> None:
    self._landscape_position = position
    self._landscape_warning = warning
```

- [ ] **Step 4: Compose projection in `predict()` without a second inference**

Add the landscape imports to `src/cy_scout/models/predict.py`:

```python
from cy_scout.landscape import (
    LandscapeProjectionError,
    V4LandscapeCompatibilityError,
    load_v4_landscape_bundle,
    project_scaled_embedding,
)
```

Add `InferenceOutput` to the module's existing
`from cy_scout.models.inference import (...)` block, and add `LandscapePosition` to
the existing `from cy_scout.schemas import ...` line. This keeps Ruff's import
ordering clean without duplicating imports from the same modules.

Add the final optional argument to `predict()`:

```python
include_landscape_position: bool = False,
```

Before backend selection, initialize:

```python
inference: InferenceOutput | None = None
```

Keep the existing single V4 `infer()` call and do not add another. After building the successful `PredictionResult`, attach context only when requested:

```python
if include_landscape_position:
    if inference is None:
        result._set_landscape_context(
            None,
            "3B landscape placement requires the V4 ensemble artifact.",
        )
    else:
        position, warning = _project_landscape_position(
            resolved_model_path,
            inference,
        )
        result._set_landscape_context(position, warning)
```

Add the helper after `_hodge_prediction()`:

```python
def _project_landscape_position(
    model_path: Path,
    inference: InferenceOutput,
) -> tuple[LandscapePosition | None, str | None]:
    try:
        bundle = load_v4_landscape_bundle(model_path)
        coordinate = project_scaled_embedding(
            inference.scaled_embedding,
            bundle.pca_components,
            bundle.pca_mean,
        )
        return LandscapePosition(*coordinate), None
    except (
        FileNotFoundError,
        V4LandscapeCompatibilityError,
        LandscapeProjectionError,
    ) as exc:
        return None, f"3B landscape position is unavailable: {exc}"
```

Do not append placement errors to `result.warnings`; they remain map-specific private context.

- [ ] **Step 5: Verify prediction compatibility and commit**

Run:

```bash
.venv/bin/pytest -q tests/test_v4_prediction.py tests/test_api.py tests/test_prediction_missing_model.py tests/test_foundry_fallback.py
.venv/bin/ruff check src/cy_scout/schemas.py src/cy_scout/models/predict.py tests/test_v4_prediction.py tests/test_api.py
```

Expected: all focused tests pass, the API body has no landscape keys, and Ruff reports `All checks passed!`.

Commit:

```bash
git add src/cy_scout/schemas.py src/cy_scout/models/predict.py tests/test_v4_prediction.py tests/test_api.py
git commit -m "feat: attach optional landscape position to predictions"
```

---

### Task 4: Add Query Marker And Camera Focus To The Shared Plot

**Files:**
- Modify: `src/cy_scout/app/landscape_plot.py:1-244`
- Modify: `tests/test_landscape_plot.py:1-146`

**Interfaces:**
- Consumes: `LandscapeQueryPoint(position: LandscapePosition, h11: int, h21: int, euler: int)` and the existing catalog frame.
- Produces: `build_landscape_figure(..., query_point: LandscapeQueryPoint | None = None)` with unchanged stage-1 behavior when the query is absent.
- Guarantees: the catalog trace remains complete; query halo and marker are last; camera center values are finite and clamped to `[-0.35, 0.35]`.

- [ ] **Step 1: Write failing query-trace and camera tests**

Add `numpy as np` and `from cy_scout import schemas` to `tests/test_landscape_plot.py`. Add a helper that fails by assertion, not collection error:

```python
def _query_point(position=(0.5, 1.0, 1.5)):
    module = importlib.import_module("cy_scout.app.landscape_plot")
    assert hasattr(module, "LandscapeQueryPoint")
    assert hasattr(schemas, "LandscapePosition")
    return module.LandscapeQueryPoint(
        position=schemas.LandscapePosition(*position),
        h11=10,
        h21=20,
        euler=-20,
    )
```

Add:

```python
def test_adds_distinct_user_query_above_complete_catalog(catalog_frame: pd.DataFrame):
    figure = _build_landscape_figure()(catalog_frame, query_point=_query_point())

    assert len(figure.data[0].x) == len(catalog_frame)
    halo, query = figure.data[-2:]
    assert halo.uid == "user-matrix-halo"
    assert halo.hoverinfo == "skip"
    assert query.uid == "user-matrix-query"
    assert query.name == "User matrix"
    assert query.marker.symbol == "x"
    assert query.marker.color == "#F06A73"
    assert list(query.x) == [0.5]
    assert list(query.y) == [1.0]
    assert list(query.z) == [1.5]
    assert "User matrix" in query.hovertemplate
    assert "h11: 10" in query.hovertemplate
    assert "h21: 20" in query.hovertemplate
    assert "Euler: -20" in query.hovertemplate
    assert "CICY ID" not in query.hovertemplate


def test_query_camera_is_bounded_finite_and_uses_smooth_transition(
    catalog_frame: pd.DataFrame,
):
    query_point = _query_point((1e9, -1e9, 1e9))

    figure = _build_landscape_figure()(catalog_frame, query_point=query_point)

    center = figure.layout.scene.camera.center
    values = np.asarray([center.x, center.y, center.z], dtype=float)
    assert np.isfinite(values).all()
    assert (np.abs(values) <= 0.35).all()
    assert figure.layout.scene.camera.eye.x == pytest.approx(1.18)
    assert figure.layout.transition.duration == 600
    assert figure.layout.transition.easing == "cubic-in-out"
    assert "query" in figure.layout.uirevision
```

- [ ] **Step 2: Run plot tests to prove RED**

Run:

```bash
.venv/bin/pytest -q tests/test_landscape_plot.py
```

Expected: failures because `LandscapeQueryPoint` and the `query_point` argument do not exist.

- [ ] **Step 3: Add the query view-model and traces**

In `src/cy_scout/app/landscape_plot.py`, import `dataclass` and `LandscapePosition`, then define:

```python
@dataclass(frozen=True)
class LandscapeQueryPoint:
    position: LandscapePosition
    h11: int
    h21: int
    euler: int
```

Add to `build_landscape_figure()`:

```python
query_point: LandscapeQueryPoint | None = None,
```

After selected-record traces and before `update_layout()`, add:

```python
if query_point is not None:
    coordinate = query_point.position
    figure.add_trace(
        go.Scatter3d(
            x=[coordinate.x],
            y=[coordinate.y],
            z=[coordinate.z],
            mode="markers",
            name="User matrix halo",
            uid="user-matrix-halo",
            showlegend=False,
            marker={
                "size": 26,
                "color": "#F06A73",
                "symbol": "circle",
                "opacity": 0.20,
                "line": {"color": "#F06A73", "width": 1},
            },
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[coordinate.x],
            y=[coordinate.y],
            z=[coordinate.z],
            mode="markers",
            name="User matrix",
            uid="user-matrix-query",
            marker={
                "size": 13,
                "color": "#F06A73",
                "symbol": "x",
                "opacity": 1,
                "line": {"color": "#E7EEF5", "width": 2},
            },
            hovertemplate=(
                "<b>User matrix</b><br>"
                f"h11: {query_point.h11}<br>"
                f"h21: {query_point.h21}<br>"
                f"Euler: {query_point.euler}"
                "<extra></extra>"
            ),
        )
    )
```

- [ ] **Step 4: Add bounded camera calculation and query revision**

Before `update_layout()`, calculate:

```python
camera = None
scene_revision = SCENE_REVISION
transition_duration = 240
if query_point is not None:
    camera = _query_camera(frame, query_point.position)
    scene_revision = (
        f"{SCENE_REVISION}-query-"
        f"{query_point.position.x:.6g}-"
        f"{query_point.position.y:.6g}-"
        f"{query_point.position.z:.6g}"
    )
    transition_duration = 600
```

Build the existing scene mapping before `update_layout()` and only add a camera when
the query is present, preserving the query-free layout exactly:

```python
scene = {
    "dragmode": "orbit",
    "aspectmode": "data",
    "xaxis": _axis_layout("PCA 1"),
    "yaxis": _axis_layout("PCA 2"),
    "zaxis": _axis_layout("PCA 3"),
    "bgcolor": PLOT_BACKGROUND,
}
if camera is not None:
    scene["camera"] = camera

# In figure.update_layout(...):
uirevision=scene_revision,
transition={"duration": transition_duration, "easing": "cubic-in-out"},
scene=scene,
```

Add the helper before `_axis_layout()`:

```python
def _query_camera(
    frame: pd.DataFrame,
    position: LandscapePosition,
) -> dict[str, dict[str, float]]:
    coordinates = frame[["x", "y", "z"]].to_numpy(dtype=float)
    minimum = coordinates.min(axis=0)
    maximum = coordinates.max(axis=0)
    midpoint = (minimum + maximum) / 2.0
    span = maximum - minimum
    safe_span = np.where(span > 0.0, span, 1.0)
    query = np.asarray([position.x, position.y, position.z], dtype=float)
    normalized = np.clip((query - midpoint) / safe_span, -0.35, 0.35)
    return {
        "center": {
            "x": float(normalized[0]),
            "y": float(normalized[1]),
            "z": float(normalized[2]),
        },
        "eye": {"x": 1.18, "y": 1.18, "z": 0.92},
    }
```

Do not alter existing highlight or selected-record trace order when `query_point` is absent.

- [ ] **Step 5: Verify plot behavior and commit**

Run:

```bash
.venv/bin/pytest -q tests/test_landscape_plot.py tests/test_landscape_page.py
.venv/bin/ruff check src/cy_scout/app/landscape_plot.py tests/test_landscape_plot.py
```

Expected: all plot/page tests pass and Ruff reports `All checks passed!`.

Commit:

```bash
git add src/cy_scout/app/landscape_plot.py tests/test_landscape_plot.py
git commit -m "feat: highlight user matrices in the 3D landscape"
```

---

### Task 5: Render The Query Landscape Automatically In Streamlit

**Files:**
- Modify: `src/cy_scout/app/streamlit_app.py:1-147`
- Modify: `src/cy_scout/app/assets/cy_scout.css:546-704`
- Modify: `tests/test_streamlit_app.py:6-27`
- Modify: `tests/test_ui.py:1-80`

**Interfaces:**
- Consumes: `predict(..., include_landscape_position=True)`, `LandscapeQueryPoint`, `load_v4_landscape_bundle()`, and `build_catalog_frame()`.
- Produces: cached same-page `cy-query-landscape` and `cy-query-landscape-plot` sections below Top-K.
- Preserves: validation, prediction metrics, Top-K, optional nearest examples, explanation, warning behavior, and the separate CICY Landscape page.

- [ ] **Step 1: Write the failing Streamlit wiring test**

Extend `test_prediction_page_uses_visual_system_and_preserves_analysis_contract()`:

```python
assert "include_landscape_position=True" in source
assert "result.landscape_position" in source
assert "result.landscape_warning" in source
assert "LandscapeQueryPoint" in source
assert "build_landscape_figure" in source
assert "build_catalog_frame" in source
assert "load_v4_landscape_bundle" in source
assert '@st.cache_resource(show_spinner="3B CICY kataloğu hazırlanıyor…")' in source
assert 'key="cy-query-landscape"' in source
assert 'key="cy-query-landscape-plot"' in source
assert 'result_header_html("3D Landscape Position", "03")' in source
assert 'color_by="h11"' in source
```

Extend the stylesheet test in `tests/test_ui.py` with:

```python
assert ".st-key-cy-query-landscape" in css
```

- [ ] **Step 2: Run focused Streamlit/UI tests to prove RED**

Run:

```bash
.venv/bin/pytest -q tests/test_streamlit_app.py tests/test_ui.py
```

Expected: failures because the prediction page does not request, cache, or render landscape placement and the scoped CSS selector is absent.

- [ ] **Step 3: Add cached catalog loading to the prediction page**

Add imports to `src/cy_scout/app/streamlit_app.py`:

```python
from pathlib import Path

import pandas as pd

from cy_scout.app.landscape_plot import LandscapeQueryPoint, build_landscape_figure
from cy_scout.config import DEFAULT_MODEL_PATH
from cy_scout.landscape import (
    build_catalog_frame,
    load_v4_landscape_bundle,
)
```

Define the cached loader before page setup:

```python
@st.cache_resource(show_spinner="3B CICY kataloğu hazırlanıyor…")
def _load_prediction_catalog(path: str, mtime_ns: int, size: int) -> pd.DataFrame:
    del mtime_ns, size
    return build_catalog_frame(load_v4_landscape_bundle(path))
```

Update the existing prediction call with exactly one new argument:

```python
include_landscape_position=True,
```

- [ ] **Step 4: Render the map or map-specific warning below Top-K**

Immediately after the `cy-top-k-results` container, add:

```python
if result.landscape_position is not None:
    with st.container(key="cy-query-landscape"):
        st.html(result_header_html("3D Landscape Position", "03"))
        st.caption(
            "Model embeddinginin 3B PCA projeksiyonu; fiziksel uzay, modül uzayı "
            "veya matematiksel kanıt değildir."
        )
        try:
            landscape_path = Path(DEFAULT_MODEL_PATH).expanduser()
            landscape_stat = landscape_path.stat()
            catalog_frame = _load_prediction_catalog(
                str(landscape_path.resolve()),
                landscape_stat.st_mtime_ns,
                landscape_stat.st_size,
            )
            query_point = LandscapeQueryPoint(
                position=result.landscape_position,
                h11=result.h11.prediction,
                h21=result.h21.prediction,
                euler=result.euler,
            )
            figure = build_landscape_figure(
                catalog_frame,
                color_by="h11",
                query_point=query_point,
            )
            st.plotly_chart(
                figure,
                key="cy-query-landscape-plot",
                width="stretch",
                height=720,
                config={"displaylogo": False, "scrollZoom": True},
            )
        except Exception as exc:
            st.warning(f"3B landscape could not be rendered: {exc}")
elif result.landscape_warning:
    with st.container(key="cy-query-landscape"):
        st.html(result_header_html("3D Landscape Position", "03"))
        st.warning(result.landscape_warning)
```

Change the later fixed section indices from `03`/`04` to `04`/`05` for nearest examples and explanation. Do not change whether those sections render.

- [ ] **Step 5: Add responsive plot-region styling**

Add to `src/cy_scout/app/assets/cy_scout.css` near the existing landscape plot selectors:

```css
.st-key-cy-query-landscape [data-testid="stPlotlyChart"] {
  min-height: 720px;
}
```

Inside `@media (max-width: 520px)`, add:

```css
.st-key-cy-query-landscape [data-testid="stPlotlyChart"] {
  min-height: 520px;
}
```

The existing global reduced-motion rule remains unchanged.

- [ ] **Step 6: Run focused and complete automated verification**

Run:

```bash
.venv/bin/pytest -q tests/test_streamlit_app.py tests/test_ui.py tests/test_landscape_plot.py tests/test_v4_prediction.py
.venv/bin/ruff check src/cy_scout/app/streamlit_app.py src/cy_scout/app/landscape_plot.py src/cy_scout/app/ui.py tests/test_streamlit_app.py tests/test_ui.py tests/test_landscape_plot.py
.venv/bin/pytest -q
```

Expected: all focused tests and the complete base-environment suite pass; PyTorch-specific tests may remain skipped in the base environment; Ruff reports `All checks passed!`.

- [ ] **Step 7: Perform the real V4 visual smoke test**

Start the model-enabled app from the repository root:

```bash
PYTHONPATH=src .venv-inference/bin/streamlit run src/cy_scout/app/streamlit_app.py --server.headless true --server.port 8501
```

Analyze `[[5]]` with Top K `3`. Verify in the running page:

- headline prediction remains h11=1, h21=101, Euler=-200;
- one `Analyze` action produces one inference completion;
- the `3D Landscape Position` section appears automatically below Top-K;
- the base trace contains exactly 7,868 catalog points;
- the query halo and coral `x` are visible above the catalog;
- query hover contains `User matrix`, h11, h21, and Euler but no CICY ID;
- the camera is focused toward the query and the scene can still be orbited and zoomed;
- no browser console error appears; and
- the separate CICY Landscape page still opens and behaves normally.

Stop the Streamlit server after the check.

- [ ] **Step 8: Commit the Streamlit integration**

```bash
git add src/cy_scout/app/streamlit_app.py src/cy_scout/app/assets/cy_scout.css tests/test_streamlit_app.py tests/test_ui.py
git commit -m "feat: show analyzed matrices in the 3D landscape"
```

- [ ] **Step 9: Record final repository evidence**

Run:

```bash
git status --short
git log -7 --oneline
```

Expected: `git status --short` prints nothing, and the five feature commits appear above the placement design and plan documentation commits.
