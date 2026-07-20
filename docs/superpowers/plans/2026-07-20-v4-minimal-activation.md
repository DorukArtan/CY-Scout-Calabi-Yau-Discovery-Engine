# V4 Minimal Model Activation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Run all three checkpoints from cy_scout_model_bundle_v4.zip on CPU and route their ensemble result through the existing public predict() function.

**Architecture:** Retain the tested ZIP validation, exact network, and NumPy hybrid decoder, but remove landscape-only state from inference. Add one lazy, cached V4 engine that restores every checkpoint in manifest order; predict() selects it for ZIP artifacts while preserving explicitly supplied legacy joblib paths.

**Tech Stack:** Python 3.11+, NumPy, optional PyTorch >=2.4,<3, Pydantic, pytest, Ruff.

## Global Constraints

- Never retrain, fine-tune, convert, permanently extract, or mutate the V4 artifact.
- Execute seeds 42, 314, and 2718 in manifest order; never run a partial ensemble.
- Use CPU only and load with map_location="cpu" and weights_only=True.
- Importing landscape, API, CLI, Streamlit, or predict must not import PyTorch.
- Preserve predict() and PredictionResult as public boundaries.
- Never silently fall back from a V4 ZIP to the legacy baseline.
- Do not change frontend, Foundry Local, or user-query landscape rendering.
- Apply TDD to every behavior change.

---

### Task 1: Remove Landscape-Only Inference Coupling

**Files:**
- Modify: src/cy_scout/artifacts/v4_archive.py
- Modify: src/cy_scout/models/v4_bundle.py
- Restore: src/cy_scout/landscape/v4_bundle.py
- Modify: tests/v4_archive_factory.py
- Modify: tests/test_v4_archive.py
- Modify: tests/test_v4_inference_bundle.py
- Test: tests/test_v4_landscape_bundle.py

**Interfaces:**
- Consumes: the V4 ZIP and manifest checksums.
- Produces: V4InferenceBundleData containing only preprocessing, inference-reference, and checkpoint state.
- Preserves: the original independent load_v4_landscape_bundle() behavior.

- [ ] **Step 1: Write the failing minimal-member test**

~~~python
def test_inference_bundle_does_not_require_landscape_members(tmp_path: Path):
    path = write_v4_archive(tmp_path / "v4.zip", include_landscape=False)

    bundle = load_v4_inference_bundle_data(path)

    assert bundle.ensemble_seeds == (42, 314, 2718)
    assert bundle.train_embeddings.shape[1] == 192
~~~

Also assert that V4InferenceBundleData has no PCA, coordinate, group, or distance fields.

- [ ] **Step 2: Prove RED**

Run:

~~~bash
.venv/bin/pytest -q tests/test_v4_inference_bundle.py -k does_not_require_landscape
~~~

Expected: failure because the current member profile requires landscape.npz and reference_records.jsonl.

- [ ] **Step 3: Narrow the contracts**

Use this exact inference member set:

~~~python
V4_INFERENCE_MEMBERS = frozenset(
    {
        "manifest.json",
        "inference_reference.npz",
        "preprocessing.json",
        "model_state_seed_42.pt",
        "model_state_seed_314.pt",
        "model_state_seed_2718.pt",
    }
)
~~~

Keep only train_embeddings, train_h21_indices, train_sample_weights, embedding_scaler_mean, and embedding_scaler_scale in V4InferenceBundleData. Remove landscape/PCA loading and validation. Restore src/cy_scout/landscape/v4_bundle.py to its behavior before commit 350cd6e so it does not import the inference archive layer.

- [ ] **Step 4: Update focused tests**

Delete only metadata mutations/tests for PCA, coordinates, group IDs, and inter-group distances. Preserve archive security and all preprocessing/inference-reference validation coverage.

- [ ] **Step 5: Verify and commit**

~~~bash
.venv/bin/pytest -q tests/test_v4_archive.py tests/test_v4_inference_bundle.py tests/test_v4_landscape_bundle.py
.venv/bin/ruff check src/cy_scout/artifacts src/cy_scout/models/v4_bundle.py src/cy_scout/landscape/v4_bundle.py tests/v4_archive_factory.py tests/test_v4_archive.py tests/test_v4_inference_bundle.py tests/test_v4_landscape_bundle.py
.venv/bin/pytest -q
git add src/cy_scout/artifacts src/cy_scout/models/v4_bundle.py src/cy_scout/landscape/v4_bundle.py tests/v4_archive_factory.py tests/test_v4_archive.py tests/test_v4_inference_bundle.py tests/test_v4_landscape_bundle.py
git commit -m "refactor: keep V4 inference independent of landscape"
~~~

Expected: all tests pass; PyTorch-only modules may skip in the base environment.

---

### Task 2: Run the Three-Checkpoint CPU Ensemble

**Files:**
- Create: src/cy_scout/models/v4_inference.py
- Create: tests/test_v4_inference.py
- Modify: tests/v4_inference_factory.py

**Interfaces:**
- Consumes: load_v4_inference_bundle_data(), BipartiteCICYNetV4, and v4_math helpers.
- Produces: V4InferenceEngine and load_v4_inference_engine(path).

- [ ] **Step 1: Write failing engine tests**

Guard the PyTorch-specific module with pytest.importorskip("torch"). Cover the complete ensemble and error paths:

~~~python
def test_engine_runs_complete_cpu_ensemble(tmp_path: Path):
    path = write_v4_inference_bundle(tmp_path / "v4.zip")

    output = V4InferenceEngine(path).infer(
        [[3, 0, 1], [0, 3, 1]],
        top_k=3,
    )

    assert output.h11.prediction in range(1, 18)
    assert output.h21.prediction in range(15, 79)
    assert output.euler == 2 * (output.h11.prediction - output.h21.prediction)
    assert output.embedding.shape == (192,)
    assert output.scaled_embedding.shape == (192,)
~~~

Add tests that record three safe loads in exact seed order; reject mismatched seed, architecture, matrix spec, class arrays, corrupt state dictionaries, and partial ensembles; verify resolved-path caching; verify every parameter stays on CPU.

- [ ] **Step 2: Prove RED**

~~~bash
.venv-inference/bin/pytest -q tests/test_v4_inference.py
~~~

Expected: import failure because cy_scout.models.v4_inference does not exist.

- [ ] **Step 3: Implement lazy safe restoration**

v4_inference.py must not import PyTorch at module import time:

~~~python
def _import_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise InferenceDependencyError(
            'V4 inference requires PyTorch; install with pip install -e ".[inference]"'
        ) from exc
    return torch
~~~

For every manifest-ordered payload:

~~~python
checkpoint = torch.load(
    io.BytesIO(bundle.checkpoint_bytes[payload_name]),
    map_location="cpu",
    weights_only=True,
)
~~~

Require seed, state_dict, architecture, matrix_spec, h11_classes, and h21_classes. Compare metadata exactly with the bundle, build BipartiteCICYNetV4, load_state_dict(strict=True), and set eval(). Translate checkpoint failures to InferenceCompatibilityError naming the payload.

- [ ] **Step 4: Implement notebook-equivalent ensemble inference**

Under torch.inference_mode(), calculate per model:

~~~python
h11_probability = torch.softmax(h11_logits, dim=1).cpu().numpy()
h21_probability = torch.softmax(h21_logits, dim=1).cpu().numpy()
expected_index = torch.sigmoid(ordinal_logits).sum(dim=1).cpu().numpy()
ordinal_value = np.interp(
    expected_index,
    np.arange(len(bundle.h21_classes), dtype=float),
    bundle.h21_classes.astype(float),
)
regression_value = (
    float(bundle.h21_classes[0])
    + regression.cpu().numpy()
    * float(bundle.h21_classes[-1] - bundle.h21_classes[0])
)
~~~

Average h11 probability, h21 probability, ordinal value, regression value, and embedding across exactly three models. Scale the averaged embedding, compute weighted kNN probability, decode the hybrid pair, build TargetInference from averaged raw class probabilities, and return InferenceOutput.

- [ ] **Step 5: Cache by resolved path**

~~~python
def load_v4_inference_engine(path: str | Path) -> V4InferenceEngine:
    return _load_v4_inference_engine(str(Path(path).resolve()))


@lru_cache(maxsize=2)
def _load_v4_inference_engine(resolved_path: str) -> V4InferenceEngine:
    return V4InferenceEngine(Path(resolved_path))
~~~

- [ ] **Step 6: Verify and commit**

~~~bash
.venv-inference/bin/pytest -q tests/test_v4_inference.py tests/test_v4_network.py tests/test_v4_math.py
.venv-inference/bin/ruff check src/cy_scout/models/v4_inference.py tests/test_v4_inference.py tests/v4_inference_factory.py
.venv/bin/pytest -q
git add src/cy_scout/models/v4_inference.py tests/test_v4_inference.py tests/v4_inference_factory.py
git commit -m "feat: run the V4 three-model ensemble"
~~~

---

### Task 3: Activate V4 Through predict()

**Files:**
- Modify: src/cy_scout/config.py
- Modify: src/cy_scout/models/predict.py
- Modify: tests/test_prediction_missing_model.py
- Create: tests/test_v4_prediction.py
- Modify: README.md

**Interfaces:**
- Consumes: load_v4_inference_engine(path).infer(matrix, top_k=top_k).
- Produces: unchanged predict(...) -> PredictionResult behavior for Streamlit, API, and CLI.

- [ ] **Step 1: Write failing public-boundary tests**

~~~python
def test_predict_routes_v4_zip_to_live_ensemble(tmp_path: Path, monkeypatch):
    path = write_v4_inference_bundle(tmp_path / "v4.zip")
    monkeypatch.setattr(
        BaselineHodgeModel,
        "load",
        lambda *_: pytest.fail("V4 must not fall back to the baseline"),
    )

    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=path,
        index_path=None,
        include_explanation=False,
    )

    assert result.h11 is not None
    assert result.h21 is not None
    assert result.euler == 2 * (result.h11.prediction - result.h21.prediction)
~~~

Add tests for default V4 path, typed missing-PyTorch/compatibility responses, explicit legacy joblib support, and invalid-matrix early return.

- [ ] **Step 2: Prove RED**

~~~bash
.venv/bin/pytest -q tests/test_prediction_missing_model.py tests/test_v4_prediction.py
~~~

Expected: ZIP paths still call BaselineHodgeModel.load and default path is legacy joblib.

- [ ] **Step 3: Select V4 by default**

~~~python
DEFAULT_V4_MODEL_PATH = Path(
    os.getenv("CY_SCOUT_V4_MODEL_PATH", str(DEFAULT_V4_LANDSCAPE_PATH))
)
DEFAULT_MODEL_PATH = DEFAULT_V4_MODEL_PATH
~~~

Keep DEFAULT_BUNDLE_PATH for explicit legacy callers.

- [ ] **Step 4: Route ZIP inference lazily**

Inside predict(), branch on the .zip suffix and import load_v4_inference_engine only inside that branch. Convert TargetInference.top_k to existing HodgeDistributionItem lists. Preserve entropy, nearest-example, explanation, and Euler behavior.

Catch only typed inference errors. Return a valid structured result with no Hodge values, a specific uncertainty status, and the exception text as warning. Never call the baseline after a V4 failure.

- [ ] **Step 5: Document installation**

Update the missing-model warning and README with:

~~~bash
pip install -e .
pip install -e ".[inference]"
streamlit run src/cy_scout/app/streamlit_app.py
~~~

State that the base install supports landscape use and the inference extra activates the trained V4 model.

- [ ] **Step 6: Run the real artifact smoke test**

~~~bash
.venv-inference/bin/python - <<'PY'
from cy_scout.models.predict import predict

result = predict(
    [[3, 0, 1], [0, 3, 1]],
    model_path="artifacts/models/cy_scout_model_bundle_v4.zip",
    index_path=None,
    include_explanation=False,
)
assert result.h11 is not None and result.h21 is not None
assert result.euler == 2 * (result.h11.prediction - result.h21.prediction)
print(result.h11.prediction, result.h21.prediction, result.euler)
PY
~~~

Expected: three integers print without fallback, dependency, compatibility, or partial-ensemble warnings.

- [ ] **Step 7: Verify and commit**

~~~bash
.venv-inference/bin/pytest -q
.venv-inference/bin/ruff check src tests
.venv/bin/pytest -q
.venv/bin/ruff check src tests
git diff --check
git add src/cy_scout/config.py src/cy_scout/models/predict.py tests/test_prediction_missing_model.py tests/test_v4_prediction.py README.md
git commit -m "feat: activate V4 predictions in the application"
~~~

