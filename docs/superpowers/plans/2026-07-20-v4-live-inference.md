# V4 Live Inference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Activate the real three-checkpoint V4 PyTorch ensemble behind CY-Scout's existing `predict()` interface so Streamlit, FastAPI, and the CLI return the trained model's estimates.

**Architecture:** Keep the catalog landscape PyTorch-free, validate the shared V4 ZIP envelope in a neutral artifact module, and place all neural architecture/checkpoint/runtime work behind a lazily imported versioned inference backend. The backend reproduces notebook padding, ensemble averaging, embedding scaling, kNN contribution, and hybrid decoding on CPU, then converts its internal result into the existing public prediction schema.

**Tech Stack:** Python 3.11+, NumPy, scikit-learn-compatible nearest-neighbor math implemented with NumPy, PyTorch `>=2.4,<3` as an optional extra, Pydantic, pytest, Ruff.

## Global Constraints

- Work directly on `main`; do not create a git worktree.
- Do not retrain, fine-tune, edit, extract permanently, or mutate the V4 model package.
- Execute all three checkpoints in manifest order; never use a partial ensemble.
- Keep PyTorch optional and lazily imported so the landscape works after `pip install -e .`.
- Default inference device is CPU; no CUDA or MPS auto-selection in this delivery.
- Preserve `cy_scout.models.predict.predict()` as the public Streamlit/API/CLI boundary.
- Never silently fall back to the V2 baseline, partial weights, or toy data.
- Treat confidence as empirical ensemble probability, never mathematical certainty.
- Do not add user-query landscape rendering or Foundry Local changes in this plan.
- Follow TDD for every implementation task and commit each independently reviewable result.

---

## File Map

- Create `src/cy_scout/artifacts/__init__.py`: public artifact-envelope exports.
- Create `src/cy_scout/artifacts/v4_archive.py`: PyTorch-free ZIP/member/checksum validation.
- Modify `src/cy_scout/landscape/v4_bundle.py`: reuse the shared envelope without broadening landscape responsibilities.
- Create `src/cy_scout/models/inference.py`: stable backend protocol, internal result types, and typed runtime failures.
- Create `src/cy_scout/models/v4_bundle.py`: PyTorch-free preprocessing/reference/checkpoint-byte validation.
- Create `src/cy_scout/models/v4_math.py`: padding, scaling, kNN, numeric likelihood, and hybrid decoding.
- Create `src/cy_scout/models/v4_network.py`: exact production `BipartiteCICYNetV4` architecture.
- Create `src/cy_scout/models/v4_inference.py`: safe checkpoint loading, three-model execution, caching, and output conversion.
- Create `src/cy_scout/models/backends.py`: artifact-version/type dispatch with lazy PyTorch import.
- Modify `src/cy_scout/models/predict.py`: use the versioned backend and preserve structured error behavior.
- Modify `src/cy_scout/config.py`: add the default live-inference V4 path without removing legacy constants.
- Modify `pyproject.toml`: add the optional `inference` dependency.
- Modify `README.md`: document base and full-inference installation and activation.
- Create `tests/v4_archive_factory.py`: deterministic full V4 ZIP fixture without PyTorch.
- Create `tests/v4_inference_factory.py`: deterministic tiny V4 checkpoints when PyTorch is installed.
- Create focused tests listed under each task.

---

### Task 1: Shared PyTorch-Free V4 Archive Envelope

**Files:**
- Create: `src/cy_scout/artifacts/__init__.py`
- Create: `src/cy_scout/artifacts/v4_archive.py`
- Create: `tests/v4_archive_factory.py`
- Create: `tests/test_v4_archive.py`
- Modify: `src/cy_scout/landscape/v4_bundle.py`
- Test: `tests/test_v4_landscape_bundle.py`

**Interfaces:**
- Consumes: a ZIP path and an explicit required-member set.
- Produces: `V4ArchivePayload`, `V4ArchiveCompatibilityError`, and `load_v4_archive(path, required_members)`.
- Preserves: `load_v4_landscape_bundle()` and `V4LandscapeCompatibilityError` for existing callers.

- [ ] **Step 1: Write failing archive-envelope tests**

Create tests that build a deterministic ZIP containing all eight real member names and assert exact member bytes and an immutable manifest are returned. Add parametrized rejection cases for duplicate names, absolute/traversal names, missing required members, invalid UTF-8/JSON, wrong version/type, missing checksum, malformed checksum, and checksum mismatch.

```python
def test_load_v4_archive_validates_all_required_members(tmp_path: Path):
    path = write_v4_archive(tmp_path / "v4.zip")

    payload = load_v4_archive(path, required_members=V4_INFERENCE_MEMBERS)

    assert payload.manifest["artifact_version"] == 4
    assert payload.manifest["artifact_type"] == V4_ARTIFACT_TYPE
    assert set(payload.members) == V4_INFERENCE_MEMBERS - {"manifest.json"}
    assert payload.members["preprocessing.json"]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate_member", "duplicate"),
        ("unsafe_member", "unsafe"),
        ("missing_member", "required"),
        ("artifact_version", "artifact_version"),
        ("artifact_type", "artifact_type"),
        ("missing_checksum", "checksum"),
        ("checksum", "checksum mismatch"),
    ],
)
def test_rejects_invalid_v4_archive(tmp_path: Path, mutation: str, message: str):
    path = write_v4_archive(tmp_path / "v4.zip", mutation=mutation)

    with pytest.raises(V4ArchiveCompatibilityError, match=message):
        load_v4_archive(path, required_members=V4_INFERENCE_MEMBERS)
```

- [ ] **Step 2: Run the new test to prove it fails**

Run:

```bash
.venv/bin/pytest -q tests/test_v4_archive.py
```

Expected: collection or import failure because `cy_scout.artifacts.v4_archive` does not exist.

- [ ] **Step 3: Implement the shared archive contract**

Use these public constants and types:

```python
V4_ARTIFACT_VERSION = 4
V4_ARTIFACT_TYPE = "cy_scout_multitask_ensemble_landscape"
V4_LANDSCAPE_MEMBERS = frozenset(
    {"manifest.json", "landscape.npz", "reference_records.jsonl"}
)
V4_INFERENCE_MEMBERS = frozenset(
    {
        "manifest.json",
        "inference_reference.npz",
        "landscape.npz",
        "preprocessing.json",
        "reference_records.jsonl",
        "model_state_seed_42.pt",
        "model_state_seed_314.pt",
        "model_state_seed_2718.pt",
    }
)


@dataclass(frozen=True)
class V4ArchivePayload:
    path: Path
    manifest: Mapping[str, Any]
    members: Mapping[str, bytes]


class V4ArchiveCompatibilityError(ValueError):
    pass
```

`load_v4_archive()` must normalize each ZIP member through `PurePosixPath`, reject absolute paths, `..`, empty names, backslashes, and duplicates, then read only the explicitly required members. Parse `manifest.json`, enforce exact version/type, require a 64-character lowercase/uppercase hexadecimal SHA-256 for every required non-manifest member, calculate each digest from the exact bytes, and freeze the returned dictionaries with `MappingProxyType`.

Do not hash `manifest.json` because the manifest cannot self-contain its own digest. Do not validate undeclared optional files for the landscape profile; the inference profile explicitly requests every real inference member.

- [ ] **Step 4: Migrate the landscape loader without changing its public errors**

Replace its local ZIP/manifest/checksum envelope code with:

```python
try:
    archive = load_v4_archive(path, required_members=V4_LANDSCAPE_MEMBERS)
except V4ArchiveCompatibilityError as exc:
    raise V4LandscapeCompatibilityError(str(exc)) from exc

manifest = dict(archive.manifest)
landscape_bytes = archive.members["landscape.npz"]
records_bytes = archive.members["reference_records.jsonl"]
```

Keep all existing landscape array, record, alignment, and read-only checks unchanged.

- [ ] **Step 5: Run focused and regression tests**

Run:

```bash
.venv/bin/pytest -q tests/test_v4_archive.py tests/test_v4_landscape_bundle.py
.venv/bin/ruff check src/cy_scout/artifacts src/cy_scout/landscape tests/test_v4_archive.py tests/test_v4_landscape_bundle.py
```

Expected: all tests pass and Ruff reports no errors.

- [ ] **Step 6: Commit the archive boundary**

```bash
git add src/cy_scout/artifacts src/cy_scout/landscape/v4_bundle.py tests/v4_archive_factory.py tests/test_v4_archive.py tests/test_v4_landscape_bundle.py
git commit -m "feat: validate complete V4 archive envelopes"
```

---

### Task 2: PyTorch-Free V4 Inference Metadata Loader

**Files:**
- Create: `src/cy_scout/models/inference.py`
- Create: `src/cy_scout/models/v4_bundle.py`
- Create: `tests/test_v4_inference_bundle.py`
- Modify: `tests/v4_archive_factory.py`

**Interfaces:**
- Consumes: `V4ArchivePayload` from Task 1.
- Produces: `TargetInference`, `InferenceOutput`, typed inference exceptions, `V4InferenceBundleData`, and `load_v4_inference_bundle_data(path)`.
- Supplies: checkpoint bytes and validated NumPy/JSON state to the PyTorch runtime in Task 5.

- [ ] **Step 1: Write failing metadata-contract tests**

The valid factory must encode the real contract at small dimensions while preserving the production architecture shape rules: 17 `h11` classes, 64 `h21` classes, a `(17, 64)` pair bonus, `(N, 192)` training embeddings, `(192,)` scaler vectors, `(3, 192)` PCA components, and three checkpoint byte payloads.

```python
def test_loads_v4_inference_metadata_without_importing_torch(tmp_path: Path):
    path = write_v4_archive(tmp_path / "v4.zip")

    bundle = load_v4_inference_bundle_data(path)

    assert bundle.ensemble_seeds == (42, 314, 2718)
    assert bundle.model_payloads == (
        "model_state_seed_42.pt",
        "model_state_seed_314.pt",
        "model_state_seed_2718.pt",
    )
    assert bundle.train_embeddings.shape[1] == 192
    assert bundle.pair_bonus.shape == (17, 64)
    assert bundle.pca_components.shape == (3, 192)
    assert set(bundle.checkpoint_bytes) == set(bundle.model_payloads)
```

Add rejection tests for seed/payload misalignment, architecture type/range, class order/uniqueness, matrix bounds, wrong pair-bonus shape, missing NPZ arrays, wrong embedding width, class indices outside `0..63`, negative/non-finite sample weights, zero scaler scale, wrong PCA shape, and non-finite values.

- [ ] **Step 2: Run the metadata tests to prove they fail**

Run:

```bash
.venv/bin/pytest -q tests/test_v4_inference_bundle.py
```

Expected: import failure because `cy_scout.models.v4_bundle` does not exist.

- [ ] **Step 3: Define the stable internal inference types**

Create `src/cy_scout/models/inference.py` with these exact interfaces:

```python
@dataclass(frozen=True)
class TargetInference:
    prediction: int
    confidence: float
    top_k: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class InferenceOutput:
    h11: TargetInference
    h21: TargetInference
    euler: int
    embedding: np.ndarray
    scaled_embedding: np.ndarray
    artifact_version: int
    artifact_type: str
    notice: str


class InferenceError(RuntimeError):
    pass


class InferenceDependencyError(InferenceError):
    pass


class InferenceCompatibilityError(InferenceError):
    pass


class InferenceInputError(InferenceError):
    pass


class InferenceNumericalError(InferenceError):
    pass


class InferenceBackend(Protocol):
    def infer(self, matrix: list[list[int]], *, top_k: int) -> InferenceOutput: ...
```

Arrays in a returned `InferenceOutput` must be finite, `float32`, one-dimensional, length 192, copied, and read-only.

- [ ] **Step 4: Implement the metadata loader**

Define an immutable `V4InferenceBundleData` containing exact manifest identity, architecture mapping, matrix spec, class arrays, seeds, payload names, blend config, sigma, notice, pair bonus, reference arrays, scaler/PCA state, and checkpoint byte mapping.

`load_v4_inference_bundle_data()` must call `load_v4_archive(..., V4_INFERENCE_MEMBERS)`, parse JSON as UTF-8 objects, load NPZ members with `allow_pickle=False`, validate the production constraints from the approved design, copy arrays, mark them read-only, and translate `V4ArchiveCompatibilityError` into `InferenceCompatibilityError` without hiding its message.

Use manifest payload order as authoritative, then require it to correspond one-to-one with the preprocessing seed order. Do not sort checkpoints independently after validation.

- [ ] **Step 5: Run focused tests and lint**

```bash
.venv/bin/pytest -q tests/test_v4_inference_bundle.py tests/test_v4_archive.py
.venv/bin/ruff check src/cy_scout/models/inference.py src/cy_scout/models/v4_bundle.py tests/test_v4_inference_bundle.py tests/v4_archive_factory.py
```

Expected: all tests pass and Ruff reports no errors.

- [ ] **Step 6: Commit the metadata loader**

```bash
git add src/cy_scout/models/inference.py src/cy_scout/models/v4_bundle.py tests/v4_archive_factory.py tests/test_v4_inference_bundle.py
git commit -m "feat: validate V4 inference metadata"
```

---

### Task 3: Notebook-Matching Pure NumPy Inference Math

**Files:**
- Create: `src/cy_scout/models/v4_math.py`
- Create: `tests/test_v4_math.py`

**Interfaces:**
- Consumes: a user matrix and validated class/reference/blend arrays from Task 2.
- Produces: `pad_matrix`, `scale_embedding`, `numeric_likelihood`, `knn_h21_probabilities`, `decode_hybrid_pair`, and `target_summary`.
- Used by: the neural runtime in Task 5.

- [ ] **Step 1: Write failing deterministic math tests**

Cover exact `(12, 15)` padding, row/column masks, shape/degree rejection, scaler math, inverse-distance weighting with the `1e-4` floor, Gaussian numeric likelihood normalization, hybrid joint-score argmax, selected-class confidence, and predicted-class-first Top-K behavior.

```python
def test_pad_matrix_matches_notebook_layout():
    padded, row_mask, col_mask = pad_matrix(
        [[3, 0, 1], [0, 3, 1]],
        {"max_rows": 12, "max_cols": 15, "max_degree": 5, "max_rank": 12},
    )

    assert padded.shape == (1, 12, 15)
    np.testing.assert_array_equal(padded[0, :2, :3], [[3, 0, 1], [0, 3, 1]])
    assert row_mask.tolist() == [[True, True, *([False] * 10)]]
    assert col_mask.tolist() == [[True, True, True, *([False] * 12)]]


def test_decode_hybrid_pair_applies_exported_weights():
    h11, h21 = decode_hybrid_pair(
        h11_probability=np.asarray([[0.40, 0.60]], dtype=np.float32),
        h21_probability=np.asarray([[0.70, 0.30]], dtype=np.float32),
        ordinal_value=np.asarray([20.0], dtype=np.float32),
        regression_value=np.asarray([20.0], dtype=np.float32),
        knn_probability=np.asarray([[0.10, 0.90]], dtype=np.float32),
        h11_classes=np.asarray([1, 2]),
        h21_classes=np.asarray([20, 21]),
        pair_bonus=np.asarray([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        config={
            "ordinal_weight": 0.5,
            "regression_weight": 0.25,
            "knn_weight": 0.25,
            "pair_weight": 0.3,
        },
        numeric_sigma=1.5,
    )

    assert (h11, h21) == (2, 21)
```

- [ ] **Step 2: Run the math tests to prove they fail**

```bash
.venv/bin/pytest -q tests/test_v4_math.py
```

Expected: import failure because `cy_scout.models.v4_math` does not exist.

- [ ] **Step 3: Implement exact padding and numeric functions**

Use these formulas without scikit-learn runtime objects:

```python
def scale_embedding(embedding: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise InferenceCompatibilityError("embedding scaler scale must be finite and positive")
    result = (np.asarray(embedding, dtype=np.float64) - mean) / scale
    return _finite_float32(result, "scaled embedding")


def numeric_likelihood(
    values: np.ndarray, classes: np.ndarray, sigma: float
) -> np.ndarray:
    distances = classes.reshape(1, -1) - np.asarray(values).reshape(-1, 1)
    likelihood = np.exp(-0.5 * np.square(distances / sigma))
    return likelihood / likelihood.sum(axis=1, keepdims=True).clip(min=1e-12)


def knn_h21_probabilities(
    query_embeddings: np.ndarray,
    train_embeddings: np.ndarray,
    train_h21_indices: np.ndarray,
    train_sample_weights: np.ndarray,
    *,
    neighbor_count: int,
    class_count: int,
) -> np.ndarray:
    squared = np.square(query_embeddings[:, None, :] - train_embeddings[None, :, :])
    distances = np.sqrt(squared.sum(axis=2))
    nearest = np.argsort(distances, axis=1, kind="stable")[:, :neighbor_count]
    probabilities = np.full((len(query_embeddings), class_count), 1e-8, dtype=np.float64)
    for row in range(len(query_embeddings)):
        selected = nearest[row]
        weights = train_sample_weights[selected] / np.maximum(distances[row, selected], 1e-4)
        np.add.at(probabilities[row], train_h21_indices[selected], weights)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities.astype(np.float32)
```

Implement `decode_hybrid_pair()` with the approved log-score equation and
`np.unravel_index`. Implement `target_summary()` so the decoded class is always the
first `top_k` entry with its raw averaged probability, followed by the highest raw
probability classes excluding that selected class. Clamp `top_k` to the class count
and reject values below one.

- [ ] **Step 4: Run focused tests and lint**

```bash
.venv/bin/pytest -q tests/test_v4_math.py
.venv/bin/ruff check src/cy_scout/models/v4_math.py tests/test_v4_math.py
```

Expected: all tests pass and Ruff reports no errors.

- [ ] **Step 5: Commit the pure inference math**

```bash
git add src/cy_scout/models/v4_math.py tests/test_v4_math.py
git commit -m "feat: reproduce V4 hybrid inference math"
```

---

### Task 4: Optional PyTorch Extra and Exact V4 Network

**Files:**
- Modify: `pyproject.toml`
- Create: `src/cy_scout/models/v4_network.py`
- Create: `tests/test_v4_network.py`
- Create: `tests/v4_inference_factory.py`

**Interfaces:**
- Consumes: architecture, matrix spec, and class counts from `V4InferenceBundleData`.
- Produces: `BipartiteCICYNetV4`, `EdgeAwareMessageRound`, `masked_mean_max`, and deterministic checkpoint fixtures.
- Dependency: imports PyTorch only when this module is explicitly imported.

- [ ] **Step 1: Add the optional dependency declaration**

Add exactly this extra while retaining existing extras:

```toml
[project.optional-dependencies]
dev = ["pytest", "ruff"]
notebook = ["jupyter", "ipykernel", "matplotlib"]
inference = ["torch>=2.4,<3"]
```

- [ ] **Step 2: Install the inference extra in the development environment**

Run:

```bash
.venv/bin/pip install -e ".[inference]"
```

Expected: installation succeeds and `.venv/bin/python -c "import torch; print(torch.__version__)"` prints a version `>=2.4,<3`.

- [ ] **Step 3: Write failing network tests**

Test output shapes for batch size two, evaluation-mode determinism, zeroed padded-node effects, row permutation invariance, column permutation invariance, and state-dictionary round-trip.

```python
def test_v4_network_output_shapes():
    model = BipartiteCICYNetV4(
        hidden_width=8,
        message_rounds=2,
        dropout=0.0,
        max_degree=5,
        h11_class_count=3,
        h21_class_count=4,
    ).eval()
    matrices = torch.zeros((2, 4, 5), dtype=torch.float32)
    row_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    col_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)

    with torch.inference_mode():
        h11, h21, ordinal, regression, embedding = model(matrices, row_mask, col_mask)

    assert h11.shape == (2, 3)
    assert h21.shape == (2, 4)
    assert ordinal.shape == (2, 3)
    assert regression.shape == (2,)
    assert embedding.shape == (2, 8)
```

- [ ] **Step 4: Run the network tests to prove they fail**

```bash
.venv/bin/pytest -q tests/test_v4_network.py
```

Expected: import failure because `cy_scout.models.v4_network` does not exist.

- [ ] **Step 5: Port the exact production network**

Implement constructor-parameterized versions of the notebook classes. The forward
pass must calculate row/column sums, nonzero counts, L2 norms, maxima, averages,
`log1p` features, edge embeddings, symmetric degree normalization, four residual
message rounds for the real artifact, masked mean/max pools, and all four prediction
heads plus the embedding.

Use this exact public constructor:

```python
class BipartiteCICYNetV4(nn.Module):
    def __init__(
        self,
        *,
        hidden_width: int,
        message_rounds: int,
        dropout: float,
        max_degree: int,
        h11_class_count: int,
        h21_class_count: int,
    ) -> None:
        super().__init__()
        self.row_input = nn.Sequential(
            nn.Linear(5, hidden_width), nn.LayerNorm(hidden_width), nn.GELU()
        )
        self.col_input = nn.Sequential(
            nn.Linear(5, hidden_width), nn.LayerNorm(hidden_width), nn.GELU()
        )
        self.edge_embedding = nn.Embedding(max_degree + 1, hidden_width)
        self.rounds = nn.ModuleList(
            EdgeAwareMessageRound(hidden_width, dropout)
            for _ in range(message_rounds)
        )
        self.embedding_head = nn.Sequential(
            nn.Linear(4 * hidden_width, hidden_width),
            nn.LayerNorm(hidden_width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.h11_head = nn.Linear(hidden_width, h11_class_count)
        self.h21_class_head = nn.Linear(hidden_width, h21_class_count)
        self.h21_ordinal_head = nn.Linear(hidden_width, h21_class_count - 1)
        self.h21_regression_head = nn.Linear(hidden_width, 1)
```

Copy the notebook forward equations exactly; do not introduce device selection,
training helpers, loss functions, or optimizer code.

- [ ] **Step 6: Implement deterministic checkpoint fixtures**

`write_v4_inference_bundle()` must build three models with the production 192-wide
embedding, 17/64 target class counts, and four message rounds. Initialize every
parameter deterministically per seed and save dictionaries containing
`seed`, `state_dict`, `architecture`, `matrix_spec`, `h11_classes`, and `h21_classes`
through `torch.save`, then place the bytes and matching metadata/checksums into a
complete synthetic ZIP. Only isolated network unit tests may instantiate smaller
explicit dimensions to keep shape and invariance checks fast; any bundle or engine
fixture must satisfy the production 192-dimensional artifact contract.

- [ ] **Step 7: Run network tests and lint**

```bash
.venv/bin/pytest -q tests/test_v4_network.py
.venv/bin/ruff check src/cy_scout/models/v4_network.py tests/test_v4_network.py tests/v4_inference_factory.py
```

Expected: all tests pass and Ruff reports no errors.

- [ ] **Step 8: Commit the optional network runtime**

```bash
git add pyproject.toml src/cy_scout/models/v4_network.py tests/test_v4_network.py tests/v4_inference_factory.py
git commit -m "feat: add optional V4 PyTorch network"
```

---

### Task 5: Safe Three-Checkpoint V4 Inference Engine

**Files:**
- Create: `src/cy_scout/models/v4_inference.py`
- Create: `tests/test_v4_inference.py`
- Modify: `tests/v4_inference_factory.py`

**Interfaces:**
- Consumes: `V4InferenceBundleData`, `BipartiteCICYNetV4`, and Task 3 math functions.
- Produces: `V4InferenceEngine` and `load_v4_inference_engine(path)` implementing `InferenceBackend`.
- Returns: one `InferenceOutput` per valid supported matrix.

- [ ] **Step 1: Write failing checkpoint and engine tests**

Cover weights-only checkpoint loading, metadata mismatch, missing tensor, unexpected
tensor, three-model order, exact arithmetic averaging, CPU/eval mode, deterministic
repeat inference, finite embeddings, decoded values, selected confidence, Top-K,
Euler, and whole-ensemble failure when one checkpoint is corrupt.

```python
def test_v4_engine_runs_all_checkpoints_and_returns_internal_result(tmp_path: Path):
    path = write_v4_inference_bundle(tmp_path / "v4.zip")
    engine = load_v4_inference_engine(path)

    result = engine.infer([[3, 0, 1], [0, 3, 1]], top_k=3)

    assert result.artifact_version == 4
    assert result.h11.top_k[0][0] == result.h11.prediction
    assert result.h21.top_k[0][0] == result.h21.prediction
    assert result.euler == 2 * (result.h11.prediction - result.h21.prediction)
    assert result.embedding.shape == (192,)
    assert result.scaled_embedding.shape == (192,)
    assert np.isfinite(result.embedding).all()
    assert np.isfinite(result.scaled_embedding).all()
```

- [ ] **Step 2: Run engine tests to prove they fail**

```bash
.venv/bin/pytest -q tests/test_v4_inference.py
```

Expected: import failure because `cy_scout.models.v4_inference` does not exist.

- [ ] **Step 3: Implement safe checkpoint construction**

Load each checkpoint from `io.BytesIO` with:

```python
checkpoint = torch.load(
    io.BytesIO(payload),
    map_location="cpu",
    weights_only=True,
)
```

Require a plain mapping with exact compatible `seed`, `architecture`, `matrix_spec`,
`h11_classes`, `h21_classes`, and `state_dict`. Construct the network only from the
validated ZIP metadata, call `load_state_dict(..., strict=True)`, move it to CPU,
call `eval()`, and expose no training method.

Translate missing PyTorch imports to `InferenceDependencyError` with this actionable
text:

```text
V4 inference requires the optional PyTorch runtime. Install it with:
pip install -e ".[inference]"
```

- [ ] **Step 4: Implement notebook-matching ensemble forward logic**

Inside `torch.inference_mode()`, execute every model and accumulate outputs as
`float64` NumPy arrays, then divide by exactly three and convert to `float32`, matching
the notebook's ensemble order. Convert ordinal logits through sigmoid cumulative
expected index and `np.interp`; convert regression through the exported `h21` minimum
and range; average raw embeddings before scaling.

Reject any non-finite tensor or NumPy intermediate through
`InferenceNumericalError`. Do not catch compatibility or numerical failures and turn
them into predictions.

- [ ] **Step 5: Implement decoding and immutable output conversion**

Call the Task 3 scaler, kNN, likelihood, decoder, and summary functions. Construct
`InferenceOutput` with copied read-only `float32` embeddings, exact artifact identity,
and the exported notice. Ensure `1 <= top_k <= 10`; clamp only to the available class
count, not below one.

- [ ] **Step 6: Cache engines by artifact identity**

Use a private `@lru_cache(maxsize=2)` function keyed by resolved path string,
`st_mtime_ns`, and file size. The public loader stats the path and calls the cached
function. Replacing the ZIP changes the key and loads a new engine; tests must prove
two unchanged loads return the same object and a rewritten artifact returns a new
object.

- [ ] **Step 7: Run focused tests and lint**

```bash
.venv/bin/pytest -q tests/test_v4_inference.py tests/test_v4_network.py tests/test_v4_math.py tests/test_v4_inference_bundle.py
.venv/bin/ruff check src/cy_scout/models tests/test_v4_inference.py tests/v4_inference_factory.py
```

Expected: all tests pass and Ruff reports no errors.

- [ ] **Step 8: Commit the V4 engine**

```bash
git add src/cy_scout/models/v4_inference.py tests/test_v4_inference.py tests/v4_inference_factory.py
git commit -m "feat: run the V4 ensemble locally"
```

---

### Task 6: Versioned Backend Factory and Public Prediction Activation

**Files:**
- Create: `src/cy_scout/models/backends.py`
- Modify: `src/cy_scout/config.py`
- Modify: `src/cy_scout/models/predict.py`
- Modify: `tests/test_prediction_missing_model.py`
- Create: `tests/test_prediction_v4.py`
- Modify: `tests/test_api.py`
- Modify: `tests/test_foundry_fallback.py`

**Interfaces:**
- Consumes: `load_v4_inference_engine()` from Task 5.
- Produces: `load_inference_backend(path)` and real V4-backed `predict()` results.
- Preserves: existing `predict(matrix, model_path, index_path, include_explanation, top_k)` call compatibility; `index_path` remains accepted but unused by V4.

- [ ] **Step 1: Write failing backend-dispatch and public prediction tests**

Test V4 version/type dispatch, unknown version/type rejection, lazy import behavior,
missing PyTorch structured warning, missing ZIP structured warning, invalid matrix
short-circuit before backend loading, V4 unsupported matrix bounds, public schema
conversion, explanation fallback, and API response consistency.

```python
def test_predict_converts_v4_backend_output(monkeypatch, tmp_path: Path):
    artifact = tmp_path / "v4.zip"
    artifact.write_bytes(b"fixture")
    monkeypatch.setattr(
        "cy_scout.models.predict.load_inference_backend",
        lambda path: FakeBackend(
            h11=TargetInference(7, 0.9, ((7, 0.9), (6, 0.1))),
            h21=TargetInference(31, 0.6, ((31, 0.6), (30, 0.4))),
        ),
    )

    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=artifact,
        include_explanation=False,
        top_k=2,
    )

    assert result.h11.prediction == 7
    assert result.h21.prediction == 31
    assert result.euler == -48
    assert result.h11.top_k[0].value == 7
    assert result.warnings == ["Empirical ensemble estimate; not mathematical certainty."]
```

- [ ] **Step 2: Run the public prediction tests to prove they fail**

```bash
.venv/bin/pytest -q tests/test_prediction_missing_model.py tests/test_prediction_v4.py tests/test_api.py tests/test_foundry_fallback.py
```

Expected: failures because backend dispatch and V4 result conversion are not implemented.

- [ ] **Step 3: Add default inference configuration**

Keep `DEFAULT_BUNDLE_PATH` for compatibility and add:

```python
DEFAULT_INFERENCE_PATH = Path(
    os.getenv(
        "CY_SCOUT_INFERENCE_PATH",
        str(DEFAULT_V4_LANDSCAPE_PATH),
    )
)
DEFAULT_MODEL_PATH = DEFAULT_INFERENCE_PATH
```

This makes the existing real V4 ZIP the live default while preserving explicit legacy
constants for migrations and tests.

- [ ] **Step 4: Implement lazy versioned backend dispatch**

`load_inference_backend(path)` first reads only `manifest.json` through the shared
archive validator. For the exact `(4, "cy_scout_multitask_ensemble_landscape")` pair,
import `load_v4_inference_engine` inside the function and return it. Raise
`InferenceCompatibilityError` for every unknown pair. The module top level must not
import `torch` or `v4_network`.

- [ ] **Step 5: Replace legacy loading in `predict()`**

Preserve deterministic validation first. For valid matrices:

```python
try:
    backend = load_inference_backend(resolved_model_path)
    output = backend.infer(matrix, top_k=top_k)
except (InferenceDependencyError, InferenceCompatibilityError, InferenceInputError,
        InferenceNumericalError) as exc:
    return _prediction_unavailable(validation, str(exc), include_explanation)
```

Convert each `TargetInference.top_k` tuple into `HodgeDistributionItem`, construct
`HodgePrediction`, copy Euler, calculate entropy from the public Top-K objects, keep
`nearest_examples=[]` for this stage, include the exported notice in warnings, and
run the unchanged Foundry-or-deterministic explanation only after the structured
result exists.

Update `COLAB_TRAINING_MESSAGE` so it no longer claims V4 is unconnected. The missing
artifact message must name `cy_scout_model_bundle_v4.zip` and its expected path.

- [ ] **Step 6: Run public integration and regression tests**

```bash
.venv/bin/pytest -q tests/test_prediction_missing_model.py tests/test_prediction_v4.py tests/test_api.py tests/test_foundry_fallback.py tests/test_streamlit_app.py
.venv/bin/ruff check src/cy_scout/config.py src/cy_scout/models/backends.py src/cy_scout/models/predict.py tests/test_prediction_v4.py
```

Expected: all tests pass and Ruff reports no errors.

- [ ] **Step 7: Commit public V4 activation**

```bash
git add src/cy_scout/config.py src/cy_scout/models/backends.py src/cy_scout/models/predict.py tests/test_prediction_missing_model.py tests/test_prediction_v4.py tests/test_api.py tests/test_foundry_fallback.py
git commit -m "feat: activate V4 predictions across CY-Scout"
```

---

### Task 7: Real Artifact Smoke Test and User Documentation

**Files:**
- Create: `tests/test_v4_real_artifact.py`
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-07-20-v4-live-inference-design.md` only if implementation reveals a required factual correction.

**Interfaces:**
- Consumes: the real repository V4 ZIP and complete public prediction path.
- Produces: guarded real-payload smoke coverage and reproducible installation/run instructions.

- [ ] **Step 1: Write the guarded real-artifact smoke test**

The test must skip only when PyTorch or the real artifact is absent. When both exist,
it validates all eight members, loads all three real checkpoints on CPU, runs the
repository's default valid matrix, and asserts finite structured results without
asserting unexported golden labels.

```python
def test_real_v4_bundle_runs_one_cpu_inference():
    pytest.importorskip("torch")
    path = Path("artifacts/models/cy_scout_model_bundle_v4.zip")
    if not path.exists():
        pytest.skip("real V4 artifact is not available")

    before = path.stat()
    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=path,
        include_explanation=False,
        top_k=3,
    )
    after = path.stat()

    assert result.valid is True
    assert result.h11 is not None
    assert result.h21 is not None
    assert 0.0 <= result.h11.confidence <= 1.0
    assert 0.0 <= result.h21.confidence <= 1.0
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
```

- [ ] **Step 2: Run the real smoke test**

```bash
.venv/bin/pytest -q tests/test_v4_real_artifact.py
```

Expected with the inference extra installed: one passing test and no model-file mutation.

- [ ] **Step 3: Document activation and behavior**

Add README sections with these exact commands and meanings:

```bash
# Catalog, validation, and non-neural surfaces
pip install -e .

# Full V4 prediction support
pip install -e ".[inference]"

# Launch Streamlit with package imports resolved
PYTHONPATH=src streamlit run src/cy_scout/app/streamlit_app.py
```

Document the default artifact path, `CY_SCOUT_INFERENCE_PATH` override, CPU default,
three-checkpoint ensemble, empirical confidence notice, PyTorch-free landscape, and
the fact that user-query 3D placement and Foundry Local are later stages.

- [ ] **Step 4: Run complete verification**

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests
git diff --check
```

Expected: the complete suite passes, Ruff reports no errors, and Git reports no
whitespace errors. Record any external dependency deprecation warning without
misstating it as an application failure.

- [ ] **Step 5: Manually verify Streamlit Analyze**

Start the app with the documented command, submit the default matrix, and verify:

- the loading state completes;
- `h11`, `h21`, Euler, confidence bars, and Top-K-backed explanation data are present;
- no missing-model or old baseline warning appears;
- the Landscape page still opens and renders 7,868 points;
- the V4 ZIP modification time and size remain unchanged.

- [ ] **Step 6: Commit documentation and smoke coverage**

```bash
git add README.md tests/test_v4_real_artifact.py
git commit -m "test: verify real V4 inference activation"
```

---

## Final Self-Review Checklist

- [ ] Every approved design requirement maps to a task above.
- [ ] No task introduces query-point landscape rendering or Foundry work.
- [ ] PyTorch-free landscape imports are verified without the inference extra.
- [ ] The V4 backend uses every checkpoint and refuses a partial ensemble.
- [ ] Public prediction behavior is shared by Streamlit, API, and CLI.
- [ ] The default artifact changes to the real V4 ZIP without deleting legacy constants.
- [ ] Same-contract replacement weights require only a ZIP replacement.
- [ ] Unknown future architectures fail explicitly behind the backend factory.
- [ ] Real-payload smoke testing does not invent golden labels absent from the package.
- [ ] Full tests, Ruff, whitespace checks, and manual Streamlit verification are required before completion.
