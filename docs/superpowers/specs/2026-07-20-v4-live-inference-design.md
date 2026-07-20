# V4 Live Inference Integration Design

Date: 2026-07-20
Status: Approved for implementation planning

## Goal

Activate the trained V4 PyTorch ensemble inside CY-Scout so a valid configuration
matrix submitted through Streamlit, the API, or the CLI produces the real V4 `h11`
and `h21` estimates, empirical confidence values, Top-K alternatives, and Euler
number. This stage validates the complete V4 model package and replaces the inactive
legacy prediction path without retraining or modifying model weights.

## Product Outcome

After this work, pressing **Analyze** on the main Streamlit page runs the three
checkpoints in `artifacts/models/cy_scout_model_bundle_v4.zip` and displays a real V4
result. The same matrix produces the same prediction through the API and CLI because
all three surfaces call one shared inference service.

The later matrix-placement stage will reuse the scaled 192-dimensional embedding
returned internally by this service. Adding the query point to the 3D landscape and
adding Foundry Local explanations are not part of this delivery.

## Confirmed Decisions

- Use the existing V4 ZIP; do not retrain or alter its weights.
- Execute all three checkpoints with seeds `42`, `314`, and `2718` as one ensemble.
- Keep V4 inference separate from the PyTorch-free landscape loader.
- Package PyTorch as an optional `inference` dependency.
- Use CPU as the default inference device.
- Preserve `predict()` as the public entry point used by Streamlit, API, and CLI.
- Use a versioned inference-backend boundary so future V5/V6 architectures do not
  require frontend, API, CLI, or Foundry rewrites.
- Do not silently fall back to the legacy baseline, a partial ensemble, or toy data.
- Preserve the existing scientific language: outputs are empirical ML estimates and
  are not mathematical proof.

## Scope

### In scope

- Validate all required V4 ZIP members and all declared SHA-256 checksums.
- Validate manifest, preprocessing, reference-array, and checkpoint compatibility.
- Port the notebook's exact `BipartiteCICYNetV4` architecture to production code.
- Load the three state dictionaries safely on CPU.
- Match notebook padding, masks, forward pass, ensemble averaging, kNN contribution,
  numeric likelihoods, pair bonus, and hybrid decoding.
- Produce internal raw and scaled 192-dimensional embeddings for later landscape use.
- Convert V4 outputs into the existing public prediction schema.
- Make the real V4 ZIP the default live inference artifact.
- Provide explicit missing dependency, missing artifact, incompatible artifact, and
  unsupported-input behavior.
- Add focused unit, integration, and real-artifact smoke tests.
- Document the base and full-inference installation commands.

### Out of scope

- Retraining, fine-tuning, or changing V4 weights.
- Changing V4 accuracy metrics or claiming new evaluation results.
- Rendering a user query point in the 3D landscape.
- Familiarity labels and `p90`/`p99` UI for a user query.
- Foundry Local installation or explanation changes.
- ONNX, TorchScript, CUDA, or MPS optimization.
- Changing the catalog Hodge-search semantics.
- Public hosting or Azure deployment.

## Existing V4 Artifact

The real ZIP contains exactly these payloads:

```text
inference_reference.npz
landscape.npz
manifest.json
model_state_seed_2718.pt
model_state_seed_314.pt
model_state_seed_42.pt
preprocessing.json
reference_records.jsonl
```

The manifest declares:

- `artifact_version == 4`
- `artifact_type == "cy_scout_multitask_ensemble_landscape"`
- `v4_status == "promoted_over_v3"`
- ensemble seeds `[42, 314, 2718]`
- a checksum for every payload member

The production loader treats member names, seed order, model payload names, and
checksums as contract data rather than reconstructing them from assumptions.

## Dependency Strategy

The base project remains installable without PyTorch:

```bash
pip install -e .
```

The complete prediction runtime uses an optional extra:

```bash
pip install -e ".[inference]"
```

The `inference` extra pins the supported major range to `torch>=2.4,<3`, matching the
training notebook contract. PyTorch imports stay inside inference-specific modules or
lazy-loading boundaries. Importing the landscape page, validation code, schemas, API
module, or package root must not require PyTorch.

When the V4 artifact exists but PyTorch is absent, prediction returns an explicit
missing-inference-dependency warning. It does not crash the application or affect the
catalog landscape.

## Architecture

### Stable public prediction boundary

`cy_scout.models.predict.predict()` remains the single public entry point. It owns
matrix validation and converts a backend result into `PredictionResult`. Streamlit,
FastAPI, and the CLI continue to call this function.

The public layer does not instantiate neural modules or implement V4 formulas. That
keeps presentation and transport code independent of the current model architecture.

### Versioned backend selection

A focused backend factory inspects the artifact envelope and selects a compatible
backend from `(artifact_version, artifact_type)`. This delivery registers only the V4
PyTorch backend. Unknown versions and types return a compatibility error rather than
being guessed or passed to the V2 joblib loader.

A future model with the same V4 contract is a drop-in ZIP replacement. A future model
with a different architecture receives a new versioned backend while retaining the
same public prediction boundary.

### Shared V4 archive validation

A PyTorch-free archive module validates the ZIP envelope:

- safe, unique member names;
- required members;
- UTF-8 JSON manifest;
- artifact version and type;
- model payload and seed alignment;
- a valid checksum entry for every required member;
- the SHA-256 value of every required member.

The existing landscape loader reuses this envelope validation while continuing to
deserialize only JSON and pickle-free NumPy members. It never imports or executes
PyTorch.

### V4 network module

The production network implementation mirrors the notebook classes:

- `EdgeAwareMessageRound`
- `BipartiteCICYNetV4`
- masked mean and maximum pooling

Architecture values come from `preprocessing.json` and are checked against checkpoint
metadata:

```text
hidden_width = 192
message_rounds = 4
dropout = 0.2
max_degree = 5
```

The output heads retain their notebook meanings:

- 17-class `h11` logits;
- 64-class `h21` logits;
- 63 ordinal `h21` logits;
- one normalized `h21` regression value;
- a 192-dimensional embedding.

### V4 bundle loader

The inference loader consumes the validated archive and returns an immutable runtime
bundle containing:

- preprocessing and architecture metadata;
- ordered `h11` and `h21` class arrays;
- selected hybrid-blend configuration;
- numeric sigma and pair-bonus matrix;
- training embeddings, training `h21` indices, and sample weights;
- embedding scaler mean and scale;
- PCA state needed by the later placement stage;
- the three CPU evaluation-mode neural modules;
- artifact identity and scientific notice.

Checkpoint loading uses the safest supported PyTorch weights-only mode. Each
checkpoint's seed, architecture, matrix specification, target classes, tensor keys,
and tensor shapes must agree with the ZIP metadata before the engine is exposed.

### V4 inference engine

The engine accepts one validated matrix and returns one internal inference result. It
runs deterministically on CPU under `torch.inference_mode()` with every network in
`eval()` mode. The engine is cached by resolved path, modification time, and file size
so model construction happens once per artifact identity.

The internal result contains:

- selected `h11` and `h21` values;
- averaged raw target probabilities;
- empirical confidence for each selected class;
- Top-K target alternatives;
- Euler number;
- raw ensemble embedding;
- scaled embedding;
- backend and artifact identity;
- scientific notice.

The two embeddings remain internal in this stage and are not serialized into the
public API response.

## Input Contract

The existing deterministic CICY validation runs before inference. An invalid matrix
does not import PyTorch or open the model ZIP.

A deterministically valid matrix must also satisfy the fitted V4 bounds:

```text
rows <= 12
columns <= 15
entries are finite nonnegative integers
entries <= 5
```

A matrix may be valid under the domain checks but outside the fitted V4 bounds. That
case is reported as `valid but unsupported by the V4 inference contract`; it is not
sent to a legacy model and is not clipped or truncated.

## Exact Inference Data Flow

### 1. Padding and masks

The matrix is padded with zeros to `(12, 15)`. Separate boolean masks identify real
rows and real columns. Padding never represents a real graph node.

### 2. Three checkpoint forward passes

The padded tensor and masks pass through the seed `42`, `314`, and `2718` networks in
manifest order. Each pass returns both target heads, ordinal and regression outputs,
and an embedding.

### 3. Ensemble averaging

The engine averages corresponding outputs across all three checkpoints. No checkpoint
may be skipped. A missing or invalid checkpoint fails the whole V4 backend.

### 4. Embedding scaling and neighbors

The averaged embedding is standardized using `embedding_scaler_mean` and
`embedding_scaler_scale`. Euclidean nearest neighbors are computed against the stored
`(5508, 192)` scaled training embeddings.

The selected configuration uses five neighbors. Each neighbor contributes its stored
sample weight divided by `max(distance, 1e-4)` to its stored `h21` class. The result is
normalized into the kNN `h21` distribution.

### 5. Hybrid decoding

The decoder reproduces the exported blend:

```text
neighbor_count = 5
ordinal_weight = 0.50
regression_weight = 0.25
knn_weight = 0.25
pair_weight = 0.30
numeric_sigma = 1.5
```

The ordinal and regression values become numeric likelihoods over the exported `h21`
classes. The decoder combines the averaged neural probabilities, numeric likelihoods,
kNN distribution, and pair-bonus matrix in log space. The maximum joint `(h11, h21)`
score is the final prediction.

### 6. Public conversion

The public `PredictionResult` receives the decoded target values, empirical ensemble
confidence for the selected target classes, Top-K alternatives from the averaged
target probabilities, Euler `2 * (h11 - h21)`, uncertainty metrics, warnings, and the
existing optional explanation path.

Confidence is labeled as an empirical ensemble probability. It is not described as a
calibrated probability, mathematical certainty, or proof. The hybrid decoder may
select a class that is not the raw marginal argmax; confidence therefore uses the raw
ensemble probability at the class actually selected by the decoder.

## Error Handling

- **Missing ZIP:** preserve a valid-but-no-prediction result with the expected V4 path.
- **PyTorch absent:** show the exact `pip install -e ".[inference]"` command.
- **Invalid ZIP or checksum:** report an incompatible V4 artifact and do not load any
  checkpoint.
- **Unknown artifact version/type:** stop inference; never route it to the V2 loader.
- **Malformed preprocessing or arrays:** name the incompatible field, key, or shape.
- **Checkpoint mismatch:** name the checkpoint and conflicting metadata or tensor.
- **Partial ensemble:** fail the backend; never average only two checkpoints.
- **Invalid domain matrix:** return the existing validation result without inference.
- **Valid but out-of-bounds matrix:** return an unsupported-inference warning without
  clipping, truncation, or baseline fallback.
- **Numerical failure:** reject non-finite logits, probabilities, embeddings, scores,
  or zero/invalid scaler values.
- **Foundry unavailable:** preserve the existing deterministic explanation fallback;
  this behavior is unchanged by V4 activation.

No error path mutates the model package or silently substitutes a different model.

## Testing Strategy

Implementation follows test-driven development. Tests use small deterministic
synthetic V4 packages and checkpoints so normal test runs do not depend on the real
scientific artifact.

### Archive and metadata tests

- valid complete V4 archive;
- all required members and all checksums;
- unsafe or duplicate member names;
- manifest version/type;
- seed and model-payload alignment;
- preprocessing class counts, architecture, matrix bounds, blend values, sigma, and
  pair-bonus shape;
- inference-reference array names, shapes, dtypes, finite values, class-index bounds,
  nonnegative weights, and nonzero scaler values;
- landscape PCA state needed by the future placement stage.

### Network and preprocessing tests

- exact padding and mask layout;
- fitted-bound rejection;
- masked pooling;
- expected output shapes;
- row and column permutation invariance in evaluation mode;
- checkpoint metadata and state-dictionary compatibility.

### Engine tests

- all three checkpoints execute in manifest order;
- ensemble outputs are averaged exactly once;
- scaler transformation;
- inverse-distance weighted kNN probabilities;
- numeric likelihoods;
- exported hybrid formula and joint argmax;
- selected-class confidence and Top-K conversion;
- finite raw and scaled embeddings;
- CPU and evaluation/inference mode;
- deterministic repeated calls.

### Failure tests

- PyTorch missing;
- missing model artifact;
- corrupt ZIP and checksum mismatch;
- one missing or corrupt checkpoint;
- unknown backend version/type;
- invalid matrix;
- domain-valid but V4-unsupported shape or degree;
- non-finite intermediate output.

### Integration and regression tests

- Streamlit source continues to call the public `predict()` function;
- API and CLI use the same backend result;
- the existing missing-model behavior remains explicit;
- the PyTorch-free landscape still loads when the inference extra is absent;
- the real V4 package passes envelope and metadata validation;
- when PyTorch is installed, the real V4 package performs one finite CPU smoke
  inference without changing its files;
- the complete existing test suite and Ruff checks remain green.

The current V4 package does not include a golden matrix/output pair. This does not
block activation: notebook-matching formulas, deterministic synthetic checkpoints,
real checkpoint metadata validation, and a real-artifact smoke inference protect the
integration. A later model export may add golden inference fixtures without retraining
or changing this runtime interface.

## Expected Code Areas

Focused implementation will create or modify modules in these areas:

- shared V4 archive validation under `src/cy_scout/artifacts/`;
- V4 neural architecture, loader, backend, and engine under `src/cy_scout/models/`;
- public model-path configuration under `src/cy_scout/config.py`;
- public prediction adaptation under `src/cy_scout/models/predict.py`;
- optional inference dependency in `pyproject.toml`;
- installation and model-activation guidance in `README.md`;
- synthetic artifact/checkpoint factories and focused tests under `tests/`.

The implementation will not refactor unrelated UI, landscape, Foundry, API, or CLI
code.

## Success Criteria

- A valid matrix submitted through Streamlit runs the real three-checkpoint V4
  ensemble and displays `h11`, `h21`, empirical confidences, alternatives, and Euler.
- API and CLI predictions route through the same V4 engine.
- The real V4 package validates all eight members and all declared checksums.
- PyTorch remains optional for catalog-only use.
- CPU is the deterministic default device.
- Missing dependencies and incompatible packages are explicit and nonfatal to the
  rest of the application.
- The existing landscape remains fully usable without PyTorch.
- Future same-contract weights are drop-in replacements; future architectures can be
  added behind the versioned backend boundary.
- No legacy baseline or partial ensemble is used silently.
- All automated tests and Ruff checks pass.
