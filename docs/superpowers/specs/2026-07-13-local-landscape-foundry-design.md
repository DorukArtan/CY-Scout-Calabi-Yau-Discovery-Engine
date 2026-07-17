# Local CICY Landscape And Foundry Local Design

Date: 2026-07-13

## Goal

Extend CY-Scout so that a model trained in the standalone Google Colab notebook can
be used directly by the local Streamlit application. The application will validate
an entered CICY-style matrix, predict `h11` and `h21`, position the matrix inside an
interactive three-dimensional feature landscape of the 7,868 known CICY records,
show nearby known examples, and optionally ask Foundry Local to turn verified results
into a conservative Turkish explanation.

This phase is entirely local after training. It does not deploy the application,
model, data, or language model to Azure cloud services.

## Product Boundaries

In scope:

- Enhance the existing standalone Colab notebook to export one directly usable,
  versioned model and landscape bundle.
- Load that bundle in the local Python package without notebook-defined classes.
- Preserve deterministic matrix validation before all ML behavior.
- Add stable three-dimensional positioning and nearest-known-example retrieval.
- Build an immersive, rotatable Plotly view inside Streamlit.
- Use Foundry Local only as an optional natural-language explanation layer.
- Keep a deterministic explanation available when Foundry Local is absent or fails.

Out of scope:

- Azure Container Apps, Blob Storage, Azure Machine Learning, or any cloud endpoint.
- A repository-level real-data directory; the dataset remains in Google Drive.
- Training outside the single Colab notebook.
- Claiming that the feature landscape is moduli space, a physical space, or a proof.
- Letting an LLM alter predictions, confidence values, neighbors, or validation.
- Replacing the tabular Extra Trees baseline with a GNN in this phase.

## End-To-End Architecture

```text
Google Drive dataset ZIP
  -> standalone Colab notebook
  -> leakage-safe model training and evaluation
  -> portable cy_scout_model_bundle.joblib
  -> manual download to artifacts/models/
  -> local Streamlit application
       -> deterministic matrix validation
       -> tabular feature extraction
       -> h11/h21 prediction and uncertainty
       -> full-feature-space neighbor/OOD analysis
       -> PCA transform into the 3D CICY Feature Landscape
       -> Plotly visualization
       -> structured explanation evidence
       -> Foundry Local or deterministic fallback
```

Prediction, landscape positioning, and explanation are separate responsibilities.
The LLM receives only the result of the deterministic and ML layers.

## Colab Artifact Contract

The notebook will continue to train and evaluate the Extra Trees classifiers using
the existing redundancy-safe split. It will additionally build the landscape from
the matrix features of all 7,868 known records. The landscape is reference-only and
does not feed labels or test-set information back into classifier training or metric
calculation.

The plain-dictionary bundle will move to artifact version 2 and contain:

```text
artifact_version
artifact_type
dataset_sha256
archive_member
random_seed
library_versions
feature_spec
h11_model
h21_model
landscape_scaler
landscape_pca
reference_features_scaled
reference_coordinates_3d
reference_records
neighbor_distance_quantiles
evaluation_summary
```

`reference_records` will contain only the display and retrieval fields needed by the
local application: CICY ID, matrix shape, `h11`, `h21`, and Euler value. Arrays will
be stored as `float32` where precision permits to keep the bundle compact.

The notebook will fit the landscape scaler and three-component PCA on the full known
feature collection because the artifact defines a map of the complete known CICY
catalog. These objects are isolated from classifier training. A new matrix is placed
with the exact same feature specification, scaler, and PCA transform.

PCA is the first implementation because it is deterministic, supports transforming
new samples, ships with scikit-learn, and preserves a clear mapping contract. The UI
may be visually immersive, but it must label the projection as `CICY Feature
Landscape` and state that three-dimensional distances are illustrative projections.

## Bundle Loading And Compatibility

A dedicated loader will validate the artifact before inference. It will reject:

- Unknown artifact versions or types.
- Missing required keys.
- Non-finite arrays or arrays with incompatible dimensions.
- A mismatch between reference records, features, and coordinate counts.
- Models or transformers that do not expose the required prediction/transform API.

The configured default will become
`artifacts/models/cy_scout_model_bundle.joblib`, overridable with
`CY_SCOUT_BUNDLE_PATH`. Loading will be cached in Streamlit so the artifact is not
deserialized on every interaction. The original missing-artifact behavior remains
graceful and will point to the standalone Colab notebook and expected download path.

## Prediction And Landscape Services

The existing prediction orchestration will adapt the plain notebook bundle instead
of expecting a serialized `BaselineHodgeModel` instance. It will reuse the portable
feature transform contract from the notebook and produce the existing top-k class
probabilities, confidence values, entropy, and Euler result.

A new landscape service will:

1. Transform the validated matrix into the portable feature vector.
2. Scale it with `landscape_scaler`.
3. Transform it into three PCA coordinates.
4. Compute cosine or Euclidean neighbor distances in the full scaled feature space.
5. Return the requested nearest known CICY records with similarity scores.
6. Compare the nearest distance with saved reference quantiles to produce a
   conservative familiar/edge/outside status.

The out-of-distribution status will never be calculated from the three plotted PCA
coordinates. It is a heuristic warning about feature familiarity, not a mathematical
validity result.

The prediction schema will gain a compact landscape-position object containing the
three coordinates, familiarity status, nearest distance, and projection disclaimer.
The 7,868 reference coordinates remain a separate cached visualization payload and
will not be repeated in every API prediction response.

## Streamlit Experience

The Streamlit application will use a wide, work-focused layout:

- A compact input panel for matrix text, neighbor count, and explanation toggle.
- A dominant, stable-height Plotly `Scatter3d` landscape view.
- Controls to color known points by `h11`, `h21`, or Euler value.
- Hover details for CICY ID, Hodge values, Euler value, and matrix shape.
- A distinct marker for the entered geometry.
- Highlighted nearest neighbors and optional connecting line segments.
- Compact prediction, confidence, familiarity, and validation results.
- A nearest-example table and explanation section below or beside the plot.

The plot will use WebGL through Plotly, precomputed coordinates, and a single figure
update per analysis. The camera may rotate and zoom, but decorative animation must
not obscure point selection or cause layout shifts.

If the input exactly matches a known record, the interface will say so and highlight
that record. If it is valid but outside the familiar feature range, the point remains
visible and the UI shows a warning instead of suppressing the prediction.

## Foundry Local Explanation Contract

Foundry Local remains optional and local. The current OpenAI-compatible REST client
will be retained behind `FOUNDRY_LOCAL_BASE_URL` and `FOUNDRY_LOCAL_MODEL`; no Azure
subscription, cloud endpoint, or token-based service is required.

The explainer will receive a bounded evidence object rather than the complete raw
Pydantic dump. Evidence includes:

- Deterministic validation summary.
- Predicted `h11`, `h21`, Euler value, confidence, and entropy.
- Familiarity status and projection disclaimer.
- A small list of nearest CICY IDs, similarities, and known Hodge values.
- Existing warnings and the statement that the output is not proof.

The system prompt will require Turkish, short wording, explicit uncertainty, no
invented citations, no new numerical claims, and no description of the projection as
physical or moduli space. Temperature remains low and response length is bounded.

Invalid matrices will use deterministic validation text without calling the LLM.
Missing configuration, startup failure, timeout, malformed response, or runtime
failure will return the deterministic explanation and a nonfatal fallback status.
The rest of the application must work without Foundry Local installed.

## Error Handling

- Invalid input: show parsing or deterministic validation errors; do not predict.
- Missing bundle: show the Colab workflow and expected local artifact path.
- Incompatible bundle: stop inference with a precise compatibility message.
- Non-finite transform or projection: stop that analysis without crashing Streamlit.
- Foundry Local unavailable: show deterministic text and a small local-LLM notice.
- Plot rendering failure: preserve textual prediction and neighbor results.
- Exact known match: identify it explicitly rather than presenting it as a discovery.

All scientific messaging will distinguish deterministic checks, ML estimates,
feature-space similarity, and natural-language explanation.

## Expected Code Changes

- Update `notebooks/cy_scout_colab_training.ipynb` to export artifact version 2.
- Add a portable bundle loader and feature-transform adapter under `models/`.
- Add a focused landscape module for positioning and reference payload creation.
- Extend schemas without embedding all reference points in `PredictionResult`.
- Adapt prediction orchestration to the standalone bundle.
- Upgrade the Streamlit application and add Plotly as a runtime dependency.
- Narrow the Foundry prompt to structured evidence and expose fallback status.
- Update configuration, README, and tests.

The FastAPI and CLI entry points will retain their current behavior and consume the
same prediction service. They do not need to render or return the full landscape.

## Testing And Verification

Automated tests will cover:

- Artifact version, type, key, shape, and finite-value validation.
- Portable feature parity between notebook logic and package inference logic.
- Prediction from a small synthetic version-2 bundle.
- Stable three-coordinate transforms for new matrices.
- Nearest-neighbor ordering, exact-match behavior, and familiarity thresholds.
- Missing and incompatible artifact messages.
- Foundry Local evidence construction, successful mocked responses, and fallback.
- Deterministic handling of invalid matrices without an LLM call.
- Notebook JSON validity and required version-2 export markers.
- Existing CLI, API, matrix, loader, and repository-layout behavior.

Local verification will run the complete test suite and lint checks. It will not
execute real Colab training, download the CICY dataset, download a Foundry model, or
require a running Foundry Local process. The Streamlit interface will be run locally
and visually checked with a synthetic compatible bundle before completion.

## Risks And Mitigations

- Projection overclaim: use explicit feature-landscape labels and disclaimers.
- Notebook/package drift: define one versioned feature contract and add parity tests.
- Artifact incompatibility: validate before inference and record library versions.
- Misleading confidence: show entropy, neighbor familiarity, and model confidence as
  separate signals.
- LLM hallucination: provide bounded evidence, prohibit new claims, and keep the
  deterministic explanation as the source-of-truth fallback.
- Local hardware limits: use a small Foundry Local model and keep all non-LLM features
  functional when inference is slow or unavailable.
