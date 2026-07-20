# V4 Minimal Model Activation Design

## Goal

Activate the existing `cy_scout_model_bundle_v4.zip` in the current application.
When a valid CICY matrix reaches `cy_scout.models.predict.predict()`, the project
must run the three exported V4 checkpoints on CPU and return the ensemble `h11`,
`h21`, and Euler predictions.

## In Scope

1. Read the V4 ZIP without permanently extracting or modifying it.
2. Load the exported preprocessing data, inference reference data, and all three
   checkpoints in manifest order: seeds 42, 314, and 2718.
3. Recreate the exported V4 network, run all three checkpoints on CPU, average
   their probabilities and numeric heads, and apply the exported hybrid decoder.
4. Make the V4 ZIP the default model used by the existing public `predict()`
   function while preserving its `PredictionResult` interface.
5. Keep PyTorch optional: ordinary landscape usage must still import without it;
   live V4 inference must return a clear dependency error when it is missing.

## Explicitly Out of Scope

- Plotting a user query on the 3D landscape.
- Loading PCA coordinates, landscape reference coordinates, group identifiers,
  inter-group distances, or `reference_records.jsonl` for prediction.
- Foundry Local changes.
- Frontend or animation changes.
- Model retraining, fine-tuning, checkpoint conversion, or artifact mutation.
- Automatic CUDA or MPS device selection.

## Existing Changes to Keep

- The optional `inference = ["torch>=2.4,<3"]` dependency.
- The exact V4 PyTorch network definition.
- Pure NumPy padding, scaling, kNN, numeric likelihood, hybrid decoding, and
  Top-K helpers.
- ZIP/checksum validation and the inference metadata needed by those helpers.
- Focused tests and deterministic test fixtures for these retained behaviors.

## Existing Changes to Remove or Narrow

- Restore the pre-existing landscape loader instead of routing it through the
  new inference archive layer.
- Remove landscape-only members and arrays from the inference contract:
  `landscape.npz`, `reference_records.jsonl`, PCA state, reference 3D
  coordinates, group identifiers, and inter-group distances.
- Do not add any general backend framework beyond what is required to select
  the V4 ZIP and run it through `predict()`.

## Runtime Flow

1. `predict()` validates the user matrix with the existing validator.
2. If the selected model is a V4 ZIP, a cached V4 runtime loads its manifest,
   preprocessing data, inference reference arrays, and all checkpoint bytes.
3. The runtime pads the matrix, constructs the exact V4 network three times,
   safely restores one manifest-ordered checkpoint into each model, and uses CPU
   inference mode.
4. It averages the three models' class probabilities, ordinal values,
   regression values, and embeddings.
5. The exported kNN and hybrid formulas decode the final `h11`/`h21` pair.
6. `predict()` converts that result into the existing `PredictionResult`, keeps
   nearest-example behavior unchanged, and computes Euler as
   `2 * (h11 - h21)`.

## Error Behavior

- Missing V4 artifact: preserve the current structured missing-model response.
- Missing PyTorch: return a clear structured warning that installation requires
  `pip install -e ".[inference]"`; never fall back silently to the old baseline.
- Corrupt/incompatible ZIP or checkpoint: return a structured compatibility
  warning; never run a partial ensemble.
- Invalid matrix: preserve the current validation result and do not load models.

## Verification

- Focused tests cover three-checkpoint loading, manifest order, CPU execution,
  ensemble averaging, `predict()` routing, missing-PyTorch behavior, and corrupt
  checkpoint errors.
- The base test environment must remain usable without PyTorch.
- A smoke test must load the real V4 ZIP and run at least one valid matrix through
  the public `predict()` boundary.

