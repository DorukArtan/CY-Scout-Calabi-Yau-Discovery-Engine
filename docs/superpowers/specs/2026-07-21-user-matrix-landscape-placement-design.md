# User Matrix Landscape Placement Design

**Date:** 2026-07-21
**Status:** Design approved; written spec pending user review

## Goal

After a successful Streamlit `Analyze` action, place the submitted matrix in the existing three-dimensional CICY feature landscape without running the V4 ensemble a second time. The page will retain all 7,868 known CICY reference points, draw the user matrix as a distinct query marker, and focus the Plotly camera toward the new position.

This is a visualization of learned features projected with PCA. It is not physical space, moduli space, a new catalog record, or mathematical proof.

## Confirmed Product Decisions

- Render the query landscape automatically on the prediction page, immediately below the Top-K cards.
- Keep all 7,868 catalog records in the scene.
- Run the V4 three-checkpoint ensemble exactly once per analysis.
- Project the ensemble's scaled 192-dimensional embedding with the PCA state stored in the same V4 ZIP.
- Expose only the resulting three coordinates to the UI; never serialize or display the raw embedding.
- Leave CLI and FastAPI behavior unchanged by default.
- Do not add nearest-neighbor lines, familiarity/OOD labels, or Foundry Local changes in this delivery.

## Existing Artifact Contract

The current `cy_scout_model_bundle_v4.zip` already contains the required members:

- `inference_reference.npz`, used by V4 inference;
- `landscape.npz`, used by the catalog landscape; and
- the three model checkpoint payloads.

The real `landscape.npz` contains:

- `reference_embeddings`: `(7868, 192)`;
- `reference_coordinates_3d`: `(7868, 3)`;
- `reference_group_ids`: `(7868,)`;
- `pca_components`: `(3, 192)`;
- `pca_mean`: `(192,)`; and
- `pca_explained_variance_ratio`: `(3,)`.

The landscape loader currently ignores `pca_components` and `pca_mean`. This feature will make both arrays required, validate their shape, numeric dtype, and finite values, freeze them with the rest of the bundle data, and expose them on `V4LandscapeBundle`.

## Architecture

### Optional prediction position

`predict()` will gain an optional keyword argument named `include_landscape_position`, defaulting to `False`.

- Existing CLI and FastAPI calls do not pass it, so they retain their current execution and serialized output.
- The Streamlit prediction page passes `True`.
- Invalid matrices, missing models, legacy joblib models, and V4 inference failures do not produce a position.

`PredictionResult` will expose an optional `landscape_position` object containing only finite `x`, `y`, and `z` floats. It will be stored as private application context with a read-only accessor rather than as a Pydantic schema field. It therefore does not appear in `model_dump()`, JSON output, or the FastAPI/OpenAPI schema. A parallel private `landscape_warning` accessor will carry a placement-only error to Streamlit without turning a successful prediction into a failure.

The inference output's raw and scaled embeddings remain internal NumPy arrays. Neither is added to `PredictionResult` or rendered in the UI.

### Pure projection service

A focused module under `cy_scout.landscape` will own the projection formula and validation. It will accept:

- one scaled query embedding with shape `(192,)`;
- PCA components with shape `(3, 192)`; and
- a PCA mean with shape `(192,)`.

It will reproduce `sklearn.decomposition.PCA.transform` for this non-whitened PCA:

```text
coordinate = (scaled_embedding - pca_mean) @ pca_components.T
```

The returned coordinate must have shape `(3,)` and contain only finite values. Projection code stays outside the PyTorch inference engine, preserving the existing inference/landscape separation.

### Prediction orchestration

When V4 inference succeeds and placement is requested, `predict()` will:

1. reuse `inference.scaled_embedding` from the completed ensemble run;
2. load the landscape data from the same resolved V4 ZIP used for inference;
3. project the scaled embedding through the pure landscape service; and
4. attach the resulting coordinate to the in-memory `PredictionResult`.

It will not call `infer()` again. A projection or landscape-loading failure sets `landscape_warning`, preserves h11, h21, Euler, confidence, and Top-K values, and allows the rest of the prediction page to render normally.

### Shared figure builder

The existing `build_landscape_figure()` function will accept an optional query-point value. When present, it will append two traces after the 7,868-record catalog trace and any existing catalog highlights:

1. a larger, translucent halo; and
2. an opaque coral `x` marker labeled `User matrix`.

The query trace hover text will contain only:

- `User matrix`;
- predicted h11;
- predicted h21; and
- predicted Euler value.

It will not assign a CICY ID or imply that the query belongs to the known catalog.

## Streamlit Experience

The prediction page will keep its existing validation, metrics, confidence bars, and dynamic Top-K cards. When `landscape_position` is available, it will then render a new `3D Landscape Position` section containing the full interactive Plotly scene.

The reference frame will be loaded through a Streamlit resource cache keyed by the resolved ZIP path, modification time, and file size. This prevents repeated parsing of the 7,868 reference records across analyses while still invalidating the cache if the artifact changes.

The prediction-page map will initially color the reference catalog by `h11`, matching the existing figure builder default. No additional landscape controls are introduced in this delivery. Users can orbit, pan, and zoom with Plotly's native controls.

If `landscape_warning` is present, the section will show a concise map-specific warning instead of a plot. The successful model results above it remain visible.

## Camera And Motion

The full catalog remains present in the figure. For a query result, the figure builder will calculate the query's normalized offset from the catalog coordinate midpoint and clamp the camera-center shift to a safe range so extreme points do not produce unusable framing.

The camera will use a slightly closer eye position than the catalog explorer and aim toward the query marker. The figure will use:

- a stable Streamlit chart key;
- a query-specific Plotly `uirevision`, so a new analysis can update the camera;
- a layout transition of approximately `600 ms`; and
- `cubic-in-out` easing.

The existing global reduced-motion CSS behavior remains authoritative for page-level entrance motion. Plotly remains fully interactive after the initial focus.

## Data Flow

```text
matrix
  -> deterministic validation
  -> one V4 three-checkpoint ensemble run
  -> scaled embedding (192, internal only)
  -> load PCA mean/components from the same V4 ZIP
  -> project to x/y/z
  -> PredictionResult.landscape_position (private in-memory context)
  -> cached 7,868-record catalog frame
  -> Plotly catalog trace + query halo + query marker
```

## Error Handling

- **Invalid matrix:** preserve current validation output; render no query landscape.
- **Missing or incompatible V4 model:** preserve current model warning; render no query landscape.
- **Legacy joblib model:** preserve the existing legacy prediction; report that V4 landscape placement is unavailable only when placement was requested.
- **Missing or incompatible landscape arrays:** preserve the successful V4 prediction and show a map-specific warning.
- **Invalid query embedding or non-finite projection:** preserve the successful prediction and show a map-specific warning.
- **Plot rendering problem:** do not suppress validation or prediction results.

No placement failure may silently substitute a different model, retrain a model, or change a predicted value.

## Testing And Verification

### Landscape bundle tests

- Load and freeze valid `(3, 192)` PCA components and `(192,)` PCA mean.
- Reject missing, wrong-shape, object-dtype, and non-finite PCA arrays.

### Projection tests

- Match the explicit NumPy PCA formula for a known embedding.
- Verify the result has shape `(3,)` and finite float values.
- Reject wrong-width and non-finite query embeddings.

### Prediction tests

- Prove `include_landscape_position=False` does not load landscape data.
- Prove `include_landscape_position=True` reuses the single inference output and calls `infer()` exactly once.
- Verify only the scaled embedding is projected.
- Verify placement failure preserves h11, h21, Euler, confidence, and Top-K results.
- Verify serialized `PredictionResult` output remains unchanged.

### Plot tests

- Preserve the complete reference trace.
- Add the query halo and coral `x` marker above the catalog.
- Verify the query hover text contains predictions but no CICY ID.
- Verify the camera is finite, bounded, query-focused, and uses the requested transition.
- Preserve all existing catalog search and selected-record behavior.

### Streamlit and visual verification

- Verify the page requests landscape placement once and renders the map below Top-K.
- Verify a map-only warning does not remove prediction cards.
- Run the complete automated suite and Ruff.
- Launch the real V4 ZIP in the inference environment, analyze `[[5]]`, and visually confirm all 7,868 reference points, the distinct query marker, hover content, camera focus, and continued Plotly interaction.

## Out Of Scope

- Nearest embedding neighbors or connecting lines
- Familiarity, p90/p99, or OOD classifications
- Hodge-pair fallback integration on the prediction page
- Foundry Local changes
- New API or CLI landscape output
- Model retraining, weight changes, or a new artifact version
- Replacing the dedicated CICY Landscape explorer

## Acceptance Criteria

- A successful Streamlit V4 analysis renders the full catalog and one distinct user query marker on the same page.
- The ensemble runs exactly once.
- The query coordinate matches the V4 ZIP's exported PCA transform.
- The camera focuses toward the query with a smooth transition while the scene remains interactive.
- Raw and scaled 192-dimensional embeddings are not serialized or displayed.
- Placement failure does not remove or alter successful prediction results.
- Existing CLI, FastAPI, catalog explorer, and prediction outputs remain compatible.
