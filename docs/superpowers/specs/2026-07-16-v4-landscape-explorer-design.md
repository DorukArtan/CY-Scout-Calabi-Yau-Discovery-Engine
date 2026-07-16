# V4 CICY Landscape Explorer Design

Date: 2026-07-16
Status: Approved for implementation planning

## Goal

Add a dedicated Streamlit page that reads the completed version 4 model package and
shows the 7,868 known classical CICY records in an interactive three-dimensional
Plotly landscape. The first delivery is a catalog explorer: users can inspect the
known landscape, color it by Hodge or Euler values, search for an exact `(h11, h21)`
pair, and see the nearest known Hodge pairs when no exact pair exists.

This is the first stage of a staged product path. A later stage will load the V4
PyTorch ensemble, embed a user-provided configuration matrix, and place that query in
the same persistent Plotly scene.

## Product Decisions

- Use Plotly `Scatter3d` inside the existing Streamlit application.
- Add a separate `CICY Landscape` page; do not replace the current prediction page.
- Use a tabbed explorer with one persistent map. Tabs change controls and highlights,
  while the map, camera, and selected record remain stable.
- Stage 1 exposes `Landscape` and `Hodge Ara`. The `Matris Yerleştir` tab appears only
  after V4 inference support is implemented; no inactive placeholder tab is shipped.
- When an exact Hodge pair is absent, list the five nearest distinct catalog pairs and
  highlight the first three on the map.
- Call the view `CICY Feature Landscape — 3B PCA projeksiyonu`. Never describe it as
  physical space, moduli space, a discovery, or mathematical proof.

## Scope

### In scope for stage 1

- Read `artifacts/models/cy_scout_model_bundle_v4.zip` without extracting it into a
  permanent repository directory.
- Validate the ZIP, manifest, member checksums, artifact version and type, reference
  arrays, and record alignment.
- Combine the 7,868 stored coordinates with their reference metadata.
- Render one persistent WebGL-backed Plotly 3D scene.
- Color known points by `h11`, `h21`, or Euler value.
- Show CICY ID, Hodge values, Euler value, and matrix shape on hover.
- Support exact Hodge-pair lookup and deterministic nearest-pair fallback.
- Show one compact selected-record summary and a result table.
- Preserve the current CLI, API, validation, prediction, and Foundry behavior.

### Out of scope for stage 1

- Loading or executing the three PyTorch model state dictionaries.
- Predicting Hodge values for a new matrix.
- Producing a new embedding or 3D position for a new matrix.
- Editing the Colab notebook or retraining a model.
- Treating 3D distance as the model's full 192-dimensional familiarity distance.
- Foundry Local integration, Azure deployment, or a public hosted deployment.

## V4 Artifact Contract Used By The Explorer

The stage-1 loader consumes these existing ZIP members:

```text
manifest.json
landscape.npz
reference_records.jsonl
```

The manifest must declare:

- `artifact_version == 4`
- `artifact_type == "cy_scout_multitask_ensemble_landscape"`
- a SHA-256 checksum for `landscape.npz`
- a SHA-256 checksum for `reference_records.jsonl`

`landscape.npz` must provide:

- `reference_embeddings` with shape `(N, 192)`
- `reference_coordinates_3d` with shape `(N, 3)`
- `reference_group_ids` with shape `(N,)`
- `pca_explained_variance_ratio` with shape `(3,)`
- finite numeric values throughout the arrays used by the page

`reference_records.jsonl` must contain exactly `N` records in the same order, with a
unique nonempty `cicy_id` and integer `group_id`, `h11`, `h21`, and `euler` values plus
a two-element positive `matrix_shape`. The real package currently has `N = 7,868`.
The loader supports any positive `N` satisfying the same contract so synthetic tests
do not require the real scientific artifact.

The stage-1 loader never deserializes `.pt` members. This keeps the page usable
without PyTorch and avoids coupling a read-only visualization to model execution.

## Architecture

### V4 landscape loader

A focused module under `cy_scout.landscape` opens the ZIP, parses the JSON members,
checks the required member hashes, and reads the NumPy archive with pickle disabled.
It returns one immutable runtime object containing manifest metadata, reference
embeddings, coordinates, group IDs, PCA variance, and reference records.

The loader is independent of the existing version-2 joblib bundle loader. Stage 1
does not broaden the old loader to silently accept a structurally unrelated artifact.

### Catalog service

The catalog service converts validated reference data into a DataFrame with this
stable display shape:

```text
cicy_id, group_id, matrix_shape, h11, h21, euler, x, y, z
```

It owns exact Hodge-pair lookup, nearest distinct-pair selection, and selected-record
lookup. It does not build UI elements or Plotly figures.

### Plotly figure builder

A testable figure builder accepts the catalog frame, selected color field, highlighted
record sets, and optional selected record. It produces separate traces for:

1. all known reference records;
2. exact or nearest Hodge-pair highlights;
3. the selected record.

Trace identity and `uirevision` remain stable so Streamlit reruns can preserve the
camera. Color mappings, hover fields, labels, and the PCA disclaimer are defined in
this module rather than scattered through the page script.

### Streamlit page

The current entry point remains `src/cy_scout/app/streamlit_app.py`. A page next to
that entry point under `src/cy_scout/app/pages/` provides the new `CICY Landscape`
view through Streamlit's multipage convention.

Streamlit caches validated artifact data. The page manages only presentation state:
active tab, color field, Hodge query, highlighted record IDs, selected record, and a
stable Plotly key. Filtering never rereads the ZIP.

## Interaction And Data Flow

### Initial load

```text
V4 ZIP
  -> manifest and checksum validation
  -> pickle-free NumPy and JSONL parsing
  -> reference/coordinate alignment checks
  -> cached catalog frame
  -> Plotly base trace
  -> persistent 3D scene
```

The default view shows all known records and colors them by `h21`. Users may switch
the color field to `h11` or Euler. Hover shows CICY ID, Hodge values, Euler value, and
matrix shape. Clicking a point updates one compact selected-record summary without
replacing the map.

### Exact Hodge query

The user provides nonnegative integer `h11` and `h21` values. The observed catalog
ranges are displayed as guidance but are not input limits. When the pair exists, all
records with that exact pair are highlighted and listed.

### Nearest Hodge-pair fallback

If no exact pair exists, the service groups records by distinct `(h11, h21)` pair and
uses this distance:

```text
distance = abs(candidate_h11 - query_h11) + abs(candidate_h21 - query_h21)
```

Distinct pairs are sorted deterministically by `(distance, h11, h21)`. The first five
pairs appear in a table with deltas and record counts. Records belonging to the first
three pairs are highlighted with rank-specific symbols. The UI labels these as
`yakın katalog değerleri`; it does not describe them as model predictions or
embedding neighbors.

### Persistent scene behavior

`Landscape` and `Hodge Ara` share the same scene. Switching tabs or filters changes
control content and highlight traces but preserves the camera and selected record.
Stage 2 will add `Matris Yerleştir` as a third tab and a query trace without changing
the stage-1 scene contract.

## Error Handling

- Missing artifact: show the expected local path and exact V4 filename.
- Invalid ZIP, missing members, checksum mismatch, unknown version/type, malformed
  JSON/JSONL, object arrays, non-finite values, shape mismatch, or record misalignment:
  stop the visualization and show a precise compatibility message.
- Invalid Hodge input: require nonnegative integers and keep the previous valid scene.
- No exact Hodge pair: return nearest catalog pairs as a normal result, not an error.
- Plot construction or rendering failure: keep the selected/search result available as
  a table and display a nonfatal visualization error.
- Point-selection support unavailable in the resolved Streamlit/Plotly combination:
  keep hover details and provide a CICY ID selector as an accessible fallback.

No error path may mutate the model package, silently substitute toy data, or call the
model weights.

## Testing And Verification

Automated tests use a small synthetic V4 ZIP and cover:

- manifest version/type and required members;
- checksum success and rejection;
- pickle-disabled NPZ parsing;
- array shape, count, finite-value, and record-order validation;
- unique CICY IDs and `group_id` agreement;
- exact Hodge-pair results;
- no-match nearest-pair distance, distinct-pair grouping, tie ordering, top-five
  results, and top-three highlights;
- reference frame column order and coordinate alignment;
- Plotly base, highlight, and selected traces;
- color modes, hover fields, labels, `uirevision`, and projection disclaimer;
- missing/incompatible artifact messages;
- regression coverage for the existing API, CLI, prediction, validation, and version-2
  bundle behavior.

Verification runs the full test suite, Ruff, notebook JSON/cell parsing tests, and a
manual Streamlit visual check against the real V4 ZIP. It does not train a model,
load PyTorch, or download the real dataset.

## Expected Code Changes

Create or modify only focused stage-1 surfaces:

- `src/cy_scout/landscape/v4_bundle.py`
- `src/cy_scout/landscape/catalog.py`
- `src/cy_scout/landscape/__init__.py`
- `src/cy_scout/app/landscape_plot.py`
- `src/cy_scout/app/pages/1_CICY_Landscape.py`
- `src/cy_scout/config.py`
- `pyproject.toml`
- `README.md`
- synthetic V4 bundle, catalog, plot, and page-focused tests

The existing version-2 `models/bundle.py` remains intact until the later inference
integration deliberately replaces or generalizes it.

## Success Criteria

- The real V4 package renders exactly 7,868 catalog points.
- ZIP validation occurs once per cached artifact identity, not on every filter change.
- All three color modes render with correct hover metadata.
- Exact Hodge queries highlight every matching record.
- Missing Hodge pairs return five deterministic nearest pairs and highlight the first
  three without calling them predictions.
- Tab and filter changes preserve one Plotly scene and its camera state.
- A selected record remains inspectable in a compact summary.
- Artifact and plotting failures are explicit and nonfatal to the rest of Streamlit.
- The existing CY-Scout test suite remains green.

## Stage 2 Extension Boundary

Stage 2 will introduce a V4 inference loader, the notebook-matching neural
architecture, CPU-safe ensemble execution, matrix validation, embedding scaling,
PCA projection, full-embedding nearest neighbors, and familiarity thresholds. That
work will add a `Matris Yerleştir` tab and a distinct query marker to the same figure.
It will not change the meaning of stage-1 Hodge catalog search.
