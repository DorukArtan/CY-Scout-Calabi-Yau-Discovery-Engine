# Hybrid Colab Training Notebook V3 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one standalone Colab notebook that benchmarks structural Extra Trees models against a permutation-invariant bipartite neural network and exports the validation-selected winner as a version 3 package.

**Architecture:** The notebook keeps the existing Drive, archive validation, and redundancy-group split flow. It adds a permutation-invariant structural feature path for scikit-learn, a padded weighted bipartite message-passing path for PyTorch, shared evaluation and deterministic validation selection, then produces model-specific full-dimensional embeddings with a common PCA landscape and ZIP manifest.

**Tech Stack:** Jupyter notebook JSON, Python 3.11+, NumPy 2.x, pandas 2.x, scikit-learn 1.6+, joblib 1.4+, PyTorch 2.4+, pytest, Ruff.

## Global Constraints

- Work directly on `main`, as previously approved by the user.
- Keep exactly one notebook: `notebooks/cy_scout_colab_training.ipynb`.
- Do not clone GitHub or install CY-Scout in Colab.
- Read `cicy3folds_ml_clean_7868.jsonl` from the user's Drive ZIP and keep the expected SHA-256 check.
- Keep the deterministic seed-42 redundancy-safe 70/15/15 split and never use test labels for selection or fitting.
- Install `numpy>=2,<3`, `pandas>=2,<4`, `scikit-learn>=1.6,<2`, and `joblib>=1.4,<2`; use Colab's `torch>=2.4,<3`.
- Use exact joint `(h11, h21)` validation accuracy as the primary selection metric.
- Export `cy_scout_model_bundle_v3.zip`, `metrics.json`, and `split_manifest.json`.
- Do not modify the local Streamlit application or version 2 bundle loader in this plan.
- Treat predictions, confidence, familiarity, and 3D coordinates as empirical ML outputs, not mathematical proof.

---

### Task 1: Version 3 Notebook Contract Tests

**Files:**
- Modify: `tests/test_notebooks_exist.py`
- Test: `tests/test_notebooks_exist.py`

**Interfaces:**
- Consumes: notebook JSON at `notebooks/cy_scout_colab_training.ipynb`.
- Produces: `_notebook_data() -> dict`, `_notebook_source() -> str`, and static tests for the data, hybrid model, selection, landscape, and export contracts.

- [ ] **Step 1: Replace the version 2 export assertion with focused version 3 tests**

Add `_notebook_data()` and divide the current marker list into these tests:

```python
def _notebook_data() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def test_notebook_has_v3_data_and_split_contract():
    source = _notebook_source()
    required = [
        "drive.mount",
        "ZIP_PATH",
        "OUTPUT_DIR",
        "cicy3folds_ml_clean_7868.jsonl",
        "build_redundancy_groups",
        "make_group_safe_split",
        "group_id",
    ]
    for marker in required:
        assert marker in source


def test_notebook_has_hybrid_training_contract():
    source = _notebook_source()
    required = [
        "transform_structural_matrices",
        "ExtraTreesClassifier",
        "ExtraTreesRegressor",
        "class BipartiteCICYNet",
        "torch.optim.AdamW",
        "permutation_invariance",
    ]
    for marker in required:
        assert marker in source


def test_notebook_locks_validation_winner_before_test():
    source = _notebook_source()
    lock_position = source.index("winner_locked = True")
    test_position = source.index('evaluate_split("test"')
    assert lock_position < test_position


def test_notebook_has_v3_landscape_and_export_contract():
    source = _notebook_source()
    required = [
        "cy_scout_model_bundle_v3.zip",
        "metrics.json",
        "split_manifest.json",
        '"artifact_version": 3',
        "reference_embeddings",
        "reference_coordinates_3d",
        "different_group_neighbor_quantiles",
        "member_checksums",
    ]
    for marker in required:
        assert marker in source
```

Update `_notebook_source()` to call `_notebook_data()`. Add an AST syntax test that skips cells beginning with `%` and parses every other code cell.

- [ ] **Step 2: Run the focused contract tests and verify the old notebook fails**

Run: `pytest tests/test_notebooks_exist.py -q`

Expected: failures mention missing `transform_structural_matrices`, `BipartiteCICYNet`, and `cy_scout_model_bundle_v3.zip`; existing JSON and no-clone tests pass.

- [ ] **Step 3: Commit the failing contract tests**

```bash
git add tests/test_notebooks_exist.py
git commit -m "test: define hybrid Colab v3 contract"
```

---

### Task 2: Structural Data Representation

**Files:**
- Modify: `notebooks/cy_scout_colab_training.ipynb`
- Test: `tests/test_notebooks_exist.py`

**Interfaces:**
- Consumes: validated `records_df` and split frames containing `matrix`, `h11`, `h21`, and `group_id`.
- Produces: `fit_structural_feature_spec(matrices) -> dict`, `transform_structural_matrices(matrices, spec) -> np.ndarray`, `pad_matrices(matrices, spec) -> tuple[np.ndarray, np.ndarray, np.ndarray]`, and collision diagnostics.

- [ ] **Step 1: Replace the dependency and configuration cells**

Use one dependency cell with bounded versions and one configuration cell containing seed 42, the existing Drive paths/hash/member, neural constants `HIDDEN_WIDTH=128`, `MESSAGE_ROUNDS=3`, `DROPOUT=0.20`, `BATCH_SIZE=128`, `LEARNING_RATE=1e-3`, `WEIGHT_DECAY=1e-4`, `MAX_EPOCHS=200`, `PATIENCE=20`, and `GRADIENT_CLIP=1.0`.

- [ ] **Step 2: Preserve archive validation and group-safe splitting**

Move the current `sha256_file`, `load_clean_records`, `validate_records`, `build_redundancy_groups`, and `make_group_safe_split` logic unchanged except for adding inverse group-size weights:

```python
group_sizes = train_df.groupby("group_id").size().astype(float)
train_df["sample_weight"] = train_df["group_id"].map(
    lambda group_id: 1.0 / group_sizes.loc[group_id]
)
train_df["sample_weight"] *= len(train_df) / train_df["sample_weight"].sum()
```

- [ ] **Step 3: Implement the structural feature specification and transform**

Create a training-fitted specification containing `max_rows`, `max_cols`, `max_degree`, and `max_rank`. For each matrix concatenate the legacy features, padded singular values, sorted padded row signatures, sorted padded column signatures, and sorted inclusive upper triangles of padded row and column Gram matrices. Use float64 for fitting and round only a copy to eight decimals for collision counting.

- [ ] **Step 4: Implement padded neural inputs**

`pad_matrices` returns float32 matrices shaped `(n, max_rows, max_cols)`, boolean row masks shaped `(n, max_rows)`, and boolean column masks shaped `(n, max_cols)`. Raise a clear `ValueError` when an input exceeds the fitted dimensions.

- [ ] **Step 5: Add structural permutation and collision checks**

Use one asymmetric synthetic matrix, permute its rows and columns with seed 42, and assert structural vectors are equal with `np.testing.assert_allclose`. Display legacy and structural unique-vector counts, duplicate-row counts, largest collision groups, and collision groups containing conflicting labels.

- [ ] **Step 6: Run the data/feature marker and syntax tests**

Run: `pytest tests/test_notebooks_exist.py::test_notebook_has_v3_data_and_split_contract tests/test_notebooks_exist.py::test_standalone_notebook_python_cells_parse -q`

Expected: both tests pass.

- [ ] **Step 7: Commit the structural notebook foundation**

```bash
git add notebooks/cy_scout_colab_training.ipynb
git commit -m "feat: add structural CICY notebook features"
```

---

### Task 3: Shared Metrics And Classical Candidates

**Files:**
- Modify: `notebooks/cy_scout_colab_training.ipynb`
- Test: `tests/test_notebooks_exist.py`

**Interfaces:**
- Consumes: legacy and structural train/validation feature matrices and split frames.
- Produces: `prediction_metrics(frame, h11_pred, h21_pred) -> dict`, `SklearnCandidate`, `sklearn_candidates: dict[str, SklearnCandidate]`, and `validation_results: dict[str, dict]`.

- [ ] **Step 1: Add shared prediction metrics**

Return exact accuracy, MAE, macro F1 with `zero_division=0`, joint pair accuracy, and tolerance accuracies at 1, 2, and 5 for each target. Store integer prediction and label histograms as string-keyed JSON mappings.

- [ ] **Step 2: Reproduce the legacy baseline**

Train the current two 500-tree balanced `ExtraTreesClassifier` estimators on legacy features with seed 42 and without the new group weights, so the comparator reproduces the version 2 training rule. Record validation metrics under `legacy_v2_extra_trees`. Apply group `sample_weight` only to the new structural candidates.

- [ ] **Step 3: Train the four fixed structural configurations**

Train two classifier pairs and two regressor pairs exactly as listed in the design. Map regressor outputs to the nearest legal training label independently for `h11` and `h21`. Store standard scikit-learn estimators plus model family, configuration, feature spec, class mappings, validation predictions, metrics, and serialized-size estimate in each `SklearnCandidate` entry.

- [ ] **Step 4: Display one validation comparison table**

Sort the table by joint pair accuracy descending, mean individual accuracy descending, normalized MAE ascending, and artifact size ascending. Do not read or evaluate the test split in this section.

- [ ] **Step 5: Run syntax and hybrid marker tests**

Run: `pytest tests/test_notebooks_exist.py::test_notebook_has_hybrid_training_contract tests/test_notebooks_exist.py::test_standalone_notebook_python_cells_parse -q`

Expected: the marker test still fails only for the not-yet-added `BipartiteCICYNet`; syntax passes.

- [ ] **Step 6: Commit classical benchmarking**

```bash
git add notebooks/cy_scout_colab_training.ipynb
git commit -m "feat: benchmark structural CICY estimators"
```

---

### Task 4: Permutation-Invariant Bipartite Neural Candidate

**Files:**
- Modify: `notebooks/cy_scout_colab_training.ipynb`
- Test: `tests/test_notebooks_exist.py`

**Interfaces:**
- Consumes: padded matrices/masks, encoded target classes, group sample weights, and neural constants.
- Produces: `BipartiteCICYNet`, `train_neural_candidate(...) -> tuple[dict, list[dict]]`, `predict_neural(...) -> dict`, and the `bipartite_neural` validation candidate.

- [ ] **Step 1: Add dataset and deterministic loader utilities**

Create a `torch.utils.data.Dataset` returning matrix, row mask, column mask, encoded `h11`, encoded `h21`, and sample weight tensors. Seed Python, NumPy, PyTorch CPU/CUDA, and DataLoader generators with 42.

- [ ] **Step 2: Implement `BipartiteCICYNet`**

Use separate shared row and column input projections, three residual message rounds with symmetric degree normalization, layer normalization, GELU, and dropout. Mask after every update. Concatenate masked mean and maximum pools for both node types, project to a 128-dimensional graph embedding, and return `h11_logits`, `h21_logits`, and `embedding`.

- [ ] **Step 3: Implement weighted training and early stopping**

Use inverse-square-root class weights, per-example group weights, two cross-entropy losses, AdamW, gradient clipping, and a 200-epoch cap. Save an in-memory cloned state dictionary whenever validation selection ordering improves. Stop after 20 epochs without improvement and restore the best state.

- [ ] **Step 4: Add prediction and permutation invariance verification**

Evaluate with `model.eval()` and `torch.no_grad()`. Before full training, run the initialized model on a synthetic matrix and a row/column-permuted copy and assert both logits and embedding agree within `rtol=1e-5, atol=1e-6`. Store the marker name `permutation_invariance` with the check result.

- [ ] **Step 5: Append neural validation metrics and training history**

Decode class indices to original integer Hodge values, call `prediction_metrics`, estimate state-dictionary bytes, and add `bipartite_neural` to the same comparison table.

- [ ] **Step 6: Run notebook contract and syntax tests**

Run: `pytest tests/test_notebooks_exist.py::test_notebook_has_hybrid_training_contract tests/test_notebooks_exist.py::test_standalone_notebook_python_cells_parse -q`

Expected: both tests pass without requiring PyTorch locally because repository tests parse notebook source rather than importing notebook dependencies.

- [ ] **Step 7: Commit the neural candidate**

```bash
git add notebooks/cy_scout_colab_training.ipynb
git commit -m "feat: add bipartite CICY neural candidate"
```

---

### Task 5: Deterministic Selection, Landscape, And V3 Export

**Files:**
- Modify: `notebooks/cy_scout_colab_training.ipynb`
- Test: `tests/test_notebooks_exist.py`

**Interfaces:**
- Consumes: legacy metrics, all new validation candidates, locked winning candidate, full reference records, and split manifest.
- Produces: `selected_candidate_name`, `promotion_status`, `reference_embeddings`, `reference_coordinates_3d`, `different_group_neighbor_quantiles`, `cy_scout_model_bundle_v3.zip`, `metrics.json`, and `split_manifest.json`.

- [ ] **Step 1: Implement the lexicographic selector and promotion guardrail**

Select only among new candidates. Treat joint scores within 0.005 as tied, then compare mean individual exact accuracy, normalized MAE, and estimated artifact size. Mark `promoted` only when validation joint accuracy beats the legacy baseline and neither target MAE exceeds 105% of baseline MAE; otherwise mark `experimental_not_promoted`. Set `winner_locked = True` immediately after storing the immutable selection record.

- [ ] **Step 2: Evaluate the locked winner on test once**

Dispatch prediction by model family and call `evaluate_split("test", ...)` only after asserting `winner_locked`. Store test metrics separately from candidate validation metrics and do not retrain or mutate winner state afterward.

- [ ] **Step 3: Build model-specific reference embeddings**

For a neural winner, use its 128-dimensional pooled graph embeddings. For a scikit-learn winner, standardize structural features fitted on training data. Convert embeddings to float32, fit PCA with three components, and store coordinates and explained-variance ratios.

- [ ] **Step 4: Calibrate group-excluded familiarity**

Fit nearest-neighbor search on full embeddings. For each record, scan neighbors until finding a different `group_id`; collect that distance and save `p90` and `p99` under `different_group_neighbor_quantiles`. Assert all distances are finite and `p99 >= p90 > 0`.

- [ ] **Step 5: Build the version 3 package in temporary storage**

Write `manifest.json`, a compressed `model.joblib` or `model_state.pt`, `preprocessing.json`, `reference_records.jsonl`, and compressed `landscape.npz`. Compute SHA-256 for every payload member, add them as `member_checksums` to the manifest, create `cy_scout_model_bundle_v3.zip`, and copy it to `OUTPUT_DIR` only after ZIP member and checksum verification succeeds.

- [ ] **Step 6: Write complete JSON reports**

`metrics.json` contains dependency versions, neural constants, legacy metrics, every candidate validation metric, selection ordering, promotion status, locked test metrics, collision diagnostics, PCA variance, familiarity thresholds, and neural history. `split_manifest.json` retains IDs, fractions, group IDs, and group sizes.

- [ ] **Step 7: Run the full notebook contract tests**

Run: `pytest tests/test_notebooks_exist.py -q`

Expected: all notebook tests pass.

- [ ] **Step 8: Commit selection and export**

```bash
git add notebooks/cy_scout_colab_training.ipynb
git commit -m "feat: export validation-selected CICY model v3"
```

---

### Task 6: User Guidance And Final Verification

**Files:**
- Modify: `README.md`
- Test: `tests/test_notebooks_exist.py`

**Interfaces:**
- Consumes: finalized notebook output filenames and promotion semantics.
- Produces: accurate Colab run instructions and repository-wide verification evidence.

- [ ] **Step 1: Update the Colab output guidance**

Replace `cy_scout_model_bundle.joblib` with `cy_scout_model_bundle_v3.zip`. Explain that Run all trains both candidate families, selects on validation, evaluates the locked winner on test, and labels non-improving output `experimental_not_promoted` in `metrics.json`. Keep the warning that local Streamlit/API integration follows after metrics review.

- [ ] **Step 2: Verify notebook JSON, Python cell syntax, tests, and lint**

Run: `python3 -m json.tool notebooks/cy_scout_colab_training.ipynb`

Expected: valid formatted JSON output and exit code 0.

Run: `pytest -q`

Expected: all repository tests pass.

Run: `ruff check .`

Expected: `All checks passed!`

Run: `git diff --check`

Expected: no output.

- [ ] **Step 3: Inspect the final diff and confirm unrelated files remain untouched**

Run: `git status --short`

Expected: only the two previously untracked local landscape documents remain outside commits; notebook, test, README, design, and plan work is committed.

- [ ] **Step 4: Commit documentation and plan completion**

```bash
git add README.md
git commit -m "docs: explain hybrid Colab training workflow"
```

- [ ] **Step 5: Hand the notebook to the user for Colab training**

Report the notebook path, the three expected output filenames, and the exact metrics fields needed for comparison. Do not claim model improvement until the user's generated `metrics.json` has been inspected.
