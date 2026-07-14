# Hybrid Colab Training Notebook V3 Design

Date: 2026-07-14

## Goal

Replace the current lossy Extra Trees training workflow with one standalone Google
Colab notebook that compares a stronger structural scikit-learn pipeline with a
permutation-invariant neural model. The notebook will select a winner without using
the test split for model choice and will export a portable version 3 model package for
the later local Streamlit, landscape, and explanation work.

The primary selection objective is exact joint `(h11, h21)` accuracy. Individual
accuracy, mean absolute error, tolerance accuracy, class coverage, and familiarity
measurements remain mandatory diagnostics so a superficially improved joint score
cannot hide broadly worse predictions.

## Motivation

The current version 2 notebook maps 7,868 records to only 1,117 distinct engineered
feature vectors. Its aggregate row sums, column sums, degree histogram, rank, and norm
therefore make many distinct configuration matrices indistinguishable before model
training begins. The resulting held-out test metrics are approximately:

- `h11` accuracy: 0.663
- `h21` accuracy: 0.164
- Joint pair accuracy: 0.136
- `h11` MAE: 0.757
- `h21` MAE: 3.986

Adding more rows to the same feature representation would not repair this information
loss. The clean dataset already contains 7,868 classical CICY threefold records, so
this iteration changes the representation and learning method while keeping the
scientific domain fixed.

## Scope

The implementation will:

- Update only `notebooks/cy_scout_colab_training.ipynb` and notebook-focused tests or
  documentation required by its new contract.
- Keep the notebook standalone: it will not clone or install this repository.
- Continue loading `cy_scout_cicy3_dataset.zip` from Google Drive.
- Preserve the validated clean archive member and redundancy-safe split strategy.
- Reproduce the existing version 2 Extra Trees model as a measured baseline.
- Train structural scikit-learn candidates and one permutation-invariant bipartite
  neural candidate.
- Select the winner from validation results using a deterministic rule.
- Evaluate the locked winner on the test split.
- Export a version 3 model package, metrics report, and split manifest.
- Produce a 3D reference landscape and group-safe familiarity thresholds for later
  application integration.

Out of scope:

- Adding gCICY, quotient, toric, Kreuzer-Skarke, or other Calabi-Yau datasets.
- Modifying the Streamlit application or the local version 2 bundle loader in this
  notebook-first step.
- Deploying to Azure or integrating Foundry Local.
- Claiming mathematical proof, discovery, or reliable extrapolation to arbitrary
  matrices.
- Replacing the single notebook with a multi-notebook pipeline.

## Alternatives Considered

### Structural scikit-learn only

This is the smallest compatibility change and remains fast on Colab CPU. It is kept as
a serious candidate, but engineered fixed-width descriptors can still discard matrix
relationships and may impose another performance ceiling.

### Neural model only

A bipartite message-passing model matches the matrix structure and naturally ignores
row and column ordering. Using it alone would remove a dependable fallback and make it
harder to distinguish a representation improvement from a training failure.

### Hybrid benchmark

The selected design trains both families under the same split and evaluation code.
This costs additional Colab runtime but lowers project risk: the neural candidate must
earn promotion against an improved conventional model, and either family can become
the exported winner.

## Data And Split Contract

The input archive, expected SHA-256, archive member, schema checks, CICY dimension
check, Euler consistency check, and Drive copy behavior remain unchanged from the
standalone Colab design.

The notebook will continue using deterministic 70/15/15 train, validation, and test
splits with seed 42. Connected components formed from nonzero `redun` references are
indivisible. It will verify that record IDs, exact matrices, and redundancy groups do
not cross split boundaries and that every evaluated marginal target class appears in
training.

Redundant configurations remain useful training views, but no large redundancy group
may dominate optimization. Every classical candidate receives inverse-group-size
`sample_weight` values. The neural loss applies the same weighting per example.

The split manifest remains the authoritative record of assigned IDs. Model selection
uses only training and validation data. Test metrics are computed only after the
candidate, hyperparameters, checkpoint, and prediction conversion rules are frozen.

## Notebook Flow

The notebook remains a linear Run All workflow:

1. Install `numpy>=2,<3`, `pandas>=2,<4`, `scikit-learn>=1.6,<2`, and
   `joblib>=1.4,<2`; use Colab's `torch>=2.4,<3`; then record exact resolved versions.
2. Mount Drive and define editable input/output paths in one configuration cell.
3. Copy, hash, load, and validate the dataset archive.
4. Build or verify the deterministic redundancy-safe split.
5. Fit all preprocessing state from training data only.
6. Measure feature collision counts for the legacy and structural representations.
7. Train and evaluate the legacy Extra Trees baseline on validation data.
8. Train a bounded set of structural scikit-learn candidates.
9. Train the bipartite neural candidate with early stopping.
10. Apply the deterministic validation selection rule.
11. Lock the winner and evaluate it on the test split.
12. Build reference embeddings, 3D coordinates, and familiarity thresholds without
    changing the locked model weights.
13. Export the version 3 package and JSON reports to Google Drive.

A missing GPU will not abort the notebook. The neural candidate will run on CPU with
a visible warning that training can take longer. Dataset, validation, or export errors
will stop execution rather than silently falling back to toy data.

## Legacy Baseline

The current 53-feature representation and separate 500-tree
`ExtraTreesClassifier` estimators for `h11` and `h21` will be retained inside the
notebook only as the version 2 reference. It will use the same split and metric
functions as all new candidates. This baseline is a promotion comparator and is never
selected as the version 3 model.

## Structural scikit-learn Representation

The fixed-width structural representation will concatenate:

- The existing scalar, shape, sum, sparsity, rank, norm, ambient-dimension, and degree
  histogram features.
- Singular values padded to the training maximum rank.
- Sorted row signatures containing row sum, nonzero count, squared norm, maximum
  entry, and sorted row-entry values.
- Sorted column signatures containing column sum, nonzero count, squared norm,
  maximum entry, and sorted column-entry values.
- Sorted upper-triangle values from the row Gram matrix `Q Q^T`.
- Sorted upper-triangle values from the column Gram matrix `Q^T Q`.

Each variable-length block is padded to training-derived maximum dimensions and
records those dimensions in the feature specification. Sorting makes these
descriptors invariant to row and column permutations; the Gram blocks retain more
pairwise interaction information than the version 2 summaries. The notebook will
report the number and size of remaining feature collisions rather than assuming the
representation is unique.

The bounded classical benchmark will include:

- Separate `ExtraTreesClassifier` estimators for the two targets.
- Separate `ExtraTreesRegressor` estimators whose outputs are mapped to the nearest
  target value observed in training.
- Two classifier configurations: 400 trees with leaf size 1, square-root feature
  sampling, and no class weighting; and 400 trees with leaf size 2, 75% feature
  sampling, and balanced class weighting.
- Two regressor configurations: 400 trees with leaf size 1 and 75% feature sampling;
  and 400 trees with leaf size 2 and all features.

All estimators use seed 42 and all CPU cores. This fixed four-configuration benchmark
does not perform an open-ended search. All preprocessing and legal target-value
mappings are fitted from training data only.

## Bipartite Neural Representation

The neural candidate treats a configuration matrix as a weighted bipartite graph:

- Row nodes represent projective ambient-space factors.
- Column nodes represent defining polynomials.
- A matrix entry is the weight of the corresponding row-column edge.

Matrices are padded to the training maximum of 12 rows and 15 columns with explicit
masks; padding is never treated as a real node. Initial row and column descriptors
contain local sums, nonzero counts, squared norms, maxima, dimensions, and node-type
information. Shared neural layers project those descriptors to hidden embeddings.

Three rounds of weighted message passing alternate between rows and columns. Each
round uses shared weights, symmetrically degree-normalized matrix weights
`Q_ij / sqrt(row_sum_i * col_sum_j)`, residual updates, layer normalization, and
dropout. Zero padding is handled with masked, zero-safe denominators. Masked mean and
maximum pooling over both node types produce a graph embedding. Two classification
heads predict the 17 observed `h11` classes and 64 observed `h21` classes.

Because node updates share parameters and final pooling is symmetric, row and column
permutations cannot change the mathematical prediction. Random row and column
permutations during training provide augmentation and a direct invariance test.

Training uses:

- Fixed Python, NumPy, and PyTorch seeds.
- Inverse-square-root class-frequency weighting to reduce rare-class neglect without
  the instability of full inverse-frequency weighting.
- Inverse redundancy-group-size sample weighting.
- AdamW optimization, gradient clipping, and a fixed maximum epoch count.
- Early stopping and checkpoint selection based on validation joint accuracy, with
  validation loss and MAE as deterministic tie-breakers.

The single predefined neural configuration uses hidden width 128, three message
rounds, dropout 0.20, batch size 128, learning rate 0.001, weight decay 0.0001,
gradient norm clipping at 1.0, a 200-epoch cap, and early-stopping patience of 20
epochs. These values are declared in the notebook configuration cell and recorded in
exported metrics; there is no test-informed neural search.

## Evaluation And Selection

Every candidate will report, for validation and the locked winner on test:

- `h11` exact accuracy and MAE.
- `h21` exact accuracy and MAE.
- Exact joint `(h11, h21)` accuracy.
- Per-target accuracy within +/-1, +/-2, and +/-5.
- Macro F1 for each target as a rare-class diagnostic.
- Prediction and label distributions.

Candidate selection is lexicographic:

1. Highest validation joint pair accuracy.
2. If candidates are within 0.5 percentage points, highest mean individual exact
   accuracy.
3. If still tied, lowest sum of range-normalized `h11` and `h21` MAE.
4. If still tied, prefer the smaller and simpler scikit-learn artifact.

A new candidate is marked `promoted` only if it beats the legacy baseline in
validation joint accuracy and neither target MAE is more than 5% worse than the
baseline. If no candidate qualifies, the notebook will still export the best result
with status `experimental_not_promoted`; it will not describe the model as improved.
The user will decide whether the final held-out performance is sufficient before the
local application is changed.

## Confidence And Familiarity

Prediction probability is model confidence, not mathematical certainty. Classifiers
use their normalized class probabilities; the neural model uses softmax probabilities.
Regression candidates use tree-to-tree prediction dispersion and must not present it
as a calibrated probability.

Familiarity is separate from prediction confidence. For every reference record, the
notebook will calculate the distance to its nearest record belonging to a different
redundancy group, then store the 90th and 99th percentiles of those distances. A query
may still search all reference records. This group-excluded calibration avoids the
zero-distance failure caused by duplicate or redundant vectors in the version 2
package without choosing an arbitrary group representative.

## Landscape

If the neural model wins, the pooled graph embedding is the landscape representation.
If a scikit-learn model wins, the standardized structural feature vector is used.
The notebook fits a three-component PCA projection and stores 3D coordinates for all
7,868 reference records together with explained variance and reference metadata.

PCA is a visual positioning tool only. Distance calculations use the full selected
representation, not the lossy three-dimensional projection.

## Version 3 Artifact Contract

The notebook will write:

```text
cy_scout_model_bundle_v3.zip
metrics.json
split_manifest.json
```

The ZIP package will contain a plain JSON manifest, the selected model payload,
preprocessing metadata, class mappings, reference records, reference embeddings,
3D coordinates, PCA state, and familiarity thresholds. The manifest will record:

- Artifact version and selected model type.
- Dataset hash, archive member, split seed, and promotion status.
- Exact library versions and neural architecture configuration.
- Feature or matrix-padding specification.
- Target class mappings and prediction conversion rules.
- Checksums for package members.

The selected model payload is a compressed joblib file for a scikit-learn winner or a
PyTorch state dictionary for a neural winner. Notebook-defined class instances will
not be serialized. The later local integration step will implement the corresponding
version 3 loader and model architecture before this package is used by Streamlit.

`metrics.json` will include legacy, candidate, selected validation, and final test
results plus training histories and collision diagnostics. `split_manifest.json` will
retain exact record assignments and redundancy group metadata.

## Testing And Verification

Repository tests will verify that the notebook:

- Remains valid notebook JSON and the only training notebook.
- Does not clone GitHub or install the local CY-Scout package.
- Contains the required dataset validation and redundancy-safe split assertions.
- Contains both structural scikit-learn and bipartite neural candidates.
- Contains permutation-invariance checks for structural features and neural outputs.
- Uses validation for selection and performs test evaluation only after winner lock.
- Exports all three version 3 output filenames and records dependency versions.

Implementation verification will not execute full Colab training locally. Repository
tests will parse every Python code cell after excluding Colab magics and will execute
the extracted pure feature and permutation checks on small synthetic matrices. The
user will run the completed notebook in Colab; its generated metrics are the evidence
used to decide whether to proceed with local version 3 integration.

## Risks And Mitigations

- **Neural model does not beat classical ML:** Keep both model families and promote
  only the measured validation winner.
- **Small or imbalanced target classes cause overfitting:** Use group-safe splits,
  moderate class weighting, dropout, early stopping, macro F1 diagnostics, and no
  broad hyperparameter search.
- **Row or column order leaks into predictions:** Use symmetric message passing and
  pooling, invariant structural descriptors, random permutation augmentation, and
  explicit permutation tests.
- **Validation overfitting:** Bound the candidate set in advance and keep test labels
  untouched until the winner is locked.
- **Another feature-collision ceiling:** Export collision counts and retain the neural
  graph representation as the structure-preserving candidate.
- **Artifact incompatibility:** Record exact dependencies, serialize state rather than
  notebook-defined objects, version the contract, and defer local loader changes until
  after training.
- **Misleading uncertainty:** Separate model confidence from representation-space
  familiarity and label both as empirical estimates.
- **Scientific overclaim:** Describe outputs as estimates on the known classical CICY
  dataset and never as proofs or guaranteed new geometries.
