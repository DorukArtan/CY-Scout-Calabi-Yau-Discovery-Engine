# V4 Model Release

The official CY-Scout V4 model is distributed separately from the Git history as
the GitHub Release asset `cy_scout_model_bundle_v4.zip`. The application downloads
that exact asset only over HTTPS and verifies its pinned SHA-256 checksum before
installation.

## Contents and Provenance

The package contains three CY-Scout neural-network checkpoints, preprocessing state,
inference reference arrays, a PCA landscape, and the derived reference records
needed for the interactive CICY catalog experience. Its internal manifest records
artifact version 4, model seeds `42`, `314`, and `2718`, member checksums, and the
training-input identifier and checksum.

The reference catalog is based on the standard CICY threefold configuration list.
Users of the release should cite the relevant scientific sources:

- [Oxford CICY list](https://www-thphys.physics.ox.ac.uk/projects/CalabiYau/cicylist/)
- [Virginia Tech CICY data and associated publication](https://www1.phys.vt.edu/cicydata/)

The Virginia Tech source specifically requests acknowledgement through its
associated publication. CY-Scout's Apache-2.0 license applies only to original
CY-Scout material to the extent its contributors hold the necessary rights; it does
not relicense third-party scientific data.

## Local Files That Are Not Published

The repository ignore rules intentionally exclude local `.env` files, virtual
environments, Foundry Local caches and models, raw training archives, generated
reports, and locally downloaded model ZIP files. Do not commit credentials, private
paths, or third-party model caches.

## Scientific Limitation

The V4 outputs are empirical machine-learning predictions. They are not
mathematical proofs and do not replace scientific validation.
