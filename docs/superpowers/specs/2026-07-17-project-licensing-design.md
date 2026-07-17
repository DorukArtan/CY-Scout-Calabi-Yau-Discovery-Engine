# CY-Scout Project Licensing Design

Date: 2026-07-17
Status: Approved for implementation

## Goal

Make Mehmet Doruk Artan's authorship and copyright ownership explicit while keeping
CY-Scout reusable as open-source research software. Apply Apache License 2.0 to the
repository's original software and documentation without claiming ownership of the
external CICY dataset.

## Decisions

- Use the unmodified Apache License 2.0 text in the repository-root `LICENSE` file.
- Identify `Mehmet Doruk Artan` as the copyright holder in `NOTICE` and as the primary
  author in `AUTHORS.md` and `CITATION.cff`.
- Add Apache-2.0 SPDX metadata and the author name to `pyproject.toml`.
- Add a README section that distinguishes legal license notices from the requested
  academic citation.
- Document model-artifact scope separately. Official CY-Scout model artifacts remain
  subject to Apache-2.0 for original CY-Scout material, but the license does not grant
  rights in third-party training data or third-party components.
- Document data provenance separately. The real CICY dataset is not distributed in
  the repository, and no license or redistribution permission is asserted for it
  until its authoritative upstream terms are recorded.
- Do not invent a DOI, ORCID, email address, institutional affiliation, dataset
  license, or dataset owner.
- Do not edit or re-export the currently modified Colab notebook as part of this
  documentation-only change.

## Files

### `LICENSE`

Contains the complete, verbatim Apache License 2.0 text.

### `NOTICE`

Contains the project name, copyright year, copyright holder, and a concise statement
that the file records attribution rather than changing the license terms.

### `AUTHORS.md`

Records Mehmet Doruk Artan as CY-Scout's original creator and primary author. Future
contributors retain authorship of their own contributions and remain visible through
version control unless the project later adopts a more detailed contributor policy.

### `CITATION.cff`

Provides GitHub-readable citation metadata for CY-Scout version 0.1.0. It uses the
repository URL and does not include an unissued DOI or unknown ORCID.

### `MODEL_LICENSE.md`

Explains how the repository license relates to model weights, embeddings, scalers,
PCA artifacts, manifests, and reports created by CY-Scout. It preserves third-party
rights and instructs redistributors to keep the license, notice, and model provenance
together with an artifact.

### `DATA_LICENSE.md`

States that the real dataset is external and excluded from the repository. It avoids
making unsupported licensing claims and requires users to obtain the data under its
authoritative upstream terms.

### `README.md` and `pyproject.toml`

Expose the license, author, citation, model scope, and data-scope documents from the
project's main entry points.

## Boundaries

Apache-2.0 permits use, modification, and redistribution, including commercial use.
It requires redistributed source and derivative works to retain applicable copyright
and attribution notices and requires modified files to be marked. It does not make
academic citation a separate license condition, so citation is requested through
`CITATION.cff` and the README rather than added as a custom restriction.

The license cannot prevent plagiarism by itself. Authorship evidence is strengthened
by consistent legal-name metadata, Git history, tagged releases, file hashes, and a
future Zenodo DOI. A DOI is added only after one has actually been issued.

## Verification

- Confirm the Apache license text matches the official 2.0 text.
- Parse `CITATION.cff` as YAML when a YAML parser is available; otherwise verify its
  required fields structurally.
- Build project metadata to confirm the SPDX license and author entries are valid.
- Run Ruff and the complete pytest suite without training or loading the real dataset.
- Inspect the final diff and verify that existing notebook/test modifications remain
  untouched.

## Success Criteria

- Repository hosting platforms identify the project as Apache-2.0.
- Mehmet Doruk Artan is consistently named as copyright holder and primary author.
- GitHub can expose a clear preferred citation from `CITATION.cff`.
- Users can distinguish repository code, CY-Scout model artifacts, and external data.
- No unsupported upstream-data, DOI, ORCID, affiliation, or ownership claim appears.
