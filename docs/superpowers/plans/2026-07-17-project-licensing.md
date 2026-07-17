# CY-Scout Project Licensing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Apply Apache-2.0 to CY-Scout's original work and make Mehmet Doruk Artan's authorship, preferred citation, model-artifact scope, and external-data boundary explicit.

**Architecture:** Repository-root legal and citation files are the authoritative records. `pyproject.toml` exposes machine-readable package metadata, while `README.md` links readers to the authoritative files and keeps code, model, and external-data rights separate.

**Tech Stack:** Apache License 2.0, Citation File Format 1.2.0, TOML/PEP 621 metadata, Markdown, pytest, Ruff.

## Global Constraints

- Use `Mehmet Doruk Artan` as the copyright holder and primary author.
- Apply Apache-2.0 only to original CY-Scout material and do not claim ownership of the external CICY dataset.
- Do not invent a DOI, ORCID, email address, institution, dataset license, or dataset owner.
- Do not make academic citation a custom Apache-2.0 license condition.
- Do not edit or re-export `notebooks/cy_scout_colab_training.ipynb`.
- Preserve all pre-existing user changes in the working tree.

---

### Task 1: Add repository licensing contract tests

**Files:**
- Modify: `tests/test_repository_layout.py`

**Interfaces:**
- Consumes: repository-root files and Python 3.11 `tomllib`.
- Produces: regression checks for legal files, author identity, citation metadata, and package license metadata.

- [ ] **Step 1: Add failing repository metadata tests**

Add imports and tests that assert:

```python
import tomllib


LEGAL_FILES = {
    "LICENSE",
    "NOTICE",
    "AUTHORS.md",
    "CITATION.cff",
    "MODEL_LICENSE.md",
    "DATA_LICENSE.md",
}


def test_repository_includes_licensing_and_citation_files():
    root = Path(__file__).resolve().parents[1]
    assert LEGAL_FILES <= {path.name for path in root.iterdir() if path.is_file()}


def test_project_metadata_identifies_license_and_author():
    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = metadata["project"]
    assert project["license"] == "Apache-2.0"
    assert project["authors"] == [{"name": "Mehmet Doruk Artan"}]


def test_citation_identifies_project_and_primary_author():
    root = Path(__file__).resolve().parents[1]
    citation = (root / "CITATION.cff").read_text(encoding="utf-8")
    assert 'title: "CY-Scout"' in citation
    assert 'version: "0.1.0"' in citation
    assert 'given-names: "Mehmet Doruk"' in citation
    assert 'family-names: "Artan"' in citation
    assert "doi:" not in citation.lower()
```

- [ ] **Step 2: Run focused tests and confirm the new contract fails**

Run: `pytest tests/test_repository_layout.py -v`

Expected: existing layout tests pass and the new tests fail because the legal files and metadata are not present.

- [ ] **Step 3: Keep the failing test change uncommitted until Tasks 2 and 3 satisfy it**

Review: `git diff -- tests/test_repository_layout.py`

Expected: only the licensing-contract tests and required import changes appear.

---

### Task 2: Add authoritative legal, authorship, citation, model, and data files

**Files:**
- Create: `LICENSE`
- Create: `NOTICE`
- Create: `AUTHORS.md`
- Create: `CITATION.cff`
- Create: `MODEL_LICENSE.md`
- Create: `DATA_LICENSE.md`

**Interfaces:**
- Consumes: project name `CY-Scout`, version `0.1.0`, repository URL `https://github.com/DorukArtan/CY-Scout-Calabi-Yau-Discovery-Engine`, and author `Mehmet Doruk Artan`.
- Produces: authoritative human-readable and machine-readable licensing and citation records.

- [ ] **Step 1: Add the official Apache License 2.0 text**

Create `LICENSE` from the complete, unmodified plain-text license published at
`https://www.apache.org/licenses/LICENSE-2.0.txt`. It must begin with:

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/
```

It must end with the complete Appendix boilerplate whose final line is:

```text
   limitations under the License.
```

- [ ] **Step 2: Add the attribution notice**

Create `NOTICE` with:

```text
CY-Scout
Copyright 2026 Mehmet Doruk Artan

This product includes software and documentation developed for the CY-Scout project.
This NOTICE file records attribution information and does not modify the terms of the
Apache License, Version 2.0.
```

- [ ] **Step 3: Add the authorship record**

Create `AUTHORS.md` with:

```markdown
# Authors

CY-Scout was created and is primarily authored by **Mehmet Doruk Artan**
([GitHub: DorukArtan](https://github.com/DorukArtan)).

Additional contributions remain attributable to their respective authors through the
repository's version-control history.
```

- [ ] **Step 4: Add GitHub-readable citation metadata**

Create `CITATION.cff` with:

```yaml
cff-version: 1.2.0
message: "If you use CY-Scout in research, please cite it using this metadata."
title: "CY-Scout"
type: software
version: "0.1.0"
date-released: 2026-07-17
authors:
  - given-names: "Mehmet Doruk"
    family-names: "Artan"
repository-code: "https://github.com/DorukArtan/CY-Scout-Calabi-Yau-Discovery-Engine"
license: Apache-2.0
```

- [ ] **Step 5: Add the model-artifact license scope**

Create `MODEL_LICENSE.md` explaining all of the following in direct prose:

```text
Official CY-Scout model packages may contain original model weights, embeddings,
scalers, PCA transforms, manifests, and evaluation reports. Original CY-Scout
material in an official package is offered under Apache-2.0 when the package points
to this repository and does not carry different terms. Redistributors must retain
the applicable LICENSE, NOTICE, provenance, version, and checksum information.

This permission does not grant rights in third-party datasets, libraries, papers,
trademarks, or other external material. A model package does not turn a prediction
into a mathematical proof or transfer ownership of its training data. Model packages
received outside an official CY-Scout release must be verified by manifest and hash.
```

Use headings for scope, attribution and redistribution, third-party rights, and scientific limitations. Link `LICENSE`, `NOTICE`, and `DATA_LICENSE.md` with relative Markdown links.

- [ ] **Step 6: Add the external-data boundary**

Create `DATA_LICENSE.md` explaining all of the following in direct prose:

```text
The real CICY scientific dataset and user-provided training archives are not included
in this repository and are not relicensed by Apache-2.0. Users must obtain external
data from its authoritative source and comply with its license, citation, and
redistribution terms. CY-Scout's synthetic test fixture is scientifically meaningless
and is covered as repository-authored test material. File names and hashes identify
inputs but do not establish ownership or redistribution permission.
```

Do not name an upstream owner or license that has not been verified.

- [ ] **Step 7: Check the new files for placeholders and unsupported claims**

Run:

```bash
rg -n "TBD|TODO|FIXME|ORCID|doi:|institution|university" \
  LICENSE NOTICE AUTHORS.md CITATION.cff MODEL_LICENSE.md DATA_LICENSE.md
```

Expected: no placeholder, unissued identifier, or invented affiliation appears. The search may match explanatory prose only if it explicitly states that such information is absent.

---

### Task 3: Expose author, license, citation, and scope from project entry points

**Files:**
- Modify: `pyproject.toml`
- Modify: `README.md`

**Interfaces:**
- Consumes: authoritative files created in Task 2.
- Produces: package-index metadata and discoverable README navigation.

- [ ] **Step 1: Add PEP 621 author and SPDX license metadata**

Add these fields under `[project]` in `pyproject.toml`, after `description`:

```toml
authors = [{ name = "Mehmet Doruk Artan" }]
license = "Apache-2.0"
```

- [ ] **Step 2: Expand the README data notice**

Keep the existing statement that real scientific data is outside the repository, then add links to `DATA_LICENSE.md` and `MODEL_LICENSE.md`. State that Apache-2.0 does not relicense external data.

- [ ] **Step 3: Add README authorship, citation, and license sections**

Append sections with these facts:

```markdown
## Author and Citation

CY-Scout was created and is primarily authored by **Mehmet Doruk Artan**. If the
project supports research or a publication, use the preferred metadata in
[`CITATION.cff`](CITATION.cff). Contributor attribution is recorded in
[`AUTHORS.md`](AUTHORS.md) and the Git history.

## License

Original CY-Scout software and documentation are licensed under the
[Apache License 2.0](LICENSE). Redistributions must preserve applicable copyright,
license, and attribution notices and identify modified files as required by the
license. See [`NOTICE`](NOTICE), [`MODEL_LICENSE.md`](MODEL_LICENSE.md), and
[`DATA_LICENSE.md`](DATA_LICENSE.md) for attribution and scope details.
```

- [ ] **Step 4: Run the focused licensing contract tests**

Run: `pytest tests/test_repository_layout.py -v`

Expected: PASS.

- [ ] **Step 5: Commit the licensing implementation**

```bash
git add LICENSE NOTICE AUTHORS.md CITATION.cff MODEL_LICENSE.md DATA_LICENSE.md \
  README.md pyproject.toml tests/test_repository_layout.py
git commit -m "docs: add Apache-2.0 licensing and citation"
```

---

### Task 4: Validate the complete repository without disturbing user work

**Files:**
- Verify: all files changed in Tasks 1–3
- Preserve: `notebooks/cy_scout_colab_training.ipynb`
- Preserve: pre-existing user modifications and untracked documents

**Interfaces:**
- Consumes: completed licensing implementation.
- Produces: evidence that metadata, style, tests, and Git scope are correct.

- [ ] **Step 1: Validate TOML and Citation File Format syntax**

Run:

```bash
python -c 'import pathlib,tomllib; tomllib.loads(pathlib.Path("pyproject.toml").read_text()); print("pyproject: valid")'
python -c 'import pathlib,yaml; data=yaml.safe_load(pathlib.Path("CITATION.cff").read_text()); assert data["cff-version"] == "1.2.0"; print("citation: valid")'
```

Expected: `pyproject: valid` and `citation: valid`. If PyYAML is unavailable, run the focused pytest citation assertions instead and report the missing optional parser.

- [ ] **Step 2: Run formatting and static checks**

Run: `ruff check .`

Expected: PASS.

- [ ] **Step 3: Run the complete test suite**

Run: `pytest`

Expected: PASS without training locally or loading a real scientific dataset.

- [ ] **Step 4: Inspect whitespace and the final diff**

Run:

```bash
git diff --check HEAD^
git status --short
git show --stat --oneline HEAD
```

Expected: no whitespace errors; the licensing commit contains only the intended legal, citation, metadata, README, and test files; pre-existing notebook/test changes remain unstaged or otherwise untouched.

- [ ] **Step 5: Report the remaining release step**

Explain that a Zenodo DOI is deliberately absent until an actual GitHub release is archived. Recommend adding the issued DOI to `CITATION.cff` in a future release-specific change.
