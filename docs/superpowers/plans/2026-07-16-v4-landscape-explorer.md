# V4 CICY Landscape Explorer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a dedicated Streamlit page that validates the local V4 model ZIP and renders its known CICY catalog as an interactive 3D PCA landscape with deterministic Hodge-pair search.

**Architecture:** Keep the existing V2 prediction bundle untouched. Add a strict, pickle-free V4 ZIP loader under `cy_scout.landscape`, a pure catalog/search service, a pure Plotly figure builder, and a thin Streamlit multipage entry backed by cached artifact data. Every scientific label must describe catalog values or a PCA projection, never proof, discovery, moduli space, or a new model prediction.

**Tech Stack:** Python 3.11+, NumPy, pandas, Plotly graph objects, Streamlit 1.59+, pytest, Ruff, standard-library `zipfile`/`hashlib`/`json`.

**Execution status:** Implemented on 2026-07-16. Final verification completed with
75 passing tests, clean `src`/`tests` Ruff output, real-package validation for all
7,868 records, and an in-browser Streamlit check. Repository-wide Ruff still reports
six pre-existing unused imports in the uncommitted V4 notebook; the landscape work
does not modify that notebook.

## Global Constraints

- Preserve `src/cy_scout/models/bundle.py` and all V2 prediction behavior.
- Never load the `.pt` members during stage 1.
- Read NumPy data with `allow_pickle=False`.
- Do not mutate or repackage `artifacts/models/cy_scout_model_bundle_v4.zip`.
- Use synthetic ZIPs in unit tests; use the real 7,868-record package only for integration checks.
- Keep the one persistent Plotly scene stable with `uirevision` and stable trace IDs.
- Treat Hodge fallback results as `yakın katalog değerleri`, not model predictions.
- Do not train a model or download a dataset.

---

## Task 1: Strict V4 ZIP Loader and Artifact Configuration

**Files:**

- Create: `tests/v4_landscape_factory.py`
- Create: `tests/test_v4_landscape_bundle.py`
- Create: `src/cy_scout/landscape/__init__.py`
- Create: `src/cy_scout/landscape/v4_bundle.py`
- Modify: `src/cy_scout/config.py`

- [ ] **Step 1: Build a deterministic synthetic V4 ZIP factory**

Create `write_v4_landscape_bundle(path, *, overrides=None)` with six records, `(6, 192)` finite embeddings, `(6, 3)` coordinates, matching group IDs, three PCA variance values, JSONL metadata, and manifest checksums calculated from the exact member bytes. The factory must write only the three members used by stage 1.

```python
def write_v4_landscape_bundle(path: Path) -> Path:
    records = (
        {"cicy_id": "1", "group_id": 10, "matrix_shape": [2, 2], "h11": 1, "h21": 5, "euler": -8},
        {"cicy_id": "2", "group_id": 11, "matrix_shape": [3, 2], "h11": 1, "h21": 5, "euler": -8},
        {"cicy_id": "3", "group_id": 12, "matrix_shape": [2, 3], "h11": 2, "h21": 4, "euler": -4},
        {"cicy_id": "4", "group_id": 13, "matrix_shape": [3, 3], "h11": 3, "h21": 3, "euler": 0},
        {"cicy_id": "5", "group_id": 14, "matrix_shape": [4, 2], "h11": 4, "h21": 2, "euler": 4},
        {"cicy_id": "6", "group_id": 15, "matrix_shape": [2, 4], "h11": 5, "h21": 1, "euler": 8},
    )
    embeddings = np.arange(6 * 192, dtype=np.float32).reshape(6, 192) / 192
    coordinates = embeddings[:, :3].copy()
    group_ids = np.asarray([record["group_id"] for record in records], dtype=np.int64)
    variance = np.asarray([0.30, 0.15, 0.05], dtype=np.float64)
```

- [ ] **Step 2: Write failing loader contract tests**

Cover the valid load and each rejection boundary:

```python
def test_loads_valid_v4_landscape_bundle(tmp_path: Path):
    bundle = load_v4_landscape_bundle(write_v4_landscape_bundle(tmp_path / "v4.zip"))
    assert bundle.artifact_version == 4
    assert bundle.reference_embeddings.shape == (6, 192)
    assert bundle.reference_coordinates_3d.shape == (6, 3)
    assert bundle.reference_records[0]["cicy_id"] == "1"


def test_rejects_checksum_mismatch(tmp_path: Path):
    path = write_v4_landscape_bundle(tmp_path / "v4.zip", mutation="checksum")
    with pytest.raises(V4LandscapeCompatibilityError, match="checksum"):
        load_v4_landscape_bundle(path)
```

Implement the remaining rejection cases as separate tests or a parametrized table using the
factory's concrete `mutation` argument.

- [ ] **Step 3: Run the focused tests and confirm they fail for the missing module**

Run: `.venv/bin/python -m pytest tests/test_v4_landscape_bundle.py -q`

Expected: collection fails because `cy_scout.landscape` does not exist.

- [ ] **Step 4: Implement the loader**

Expose this public API:

```python
ARTIFACT_VERSION = 4
ARTIFACT_TYPE = "cy_scout_multitask_ensemble_landscape"


class V4LandscapeCompatibilityError(ValueError):
    """Raised when a V4 landscape artifact violates its declared contract."""


@dataclass(frozen=True)
class V4LandscapeBundle:
    artifact_version: int
    artifact_type: str
    manifest: Mapping[str, Any]
    reference_embeddings: np.ndarray
    reference_coordinates_3d: np.ndarray
    reference_group_ids: np.ndarray
    pca_explained_variance_ratio: np.ndarray
    reference_records: tuple[Mapping[str, Any], ...]


def load_v4_landscape_bundle(path: str | Path) -> V4LandscapeBundle:
    """Validate and load only the stage-1 landscape members from a V4 ZIP."""
```

Implementation order:

1. check the path and open it as a ZIP;
2. require `manifest.json`, `landscape.npz`, and `reference_records.jsonl`;
3. parse the manifest and require exact artifact version/type;
4. compare SHA-256 values for both data members with `member_checksums`;
5. load NPZ bytes through `np.load(BytesIO(...), allow_pickle=False)`;
6. copy required arrays out before closing the archive;
7. validate dimensions, fixed widths, counts, and finiteness;
8. parse nonblank JSONL lines and validate field types, ID uniqueness, positive shapes, and row-by-row group alignment;
9. normalize low-level ZIP, JSON, Unicode, NumPy, and key errors into `V4LandscapeCompatibilityError` with a precise reason.

Add `DEFAULT_V4_LANDSCAPE_PATH`, overridable with `CY_SCOUT_V4_LANDSCAPE_PATH`, without changing `DEFAULT_BUNDLE_PATH`.

- [ ] **Step 5: Run loader tests and lint**

Run:

```bash
.venv/bin/python -m pytest tests/test_v4_landscape_bundle.py -q
.venv/bin/ruff check src/cy_scout/landscape tests/v4_landscape_factory.py tests/test_v4_landscape_bundle.py src/cy_scout/config.py
```

Expected: all focused tests pass and Ruff reports no errors.

- [ ] **Step 6: Commit the loader slice**

```bash
git add src/cy_scout/landscape src/cy_scout/config.py tests/v4_landscape_factory.py tests/test_v4_landscape_bundle.py
git commit -m "feat: load V4 landscape artifacts"
```

---

## Task 2: Catalog Frame and Deterministic Hodge Search

**Files:**

- Create: `src/cy_scout/landscape/catalog.py`
- Modify: `src/cy_scout/landscape/__init__.py`
- Create: `tests/test_landscape_catalog.py`

- [ ] **Step 1: Write failing catalog and search tests**

Assert the exact display columns and coordinate alignment:

```python
CATALOG_COLUMNS = [
    "cicy_id", "group_id", "matrix_shape", "h11", "h21", "euler", "x", "y", "z"
]


def test_build_catalog_frame_preserves_reference_order(v4_bundle):
    frame = build_catalog_frame(v4_bundle)
    assert frame.columns.tolist() == CATALOG_COLUMNS
    assert frame["cicy_id"].tolist() == ["1", "2", "3", "4", "5", "6"]
    np.testing.assert_array_equal(frame[["x", "y", "z"]], v4_bundle.reference_coordinates_3d)
```

Exact lookup must return all records for `(1, 5)`. Missing lookup must group by distinct pairs, calculate Manhattan distance, sort by `(distance, h11, h21)`, return at most five pairs, and place every record from only the first three pairs in `highlighted_record_ids`. Test ties explicitly.

- [ ] **Step 2: Run the focused tests and confirm the expected import failure**

Run: `.venv/bin/python -m pytest tests/test_landscape_catalog.py -q`

Expected: fail because the catalog service is not implemented.

- [ ] **Step 3: Implement immutable search result types and pure functions**

```python
@dataclass(frozen=True)
class HodgePairMatch:
    h11: int
    h21: int
    distance: int
    record_count: int
    record_ids: tuple[str, ...]


@dataclass(frozen=True)
class HodgeSearchResult:
    query_h11: int
    query_h21: int
    exact: bool
    pairs: tuple[HodgePairMatch, ...]
    highlighted_record_ids: tuple[str, ...]


CATALOG_COLUMNS = (
    "cicy_id", "group_id", "matrix_shape", "h11", "h21", "euler", "x", "y", "z"
)
```

Implement `build_catalog_frame(bundle)`, `search_hodge_pairs(frame, h11, h21, *,
result_limit=5, highlight_pair_limit=3)`, and `find_catalog_record(frame, cicy_id)` with
the return types shown above. Reject booleans, negative values, empty catalogs, and
nonpositive limits with `ValueError`. For exact matches, return one pair at distance zero
and highlight all matching records. For fallback, rank distinct catalog pairs and preserve
record order within each pair.

- [ ] **Step 4: Run focused tests and lint**

Run:

```bash
.venv/bin/python -m pytest tests/test_landscape_catalog.py -q
.venv/bin/ruff check src/cy_scout/landscape tests/test_landscape_catalog.py
```

Expected: pass.

- [ ] **Step 5: Commit the catalog slice**

```bash
git add src/cy_scout/landscape tests/test_landscape_catalog.py
git commit -m "feat: add V4 landscape catalog search"
```

---

## Task 3: Plotly 3D Figure Builder

**Files:**

- Modify: `pyproject.toml`
- Create: `src/cy_scout/app/landscape_plot.py`
- Create: `tests/test_landscape_plot.py`

- [ ] **Step 1: Add Plotly as an explicit runtime dependency**

Add `"plotly"` to `[project].dependencies`. Install the editable project so tests use the declared dependency:

Run: `.venv/bin/python -m pip install -e .`

Expected: Plotly and the editable package are installed successfully.

- [ ] **Step 2: Write failing figure contract tests**

Cover:

- base trace contains all catalog points;
- `h11`, `h21`, and `euler` color modes map to the right arrays and labels;
- invalid color mode raises `ValueError`;
- hover template names CICY ID, Hodge values, Euler, and matrix shape;
- exact/fallback pairs create stable, rank-specific highlight traces;
- selected record creates a star trace above highlights;
- `layout.uirevision == "cy-scout-v4-landscape"` and `layout.selectionrevision` are stable;
- axes are labeled `PCA 1`, `PCA 2`, `PCA 3`;
- the title/annotation says `3B PCA projeksiyonu` and explicitly says it is not physical/moduli space.

- [ ] **Step 3: Run figure tests and confirm the missing-module failure**

Run: `.venv/bin/python -m pytest tests/test_landscape_plot.py -q`

Expected: fail because `landscape_plot.py` does not exist.

- [ ] **Step 4: Implement the pure Plotly builder**

```python
COLOR_FIELDS = {"h11": "h11", "h21": "h21", "Euler": "euler"}


def build_landscape_figure(
    frame: pd.DataFrame,
    *,
    color_by: str = "h21",
    highlighted_pairs: Sequence[HodgePairMatch] = (),
    selected_cicy_id: str | None = None,
) -> go.Figure:
    """Build one persistent Plotly scene for known CICY catalog records."""
```

Use one low-opacity `Scatter3d` base trace with custom data in this exact order:

```text
cicy_id, h11, h21, euler, matrix_shape
```

Add one highlight trace per pair with stable `uid=f"hodge-highlight-{rank}"`, distinct symbols for ranks one through three, and a selected trace with `uid="selected-cicy-record"`. Set stable `uirevision`, stable `selectionrevision`, a dark readable scene, `dragmode="orbit"`, `hovermode="closest"`, and compact margins. Do not include 192-dimensional-neighbor language.

- [ ] **Step 5: Run focused tests and lint**

Run:

```bash
.venv/bin/python -m pytest tests/test_landscape_plot.py -q
.venv/bin/ruff check src/cy_scout/app/landscape_plot.py tests/test_landscape_plot.py pyproject.toml
```

Expected: pass.

- [ ] **Step 6: Commit the plotting slice**

```bash
git add pyproject.toml src/cy_scout/app/landscape_plot.py tests/test_landscape_plot.py
git commit -m "feat: render interactive CICY landscape"
```

---

## Task 4: Streamlit Multipage Landscape UI

**Files:**

- Create: `src/cy_scout/app/landscape_page.py`
- Create: `src/cy_scout/app/pages/1_CICY_Landscape.py`
- Create: `tests/test_landscape_page.py`

- [ ] **Step 1: Write page-helper and source-contract tests**

Keep UI state parsing independently testable:

```python
def test_selected_cicy_id_from_plotly_event():
    event = {"selection": {"points": [{"customdata": ["42", 3, 75, -144, "2 × 3"]}]}}
    assert selected_cicy_id_from_event(event) == "42"


def test_selected_cicy_id_from_empty_event():
    assert selected_cicy_id_from_event({"selection": {"points": []}}) is None
```

Also parse/read the page entry file and assert it calls `render_landscape_page`, while the render module contains the two modes `Landscape` and `Hodge Ara`, three color choices, `st.plotly_chart`, `on_select="rerun"`, and does not render the stage-2 `Matris Yerleştir` mode.

- [ ] **Step 2: Run page tests and confirm they fail before implementation**

Run: `.venv/bin/python -m pytest tests/test_landscape_page.py -q`

Expected: fail because the page modules do not exist.

- [ ] **Step 3: Implement a thin page entry and cached data loader**

The entry file must contain only imports and one render call:

```python
from cy_scout.app.landscape_page import render_landscape_page

render_landscape_page()
```

In `landscape_page.py`, cache by artifact identity so replacing the ZIP invalidates the cache:

```python
@st.cache_resource(show_spinner=False)
def _load_catalog_cached(path: str, mtime_ns: int, size: int) -> pd.DataFrame:
    del mtime_ns, size
    return build_catalog_frame(load_v4_landscape_bundle(path))
```

- [ ] **Step 4: Implement one persistent two-mode explorer**

Use `st.segmented_control` with `default="Landscape"` for the approved tab-like modes. Render mode-specific controls first, then render exactly one shared figure below them.

`Landscape` mode:

- show record count, distinct Hodge-pair count, and total PCA variance;
- offer `h11`, `h21`, and `Euler` color choices;
- keep selected record in `st.session_state`.

`Hodge Ara` mode:

- show observed Hodge ranges as guidance, not hard limits;
- accept nonnegative integer `h11` and `h21` in a form;
- retain the previous valid query when an invalid submission occurs;
- show all exact matches or five nearest distinct pairs;
- label fallback results `Yakın katalog değerleri`;
- pass only the first three pair objects to figure highlights.

Shared scene:

```python
event = st.plotly_chart(
    figure,
    key="cicy-landscape-plot",
    on_select="rerun",
    selection_mode="points",
    width="stretch",
    height=720,
)
```

Parse selection defensively and update the compact selected-record summary. Always expose a CICY ID selectbox fallback so the page remains keyboard-accessible and useful if Plotly selection metadata changes.

Catch `FileNotFoundError` and `V4LandscapeCompatibilityError` at the page boundary. Show the exact expected path and a precise compatibility message, then stop only this page with `st.stop()`.

- [ ] **Step 5: Run page tests and lint**

Run:

```bash
.venv/bin/python -m pytest tests/test_landscape_page.py -q
.venv/bin/ruff check src/cy_scout/app/landscape_page.py src/cy_scout/app/pages tests/test_landscape_page.py
```

Expected: pass.

- [ ] **Step 6: Commit the UI slice**

```bash
git add src/cy_scout/app/landscape_page.py src/cy_scout/app/pages tests/test_landscape_page.py
git commit -m "feat: add CICY landscape Streamlit page"
```

---

## Task 5: Documentation, Real-Artifact Integration, and Full Verification

**Files:**

- Modify: `README.md`
- Modify: `.gitignore`
- Modify: `tests/test_notebooks_exist.py`
- Modify if needed: `tests/test_repository_layout.py`

- [ ] **Step 1: Update local artifact hygiene and notebook regression naming**

Add these ignore rules while keeping `.gitkeep` exceptions:

```gitignore
artifacts/models/*.zip
.superpowers/
```

Update the stale notebook export-contract test from V3 to V4 markers (`cy_scout_model_bundle_v4.zip`, `metrics_v4.json`, `artifact_version: 4`) while preserving the existing `group_id` propagation regression test. Do not edit or rerun the notebook.

- [ ] **Step 2: Document the exact launch path and scientific boundary**

Add a `V4 CICY Landscape` section to `README.md`:

```bash
CY_SCOUT_V4_LANDSCAPE_PATH=artifacts/models/cy_scout_model_bundle_v4.zip \
  streamlit run src/cy_scout/app/streamlit_app.py
```

Explain that the page displays the known catalog in a 3D PCA projection, nearest Hodge fallback uses catalog Manhattan distance, and stage 1 neither loads the PyTorch ensemble nor places a new matrix.

- [ ] **Step 3: Verify the real V4 artifact through the production loader**

Run:

```bash
.venv/bin/python - <<'PY'
from cy_scout.landscape import build_catalog_frame, load_v4_landscape_bundle

bundle = load_v4_landscape_bundle("artifacts/models/cy_scout_model_bundle_v4.zip")
frame = build_catalog_frame(bundle)
assert len(frame) == 7_868
assert frame["cicy_id"].is_unique
assert frame[["x", "y", "z"]].notna().all().all()
print({
    "records": len(frame),
    "groups": int(frame["group_id"].nunique()),
    "hodge_pairs": int(frame[["h11", "h21"]].drop_duplicates().shape[0]),
    "pca_variance": float(bundle.pca_explained_variance_ratio.sum()),
})
PY
```

Expected: 7,868 records, 7,433 groups, finite coordinates, and PCA variance near `0.48337665`.

- [ ] **Step 4: Run all automated verification**

Run:

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/python -m compileall -q src tests
```

Expected: all tests pass, Ruff reports no errors, and compilation succeeds.

- [ ] **Step 5: Perform a manual Streamlit smoke check**

Start the local server:

```bash
.venv/bin/streamlit run src/cy_scout/app/streamlit_app.py --server.headless true
```

Verify in the browser:

1. the sidebar shows `CICY Landscape`;
2. the page renders all 7,868 points and remains responsive;
3. color changes preserve the camera;
4. `(15, 15)` returns exact records;
5. an absent pair returns five nearest catalog pairs and highlights only the first three;
6. point clicking and the CICY ID fallback both update the compact record summary;
7. the page never labels a result as proof, discovery, physical space, moduli space, or a model prediction.

- [ ] **Step 6: Review the diff for scope and commit the integration slice**

Run: `git diff --check && git status --short`

Stage only the files from this task, preserving unrelated model ZIPs and notebook edits already present in the worktree.

```bash
git add .gitignore README.md tests/test_notebooks_exist.py tests/test_repository_layout.py docs/superpowers/plans/2026-07-16-v4-landscape-explorer.md
git commit -m "docs: explain V4 landscape workflow"
```

If `tests/test_repository_layout.py` did not require a change, omit it from `git add`.
