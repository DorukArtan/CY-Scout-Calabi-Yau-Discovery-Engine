# CY-Scout Frontend Motion Implementation Plan

> **For Codex:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Turn the existing prediction and 3D landscape pages into the approved split-scope scientific observatory while preserving every validation, prediction, Hodge-search, artifact-loading, and selection behavior.

**Architecture:** Add a repository-owned CSS file and a small `cy_scout.app.ui` presentation module that emits only escaped, focused markup. Keep Streamlit as the renderer and state owner. Recompose the two page modules with keyed containers and columns, and refine the existing Plotly figure with stable scene identity plus a two-trace selected-point halo.

**Tech Stack:** Python 3.11+, Streamlit 1.59, Plotly 6, pandas, pytest, Ruff, local CSS loaded with `st.html`.

---

## Guardrails

- Work directly on the existing `main` worktree, as requested by the user.
- Do not edit model, data, feature, domain, API, notebook, bundle, or prediction code.
- Do not change result values, search ordering, selected-record semantics, widget keys, artifact paths, cache identity, or scientific copy.
- Do not add JavaScript, external fonts, CDN assets, fake branding, or artificial loading delays.
- Write each behavior test first, confirm it fails for the intended reason, then make the smallest presentation change that passes it.
- Run focused tests after every task and the full suite plus Ruff before visual QA.

### Task 1: Add the trusted visual-system foundation

**Files:**
- Create: `src/cy_scout/app/ui.py`
- Create: `src/cy_scout/app/assets/cy_scout.css`
- Create: `tests/test_ui.py`

**Step 1: Write the failing UI helper tests**

Create `tests/test_ui.py` with tests that assert:

```python
from pathlib import Path

import pytest

from cy_scout.app.ui import (
    confidence_bar_html,
    metric_row_html,
    result_header_html,
    status_pill_html,
)


def test_metric_row_escapes_dynamic_text():
    markup = metric_row_html("<script>alert(1)</script>", "7,868", "known records")

    assert "<script>" not in markup
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in markup
    assert "7,868" in markup


def test_confidence_bar_exposes_label_value_and_accessible_progress():
    markup = confidence_bar_html("h11 confidence", 0.8734)

    assert "h11 confidence" in markup
    assert "87.3%" in markup
    assert 'role="progressbar"' in markup
    assert 'aria-valuenow="87.3"' in markup
    assert "width: 87.3%" in markup


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_confidence_bar_rejects_out_of_range_values(value: float):
    with pytest.raises(ValueError, match="between 0 and 1"):
        confidence_bar_html("confidence", value)


def test_status_and_header_helpers_escape_labels():
    assert "&lt;unsafe&gt;" in status_pill_html("<unsafe>", tone="positive")
    assert "&lt;unsafe&gt;" in result_header_html("<unsafe>", "01")


def test_local_stylesheet_contains_tokens_motion_and_reduced_motion():
    css = Path("src/cy_scout/app/assets/cy_scout.css").read_text(encoding="utf-8")

    assert "--cy-bg: #07101a" in css.lower()
    assert "st-key-cy-landscape-shell" in css
    assert "@keyframes cy-surface-enter" in css
    assert "prefers-reduced-motion: reduce" in css
    assert "data-testid" in css
```

**Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/test_ui.py -q`

Expected: FAIL because `cy_scout.app.ui` and the stylesheet do not exist.

**Step 3: Implement escaped markup helpers and style injection**

Create `src/cy_scout/app/ui.py` with these public interfaces:

```python
ASSET_DIR = Path(__file__).with_name("assets")
STYLESHEET_PATH = ASSET_DIR / "cy_scout.css"


def inject_global_styles() -> None:
    st.html(f"<style>{STYLESHEET_PATH.read_text(encoding='utf-8')}</style>")


def result_header_html(title: str, index: str | None = None) -> str:
    ...


def metric_row_html(label: str, value: str | int | float, detail: str | None = None) -> str:
    ...


def confidence_bar_html(label: str, confidence: float) -> str:
    ...


def status_pill_html(label: str, tone: Literal["neutral", "positive", "warning", "danger"]) -> str:
    ...
```

Implementation requirements:

- Escape all label, value, detail, title, and index text using `html.escape(..., quote=True)`.
- Reject confidence outside `0.0..1.0` and render one decimal percentage text plus `role="progressbar"`, `aria-valuemin`, `aria-valuemax`, and `aria-valuenow`.
- Validate tone against the four declared values; use the tone only as a fixed class suffix.
- Keep stylesheet contents trusted and local; never pass user or model text into `st.html` except through these escaping helpers.

Create `src/cy_scout/app/assets/cy_scout.css` containing:

- the approved palette, typography, radius, and spacing custom properties;
- global page/sidebar/header/form/button/dataframe/alert/spinner overrides using stable `data-testid` selectors;
- `st-key-cy-*` hooks for page shells, workspace, context rail, sections, metrics, mode panels, and loading surfaces;
- a restrained `cy-surface-enter` animation, metric reveal, shimmer, hover/focus transitions, and visible `:focus-visible` rings;
- `.cy-result-header`, `.cy-status-pill`, `.cy-metric-row`, and `.cy-confidence-*` component classes;
- landscape responsive rules that stack the rail before the plot at narrow width and make the plot usable without horizontal overflow;
- a complete `@media (prefers-reduced-motion: reduce)` override.

Do not style generated Emotion class names and do not use arbitrary positional DOM selectors.

**Step 4: Run focused verification**

Run: `.venv/bin/pytest tests/test_ui.py -q`

Expected: PASS.

Run: `.venv/bin/ruff check src/cy_scout/app/ui.py tests/test_ui.py`

Expected: PASS.

**Step 5: Commit**

```bash
git add src/cy_scout/app/ui.py src/cy_scout/app/assets/cy_scout.css tests/test_ui.py
git commit -m "feat: add CY-Scout visual system"
```

### Task 2: Refine the persistent Plotly landscape and selection emphasis

**Files:**
- Modify: `src/cy_scout/app/landscape_plot.py`
- Modify: `tests/test_landscape_plot.py`

**Step 1: Update tests for the selected halo and visual layout contract**

Change the selected-record test so a selected record produces two final traces:

```python
halo, selected = figure.data[-2:]
assert halo.uid == "selected-cicy-halo"
assert selected.uid == "selected-cicy-record"
assert halo.marker.size > selected.marker.size
assert halo.marker.opacity < selected.marker.opacity
assert halo.customdata[0][0] == "2"
assert selected.name == "Seçili CICY 2"
```

Extend the scene-layout test:

```python
assert figure.layout.paper_bgcolor == "#07101A"
assert figure.layout.plot_bgcolor == "#07101A"
assert figure.layout.scene.bgcolor == "#06111E"
assert figure.layout.transition.duration == 240
assert figure.layout.transition.easing == "cubic-in-out"
assert figure.layout.hoverlabel.bgcolor == "#0D1925"
assert figure.layout.font.family.startswith("Inter")
```

Keep all existing assertions for base `uid`, `uirevision`, `selectionrevision`, custom data, Hodge traces, scientific disclaimer, and drag mode.

**Step 2: Run the Plotly tests to verify the new assertions fail**

Run: `.venv/bin/pytest tests/test_landscape_plot.py -q`

Expected: FAIL because the halo trace and observatory layout properties are absent.

**Step 3: Implement the figure styling**

In `build_landscape_figure`:

- Preserve the reference trace and its stable `uid`.
- Add a selected halo trace immediately before the crisp selected trace with `uid="selected-cicy-halo"`, a 22 px translucent cyan circle, `showlegend=False`, and the same custom data.
- Restyle the crisp selected trace to a 10–12 px pale marker with cyan outline while preserving `uid="selected-cicy-record"` and its name.
- Keep Hodge highlight order and meanings unchanged.
- Set `paper_bgcolor="#07101A"`, `plot_bgcolor="#07101A"`, scene background `#06111E`, subdued grid/zero-line colors, unified font, refined hover label, compact colorbar/legend, stable margins, and `transition={"duration": 240, "easing": "cubic-in-out"}`.
- Keep `uirevision`, `selectionrevision`, `dragmode="orbit"`, and `aspectmode="data"` untouched.
- Do not add Plotly frames or animate the reference cloud.

**Step 4: Run focused verification**

Run: `.venv/bin/pytest tests/test_landscape_plot.py -q`

Expected: PASS.

Run: `.venv/bin/ruff check src/cy_scout/app/landscape_plot.py tests/test_landscape_plot.py`

Expected: PASS.

**Step 5: Commit**

```bash
git add src/cy_scout/app/landscape_plot.py tests/test_landscape_plot.py
git commit -m "feat: refine landscape plot presentation"
```

### Task 3: Recompose the landscape page as a split-scope workspace

**Files:**
- Modify: `src/cy_scout/app/landscape_page.py`
- Modify: `tests/test_landscape_page.py`

**Step 1: Add failing page-structure regression tests**

Extend the source contract test to assert:

```python
assert "inject_global_styles" in source
assert 'key="cy-landscape-shell"' in source
assert 'key="cy-landscape-plot-region"' in source
assert 'key="cy-landscape-rail"' in source
assert 'st.columns([3.4, 1]' in source
assert 'key="cy-landscape-mode-panel"' in source
assert "st.status(" in source
```

Also retain all assertions proving that the approved controls, Plotly selection callback, and labels still exist.

**Step 2: Run the page tests to verify they fail**

Run: `.venv/bin/pytest tests/test_landscape_page.py -q`

Expected: FAIL because the visual-system import and split workspace do not yet exist.

**Step 3: Implement the split workspace without changing state flow**

In `render_landscape_page`:

- Call `inject_global_styles()` immediately after `st.set_page_config`.
- Wrap the title/caption in a keyed `cy-landscape-shell` container and keep the existing disclaimer verbatim.
- Wrap the first uncached artifact load in `st.status("CICY kataloğu hazırlanıyor…", expanded=False)`; keep the existing cache decorator and exception handling unchanged.
- Keep `_initialize_page_state` and `artifact_identity` unchanged.
- Build `plot_column, rail_column = st.columns([3.4, 1], gap="large")`.
- In the right rail, render in order: segmented mode, color select, four catalog metrics as `metric_row_html`, Hodge form only in Hodge mode, accessible record picker, and selected-record rows.
- In the left plot region, render interaction hint, persistent Plotly chart with the same key/callback/selection mode, and the Hodge table below it when a result exists.
- Preserve the existing plot-event extraction, duplicate-selection guard, session keys, and rerun behavior exactly.
- Keep the Plotly chart mounted in both modes.
- Use keyed `cy-landscape-mode-panel` content for CSS entrance motion.
- Wrap only submitted Hodge search work in `st.status("Hodge komşuları aranıyor…", expanded=False)`; do not delay cached or instant work.
- Refactor `_render_hodge_search` only enough to return the same `HodgeSearchResult`; move table display to a `_render_hodge_results` helper in the plot column. Keep exact/nearest copy and `hodge_result_rows` unchanged.
- Replace `st.metric` in catalog and selected-record presentation with escaped `metric_row_html`; do not change numeric values.

If Streamlit column order cannot be reversed by stable CSS at narrow widths, use the DOM order that places the rail first and apply desktop CSS grid/order hooks so the plot is visually left on wide screens. The mobile control-first requirement takes precedence.

**Step 4: Run focused page and plot tests**

Run: `.venv/bin/pytest tests/test_landscape_page.py tests/test_landscape_plot.py -q`

Expected: PASS.

Run: `.venv/bin/ruff check src/cy_scout/app/landscape_page.py tests/test_landscape_page.py`

Expected: PASS.

**Step 5: Commit**

```bash
git add src/cy_scout/app/landscape_page.py tests/test_landscape_page.py
git commit -m "feat: build split landscape workspace"
```

### Task 4: Restructure the prediction page with animated scientific results

**Files:**
- Modify: `src/cy_scout/app/streamlit_app.py`
- Create: `tests/test_streamlit_app.py`

**Step 1: Write a failing source-level presentation regression test**

Create `tests/test_streamlit_app.py`:

```python
from pathlib import Path


APP_PATH = Path("src/cy_scout/app/streamlit_app.py")


def test_prediction_page_uses_visual_system_and_preserves_analysis_contract():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "inject_global_styles" in source
    assert 'key="cy-prediction-shell"' in source
    assert 'key="cy-input-workspace"' in source
    assert 'key="cy-analysis-results"' in source
    assert "confidence_bar_html" in source
    assert "result_header_html" in source
    assert "st.status(" in source
    assert "parse_matrix_text(matrix_text)" in source
    assert "predict(" in source
    assert 'if st.button("Analyze"' in source
    assert "st.dataframe" in source
    assert "st.warning" in source
```

**Step 2: Run the test to verify it fails**

Run: `.venv/bin/pytest tests/test_streamlit_app.py -q`

Expected: FAIL because the page still uses flat default Streamlit output.

**Step 3: Implement the prediction visual hierarchy**

In `streamlit_app.py`:

- Keep imports of `parse_matrix_text` and `predict` and call them with the same inputs.
- Set the page to wide layout, call `inject_global_styles`, and add a concise scientific eyebrow/caption without making new claims.
- Place the matrix text area, explanation checkbox, Top K slider, and unchanged `Analyze` action inside `cy-input-workspace`.
- Wrap the real parse/predict work in `st.status("Geometri analiz ediliyor…", expanded=False)`; keep the same `ValueError` error behavior and add no delay.
- Render successful output inside `cy-analysis-results` using numbered `result_header_html` section headers.
- Present validity and dimensions as a status pill plus aligned metric rows.
- Present h11, h21, and Euler as aligned numeric result blocks only when the same existing condition passes.
- Render confidence with `confidence_bar_html` while preserving the original float for computation.
- Keep nearest examples as the same dataframe values and order.
- Keep explanation text in native `st.write`/`st.markdown` so model text never enters custom HTML.
- Keep warnings as native `st.warning` calls.
- Preserve all existing missing/partial-result conditions.

**Step 4: Run focused verification**

Run: `.venv/bin/pytest tests/test_streamlit_app.py tests/test_ui.py tests/test_prediction_missing_model.py -q`

Expected: PASS.

Run: `.venv/bin/ruff check src/cy_scout/app/streamlit_app.py tests/test_streamlit_app.py`

Expected: PASS.

**Step 5: Commit**

```bash
git add src/cy_scout/app/streamlit_app.py tests/test_streamlit_app.py
git commit -m "feat: redesign prediction results interface"
```

### Task 5: Verify the complete functional contract

**Files:**
- Modify only if a failure proves a presentation regression in the files already listed.

**Step 1: Run the complete test suite**

Run: `.venv/bin/pytest -q`

Expected: all tests PASS.

**Step 2: Run Ruff across source and tests**

Run: `.venv/bin/ruff check src tests`

Expected: PASS. If Ruff reports an unrelated pre-existing issue outside the scoped frontend files, record it separately and do not rewrite unrelated user work.

**Step 3: Inspect the diff for scope violations**

Run: `git diff --stat HEAD~4..HEAD && git diff --check HEAD~4..HEAD`

Expected: only UI files, UI tests, and this plan/spec-related documentation are involved; no whitespace errors.

**Step 4: Commit any test-only correction**

If and only if verification required a scoped correction:

```bash
git add src/cy_scout/app tests
git commit -m "test: complete frontend regression coverage"
```

### Task 6: Perform in-app visual and interaction QA

**Files:**
- Modify only the scoped CSS/UI/page/plot files when visible evidence identifies a defect.
- Reference: `docs/design-assets/cy-scout-frontend-observatory.png`
- Reference: `/tmp/cy-scout-current-main.png`
- Reference: `/tmp/cy-scout-current-landscape.png`

**Step 1: Reuse the running Streamlit app and in-app browser**

Open `http://127.0.0.1:8501` at 1440×1024. Confirm the browser tab and existing Streamlit server are alive before starting another process.

**Step 2: Verify the prediction page**

- Capture the redesigned page at 1440×1024.
- Submit the default matrix and confirm validation, h11/h21/Euler, confidence bars, nearest examples, explanation, and warnings preserve their prior values/conditions.
- Confirm the loading status is attached to real analysis only.
- Tab through input, switch, slider, Analyze, and multipage navigation; confirm visible focus.

**Step 3: Verify the landscape page**

- Capture the redesigned page at 1440×1024.
- Confirm plot dominance, compact right rail, all four metrics, color mode, accessible ID selector, and selected-record summary.
- Switch Landscape ↔ Hodge Ara and confirm the same plot remains mounted and camera orientation is retained.
- Run an exact and a non-exact Hodge search; confirm the same pair ordering, first-three highlights, and first-five table rows.
- Select a point and confirm the cyan halo plus selected summary without losing camera state.

**Step 4: Compare visual target and implementation together**

Inspect the selected mock and the new 1440×1024 landscape capture in the same visual comparison pass. Correct visible differences in hierarchy, plot-to-rail ratio, padding, font scale, border weight, radius, control density, and color balance. Do not copy the mock's invented logo or invented data.

**Step 5: Check narrow and reduced-motion behavior**

- Resize to approximately 820×1180 and 390×844.
- Confirm the rail is reachable before the plot, metrics collapse cleanly, the chart remains usable, and there is no horizontal page scroll.
- Emulate `prefers-reduced-motion: reduce` and confirm entrance/shimmer movement is removed while state remains legible.

**Step 6: Re-run automated verification after visual fixes**

Run: `.venv/bin/pytest -q && .venv/bin/ruff check src tests`

Expected: all tests PASS and Ruff PASS.

**Step 7: Commit visual QA corrections**

```bash
git add src/cy_scout/app tests
git commit -m "fix: polish responsive frontend presentation"
```

Skip this commit when visual QA requires no code correction.
