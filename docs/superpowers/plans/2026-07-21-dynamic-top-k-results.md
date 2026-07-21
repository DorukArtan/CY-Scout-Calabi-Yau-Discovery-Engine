# Dynamic Top-K Results Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Display the user-selected number of `h11` and `h21` candidates as accessible, animated probability cards in the Streamlit prediction results.

**Architecture:** Add one pure HTML renderer to the existing UI helper module and style its scoped classes in the repository stylesheet. The Streamlit page will pass the already-returned `HodgePrediction.top_k` values into two side-by-side cards; no inference, schema, confidence, or prediction-selection behavior changes.

**Tech Stack:** Python 3.11+, Streamlit, repository-owned HTML/CSS, Pydantic result objects, pytest, Ruff.

## Global Constraints

- Keep the change presentation-only; do not alter model inference, prediction selection, confidence calculation, result schemas, or nearest-neighbor behavior.
- Keep the existing Top-K slider range `1..10` and default value `3`.
- Display the number of candidates returned for the user's selected K value; do not impose a fixed three-row cap.
- Include the final prediction within the K displayed candidates and mark it as `Selected`.
- Use the actual returned candidate count in each card title when fewer than K candidates are available.
- Escape all user-visible text inserted into HTML and validate every probability against the inclusive range `[0, 1]`.
- Use semantic progress-bar attributes and preserve the existing `prefers-reduced-motion` behavior.
- Add no JavaScript and no new dependency.
- Follow TDD: write and run a failing test before each behavior change.

## File Structure

- `src/cy_scout/app/ui.py`: own the pure `top_k_card_html()` renderer and probability validation.
- `src/cy_scout/app/assets/cy_scout.css`: own card layout, selected state, responsive stacking, and entry motion.
- `src/cy_scout/app/streamlit_app.py`: adapt `PredictionResult.h11.top_k` and `.h21.top_k` into the renderer inputs.
- `tests/test_ui.py`: verify renderer safety, accessibility, dynamic counts, ordering, empty state, and CSS contract.
- `tests/test_streamlit_app.py`: verify the prediction page wires both distributions into the Top-K cards without changing its analysis contract.

---

### Task 1: Build the Accessible Dynamic Top-K Card

**Files:**
- Modify: `tests/test_ui.py:6-70`
- Modify: `src/cy_scout/app/ui.py:3-93`
- Modify: `src/cy_scout/app/assets/cy_scout.css:144-148,459-604`

**Interfaces:**
- Consumes: `target: str`, `selected_value: int`, and `candidates: Sequence[tuple[int, float]]`.
- Produces: `top_k_card_html(target: str, selected_value: int, candidates: Sequence[tuple[int, float]]) -> str`.
- Guarantees: supplied order is preserved, the selected value is identified by equality, the title count equals the supplied sequence length, and invalid probabilities raise `ValueError`.

- [ ] **Step 1: Write the failing renderer and stylesheet tests**

Add `top_k_card_html` to the import list in `tests/test_ui.py`, then add these tests:

```python
def test_top_k_card_renders_dynamic_count_order_and_accessible_probabilities():
    markup = top_k_card_html(
        "h11",
        10,
        [(9, 0.20), (10, 0.52), (11, 0.28)],
    )

    assert "Top 3 candidates" in markup
    assert markup.count('role="listitem"') == 3
    assert markup.index("h11 = 9") < markup.index("h11 = 10") < markup.index("h11 = 11")
    assert "52.0%" in markup
    assert 'aria-valuenow="52.0"' in markup
    assert "width: 52.0%" in markup
    assert (
        '<span class="cy-top-k__value">h11 = 10</span>'
        '<span class="cy-top-k__selected">Selected</span>'
    ) in markup
    assert markup.count("cy-top-k__selected") == 1


def test_top_k_card_uses_actual_count_and_escapes_target():
    markup = top_k_card_html("<h21>", 83, [(83, 0.99)])

    assert "<h21>" not in markup
    assert "&lt;h21&gt;" in markup
    assert "Top 1 candidate" in markup
    assert markup.count('role="listitem"') == 1


def test_top_k_card_renders_empty_state_without_progressbar():
    markup = top_k_card_html("h21", 83, [])

    assert "Top 0 candidates" in markup
    assert "No candidates available." in markup
    assert 'role="progressbar"' not in markup


@pytest.mark.parametrize("probability", [-0.01, 1.01])
def test_top_k_card_rejects_out_of_range_probabilities(probability: float):
    with pytest.raises(ValueError, match="between 0 and 1"):
        top_k_card_html("h11", 1, [(1, probability)])
```

Extend `test_local_stylesheet_contains_tokens_motion_and_reduced_motion()` with:

```python
assert ".cy-top-k__row--selected" in css
assert "@keyframes cy-top-k-row-reveal" in css
assert ".st-key-cy-top-k-results" in css
```

- [ ] **Step 2: Run the focused tests to prove RED**

Run:

```bash
.venv/bin/pytest -q tests/test_ui.py
```

Expected: collection fails because `top_k_card_html` is not defined in `cy_scout.app.ui`.

- [ ] **Step 3: Implement the pure card renderer**

Add `Sequence` to `src/cy_scout/app/ui.py` and place the helper immediately after `confidence_bar_html`:

```python
from collections.abc import Sequence


def top_k_card_html(
    target: str,
    selected_value: int,
    candidates: Sequence[tuple[int, float]],
) -> str:
    """Build an accessible Top-K probability card from supplied candidates."""
    escaped_target = _escaped(target)
    rows: list[str] = []
    for rank, (candidate_value, probability) in enumerate(candidates, start=1):
        numeric_probability = float(probability)
        if not 0.0 <= numeric_probability <= 1.0:
            raise ValueError("probability must be between 0 and 1")

        percentage_text = f"{numeric_probability * 100.0:.1f}"
        row_class = "cy-top-k__row"
        selected_markup = ""
        if candidate_value == selected_value:
            row_class += " cy-top-k__row--selected"
            selected_markup = '<span class="cy-top-k__selected">Selected</span>'

        rows.append(
            f'<div class="{row_class}" role="listitem" '
            f'style="--cy-top-k-order: {rank - 1}">'
            '<div class="cy-top-k__row-header">'
            '<div class="cy-top-k__candidate">'
            f'<span class="cy-top-k__rank">#{rank}</span>'
            f'<span class="cy-top-k__value">{escaped_target} = {_escaped(candidate_value)}</span>'
            f"{selected_markup}"
            "</div>"
            f'<span class="cy-top-k__probability">{percentage_text}%</span>'
            "</div>"
            '<div class="cy-top-k__track" role="progressbar" '
            'aria-valuemin="0" aria-valuemax="100" '
            f'aria-valuenow="{percentage_text}" '
            f'aria-label="{escaped_target} {_escaped(candidate_value)} probability">'
            f'<span class="cy-top-k__fill" style="width: {percentage_text}%"></span>'
            "</div>"
            "</div>"
        )

    count = len(candidates)
    candidate_label = "candidate" if count == 1 else "candidates"
    if rows:
        body_markup = f'<div class="cy-top-k__list" role="list">{"".join(rows)}</div>'
    else:
        body_markup = '<p class="cy-top-k__empty">No candidates available.</p>'

    title = f"Top {count} {candidate_label}"
    return (
        f'<section class="cy-top-k" aria-label="{escaped_target} {_escaped(title)}">'
        '<div class="cy-top-k__header">'
        f'<span class="cy-top-k__target">{escaped_target}</span>'
        f'<span class="cy-top-k__count">{_escaped(title)}</span>'
        "</div>"
        f"{body_markup}"
        "</section>"
    )
```

Do not import Pydantic schema classes into `ui.py`; the tuple interface keeps the renderer independent and unit-testable.

- [ ] **Step 4: Add scoped card styling and motion**

Add `.cy-top-k__value` and `.cy-top-k__probability` to the existing monospace selector near line 144, then insert this block after the confidence-bar styles:

```css
.cy-top-k {
  animation: cy-surface-enter 360ms cubic-bezier(.2, .75, .25, 1) both;
  background: linear-gradient(145deg, rgba(16, 33, 49, 0.94), rgba(13, 25, 37, 0.94));
  border: 1px solid var(--cy-border);
  border-radius: var(--cy-radius-md);
  margin-top: 1rem;
  padding: 1rem;
}

.cy-top-k__header,
.cy-top-k__row-header,
.cy-top-k__candidate {
  align-items: center;
  display: flex;
}

.cy-top-k__header,
.cy-top-k__row-header {
  justify-content: space-between;
}

.cy-top-k__header {
  border-bottom: 1px solid var(--cy-border);
  margin-bottom: 0.75rem;
  padding-bottom: 0.68rem;
}

.cy-top-k__target {
  color: var(--cy-text);
  font-size: 0.9rem;
  font-weight: 700;
}

.cy-top-k__count {
  color: var(--cy-muted);
  font-size: 0.7rem;
  font-weight: 620;
  letter-spacing: 0.025em;
  text-transform: uppercase;
}

.cy-top-k__list {
  display: grid;
  gap: 0.58rem;
}

.cy-top-k__row {
  animation: cy-top-k-row-reveal 360ms cubic-bezier(.2, .75, .25, 1) both;
  animation-delay: calc(var(--cy-top-k-order, 0) * 45ms);
  background: rgba(7, 16, 26, 0.36);
  border: 1px solid transparent;
  border-radius: var(--cy-radius-sm);
  padding: 0.65rem 0.7rem;
  transition:
    background-color var(--cy-transition),
    border-color var(--cy-transition),
    transform var(--cy-transition);
}

.cy-top-k__row:hover {
  background: rgba(16, 33, 49, 0.86);
  border-color: var(--cy-border);
  transform: translateY(-1px);
}

.cy-top-k__row--selected {
  background: rgba(72, 200, 232, 0.08);
  border-color: var(--cy-border-strong);
}

.cy-top-k__candidate {
  gap: 0.45rem;
  min-width: 0;
}

.cy-top-k__rank {
  color: var(--cy-quiet);
  font-family: var(--cy-mono);
  font-size: 0.67rem;
  min-width: 1.4rem;
}

.cy-top-k__value,
.cy-top-k__probability {
  color: var(--cy-text);
  font-size: 0.76rem;
  font-variant-numeric: tabular-nums;
}

.cy-top-k__selected {
  background: rgba(72, 200, 232, 0.13);
  border: 1px solid rgba(72, 200, 232, 0.32);
  border-radius: 999px;
  color: var(--cy-cyan);
  font-size: 0.58rem;
  font-weight: 720;
  letter-spacing: 0.035em;
  padding: 0.12rem 0.35rem;
  text-transform: uppercase;
}

.cy-top-k__track {
  background: #172a3b;
  border-radius: 999px;
  height: 5px;
  margin-top: 0.48rem;
  overflow: hidden;
}

.cy-top-k__fill {
  animation: cy-confidence-reveal 360ms cubic-bezier(.2, .75, .25, 1) both;
  background: var(--cy-periwinkle);
  border-radius: inherit;
  display: block;
  height: 100%;
  transform-origin: left center;
}

.cy-top-k__row--selected .cy-top-k__fill {
  background: var(--cy-cyan);
  box-shadow: 0 0 12px rgba(72, 200, 232, 0.36);
}

.cy-top-k__empty {
  color: var(--cy-quiet);
  font-size: 0.75rem;
  margin: 0;
  padding: 0.35rem 0;
}

@keyframes cy-top-k-row-reveal {
  from {
    opacity: 0;
    transform: translateY(5px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}
```

Inside the existing `@media (max-width: 900px)` block, add:

```css
.st-key-cy-top-k-results [data-testid="stHorizontalBlock"] {
  flex-direction: column;
}

.st-key-cy-top-k-results [data-testid="stColumn"] {
  min-width: 100% !important;
  width: 100% !important;
}
```

The existing global reduced-motion rule already reduces the duration of the new animations, so do not add a competing media query.

- [ ] **Step 5: Run focused tests and lint to prove GREEN**

Run:

```bash
.venv/bin/pytest -q tests/test_ui.py
.venv/bin/ruff check src/cy_scout/app/ui.py tests/test_ui.py
```

Expected: all `tests/test_ui.py` tests pass and Ruff reports `All checks passed!`.

- [ ] **Step 6: Commit the reusable card component**

```bash
git add src/cy_scout/app/ui.py src/cy_scout/app/assets/cy_scout.css tests/test_ui.py
git commit -m "feat: add dynamic top-k probability cards"
```

---

### Task 2: Connect Both Prediction Distributions to Streamlit

**Files:**
- Modify: `tests/test_streamlit_app.py:6-20`
- Modify: `src/cy_scout/app/streamlit_app.py:5-104`

**Interfaces:**
- Consumes: `top_k_card_html()` from Task 1 and existing `HodgePrediction.top_k: list[HodgeDistributionItem]` values.
- Produces: a keyed `cy-top-k-results` Streamlit container containing one dynamic card for `h11` and one for `h21`.
- Preserves: the current `predict(..., top_k=top_k)` call, slider range/default, headline metrics, confidence bars, explanation, and nearest-example output.

- [ ] **Step 1: Write the failing Streamlit wiring test**

Extend `test_prediction_page_uses_visual_system_and_preserves_analysis_contract()` with:

```python
assert "top_k_card_html" in source
assert 'key="cy-top-k-results"' in source
assert "result.h11.top_k" in source
assert "result.h21.top_k" in source
assert "candidate.value" in source
assert "candidate.probability" in source
assert 'st.slider("Top K", min_value=1, max_value=10, value=3)' in source
```

- [ ] **Step 2: Run the focused test to prove RED**

Run:

```bash
.venv/bin/pytest -q tests/test_streamlit_app.py
```

Expected: failure because the Streamlit source does not yet import or call `top_k_card_html` and has no `cy-top-k-results` container.

- [ ] **Step 3: Render both returned Top-K distributions**

Add `top_k_card_html` to the import block in `src/cy_scout/app/streamlit_app.py`. Immediately after the two existing confidence bars and still inside `if result.h11 and result.h21:`, add:

```python
with st.container(key="cy-top-k-results"):
    h11_top_k_column, h21_top_k_column = st.columns(2)
    with h11_top_k_column:
        st.html(
            top_k_card_html(
                "h11",
                result.h11.prediction,
                [
                    (candidate.value, candidate.probability)
                    for candidate in result.h11.top_k
                ],
            )
        )
    with h21_top_k_column:
        st.html(
            top_k_card_html(
                "h21",
                result.h21.prediction,
                [
                    (candidate.value, candidate.probability)
                    for candidate in result.h21.top_k
                ],
            )
        )
```

Do not slice either list. Their lengths already reflect the user-selected K value and the number of classes available from the model.

- [ ] **Step 4: Run focused and full automated verification**

Run:

```bash
.venv/bin/pytest -q tests/test_ui.py tests/test_streamlit_app.py
.venv/bin/ruff check src/cy_scout/app/ui.py src/cy_scout/app/streamlit_app.py tests/test_ui.py tests/test_streamlit_app.py
.venv/bin/pytest -q
```

Expected: the focused tests and complete base-environment suite pass; PyTorch-only tests may remain skipped in the base environment; Ruff reports `All checks passed!`.

- [ ] **Step 5: Perform the visual Streamlit smoke check**

Start the model-enabled application:

```bash
.venv-inference/bin/streamlit run src/cy_scout/app/streamlit_app.py --server.headless true --server.port 8501
```

In the app, analyze the known quintic matrix `[[5]]` with K values `1`, `3`, and `10`. Verify:

- both `h11` and `h21` card titles match the number of rows actually rendered;
- K=1 shows only the selected result;
- K=3 shows three total rows, not the selected result plus three alternatives;
- K=10 expands the cards to the returned candidate count;
- exactly one row per card carries the `Selected` badge;
- percentage text, bar width, hover treatment, and responsive stacking remain legible; and
- the existing headline prediction and confidence values do not change when only the presentation is inspected.

Stop the Streamlit server after the check.

- [ ] **Step 6: Commit the Streamlit integration**

```bash
git add src/cy_scout/app/streamlit_app.py tests/test_streamlit_app.py
git commit -m "feat: show top-k candidates in prediction results"
```

- [ ] **Step 7: Record final repository evidence**

Run:

```bash
git status --short
git log -4 --oneline
```

Expected: `git status --short` prints nothing, and the two Top-K feature commits appear above the design and plan documentation commits.
