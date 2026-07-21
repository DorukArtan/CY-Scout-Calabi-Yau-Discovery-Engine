# Top-K Results UI Design

**Date:** 2026-07-21
**Status:** Design approved; written spec pending user review

## Goal

Make uncertain Hodge-number predictions easier to interpret by showing the three strongest candidates for both `h11` and `h21`. This is a presentation-only change: model inference, prediction selection, confidence calculation, and result schemas remain unchanged.

## User Experience

The Predictions section will keep its existing headline metrics and confidence bars. Immediately below them, the interface will show two responsive cards:

- `h11 Top 3 Candidates`
- `h21 Top 3 Candidates`

Each card contains up to three candidates in the order supplied by the prediction result. A row shows:

1. its rank;
2. the candidate value;
3. its probability as a percentage; and
4. a horizontal probability bar.

The final prediction is included within the three candidates, appears first under the current result contract, and receives a distinct `Selected` label and stronger accent treatment. It is not followed by three additional alternatives. If fewer than three candidates are available, the card renders the available candidates without empty placeholders.

The feature always displays at most the first three returned candidates. The existing Top-K input may request fewer candidates, in which case the card displays only those returned items. Requesting more candidates does not expand these compact summary cards beyond three rows.

On wide screens the cards appear side by side. On narrow screens they stack vertically. Bar fills animate on entry while respecting the project's reduced-motion behavior.

## Architecture and Components

### Streamlit integration

`streamlit_app.py` will render the new cards after the existing `h11` and `h21` confidence bars. It will read only:

- `result.h11.prediction`
- `result.h11.top_k`
- `result.h21.prediction`
- `result.h21.top_k`

No additional inference call, transformation, or persistence step is introduced.

### UI helper

`ui.py` will contain a pure HTML-rendering helper for one Top-K card. Its public inputs will be a display title, the selected prediction value, and a sequence of candidate value/probability pairs. The helper will:

- preserve the supplied candidate order;
- limit output to three rows;
- identify the selected row by value rather than assuming its index;
- format probabilities as percentages;
- escape user-visible text before inserting it into HTML; and
- emit semantic progress-bar attributes (`role`, `aria-valuemin`, `aria-valuemax`, and `aria-valuenow`).

Keeping HTML generation separate from the Streamlit page makes formatting and validation testable without running Streamlit.

### Styling

`cy_scout.css` will add narrowly scoped Top-K card, row, label, and bar classes using the existing CY-Scout color, spacing, radius, and motion tokens. The selected row will use the current accent color; other rows will use quieter variants. No JavaScript or new frontend dependency is required.

## Data Flow

1. The existing prediction service returns `HodgePrediction.top_k` items.
2. The Streamlit page converts at most the first three items into display values.
3. The UI helper generates escaped, accessible card markup.
4. Existing global CSS supplies responsive layout and entry animation.

The feature does not influence which candidate becomes the final prediction. It only exposes the distribution already returned by the model layer.

## Validation and Error Handling

The helper will reject probability values outside the inclusive range `[0, 1]`, matching the existing confidence-bar validation behavior. An empty candidate sequence renders a compact unavailable state instead of failing the whole results section. Missing `h11` or `h21` predictions continue to follow the page's existing control flow.

## Testing

Unit tests will verify:

- candidate ordering and the three-row limit;
- selected-row identification and label rendering;
- percentage formatting and progress-bar accessibility attributes;
- HTML escaping;
- invalid-probability rejection;
- graceful rendering of an empty sequence; and
- integration of both cards in the Streamlit results section.

The existing prediction tests remain unchanged because the model and schema behavior are out of scope.

## Out of Scope

- Retraining or changing the V4 ensemble
- Recalculating confidence values
- Changing the final-prediction selection rule
- Adding Plotly charts or JavaScript components
- Persisting Top-K selections
- Changing landscape placement or nearest-neighbor behavior

## Acceptance Criteria

- A successful prediction shows compact candidate cards for both `h11` and `h21`.
- Each card shows no more than three candidates, including the selected prediction.
- Candidate probabilities are visible as both percentages and bars.
- The selected prediction is visually distinguishable.
- The layout remains usable on narrow screens and with reduced motion.
- Prediction outputs and model behavior are unchanged.
