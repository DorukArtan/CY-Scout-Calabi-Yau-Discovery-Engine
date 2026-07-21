# Top-K Results UI Design

**Date:** 2026-07-21
**Status:** Design approved; written spec pending user review

## Goal

Make uncertain Hodge-number predictions easier to interpret by showing the strongest candidates for both `h11` and `h21`, using the Top-K count selected by the user. This is a presentation-only change: model inference, prediction selection, confidence calculation, and result schemas remain unchanged.

## User Experience

The Predictions section will keep its existing headline metrics and confidence bars. Immediately below them, the interface will show two responsive cards:

- `h11 Top K Candidates`
- `h21 Top K Candidates`

The displayed `K` in each card title is dynamic. For example, selecting `K=3` produces `h11 Top 3 Candidates`, while selecting `K=5` produces `h11 Top 5 Candidates`. Each card contains the candidates returned by the prediction result in their supplied order. A row shows:

1. its rank;
2. the candidate value;
3. its probability as a percentage; and
4. a horizontal probability bar.

The final prediction is included within the selected number of candidates, appears first under the current result contract, and receives a distinct `Selected` label and stronger accent treatment. It is not followed by `K` additional alternatives. For example, `K=3` means three total rows: the selected prediction plus two other candidates. If fewer than `K` candidates are available, the card renders the available candidates without empty placeholders and uses the actual rendered count in its title.

The existing Top-K input remains the source of the requested count. If the user selects `K=1`, `K=5`, or `K=10`, the results section requests and displays up to 1, 5, or 10 candidates respectively. The default remains `K=3`.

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

`ui.py` will contain a pure HTML-rendering helper for one Top-K card. Its public inputs will be a target label, the selected prediction value, and a sequence of candidate value/probability pairs. The helper will:

- preserve the supplied candidate order;
- derive the displayed Top-K count from the number of supplied candidates;
- identify the selected row by value rather than assuming its index;
- format probabilities as percentages;
- escape user-visible text before inserting it into HTML; and
- emit semantic progress-bar attributes (`role`, `aria-valuemin`, `aria-valuemax`, and `aria-valuenow`).

Keeping HTML generation separate from the Streamlit page makes formatting and validation testable without running Streamlit.

### Styling

`cy_scout.css` will add narrowly scoped Top-K card, row, label, and bar classes using the existing CY-Scout color, spacing, radius, and motion tokens. The selected row will use the current accent color; other rows will use quieter variants. No JavaScript or new frontend dependency is required.

## Data Flow

1. The existing prediction service returns `HodgePrediction.top_k` items.
2. The Streamlit page passes the candidates returned for the user's selected Top-K count into the display helper.
3. The UI helper generates escaped, accessible card markup.
4. Existing global CSS supplies responsive layout and entry animation.

The feature does not influence which candidate becomes the final prediction. It only exposes the distribution already returned by the model layer.

## Validation and Error Handling

The helper will reject probability values outside the inclusive range `[0, 1]`, matching the existing confidence-bar validation behavior. An empty candidate sequence renders a compact unavailable state instead of failing the whole results section. Missing `h11` or `h21` predictions continue to follow the page's existing control flow.

## Testing

Unit tests will verify:

- candidate ordering and dynamic row counts for multiple K values;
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
- Each card shows the number of candidates returned for the user-selected K value, including the selected prediction.
- The default K value remains 3, while other supported K values expand or reduce the cards accordingly.
- Candidate probabilities are visible as both percentages and bars.
- The selected prediction is visually distinguishable.
- The layout remains usable on narrow screens and with reduced motion.
- Prediction outputs and model behavior are unchanged.
