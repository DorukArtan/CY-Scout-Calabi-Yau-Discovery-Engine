# CY-Scout Frontend Motion and Visual System Design

Date: 2026-07-17
Status: Selected visual direction approved; ready for implementation planning

## Goal

Redesign CY-Scout's two existing Streamlit surfaces as one cohesive scientific
data-exploration product. Improve hierarchy, typography, spacing, feedback, and
motion without changing validation, prediction, search, artifact loading, selection,
camera persistence, or scientific meaning.

## Selected Visual Target

The selected direction is the split-scope observatory layout: an immersive 3D
landscape on the left and a narrow context rail on the right.

![Selected split-scope observatory direction](../../design-assets/cy-scout-frontend-observatory.png)

The mockup is directional, not a source of new product requirements. Its invented
crosshair logo will not be implemented. CY-Scout keeps its existing name, real
Streamlit multipage navigation, real labels, real values, and conservative scientific
copy.

## Scope

### In scope

- A reusable local visual system shared by the prediction and landscape pages.
- A refined dark scientific palette, type hierarchy, spacing scale, surfaces,
  dividers, controls, focus states, and responsive behavior.
- A split landscape workspace with the Plotly scene as the primary surface and a
  compact right context rail.
- Structured prediction, validation, confidence, nearest-example, explanation, and
  warning presentation using existing result values.
- CSS entrance, hover, focus, shimmer, and mode-change motion.
- Native Streamlit loading feedback around real work only.
- Plotly scene styling, persistent camera behavior, smoother update configuration,
  refined hover labels, and a selected-point halo.
- Accessibility, reduced-motion fallbacks, and focused UI tests.

### Out of scope

- Any change under `cy_scout.models`, `cy_scout.domain`, `cy_scout.data`,
  `cy_scout.features`, `cy_scout.landscape.catalog`, or the V4 bundle contract.
- Any change to predictions, confidence values, search ordering, Hodge distance,
  matrix validation, nearest examples, caching keys, or artifact paths.
- Notebook edits, training, model serialization, API changes, dataset changes, or
  additional scientific claims.
- New routes, filters, metrics, charts, dashboards, fake logos, decorative artwork,
  external fonts, CDN assets, or framework migration.
- Continuous animation of the 7,868-point reference cloud.

## Visual System

### Color tokens

```text
page background       #07101A
sidebar background    #08131F
elevated surface      #0D1925
soft surface          #102131
plot background       #06111E
primary cyan          #48C8E8
secondary periwinkle  #8D91FF
positive mint         #50D6A0
warning amber         #F5C451
danger coral          #F06A73
primary text          #E7EEF5
muted text            #91A3B5
quiet text            #6F8497
subtle border         rgba(145, 163, 181, 0.20)
strong border         rgba(72, 200, 232, 0.46)
```

The Plotly scientific color scales remain data-driven. UI accent colors must not
replace or reinterpret those scales.

### Typography

- Use a local system stack: `Inter`, `ui-sans-serif`, `system-ui`, `-apple-system`,
  `BlinkMacSystemFont`, `Segoe UI`, and `sans-serif` fallbacks.
- Use the local monospace stack for metrics, Hodge values, Euler values, IDs, matrix
  shapes, and PCA labels.
- Keep body copy at 14–16 px, labels at 12–13 px, page titles responsive between
  28–42 px, and numerical metrics between 24–34 px depending on context.
- Avoid all-uppercase paragraphs. Small rail group labels may use uppercase with
  restrained letter spacing.

### Spacing and shape

- Use a 4/8/12/16/24/32/48 px spacing scale.
- Use 10–14 px radii for inputs and grouped surfaces.
- Prefer spacing, alignment, and thin dividers over boxed cards.
- Use one elevation level only for interactive surfaces; do not nest cards.

## Shared UI Architecture

Add one focused UI module and one local stylesheet under `cy_scout.app`.

The Python UI module owns:

- loading the trusted local stylesheet through `st.html`;
- safe markup generation with escaped text and numeric-only values;
- reusable metric rows, result headers, confidence bars, status pills, and section
  shells;
- consistent user-facing loading labels.

The stylesheet owns:

- tokens and global Streamlit theme overrides;
- sidebar, control, form, table, alert, spinner, and focus styling;
- keyed-container entrance animations;
- responsive layout adjustments;
- `prefers-reduced-motion` fallbacks.

CSS targets should prefer stable Streamlit `data-testid` attributes and `st-key-*`
classes. Generated Emotion class names, broad positional selectors, and arbitrary
parent-DOM JavaScript mutation are prohibited.

## Landscape Workspace

### Page shell

Keep the page title and scientific disclaimer above the workspace. Below them, use a
wide layout with an approximately 3.4:1 plot-to-rail ratio.

### Plot region

The left region contains:

- a concise interaction hint;
- the persistent Plotly 3D scene;
- the full Hodge result table below the scene when a search has results.

The plot remains present in both `Landscape` and `Hodge Ara` modes. Mode changes may
change highlights and supporting content, but must not replace the plot container,
reset its camera, or alter selection semantics.

### Context rail

The right rail contains, in order:

1. the existing `Landscape` / `Hodge Ara` segmented control;
2. the existing color selector;
3. the four existing catalog metrics as compact divided rows;
4. the Hodge search form when Hodge mode is active;
5. the existing accessible CICY ID selector;
6. the selected-record summary when a record is selected.

Exact-match and nearest-match messages remain scientifically conservative. The first
three nearest pairs remain highlighted and the first five remain in the table.

### Responsive behavior

At narrow widths, the context rail stacks before the plot so controls remain easy to
reach. Metric rows become a two-column grid, then one column at phone width. The plot
keeps a useful minimum height without forcing horizontal page scrolling.

## Prediction Page

The main page adopts the same shell, palette, type, and control styling.

- The matrix input, explanation switch, Top K control, and Analyze button form one
  clear input workspace.
- Analyze remains the only primary action.
- During real analysis, the button area shows native Streamlit loading feedback with
  a styled spinner; no artificial delay is added.
- Validation becomes a structured status section using the existing boolean and
  dimensional values.
- Existing h11, h21, and Euler predictions use aligned numerical result blocks.
- Existing confidence values appear as accessible bars with a textual percentage;
  the raw value is not altered or rounded for computation.
- Nearest examples remain a dataframe, presented inside a clearly labeled result
  section.
- Explanation and warnings use distinct but restrained surfaces.
- Missing-model and partial-result behavior remains unchanged.

## Motion System

Motion is restrained and functional.

```text
control hover/focus       160 ms ease-out
surface entrance          280 ms cubic-bezier(.22, .8, .28, 1)
mode content entrance     220 ms ease-out
metric reveal             360 ms cubic-bezier(.2, .75, .25, 1)
loading shimmer           1.4 s linear infinite
Plotly update transition  240 ms cubic-in-out where supported
```

- Metrics reveal with opacity and a small vertical translation. Values do not need a
  JavaScript count-up effect to satisfy the reveal.
- Mode changes animate only the newly rendered keyed content. They do not pretend to
  be persistent cross-page DOM transitions.
- Buttons, inputs, and selectable rows receive subtle hover and focus transitions.
- A shimmer is shown only while real loading or analysis work is in progress.
- Under `prefers-reduced-motion: reduce`, entrance movement, shimmer, and Plotly
  transitions are disabled or reduced to an immediate opacity change.

## Safe HTML, CSS, and JavaScript Boundary

- Load only a repository-owned CSS file through `st.html`.
- Render dynamic HTML only through focused helper functions that apply `html.escape`
  to text and accept numeric values as numbers.
- Do not interpolate matrix text, model explanations, warnings, file paths, dataset
  content, or other untrusted strings into executable HTML.
- The first implementation uses no custom JavaScript. CSS, native Streamlit state,
  and Plotly figure properties cover the selected design without unsafe parent-DOM
  manipulation.
- If a future interaction genuinely requires JavaScript, implement it as an isolated
  Streamlit component with explicit serialized inputs and no access to unrelated page
  elements.

## Plotly Design and Motion

Preserve the existing base-trace `uid`, layout `uirevision`,
`selectionrevision`, `customdata`, hover fields, and Streamlit selection key.

Improve the scene with:

- the shared page and plot colors;
- lower-contrast grid lines and axis backgrounds;
- a compact integrated legend and colorbar;
- consistent sans-serif and monospace typography;
- refined hoverlabel colors, padding, and borders;
- stable margins and responsive height;
- a `layout.transition` duration for supported property updates.

Selection uses two one-point overlay traces:

1. a larger translucent circular cyan halo;
2. the existing crisp selected marker above it.

Only the selected overlay may visually pulse through a bounded emphasis treatment.
The base `Scatter3d` cloud never receives continuous frames or per-point animation.
No claim is made that Plotly provides smooth inter-frame `Scatter3d` animation or
camera easing. Camera persistence is more important than forced animation.

## Loading and Error States

- Wrap the existing prediction call, initial uncached V4 artifact load, and submitted
  Hodge search in labeled native Streamlit loading contexts.
- Cached or instant work must not be artificially delayed to make animation visible.
- Existing error text and stop behavior remain intact, with only visual restyling.
- Plot failure continues to leave search and selected-record information available.
- Warnings remain warnings and are never restyled as successful scientific results.

## Accessibility

- Maintain readable WCAG-oriented contrast on the dark theme.
- Preserve native labels, roles, keyboard operation, and visible focus rings.
- Confidence bars expose their label and percentage as text, not color alone.
- Selection colors are accompanied by trace names and table content.
- Motion is never required to understand state or results.
- The accessible CICY selector remains available even when Plotly selection works.

## Expected File Changes

- Create `src/cy_scout/app/ui.py`.
- Create `src/cy_scout/app/assets/cy_scout.css`.
- Modify `src/cy_scout/app/streamlit_app.py`.
- Modify `src/cy_scout/app/landscape_page.py`.
- Modify `src/cy_scout/app/landscape_plot.py`.
- Add focused tests for UI markup, HTML escaping, confidence display, Plotly halo
  traces, motion/layout properties, and regression behavior.
- Preserve every file outside the UI and UI-test scope unless a test-only import path
  requires a minimal adjustment.

## Verification

- Run the complete pytest suite and Ruff.
- Confirm that prediction, validation, Hodge search, nearest-pair ordering, record
  selection, and Plotly camera persistence still behave as before.
- Capture the redesigned main and landscape pages at the same 1440×1024 viewport as
  the current references.
- Compare the selected mock and implemented screenshot together, then correct visible
  hierarchy, padding, type, border, radius, and responsive issues.
- Check the landscape and main page at a narrow viewport.
- Check reduced-motion behavior and keyboard focus visibility.

## Success Criteria

- Both pages read as one polished scientific product rather than default Streamlit.
- The Plotly landscape is the dominant surface and the context rail is compact.
- All existing values, labels, search results, warnings, and predictions retain their
  meaning and behavior.
- Mode changes and result entrances feel responsive without fake delays.
- The selected point is clearly visible without animating the full point cloud.
- No unsafe dynamic HTML/JavaScript path or external asset dependency is introduced.
- Existing tests pass and new UI-focused tests cover the added presentation contract.
