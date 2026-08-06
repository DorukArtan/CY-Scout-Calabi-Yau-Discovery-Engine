import tomllib
from pathlib import Path

import pytest

from cy_scout.app import ui
from cy_scout.app.analysis_explanation import ExplanationSection
from cy_scout.app.ui import (
    confidence_bar_html,
    explanation_cards_html,
    matrix_type_card_html,
    metric_row_html,
    result_header_html,
    status_pill_html,
)
from cy_scout.domain.matrix_type import classify_cicy_matrix


def render_top_k_card(
    target: str,
    selected_value: int,
    candidates: list[tuple[int, float]],
) -> str:
    assert hasattr(ui, "top_k_card_html"), "top_k_card_html is not implemented"
    return ui.top_k_card_html(target, selected_value, candidates)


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


def test_top_k_card_renders_dynamic_count_order_and_accessible_probabilities():
    markup = render_top_k_card(
        "h11",
        10,
        [(9, 0.20), (10, 0.52), (11, 0.28)],
    )

    assert "Top 3 aday" in markup
    assert markup.count('role="listitem"') == 3
    assert markup.index("h11 = 9") < markup.index("h11 = 10") < markup.index("h11 = 11")
    assert "52.0%" in markup
    assert 'aria-valuenow="52.0"' in markup
    assert "width: 52.0%" in markup
    assert (
        '<span class="cy-top-k__value">h11 = 10</span>'
        '<span class="cy-top-k__selected">Seçilen</span>'
    ) in markup
    assert markup.count("cy-top-k__selected") == 1


def test_top_k_card_uses_actual_count_and_escapes_target():
    markup = render_top_k_card("<h21>", 83, [(83, 0.99)])

    assert "<h21>" not in markup
    assert "&lt;h21&gt;" in markup
    assert "Top 1 aday" in markup
    assert markup.count('role="listitem"') == 1


def test_top_k_card_renders_empty_state_without_progressbar():
    markup = render_top_k_card("h21", 83, [])

    assert "Top 0 aday" in markup
    assert "Aday bulunmuyor." in markup
    assert 'role="progressbar"' not in markup


@pytest.mark.parametrize("probability", [-0.01, 1.01])
def test_top_k_card_rejects_out_of_range_probabilities(probability: float):
    with pytest.raises(ValueError, match="between 0 and 1"):
        render_top_k_card("h11", 1, [(1, probability)])


def test_matrix_type_card_renders_exact_named_pattern_and_source():
    classification = classify_cicy_matrix([[5]])

    markup = matrix_type_card_html(classification)

    assert "Tam konfigürasyon deseni eşleşmesi" in markup
    assert "Quintic" in markup
    assert "P^4" in markup
    assert "Kodimensiyon" in markup
    assert "(5)" in markup
    assert "Quintic threefold" in markup
    assert classification.reference_url in markup
    assert 'rel="noopener noreferrer"' in markup
    assert "cy-matrix-type--named-pattern" in markup


def test_matrix_type_card_renders_structural_fallback_without_invented_source():
    classification = classify_cicy_matrix([[1, 1], [2, 1], [1, 2]])

    markup = matrix_type_card_html(classification)

    assert "Yapısal tanım" in markup
    assert "Adlandırılmamış CICY-tipi konfigürasyon" in markup
    assert "P^1 × P^2 × P^2" in markup
    assert "(1, 2, 1), (1, 1, 2)" in markup
    assert "Doğrulanmış adlandırılmış bir konfigürasyon deseni eşleşmedi" in markup
    assert "<a " not in markup


def test_matrix_type_card_renders_invalid_state_without_assigning_a_type():
    classification = classify_cicy_matrix([[1, 1], [1, 1]])

    markup = matrix_type_card_html(classification)

    assert "Sınıflandırma kullanılamıyor" in markup
    assert "Matris tipi atanmadı" in markup
    assert "Deterministik doğrulama geçilmedi" in markup
    assert "Expected complex dimension 3" in markup
    assert "cy-matrix-type--invalid" in markup


def test_status_and_header_helpers_escape_labels():
    assert "&lt;unsafe&gt;" in status_pill_html("<unsafe>", tone="positive")
    assert "&lt;unsafe&gt;" in result_header_html("<unsafe>", "01")


def test_explanation_cards_are_structured_and_escape_dynamic_copy():
    markup = explanation_cards_html(
        (
            ExplanationSection("summary", "Sonuç özeti", "h11=1"),
            ExplanationSection(
                "boundary",
                "Bilimsel sınır",
                "<script>unsafe</script>",
            ),
        )
    )

    assert 'aria-label="Açıklama özeti"' in markup
    assert "cy-explanation-card--summary" in markup
    assert "cy-explanation-card--boundary" in markup
    assert "<script>" not in markup
    assert "&lt;script&gt;unsafe&lt;/script&gt;" in markup


def test_local_stylesheet_contains_tokens_motion_and_reduced_motion():
    css = Path("src/cy_scout/app/assets/cy_scout.css").read_text(encoding="utf-8")

    assert "--cy-bg: #07101a" in css.lower()
    assert "st-key-cy-landscape-shell" in css
    assert "@keyframes cy-surface-enter" in css
    assert "prefers-reduced-motion: reduce" in css
    assert "data-testid" in css
    assert ".cy-top-k__row--selected" in css
    assert "@keyframes cy-top-k-row-reveal" in css
    assert ".st-key-cy-top-k-results" in css
    assert ".st-key-cy-query-landscape" in css
    assert ".cy-matrix-type" in css
    assert ".st-key-cy-result-matrix-type" in css


def test_local_stylesheet_restores_contrast_and_branded_form_controls():
    css = Path("src/cy_scout/app/assets/cy_scout.css").read_text(encoding="utf-8")

    assert '[data-testid="stButton"] button p' in css
    assert '[data-testid="stFormSubmitButton"] button p' in css
    assert '[data-testid="stTextArea"] textarea' in css
    assert '[data-testid="stNumberInput"] input' in css
    assert '[data-testid="stSegmentedControl"] label:has(input:checked)' in css
    assert "accent-color: var(--cy-cyan)" in css


def test_streamlit_theme_matches_visual_tokens():
    config = tomllib.loads(Path(".streamlit/config.toml").read_text(encoding="utf-8"))

    assert config["client"]["toolbarMode"] == "viewer"
    assert config["theme"]["primaryColor"].lower() == "#48c8e8"
    assert config["theme"]["backgroundColor"].lower() == "#07101a"
    assert config["theme"]["secondaryBackgroundColor"].lower() == "#0d1925"
    assert config["theme"]["textColor"].lower() == "#e7eef5"
