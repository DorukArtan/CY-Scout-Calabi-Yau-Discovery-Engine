import tomllib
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

    assert config["theme"]["primaryColor"].lower() == "#48c8e8"
    assert config["theme"]["backgroundColor"].lower() == "#07101a"
    assert config["theme"]["secondaryBackgroundColor"].lower() == "#0d1925"
    assert config["theme"]["textColor"].lower() == "#e7eef5"
