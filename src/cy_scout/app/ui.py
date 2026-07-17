from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Literal

import streamlit as st

ASSET_DIR = Path(__file__).with_name("assets")
STYLESHEET_PATH = ASSET_DIR / "cy_scout.css"
StatusTone = Literal["neutral", "positive", "warning", "danger"]
_STATUS_TONES: frozenset[str] = frozenset(
    {"neutral", "positive", "warning", "danger"}
)


def inject_global_styles() -> None:
    """Load the repository-owned Streamlit stylesheet."""
    stylesheet = STYLESHEET_PATH.read_text(encoding="utf-8")
    st.html(f"<style>{stylesheet}</style>")


def result_header_html(title: str, index: str | None = None) -> str:
    """Build a compact numbered section heading with escaped text."""
    escaped_title = _escaped(title)
    index_markup = ""
    if index is not None:
        index_markup = f'<span class="cy-result-header__index">{_escaped(index)}</span>'
    return (
        '<div class="cy-result-header">'
        f"{index_markup}"
        f'<span class="cy-result-header__title">{escaped_title}</span>'
        '<span class="cy-result-header__line" aria-hidden="true"></span>'
        "</div>"
    )


def metric_row_html(
    label: str,
    value: str | int | float,
    detail: str | None = None,
) -> str:
    """Build an escaped scientific metric row."""
    detail_markup = ""
    if detail is not None:
        detail_markup = f'<span class="cy-metric-row__detail">{_escaped(detail)}</span>'
    return (
        '<div class="cy-metric-row">'
        '<div class="cy-metric-row__copy">'
        f'<span class="cy-metric-row__label">{_escaped(label)}</span>'
        f"{detail_markup}"
        "</div>"
        f'<span class="cy-metric-row__value">{_escaped(value)}</span>'
        "</div>"
    )


def confidence_bar_html(label: str, confidence: float) -> str:
    """Build an accessible confidence bar without changing its source value."""
    numeric_confidence = float(confidence)
    if not 0.0 <= numeric_confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    percentage = numeric_confidence * 100.0
    percentage_text = f"{percentage:.1f}"
    return (
        '<div class="cy-confidence">'
        '<div class="cy-confidence__header">'
        f'<span class="cy-confidence__label">{_escaped(label)}</span>'
        f'<span class="cy-confidence__value">{percentage_text}%</span>'
        "</div>"
        '<div class="cy-confidence__track" '
        'role="progressbar" aria-valuemin="0" aria-valuemax="100" '
        f'aria-valuenow="{percentage_text}" aria-label="{_escaped(label)}">'
        f'<span class="cy-confidence__fill" style="width: {percentage_text}%"></span>'
        "</div>"
        "</div>"
    )


def status_pill_html(label: str, tone: StatusTone = "neutral") -> str:
    """Build an escaped status label using a fixed semantic tone."""
    if tone not in _STATUS_TONES:
        raise ValueError(f"unknown status tone: {tone!r}")
    return (
        f'<span class="cy-status-pill cy-status-pill--{tone}">'
        f'<span class="cy-status-pill__dot" aria-hidden="true"></span>'
        f"{_escaped(label)}"
        "</span>"
    )


def _escaped(value: str | int | float) -> str:
    return escape(str(value), quote=True)
