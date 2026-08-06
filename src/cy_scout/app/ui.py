from __future__ import annotations

from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Literal

import streamlit as st

from cy_scout.app.analysis_explanation import ExplanationSection, structure_summary
from cy_scout.domain.matrix_type import MatrixTypeClassification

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
            selected_markup = '<span class="cy-top-k__selected">Seçilen</span>'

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
            f'aria-label="{escaped_target} {_escaped(candidate_value)} olasılığı">'
            f'<span class="cy-top-k__fill" style="width: {percentage_text}%"></span>'
            "</div>"
            "</div>"
        )

    count = len(candidates)
    candidate_label = "aday"
    if rows:
        body_markup = f'<div class="cy-top-k__list" role="list">{"".join(rows)}</div>'
    else:
        body_markup = '<p class="cy-top-k__empty">Aday bulunmuyor.</p>'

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


def matrix_type_card_html(classification: MatrixTypeClassification) -> str:
    """Build a deterministic matrix-classification card."""
    kind_class = classification.kind.replace("_", "-")
    kind_labels = {
        "named_pattern": "Tam konfigürasyon deseni eşleşmesi",
        "structural": "Yapısal tanım",
        "invalid": "Sınıflandırma kullanılamıyor",
    }
    titles = {
        "named_pattern": classification.display_name or "Adlandırılmış konfigürasyon deseni",
        "structural": "Adlandırılmamış CICY-tipi konfigürasyon",
        "invalid": "Matris tipi atanmadı",
    }

    facts: list[tuple[str, str]] = []
    if classification.ambient_space is not None:
        facts.append(("Ortam çarpımı", classification.ambient_space))
    if classification.codimension is not None:
        facts.append(("Kodimensiyon", str(classification.codimension)))
    if classification.polynomial_multidegrees:
        multidegrees = ", ".join(
            "(" + ", ".join(str(value) for value in multidegree) + ")"
            for multidegree in classification.polynomial_multidegrees
        )
        facts.append(("Polinom çoklu dereceleri", multidegrees))

    facts_markup = "".join(
        '<div class="cy-matrix-type__fact">'
        f'<span class="cy-matrix-type__fact-label">{_escaped(label)}</span>'
        f'<span class="cy-matrix-type__fact-value">{_escaped(value)}</span>'
        "</div>"
        for label, value in facts
    )
    if facts_markup:
        facts_markup = f'<div class="cy-matrix-type__facts">{facts_markup}</div>'

    aliases_markup = ""
    if classification.aliases:
        aliases_markup = (
            '<p class="cy-matrix-type__aliases">'
            "<span>Diğer adları</span> "
            f"{_escaped(', '.join(classification.aliases))}"
            "</p>"
        )

    errors_markup = ""
    if classification.validation_errors:
        error_items = "".join(
            f"<li>{_escaped(error)}</li>"
            for error in classification.validation_errors
        )
        errors_markup = (
            '<ul class="cy-matrix-type__errors" aria-label="Validation errors">'
            f"{error_items}"
            "</ul>"
        )

    reference_markup = ""
    if classification.reference_url is not None:
        if not classification.reference_url.startswith("https://"):
            raise ValueError("matrix type reference URL must use HTTPS")
        reference_markup = (
            '<a class="cy-matrix-type__reference" '
            f'href="{_escaped(classification.reference_url)}" '
            'target="_blank" rel="noopener noreferrer">'
            "Bilimsel kaynak ↗"
            "</a>"
        )

    return (
        f'<section class="cy-matrix-type cy-matrix-type--{kind_class}" '
        'aria-label="Matris sınıflandırması">'
        '<div class="cy-matrix-type__header">'
        '<div>'
        f'<span class="cy-matrix-type__eyebrow">{kind_labels[classification.kind]}</span>'
        f'<h3 class="cy-matrix-type__title">{_escaped(titles[classification.kind])}</h3>'
        "</div>"
        '<span class="cy-matrix-type__method">DETERMİNİSTİK</span>'
        "</div>"
        f'<p class="cy-matrix-type__description">{_escaped(structure_summary(classification))}</p>'
        f"{facts_markup}"
        f"{aliases_markup}"
        f"{errors_markup}"
        f"{reference_markup}"
        "</section>"
    )


def explanation_cards_html(sections: Sequence[ExplanationSection]) -> str:
    """Build an escaped, structured explanation grid."""
    allowed_ids = {"summary", "structure", "familiarity", "boundary"}
    cards: list[str] = []
    for index, section in enumerate(sections, start=1):
        if section.section_id not in allowed_ids:
            raise ValueError(f"unknown explanation section: {section.section_id!r}")
        cards.append(
            f'<article class="cy-explanation-card cy-explanation-card--{section.section_id}">'
            f'<span class="cy-explanation-card__index">{index:02d}</span>'
            f'<h3 class="cy-explanation-card__title">{_escaped(section.title)}</h3>'
            f'<p class="cy-explanation-card__body">{_escaped(section.body)}</p>'
            "</article>"
        )
    return (
        '<section class="cy-explanation-grid" aria-label="Açıklama özeti">'
        f'{"".join(cards)}'
        "</section>"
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
