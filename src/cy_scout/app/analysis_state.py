from __future__ import annotations

from dataclasses import dataclass

LANDSCAPE_HANDOFF_KEY = "cy_landscape_handoff"


@dataclass(frozen=True)
class LandscapeHandoff:
    cicy_id: str
    h11: int
    h21: int
    matrix_shape: tuple[int, int]


def matrix_input_changed(
    current_matrix_text: str,
    analyzed_matrix_text: str | None,
) -> bool:
    """Return whether the visible input differs from the last analyzed text."""
    return analyzed_matrix_text is None or current_matrix_text != analyzed_matrix_text
