from __future__ import annotations

import json
from dataclasses import dataclass

from cy_scout.domain.matrix_type import KNOWN_MATRIX_PATTERNS


@dataclass(frozen=True)
class MatrixPreset:
    preset_id: str
    label: str
    matrix_text: str


VERIFIED_MATRIX_PRESETS = tuple(
    MatrixPreset(
        preset_id=pattern.pattern_id,
        label=pattern.display_name,
        matrix_text=json.dumps(pattern.matrix, separators=(",", ":")),
    )
    for pattern in KNOWN_MATRIX_PATTERNS
)

QUICK_MATRIX_PRESET_IDS = (
    "quintic",
    "bicubic",
    "schoen_split_bicubic",
)


def matrix_preset(preset_id: str) -> MatrixPreset:
    for preset in VERIFIED_MATRIX_PRESETS:
        if preset.preset_id == preset_id:
            return preset
    raise KeyError(f"Unknown matrix preset: {preset_id}")
