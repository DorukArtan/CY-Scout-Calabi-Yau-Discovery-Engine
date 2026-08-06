import pytest

from cy_scout.app.analysis_state import matrix_input_changed
from cy_scout.app.matrix_input import (
    QUICK_MATRIX_PRESET_IDS,
    VERIFIED_MATRIX_PRESETS,
    matrix_preset,
)
from cy_scout.domain.matrix_io import parse_matrix_text
from cy_scout.domain.matrix_type import classify_cicy_matrix


def test_every_ui_preset_is_a_verified_named_configuration():
    assert len(VERIFIED_MATRIX_PRESETS) == 6

    for preset in VERIFIED_MATRIX_PRESETS:
        matrix = parse_matrix_text(preset.matrix_text)
        classification = classify_cicy_matrix(matrix)

        assert classification.kind == "named_pattern"
        assert classification.pattern_id == preset.preset_id
        assert classification.display_name == preset.label


def test_quick_presets_prioritize_three_distinct_input_shapes():
    assert QUICK_MATRIX_PRESET_IDS == (
        "quintic",
        "bicubic",
        "schoen_split_bicubic",
    )

    assert matrix_preset("quintic").matrix_text == "[[5]]"
    assert matrix_preset("bicubic").matrix_text == "[[3],[3]]"
    assert matrix_preset("schoen_split_bicubic").matrix_text == (
        "[[1,1],[3,0],[0,3]]"
    )


def test_unknown_matrix_preset_is_rejected():
    with pytest.raises(KeyError, match="Unknown matrix preset"):
        matrix_preset("not-a-preset")


def test_matrix_input_change_detection_is_exact_and_safe_without_a_snapshot():
    assert not matrix_input_changed("[[5]]", "[[5]]")
    assert matrix_input_changed("[[3],[3]]", "[[5]]")
    assert matrix_input_changed("[[5]] ", "[[5]]")
    assert matrix_input_changed("[[5]]", None)
