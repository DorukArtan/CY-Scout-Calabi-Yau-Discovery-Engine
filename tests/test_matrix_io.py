import pytest

from cy_scout.domain.matrix_io import parse_matrix_text


def test_json_matrix_parsing_works():
    assert parse_matrix_text("[[3,0,1],[0,3,1]]") == [[3, 0, 1], [0, 3, 1]]


def test_whitespace_matrix_parsing_works():
    assert parse_matrix_text("3 0 1\n0 3 1") == [[3, 0, 1], [0, 3, 1]]


def test_non_rectangular_input_raises_value_error():
    with pytest.raises(ValueError, match="rectangular"):
        parse_matrix_text("[[1, 2], [3]]")


def test_empty_input_raises_value_error():
    with pytest.raises(ValueError, match="empty"):
        parse_matrix_text("   ")
