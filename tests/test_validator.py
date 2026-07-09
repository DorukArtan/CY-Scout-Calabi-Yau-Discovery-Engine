from cy_scout.domain.cicy import validate_cicy_matrix


def test_sample_matrix_is_valid():
    result = validate_cicy_matrix([[3, 0, 1], [0, 3, 1]])

    assert result.valid is True
    assert result.matrix_shape == (2, 3)
    assert result.ambient_dimensions == [3, 3]
    assert result.num_polynomials == 3
    assert result.complex_dimension == 3
    assert result.errors == []


def test_negative_entries_are_invalid():
    result = validate_cicy_matrix([[3, -1, 1], [0, 3, 1]])

    assert result.valid is False
    assert any("nonnegative" in error for error in result.errors)


def test_all_zero_column_is_invalid():
    result = validate_cicy_matrix([[3, 0, 1], [0, 0, 1]])

    assert result.valid is False
    assert any("zero column" in error for error in result.errors)


def test_wrong_dimension_is_invalid():
    result = validate_cicy_matrix([[1, 1], [1, 1]])

    assert result.valid is False
    assert result.complex_dimension == 0
    assert any("complex dimension" in error for error in result.errors)
