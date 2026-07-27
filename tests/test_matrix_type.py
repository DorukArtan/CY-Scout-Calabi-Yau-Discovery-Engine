from __future__ import annotations

import pytest

from cy_scout.domain.matrix_type import (
    KNOWN_MATRIX_PATTERNS,
    MatrixTypeClassificationError,
    canonical_matrix_signature,
    classify_cicy_matrix,
)


@pytest.mark.parametrize(
    ("matrix", "pattern_id", "display_name"),
    [
        ([[5]], "quintic", "Quintic"),
        ([[3], [3]], "bicubic", "Bicubic"),
        ([[2], [2], [2], [2]], "tetraquadric", "Tetraquadric"),
        (
            [[1, 1], [1, 4]],
            "split_quintic_p1_p4",
            "Split Quintic (P^1 × P^4)",
        ),
        (
            [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
            "symmetric_split_quintic",
            "Symmetric Split Quintic (P^4 × P^4)",
        ),
        (
            [[1, 1], [3, 0], [0, 3]],
            "schoen_split_bicubic",
            "Schoen / Split Bicubic",
        ),
    ],
)
def test_classifies_verified_named_patterns(matrix, pattern_id, display_name):
    result = classify_cicy_matrix(matrix)

    assert result.kind == "named_pattern"
    assert result.pattern_id == pattern_id
    assert result.display_name == display_name
    assert result.ambient_dimensions == tuple(sum(row) - 1 for row in matrix)
    assert result.codimension == len(matrix[0])
    assert result.validation_errors == ()
    assert result.reference_url.startswith("https://")


@pytest.mark.parametrize(
    ("matrix", "expected_pattern_id"),
    [
        ([[3, 0], [0, 3], [1, 1]], "schoen_split_bicubic"),
        ([[4, 1], [1, 1]], "split_quintic_p1_p4"),
        (
            [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
            ],
            "symmetric_split_quintic",
        ),
    ],
)
def test_named_matching_is_invariant_to_row_and_column_permutations(
    matrix,
    expected_pattern_id,
):
    result = classify_cicy_matrix(matrix)

    assert result.kind == "named_pattern"
    assert result.pattern_id == expected_pattern_id


def test_canonical_signature_is_exactly_permutation_invariant():
    original = [[1, 1], [3, 0], [0, 3]]
    permuted = [[3, 0], [0, 3], [1, 1]]
    columns_swapped = [[1, 1], [0, 3], [3, 0]]

    assert canonical_matrix_signature(original) == canonical_matrix_signature(permuted)
    assert canonical_matrix_signature(original) == canonical_matrix_signature(
        columns_swapped
    )
    assert canonical_matrix_signature(original) != canonical_matrix_signature(
        [[1, 1], [2, 1], [1, 2]]
    )


def test_returns_structural_description_without_inventing_a_name():
    matrix = [[1, 1], [2, 1], [1, 2]]

    result = classify_cicy_matrix(matrix)

    assert result.kind == "structural"
    assert result.pattern_id is None
    assert result.display_name is None
    assert result.aliases == ()
    assert result.reference_url is None
    assert result.ambient_dimensions == (1, 2, 2)
    assert result.ambient_space == "P^1 × P^2 × P^2"
    assert result.codimension == 2
    assert result.polynomial_multidegrees == ((1, 2, 1), (1, 1, 2))
    assert "No verified named pattern matched" in result.description


def test_invalid_matrix_is_not_structurally_classified():
    result = classify_cicy_matrix([[1, 1], [1, 1]])

    assert result.kind == "invalid"
    assert result.pattern_id is None
    assert result.display_name is None
    assert result.ambient_dimensions is None
    assert result.ambient_space is None
    assert result.codimension is None
    assert result.polynomial_multidegrees == ()
    assert result.validation_errors == (
        "Expected complex dimension 3, got complex dimension 0.",
    )
    assert "validation failed" in result.description


def test_pattern_registry_uses_unique_ids_and_signatures():
    pattern_ids = [pattern.pattern_id for pattern in KNOWN_MATRIX_PATTERNS]
    signatures = [pattern.canonical_signature for pattern in KNOWN_MATRIX_PATTERNS]

    assert len(pattern_ids) == len(set(pattern_ids))
    assert len(signatures) == len(set(signatures))


def test_every_named_pattern_survives_reversed_rows_and_columns():
    for pattern in KNOWN_MATRIX_PATTERNS:
        permuted = [list(reversed(row)) for row in reversed(pattern.matrix)]

        result = classify_cicy_matrix(permuted)

        assert result.kind == "named_pattern"
        assert result.pattern_id == pattern.pattern_id


@pytest.mark.parametrize(
    "matrix",
    [
        [],
        [[1], [1, 2]],
        [[True]],
    ],
)
def test_canonical_signature_rejects_invalid_inputs(matrix):
    with pytest.raises(MatrixTypeClassificationError):
        canonical_matrix_signature(matrix)


def test_canonical_signature_rejects_unbounded_axis_search():
    matrix = [[row * 9 + column for column in range(9)] for row in range(9)]

    with pytest.raises(
        MatrixTypeClassificationError,
        match="exact canonicalization would require 362,880 axis permutations",
    ):
        canonical_matrix_signature(matrix)
