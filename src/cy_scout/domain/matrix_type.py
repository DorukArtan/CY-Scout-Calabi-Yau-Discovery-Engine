from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from math import factorial
from typing import Literal

from cy_scout.domain.cicy import validate_cicy_matrix

CanonicalMatrixSignature = tuple[int, int, tuple[tuple[int, ...], ...]]
MAX_CANONICAL_PERMUTATIONS = 100_000


class MatrixTypeClassificationError(ValueError):
    """Raised when an exact permutation-invariant signature cannot be built."""


@dataclass(frozen=True)
class KnownMatrixPattern:
    pattern_id: str
    display_name: str
    matrix: tuple[tuple[int, ...], ...]
    aliases: tuple[str, ...]
    reference_url: str
    canonical_signature: CanonicalMatrixSignature = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "canonical_signature",
            canonical_matrix_signature(self.matrix),
        )


@dataclass(frozen=True)
class MatrixTypeClassification:
    kind: Literal["named_pattern", "structural", "invalid"]
    pattern_id: str | None
    display_name: str | None
    aliases: tuple[str, ...]
    ambient_dimensions: tuple[int, ...] | None
    ambient_space: str | None
    codimension: int | None
    polynomial_multidegrees: tuple[tuple[int, ...], ...]
    description: str
    reference_url: str | None
    validation_errors: tuple[str, ...]


def canonical_matrix_signature(
    matrix,
) -> CanonicalMatrixSignature:
    """Build an exact signature invariant under independent row/column permutations."""
    normalized = _normalized_integer_matrix(matrix)
    row_count = len(normalized)
    column_count = len(normalized[0])

    working = normalized
    if row_count < column_count:
        working = tuple(zip(*normalized, strict=True))

    permutation_width = len(working[0])
    permutation_count = factorial(permutation_width)
    if permutation_count > MAX_CANONICAL_PERMUTATIONS:
        raise MatrixTypeClassificationError(
            "exact canonicalization would require "
            f"{permutation_count:,} axis permutations; "
            f"limit is {MAX_CANONICAL_PERMUTATIONS:,}"
        )

    canonical_rows = min(
        tuple(
            sorted(
                tuple(row[index] for index in axis_permutation)
                for row in working
            )
        )
        for axis_permutation in permutations(range(permutation_width))
    )
    return row_count, column_count, canonical_rows


def classify_cicy_matrix(matrix: list[list[int]]) -> MatrixTypeClassification:
    """Classify verified named configurations or return a structural description."""
    validation = validate_cicy_matrix(matrix)
    if not validation.valid:
        return MatrixTypeClassification(
            kind="invalid",
            pattern_id=None,
            display_name=None,
            aliases=(),
            ambient_dimensions=None,
            ambient_space=None,
            codimension=None,
            polynomial_multidegrees=(),
            description=(
                "Matrix type is unavailable because deterministic CICY validation failed."
            ),
            reference_url=None,
            validation_errors=tuple(validation.errors),
        )

    ambient_dimensions = tuple(validation.ambient_dimensions or ())
    codimension = int(validation.num_polynomials or 0)
    multidegrees = _polynomial_multidegrees(matrix)
    ambient_space = _ambient_space(ambient_dimensions)
    shape = (len(matrix), len(matrix[0]))

    pattern = None
    if shape in _PATTERN_SHAPES:
        pattern = _PATTERN_BY_SIGNATURE.get(canonical_matrix_signature(matrix))

    structural_summary = (
        f"CICY-style configuration in {ambient_space} with "
        f"codimension {codimension} and polynomial multidegrees "
        f"{_format_multidegrees(multidegrees)}."
    )
    if pattern is None:
        return MatrixTypeClassification(
            kind="structural",
            pattern_id=None,
            display_name=None,
            aliases=(),
            ambient_dimensions=ambient_dimensions,
            ambient_space=ambient_space,
            codimension=codimension,
            polynomial_multidegrees=multidegrees,
            description=(
                f"{structural_summary} No verified named pattern matched."
            ),
            reference_url=None,
            validation_errors=(),
        )

    return MatrixTypeClassification(
        kind="named_pattern",
        pattern_id=pattern.pattern_id,
        display_name=pattern.display_name,
        aliases=pattern.aliases,
        ambient_dimensions=ambient_dimensions,
        ambient_space=ambient_space,
        codimension=codimension,
        polynomial_multidegrees=multidegrees,
        description=(
            f"Verified named configuration pattern: {pattern.display_name}. "
            f"{structural_summary}"
        ),
        reference_url=pattern.reference_url,
        validation_errors=(),
    )


def _normalized_integer_matrix(matrix) -> tuple[tuple[int, ...], ...]:
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise MatrixTypeClassificationError("matrix must contain rows")
    if not all(isinstance(row, (list, tuple)) and row for row in matrix):
        raise MatrixTypeClassificationError("matrix rows must be non-empty")
    column_count = len(matrix[0])
    if any(len(row) != column_count for row in matrix):
        raise MatrixTypeClassificationError("matrix must be rectangular")
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for row in matrix
        for value in row
    ):
        raise MatrixTypeClassificationError("matrix entries must be integers")
    return tuple(tuple(row) for row in matrix)


def _polynomial_multidegrees(
    matrix: list[list[int]],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(row[column_index] for row in matrix)
        for column_index in range(len(matrix[0]))
    )


def _ambient_space(ambient_dimensions: tuple[int, ...]) -> str:
    return " × ".join(f"P^{dimension}" for dimension in ambient_dimensions)


def _format_multidegrees(
    multidegrees: tuple[tuple[int, ...], ...],
) -> str:
    return ", ".join(
        "(" + ", ".join(str(value) for value in multidegree) + ")"
        for multidegree in multidegrees
    )


KNOWN_MATRIX_PATTERNS = (
    KnownMatrixPattern(
        pattern_id="quintic",
        display_name="Quintic",
        matrix=((5,),),
        aliases=("Quintic threefold",),
        reference_url="https://doi.org/10.1007/s00220-020-03838-6",
    ),
    KnownMatrixPattern(
        pattern_id="bicubic",
        display_name="Bicubic",
        matrix=((3,), (3,)),
        aliases=("Bi-cubic",),
        reference_url="https://doi.org/10.21468/SciPostPhys.15.4.146",
    ),
    KnownMatrixPattern(
        pattern_id="tetraquadric",
        display_name="Tetraquadric",
        matrix=((2,), (2,), (2,), (2,)),
        aliases=("Tetra-quadric",),
        reference_url="https://arxiv.org/abs/2505.12948",
    ),
    KnownMatrixPattern(
        pattern_id="split_quintic_p1_p4",
        display_name="Split Quintic (P^1 × P^4)",
        matrix=((1, 1), (1, 4)),
        aliases=("Non-symmetric split quintic",),
        reference_url="https://doi.org/10.21468/SciPostPhys.20.2.028",
    ),
    KnownMatrixPattern(
        pattern_id="symmetric_split_quintic",
        display_name="Symmetric Split Quintic (P^4 × P^4)",
        matrix=((1, 1, 1, 1, 1), (1, 1, 1, 1, 1)),
        aliases=("Split quintic in P^4 × P^4",),
        reference_url="https://doi.org/10.21468/SciPostPhys.15.4.146",
    ),
    KnownMatrixPattern(
        pattern_id="schoen_split_bicubic",
        display_name="Schoen / Split Bicubic",
        matrix=((1, 1), (3, 0), (0, 3)),
        aliases=("Schoen manifold", "Split bicubic"),
        reference_url="https://doi.org/10.1007/s00220-020-03838-6",
    ),
)

_PATTERN_BY_SIGNATURE = {
    pattern.canonical_signature: pattern for pattern in KNOWN_MATRIX_PATTERNS
}
_PATTERN_SHAPES = {
    (len(pattern.matrix), len(pattern.matrix[0]))
    for pattern in KNOWN_MATRIX_PATTERNS
}
