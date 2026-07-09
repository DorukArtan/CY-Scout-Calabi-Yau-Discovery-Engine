from __future__ import annotations

from cy_scout.schemas import ValidationResult


def validate_cicy_matrix(
    matrix: list[list[int]],
    ambient_dimensions: list[int] | None = None,
) -> ValidationResult:
    """Validate a CICY-style configuration matrix using deterministic checks."""
    warnings: list[str] = []
    errors: list[str] = []

    if not matrix:
        return ValidationResult(
            valid=False,
            matrix_shape=None,
            ambient_dimensions=None,
            num_polynomials=None,
            complex_dimension=None,
            warnings=warnings,
            errors=["Matrix must be non-empty."],
        )

    if not all(isinstance(row, list) and row for row in matrix):
        return ValidationResult(
            valid=False,
            matrix_shape=None,
            ambient_dimensions=None,
            num_polynomials=None,
            complex_dimension=None,
            warnings=warnings,
            errors=["Matrix rows must be non-empty lists."],
        )

    row_count = len(matrix)
    col_count = len(matrix[0])

    if any(len(row) != col_count for row in matrix):
        errors.append("Matrix must be rectangular.")

    for row in matrix:
        for entry in row:
            if isinstance(entry, bool) or not isinstance(entry, int):
                errors.append("Matrix entries must be integers.")
                break
        if errors and errors[-1] == "Matrix entries must be integers.":
            break

    if not errors and any(entry < 0 for row in matrix for entry in row):
        errors.append("Matrix entries must be nonnegative.")

    if not errors:
        if any(sum(row) == 0 for row in matrix):
            errors.append("Matrix must not contain an all-zero row.")
        for col_index in range(col_count):
            if sum(matrix[row_index][col_index] for row_index in range(row_count)) == 0:
                errors.append("Matrix must not contain an all-zero column.")
                break

    derived_dimensions: list[int] | None = None
    if not errors:
        row_sums = [sum(row) for row in matrix]
        if ambient_dimensions is None:
            derived_dimensions = [row_sum - 1 for row_sum in row_sums]
        else:
            if len(ambient_dimensions) != row_count:
                errors.append("Ambient dimensions must have one value per matrix row.")
            elif any(dim < 0 for dim in ambient_dimensions):
                errors.append("Ambient dimensions must be nonnegative.")
            else:
                derived_dimensions = list(ambient_dimensions)
                for index, row_sum in enumerate(row_sums):
                    if row_sum != derived_dimensions[index] + 1:
                        errors.append(
                            "Each row sum must equal the corresponding ambient dimension plus 1."
                        )
                        break

    complex_dimension: int | None = None
    if derived_dimensions is not None:
        complex_dimension = sum(derived_dimensions) - col_count
        if complex_dimension != 3:
            errors.append(
                f"Expected complex dimension 3, got complex dimension {complex_dimension}."
            )

    return ValidationResult(
        valid=not errors,
        matrix_shape=(row_count, col_count),
        ambient_dimensions=derived_dimensions,
        num_polynomials=col_count,
        complex_dimension=complex_dimension,
        warnings=warnings,
        errors=errors,
    )
