"""Domain logic for CICY-style matrices."""

from cy_scout.domain.matrix_type import (
    KNOWN_MATRIX_PATTERNS,
    KnownMatrixPattern,
    MatrixTypeClassification,
    MatrixTypeClassificationError,
    canonical_matrix_signature,
    classify_cicy_matrix,
)

__all__ = [
    "KNOWN_MATRIX_PATTERNS",
    "KnownMatrixPattern",
    "MatrixTypeClassification",
    "MatrixTypeClassificationError",
    "canonical_matrix_signature",
    "classify_cicy_matrix",
]
