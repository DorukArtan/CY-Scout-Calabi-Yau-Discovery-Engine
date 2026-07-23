from __future__ import annotations

import numpy as np


class LandscapeNeighborError(ValueError):
    """Raised when nearest landscape records cannot be computed safely."""


def nearest_reference_indices(
    query_embedding,
    reference_embeddings,
    *,
    limit: int = 5,
) -> tuple[tuple[int, float], ...]:
    """Return nearest reference indices in the 192-dimensional embedding space."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise LandscapeNeighborError("limit must be a positive integer")

    query = _finite_array(query_embedding, "query_embedding")
    references = _finite_array(reference_embeddings, "reference_embeddings")
    if query.shape != (192,):
        raise LandscapeNeighborError(
            f"query_embedding must have shape (192,); got {query.shape}"
        )
    if references.ndim != 2 or references.shape[1:] != (192,):
        raise LandscapeNeighborError(
            "reference_embeddings must have shape (N, 192); "
            f"got {references.shape}"
        )
    if references.shape[0] == 0:
        raise LandscapeNeighborError("reference_embeddings must contain records")

    with np.errstate(over="ignore", invalid="ignore"):
        distances = np.linalg.norm(references - query, axis=1)
    if not np.isfinite(distances).all():
        raise LandscapeNeighborError(
            "nearest-neighbor distances must contain only finite values"
        )

    indices = np.arange(references.shape[0])
    ordered_indices = np.lexsort((indices, distances))[:limit]
    return tuple((int(index), float(distances[index])) for index in ordered_indices)


def _finite_array(value, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise LandscapeNeighborError(f"{name} must be numeric") from exc
    if not np.isfinite(array).all():
        raise LandscapeNeighborError(f"{name} must contain only finite values")
    return array
