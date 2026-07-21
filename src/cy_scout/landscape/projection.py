from __future__ import annotations

import numpy as np


class LandscapeProjectionError(ValueError):
    """Raised when a query embedding cannot be projected safely."""


def project_scaled_embedding(
    scaled_embedding,
    pca_components,
    pca_mean,
) -> tuple[float, float, float]:
    """Project one scaled embedding with exported non-whitened PCA state."""
    embedding = _finite_array(scaled_embedding, "scaled_embedding")
    components = _finite_array(pca_components, "pca_components")
    mean = _finite_array(pca_mean, "pca_mean")

    if embedding.shape != (192,):
        raise LandscapeProjectionError(
            f"scaled_embedding must have shape (192,); got {embedding.shape}"
        )
    if components.shape != (3, 192):
        raise LandscapeProjectionError(
            f"pca_components must have shape (3, 192); got {components.shape}"
        )
    if mean.shape != (192,):
        raise LandscapeProjectionError(
            f"pca_mean must have shape (192,); got {mean.shape}"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        coordinate = (embedding - mean) @ components.T
    if coordinate.shape != (3,) or not np.isfinite(coordinate).all():
        raise LandscapeProjectionError(
            "projection result must contain three finite values"
        )
    return tuple(float(value) for value in coordinate)


def _finite_array(value, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise LandscapeProjectionError(f"{name} must be numeric") from exc
    if not np.isfinite(array).all():
        raise LandscapeProjectionError(f"{name} must contain only finite values")
    return array
