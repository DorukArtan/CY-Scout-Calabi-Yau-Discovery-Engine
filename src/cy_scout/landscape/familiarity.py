from __future__ import annotations

from math import isfinite

from cy_scout.schemas import LandscapeFamiliarity

EXACT_EMBEDDING_MATCH_TOLERANCE = 1e-4


class LandscapeFamiliarityError(ValueError):
    """Raised when embedding familiarity cannot be assessed safely."""


def assess_landscape_familiarity(
    nearest_distance,
    *,
    p90_distance,
    p99_distance,
) -> LandscapeFamiliarity:
    """Classify a query from its nearest distance in the full embedding space."""
    distance = _nonnegative_finite(nearest_distance, "nearest_distance")
    p90 = _nonnegative_finite(p90_distance, "p90_distance")
    p99 = _nonnegative_finite(p99_distance, "p99_distance")
    if p90 > p99:
        raise LandscapeFamiliarityError(
            "p90_distance and p99_distance must be ordered"
        )

    if distance <= p90:
        label = "familiar"
    elif distance <= p99:
        label = "edge"
    else:
        label = "outside"
    return LandscapeFamiliarity(
        label=label,
        nearest_distance=distance,
        p90_distance=p90,
        p99_distance=p99,
    )


def is_near_exact_embedding_match(
    distance,
    *,
    tolerance=EXACT_EMBEDDING_MATCH_TOLERANCE,
) -> bool:
    """Return whether float32-scale embedding distance is effectively zero."""
    numeric_distance = _nonnegative_finite(distance, "distance")
    numeric_tolerance = _nonnegative_finite(tolerance, "tolerance")
    return numeric_distance <= numeric_tolerance


def _nonnegative_finite(value, name: str) -> float:
    if isinstance(value, bool):
        raise LandscapeFamiliarityError(
            f"{name} must be a finite non-negative number"
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise LandscapeFamiliarityError(
            f"{name} must be a finite non-negative number"
        ) from exc
    if not isfinite(numeric) or numeric < 0.0:
        raise LandscapeFamiliarityError(
            f"{name} must be a finite non-negative number"
        )
    return numeric
