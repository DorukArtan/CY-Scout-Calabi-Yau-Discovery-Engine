from __future__ import annotations

import pytest

from cy_scout.landscape.familiarity import (
    EXACT_EMBEDDING_MATCH_TOLERANCE,
    LandscapeFamiliarityError,
    assess_landscape_familiarity,
    is_near_exact_embedding_match,
)


@pytest.mark.parametrize(
    ("distance", "expected_label"),
    [
        (0.0, "familiar"),
        (7.0, "familiar"),
        (7.1, "edge"),
        (12.0, "edge"),
        (12.1, "outside"),
    ],
)
def test_assesses_familiarity_from_full_embedding_distance(
    distance: float,
    expected_label: str,
):
    assessment = assess_landscape_familiarity(
        distance,
        p90_distance=7.0,
        p99_distance=12.0,
    )

    assert assessment.label == expected_label
    assert assessment.nearest_distance == distance
    assert assessment.p90_distance == 7.0
    assert assessment.p99_distance == 12.0


def test_detects_only_near_zero_embedding_matches():
    assert EXACT_EMBEDDING_MATCH_TOLERANCE == pytest.approx(1e-4)
    assert is_near_exact_embedding_match(7.5e-6)
    assert is_near_exact_embedding_match(EXACT_EMBEDDING_MATCH_TOLERANCE)
    assert not is_near_exact_embedding_match(1.01e-4)


@pytest.mark.parametrize(
    ("distance", "p90", "p99", "message"),
    [
        (-1.0, 7.0, 12.0, "nearest_distance"),
        (float("nan"), 7.0, 12.0, "nearest_distance"),
        (1.0, -1.0, 12.0, "p90_distance"),
        (1.0, 13.0, 12.0, "ordered"),
        (True, 7.0, 12.0, "nearest_distance"),
    ],
)
def test_rejects_invalid_familiarity_inputs(distance, p90, p99, message):
    with pytest.raises(LandscapeFamiliarityError, match=message):
        assess_landscape_familiarity(
            distance,
            p90_distance=p90,
            p99_distance=p99,
        )


@pytest.mark.parametrize("tolerance", [-1.0, float("inf"), True])
def test_rejects_invalid_match_tolerance(tolerance):
    with pytest.raises(LandscapeFamiliarityError, match="tolerance"):
        is_near_exact_embedding_match(0.0, tolerance=tolerance)
