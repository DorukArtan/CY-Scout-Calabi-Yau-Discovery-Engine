from __future__ import annotations

import importlib

import numpy as np
import pytest


def _neighbors_api():
    module = importlib.import_module("cy_scout.landscape.neighbors")
    assert hasattr(module, "LandscapeNeighborError")
    assert hasattr(module, "nearest_reference_indices")
    return module.LandscapeNeighborError, module.nearest_reference_indices


def test_returns_nearest_reference_indices_with_stable_tie_order():
    _, nearest_reference_indices = _neighbors_api()
    query = np.zeros(192)
    references = np.zeros((6, 192))
    references[:, 0] = [2.0, -1.0, 0.0, 1.0, 1.0, 3.0]

    neighbors = nearest_reference_indices(query, references, limit=5)

    assert neighbors == (
        (2, 0.0),
        (1, 1.0),
        (3, 1.0),
        (4, 1.0),
        (0, 2.0),
    )


def test_caps_neighbor_count_at_available_reference_count():
    _, nearest_reference_indices = _neighbors_api()

    neighbors = nearest_reference_indices(
        np.zeros(192),
        np.zeros((2, 192)),
        limit=5,
    )

    assert neighbors == ((0, 0.0), (1, 0.0))


@pytest.mark.parametrize(
    ("query", "references", "limit", "message"),
    [
        (np.zeros(191), np.zeros((2, 192)), 1, "query_embedding"),
        (np.zeros(192), np.zeros((2, 191)), 1, "reference_embeddings"),
        (np.zeros(192), np.zeros((0, 192)), 1, "must contain records"),
        (
            np.concatenate((np.asarray([np.nan]), np.zeros(191))),
            np.zeros((2, 192)),
            1,
            "finite",
        ),
        (
            np.zeros(192),
            np.concatenate(
                (
                    np.full((1, 1), np.nan),
                    np.zeros((1, 191)),
                ),
                axis=1,
            ),
            1,
            "finite",
        ),
        (np.zeros(192), np.zeros((2, 192)), 0, "positive integer"),
        (np.zeros(192), np.zeros((2, 192)), True, "positive integer"),
    ],
)
def test_rejects_invalid_neighbor_inputs(query, references, limit, message):
    error_type, nearest_reference_indices = _neighbors_api()

    with pytest.raises(error_type, match=message):
        nearest_reference_indices(query, references, limit=limit)


def test_rejects_non_finite_distances_created_by_subtraction():
    error_type, nearest_reference_indices = _neighbors_api()
    query = np.zeros(192)
    query[0] = 1e308
    references = np.zeros((1, 192))
    references[0, 0] = -1e308

    with pytest.raises(error_type, match="distances"):
        nearest_reference_indices(query, references, limit=1)
