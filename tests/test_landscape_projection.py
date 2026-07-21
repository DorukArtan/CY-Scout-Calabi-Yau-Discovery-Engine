from __future__ import annotations

import importlib

import numpy as np
import pytest


def _projection_api():
    module = importlib.import_module("cy_scout.landscape.projection")
    assert hasattr(module, "LandscapeProjectionError")
    assert hasattr(module, "project_scaled_embedding")
    return module.LandscapeProjectionError, module.project_scaled_embedding


def test_projects_scaled_embedding_with_exported_pca_formula():
    _, project_scaled_embedding = _projection_api()
    embedding = np.zeros(192)
    embedding[:4] = [3.0, 5.0, 7.0, 11.0]
    mean = np.zeros(192)
    mean[:4] = [1.0, 2.0, 3.0, 4.0]
    components = np.zeros((3, 192))
    components[0, 0] = 1.0
    components[1, 1] = 0.5
    components[2, 2] = 0.25

    coordinate = project_scaled_embedding(embedding, components, mean)

    assert coordinate == pytest.approx((2.0, 1.5, 1.0))
    assert all(isinstance(value, float) for value in coordinate)


@pytest.mark.parametrize(
    ("embedding", "components", "mean", "message"),
    [
        (np.zeros(191), np.zeros((3, 192)), np.zeros(192), "scaled_embedding"),
        (np.zeros(192), np.zeros((2, 192)), np.zeros(192), "pca_components"),
        (np.zeros(192), np.zeros((3, 192)), np.zeros(191), "pca_mean"),
        (
            np.concatenate((np.asarray([np.nan]), np.zeros(191))),
            np.zeros((3, 192)),
            np.zeros(192),
            "finite",
        ),
    ],
)
def test_rejects_invalid_projection_inputs(embedding, components, mean, message):
    error_type, project_scaled_embedding = _projection_api()

    with pytest.raises(error_type, match=message):
        project_scaled_embedding(embedding, components, mean)


def test_rejects_non_finite_projection_result():
    error_type, project_scaled_embedding = _projection_api()
    embedding = np.zeros(192)
    embedding[0] = 1e308
    components = np.zeros((3, 192))
    components[0, 0] = 1e308

    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(error_type, match="projection result"):
            project_scaled_embedding(
                embedding,
                components,
                np.zeros(192),
            )
