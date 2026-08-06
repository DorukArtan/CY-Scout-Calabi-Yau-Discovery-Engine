from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

from tests.v4_landscape_factory import write_v4_landscape_bundle


def _loader_api():
    module = importlib.import_module("cy_scout.landscape.v4_bundle")
    return module.V4LandscapeCompatibilityError, module.load_v4_landscape_bundle


def test_loads_valid_v4_landscape_bundle(tmp_path: Path):
    _, load_v4_landscape_bundle = _loader_api()
    bundle = load_v4_landscape_bundle(write_v4_landscape_bundle(tmp_path / "v4.zip"))

    assert bundle.artifact_version == 4
    assert bundle.artifact_type == "cy_scout_multitask_ensemble_landscape"
    assert bundle.reference_embeddings.shape == (6, 192)
    assert bundle.reference_coordinates_3d.shape == (6, 3)
    assert bundle.reference_group_ids.tolist() == [10, 11, 12, 13, 14, 15]
    assert bundle.pca_components.shape == (3, 192)
    assert bundle.pca_mean.shape == (192,)
    np.testing.assert_allclose(bundle.pca_components[:, :3], np.eye(3))
    np.testing.assert_allclose(bundle.pca_mean, np.zeros(192))
    assert bundle.pca_components.flags.writeable is False
    assert bundle.pca_mean.flags.writeable is False
    np.testing.assert_allclose(bundle.pca_explained_variance_ratio, [0.30, 0.15, 0.05])
    assert bundle.reference_records[0]["cicy_id"] == "1"
    assert bundle.different_group_neighbor_quantiles == {
        "p90": 7.0,
        "p99": 12.0,
    }


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("artifact_version", "artifact_version"),
        ("artifact_type", "artifact_type"),
        ("checksum", "checksum"),
        ("missing_member", "required ZIP member"),
        ("non_finite", "finite"),
        ("wrong_embedding_width", "192"),
        ("record_count", "record count"),
        ("duplicate_id", "unique"),
        ("group_mismatch", "group_id"),
        ("object_array", "pickle"),
        ("missing_pca_components", "missing required array"),
        ("missing_pca_mean", "missing required array"),
        ("wrong_pca_components_shape", "pca_components"),
        ("wrong_pca_mean_shape", "pca_mean"),
        ("non_finite_pca", "finite"),
        ("object_pca", "pickle"),
        ("invalid_neighbor_quantiles", "neighbor quantiles"),
        ("invalid_zip", "valid ZIP"),
    ],
)
def test_rejects_incompatible_v4_landscape_bundle(
    tmp_path: Path, mutation: str, message: str
):
    error_type, load_v4_landscape_bundle = _loader_api()
    path = write_v4_landscape_bundle(tmp_path / "v4.zip", mutation=mutation)

    with pytest.raises(error_type, match=message):
        load_v4_landscape_bundle(path)


def test_missing_bundle_keeps_file_not_found_semantics(tmp_path: Path):
    _, load_v4_landscape_bundle = _loader_api()

    with pytest.raises(FileNotFoundError, match="V4 landscape bundle not found"):
        load_v4_landscape_bundle(tmp_path / "missing.zip")


def test_keeps_landscape_compatible_when_optional_quantiles_are_absent(
    tmp_path: Path,
):
    _, load_v4_landscape_bundle = _loader_api()
    bundle = load_v4_landscape_bundle(
        write_v4_landscape_bundle(
            tmp_path / "v4.zip",
            mutation="missing_neighbor_quantiles",
        )
    )

    assert bundle.different_group_neighbor_quantiles is None


def test_config_exposes_v4_landscape_path_without_changing_v2_default():
    config = importlib.import_module("cy_scout.config")

    assert config.DEFAULT_V4_LANDSCAPE_PATH.name == "cy_scout_model_bundle_v4.zip"
    assert config.DEFAULT_BUNDLE_PATH.name == "cy_scout_model_bundle.joblib"
    assert config.DEFAULT_FOUNDRY_CHAT_MODEL == "phi-4-mini"
