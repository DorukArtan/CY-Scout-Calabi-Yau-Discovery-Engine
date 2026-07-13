from pathlib import Path

import joblib
import numpy as np
import pytest

from cy_scout.models.bundle import BundleCompatibilityError, load_model_bundle
from tests.bundle_factory import read_test_bundle, write_test_bundle


def test_loads_version_two_bundle_without_runtime_warnings(tmp_path: Path, recwarn):
    path = write_test_bundle(tmp_path / "bundle.joblib")
    recwarn.clear()

    bundle = load_model_bundle(path)

    assert bundle.artifact_version == 2
    assert bundle.artifact_type == "cy_scout_landscape_extra_trees"
    assert bundle.reference_coordinates_3d.shape == (12, 3)
    assert len(bundle.reference_records) == 12
    assert not recwarn


def test_rejects_unknown_artifact_version(tmp_path: Path):
    path = write_test_bundle(tmp_path / "bundle.joblib")
    payload = read_test_bundle(path)
    payload["artifact_version"] = 99
    write_corrupted_bundle(path, payload)

    with pytest.raises(BundleCompatibilityError, match="artifact_version"):
        load_model_bundle(path)


def test_rejects_reference_shape_mismatch(tmp_path: Path):
    path = write_test_bundle(tmp_path / "bundle.joblib")
    payload = read_test_bundle(path)
    payload["reference_records"] = payload["reference_records"][:-1]
    write_corrupted_bundle(path, payload)

    with pytest.raises(BundleCompatibilityError, match="reference"):
        load_model_bundle(path)


def test_rejects_nonfinite_reference_coordinates(tmp_path: Path):
    path = write_test_bundle(tmp_path / "bundle.joblib")
    payload = read_test_bundle(path)
    payload["reference_coordinates_3d"][0, 0] = np.nan
    write_corrupted_bundle(path, payload)

    with pytest.raises(BundleCompatibilityError, match="finite"):
        load_model_bundle(path)


def write_corrupted_bundle(path: Path, payload: dict) -> None:
    joblib.dump(payload, path)
