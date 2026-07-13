from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from cy_scout.features.tabular import TabularFeatureExtractor

ARTIFACT_VERSION = 2
ARTIFACT_TYPE = "cy_scout_landscape_extra_trees"

_REQUIRED_KEYS = {
    "artifact_version",
    "artifact_type",
    "dataset_sha256",
    "archive_member",
    "random_seed",
    "library_versions",
    "feature_spec",
    "h11_model",
    "h21_model",
    "landscape_scaler",
    "landscape_pca",
    "reference_features_scaled",
    "reference_coordinates_3d",
    "reference_records",
    "neighbor_distance_quantiles",
    "evaluation_summary",
}
_REFERENCE_RECORD_KEYS = {"cicy_id", "matrix_shape", "h11", "h21", "euler"}


class BundleCompatibilityError(ValueError):
    """Raised when a model bundle cannot satisfy the local artifact contract."""


@dataclass(frozen=True)
class ModelBundle:
    artifact_version: int
    artifact_type: str
    dataset_sha256: str
    archive_member: str
    random_seed: int
    library_versions: dict[str, str]
    feature_extractor: TabularFeatureExtractor
    h11_model: Any
    h21_model: Any
    landscape_scaler: Any
    landscape_pca: Any
    reference_features_scaled: np.ndarray
    reference_coordinates_3d: np.ndarray
    reference_records: list[dict[str, Any]]
    neighbor_distance_quantiles: dict[str, float]
    evaluation_summary: dict[str, Any]


def load_model_bundle(path: str | Path) -> ModelBundle:
    bundle_path = Path(path)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Setting the shape on a NumPy array has been deprecated",
                category=DeprecationWarning,
                module=r"joblib\.numpy_pickle",
            )
            warnings.filterwarnings(
                "ignore",
                message="Could not find the number of physical cores",
                category=UserWarning,
                module=r"joblib\.externals\.loky\.backend\.context",
            )
            payload = joblib.load(bundle_path)
    except Exception as exc:
        raise BundleCompatibilityError(
            f"Could not load a compatible model bundle from {bundle_path}."
        ) from exc

    if not isinstance(payload, dict):
        raise BundleCompatibilityError("Model bundle must be a dictionary.")

    missing = sorted(_REQUIRED_KEYS.difference(payload))
    if missing:
        raise BundleCompatibilityError(f"Model bundle is missing required keys: {missing}")
    if payload["artifact_version"] != ARTIFACT_VERSION:
        raise BundleCompatibilityError(
            f"Unsupported artifact_version: {payload['artifact_version']!r}; "
            f"expected {ARTIFACT_VERSION}."
        )
    if payload["artifact_type"] != ARTIFACT_TYPE:
        raise BundleCompatibilityError(
            f"Unsupported artifact_type: {payload['artifact_type']!r}; "
            f"expected {ARTIFACT_TYPE!r}."
        )

    feature_extractor = _load_feature_extractor(payload["feature_spec"])
    feature_width = len(feature_extractor.feature_names_)
    h11_model = _require_estimator(payload["h11_model"], "h11_model", feature_width)
    h21_model = _require_estimator(payload["h21_model"], "h21_model", feature_width)
    landscape_scaler = _require_transformer(
        payload["landscape_scaler"], "landscape_scaler", feature_width
    )

    reference_features = _require_finite_matrix(
        payload["reference_features_scaled"], "reference_features_scaled"
    )
    if reference_features.shape[1] != feature_width:
        raise BundleCompatibilityError(
            "reference_features_scaled width does not match feature_spec."
        )
    landscape_pca = _require_transformer(
        payload["landscape_pca"], "landscape_pca", reference_features.shape[1]
    )
    reference_coordinates = _require_finite_matrix(
        payload["reference_coordinates_3d"], "reference_coordinates_3d"
    )
    if reference_coordinates.shape[1] != 3:
        raise BundleCompatibilityError("reference_coordinates_3d must have exactly 3 columns.")

    reference_records = _require_reference_records(payload["reference_records"])
    reference_count = reference_features.shape[0]
    if reference_count == 0:
        raise BundleCompatibilityError("Model bundle must contain at least one reference record.")
    if (
        reference_coordinates.shape[0] != reference_count
        or len(reference_records) != reference_count
    ):
        raise BundleCompatibilityError(
            "Model bundle reference features, coordinates, and records must have equal counts."
        )

    quantiles = _require_distance_quantiles(payload["neighbor_distance_quantiles"])
    library_versions = _require_string_mapping(payload["library_versions"], "library_versions")
    evaluation_summary = payload["evaluation_summary"]
    if not isinstance(evaluation_summary, dict):
        raise BundleCompatibilityError("evaluation_summary must be a dictionary.")
    if not isinstance(payload["dataset_sha256"], str) or not payload["dataset_sha256"]:
        raise BundleCompatibilityError("dataset_sha256 must be a nonempty string.")
    if not isinstance(payload["archive_member"], str) or not payload["archive_member"]:
        raise BundleCompatibilityError("archive_member must be a nonempty string.")
    if type(payload["random_seed"]) is not int:
        raise BundleCompatibilityError("random_seed must be an integer.")

    return ModelBundle(
        artifact_version=ARTIFACT_VERSION,
        artifact_type=ARTIFACT_TYPE,
        dataset_sha256=payload["dataset_sha256"],
        archive_member=payload["archive_member"],
        random_seed=payload["random_seed"],
        library_versions=library_versions,
        feature_extractor=feature_extractor,
        h11_model=h11_model,
        h21_model=h21_model,
        landscape_scaler=landscape_scaler,
        landscape_pca=landscape_pca,
        reference_features_scaled=reference_features,
        reference_coordinates_3d=reference_coordinates,
        reference_records=reference_records,
        neighbor_distance_quantiles=quantiles,
        evaluation_summary=evaluation_summary,
    )


def _load_feature_extractor(value: object) -> TabularFeatureExtractor:
    if not isinstance(value, dict):
        raise BundleCompatibilityError("feature_spec must be a dictionary.")
    try:
        return TabularFeatureExtractor.from_spec(value)
    except ValueError as exc:
        raise BundleCompatibilityError(f"Invalid feature_spec: {exc}") from exc


def _require_estimator(value: Any, name: str, feature_width: int) -> Any:
    if not callable(getattr(value, "predict_proba", None)) or not hasattr(value, "classes_"):
        raise BundleCompatibilityError(f"{name} must be a fitted probability classifier.")
    _require_feature_width(value, name, feature_width)
    return value


def _require_transformer(value: Any, name: str, feature_width: int) -> Any:
    if not callable(getattr(value, "transform", None)):
        raise BundleCompatibilityError(f"{name} must be a fitted transformer.")
    _require_feature_width(value, name, feature_width)
    return value


def _require_feature_width(value: Any, name: str, expected: int) -> None:
    observed = getattr(value, "n_features_in_", expected)
    if type(observed) is not int and not isinstance(observed, np.integer):
        raise BundleCompatibilityError(f"{name}.n_features_in_ must be an integer.")
    if int(observed) != expected:
        raise BundleCompatibilityError(
            f"{name} expects {int(observed)} features, but feature_spec produces {expected}."
        )


def _require_finite_matrix(value: object, name: str) -> np.ndarray:
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise BundleCompatibilityError(f"{name} must be a numeric matrix.") from exc
    if matrix.ndim != 2:
        raise BundleCompatibilityError(f"{name} must be a two-dimensional matrix.")
    if not np.isfinite(matrix).all():
        raise BundleCompatibilityError(f"{name} must contain only finite values.")
    return matrix


def _require_reference_records(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise BundleCompatibilityError("reference_records must be a list.")
    records: list[dict[str, Any]] = []
    for index, record in enumerate(value):
        if not isinstance(record, dict) or not _REFERENCE_RECORD_KEYS.issubset(record):
            raise BundleCompatibilityError(
                f"reference_records[{index}] does not satisfy the reference record contract."
            )
        matrix_shape = record["matrix_shape"]
        if (
            not isinstance(matrix_shape, (list, tuple))
            or len(matrix_shape) != 2
            or any(type(dimension) is not int or dimension < 1 for dimension in matrix_shape)
        ):
            raise BundleCompatibilityError(
                f"reference_records[{index}].matrix_shape must contain two positive integers."
            )
        if not isinstance(record["cicy_id"], str) or not record["cicy_id"]:
            raise BundleCompatibilityError(
                f"reference_records[{index}].cicy_id must be a nonempty string."
            )
        if any(type(record[key]) is not int for key in ("h11", "h21", "euler")):
            raise BundleCompatibilityError(
                f"reference_records[{index}] Hodge and Euler values must be integers."
            )
        records.append(dict(record))
    return records


def _require_distance_quantiles(value: object) -> dict[str, float]:
    if not isinstance(value, dict) or not {"p90", "p99"}.issubset(value):
        raise BundleCompatibilityError("neighbor_distance_quantiles must contain p90 and p99.")
    try:
        p90 = float(value["p90"])
        p99 = float(value["p99"])
    except (TypeError, ValueError) as exc:
        raise BundleCompatibilityError(
            "neighbor_distance_quantiles values must be numeric."
        ) from exc
    if not np.isfinite([p90, p99]).all() or p90 < 0 or p99 < p90:
        raise BundleCompatibilityError(
            "neighbor_distance_quantiles must be finite, nonnegative, and ordered."
        )
    return {"p90": p90, "p99": p99}


def _require_string_mapping(value: object, name: str) -> dict[str, str]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not isinstance(item, str) for key, item in value.items()
    ):
        raise BundleCompatibilityError(f"{name} must map strings to strings.")
    return dict(value)
