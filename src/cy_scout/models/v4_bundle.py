from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from cy_scout.artifacts.v4_archive import (
    V4_INFERENCE_MEMBERS,
    V4ArchiveCompatibilityError,
    load_v4_archive,
)
from cy_scout.models.inference import InferenceCompatibilityError

_ARCHITECTURE = {
    "hidden_width": 192,
    "message_rounds": 4,
    "dropout": 0.2,
    "max_degree": 5,
}
_MATRIX_SPEC = {"max_rows": 12, "max_cols": 15, "max_rank": 12, "max_degree": 5}
_BLEND_CONFIG = {
    "neighbor_count": 5,
    "ordinal_weight": 0.5,
    "regression_weight": 0.25,
    "knn_weight": 0.25,
    "pair_weight": 0.3,
}
_ENSEMBLE_SEEDS = (42, 314, 2718)
_INFERENCE_ARRAYS = frozenset(
    {
        "train_embeddings",
        "train_h21_indices",
        "train_sample_weights",
        "embedding_scaler_mean",
        "embedding_scaler_scale",
    }
)
_LANDSCAPE_REFERENCE_ARRAYS = frozenset(
    {
        "reference_embeddings",
        "reference_coordinates_3d",
        "reference_group_ids",
        "different_group_distances",
    }
)
_PCA_ARRAYS = frozenset(
    {"pca_components", "pca_mean", "pca_explained_variance_ratio"}
)
_LANDSCAPE_ARRAYS = _LANDSCAPE_REFERENCE_ARRAYS | _PCA_ARRAYS


@dataclass(frozen=True)
class V4InferenceBundleData:
    artifact_version: int
    artifact_type: str
    manifest: Mapping[str, Any]
    architecture: Mapping[str, int | float]
    matrix_spec: Mapping[str, int]
    h11_classes: np.ndarray
    h21_classes: np.ndarray
    ensemble_seeds: tuple[int, int, int]
    model_payloads: tuple[str, str, str]
    blend_config: Mapping[str, int | float]
    numeric_sigma: float
    notice: str
    pair_bonus: np.ndarray
    train_embeddings: np.ndarray
    train_h21_indices: np.ndarray
    train_sample_weights: np.ndarray
    embedding_scaler_mean: np.ndarray
    embedding_scaler_scale: np.ndarray
    reference_embeddings: np.ndarray
    reference_coordinates_3d: np.ndarray
    reference_group_ids: np.ndarray
    different_group_distances: np.ndarray
    pca_components: np.ndarray
    pca_mean: np.ndarray
    pca_explained_variance_ratio: np.ndarray
    checkpoint_bytes: Mapping[str, bytes]


def load_v4_inference_bundle_data(path: str | Path) -> V4InferenceBundleData:
    """Load immutable, PyTorch-free V4 inference metadata from a validated ZIP."""
    try:
        archive = load_v4_archive(path, required_members=V4_INFERENCE_MEMBERS)
    except V4ArchiveCompatibilityError as exc:
        raise InferenceCompatibilityError(str(exc)) from exc

    preprocessing = _parse_json_object(archive.members["preprocessing.json"], "preprocessing.json")
    manifest = archive.manifest
    ensemble_seeds, model_payloads = _validate_ensemble(manifest, preprocessing)
    architecture = _validate_exact_mapping(preprocessing, "architecture", _ARCHITECTURE)
    matrix_spec = _validate_exact_mapping(preprocessing, "matrix_spec", _MATRIX_SPEC)
    blend_config = _validate_exact_mapping(preprocessing, "selected_blend_config", _BLEND_CONFIG)
    h11_classes = _validate_classes(preprocessing, "h11_classes", count=17, minimum=1)
    h21_classes = _validate_classes(preprocessing, "h21_classes", count=64, minimum=0)
    numeric_sigma = _finite_positive_number(preprocessing.get("numeric_sigma"), "numeric_sigma")
    if numeric_sigma != 1.5:
        raise InferenceCompatibilityError("numeric_sigma is incompatible with V4")
    notice = preprocessing.get("prediction_notice")
    if not isinstance(notice, str) or not notice.strip():
        raise InferenceCompatibilityError("prediction_notice must be a nonempty string")
    pair_bonus = _json_float_array(preprocessing.get("pair_bonus"), "pair_bonus")
    if pair_bonus.shape != (17, 64):
        raise InferenceCompatibilityError(
            f"pair_bonus must have shape (17, 64); got {pair_bonus.shape}"
        )

    inference_arrays = _load_npz_arrays(
        archive.members["inference_reference.npz"], "inference_reference.npz", _INFERENCE_ARRAYS
    )
    landscape_arrays = _load_npz_arrays(
        archive.members["landscape.npz"], "landscape.npz", _LANDSCAPE_ARRAYS
    )
    _validate_inference_arrays(inference_arrays)
    _validate_landscape_arrays(landscape_arrays)

    checkpoints = MappingProxyType(
        {payload_name: archive.members[payload_name] for payload_name in model_payloads}
    )
    return V4InferenceBundleData(
        artifact_version=manifest["artifact_version"],
        artifact_type=manifest["artifact_type"],
        manifest=manifest,
        architecture=MappingProxyType(architecture),
        matrix_spec=MappingProxyType(matrix_spec),
        h11_classes=h11_classes,
        h21_classes=h21_classes,
        ensemble_seeds=ensemble_seeds,
        model_payloads=model_payloads,
        blend_config=MappingProxyType(blend_config),
        numeric_sigma=numeric_sigma,
        notice=notice,
        pair_bonus=pair_bonus,
        train_embeddings=inference_arrays["train_embeddings"],
        train_h21_indices=inference_arrays["train_h21_indices"],
        train_sample_weights=inference_arrays["train_sample_weights"],
        embedding_scaler_mean=inference_arrays["embedding_scaler_mean"],
        embedding_scaler_scale=inference_arrays["embedding_scaler_scale"],
        reference_embeddings=landscape_arrays["reference_embeddings"],
        reference_coordinates_3d=landscape_arrays["reference_coordinates_3d"],
        reference_group_ids=landscape_arrays["reference_group_ids"],
        different_group_distances=landscape_arrays["different_group_distances"],
        pca_components=landscape_arrays["pca_components"],
        pca_mean=landscape_arrays["pca_mean"],
        pca_explained_variance_ratio=landscape_arrays["pca_explained_variance_ratio"],
        checkpoint_bytes=checkpoints,
    )


def _parse_json_object(payload: bytes, name: str) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InferenceCompatibilityError(f"{name} is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise InferenceCompatibilityError(f"{name} must contain a JSON object")
    return value


def _validate_ensemble(
    manifest: Mapping[str, Any], preprocessing: Mapping[str, Any]
) -> tuple[tuple[int, int, int], tuple[str, str, str]]:
    manifest_seeds = _plain_integer_tuple(manifest.get("ensemble_seeds"), "manifest ensemble_seeds")
    seeds = _plain_integer_tuple(preprocessing.get("ensemble_seeds"), "ensemble_seeds")
    if manifest_seeds != seeds or seeds != _ENSEMBLE_SEEDS:
        raise InferenceCompatibilityError(
            "manifest and preprocessing ensemble_seeds must match the V4 seed order"
        )
    payload_values = manifest.get("model_payloads")
    if not isinstance(payload_values, (list, tuple)) or not all(
        isinstance(value, str) for value in payload_values
    ):
        raise InferenceCompatibilityError("manifest model_payloads must be an ordered string array")
    model_payloads = tuple(payload_values)
    expected_payloads = tuple(f"model_state_seed_{seed}.pt" for seed in seeds)
    if model_payloads != expected_payloads:
        raise InferenceCompatibilityError(
            "manifest model_payloads must correspond one-to-one with ensemble_seeds"
        )
    if len(model_payloads) != 3 or len(set(model_payloads)) != 3:
        raise InferenceCompatibilityError(
            "manifest model_payloads must contain three unique checkpoints"
        )
    if any(payload not in manifest["member_checksums"] for payload in model_payloads):
        raise InferenceCompatibilityError("manifest model_payloads must be checksummed")
    return seeds, model_payloads  # type: ignore[return-value]


def _plain_integer_tuple(value: Any, name: str) -> tuple[int, int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 3
        or any(not _is_plain_integer(item) for item in value)
    ):
        raise InferenceCompatibilityError(f"{name} must contain three integers")
    return tuple(value)  # type: ignore[return-value]


def _validate_exact_mapping(
    source: Mapping[str, Any], name: str, expected: Mapping[str, int | float]
) -> dict[str, int | float]:
    value = source.get(name)
    if not isinstance(value, dict) or set(value) != set(expected):
        raise InferenceCompatibilityError(f"{name} must contain exactly {sorted(expected)}")
    validated: dict[str, int | float] = {}
    for key, expected_value in expected.items():
        received = value[key]
        if isinstance(expected_value, int):
            valid = _is_plain_integer(received) and received == expected_value
        else:
            valid = _is_finite_number(received) and float(received) == expected_value
        if not valid:
            raise InferenceCompatibilityError(f"{name}.{key} is incompatible with V4")
        validated[key] = received
    return validated


def _validate_classes(
    source: Mapping[str, Any], name: str, *, count: int, minimum: int
) -> np.ndarray:
    values = source.get(name)
    if (
        not isinstance(values, list)
        or len(values) != count
        or any(not _is_plain_integer(value) or value < minimum for value in values)
    ):
        raise InferenceCompatibilityError(f"{name} must contain {count} nonnegative integers")
    array = np.asarray(values, dtype=np.int64)
    if not np.all(array[1:] > array[:-1]):
        raise InferenceCompatibilityError(f"{name} must be unique and strictly increasing")
    array.setflags(write=False)
    return array


def _finite_positive_number(value: Any, name: str) -> float:
    if not _is_finite_number(value) or float(value) <= 0.0:
        raise InferenceCompatibilityError(f"{name} must be a positive finite number")
    return float(value)


def _json_float_array(value: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise InferenceCompatibilityError(
            f"{name} must be a rectangular numeric array"
        ) from exc
    if not np.issubdtype(array.dtype, np.number):
        raise InferenceCompatibilityError(f"{name} must be numeric")
    try:
        array = array.astype(np.float32, copy=True)
    except (TypeError, ValueError) as exc:
        raise InferenceCompatibilityError(f"{name} must be numeric") from exc
    if not np.isfinite(array).all():
        raise InferenceCompatibilityError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _load_npz_arrays(payload: bytes, name: str, required: frozenset[str]) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            missing = sorted(required.difference(archive.files))
            if missing:
                raise InferenceCompatibilityError(
                    f"{name} is missing required array(s): " + ", ".join(missing)
                )
            arrays = {array_name: np.asarray(archive[array_name]).copy() for array_name in required}
    except InferenceCompatibilityError:
        raise
    except ValueError as exc:
        detail = str(exc)
        if "Object arrays cannot be loaded" in detail:
            raise InferenceCompatibilityError(
                f"{name} must use pickle-free numeric arrays"
            ) from exc
        raise InferenceCompatibilityError(f"{name} is invalid: {detail}") from exc
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        raise InferenceCompatibilityError(f"{name} is invalid: {exc}") from exc
    return arrays


def _validate_inference_arrays(arrays: Mapping[str, np.ndarray]) -> None:
    embeddings = arrays["train_embeddings"]
    indices = arrays["train_h21_indices"]
    weights = arrays["train_sample_weights"]
    scaler_mean = arrays["embedding_scaler_mean"]
    scaler_scale = arrays["embedding_scaler_scale"]
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] != 192:
        raise InferenceCompatibilityError(
            f"train_embeddings must have shape (N, 192); got {embeddings.shape}"
        )
    if indices.shape != (embeddings.shape[0],):
        raise InferenceCompatibilityError("train_h21_indices must have shape (N,)")
    if weights.shape != (embeddings.shape[0],):
        raise InferenceCompatibilityError("train_sample_weights must have shape (N,)")
    if scaler_mean.shape != (192,):
        raise InferenceCompatibilityError("embedding_scaler_mean must have shape (192,)")
    if scaler_scale.shape != (192,):
        raise InferenceCompatibilityError("embedding_scaler_scale must have shape (192,)")
    _require_finite_numeric(arrays)
    if not np.issubdtype(indices.dtype, np.integer) or np.any((indices < 0) | (indices > 63)):
        raise InferenceCompatibilityError(
            "train_h21_indices must contain class indices from 0 to 63"
        )
    if np.any(weights < 0):
        raise InferenceCompatibilityError("train_sample_weights must be nonnegative")
    if np.any(scaler_scale == 0):
        raise InferenceCompatibilityError("embedding_scaler_scale must not contain zero values")
    _freeze_arrays(arrays)


def _validate_landscape_arrays(arrays: Mapping[str, np.ndarray]) -> None:
    embeddings = arrays["reference_embeddings"]
    coordinates = arrays["reference_coordinates_3d"]
    group_ids = arrays["reference_group_ids"]
    distances = arrays["different_group_distances"]
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] != 192:
        raise InferenceCompatibilityError(
            f"reference_embeddings must have shape (N, 192); got {embeddings.shape}"
        )
    if coordinates.shape != (embeddings.shape[0], 3):
        raise InferenceCompatibilityError(
            "reference_coordinates_3d must have shape (N, 3)"
        )
    if group_ids.shape != (embeddings.shape[0],):
        raise InferenceCompatibilityError("reference_group_ids must have shape (N,)")
    if distances.shape != (embeddings.shape[0],):
        raise InferenceCompatibilityError("different_group_distances must have shape (N,)")
    if arrays["pca_components"].shape != (3, 192):
        raise InferenceCompatibilityError("pca_components must have shape (3, 192)")
    if arrays["pca_mean"].shape != (192,):
        raise InferenceCompatibilityError("pca_mean must have shape (192,)")
    if arrays["pca_explained_variance_ratio"].shape != (3,):
        raise InferenceCompatibilityError("pca_explained_variance_ratio must have shape (3,)")
    _require_finite_numeric(arrays)
    if not np.issubdtype(group_ids.dtype, np.integer):
        raise InferenceCompatibilityError("reference_group_ids must contain integers")
    if np.any(distances < 0):
        raise InferenceCompatibilityError("different_group_distances must be nonnegative")
    _freeze_arrays(arrays)


def _require_finite_numeric(arrays: Mapping[str, np.ndarray]) -> None:
    for name, array in arrays.items():
        if not np.issubdtype(array.dtype, np.number):
            raise InferenceCompatibilityError(f"{name} must be a numeric array")
        if not np.isfinite(array).all():
            raise InferenceCompatibilityError(f"{name} must contain only finite values")


def _freeze_arrays(arrays: Mapping[str, np.ndarray]) -> None:
    for array in arrays.values():
        array.setflags(write=False)


def _is_plain_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)
