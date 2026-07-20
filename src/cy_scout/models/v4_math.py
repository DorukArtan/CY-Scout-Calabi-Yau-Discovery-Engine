"""Pure NumPy helpers that reproduce the V4 notebook inference calculations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from cy_scout.models.inference import (
    InferenceCompatibilityError,
    InferenceInputError,
    InferenceNumericalError,
    TargetInference,
)


def pad_matrix(
    matrix: list[list[int]] | np.ndarray,
    spec: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad one supported CICY matrix exactly as the V4 notebook does."""
    max_rows = _spec_integer(spec, "max_rows")
    max_cols = _spec_integer(spec, "max_cols")
    max_degree = _spec_integer(spec, "max_degree")
    _spec_integer(spec, "max_rank")
    array = _input_matrix(matrix)
    rows, columns = array.shape
    if rows > max_rows or columns > max_cols:
        raise InferenceInputError("matrix shape exceeds the fitted V4 specification")
    if np.any(array > max_degree):
        raise InferenceInputError("matrix entries exceed matrix_spec.max_degree")

    padded = np.zeros((1, max_rows, max_cols), dtype=np.float32)
    row_mask = np.zeros((1, max_rows), dtype=bool)
    col_mask = np.zeros((1, max_cols), dtype=bool)
    padded[0, :rows, :columns] = array
    row_mask[0, :rows] = True
    col_mask[0, :columns] = True
    return padded, row_mask, col_mask


def scale_embedding(embedding: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Standardize a V4 embedding with the exported scaler state."""
    embedding_array = _finite_float64(embedding, "embedding", InferenceNumericalError)
    mean_array = _finite_float64(mean, "embedding scaler mean", InferenceCompatibilityError)
    scale_array = _finite_float64(scale, "embedding scaler scale", InferenceCompatibilityError)
    if (
        embedding_array.ndim != 1
        or mean_array.shape != embedding_array.shape
        or scale_array.shape != embedding_array.shape
    ):
        raise InferenceCompatibilityError("embedding scaler arrays must match the embedding shape")
    if np.any(scale_array <= 0):
        raise InferenceCompatibilityError("embedding scaler scale must be finite and positive")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = (embedding_array - mean_array) / scale_array
    return _finite_float32(result, "scaled embedding")


def numeric_likelihood(values: np.ndarray, classes: np.ndarray, sigma: float) -> np.ndarray:
    """Return the notebook's normalized Gaussian likelihood over target classes."""
    values_array = _finite_float64(values, "numeric values", InferenceNumericalError)
    classes_array = _class_array(classes, "numeric likelihood classes")
    if not _finite_positive_number(sigma):
        raise InferenceCompatibilityError("numeric_sigma must be finite and positive")
    distances = classes_array.reshape(1, -1) - values_array.reshape(-1, 1)
    likelihood = np.exp(-0.5 * np.square(distances / float(sigma)))
    normalized = likelihood / likelihood.sum(axis=1, keepdims=True).clip(min=1e-12)
    if not np.isfinite(normalized).all():
        raise InferenceNumericalError("numeric likelihood must be finite")
    return normalized


def knn_h21_probabilities(
    query_embeddings: np.ndarray,
    train_embeddings: np.ndarray,
    train_h21_indices: np.ndarray,
    train_sample_weights: np.ndarray,
    *,
    neighbor_count: int,
    class_count: int,
) -> np.ndarray:
    """Compute the notebook's weighted h21 nearest-neighbor distribution."""
    query = _embedding_matrix(query_embeddings, "query embeddings", InferenceNumericalError)
    train = _embedding_matrix(train_embeddings, "train embeddings", InferenceCompatibilityError)
    if query.shape[1] != train.shape[1]:
        raise InferenceCompatibilityError("query and train embedding widths must match")
    if len(train) == 0:
        raise InferenceCompatibilityError("train embeddings must not be empty")
    if not _plain_positive_integer(class_count):
        raise InferenceCompatibilityError("class_count must be a positive integer")
    if not _plain_positive_integer(neighbor_count) or neighbor_count > len(train):
        raise InferenceCompatibilityError("neighbor_count must be between one and the train size")

    indices = np.asarray(train_h21_indices)
    if indices.shape != (len(train),) or not np.issubdtype(indices.dtype, np.integer):
        raise InferenceCompatibilityError("train_h21_indices must have integer shape (N,)")
    if np.any((indices < 0) | (indices >= class_count)):
        raise InferenceCompatibilityError("train_h21_indices must contain valid class indices")
    weights = _finite_float64(
        train_sample_weights, "train sample weights", InferenceCompatibilityError
    )
    if weights.shape != (len(train),) or np.any(weights < 0):
        raise InferenceCompatibilityError(
            "train_sample_weights must be nonnegative with shape (N,)"
        )

    squared = np.square(query[:, None, :] - train[None, :, :])
    distances = np.sqrt(squared.sum(axis=2))
    nearest = np.argsort(distances, axis=1, kind="stable")[:, :neighbor_count]
    probabilities = np.full((len(query), class_count), 1e-8, dtype=np.float64)
    for row in range(len(query)):
        selected = nearest[row]
        neighbor_weights = weights[selected] / np.maximum(distances[row, selected], 1e-4)
        np.add.at(probabilities[row], indices[selected], neighbor_weights)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return _finite_float32(probabilities, "kNN h21 probabilities")


def decode_hybrid_pair(
    *,
    h11_probability: np.ndarray,
    h21_probability: np.ndarray,
    ordinal_value: np.ndarray,
    regression_value: np.ndarray,
    knn_probability: np.ndarray,
    h11_classes: np.ndarray,
    h21_classes: np.ndarray,
    pair_bonus: np.ndarray,
    config: Mapping[str, float],
    numeric_sigma: float,
) -> tuple[int, int]:
    """Decode one h11/h21 pair with the exported V4 hybrid log score."""
    h11_classes_array = _class_array(h11_classes, "h11_classes")
    h21_classes_array = _class_array(h21_classes, "h21_classes")
    h11 = _probability_row(h11_probability, len(h11_classes_array), "h11_probability")
    h21 = _probability_row(h21_probability, len(h21_classes_array), "h21_probability")
    knn = _probability_row(knn_probability, len(h21_classes_array), "knn_probability")
    ordinal = _single_numeric_value(ordinal_value, "ordinal_value")
    regression = _single_numeric_value(regression_value, "regression_value")
    bonus = _finite_float64(pair_bonus, "pair_bonus", InferenceCompatibilityError)
    if bonus.shape != (len(h11_classes_array), len(h21_classes_array)):
        raise InferenceCompatibilityError("pair_bonus shape must match the target class counts")

    ordinal_probability = numeric_likelihood(ordinal, h21_classes_array, numeric_sigma)
    regression_probability = numeric_likelihood(regression, h21_classes_array, numeric_sigma)
    h21_log_score = np.log(h21.clip(min=1e-12))
    h21_log_score += _blend_weight(config, "ordinal_weight") * np.log(
        ordinal_probability.clip(min=1e-12)
    )
    h21_log_score += _blend_weight(config, "regression_weight") * np.log(
        regression_probability.clip(min=1e-12)
    )
    h21_log_score += _blend_weight(config, "knn_weight") * np.log(knn.clip(min=1e-12))
    joint_score = (
        np.log(h11.clip(min=1e-12))[:, :, None]
        + h21_log_score[:, None, :]
        + _blend_weight(config, "pair_weight") * bonus[None, :, :]
    )
    if not np.isfinite(joint_score).all():
        raise InferenceNumericalError("hybrid joint score must be finite")
    flat_index = int(joint_score.reshape(1, -1).argmax(axis=1)[0])
    h11_index, h21_index = np.unravel_index(
        flat_index, (len(h11_classes_array), len(h21_classes_array))
    )
    return int(h11_classes_array[h11_index]), int(h21_classes_array[h21_index])


def target_summary(
    *,
    probability: np.ndarray,
    classes: np.ndarray,
    selected_class: int,
    top_k: int,
) -> TargetInference:
    """Build a public target summary without replacing the hybrid-decoded class."""
    if not _plain_positive_integer(top_k):
        raise InferenceInputError("top_k must be at least one")
    values = _finite_float64(probability, "target probability", InferenceNumericalError)
    class_values = _class_array(classes, "target classes")
    if values.ndim != 1 or values.shape != class_values.shape:
        raise InferenceCompatibilityError("target probability and classes must have matching shape")
    if np.any(values < 0):
        raise InferenceNumericalError("target probability must be nonnegative")
    selected_indices = np.flatnonzero(class_values == selected_class)
    if len(selected_indices) != 1:
        raise InferenceCompatibilityError(
            "selected class must occur exactly once in target classes"
        )

    selected_index = int(selected_indices[0])
    count = min(top_k, len(class_values))
    remaining = np.argsort(-values, kind="stable")
    remaining = remaining[remaining != selected_index]
    top_indices = np.concatenate((np.asarray([selected_index]), remaining[: count - 1]))
    top = tuple((int(class_values[index]), float(values[index])) for index in top_indices)
    return TargetInference(
        prediction=int(selected_class),
        confidence=float(values[selected_index]),
        top_k=top,
    )


def _input_matrix(matrix: list[list[int]] | np.ndarray) -> np.ndarray:
    try:
        array = np.asarray(matrix)
    except (TypeError, ValueError) as exc:
        raise InferenceInputError("matrix must be a rectangular numeric array") from exc
    if array.ndim != 2 or 0 in array.shape:
        raise InferenceInputError("matrix must be a nonempty two-dimensional array")
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_):
        raise InferenceInputError("matrix entries must be finite nonnegative integers")
    if not np.isfinite(array).all() or np.any(array < 0) or np.any(array != np.floor(array)):
        raise InferenceInputError("matrix entries must be finite nonnegative integers")
    return array.astype(np.float32, copy=False)


def _spec_integer(spec: Mapping[str, int], name: str) -> int:
    value = spec.get(name) if isinstance(spec, Mapping) else None
    if not _plain_positive_integer(value):
        raise InferenceCompatibilityError(f"matrix_spec.{name} must be a positive integer")
    return value


def _finite_float64(value: Any, name: str, error: type[RuntimeError]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise error(f"{name} must be numeric") from exc
    if not np.isfinite(array).all():
        raise error(f"{name} must contain only finite values")
    return array


def _finite_float32(value: np.ndarray, name: str) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(value, dtype=np.float32)
    if not np.isfinite(array).all():
        raise InferenceNumericalError(f"{name} must contain only finite values")
    return array


def _class_array(classes: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(classes)
    if array.ndim != 1 or len(array) == 0 or not np.issubdtype(array.dtype, np.integer):
        raise InferenceCompatibilityError(f"{name} must be a nonempty integer array")
    if len(np.unique(array)) != len(array):
        raise InferenceCompatibilityError(f"{name} must contain unique classes")
    return array


def _embedding_matrix(value: np.ndarray, name: str, error: type[RuntimeError]) -> np.ndarray:
    array = _finite_float64(value, name, error)
    if array.ndim != 2:
        raise error(f"{name} must be a two-dimensional array")
    return array


def _plain_positive_integer(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 1


def _finite_positive_number(value: object) -> bool:
    return isinstance(value, (int, float, np.number)) and np.isfinite(value) and value > 0


def _probability_row(probability: np.ndarray, count: int, name: str) -> np.ndarray:
    array = _finite_float64(probability, name, InferenceNumericalError)
    if array.shape != (1, count):
        raise InferenceCompatibilityError(f"{name} must have shape (1, {count})")
    if np.any(array < 0):
        raise InferenceNumericalError(f"{name} must be nonnegative")
    return array


def _single_numeric_value(value: np.ndarray, name: str) -> np.ndarray:
    array = _finite_float64(value, name, InferenceNumericalError)
    if array.shape != (1,):
        raise InferenceCompatibilityError(f"{name} must have shape (1,)")
    return array


def _blend_weight(config: Mapping[str, float], name: str) -> float:
    value = config.get(name) if isinstance(config, Mapping) else None
    if not _finite_positive_or_zero_number(value):
        raise InferenceCompatibilityError(
            f"selected_blend_config.{name} must be finite and nonnegative"
        )
    return float(value)


def _finite_positive_or_zero_number(value: object) -> bool:
    return isinstance(value, (int, float, np.number)) and np.isfinite(value) and value >= 0
