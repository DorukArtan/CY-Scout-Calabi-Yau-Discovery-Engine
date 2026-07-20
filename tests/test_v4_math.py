from __future__ import annotations

import warnings

import numpy as np
import pytest

from cy_scout.models.inference import (
    InferenceCompatibilityError,
    InferenceInputError,
    InferenceNumericalError,
)
from cy_scout.models.v4_math import (
    decode_hybrid_pair,
    knn_h21_probabilities,
    numeric_likelihood,
    pad_matrix,
    scale_embedding,
    target_summary,
)

MATRIX_SPEC = {"max_rows": 12, "max_cols": 15, "max_degree": 5, "max_rank": 12}


def test_pad_matrix_matches_notebook_layout():
    padded, row_mask, col_mask = pad_matrix(
        [[3, 0, 1], [0, 3, 1]],
        MATRIX_SPEC,
    )

    assert padded.shape == (1, 12, 15)
    assert padded.dtype == np.float32
    np.testing.assert_array_equal(padded[0, :2, :3], [[3, 0, 1], [0, 3, 1]])
    assert row_mask.tolist() == [[True, True, *([False] * 10)]]
    assert col_mask.tolist() == [[True, True, True, *([False] * 12)]]


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([[1] * 16], "shape"),
        ([[1]] * 13, "shape"),
        ([[6]], "max_degree"),
    ],
)
def test_pad_matrix_rejects_unsupported_shape_and_degree(matrix: list[list[int]], message: str):
    with pytest.raises(InferenceInputError, match=message):
        pad_matrix(matrix, MATRIX_SPEC)


def test_scale_embedding_uses_exported_mean_and_scale():
    scaled = scale_embedding(
        np.asarray([3.0, 9.0], dtype=np.float32),
        np.asarray([1.0, 1.0], dtype=np.float64),
        np.asarray([2.0, 4.0], dtype=np.float64),
    )

    assert scaled.dtype == np.float32
    np.testing.assert_array_equal(scaled, np.asarray([1.0, 2.0], dtype=np.float32))


def test_scale_embedding_rejects_invalid_scale_and_nonfinite_result():
    with pytest.raises(InferenceCompatibilityError, match="scale"):
        scale_embedding(np.asarray([1.0]), np.asarray([0.0]), np.asarray([0.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(InferenceNumericalError, match="scaled embedding"):
            scale_embedding(np.asarray([1e300]), np.asarray([0.0]), np.asarray([1e-300]))


def test_numeric_likelihood_is_gaussian_and_normalized():
    likelihood = numeric_likelihood(
        np.asarray([20.0]), np.asarray([19, 20, 21]), sigma=1.5
    )

    expected = np.exp(-0.5 * np.square(np.asarray([-1.0, 0.0, 1.0]) / 1.5))
    expected /= expected.sum()
    np.testing.assert_allclose(likelihood, expected[None, :])
    np.testing.assert_allclose(likelihood.sum(axis=1), np.asarray([1.0]))


def test_knn_probabilities_use_inverse_distance_with_notebook_floor():
    probabilities = knn_h21_probabilities(
        query_embeddings=np.asarray([[0.0]], dtype=np.float32),
        train_embeddings=np.asarray([[0.0], [0.00001], [1.0]], dtype=np.float32),
        train_h21_indices=np.asarray([0, 1, 2]),
        train_sample_weights=np.asarray([2.0, 4.0, 100.0]),
        neighbor_count=2,
        class_count=3,
    )

    expected = np.asarray([20_000.0, 40_000.0, 1e-8], dtype=np.float64)
    expected /= expected.sum()
    np.testing.assert_allclose(probabilities[0], expected.astype(np.float32), rtol=1e-6)


def test_knn_probabilities_reject_incompatible_reference_arrays():
    with pytest.raises(InferenceCompatibilityError, match="class indices"):
        knn_h21_probabilities(
            query_embeddings=np.asarray([[0.0]]),
            train_embeddings=np.asarray([[0.0]]),
            train_h21_indices=np.asarray([1]),
            train_sample_weights=np.asarray([1.0]),
            neighbor_count=1,
            class_count=1,
        )


def test_decode_hybrid_pair_applies_exported_weights():
    h11, h21 = decode_hybrid_pair(
        h11_probability=np.asarray([[0.40, 0.60]], dtype=np.float32),
        h21_probability=np.asarray([[0.60, 0.40]], dtype=np.float32),
        ordinal_value=np.asarray([20.0], dtype=np.float32),
        regression_value=np.asarray([20.0], dtype=np.float32),
        knn_probability=np.asarray([[0.10, 0.90]], dtype=np.float32),
        h11_classes=np.asarray([1, 2]),
        h21_classes=np.asarray([20, 21]),
        pair_bonus=np.asarray([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        config={
            "ordinal_weight": 0.5,
            "regression_weight": 0.25,
            "knn_weight": 0.25,
            "pair_weight": 0.3,
        },
        numeric_sigma=1.5,
    )

    assert (h11, h21) == (2, 21)


def test_target_summary_keeps_decoded_class_first_with_raw_confidence():
    summary = target_summary(
        probability=np.asarray([0.70, 0.20, 0.10], dtype=np.float32),
        classes=np.asarray([10, 11, 12]),
        selected_class=11,
        top_k=9,
    )

    assert summary.prediction == 11
    assert summary.confidence == pytest.approx(0.20)
    assert tuple(value for value, _ in summary.top_k) == (11, 10, 12)
    assert tuple(value for _, value in summary.top_k) == pytest.approx((0.20, 0.70, 0.10))


def test_target_summary_rejects_top_k_below_one():
    with pytest.raises(InferenceInputError, match="top_k"):
        target_summary(
            probability=np.asarray([0.5, 0.5]),
            classes=np.asarray([1, 2]),
            selected_class=1,
            top_k=0,
        )
