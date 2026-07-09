from __future__ import annotations

import numpy as np


class TabularFeatureExtractor:
    """Extract numeric features from CICY-style matrices with varying shapes."""

    def __init__(self) -> None:
        self.max_rows_: int | None = None
        self.max_cols_: int | None = None
        self.max_degree_: int | None = None
        self.feature_names_: list[str] = []

    def fit(self, matrices: list[list[list[int]]]) -> "TabularFeatureExtractor":
        if not matrices:
            raise ValueError("At least one matrix is required to fit features.")
        self.max_rows_ = max(len(matrix) for matrix in matrices)
        self.max_cols_ = max(len(matrix[0]) for matrix in matrices)
        self.max_degree_ = max(max(max(row) for row in matrix) for matrix in matrices)
        self.feature_names_ = self._build_feature_names()
        return self

    def transform(self, matrices: list[list[list[int]]]) -> np.ndarray:
        if self.max_rows_ is None or self.max_cols_ is None or self.max_degree_ is None:
            raise ValueError("TabularFeatureExtractor must be fitted before transform.")
        return np.asarray([self._features_for_matrix(matrix) for matrix in matrices], dtype=float)

    def fit_transform(self, matrices: list[list[list[int]]]) -> np.ndarray:
        return self.fit(matrices).transform(matrices)

    def _build_feature_names(self) -> list[str]:
        assert self.max_rows_ is not None
        assert self.max_cols_ is not None
        assert self.max_degree_ is not None
        names = [
            "row_count",
            "col_count",
            "total_sum",
            "nonzero_count",
            "sparsity",
            "matrix_rank",
            "frobenius_norm",
        ]
        names.extend(f"row_sum_{index}" for index in range(self.max_rows_))
        names.extend(f"col_sum_{index}" for index in range(self.max_cols_))
        names.extend(f"ambient_dimension_{index}" for index in range(self.max_rows_))
        names.extend(f"degree_count_{degree}" for degree in range(self.max_degree_ + 1))
        names.append("complex_dimension")
        return names

    def _features_for_matrix(self, matrix: list[list[int]]) -> list[float]:
        assert self.max_rows_ is not None
        assert self.max_cols_ is not None
        assert self.max_degree_ is not None
        array = np.asarray(matrix, dtype=float)
        row_count, col_count = array.shape
        total_cells = row_count * col_count
        nonzero_count = int(np.count_nonzero(array))
        row_sums = sorted(array.sum(axis=1).tolist())
        col_sums = sorted(array.sum(axis=0).tolist())
        ambient_dimensions = sorted((array.sum(axis=1) - 1).tolist())
        degree_histogram = [
            int(np.count_nonzero(array == degree)) for degree in range(self.max_degree_ + 1)
        ]
        complex_dimension = float(sum(ambient_dimensions) - col_count)

        features: list[float] = [
            float(row_count),
            float(col_count),
            float(array.sum()),
            float(nonzero_count),
            float(1.0 - nonzero_count / total_cells),
            float(np.linalg.matrix_rank(array)),
            float(np.linalg.norm(array)),
        ]
        features.extend(_pad(row_sums, self.max_rows_))
        features.extend(_pad(col_sums, self.max_cols_))
        features.extend(_pad(ambient_dimensions, self.max_rows_))
        features.extend(float(value) for value in degree_histogram)
        features.append(complex_dimension)
        return features


def _pad(values: list[float], width: int) -> list[float]:
    padded = list(values[:width])
    padded.extend([0.0] * (width - len(padded)))
    return [float(value) for value in padded]
