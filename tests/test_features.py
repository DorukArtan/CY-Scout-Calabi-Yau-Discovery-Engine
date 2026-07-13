import numpy as np

from cy_scout.features.tabular import TabularFeatureExtractor


def test_fit_transform_returns_numeric_array():
    matrices = [[[3, 0, 1], [0, 3, 1]], [[1, 1], [1, 1], [1, 1]]]
    features = TabularFeatureExtractor().fit_transform(matrices)

    assert isinstance(features, np.ndarray)
    assert np.issubdtype(features.dtype, np.number)
    assert features.shape[0] == 2


def test_transform_shape_is_stable():
    extractor = TabularFeatureExtractor().fit([[[3, 0, 1], [0, 3, 1]]])
    first = extractor.transform([[[3, 0, 1], [0, 3, 1]]])
    second = extractor.transform([[[2, 1, 1], [1, 2, 1]]])

    assert first.shape == second.shape


def test_row_permutation_does_not_change_sorted_row_sum_features():
    extractor = TabularFeatureExtractor().fit([[[3, 0, 1], [0, 3, 1]]])
    first = extractor.transform([[[3, 0, 1], [0, 3, 1]]])[0]
    second = extractor.transform([[[0, 3, 1], [3, 0, 1]]])[0]
    indexes = [i for i, name in enumerate(extractor.feature_names_) if name.startswith("row_sum_")]

    assert np.allclose(first[indexes], second[indexes])


def test_column_permutation_does_not_change_sorted_column_sum_features():
    extractor = TabularFeatureExtractor().fit([[[3, 0, 1], [0, 3, 1]]])
    first = extractor.transform([[[3, 0, 1], [0, 3, 1]]])[0]
    second = extractor.transform([[[1, 3, 0], [1, 0, 3]]])[0]
    indexes = [i for i, name in enumerate(extractor.feature_names_) if name.startswith("col_sum_")]

    assert np.allclose(first[indexes], second[indexes])


def test_feature_spec_round_trip_preserves_transform():
    matrices = [[[3, 0, 1], [0, 3, 1]], [[1, 1], [1, 1], [1, 1]]]
    fitted = TabularFeatureExtractor().fit(matrices)

    restored = TabularFeatureExtractor.from_spec(fitted.to_spec())

    assert restored.to_spec() == fitted.to_spec()
    assert np.allclose(restored.transform(matrices), fitted.transform(matrices))
