from pathlib import Path

from cy_scout.models.predict import predict


def test_missing_model_returns_structured_result(tmp_path: Path):
    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=tmp_path / "missing.joblib",
        index_path=tmp_path / "missing-index.joblib",
    )

    assert result.valid is True
    assert result.h11 is None
    assert result.h21 is None
    assert result.euler is None
    assert any("Colab" in warning for warning in result.warnings)
    warning = result.warnings[0]
    assert "notebooks/cy_scout_colab_training.ipynb" in warning
    assert "cy_scout_model_bundle.joblib" in warning
    assert "not yet connected to local prediction" in warning


def test_invalid_matrix_returns_no_hodge_predictions(tmp_path: Path):
    result = predict(
        [[1, 1], [1, 1]],
        model_path=tmp_path / "missing.joblib",
        index_path=None,
    )

    assert result.valid is False
    assert result.h11 is None
    assert result.h21 is None
    assert result.euler is None
    assert result.validation.errors
