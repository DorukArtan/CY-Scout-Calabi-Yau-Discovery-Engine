from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from cy_scout import config
from cy_scout.models.baseline import BaselineHodgeModel
from cy_scout.models.inference import (
    InferenceCompatibilityError,
    InferenceDependencyError,
    InferenceOutput,
    TargetInference,
)
from cy_scout.models.predict import predict
from cy_scout.schemas import HodgeDistributionItem, HodgePrediction


def _fake_output() -> InferenceOutput:
    h11 = TargetInference(prediction=14, confidence=0.9, top_k=((14, 0.9), (13, 0.1)))
    h21 = TargetInference(prediction=23, confidence=0.8, top_k=((23, 0.8), (24, 0.2)))
    return InferenceOutput(
        h11=h11,
        h21=h21,
        euler=-18,
        embedding=[0.0] * 192,
        scaled_embedding=[0.0] * 192,
        artifact_version=4,
        artifact_type="cy_scout_multitask_ensemble_landscape",
        notice="Empirical ensemble estimate; not mathematical certainty.",
    )


def test_default_model_path_is_the_v4_zip():
    assert config.DEFAULT_MODEL_PATH == config.DEFAULT_V4_MODEL_PATH
    assert config.DEFAULT_MODEL_PATH.name == "cy_scout_model_bundle_v4.zip"


def test_predict_routes_v4_zip_to_live_ensemble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "v4.zip"
    path.write_bytes(b"synthetic")
    output = _fake_output()
    monkeypatch.setattr(
        "cy_scout.models.v4_inference.load_v4_inference_engine",
        lambda received: SimpleNamespace(infer=lambda matrix, top_k: output),
    )
    monkeypatch.setattr(
        BaselineHodgeModel,
        "load",
        lambda *_: pytest.fail("V4 must not fall back to the baseline"),
    )

    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=path,
        index_path=None,
        include_explanation=False,
    )

    assert result.h11 is not None and result.h11.prediction == 14
    assert result.h21 is not None and result.h21.prediction == 23
    assert result.euler == -18
    assert result.warnings == [output.notice]


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (
            InferenceDependencyError('install with pip install -e ".[inference]"'),
            "inference_dependency_error",
        ),
        (
            InferenceCompatibilityError("checkpoint mismatch"),
            "inference_compatibility_error",
        ),
    ],
)
def test_predict_returns_structured_v4_inference_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: RuntimeError,
    status: str,
):
    path = tmp_path / "v4.zip"
    path.write_bytes(b"synthetic")

    def fail(_path):
        raise error

    monkeypatch.setattr(
        "cy_scout.models.v4_inference.load_v4_inference_engine",
        fail,
    )
    monkeypatch.setattr(
        BaselineHodgeModel,
        "load",
        lambda *_: pytest.fail("V4 errors must not fall back to the baseline"),
    )

    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=path,
        index_path=None,
        include_explanation=False,
    )

    assert result.valid is True
    assert result.h11 is None and result.h21 is None and result.euler is None
    assert result.uncertainty == {"status": status}
    assert result.warnings == [str(error)]


def test_predict_preserves_explicit_legacy_joblib_support(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "legacy.joblib"
    path.write_bytes(b"synthetic")
    prediction = HodgePrediction(
        prediction=1,
        confidence=1.0,
        top_k=[HodgeDistributionItem(value=1, probability=1.0)],
    )
    model = SimpleNamespace(predict_matrix=lambda matrix, top_k: (prediction, prediction))
    monkeypatch.setattr(BaselineHodgeModel, "load", lambda received: model)

    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=path,
        index_path=None,
        include_explanation=False,
    )

    assert result.h11 == prediction
    assert result.h21 == prediction
    assert result.euler == 0


def test_predict_runs_a_synthetic_v4_bundle(tmp_path: Path):
    pytest.importorskip("torch")
    from tests.v4_inference_factory import write_v4_inference_bundle

    path = write_v4_inference_bundle(tmp_path / "v4.zip")

    result = predict(
        [[3, 0, 1], [0, 3, 1]],
        model_path=path,
        index_path=None,
        include_explanation=False,
    )

    assert result.h11 is not None
    assert result.h21 is not None
    assert result.euler == 2 * (result.h11.prediction - result.h21.prediction)
