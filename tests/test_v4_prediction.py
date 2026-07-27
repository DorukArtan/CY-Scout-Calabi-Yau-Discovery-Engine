from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cy_scout import config, schemas
from cy_scout.landscape import V4LandscapeCompatibilityError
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


def test_default_prediction_does_not_load_landscape_data(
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
        "cy_scout.models.predict.load_v4_landscape_bundle",
        lambda *_: pytest.fail("default predict must not load landscape data"),
        raising=False,
    )

    result = predict(
        [[5]], model_path=path, index_path=None, include_explanation=False
    )

    assert result.landscape_position is None
    assert result.landscape_neighbors == ()
    assert result.landscape_familiarity is None
    assert result.landscape_catalog_match is None
    assert result.landscape_warning is None


def test_requested_landscape_position_reuses_one_scaled_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert hasattr(schemas, "LandscapePosition")
    path = tmp_path / "v4.zip"
    path.write_bytes(b"synthetic")
    output = replace(
        _fake_output(),
        embedding=np.full(192, -99.0, dtype=np.float32),
        scaled_embedding=np.arange(192, dtype=np.float32) / 10.0,
    )
    calls = {"infer": 0, "top_k": None}

    def infer(matrix, top_k):
        calls["infer"] += 1
        calls["top_k"] = top_k
        return output

    pca_components = np.zeros((3, 192), dtype=np.float32)
    pca_components[:, :3] = np.eye(3, dtype=np.float32)
    reference_embeddings = np.repeat(
        output.scaled_embedding[np.newaxis, :],
        6,
        axis=0,
    )
    reference_embeddings[:, 0] += [2.0, -1.0, 0.0, 1.0, 1.0, 3.0]
    reference_coordinates = np.arange(18, dtype=np.float32).reshape(6, 3)
    reference_records = [
        {
            "cicy_id": str(index + 1),
            "h11": index + 10,
            "h21": index + 20,
            "euler": -2 * index,
        }
        for index in range(6)
    ]
    monkeypatch.setattr(
        "cy_scout.models.v4_inference.load_v4_inference_engine",
        lambda received: SimpleNamespace(infer=infer),
    )
    monkeypatch.setattr(
        "cy_scout.models.predict.load_v4_landscape_bundle",
        lambda received: SimpleNamespace(
            pca_components=pca_components,
            pca_mean=np.zeros(192, dtype=np.float32),
            reference_embeddings=reference_embeddings,
            reference_coordinates_3d=reference_coordinates,
            reference_records=reference_records,
            different_group_neighbor_quantiles={"p90": 7.0, "p99": 12.0},
        ),
        raising=False,
    )

    result = predict(
        [[5]],
        model_path=path,
        index_path=None,
        include_explanation=False,
        top_k=4,
        include_landscape_position=True,
    )

    assert calls["infer"] == 1
    assert calls["top_k"] == 4
    assert result.landscape_position is not None
    assert result.landscape_position.x == pytest.approx(
        float(output.scaled_embedding[0])
    )
    assert result.landscape_position.y == pytest.approx(
        float(output.scaled_embedding[1])
    )
    assert result.landscape_position.z == pytest.approx(
        float(output.scaled_embedding[2])
    )
    assert [
        (neighbor.cicy_id, neighbor.distance)
        for neighbor in result.landscape_neighbors
    ] == [
        ("3", 0.0),
        ("2", 1.0),
        ("4", 1.0),
        ("5", 1.0),
    ]
    assert result.landscape_neighbors[0].position == schemas.LandscapePosition(
        *reference_coordinates[2]
    )
    assert result.landscape_familiarity == schemas.LandscapeFamiliarity(
        label="familiar",
        nearest_distance=0.0,
        p90_distance=7.0,
        p99_distance=12.0,
    )
    assert result.landscape_catalog_match == result.landscape_neighbors[0]
    assert "landscape_position" not in result.model_dump()
    assert "landscape_neighbors" not in result.model_dump()
    assert "landscape_familiarity" not in result.model_dump()
    assert "landscape_catalog_match" not in result.model_dump()
    assert "landscape_warning" not in result.model_dump()


def test_landscape_failure_preserves_successful_prediction(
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
        "cy_scout.models.predict.load_v4_landscape_bundle",
        lambda received: (_ for _ in ()).throw(
            V4LandscapeCompatibilityError("broken landscape")
        ),
        raising=False,
    )

    result = predict(
        [[5]],
        model_path=path,
        index_path=None,
        include_explanation=False,
        include_landscape_position=True,
    )

    assert result.h11 is not None and result.h11.prediction == output.h11.prediction
    assert result.h21 is not None and result.h21.prediction == output.h21.prediction
    assert result.h11.confidence == output.h11.confidence
    assert result.h21.confidence == output.h21.confidence
    assert [
        (candidate.value, candidate.probability) for candidate in result.h11.top_k
    ] == list(output.h11.top_k)
    assert [
        (candidate.value, candidate.probability) for candidate in result.h21.top_k
    ] == list(output.h21.top_k)
    assert result.euler == output.euler
    assert result.landscape_position is None
    assert result.landscape_neighbors == ()
    assert result.landscape_familiarity is None
    assert result.landscape_catalog_match is None
    assert result.landscape_warning is not None
    assert "broken landscape" in result.landscape_warning


def test_requested_landscape_context_is_available_to_explanation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    path = tmp_path / "v4.zip"
    path.write_bytes(b"synthetic")
    output = _fake_output()
    familiarity = schemas.LandscapeFamiliarity(
        label="familiar",
        nearest_distance=0.1,
        p90_distance=1.0,
        p99_distance=2.0,
    )
    captured = {}
    monkeypatch.setattr(
        "cy_scout.models.v4_inference.load_v4_inference_engine",
        lambda received: SimpleNamespace(infer=lambda matrix, top_k: output),
    )
    monkeypatch.setattr(
        "cy_scout.models.predict._build_landscape_context",
        lambda *args, **kwargs: SimpleNamespace(
            position=None,
            neighbors=(),
            familiarity=familiarity,
            catalog_match=None,
            warning=None,
        ),
    )

    def explain(result, classification):
        captured["familiarity"] = result.landscape_familiarity
        captured["classification"] = classification
        return SimpleNamespace(text="Yerel açıklama", source="deterministic")

    monkeypatch.setattr(
        "cy_scout.models.predict.explain_outcome_with_foundry_or_fallback",
        explain,
    )

    result = predict(
        [[5]],
        model_path=path,
        index_path=None,
        include_explanation=True,
        include_landscape_position=True,
    )

    assert captured["familiarity"] == familiarity
    assert captured["classification"].pattern_id == "quintic"
    assert result.explanation == "Yerel açıklama"
    assert result.explanation_source == "deterministic"
