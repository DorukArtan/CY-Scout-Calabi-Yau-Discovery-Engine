from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from cy_scout.models.inference import InferenceCompatibilityError  # noqa: E402
from cy_scout.models.v4_inference import (  # noqa: E402
    V4InferenceEngine,
    load_v4_inference_engine,
)
from tests.v4_inference_factory import (  # noqa: E402
    ENSEMBLE_SEEDS,
    write_v4_inference_bundle,
)


def test_engine_runs_complete_cpu_ensemble(tmp_path: Path):
    path = write_v4_inference_bundle(tmp_path / "v4.zip")

    engine = V4InferenceEngine(path)
    output = engine.infer([[3, 0, 1], [0, 3, 1]], top_k=3)

    assert output.h11.prediction in range(1, 18)
    assert output.h21.prediction in range(15, 79)
    assert output.euler == 2 * (output.h11.prediction - output.h21.prediction)
    assert output.embedding.shape == (192,)
    assert output.scaled_embedding.shape == (192,)
    assert len(output.h11.top_k) == 3
    assert len(output.h21.top_k) == 3
    assert all(
        parameter.device.type == "cpu"
        for model in engine.models
        for parameter in model.parameters()
    )


def test_engine_safely_loads_all_checkpoints_in_manifest_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = write_v4_inference_bundle(tmp_path / "v4.zip")
    observed: list[tuple[int, str | None, bool | None]] = []
    original_load = torch.load

    def recording_load(*args, **kwargs):
        checkpoint = original_load(*args, **kwargs)
        observed.append(
            (checkpoint["seed"], kwargs.get("map_location"), kwargs.get("weights_only"))
        )
        return checkpoint

    monkeypatch.setattr(torch, "load", recording_load)

    V4InferenceEngine(path)

    assert observed == [(seed, "cpu", True) for seed in ENSEMBLE_SEEDS]


def test_engine_safely_loads_exported_numpy_scalar_metadata(tmp_path: Path):
    path = write_v4_inference_bundle(
        tmp_path / "v4.zip",
        mutation="numpy_scalar_metadata",
    )

    engine = V4InferenceEngine(path)

    assert len(engine.models) == 3


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("checkpoint_seed", "seed"),
        ("checkpoint_architecture", "architecture"),
        ("checkpoint_matrix_spec", "matrix_spec"),
        ("checkpoint_classes", "h11_classes"),
        ("checkpoint_state_dict", "state_dict"),
        ("corrupt_checkpoint", "model_state_seed_42.pt"),
    ],
)
def test_engine_rejects_incompatible_checkpoints(
    tmp_path: Path, mutation: str, message: str
):
    path = write_v4_inference_bundle(tmp_path / "v4.zip", mutation=mutation)

    with pytest.raises(InferenceCompatibilityError, match=message):
        V4InferenceEngine(path)


def test_engine_cache_uses_resolved_path(tmp_path: Path):
    path = write_v4_inference_bundle(tmp_path / "v4.zip")

    first = load_v4_inference_engine(path)
    second = load_v4_inference_engine(path.parent / "." / path.name)

    assert first is second
