from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from cy_scout.models.inference import InferenceCompatibilityError, InferenceOutput, TargetInference
from cy_scout.models.v4_bundle import load_v4_inference_bundle_data
from tests.v4_archive_factory import write_v4_archive


def test_inference_output_freezes_copied_float32_embeddings():
    values = np.arange(192, dtype=np.float64)
    target = TargetInference(prediction=1, confidence=0.8, top_k=((1, 0.8),))

    output = InferenceOutput(
        h11=target,
        h21=target,
        euler=0,
        embedding=values,
        scaled_embedding=values,
        artifact_version=4,
        artifact_type="cy_scout_multitask_ensemble_landscape",
        notice="Empirical estimate.",
    )

    values[0] = -1.0
    assert output.embedding.dtype == np.float32
    assert output.embedding[0] == 0.0
    assert output.embedding.flags.writeable is False
    with pytest.raises(ValueError):
        output.embedding[0] = 1.0


def test_loads_v4_inference_metadata_without_importing_torch(tmp_path: Path):
    path = write_v4_archive(tmp_path / "v4.zip")

    bundle = load_v4_inference_bundle_data(path)

    assert bundle.ensemble_seeds == (42, 314, 2718)
    assert bundle.model_payloads == (
        "model_state_seed_42.pt",
        "model_state_seed_314.pt",
        "model_state_seed_2718.pt",
    )
    assert bundle.train_embeddings.shape[1] == 192
    assert bundle.pair_bonus.shape == (17, 64)
    assert bundle.pca_components.shape == (3, 192)
    assert bundle.reference_embeddings.shape == (3, 192)
    assert bundle.reference_coordinates_3d.shape == (3, 3)
    assert bundle.reference_group_ids.shape == (3,)
    assert bundle.different_group_distances.shape == (3,)
    assert set(bundle.checkpoint_bytes) == set(bundle.model_payloads)
    assert "torch" not in sys.modules


def test_loaded_metadata_is_immutable_and_numeric_state_is_read_only(tmp_path: Path):
    bundle = load_v4_inference_bundle_data(write_v4_archive(tmp_path / "v4.zip"))

    with pytest.raises(ValueError):
        bundle.train_embeddings[0, 0] = 0.0
    with pytest.raises(ValueError):
        bundle.reference_embeddings[0, 0] = 0.0
    with pytest.raises(TypeError):
        bundle.architecture["hidden_width"] = 1
    with pytest.raises(TypeError):
        bundle.checkpoint_bytes["model_state_seed_42.pt"] = b"changed"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("manifest_seed_payload_misalignment", "model_payloads"),
        ("seed_payload_misalignment", "ensemble_seeds"),
        ("architecture_type", "architecture"),
        ("architecture_range", "hidden_width"),
        ("class_order", "h11_classes"),
        ("class_duplicate", "h21_classes"),
        ("matrix_bounds", "max_rows"),
        ("numeric_sigma", "numeric_sigma"),
        ("pair_bonus_shape", "pair_bonus"),
        ("ragged_pair_bonus", "pair_bonus"),
        ("missing_npz_array", "train_sample_weights"),
        ("embedding_width", "train_embeddings"),
        ("class_index", "train_h21_indices"),
        ("negative_weight", "train_sample_weights"),
        ("nonfinite_weight", "train_sample_weights"),
        ("zero_scaler_scale", "embedding_scaler_scale"),
        ("pca_shape", "pca_components"),
        ("missing_landscape_reference", "reference_coordinates_3d"),
        ("reference_shape", "different_group_distances"),
        ("negative_reference_distance", "different_group_distances"),
        ("nonfinite_values", "pca_mean"),
    ],
)
def test_rejects_incompatible_v4_inference_metadata(
    tmp_path: Path, mutation: str, message: str
):
    path = write_v4_archive(tmp_path / "v4.zip", mutation=mutation)

    with pytest.raises(InferenceCompatibilityError, match=message):
        load_v4_inference_bundle_data(path)
