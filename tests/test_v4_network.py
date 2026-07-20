from __future__ import annotations

import io
from pathlib import Path

import pytest

from cy_scout.models.v4_bundle import load_v4_inference_bundle_data

torch = pytest.importorskip("torch")

from cy_scout.models.v4_network import BipartiteCICYNetV4  # noqa: E402
from tests.v4_inference_factory import write_v4_inference_bundle  # noqa: E402


def _small_model(*, dropout: float = 0.0) -> BipartiteCICYNetV4:
    torch.manual_seed(123)
    return BipartiteCICYNetV4(
        hidden_width=8,
        message_rounds=2,
        dropout=dropout,
        max_degree=5,
        h11_class_count=3,
        h21_class_count=4,
    )


def _outputs(
    model: BipartiteCICYNetV4,
    matrices: torch.Tensor,
    row_mask: torch.Tensor,
    col_mask: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    with torch.inference_mode():
        return model(matrices, row_mask, col_mask)


def test_v4_network_output_shapes():
    model = _small_model().eval()
    matrices = torch.zeros((2, 4, 5), dtype=torch.float32)
    row_mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    col_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)

    h11, h21, ordinal, regression, embedding = _outputs(
        model, matrices, row_mask, col_mask
    )

    assert h11.shape == (2, 3)
    assert h21.shape == (2, 4)
    assert ordinal.shape == (2, 3)
    assert regression.shape == (2,)
    assert embedding.shape == (2, 8)


def test_v4_network_is_deterministic_in_evaluation_mode():
    model = _small_model(dropout=0.5).eval()
    matrices = torch.tensor([[[3, 0, 1], [0, 3, 1]]], dtype=torch.float32)
    row_mask = torch.ones((1, 2), dtype=torch.bool)
    col_mask = torch.ones((1, 3), dtype=torch.bool)

    first = _outputs(model, matrices, row_mask, col_mask)
    second = _outputs(model, matrices, row_mask, col_mask)

    for first_tensor, second_tensor in zip(first, second, strict=True):
        torch.testing.assert_close(first_tensor, second_tensor, rtol=0.0, atol=0.0)


def test_zero_padding_does_not_change_outputs():
    model = _small_model().eval()
    matrix = torch.tensor([[[3, 0], [1, 2]]], dtype=torch.float32)
    padded = torch.zeros((1, 4, 5), dtype=torch.float32)
    padded[:, :2, :2] = matrix

    original = _outputs(
        model,
        matrix,
        torch.ones((1, 2), dtype=torch.bool),
        torch.ones((1, 2), dtype=torch.bool),
    )
    with_padding = _outputs(
        model,
        padded,
        torch.tensor([[1, 1, 0, 0]], dtype=torch.bool),
        torch.tensor([[1, 1, 0, 0, 0]], dtype=torch.bool),
    )

    for original_tensor, padded_tensor in zip(original, with_padding, strict=True):
        torch.testing.assert_close(original_tensor, padded_tensor)


def test_v4_network_is_invariant_to_row_permutation():
    model = _small_model().eval()
    matrices = torch.tensor(
        [[[3, 0, 1, 0], [0, 2, 1, 1], [1, 1, 0, 2]]], dtype=torch.float32
    )
    row_mask = torch.ones((1, 3), dtype=torch.bool)
    col_mask = torch.ones((1, 4), dtype=torch.bool)
    permutation = torch.tensor([2, 0, 1])

    original = _outputs(model, matrices, row_mask, col_mask)
    permuted = _outputs(
        model, matrices[:, permutation], row_mask[:, permutation], col_mask
    )

    for original_tensor, permuted_tensor in zip(original, permuted, strict=True):
        torch.testing.assert_close(original_tensor, permuted_tensor)


def test_v4_network_is_invariant_to_column_permutation():
    model = _small_model().eval()
    matrices = torch.tensor(
        [[[3, 0, 1, 0], [0, 2, 1, 1], [1, 1, 0, 2]]], dtype=torch.float32
    )
    row_mask = torch.ones((1, 3), dtype=torch.bool)
    col_mask = torch.ones((1, 4), dtype=torch.bool)
    permutation = torch.tensor([3, 1, 0, 2])

    original = _outputs(model, matrices, row_mask, col_mask)
    permuted = _outputs(
        model, matrices[:, :, permutation], row_mask, col_mask[:, permutation]
    )

    for original_tensor, permuted_tensor in zip(original, permuted, strict=True):
        torch.testing.assert_close(original_tensor, permuted_tensor)


def test_v4_network_state_dictionary_round_trip():
    source = _small_model().eval()
    restored = _small_model().eval()
    restored.load_state_dict(source.state_dict(), strict=True)
    matrices = torch.tensor([[[3, 0, 1], [0, 3, 1]]], dtype=torch.float32)
    row_mask = torch.ones((1, 2), dtype=torch.bool)
    col_mask = torch.ones((1, 3), dtype=torch.bool)

    expected = _outputs(source, matrices, row_mask, col_mask)
    actual = _outputs(restored, matrices, row_mask, col_mask)

    for expected_tensor, actual_tensor in zip(expected, actual, strict=True):
        torch.testing.assert_close(expected_tensor, actual_tensor, rtol=0.0, atol=0.0)


def test_inference_bundle_checkpoints_are_deterministic_and_production_sized(
    tmp_path: Path,
):
    first = load_v4_inference_bundle_data(
        write_v4_inference_bundle(tmp_path / "first.zip")
    )
    second = load_v4_inference_bundle_data(
        write_v4_inference_bundle(tmp_path / "second.zip")
    )

    assert dict(first.architecture) == {
        "hidden_width": 192,
        "message_rounds": 4,
        "dropout": 0.2,
        "max_degree": 5,
    }
    assert first.h11_classes.shape == (17,)
    assert first.h21_classes.shape == (64,)
    for seed, payload_name in zip(first.ensemble_seeds, first.model_payloads, strict=True):
        checkpoint = torch.load(
            io.BytesIO(first.checkpoint_bytes[payload_name]),
            map_location="cpu",
            weights_only=True,
        )
        duplicate = torch.load(
            io.BytesIO(second.checkpoint_bytes[payload_name]),
            map_location="cpu",
            weights_only=True,
        )

        assert checkpoint["seed"] == seed
        assert checkpoint["architecture"] == dict(first.architecture)
        assert checkpoint["matrix_spec"] == dict(first.matrix_spec)
        assert checkpoint["h11_classes"] == first.h11_classes.tolist()
        assert checkpoint["h21_classes"] == first.h21_classes.tolist()
        assert len(checkpoint["state_dict"]) == len(duplicate["state_dict"])
        for name, tensor in checkpoint["state_dict"].items():
            torch.testing.assert_close(
                tensor, duplicate["state_dict"][name], rtol=0.0, atol=0.0
            )
        assert checkpoint["state_dict"]["edge_embedding.weight"].shape == (6, 192)
        assert checkpoint["state_dict"]["h11_head.weight"].shape == (17, 192)
        assert checkpoint["state_dict"]["h21_class_head.weight"].shape == (64, 192)
