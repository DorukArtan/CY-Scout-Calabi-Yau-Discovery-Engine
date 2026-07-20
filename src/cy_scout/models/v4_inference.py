from __future__ import annotations

import io
import pickle
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from cy_scout.models.inference import (
    InferenceCompatibilityError,
    InferenceDependencyError,
    InferenceInputError,
    InferenceOutput,
)
from cy_scout.models.v4_bundle import load_v4_inference_bundle_data
from cy_scout.models.v4_math import (
    decode_hybrid_pair,
    knn_h21_probabilities,
    pad_matrix,
    scale_embedding,
    target_summary,
)


class V4InferenceEngine:
    """CPU-only runtime for the complete manifest-ordered V4 ensemble."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.bundle = load_v4_inference_bundle_data(self.path)
        self._torch = _import_torch()
        self._models = self._load_models()

    @property
    def models(self) -> tuple[Any, Any, Any]:
        return self._models

    def infer(self, matrix: list[list[int]], *, top_k: int) -> InferenceOutput:
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise InferenceInputError("top_k must be at least one")

        padded, row_mask, col_mask = pad_matrix(matrix, self.bundle.matrix_spec)
        torch = self._torch
        matrix_tensor = torch.from_numpy(padded)
        row_mask_tensor = torch.from_numpy(row_mask)
        col_mask_tensor = torch.from_numpy(col_mask)

        totals: dict[str, np.ndarray] | None = None
        with torch.inference_mode():
            for model in self._models:
                outputs = model(matrix_tensor, row_mask_tensor, col_mask_tensor)
                current = self._model_outputs(outputs)
                if totals is None:
                    totals = {
                        name: np.asarray(value, dtype=np.float64)
                        for name, value in current.items()
                    }
                else:
                    for name, value in current.items():
                        totals[name] += value

        if totals is None or len(self._models) != 3:
            raise InferenceCompatibilityError(
                "V4 inference requires the complete three-checkpoint ensemble"
            )
        averaged = {
            name: (value / len(self._models)).astype(np.float32)
            for name, value in totals.items()
        }
        embedding = averaged["embedding"][0]
        scaled_embedding = scale_embedding(
            embedding,
            self.bundle.embedding_scaler_mean,
            self.bundle.embedding_scaler_scale,
        )
        knn_probability = knn_h21_probabilities(
            scaled_embedding.reshape(1, -1),
            self.bundle.train_embeddings,
            self.bundle.train_h21_indices,
            self.bundle.train_sample_weights,
            neighbor_count=int(self.bundle.blend_config["neighbor_count"]),
            class_count=len(self.bundle.h21_classes),
        )
        h11_value, h21_value = decode_hybrid_pair(
            h11_probability=averaged["h11_probability"],
            h21_probability=averaged["h21_probability"],
            ordinal_value=averaged["ordinal_value"],
            regression_value=averaged["regression_value"],
            knn_probability=knn_probability,
            h11_classes=self.bundle.h11_classes,
            h21_classes=self.bundle.h21_classes,
            pair_bonus=self.bundle.pair_bonus,
            config=self.bundle.blend_config,
            numeric_sigma=self.bundle.numeric_sigma,
        )
        h11 = target_summary(
            probability=averaged["h11_probability"][0],
            classes=self.bundle.h11_classes,
            selected_class=h11_value,
            top_k=top_k,
        )
        h21 = target_summary(
            probability=averaged["h21_probability"][0],
            classes=self.bundle.h21_classes,
            selected_class=h21_value,
            top_k=top_k,
        )
        return InferenceOutput(
            h11=h11,
            h21=h21,
            euler=2 * (h11.prediction - h21.prediction),
            embedding=embedding,
            scaled_embedding=scaled_embedding,
            artifact_version=self.bundle.artifact_version,
            artifact_type=self.bundle.artifact_type,
            notice=self.bundle.notice,
        )

    def _load_models(self) -> tuple[Any, Any, Any]:
        from cy_scout.models.v4_network import BipartiteCICYNetV4

        models = []
        for seed, payload_name in zip(
            self.bundle.ensemble_seeds,
            self.bundle.model_payloads,
            strict=True,
        ):
            checkpoint = self._load_checkpoint(payload_name)
            self._validate_checkpoint(checkpoint, seed, payload_name)
            model = BipartiteCICYNetV4(
                hidden_width=int(self.bundle.architecture["hidden_width"]),
                message_rounds=int(self.bundle.architecture["message_rounds"]),
                dropout=float(self.bundle.architecture["dropout"]),
                max_degree=int(self.bundle.architecture["max_degree"]),
                h11_class_count=len(self.bundle.h11_classes),
                h21_class_count=len(self.bundle.h21_classes),
            )
            try:
                model.load_state_dict(checkpoint["state_dict"], strict=True)
            except (RuntimeError, TypeError, ValueError) as exc:
                raise InferenceCompatibilityError(
                    f"{payload_name} state_dict is incompatible with the V4 network: {exc}"
                ) from exc
            model.to("cpu")
            model.eval()
            models.append(model)

        if len(models) != 3:
            raise InferenceCompatibilityError(
                "V4 inference requires exactly three checkpoints"
            )
        return tuple(models)  # type: ignore[return-value]

    def _load_checkpoint(self, payload_name: str) -> Mapping[str, Any]:
        try:
            numpy_safe_globals = [
                np._core.multiarray.scalar,
                np.dtype,
                type(np.dtype(np.int64)),
            ]
            with self._torch.serialization.safe_globals(numpy_safe_globals):
                checkpoint = self._torch.load(
                    io.BytesIO(self.bundle.checkpoint_bytes[payload_name]),
                    map_location="cpu",
                    weights_only=True,
                )
        except (
            EOFError,
            IndexError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            pickle.UnpicklingError,
        ) as exc:
            raise InferenceCompatibilityError(
                f"{payload_name} is not a valid safe PyTorch checkpoint: {exc}"
            ) from exc
        if not isinstance(checkpoint, Mapping):
            raise InferenceCompatibilityError(
                f"{payload_name} must contain a checkpoint mapping"
            )
        return checkpoint

    def _validate_checkpoint(
        self,
        checkpoint: Mapping[str, Any],
        expected_seed: int,
        payload_name: str,
    ) -> None:
        required = {
            "seed",
            "state_dict",
            "architecture",
            "matrix_spec",
            "h11_classes",
            "h21_classes",
        }
        missing = sorted(required.difference(checkpoint))
        if missing:
            raise InferenceCompatibilityError(
                f"{payload_name} is missing checkpoint field(s): {', '.join(missing)}"
            )
        if (
            not isinstance(checkpoint["seed"], int)
            or isinstance(checkpoint["seed"], bool)
            or checkpoint["seed"] != expected_seed
        ):
            raise InferenceCompatibilityError(
                f"{payload_name} seed does not match manifest order"
            )
        if checkpoint["architecture"] != dict(self.bundle.architecture):
            raise InferenceCompatibilityError(
                f"{payload_name} architecture does not match preprocessing"
            )
        if checkpoint["matrix_spec"] != dict(self.bundle.matrix_spec):
            raise InferenceCompatibilityError(
                f"{payload_name} matrix_spec does not match preprocessing"
            )
        self._validate_checkpoint_classes(
            checkpoint["h11_classes"],
            self.bundle.h11_classes,
            payload_name,
            "h11_classes",
        )
        self._validate_checkpoint_classes(
            checkpoint["h21_classes"],
            self.bundle.h21_classes,
            payload_name,
            "h21_classes",
        )
        if not isinstance(checkpoint["state_dict"], Mapping):
            raise InferenceCompatibilityError(
                f"{payload_name} state_dict must be a mapping"
            )

    def _validate_checkpoint_classes(
        self,
        received: Any,
        expected: np.ndarray,
        payload_name: str,
        name: str,
    ) -> None:
        try:
            values = np.asarray(received)
        except (TypeError, ValueError) as exc:
            raise InferenceCompatibilityError(
                f"{payload_name} {name} must be an integer array"
            ) from exc
        if values.shape != expected.shape or not np.array_equal(values, expected):
            raise InferenceCompatibilityError(
                f"{payload_name} {name} does not match preprocessing"
            )

    def _model_outputs(self, outputs: tuple[Any, ...]) -> dict[str, np.ndarray]:
        torch = self._torch
        h11_logits, h21_logits, ordinal_logits, regression, embedding = outputs
        expected_index = torch.sigmoid(ordinal_logits).sum(dim=1).cpu().numpy()
        ordinal_value = np.interp(
            expected_index,
            np.arange(len(self.bundle.h21_classes), dtype=float),
            self.bundle.h21_classes.astype(float),
        )
        h21_min = float(self.bundle.h21_classes[0])
        h21_range = float(self.bundle.h21_classes[-1] - self.bundle.h21_classes[0])
        return {
            "h11_probability": torch.softmax(h11_logits, dim=1).cpu().numpy(),
            "h21_probability": torch.softmax(h21_logits, dim=1).cpu().numpy(),
            "ordinal_value": ordinal_value,
            "regression_value": h21_min + regression.cpu().numpy() * h21_range,
            "embedding": embedding.cpu().numpy(),
        }


def _import_torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise InferenceDependencyError(
            'V4 inference requires PyTorch; install with pip install -e ".[inference]"'
        ) from exc
    return torch


def load_v4_inference_engine(path: str | Path) -> V4InferenceEngine:
    return _load_v4_inference_engine(str(Path(path).resolve()))


@lru_cache(maxsize=2)
def _load_v4_inference_engine(resolved_path: str) -> V4InferenceEngine:
    return V4InferenceEngine(Path(resolved_path))
