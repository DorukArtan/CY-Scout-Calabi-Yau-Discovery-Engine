from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TargetInference:
    prediction: int
    confidence: float
    top_k: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class InferenceOutput:
    h11: TargetInference
    h21: TargetInference
    euler: int
    embedding: np.ndarray
    scaled_embedding: np.ndarray
    artifact_version: int
    artifact_type: str
    notice: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "embedding", _freeze_embedding(self.embedding, "embedding"))
        object.__setattr__(
            self,
            "scaled_embedding",
            _freeze_embedding(self.scaled_embedding, "scaled_embedding"),
        )


class InferenceError(RuntimeError):
    pass


class InferenceDependencyError(InferenceError):
    pass


class InferenceCompatibilityError(InferenceError):
    pass


class InferenceInputError(InferenceError):
    pass


class InferenceNumericalError(InferenceError):
    pass


class InferenceBackend(Protocol):
    def infer(self, matrix: list[list[int]], *, top_k: int) -> InferenceOutput: ...


def _freeze_embedding(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).copy()
    if array.ndim != 1 or array.shape != (192,):
        raise InferenceCompatibilityError(f"{name} must have shape (192,); got {array.shape}")
    if not np.isfinite(array).all():
        raise InferenceNumericalError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array
