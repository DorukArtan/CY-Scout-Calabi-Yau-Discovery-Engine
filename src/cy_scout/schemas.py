from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from pydantic import BaseModel, Field, PrivateAttr


@dataclass(frozen=True)
class LandscapePosition:
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        coordinates = tuple(float(value) for value in (self.x, self.y, self.z))
        if not all(isfinite(value) for value in coordinates):
            raise ValueError("landscape position must contain only finite values")
        object.__setattr__(self, "x", coordinates[0])
        object.__setattr__(self, "y", coordinates[1])
        object.__setattr__(self, "z", coordinates[2])


class HodgeDistributionItem(BaseModel):
    value: int
    probability: float


class HodgePrediction(BaseModel):
    prediction: int
    confidence: float
    top_k: list[HodgeDistributionItem]


class ValidationResult(BaseModel):
    valid: bool
    matrix_shape: tuple[int, int] | None
    ambient_dimensions: list[int] | None
    num_polynomials: int | None
    complex_dimension: int | None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class NearestExample(BaseModel):
    cicy_id: str
    similarity: float
    h11: int | None
    h21: int | None


class PredictionResult(BaseModel):
    _landscape_position: LandscapePosition | None = PrivateAttr(default=None)
    _landscape_warning: str | None = PrivateAttr(default=None)

    valid: bool
    validation: ValidationResult
    h11: HodgePrediction | None
    h21: HodgePrediction | None
    euler: int | None
    uncertainty: dict
    nearest_examples: list[NearestExample] = Field(default_factory=list)
    explanation: str | None
    warnings: list[str] = Field(default_factory=list)

    @property
    def landscape_position(self) -> LandscapePosition | None:
        return self._landscape_position

    @property
    def landscape_warning(self) -> str | None:
        return self._landscape_warning

    def _set_landscape_context(
        self,
        position: LandscapePosition | None,
        warning: str | None = None,
    ) -> None:
        self._landscape_position = position
        self._landscape_warning = warning


class PredictRequest(BaseModel):
    matrix: list[list[int]]
    include_explanation: bool = True
    top_k: int = 3
