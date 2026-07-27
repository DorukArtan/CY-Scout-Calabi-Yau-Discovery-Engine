from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

from pydantic import BaseModel, Field, PrivateAttr

ExplanationSource = Literal["foundry_local", "deterministic"]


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


@dataclass(frozen=True)
class LandscapeNeighbor:
    cicy_id: str
    h11: int
    h21: int
    euler: int
    distance: float
    position: LandscapePosition

    def __post_init__(self) -> None:
        distance = float(self.distance)
        if not isfinite(distance) or distance < 0.0:
            raise ValueError("landscape neighbor distance must be finite and non-negative")
        object.__setattr__(self, "cicy_id", str(self.cicy_id))
        object.__setattr__(self, "h11", int(self.h11))
        object.__setattr__(self, "h21", int(self.h21))
        object.__setattr__(self, "euler", int(self.euler))
        object.__setattr__(self, "distance", distance)


@dataclass(frozen=True)
class LandscapeFamiliarity:
    label: Literal["familiar", "edge", "outside"]
    nearest_distance: float
    p90_distance: float
    p99_distance: float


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
    _explanation_source: ExplanationSource | None = PrivateAttr(default=None)
    _landscape_position: LandscapePosition | None = PrivateAttr(default=None)
    _landscape_neighbors: tuple[LandscapeNeighbor, ...] = PrivateAttr(
        default_factory=tuple
    )
    _landscape_familiarity: LandscapeFamiliarity | None = PrivateAttr(default=None)
    _landscape_catalog_match: LandscapeNeighbor | None = PrivateAttr(default=None)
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
    def explanation_source(self) -> ExplanationSource | None:
        return self._explanation_source

    @property
    def landscape_position(self) -> LandscapePosition | None:
        return self._landscape_position

    @property
    def landscape_warning(self) -> str | None:
        return self._landscape_warning

    @property
    def landscape_neighbors(self) -> tuple[LandscapeNeighbor, ...]:
        return self._landscape_neighbors

    @property
    def landscape_familiarity(self) -> LandscapeFamiliarity | None:
        return self._landscape_familiarity

    @property
    def landscape_catalog_match(self) -> LandscapeNeighbor | None:
        return self._landscape_catalog_match

    def _set_landscape_context(
        self,
        position: LandscapePosition | None,
        warning: str | None = None,
        neighbors: tuple[LandscapeNeighbor, ...] = (),
        familiarity: LandscapeFamiliarity | None = None,
        catalog_match: LandscapeNeighbor | None = None,
    ) -> None:
        self._landscape_position = position
        self._landscape_neighbors = tuple(neighbors)
        self._landscape_familiarity = familiarity
        self._landscape_catalog_match = catalog_match
        self._landscape_warning = warning

    def _set_explanation_source(
        self,
        source: ExplanationSource,
    ) -> None:
        self._explanation_source = source


class PredictRequest(BaseModel):
    matrix: list[list[int]]
    include_explanation: bool = True
    top_k: int = 3
