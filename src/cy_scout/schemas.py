from __future__ import annotations

from pydantic import BaseModel, Field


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
    valid: bool
    validation: ValidationResult
    h11: HodgePrediction | None
    h21: HodgePrediction | None
    euler: int | None
    uncertainty: dict
    nearest_examples: list[NearestExample] = Field(default_factory=list)
    explanation: str | None
    warnings: list[str] = Field(default_factory=list)


class PredictRequest(BaseModel):
    matrix: list[list[int]]
    include_explanation: bool = True
    top_k: int = 3
