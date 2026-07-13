from __future__ import annotations

from pathlib import Path

from cy_scout.config import DEFAULT_INDEX_PATH, DEFAULT_MODEL_PATH
from cy_scout.domain.cicy import validate_cicy_matrix
from cy_scout.foundry.explainer import explain_with_foundry_or_fallback
from cy_scout.models.baseline import BaselineHodgeModel
from cy_scout.schemas import PredictionResult
from cy_scout.similarity.nearest import NearestCICYIndex
from cy_scout.uncertainty.scoring import probability_entropy

COLAB_TRAINING_MESSAGE = (
    "No trained local model artifact was found. Use "
    "notebooks/cy_scout_colab_training.ipynb in Google Colab. It exports "
    "cy_scout_model_bundle.joblib to Google Drive; that standalone bundle is "
    "not yet connected to local prediction."
)


def predict(
    matrix: list[list[int]],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    index_path: str | Path | None = DEFAULT_INDEX_PATH,
    include_explanation: bool = True,
    top_k: int = 3,
) -> PredictionResult:
    """Validate a matrix and predict Hodge numbers only when artifacts exist."""
    validation = validate_cicy_matrix(matrix)
    if not validation.valid:
        result = PredictionResult(
            valid=False,
            validation=validation,
            h11=None,
            h21=None,
            euler=None,
            uncertainty={},
            nearest_examples=[],
            explanation=None,
            warnings=[],
        )
        if include_explanation:
            result.explanation = explain_with_foundry_or_fallback(result)
        return result

    resolved_model_path = Path(model_path)
    if not resolved_model_path.exists():
        result = PredictionResult(
            valid=True,
            validation=validation,
            h11=None,
            h21=None,
            euler=None,
            uncertainty={"status": "missing_model"},
            nearest_examples=[],
            explanation=None,
            warnings=[COLAB_TRAINING_MESSAGE],
        )
        if include_explanation:
            result.explanation = explain_with_foundry_or_fallback(result)
        return result

    model = BaselineHodgeModel.load(resolved_model_path)
    h11, h21 = model.predict_matrix(matrix, top_k=top_k)
    euler = 2 * (h11.prediction - h21.prediction)
    nearest_examples = []
    if index_path is not None and Path(index_path).exists():
        nearest_examples = NearestCICYIndex.load(index_path).query(matrix, k=top_k)

    result = PredictionResult(
        valid=True,
        validation=validation,
        h11=h11,
        h21=h21,
        euler=euler,
        uncertainty={
            "h11_entropy": probability_entropy(h11.top_k),
            "h21_entropy": probability_entropy(h21.top_k),
        },
        nearest_examples=nearest_examples,
        explanation=None,
        warnings=[],
    )
    if include_explanation:
        result.explanation = explain_with_foundry_or_fallback(result)
    return result
