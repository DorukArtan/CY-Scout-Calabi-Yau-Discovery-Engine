from __future__ import annotations

from cy_scout.domain.matrix_type import MatrixTypeClassification
from cy_scout.schemas import PredictionResult

EXPLANATION_EVIDENCE_VERSION = 1


def build_explanation_evidence(
    result: PredictionResult,
    classification: MatrixTypeClassification | None,
) -> dict[str, object]:
    """Build the bounded fact contract available to an explanation model."""
    validation = result.validation
    deterministic = {
        "validation": {
            "valid": validation.valid,
            "matrix_shape": (
                list(validation.matrix_shape)
                if validation.matrix_shape is not None
                else None
            ),
            "ambient_dimensions": validation.ambient_dimensions,
            "num_polynomials": validation.num_polynomials,
            "complex_dimension": validation.complex_dimension,
            "errors": list(validation.errors),
            "warnings": list(validation.warnings),
        },
        "matrix_classification": _classification_evidence(classification),
    }
    ml_prediction = _ml_prediction_evidence(result)
    similarity_context = {
        "nearest_examples": [
            {
                "cicy_id": example.cicy_id,
                "similarity": example.similarity,
                "h11": example.h11,
                "h21": example.h21,
            }
            for example in result.nearest_examples
        ],
        "landscape_familiarity": _familiarity_evidence(result),
        "nearest_cicy_records": [
            {
                "cicy_id": neighbor.cicy_id,
                "h11": neighbor.h11,
                "h21": neighbor.h21,
                "euler": neighbor.euler,
                "embedding_distance": neighbor.distance,
            }
            for neighbor in result.landscape_neighbors
        ],
        "near_exact_catalog_embedding_match": _catalog_match_evidence(result),
    }
    return {
        "contract_version": EXPLANATION_EVIDENCE_VERSION,
        "deterministic": deterministic,
        "ml_prediction": ml_prediction,
        "similarity_context": similarity_context,
    }


def _classification_evidence(
    classification: MatrixTypeClassification | None,
) -> dict[str, object] | None:
    if classification is None:
        return None
    return {
        "kind": classification.kind,
        "pattern_id": classification.pattern_id,
        "display_name": classification.display_name,
        "aliases": list(classification.aliases),
        "ambient_dimensions": (
            list(classification.ambient_dimensions)
            if classification.ambient_dimensions is not None
            else None
        ),
        "ambient_space": classification.ambient_space,
        "codimension": classification.codimension,
        "polynomial_multidegrees": [
            list(multidegree)
            for multidegree in classification.polynomial_multidegrees
        ],
        "description": classification.description,
        "reference_url": classification.reference_url,
        "validation_errors": list(classification.validation_errors),
    }


def _ml_prediction_evidence(result: PredictionResult) -> dict[str, object] | None:
    if result.h11 is None or result.h21 is None:
        return None
    return {
        "h11": {
            "prediction": result.h11.prediction,
            "confidence": result.h11.confidence,
            "top_k": [
                {
                    "value": candidate.value,
                    "probability": candidate.probability,
                }
                for candidate in result.h11.top_k
            ],
        },
        "h21": {
            "prediction": result.h21.prediction,
            "confidence": result.h21.confidence,
            "top_k": [
                {
                    "value": candidate.value,
                    "probability": candidate.probability,
                }
                for candidate in result.h21.top_k
            ],
        },
        "euler": result.euler,
        "warnings": list(result.warnings),
    }


def _familiarity_evidence(result: PredictionResult) -> dict[str, object] | None:
    familiarity = result.landscape_familiarity
    if familiarity is None:
        return None
    return {
        "label": familiarity.label,
        "nearest_embedding_distance": familiarity.nearest_distance,
        "p90_embedding_distance": familiarity.p90_distance,
        "p99_embedding_distance": familiarity.p99_distance,
        "interpretation": (
            "Heuristic model-familiarity signal; not mathematical validity."
        ),
    }


def _catalog_match_evidence(result: PredictionResult) -> dict[str, object] | None:
    match = result.landscape_catalog_match
    if match is None:
        return None
    return {
        "cicy_id": match.cicy_id,
        "h11": match.h11,
        "h21": match.h21,
        "euler": match.euler,
        "embedding_distance": match.distance,
        "interpretation": (
            "Near-exact float32 embedding match; not matrix identity or "
            "mathematical equivalence."
        ),
    }
