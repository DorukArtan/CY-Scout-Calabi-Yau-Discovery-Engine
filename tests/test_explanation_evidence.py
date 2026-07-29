from cy_scout.domain.matrix_type import classify_cicy_matrix
from cy_scout.explain.deterministic import build_deterministic_explanation
from cy_scout.explain.evidence import build_explanation_evidence
from cy_scout.schemas import (
    HodgeDistributionItem,
    HodgePrediction,
    LandscapeFamiliarity,
    LandscapeNeighbor,
    LandscapePosition,
    PredictionResult,
    ValidationResult,
)


def _prediction_result() -> PredictionResult:
    result = PredictionResult(
        valid=True,
        validation=ValidationResult(
            valid=True,
            matrix_shape=(1, 1),
            ambient_dimensions=[4],
            num_polynomials=1,
            complex_dimension=3,
        ),
        h11=HodgePrediction(
            prediction=1,
            confidence=1.0,
            top_k=[
                HodgeDistributionItem(value=1, probability=1.0),
                HodgeDistributionItem(value=2, probability=0.0),
            ],
        ),
        h21=HodgePrediction(
            prediction=101,
            confidence=0.996,
            top_k=[
                HodgeDistributionItem(value=101, probability=0.996),
                HodgeDistributionItem(value=89, probability=0.002),
            ],
        ),
        euler=-200,
        uncertainty={"h11_entropy": 0.0, "h21_entropy": 0.03},
        nearest_examples=[],
        explanation=None,
        warnings=["Empirical estimate."],
    )
    result._set_landscape_context(
        LandscapePosition(123.456, 234.567, 345.678),
        neighbors=(
            LandscapeNeighbor(
                cicy_id="7890",
                h11=1,
                h21=101,
                euler=-200,
                distance=0.000004,
                position=LandscapePosition(11.0, 22.0, 33.0),
            ),
        ),
        familiarity=LandscapeFamiliarity(
            label="familiar",
            nearest_distance=0.000004,
            p90_distance=7.1,
            p99_distance=12.6,
        ),
    )
    return result


def test_explanation_evidence_separates_deterministic_ml_and_similarity_facts():
    result = _prediction_result()
    classification = classify_cicy_matrix([[5]])

    evidence = build_explanation_evidence(result, classification)

    assert evidence["contract_version"] == 1
    assert evidence["deterministic"]["validation"] == {
        "valid": True,
        "matrix_shape": [1, 1],
        "ambient_dimensions": [4],
        "num_polynomials": 1,
        "complex_dimension": 3,
        "errors": [],
        "warnings": [],
    }
    assert evidence["deterministic"]["matrix_classification"]["display_name"] == (
        "Quintic"
    )
    assert evidence["ml_prediction"]["h11"]["prediction"] == 1
    assert evidence["ml_prediction"]["h21"]["top_k"][1] == {
        "value": 89,
        "probability": 0.002,
    }
    assert evidence["ml_prediction"]["euler"] == -200
    assert evidence["similarity_context"]["landscape_familiarity"]["label"] == (
        "familiar"
    )
    assert evidence["similarity_context"]["nearest_cicy_records"][0] == {
        "cicy_id": "7890",
        "h11": 1,
        "h21": 101,
        "euler": -200,
        "embedding_distance": 0.000004,
    }


def test_explanation_evidence_never_exposes_embedding_or_3d_coordinates():
    evidence = build_explanation_evidence(
        _prediction_result(),
        classify_cicy_matrix([[5]]),
    )
    rendered = repr(evidence)

    assert "landscape_position" not in rendered
    assert "scaled_embedding" not in rendered
    assert "reference_embeddings" not in rendered
    assert "123.456" not in rendered
    assert "234.567" not in rendered
    assert "345.678" not in rendered


def test_deterministic_explanation_includes_type_top_k_and_familiarity():
    explanation = build_deterministic_explanation(
        _prediction_result(),
        classify_cicy_matrix([[5]]),
    )

    assert "Quintic" in explanation
    assert "P^4" in explanation
    assert "kodimensiyon 1" in explanation
    assert "h11 Top-K" in explanation
    assert "h21 Top-K" in explanation
    assert "familiar" in explanation
    assert "7890" in explanation
    assert "192B" not in explanation
    assert "matematiksel kanıt değildir" in explanation
