from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cy_scout.config import DEFAULT_INDEX_PATH, DEFAULT_MODEL_PATH
from cy_scout.domain.cicy import validate_cicy_matrix
from cy_scout.domain.matrix_type import (
    MatrixTypeClassification,
    classify_cicy_matrix,
)
from cy_scout.foundry.explainer import explain_outcome_with_foundry_or_fallback
from cy_scout.landscape import (
    LandscapeFamiliarityError,
    LandscapeNeighborError,
    LandscapeProjectionError,
    V4LandscapeCompatibilityError,
    assess_landscape_familiarity,
    is_near_exact_embedding_match,
    load_v4_landscape_bundle,
    nearest_reference_indices,
    project_scaled_embedding,
)
from cy_scout.models.baseline import BaselineHodgeModel
from cy_scout.models.inference import (
    InferenceCompatibilityError,
    InferenceDependencyError,
    InferenceInputError,
    InferenceNumericalError,
    InferenceOutput,
    TargetInference,
)
from cy_scout.schemas import (
    HodgeDistributionItem,
    HodgePrediction,
    LandscapeFamiliarity,
    LandscapeNeighbor,
    LandscapePosition,
    PredictionResult,
)
from cy_scout.similarity.nearest import NearestCICYIndex
from cy_scout.uncertainty.scoring import probability_entropy

COLAB_TRAINING_MESSAGE = (
    "No trained local model artifact was found. Use "
    "notebooks/cy_scout_colab_training.ipynb in Google Colab. It exports "
    "cy_scout_model_bundle_v4.zip; place it at "
    "artifacts/models/cy_scout_model_bundle_v4.zip and install live inference with "
    "pip install -e \".[inference]\"."
)


@dataclass(frozen=True)
class _LandscapeContext:
    position: LandscapePosition | None = None
    neighbors: tuple[LandscapeNeighbor, ...] = ()
    familiarity: LandscapeFamiliarity | None = None
    catalog_match: LandscapeNeighbor | None = None
    warning: str | None = None


def predict(
    matrix: list[list[int]],
    model_path: str | Path = DEFAULT_MODEL_PATH,
    index_path: str | Path | None = DEFAULT_INDEX_PATH,
    include_explanation: bool = True,
    top_k: int = 3,
    include_landscape_position: bool = False,
) -> PredictionResult:
    """Validate a matrix and predict Hodge numbers only when artifacts exist."""
    validation = validate_cicy_matrix(matrix)
    classification = classify_cicy_matrix(matrix)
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
            _attach_explanation(result, classification)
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
            _attach_explanation(result, classification)
        return result

    inference: InferenceOutput | None = None
    if resolved_model_path.suffix.lower() == ".zip":
        try:
            from cy_scout.models.v4_inference import load_v4_inference_engine

            inference = load_v4_inference_engine(resolved_model_path).infer(
                matrix,
                top_k=top_k,
            )
        except InferenceDependencyError as exc:
            return _inference_error_result(
                validation,
                exc,
                "inference_dependency_error",
                include_explanation,
                classification,
            )
        except InferenceCompatibilityError as exc:
            return _inference_error_result(
                validation,
                exc,
                "inference_compatibility_error",
                include_explanation,
                classification,
            )
        except InferenceInputError as exc:
            return _inference_error_result(
                validation,
                exc,
                "inference_input_error",
                include_explanation,
                classification,
            )
        except InferenceNumericalError as exc:
            return _inference_error_result(
                validation,
                exc,
                "inference_numerical_error",
                include_explanation,
                classification,
            )
        h11 = _hodge_prediction(inference.h11)
        h21 = _hodge_prediction(inference.h21)
        euler = inference.euler
        warnings = [inference.notice]
    else:
        model = BaselineHodgeModel.load(resolved_model_path)
        h11, h21 = model.predict_matrix(matrix, top_k=top_k)
        euler = 2 * (h11.prediction - h21.prediction)
        warnings = []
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
        warnings=warnings,
    )
    if include_landscape_position:
        if inference is None:
            result._set_landscape_context(
                None,
                "3B landscape placement requires the V4 ensemble artifact.",
            )
        else:
            context = _build_landscape_context(
                resolved_model_path,
                inference,
                neighbor_limit=top_k,
            )
            result._set_landscape_context(
                context.position,
                warning=context.warning,
                neighbors=context.neighbors,
                familiarity=context.familiarity,
                catalog_match=context.catalog_match,
            )
    if include_explanation:
        _attach_explanation(result, classification)
    return result


def _hodge_prediction(target: TargetInference) -> HodgePrediction:
    return HodgePrediction(
        prediction=target.prediction,
        confidence=target.confidence,
        top_k=[
            HodgeDistributionItem(value=value, probability=probability)
            for value, probability in target.top_k
        ],
    )


def _build_landscape_context(
    model_path: Path,
    inference: InferenceOutput,
    *,
    neighbor_limit: int,
) -> _LandscapeContext:
    try:
        bundle = load_v4_landscape_bundle(model_path)
        coordinate = project_scaled_embedding(
            inference.scaled_embedding,
            bundle.pca_components,
            bundle.pca_mean,
        )
        nearest = nearest_reference_indices(
            inference.scaled_embedding,
            bundle.reference_embeddings,
            limit=neighbor_limit,
        )
        neighbors = tuple(
            LandscapeNeighbor(
                cicy_id=str(bundle.reference_records[index]["cicy_id"]),
                h11=int(bundle.reference_records[index]["h11"]),
                h21=int(bundle.reference_records[index]["h21"]),
                euler=int(bundle.reference_records[index]["euler"]),
                distance=distance,
                position=LandscapePosition(
                    *bundle.reference_coordinates_3d[index].tolist()
                ),
            )
            for index, distance in nearest
        )
        familiarity = None
        quantiles = bundle.different_group_neighbor_quantiles
        if quantiles is not None:
            familiarity = assess_landscape_familiarity(
                neighbors[0].distance,
                p90_distance=quantiles["p90"],
                p99_distance=quantiles["p99"],
            )
        catalog_match = (
            neighbors[0]
            if is_near_exact_embedding_match(neighbors[0].distance)
            else None
        )
        return _LandscapeContext(
            position=LandscapePosition(*coordinate),
            neighbors=neighbors,
            familiarity=familiarity,
            catalog_match=catalog_match,
        )
    except (
        FileNotFoundError,
        V4LandscapeCompatibilityError,
        LandscapeProjectionError,
        LandscapeNeighborError,
        LandscapeFamiliarityError,
    ) as exc:
        return _LandscapeContext(
            warning=f"3B landscape position is unavailable: {exc}"
        )


def _inference_error_result(
    validation,
    error: RuntimeError,
    status: str,
    include_explanation: bool,
    classification: MatrixTypeClassification,
) -> PredictionResult:
    result = PredictionResult(
        valid=True,
        validation=validation,
        h11=None,
        h21=None,
        euler=None,
        uncertainty={"status": status},
        nearest_examples=[],
        explanation=None,
        warnings=[str(error)],
    )
    if include_explanation:
        _attach_explanation(result, classification)
    return result


def _attach_explanation(
    result: PredictionResult,
    classification: MatrixTypeClassification,
) -> None:
    outcome = explain_outcome_with_foundry_or_fallback(
        result,
        classification,
    )
    result.explanation = outcome.text
    result._set_explanation_source(outcome.source)
