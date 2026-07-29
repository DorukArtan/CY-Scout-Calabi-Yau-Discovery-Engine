from __future__ import annotations

from cy_scout.domain.matrix_type import MatrixTypeClassification
from cy_scout.schemas import PredictionResult
from cy_scout.uncertainty.scoring import confidence_level


def build_deterministic_explanation(
    result: PredictionResult,
    classification: MatrixTypeClassification | None = None,
) -> str:
    """Build a conservative Turkish explanation for a prediction result."""
    if not result.valid:
        errors = "; ".join(result.validation.errors) or "girdi geçersiz."
        return (
            "Bu matris deterministik CICY tarzı doğrulama kontrollerinden geçmedi. "
            f"Hatalar: {errors} Bu nedenle ML ya da fiziksel yorum amaçlı bir tahmin "
            "döndürülmedi. Bu çıktı matematiksel kanıt değildir."
        )

    classification_text = _classification_text(classification)
    if result.h11 is None or result.h21 is None:
        warning_text = " ".join(result.warnings)
        return (
            f"{classification_text} Matris deterministik kontrollerden geçti, ancak "
            "eğitilmiş model artefaktı "
            f"bulunmadığı için h11/h21 ML tahmini üretilmedi. {warning_text} "
            "Bu sistemin tahminleri gelecekte artefaktlar eklendiğinde de matematiksel kanıt "
            "olarak yorumlanmamalıdır."
        )

    h11_level = confidence_level(result.h11.confidence)
    h21_level = confidence_level(result.h21.confidence)
    nearest = ", ".join(
        f"{example.cicy_id} (benzerlik {example.similarity:.2f})"
        for example in result.nearest_examples
    )
    nearest_text = f" En yakın örnekler: {nearest}." if nearest else ""
    top_k_text = (
        f" h11 Top-K: {_top_k_text(result.h11.top_k)}."
        f" h21 Top-K: {_top_k_text(result.h21.top_k)}."
    )
    familiarity_text = _familiarity_text(result)
    landscape_neighbors_text = _landscape_neighbors_text(result)
    return (
        f"{classification_text} Model h11={result.h11.prediction} için {h11_level} güven "
        f"({result.h11.confidence:.2f}), h21={result.h21.prediction} için {h21_level} "
        f"güven ({result.h21.confidence:.2f}) verdi. Euler değeri {result.euler} olarak "
        f"hesaplandı.{top_k_text}{nearest_text}{familiarity_text}"
        f"{landscape_neighbors_text} Bu bir ML tahminidir; matematiksel kanıt değildir "
        "ve bilimsel doğrulama yerine geçmez."
    )


def _classification_text(
    classification: MatrixTypeClassification | None,
) -> str:
    if classification is None or classification.kind == "invalid":
        return ""
    multidegrees = ", ".join(
        "(" + ", ".join(str(value) for value in multidegree) + ")"
        for multidegree in classification.polynomial_multidegrees
    )
    structure = (
        f"Ortam çarpımı {classification.ambient_space}, "
        f"kodimensiyon {classification.codimension}, "
        f"polinom çoklu dereceleri {multidegrees}."
    )
    if classification.kind == "named_pattern":
        return (
            f"Deterministik matris sınıflandırması: {classification.display_name}. "
            f"{structure}"
        )
    return (
        "Deterministik yapısal sınıflandırmada doğrulanmış isimli bir desen "
        f"eşleşmedi. {structure}"
    )


def _top_k_text(candidates) -> str:
    return ", ".join(
        f"{candidate.value} (%{candidate.probability * 100.0:.1f})"
        for candidate in candidates
    )


def _familiarity_text(result: PredictionResult) -> str:
    familiarity = result.landscape_familiarity
    if familiarity is None:
        return ""
    return (
        f" Embedding familiarity durumu {familiarity.label}; en yakın embedding uzaklığı "
        f"{familiarity.nearest_distance:.6f}, p90 {familiarity.p90_distance:.6f} "
        f"ve p99 {familiarity.p99_distance:.6f}. Bu, model aşinalığına ilişkin "
        "sezgisel bir sinyaldir; matematiksel geçerlilik değildir."
    )


def _landscape_neighbors_text(result: PredictionResult) -> str:
    if not result.landscape_neighbors:
        return ""
    neighbors = ", ".join(
        f"CICY {neighbor.cicy_id} (embedding uzaklığı {neighbor.distance:.6f})"
        for neighbor in result.landscape_neighbors
    )
    return (
        f" En yakın CICY kayıtları: {neighbors}. Bu benzerlikler geometrik veya "
        "matematiksel eşdeğerlik kanıtı değildir."
    )
