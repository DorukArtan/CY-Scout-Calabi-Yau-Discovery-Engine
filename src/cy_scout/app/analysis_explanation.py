from __future__ import annotations

from dataclasses import dataclass

from cy_scout.domain.matrix_type import MatrixTypeClassification
from cy_scout.schemas import PredictionResult


@dataclass(frozen=True)
class ExplanationSection:
    section_id: str
    title: str
    body: str


FAMILIARITY_LABELS = {
    "familiar": "Referanslara yakın",
    "edge": "Referans sınırında",
    "outside": "Referans dağılımı dışında",
}


def build_explanation_sections(
    result: PredictionResult,
    classification: MatrixTypeClassification | None,
) -> tuple[ExplanationSection, ...]:
    """Build concise, evidence-scoped explanation sections for the UI."""
    return (
        ExplanationSection("summary", "Sonuç özeti", _result_summary(result)),
        ExplanationSection(
            "structure",
            "Yapısal değerlendirme",
            structure_summary(classification),
        ),
        ExplanationSection(
            "familiarity",
            "Model aşinalığı ve benzerlik",
            _familiarity_summary(result),
        ),
        ExplanationSection(
            "boundary",
            "Bilimsel sınır",
            (
                "Bu sonuç model destekli bir tahmindir; matematiksel kanıt "
                "değildir. Özellik uzayı yakınlığı geometrik veya matematiksel "
                "eşdeğerlik göstermez ve bağımsız bilimsel doğrulamanın yerini almaz."
            ),
        ),
    )


def _result_summary(result: PredictionResult) -> str:
    if result.h11 is None or result.h21 is None:
        return "Bu analiz için model tahmini üretilmedi."
    euler_text = "hesaplanmadı" if result.euler is None else str(result.euler)
    return (
        f"Model tahmini h11={result.h11.prediction} ve h21={result.h21.prediction}. "
        f"Bu tahminlerden hesaplanan Euler karakteristiği {euler_text}. "
        f"Model güveni h11 için %{result.h11.confidence * 100:.1f}, "
        f"h21 için %{result.h21.confidence * 100:.1f}."
    )


def structure_summary(
    classification: MatrixTypeClassification | None,
) -> str:
    if classification is None:
        return "Bu analiz için yapısal sınıflandırma bilgisi bulunmuyor."
    if classification.kind == "invalid":
        return "Deterministik doğrulama geçilmediği için yapısal sınıflandırma atanmadı."

    pattern_summary = (
        f"{classification.display_name}, doğrulanmış adlandırılmış bir "
        "konfigürasyon deseniyle eşleşti."
        if classification.kind == "named_pattern"
        else "Doğrulanmış adlandırılmış bir konfigürasyon deseni eşleşmedi."
    )
    facts: list[str] = []
    if classification.ambient_space is not None:
        facts.append(f"Ortam çarpımı {classification.ambient_space}")
    if classification.codimension is not None:
        facts.append(f"kodimensiyon {classification.codimension}")
    if classification.polynomial_multidegrees:
        multidegrees = ", ".join(
            "(" + ", ".join(str(value) for value in multidegree) + ")"
            for multidegree in classification.polynomial_multidegrees
        )
        facts.append(f"polinom çoklu dereceleri {multidegrees}")
    if not facts:
        return pattern_summary
    return f"{pattern_summary} {', '.join(facts)}."


def _familiarity_summary(result: PredictionResult) -> str:
    familiarity = result.landscape_familiarity
    if familiarity is None:
        return "Bu analiz için model aşinalığı bilgisi hesaplanmadı."
    label = FAMILIARITY_LABELS[familiarity.label]
    return (
        f"Aşinalık sınıfı: {label}. En yakın özellik uzayı uzaklığı "
        f"{familiarity.nearest_distance:.6f}; referans eşikleri "
        f"p90={familiarity.p90_distance:.6f} ve "
        f"p99={familiarity.p99_distance:.6f}."
    )
