from __future__ import annotations

from cy_scout.schemas import PredictionResult
from cy_scout.uncertainty.scoring import confidence_level


def build_deterministic_explanation(result: PredictionResult) -> str:
    """Build a conservative Turkish explanation for a prediction result."""
    if not result.valid:
        errors = "; ".join(result.validation.errors) or "girdi geçersiz."
        return (
            "Bu matris deterministik CICY tarzı doğrulama kontrollerinden geçmedi. "
            f"Hatalar: {errors} Bu nedenle ML ya da fiziksel yorum amaçlı bir tahmin "
            "döndürülmedi. Bu çıktı matematiksel kanıt değildir."
        )

    if result.h11 is None or result.h21 is None:
        warning_text = " ".join(result.warnings)
        return (
            "Matris deterministik kontrollerden geçti, ancak eğitilmiş model artefaktı "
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
    return (
        f"Model h11={result.h11.prediction} için {h11_level} güven "
        f"({result.h11.confidence:.2f}), h21={result.h21.prediction} için {h21_level} "
        f"güven ({result.h21.confidence:.2f}) verdi. Euler değeri {result.euler} olarak "
        f"hesaplandı.{nearest_text} Bu bir ML tahminidir; matematiksel kanıt değildir ve "
        "bilimsel doğrulama yerine geçmez."
    )
