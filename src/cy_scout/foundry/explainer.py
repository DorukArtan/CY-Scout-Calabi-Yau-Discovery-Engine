from __future__ import annotations

import json
import re
from dataclasses import dataclass

from cy_scout.domain.matrix_type import MatrixTypeClassification
from cy_scout.explain.deterministic import build_deterministic_explanation
from cy_scout.explain.evidence import build_explanation_evidence
from cy_scout.foundry.client import FoundryLocalClient, FoundryUnavailable
from cy_scout.schemas import ExplanationSource, PredictionResult


@dataclass(frozen=True)
class ExplanationOutcome:
    text: str
    source: ExplanationSource


def explain_with_foundry_or_fallback(
    result: PredictionResult,
    classification: MatrixTypeClassification | None = None,
) -> str:
    """Use Foundry Local when available; otherwise return deterministic Turkish text."""
    return explain_outcome_with_foundry_or_fallback(
        result,
        classification,
    ).text


def explain_outcome_with_foundry_or_fallback(
    result: PredictionResult,
    classification: MatrixTypeClassification | None = None,
) -> ExplanationOutcome:
    """Return a source-labelled, bounded Foundry explanation or deterministic text."""
    fallback = build_deterministic_explanation(result, classification)
    if not result.valid or result.h11 is None or result.h21 is None:
        return ExplanationOutcome(text=fallback, source="deterministic")

    evidence = build_explanation_evidence(result, classification)
    try:
        client = FoundryLocalClient()
        response = client.chat(
            _build_foundry_messages(
                result,
                classification,
                evidence,
                fallback,
            ),
            temperature=0.0,
            max_tokens=350,
        )
        _validate_foundry_response(response, result, classification, evidence)
        return ExplanationOutcome(text=response.strip(), source="foundry_local")
    except FoundryUnavailable:
        return ExplanationOutcome(text=fallback, source="deterministic")


def _validate_foundry_response(
    response: str,
    result: PredictionResult,
    classification: MatrixTypeClassification | None,
    evidence: dict[str, object],
) -> None:
    text = response.strip()
    lowered = text.casefold()
    if not text or len(text) > 2_000:
        raise FoundryUnavailable("Foundry explanation length is outside the contract.")
    if (
        "matematiksel kanıt değildir" not in lowered
        and "matematiksel kanıt olarak yorumlanmamalıdır" not in lowered
    ):
        raise FoundryUnavailable("Foundry explanation omitted the proof disclaimer.")
    if any(
        phrase in lowered
        for phrase in (
            "matematiksel kanıttır",
            "matematiksel bir kanıttır",
            "kesin olarak kanıtlar",
            "ispatlanmıştır",
            "bilimsel olarak kanıtlanmıştır",
        )
    ):
        raise FoundryUnavailable("Foundry explanation made a prohibited claim.")

    allowed_urls = _allowed_urls(classification)
    for url in re.findall(r"https?://[^\s)>\]]+", text):
        if url.rstrip(".,;") not in allowed_urls:
            raise FoundryUnavailable("Foundry explanation invented a citation or URL.")

    if classification is not None:
        if (
            classification.kind == "named_pattern"
            and classification.display_name is not None
            and classification.display_name.casefold() not in lowered
        ):
            raise FoundryUnavailable(
                "Foundry explanation changed or omitted the named matrix pattern."
            )
        if classification.kind == "structural" and "yapısal" not in lowered:
            raise FoundryUnavailable(
                "Foundry explanation did not preserve structural classification."
            )

    if result.h11 is not None and not _has_assignment(
        text,
        "h11",
        result.h11.prediction,
    ):
        raise FoundryUnavailable("Foundry explanation changed or omitted h11.")
    if result.h21 is not None and not _has_assignment(
        text,
        "h21",
        result.h21.prediction,
    ):
        raise FoundryUnavailable("Foundry explanation changed or omitted h21.")
    if result.euler is not None and not re.search(
        rf"\beuler\b(?:\s+değeri)?\s*(?:=|olarak)?\s*{re.escape(str(result.euler))}\b",
        text,
        flags=re.IGNORECASE,
    ):
        raise FoundryUnavailable("Foundry explanation changed or omitted Euler.")

    scrubbed = re.sub(r"\bh(?:11|21)\b", "", text, flags=re.IGNORECASE)
    for url in allowed_urls:
        scrubbed = scrubbed.replace(url, "")
    allowed_numbers = _allowed_number_tokens(evidence)
    used_numbers = {
        token.replace(",", ".")
        for token in re.findall(r"-?\d+(?:[.,]\d+)?", scrubbed)
    }
    if not used_numbers.issubset(allowed_numbers):
        raise FoundryUnavailable("Foundry explanation introduced an unknown number.")


def _build_foundry_messages(
    result: PredictionResult,
    classification: MatrixTypeClassification | None,
    evidence: dict[str, object],
    safe_draft: str,
) -> list[dict[str, str]]:
    required_fragments = [
        f"h11={result.h11.prediction}",
        f"h21={result.h21.prediction}",
        f"Euler={result.euler}",
    ]
    if (
        classification is not None
        and classification.kind == "named_pattern"
        and classification.display_name is not None
    ):
        required_fragments.insert(0, classification.display_name)
    elif classification is not None and classification.kind == "structural":
        required_fragments.insert(0, "yapısal")
    required_text = ", ".join(f"'{fragment}'" for fragment in required_fragments)
    disclaimer = (
        "Bu bir ML tahminidir; matematiksel kanıt değildir ve bilimsel "
        "doğrulama yerine geçmez."
    )
    evidence_json = json.dumps(
        evidence,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return [
        {
            "role": "system",
            "content": (
                "/no_think\nYou are an evidence-grounded science communicator for "
                "CY-Scout. Use only the supplied safe draft and evidence. Explain "
                "those facts in natural Turkish, but never add, change, infer, or "
                "swap facts, numbers, citations, or scientific claims. Never "
                "describe deterministic classification or an ML prediction as "
                "mathematical proof. If uncertain, stay close to the safe draft."
            ),
        },
        {
            "role": "user",
            "content": (
                "Aşağıdaki güvenli taslağı, anlamını ve sayısal değerlerini "
                "değiştirmeden tek ve kısa bir Türkçe paragraf olarak yaz. Görevden, "
                "JSON'dan veya metinden bahsetme. Markdown kullanma. Yanıt şu "
                f"parçaların tamamını aynen içermeli: {required_text}. Yanıtı aynen "
                "bir kez şu bilimsel sınırla tamamla: ML sonucu matematiksel kanıt "
                f"veya bilimsel doğrulama değildir. Örnek ifade: '{disclaimer}' "
                "Deterministik sınıflandırmayı da ML çıktısını da kanıt olarak "
                "adlandırma.\n\n"
                f"GÜVENLİ TASLAK:\n{safe_draft}\n\n"
                f"KANIT JSON:\n{evidence_json}"
            ),
        },
    ]


def _has_assignment(text: str, target: str, value: int) -> bool:
    return bool(
        re.search(
            rf"\b{target}\b\s*=\s*{re.escape(str(value))}\b",
            text,
            flags=re.IGNORECASE,
        )
    )


def _allowed_urls(
    classification: MatrixTypeClassification | None,
) -> set[str]:
    if classification is None or classification.reference_url is None:
        return set()
    return {classification.reference_url}


def _allowed_number_tokens(value: object) -> set[str]:
    tokens: set[str] = set()

    def visit(item: object) -> None:
        if isinstance(item, bool) or item is None:
            return
        if isinstance(item, int):
            tokens.add(str(item))
            return
        if isinstance(item, float):
            tokens.add(str(item))
            tokens.add(f"{item:.2f}")
            tokens.add(f"{item:.6f}")
            tokens.add(f"{item * 100.0:.1f}")
            return
        if isinstance(item, str):
            if re.fullmatch(r"-?\d+(?:\.\d+)?", item):
                tokens.add(item)
            return
        if isinstance(item, dict):
            for key, nested in item.items():
                tokens.update(
                    re.findall(
                        r"(?:^|_)p(\d+)(?:_|$)",
                        str(key),
                        flags=re.IGNORECASE,
                    )
                )
                visit(nested)
            return
        if isinstance(item, (list, tuple)):
            for nested in item:
                visit(nested)

    visit(value)
    return tokens
