from __future__ import annotations

from cy_scout.explain.deterministic import build_deterministic_explanation
from cy_scout.foundry.client import FoundryLocalClient, FoundryUnavailable
from cy_scout.schemas import PredictionResult


def explain_with_foundry_or_fallback(result: PredictionResult) -> str:
    """Use Foundry Local when available; otherwise return deterministic Turkish text."""
    fallback = build_deterministic_explanation(result)
    try:
        client = FoundryLocalClient()
        return client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Türkçe yanıt ver. Aşırı iddia kullanma. Belirsizliği belirt. "
                        "Girdi geçersizse hataları açıkla. Atıf uydurma. "
                        "Tahminlere matematiksel kanıt deme."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "CY-Scout sonucunu kısa ve temkinli açıkla. "
                        f"Yapısal sonuç: {result.model_dump()}"
                    ),
                },
            ],
            temperature=0.2,
        )
    except FoundryUnavailable:
        return fallback
