from __future__ import annotations

import math

from cy_scout.schemas import HodgeDistributionItem


def probability_entropy(items: list[HodgeDistributionItem]) -> float:
    """Compute Shannon entropy for a probability distribution."""
    entropy = 0.0
    for item in items:
        if item.probability > 0:
            entropy -= item.probability * math.log2(item.probability)
    return entropy


def confidence_level(confidence: float) -> str:
    if confidence >= 0.80:
        return "high"
    if confidence >= 0.50:
        return "medium"
    return "low"
