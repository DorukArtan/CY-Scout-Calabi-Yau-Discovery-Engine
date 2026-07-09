from __future__ import annotations

from typing import Protocol

from cy_scout.schemas import HodgePrediction


class MatrixPredictor(Protocol):
    def predict_matrix(
        self,
        matrix: list[list[int]],
        top_k: int = 3,
    ) -> tuple[HodgePrediction, HodgePrediction]:
        """Predict h11 and h21 distributions for one matrix."""
