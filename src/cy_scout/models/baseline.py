from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from cy_scout.features.tabular import TabularFeatureExtractor
from cy_scout.schemas import HodgeDistributionItem, HodgePrediction


class BaselineHodgeModel:
    """Baseline tabular model for toy Hodge number prediction."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.feature_extractor = TabularFeatureExtractor()
        self.h11_classifier: ExtraTreesClassifier | None = None
        self.h21_classifier: ExtraTreesClassifier | None = None
        self.h11_single_class_: int | None = None
        self.h21_single_class_: int | None = None

    def fit(self, records_df: pd.DataFrame) -> "BaselineHodgeModel":
        matrices = records_df["matrix"].tolist()
        features = self.feature_extractor.fit_transform(matrices)
        self.h11_single_class_, self.h11_classifier = self._fit_target(features, records_df["h11"])
        self.h21_single_class_, self.h21_classifier = self._fit_target(features, records_df["h21"])
        return self

    def predict_matrix(
        self,
        matrix: list[list[int]],
        top_k: int = 3,
    ) -> tuple[HodgePrediction, HodgePrediction]:
        features = self.feature_extractor.transform([matrix])
        return (
            self._predict_target(features, self.h11_single_class_, self.h11_classifier, top_k),
            self._predict_target(features, self.h21_single_class_, self.h21_classifier, top_k),
        )

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, output_path)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "BaselineHodgeModel":
        loaded: Any = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError("Loaded artifact is not a BaselineHodgeModel.")
        return loaded

    def _fit_target(
        self,
        features,
        target: pd.Series,
    ) -> tuple[int | None, ExtraTreesClassifier | None]:
        unique_values = sorted(int(value) for value in target.unique())
        if len(unique_values) == 1:
            return unique_values[0], None
        classifier = ExtraTreesClassifier(n_estimators=100, random_state=self.random_state)
        classifier.fit(features, target.astype(int))
        return None, classifier

    def _predict_target(
        self,
        features,
        single_class: int | None,
        classifier: ExtraTreesClassifier | None,
        top_k: int,
    ) -> HodgePrediction:
        if single_class is not None:
            items = [HodgeDistributionItem(value=single_class, probability=1.0)]
            return HodgePrediction(prediction=single_class, confidence=1.0, top_k=items)
        if classifier is None:
            raise ValueError("Model target is not fitted.")
        probabilities = classifier.predict_proba(features)[0]
        classes = [int(value) for value in classifier.classes_]
        items = [
            HodgeDistributionItem(value=value, probability=float(probability))
            for value, probability in zip(classes, probabilities, strict=True)
        ]
        items.sort(key=lambda item: item.probability, reverse=True)
        selected = items[: max(1, top_k)]
        return HodgePrediction(
            prediction=selected[0].value,
            confidence=selected[0].probability,
            top_k=selected,
        )
