from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from cy_scout.features.tabular import TabularFeatureExtractor
from cy_scout.schemas import NearestExample


class NearestCICYIndex:
    """Nearest-neighbor index over tabular CICY matrix features."""

    def __init__(self) -> None:
        self.neighbors: NearestNeighbors | None = None
        self.records_: pd.DataFrame | None = None
        self.feature_extractor: TabularFeatureExtractor | None = None

    def fit(
        self,
        records_df: pd.DataFrame,
        feature_extractor: TabularFeatureExtractor,
    ) -> "NearestCICYIndex":
        self.feature_extractor = feature_extractor
        features = feature_extractor.transform(records_df["matrix"].tolist())
        metric = "cosine" if len(records_df) > 1 else "euclidean"
        self.neighbors = NearestNeighbors(metric=metric)
        self.neighbors.fit(features)
        self.records_ = records_df.reset_index(drop=True).copy()
        return self

    def query(self, matrix: list[list[int]], k: int = 3) -> list[NearestExample]:
        if self.neighbors is None or self.records_ is None or self.feature_extractor is None:
            raise ValueError("NearestCICYIndex must be fitted before query.")
        features = self.feature_extractor.transform([matrix])
        count = min(max(1, k), len(self.records_))
        distances, indexes = self.neighbors.kneighbors(features, n_neighbors=count)
        examples: list[NearestExample] = []
        for distance, index in zip(distances[0], indexes[0], strict=True):
            record = self.records_.iloc[int(index)]
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            examples.append(
                NearestExample(
                    cicy_id=str(record["cicy_id"]),
                    similarity=similarity,
                    h11=int(record["h11"]) if pd.notna(record["h11"]) else None,
                    h21=int(record["h21"]) if pd.notna(record["h21"]) else None,
                )
            )
        return examples

    def save(self, path: str | Path) -> Path:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, output_path)
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "NearestCICYIndex":
        loaded: Any = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError("Loaded artifact is not a NearestCICYIndex.")
        return loaded
