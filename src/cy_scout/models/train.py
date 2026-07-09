from __future__ import annotations

from pathlib import Path

import pandas as pd

from cy_scout.data.loader import load_fixture_dataset
from cy_scout.models.baseline import BaselineHodgeModel
from cy_scout.similarity.nearest import NearestCICYIndex


def train_baseline_from_dataframe(
    records_df: pd.DataFrame,
    output_path: str | Path,
    index_path: str | Path,
) -> tuple[Path, Path]:
    """Train baseline model and nearest index for Colab workflows."""
    model_path = Path(output_path)
    nearest_path = Path(index_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    nearest_path.parent.mkdir(parents=True, exist_ok=True)

    model = BaselineHodgeModel().fit(records_df)
    model.save(model_path)

    index = NearestCICYIndex().fit(records_df, model.feature_extractor)
    index.save(nearest_path)
    return model_path, nearest_path


def train_baseline_from_fixture(
    output_path: str | Path = "artifacts/models/baseline.joblib",
    index_path: str | Path = "artifacts/indexes/nearest.joblib",
) -> tuple[Path, Path]:
    """Train from synthetic fixture data when explicitly called by a developer or notebook."""
    return train_baseline_from_dataframe(load_fixture_dataset(), output_path, index_path)
