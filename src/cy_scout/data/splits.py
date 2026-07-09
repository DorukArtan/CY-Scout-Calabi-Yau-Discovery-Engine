from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def make_train_test_split(
    records_df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return deterministic train/test splits for notebooks."""
    train_df, test_df = train_test_split(
        records_df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
