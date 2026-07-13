from __future__ import annotations

from pathlib import Path

import pandas as pd

from cy_scout.domain.matrix_io import parse_matrix_text

REQUIRED_COLUMNS = {
    "cicy_id",
    "matrix_json",
    "h11",
    "h21",
    "euler",
    "representation_type",
    "paired_cicy_id",
    "is_favorable",
    "is_product",
}


def load_cicy_csv(path: str | Path) -> pd.DataFrame:
    """Load CICY-style records from CSV and parse the matrix JSON column."""
    csv_path = Path(path)
    records_df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS.difference(records_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    records_df = records_df.copy()
    records_df["matrix"] = records_df["matrix_json"].apply(parse_matrix_text)

    expected_euler = 2 * (records_df["h11"].astype(int) - records_df["h21"].astype(int))
    inconsistent = records_df["euler"].astype(int) != expected_euler
    if inconsistent.any():
        bad_ids = records_df.loc[inconsistent, "cicy_id"].astype(str).tolist()
        raise ValueError(f"Euler consistency check failed for records: {bad_ids}")

    return records_df


def load_fixture_dataset() -> pd.DataFrame:
    """Load the synthetic fixture used only by tests and explicit demos."""
    fixture_path = (
        Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "sample_cicy.csv"
    )
    return load_cicy_csv(fixture_path)
