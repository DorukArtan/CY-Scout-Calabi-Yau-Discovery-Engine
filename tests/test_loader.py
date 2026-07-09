from pathlib import Path

import pandas as pd
import pytest

from cy_scout.data.loader import load_cicy_csv, load_fixture_dataset


def test_fixture_data_loads():
    df = load_fixture_dataset()

    assert len(df) >= 12
    assert "matrix" in df.columns
    assert isinstance(df.iloc[0]["matrix"], list)


def test_matrix_json_is_parsed_into_matrix_column():
    df = load_fixture_dataset()

    assert df.loc[df["cicy_id"] == "toy_001", "matrix"].iloc[0] == [[3, 0, 1], [0, 3, 1]]


def test_euler_consistency_is_checked(tmp_path: Path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame(
        [
            {
                "cicy_id": "bad",
                "matrix_json": "[[3,0,1],[0,3,1]]",
                "h11": 2,
                "h21": 83,
                "euler": 0,
                "representation_type": "canonical",
                "paired_cicy_id": "",
                "is_favorable": True,
                "is_product": False,
            }
        ]
    ).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Euler"):
        load_cicy_csv(bad_csv)
