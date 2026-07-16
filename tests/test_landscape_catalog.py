from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cy_scout.landscape.v4_bundle import load_v4_landscape_bundle
from tests.v4_landscape_factory import write_v4_landscape_bundle


def _catalog_api():
    module = importlib.import_module("cy_scout.landscape.catalog")
    return (
        module.build_catalog_frame,
        module.find_catalog_record,
        module.search_hodge_pairs,
    )


@pytest.fixture
def catalog_frame(tmp_path: Path) -> pd.DataFrame:
    build_catalog_frame, _, _ = _catalog_api()
    bundle = load_v4_landscape_bundle(write_v4_landscape_bundle(tmp_path / "v4.zip"))
    return build_catalog_frame(bundle)


def test_build_catalog_frame_preserves_reference_order_and_coordinates(tmp_path: Path):
    build_catalog_frame, _, _ = _catalog_api()
    bundle = load_v4_landscape_bundle(write_v4_landscape_bundle(tmp_path / "v4.zip"))

    frame = build_catalog_frame(bundle)

    assert frame.columns.tolist() == [
        "cicy_id",
        "group_id",
        "matrix_shape",
        "h11",
        "h21",
        "euler",
        "x",
        "y",
        "z",
    ]
    assert frame["cicy_id"].tolist() == ["1", "2", "3", "4", "5", "6"]
    assert frame["matrix_shape"].tolist()[0] == (2, 2)
    np.testing.assert_array_equal(
        frame[["x", "y", "z"]].to_numpy(), bundle.reference_coordinates_3d
    )


def test_exact_hodge_pair_returns_and_highlights_every_matching_record(
    catalog_frame: pd.DataFrame,
):
    _, _, search_hodge_pairs = _catalog_api()

    result = search_hodge_pairs(catalog_frame, 1, 5)

    assert result.exact is True
    assert result.query_h11 == 1
    assert result.query_h21 == 5
    assert len(result.pairs) == 1
    assert result.pairs[0].distance == 0
    assert result.pairs[0].record_count == 2
    assert result.pairs[0].record_ids == ("1", "2")
    assert result.highlighted_record_ids == ("1", "2")


def test_missing_hodge_pair_uses_deterministic_distinct_pair_ranking(
    catalog_frame: pd.DataFrame,
):
    _, _, search_hodge_pairs = _catalog_api()

    result = search_hodge_pairs(catalog_frame, 1, 1)

    assert result.exact is False
    assert [(pair.h11, pair.h21, pair.distance) for pair in result.pairs] == [
        (1, 5, 4),
        (2, 4, 4),
        (3, 3, 4),
        (4, 2, 4),
        (5, 1, 4),
    ]
    assert result.pairs[0].record_ids == ("1", "2")
    assert result.highlighted_record_ids == ("1", "2", "3", "4")


def test_search_limits_results_and_highlighted_pairs(catalog_frame: pd.DataFrame):
    _, _, search_hodge_pairs = _catalog_api()

    result = search_hodge_pairs(
        catalog_frame,
        99,
        99,
        result_limit=4,
        highlight_pair_limit=2,
    )

    assert len(result.pairs) == 4
    highlighted_pairs = {
        (int(row.h11), int(row.h21))
        for row in catalog_frame.itertuples(index=False)
        if row.cicy_id in result.highlighted_record_ids
    }
    assert highlighted_pairs == {
        (result.pairs[0].h11, result.pairs[0].h21),
        (result.pairs[1].h11, result.pairs[1].h21),
    }


@pytest.mark.parametrize(
    ("h11", "h21", "message"),
    [
        (-1, 1, "nonnegative integer"),
        (1, -1, "nonnegative integer"),
        (True, 1, "nonnegative integer"),
        (1, False, "nonnegative integer"),
    ],
)
def test_search_rejects_invalid_hodge_values(
    catalog_frame: pd.DataFrame, h11: object, h21: object, message: str
):
    _, _, search_hodge_pairs = _catalog_api()

    with pytest.raises(ValueError, match=message):
        search_hodge_pairs(catalog_frame, h11, h21)


def test_search_rejects_empty_catalog_and_nonpositive_limits(catalog_frame: pd.DataFrame):
    _, _, search_hodge_pairs = _catalog_api()

    with pytest.raises(ValueError, match="catalog must not be empty"):
        search_hodge_pairs(catalog_frame.iloc[0:0], 1, 1)
    with pytest.raises(ValueError, match="result_limit"):
        search_hodge_pairs(catalog_frame, 1, 1, result_limit=0)
    with pytest.raises(ValueError, match="highlight_pair_limit"):
        search_hodge_pairs(catalog_frame, 1, 1, highlight_pair_limit=0)


def test_find_catalog_record_returns_mapping_or_none(catalog_frame: pd.DataFrame):
    _, find_catalog_record, _ = _catalog_api()

    record = find_catalog_record(catalog_frame, "3")

    assert record is not None
    assert record["h11"] == 2
    assert record["h21"] == 4
    assert record["matrix_shape"] == (2, 3)
    assert find_catalog_record(catalog_frame, "missing") is None
