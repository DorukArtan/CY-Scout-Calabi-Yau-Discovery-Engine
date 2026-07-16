from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import pandas as pd

from cy_scout.landscape.v4_bundle import V4LandscapeBundle

CATALOG_COLUMNS = (
    "cicy_id",
    "group_id",
    "matrix_shape",
    "h11",
    "h21",
    "euler",
    "x",
    "y",
    "z",
)


@dataclass(frozen=True)
class HodgePairMatch:
    h11: int
    h21: int
    distance: int
    record_count: int
    record_ids: tuple[str, ...]


@dataclass(frozen=True)
class HodgeSearchResult:
    query_h11: int
    query_h21: int
    exact: bool
    pairs: tuple[HodgePairMatch, ...]
    highlighted_record_ids: tuple[str, ...]


def build_catalog_frame(bundle: V4LandscapeBundle) -> pd.DataFrame:
    """Combine validated V4 reference metadata and aligned PCA coordinates."""
    rows = []
    for record, coordinate in zip(
        bundle.reference_records,
        bundle.reference_coordinates_3d,
        strict=True,
    ):
        rows.append(
            {
                "cicy_id": str(record["cicy_id"]),
                "group_id": int(record["group_id"]),
                "matrix_shape": tuple(int(value) for value in record["matrix_shape"]),
                "h11": int(record["h11"]),
                "h21": int(record["h21"]),
                "euler": int(record["euler"]),
                "x": float(coordinate[0]),
                "y": float(coordinate[1]),
                "z": float(coordinate[2]),
            }
        )
    return pd.DataFrame(rows, columns=CATALOG_COLUMNS)


def search_hodge_pairs(
    frame: pd.DataFrame,
    h11: int,
    h21: int,
    *,
    result_limit: int = 5,
    highlight_pair_limit: int = 3,
) -> HodgeSearchResult:
    """Find an exact Hodge pair or deterministic nearest distinct catalog pairs."""
    query_h11 = _nonnegative_integer(h11)
    query_h21 = _nonnegative_integer(h21)
    result_limit = _positive_limit("result_limit", result_limit)
    highlight_pair_limit = _positive_limit(
        "highlight_pair_limit", highlight_pair_limit
    )
    if frame.empty:
        raise ValueError("catalog must not be empty")

    exact_rows = frame.loc[(frame["h11"] == query_h11) & (frame["h21"] == query_h21)]
    if not exact_rows.empty:
        record_ids = tuple(exact_rows["cicy_id"].astype(str))
        pair = HodgePairMatch(
            h11=query_h11,
            h21=query_h21,
            distance=0,
            record_count=len(record_ids),
            record_ids=record_ids,
        )
        return HodgeSearchResult(
            query_h11=query_h11,
            query_h21=query_h21,
            exact=True,
            pairs=(pair,),
            highlighted_record_ids=record_ids,
        )

    candidates = []
    grouped = frame.groupby(["h11", "h21"], sort=False)
    for (candidate_h11, candidate_h21), rows in grouped:
        candidate_h11 = int(candidate_h11)
        candidate_h21 = int(candidate_h21)
        record_ids = tuple(rows["cicy_id"].astype(str))
        candidates.append(
            HodgePairMatch(
                h11=candidate_h11,
                h21=candidate_h21,
                distance=abs(candidate_h11 - query_h11)
                + abs(candidate_h21 - query_h21),
                record_count=len(record_ids),
                record_ids=record_ids,
            )
        )

    candidates.sort(key=lambda pair: (pair.distance, pair.h11, pair.h21))
    pairs = tuple(candidates[:result_limit])
    highlighted_record_ids = tuple(
        record_id
        for pair in pairs[:highlight_pair_limit]
        for record_id in pair.record_ids
    )
    return HodgeSearchResult(
        query_h11=query_h11,
        query_h21=query_h21,
        exact=False,
        pairs=pairs,
        highlighted_record_ids=highlighted_record_ids,
    )


def find_catalog_record(
    frame: pd.DataFrame, cicy_id: str
) -> Mapping[str, Any] | None:
    """Return one catalog row by CICY ID without changing the source frame."""
    matches = frame.loc[frame["cicy_id"].astype(str) == str(cicy_id)]
    if matches.empty:
        return None
    return matches.iloc[0].to_dict()


def _nonnegative_integer(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Hodge values must be a nonnegative integer")
    return int(value)


def _positive_limit(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)
