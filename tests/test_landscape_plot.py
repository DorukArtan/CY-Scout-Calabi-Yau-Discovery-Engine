from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cy_scout import schemas
from cy_scout.landscape import (
    build_catalog_frame,
    load_v4_landscape_bundle,
    search_hodge_pairs,
)
from tests.v4_landscape_factory import write_v4_landscape_bundle


def _build_landscape_figure():
    module = importlib.import_module("cy_scout.app.landscape_plot")
    return module.build_landscape_figure


def _query_point(position=(0.5, 1.0, 1.5)):
    module = importlib.import_module("cy_scout.app.landscape_plot")
    assert hasattr(module, "LandscapeQueryPoint")
    assert hasattr(schemas, "LandscapePosition")
    return module.LandscapeQueryPoint(
        position=schemas.LandscapePosition(*position),
        h11=10,
        h21=20,
        euler=-20,
    )


def _query_neighbors():
    assert hasattr(schemas, "LandscapeNeighbor")
    return tuple(
        schemas.LandscapeNeighbor(
            cicy_id=str(rank),
            h11=rank,
            h21=rank + 10,
            euler=-2 * rank,
            distance=rank / 10,
            position=schemas.LandscapePosition(rank, rank + 1, rank + 2),
        )
        for rank in range(1, 6)
    )


def _familiarity(label: str):
    assert hasattr(schemas, "LandscapeFamiliarity")
    distances = {
        "familiar": 1.0,
        "edge": 8.0,
        "outside": 13.0,
    }
    return schemas.LandscapeFamiliarity(
        label=label,
        nearest_distance=distances[label],
        p90_distance=7.0,
        p99_distance=12.0,
    )


@pytest.fixture
def catalog_frame(tmp_path: Path) -> pd.DataFrame:
    bundle = load_v4_landscape_bundle(write_v4_landscape_bundle(tmp_path / "v4.zip"))
    return build_catalog_frame(bundle)


def test_builds_base_3d_trace_with_all_reference_records(catalog_frame: pd.DataFrame):
    figure = _build_landscape_figure()(catalog_frame)

    assert len(figure.data) == 1
    trace = figure.data[0]
    assert trace.type == "scatter3d"
    assert trace.mode == "markers"
    assert trace.uid == "cicy-catalog-reference"
    assert len(trace.x) == len(catalog_frame)
    assert trace.customdata[0].tolist() == ["1", 1, 5, -8, "2 × 2"]
    assert "CICY ID" in trace.hovertemplate
    assert "h11" in trace.hovertemplate
    assert "h21" in trace.hovertemplate
    assert "Euler" in trace.hovertemplate
    assert "Matris boyutu" in trace.hovertemplate


@pytest.mark.parametrize(
    ("color_by", "column", "colorbar_title"),
    [
        ("h11", "h11", "h11"),
        ("h21", "h21", "h21"),
        ("Euler", "euler", "Euler"),
    ],
)
def test_supports_each_catalog_color_mode(
    catalog_frame: pd.DataFrame,
    color_by: str,
    column: str,
    colorbar_title: str,
):
    figure = _build_landscape_figure()(catalog_frame, color_by=color_by)

    assert list(figure.data[0].marker.color) == catalog_frame[column].tolist()
    assert figure.data[0].marker.colorbar.title.text == colorbar_title


def test_rejects_unknown_color_mode(catalog_frame: pd.DataFrame):
    with pytest.raises(ValueError, match="color_by"):
        _build_landscape_figure()(catalog_frame, color_by="unknown")


def test_adds_ranked_hodge_highlights(catalog_frame: pd.DataFrame):
    search = search_hodge_pairs(catalog_frame, 1, 1)

    figure = _build_landscape_figure()(
        catalog_frame,
        highlighted_pairs=search.pairs[:3],
    )

    assert len(figure.data) == 4
    assert [trace.uid for trace in figure.data[1:]] == [
        "hodge-highlight-1",
        "hodge-highlight-2",
        "hodge-highlight-3",
    ]
    assert [len(trace.x) for trace in figure.data[1:]] == [2, 1, 1]
    assert "1. yakın katalog çifti" in figure.data[1].name
    assert "(h11, h21) = (1, 5)" in figure.data[1].hovertemplate


def test_adds_selected_record_above_highlights(catalog_frame: pd.DataFrame):
    exact = search_hodge_pairs(catalog_frame, 1, 5)

    figure = _build_landscape_figure()(
        catalog_frame,
        highlighted_pairs=exact.pairs,
        selected_cicy_id="2",
    )

    halo, selected = figure.data[-2:]
    assert halo.uid == "selected-cicy-halo"
    assert selected.uid == "selected-cicy-record"
    assert halo.marker.size > selected.marker.size
    assert halo.marker.opacity < selected.marker.opacity
    assert halo.customdata[0][0] == "2"
    assert selected.name == "Seçili CICY 2"
    assert selected.customdata[0][0] == "2"


def test_focuses_camera_on_selected_record_with_a_new_scene_revision(
    catalog_frame: pd.DataFrame,
):
    figure = _build_landscape_figure()(
        catalog_frame,
        selected_cicy_id="2",
        focus_cicy_id="2",
        view_revision=3,
    )

    assert figure.layout.scene.camera is not None
    assert figure.layout.scene.camera.eye.x == pytest.approx(0.78)
    assert figure.layout.scene.camera.eye.y == pytest.approx(0.78)
    assert figure.layout.scene.camera.eye.z == pytest.approx(0.62)
    assert figure.layout.uirevision == "cy-scout-v4-landscape-focus-2-view-3"
    assert figure.layout.transition.duration == 1600
    assert figure.layout.transition.easing == "cubic-in-out"


def test_view_revision_can_reset_the_default_camera(catalog_frame: pd.DataFrame):
    figure = _build_landscape_figure()(catalog_frame, view_revision=4)

    assert figure.layout.scene.camera.to_plotly_json() == {}
    assert figure.layout.uirevision == "cy-scout-v4-landscape-view-4"


def test_figure_keeps_scene_identity_and_scientific_disclaimer(
    catalog_frame: pd.DataFrame,
):
    figure = _build_landscape_figure()(catalog_frame)

    assert figure.layout.uirevision == "cy-scout-v4-landscape"
    assert figure.layout.selectionrevision == "cy-scout-v4-landscape-selection"
    assert figure.layout.scene.xaxis.title.text == "PCA 1"
    assert figure.layout.scene.yaxis.title.text == "PCA 2"
    assert figure.layout.scene.zaxis.title.text == "PCA 3"
    assert "3B PCA projeksiyonu" in figure.layout.title.text
    annotation_text = " ".join(annotation.text for annotation in figure.layout.annotations)
    assert "fiziksel uzay" in annotation_text
    assert "modül uzayı" in annotation_text
    assert figure.layout.scene.dragmode == "orbit"
    assert figure.layout.paper_bgcolor == "#07101A"
    assert figure.layout.plot_bgcolor == "#07101A"
    assert figure.layout.scene.bgcolor == "#06111E"
    assert figure.layout.transition.duration == 240
    assert figure.layout.transition.easing == "cubic-in-out"
    assert figure.layout.hoverlabel.bgcolor == "#0D1925"
    assert figure.layout.font.family.startswith("Inter")


def test_legend_stays_below_title_without_horizontal_trace_collisions(
    catalog_frame: pd.DataFrame,
):
    search = search_hodge_pairs(catalog_frame, 1, 1)

    figure = _build_landscape_figure()(
        catalog_frame,
        highlighted_pairs=search.pairs[:3],
        selected_cicy_id="1",
    )

    assert figure.layout.legend.orientation == "v"
    assert figure.layout.legend.yanchor == "top"
    assert figure.layout.legend.y <= 0.92
    assert figure.layout.legend.bgcolor == "rgba(13, 25, 37, 0.88)"


def test_adds_distinct_user_query_above_complete_catalog(
    catalog_frame: pd.DataFrame,
):
    figure = _build_landscape_figure()(catalog_frame, query_point=_query_point())

    assert len(figure.data[0].x) == len(catalog_frame)
    halo, query = figure.data[-2:]
    assert halo.uid == "user-matrix-halo"
    assert halo.hoverinfo == "skip"
    assert query.uid == "user-matrix-query"
    assert query.name == "User matrix"
    assert query.marker.symbol == "diamond-open"
    assert query.marker.color == "#F06A73"
    assert list(query.x) == [0.5]
    assert list(query.y) == [1.0]
    assert list(query.z) == [1.5]
    assert "User matrix" in query.hovertemplate
    assert "h11: 10" in query.hovertemplate
    assert "h21: 20" in query.hovertemplate
    assert "Euler: -20" in query.hovertemplate
    assert "CICY ID" not in query.hovertemplate


def test_adds_ranked_embedding_neighbors_below_user_query(
    catalog_frame: pd.DataFrame,
):
    neighbors = _query_neighbors()

    figure = _build_landscape_figure()(
        catalog_frame,
        query_point=_query_point(),
        query_neighbors=neighbors,
    )

    neighbor_trace, halo, query = figure.data[-3:]
    assert neighbor_trace.uid == "user-matrix-neighbors"
    assert neighbor_trace.name == "Nearest CICY records"
    assert neighbor_trace.mode == "markers"
    assert neighbor_trace.marker.symbol == "circle-open"
    assert list(neighbor_trace.x) == [1, 2, 3, 4, 5]
    assert neighbor_trace.customdata[0].tolist() == [1, "1", 1, 11, -2, 0.1]
    assert "Embedding distance" in neighbor_trace.hovertemplate
    assert "Rank: %{customdata[0]}" in neighbor_trace.hovertemplate
    assert halo.uid == "user-matrix-halo"
    assert query.uid == "user-matrix-query"


@pytest.mark.parametrize(
    ("label", "expected_color"),
    [
        ("familiar", "#50D6A0"),
        ("edge", "#F5C451"),
        ("outside", "#F06A73"),
    ],
)
def test_colors_user_halo_by_embedding_familiarity(
    catalog_frame: pd.DataFrame,
    label: str,
    expected_color: str,
):
    figure = _build_landscape_figure()(
        catalog_frame,
        query_point=_query_point(),
        query_familiarity=_familiarity(label),
    )

    halo, query = figure.data[-2:]
    assert halo.uid == "user-matrix-halo"
    assert halo.marker.color == expected_color
    assert halo.marker.line.color == expected_color
    assert query.uid == "user-matrix-query"
    assert query.marker.color == "#F06A73"


def test_adds_strong_catalog_match_ring_below_user_query(
    catalog_frame: pd.DataFrame,
):
    catalog_match = schemas.LandscapeNeighbor(
        cicy_id="536",
        h11=14,
        h21=23,
        euler=-18,
        distance=0.000007,
        position=schemas.LandscapePosition(0.4, 0.9, 1.4),
    )

    figure = _build_landscape_figure()(
        catalog_frame,
        query_point=_query_point(),
        query_neighbors=(catalog_match,),
        query_catalog_match=catalog_match,
    )

    neighbors, match_ring, halo, query = figure.data[-4:]
    assert neighbors.uid == "user-matrix-neighbors"
    assert match_ring.uid == "user-matrix-catalog-match"
    assert match_ring.name == "Near-exact embedding match · CICY 536"
    assert match_ring.marker.symbol == "circle-open"
    assert match_ring.marker.size > neighbors.marker.size
    assert match_ring.marker.line.width > neighbors.marker.line.width
    assert list(match_ring.x) == [0.4]
    assert "Embedding distance: %{customdata[4]:.6f}" in match_ring.hovertemplate
    assert "not matrix identity" in match_ring.hovertemplate
    assert halo.uid == "user-matrix-halo"
    assert query.uid == "user-matrix-query"


def test_query_camera_is_bounded_finite_and_uses_smooth_transition(
    catalog_frame: pd.DataFrame,
):
    query_point = _query_point((1e9, -1e9, 1e9))

    figure = _build_landscape_figure()(catalog_frame, query_point=query_point)

    center = figure.layout.scene.camera.center
    values = np.asarray([center.x, center.y, center.z], dtype=float)
    assert np.isfinite(values).all()
    assert (np.abs(values) <= 0.35).all()
    assert figure.layout.scene.camera.eye.x == pytest.approx(1.18)
    assert figure.layout.transition.duration == 600
    assert figure.layout.transition.easing == "cubic-in-out"
    assert "query" in figure.layout.uirevision
