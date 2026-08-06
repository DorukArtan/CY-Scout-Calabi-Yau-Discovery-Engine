from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cy_scout.landscape.catalog import HodgePairMatch
from cy_scout.schemas import (
    LandscapeFamiliarity,
    LandscapeNeighbor,
    LandscapePosition,
)

COLOR_FIELDS = {
    "h11": ("h11", "h11", "Viridis"),
    "h21": ("h21", "h21", "Plasma"),
    "Euler": ("euler", "Euler", "RdBu"),
}
HIGHLIGHT_COLORS = ("#FFD166", "#EF476F", "#06D6A0")
HIGHLIGHT_SYMBOLS = ("diamond", "cross", "square")
SCENE_REVISION = "cy-scout-v4-landscape"
SELECTION_REVISION = "cy-scout-v4-landscape-selection"
FOCUS_TRANSITION_DURATION_MS = 1600
FOCUS_CAMERA_EYE = {"x": 0.78, "y": 0.78, "z": 0.62}
UI_FONT = (
    "Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "
    "Segoe UI, sans-serif"
)
PAGE_BACKGROUND = "#07101A"
PLOT_BACKGROUND = "#06111E"
SURFACE_BACKGROUND = "#0D1925"
QUERY_HALO_COLORS = {
    "familiar": "#50D6A0",
    "edge": "#F5C451",
    "outside": "#F06A73",
}


@dataclass(frozen=True)
class LandscapeQueryPoint:
    position: LandscapePosition
    h11: int
    h21: int
    euler: int


def build_landscape_figure(
    frame: pd.DataFrame,
    *,
    color_by: str = "h21",
    highlighted_pairs: Sequence[HodgePairMatch] = (),
    selected_cicy_id: str | None = None,
    focus_cicy_id: str | None = None,
    view_revision: int = 0,
    query_point: LandscapeQueryPoint | None = None,
    query_neighbors: Sequence[LandscapeNeighbor] = (),
    query_familiarity: LandscapeFamiliarity | None = None,
    query_catalog_match: LandscapeNeighbor | None = None,
) -> go.Figure:
    """Build one persistent Plotly scene for known CICY catalog records."""
    if color_by not in COLOR_FIELDS:
        raise ValueError(
            f"color_by must be one of {tuple(COLOR_FIELDS)}; got {color_by!r}"
        )

    color_column, color_label, colorscale = COLOR_FIELDS[color_by]
    base_marker = {
        "size": 3.2,
        "opacity": 0.66,
        "color": frame[color_column].to_numpy(),
        "colorscale": colorscale,
        "showscale": True,
        "colorbar": {
            "title": {"text": color_label, "font": {"color": "#E7EEF5", "size": 11}},
            "thickness": 10,
            "len": 0.58,
            "outlinewidth": 0,
            "tickfont": {"color": "#91A3B5", "size": 10},
            "xpad": 6,
        },
    }
    if color_by == "Euler":
        base_marker["cmid"] = 0

    figure = go.Figure(
        data=[
            go.Scatter3d(
                x=frame["x"],
                y=frame["y"],
                z=frame["z"],
                mode="markers",
                name="Bilinen CICY kataloğu",
                uid="cicy-catalog-reference",
                marker=base_marker,
                customdata=_custom_data(frame),
                hovertemplate=_hover_template(),
            )
        ]
    )

    for rank, pair in enumerate(highlighted_pairs, start=1):
        highlighted = frame.loc[frame["cicy_id"].isin(pair.record_ids)]
        if highlighted.empty:
            continue
        color_index = min(rank - 1, len(HIGHLIGHT_COLORS) - 1)
        if pair.distance == 0:
            name = f"Tam eşleşme · ({pair.h11}, {pair.h21})"
        else:
            name = f"{rank}. yakın katalog çifti · ({pair.h11}, {pair.h21})"
        figure.add_trace(
            go.Scatter3d(
                x=highlighted["x"],
                y=highlighted["y"],
                z=highlighted["z"],
                mode="markers",
                name=name,
                uid=f"hodge-highlight-{rank}",
                marker={
                    "size": 8,
                    "color": HIGHLIGHT_COLORS[color_index],
                    "symbol": HIGHLIGHT_SYMBOLS[color_index],
                    "opacity": 1,
                    "line": {"color": "#FFFFFF", "width": 1},
                },
                customdata=_custom_data(highlighted),
                hovertemplate=(
                    f"<b>(h11, h21) = ({pair.h11}, {pair.h21})</b><br>"
                    + _hover_template()
                ),
            )
        )

    if selected_cicy_id is not None:
        selected = frame.loc[frame["cicy_id"].astype(str) == str(selected_cicy_id)]
        if not selected.empty:
            figure.add_trace(
                go.Scatter3d(
                    x=selected["x"],
                    y=selected["y"],
                    z=selected["z"],
                    mode="markers",
                    name="Seçili kayıt vurgusu",
                    uid="selected-cicy-halo",
                    showlegend=False,
                    marker={
                        "size": 22,
                        "color": "#48C8E8",
                        "symbol": "circle",
                        "opacity": 0.22,
                        "line": {"color": "#48C8E8", "width": 1},
                    },
                    customdata=_custom_data(selected),
                    hoverinfo="skip",
                )
            )
            figure.add_trace(
                go.Scatter3d(
                    x=selected["x"],
                    y=selected["y"],
                    z=selected["z"],
                    mode="markers",
                    name=f"Seçili CICY {selected_cicy_id}",
                    uid="selected-cicy-record",
                    marker={
                        "size": 11,
                        "color": "#E7EEF5",
                        "symbol": "diamond",
                        "opacity": 1,
                        "line": {"color": "#48C8E8", "width": 3},
                    },
                    customdata=_custom_data(selected),
                    hovertemplate="<b>Seçili kayıt</b><br>" + _hover_template(),
                )
            )

    if query_neighbors:
        neighbor_custom_data = np.empty((len(query_neighbors), 6), dtype=object)
        for rank, neighbor in enumerate(query_neighbors, start=1):
            neighbor_custom_data[rank - 1] = [
                rank,
                neighbor.cicy_id,
                neighbor.h11,
                neighbor.h21,
                neighbor.euler,
                neighbor.distance,
            ]
        figure.add_trace(
            go.Scatter3d(
                x=[neighbor.position.x for neighbor in query_neighbors],
                y=[neighbor.position.y for neighbor in query_neighbors],
                z=[neighbor.position.z for neighbor in query_neighbors],
                mode="markers",
                name="Nearest CICY records",
                uid="user-matrix-neighbors",
                marker={
                    "size": 10,
                    "color": "#48C8E8",
                    "symbol": "circle-open",
                    "opacity": 1,
                    "line": {"color": "#E7EEF5", "width": 2},
                },
                customdata=neighbor_custom_data,
                hovertemplate=(
                    "<b>Nearest reference</b><br>"
                    "Rank: %{customdata[0]}<br>"
                    "CICY ID: %{customdata[1]}<br>"
                    "h11: %{customdata[2]}<br>"
                    "h21: %{customdata[3]}<br>"
                    "Euler: %{customdata[4]}<br>"
                    "Embedding distance: %{customdata[5]:.6f}"
                    "<extra></extra>"
                ),
            )
        )

    if query_catalog_match is not None:
        match = query_catalog_match
        figure.add_trace(
            go.Scatter3d(
                x=[match.position.x],
                y=[match.position.y],
                z=[match.position.z],
                mode="markers",
                name=f"Near-exact embedding match · CICY {match.cicy_id}",
                uid="user-matrix-catalog-match",
                marker={
                    "size": 18,
                    "color": "#50D6A0",
                    "symbol": "circle-open",
                    "opacity": 1,
                    "line": {"color": "#50D6A0", "width": 4},
                },
                customdata=[
                    [
                        match.cicy_id,
                        match.h11,
                        match.h21,
                        match.euler,
                        match.distance,
                    ]
                ],
                hovertemplate=(
                    "<b>Near-exact catalog embedding match</b><br>"
                    "CICY ID: %{customdata[0]}<br>"
                    "h11: %{customdata[1]}<br>"
                    "h21: %{customdata[2]}<br>"
                    "Euler: %{customdata[3]}<br>"
                    "Embedding distance: %{customdata[4]:.6f}<br>"
                    "Embedding-level match; not matrix identity or proof."
                    "<extra></extra>"
                ),
            )
        )

    if query_point is not None:
        coordinate = query_point.position
        halo_color = "#F06A73"
        if query_familiarity is not None:
            halo_color = QUERY_HALO_COLORS.get(
                query_familiarity.label,
                halo_color,
            )
        figure.add_trace(
            go.Scatter3d(
                x=[coordinate.x],
                y=[coordinate.y],
                z=[coordinate.z],
                mode="markers",
                name="User matrix halo",
                uid="user-matrix-halo",
                showlegend=False,
                marker={
                    "size": 26,
                    "color": halo_color,
                    "symbol": "circle",
                    "opacity": 0.20,
                    "line": {"color": halo_color, "width": 1},
                },
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter3d(
                x=[coordinate.x],
                y=[coordinate.y],
                z=[coordinate.z],
                mode="markers",
                name="User matrix",
                uid="user-matrix-query",
                marker={
                    "size": 13,
                    "color": "#F06A73",
                    "symbol": "diamond-open",
                    "opacity": 1,
                    "line": {"color": "#E7EEF5", "width": 2},
                },
                hovertemplate=(
                    "<b>User matrix</b><br>"
                    f"h11: {query_point.h11}<br>"
                    f"h21: {query_point.h21}<br>"
                    f"Euler: {query_point.euler}"
                    "<extra></extra>"
                ),
            )
        )

    camera = None
    scene_revision = (
        SCENE_REVISION
        if view_revision == 0
        else f"{SCENE_REVISION}-view-{view_revision}"
    )
    transition_duration = 240
    if query_point is not None:
        camera = _query_camera(frame, query_point.position)
        scene_revision = (
            f"{SCENE_REVISION}-query-"
            f"{query_point.position.x:.6g}-"
            f"{query_point.position.y:.6g}-"
            f"{query_point.position.z:.6g}"
        )
        transition_duration = 600
    elif focus_cicy_id is not None:
        focused = frame.loc[frame["cicy_id"].astype(str) == str(focus_cicy_id)]
        if not focused.empty:
            row = focused.iloc[0]
            focus_position = LandscapePosition(
                float(row["x"]),
                float(row["y"]),
                float(row["z"]),
            )
            camera = _focus_camera(frame, focus_position)
            scene_revision = (
                f"{SCENE_REVISION}-focus-{focus_cicy_id}-view-{view_revision}"
            )
            transition_duration = FOCUS_TRANSITION_DURATION_MS

    scene = {
        "dragmode": "orbit",
        "aspectmode": "data",
        "xaxis": _axis_layout("PCA 1"),
        "yaxis": _axis_layout("PCA 2"),
        "zaxis": _axis_layout("PCA 3"),
        "bgcolor": PLOT_BACKGROUND,
    }
    if camera is not None:
        scene["camera"] = camera

    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor=PAGE_BACKGROUND,
        plot_bgcolor=PAGE_BACKGROUND,
        font={"family": UI_FONT, "color": "#E7EEF5", "size": 12},
        title={
            "text": "CICY Feature Landscape — 3B PCA projeksiyonu",
            "x": 0.02,
            "xanchor": "left",
            "y": 0.98,
            "yanchor": "top",
        },
        uirevision=scene_revision,
        selectionrevision=SELECTION_REVISION,
        hovermode="closest",
        hoverlabel={
            "bgcolor": SURFACE_BACKGROUND,
            "bordercolor": "rgba(72, 200, 232, 0.46)",
            "font": {"family": UI_FONT, "color": "#E7EEF5", "size": 12},
            "namelength": -1,
        },
        transition={"duration": transition_duration, "easing": "cubic-in-out"},
        margin={"l": 0, "r": 0, "t": 64, "b": 50},
        legend={
            "orientation": "v",
            "yanchor": "top",
            "y": 0.91,
            "xanchor": "left",
            "x": 0.01,
            "bgcolor": "rgba(13, 25, 37, 0.88)",
            "bordercolor": "rgba(145, 163, 181, 0.20)",
            "borderwidth": 1,
            "font": {"color": "#91A3B5", "size": 10},
        },
        scene=scene,
        annotations=[
            {
                "text": (
                    "Bilinen katalog embeddinglerinin PCA projeksiyonudur; "
                    "fiziksel uzay veya modül uzayı değildir."
                ),
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": -0.08,
                "showarrow": False,
                "xanchor": "left",
                "font": {"size": 11, "color": "#AAB6C5"},
            }
        ],
    )
    return figure


def _query_camera(
    frame: pd.DataFrame,
    position: LandscapePosition,
) -> dict[str, dict[str, float]]:
    coordinates = frame[["x", "y", "z"]].to_numpy(dtype=float)
    minimum = coordinates.min(axis=0)
    maximum = coordinates.max(axis=0)
    midpoint = (minimum + maximum) / 2.0
    span = maximum - minimum
    safe_span = np.where(span > 0.0, span, 1.0)
    query = np.asarray([position.x, position.y, position.z], dtype=float)
    normalized = np.clip((query - midpoint) / safe_span, -0.35, 0.35)
    return {
        "center": {
            "x": float(normalized[0]),
            "y": float(normalized[1]),
            "z": float(normalized[2]),
        },
        "eye": {"x": 1.18, "y": 1.18, "z": 0.92},
    }


def _focus_camera(
    frame: pd.DataFrame,
    position: LandscapePosition,
) -> dict[str, dict[str, float]]:
    """Move smoothly toward a selected catalog record without over-zooming."""
    camera = _query_camera(frame, position)
    camera["eye"] = dict(FOCUS_CAMERA_EYE)
    return camera


def _axis_layout(title: str) -> dict[str, object]:
    return {
        "title": {"text": title, "font": {"color": "#91A3B5", "size": 11}},
        "showspikes": False,
        "showbackground": True,
        "backgroundcolor": PLOT_BACKGROUND,
        "gridcolor": "rgba(145, 163, 181, 0.14)",
        "linecolor": "rgba(145, 163, 181, 0.25)",
        "zerolinecolor": "rgba(72, 200, 232, 0.20)",
        "tickfont": {"color": "#6F8497", "size": 9},
    }


def _custom_data(frame: pd.DataFrame) -> np.ndarray:
    values = np.empty((len(frame), 5), dtype=object)
    values[:, 0] = frame["cicy_id"].astype(str)
    values[:, 1] = frame["h11"].astype(int)
    values[:, 2] = frame["h21"].astype(int)
    values[:, 3] = frame["euler"].astype(int)
    values[:, 4] = [f"{shape[0]} × {shape[1]}" for shape in frame["matrix_shape"]]
    return values


def _hover_template() -> str:
    return (
        "CICY ID: %{customdata[0]}<br>"
        "h11: %{customdata[1]}<br>"
        "h21: %{customdata[2]}<br>"
        "Euler: %{customdata[3]}<br>"
        "Matris boyutu: %{customdata[4]}"
        "<extra></extra>"
    )
