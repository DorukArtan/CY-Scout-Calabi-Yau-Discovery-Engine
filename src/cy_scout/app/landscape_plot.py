from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from cy_scout.landscape.catalog import HodgePairMatch

COLOR_FIELDS = {
    "h11": ("h11", "h11", "Viridis"),
    "h21": ("h21", "h21", "Plasma"),
    "Euler": ("euler", "Euler", "RdBu"),
}
HIGHLIGHT_COLORS = ("#FFD166", "#EF476F", "#06D6A0")
HIGHLIGHT_SYMBOLS = ("diamond", "cross", "square")
SCENE_REVISION = "cy-scout-v4-landscape"
SELECTION_REVISION = "cy-scout-v4-landscape-selection"
UI_FONT = (
    "Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "
    "Segoe UI, sans-serif"
)
PAGE_BACKGROUND = "#07101A"
PLOT_BACKGROUND = "#06111E"
SURFACE_BACKGROUND = "#0D1925"


def build_landscape_figure(
    frame: pd.DataFrame,
    *,
    color_by: str = "h21",
    highlighted_pairs: Sequence[HodgePairMatch] = (),
    selected_cicy_id: str | None = None,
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
        uirevision=SCENE_REVISION,
        selectionrevision=SELECTION_REVISION,
        hovermode="closest",
        hoverlabel={
            "bgcolor": SURFACE_BACKGROUND,
            "bordercolor": "rgba(72, 200, 232, 0.46)",
            "font": {"family": UI_FONT, "color": "#E7EEF5", "size": 12},
            "namelength": -1,
        },
        transition={"duration": 240, "easing": "cubic-in-out"},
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
        scene={
            "dragmode": "orbit",
            "aspectmode": "data",
            "xaxis": _axis_layout("PCA 1"),
            "yaxis": _axis_layout("PCA 2"),
            "zaxis": _axis_layout("PCA 3"),
            "bgcolor": PLOT_BACKGROUND,
        },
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
