from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from cy_scout.app.landscape_plot import build_landscape_figure
from cy_scout.app.ui import inject_global_styles, metric_row_html, result_header_html
from cy_scout.config import DEFAULT_V4_LANDSCAPE_PATH
from cy_scout.landscape import (
    HodgeSearchResult,
    V4LandscapeCompatibilityError,
    build_catalog_frame,
    find_catalog_record,
    load_v4_landscape_bundle,
    search_hodge_pairs,
)

LANDSCAPE_COLOR_LABELS = {
    "h21": "Hodge değeri · h21",
    "h11": "Hodge değeri · h11",
    "Euler": "Euler karakteristiği",
}


@dataclass(frozen=True)
class LandscapePageData:
    frame: pd.DataFrame
    pca_explained_variance_ratio: tuple[float, float, float]


@st.cache_resource(show_spinner="CICY kataloğu hazırlanıyor…")
def _load_catalog_cached(path: str, mtime_ns: int, size: int) -> LandscapePageData:
    del mtime_ns, size
    bundle = load_v4_landscape_bundle(path)
    return LandscapePageData(
        frame=build_catalog_frame(bundle),
        pca_explained_variance_ratio=tuple(
            float(value) for value in bundle.pca_explained_variance_ratio
        ),
    )


def selected_cicy_id_from_event(event: Any) -> str | None:
    """Extract a CICY ID from Streamlit's Plotly selection state."""
    if not isinstance(event, Mapping):
        return None
    selection = event.get("selection")
    if not isinstance(selection, Mapping):
        return None
    points = selection.get("points")
    if not isinstance(points, list) or not points:
        return None
    point = points[0]
    if not isinstance(point, Mapping):
        return None
    custom_data = point.get("customdata")
    try:
        cicy_id = custom_data[0]
    except (IndexError, KeyError, TypeError):
        return None
    if cicy_id is None or not str(cicy_id).strip():
        return None
    return str(cicy_id)


def hodge_result_rows(result: HodgeSearchResult) -> list[dict[str, Any]]:
    """Convert a Hodge result to the stable Turkish display table."""
    return [
        {
            "Sıra": rank,
            "h11": pair.h11,
            "h21": pair.h21,
            "Δh11": pair.h11 - result.query_h11,
            "Δh21": pair.h21 - result.query_h21,
            "Manhattan uzaklığı": pair.distance,
            "Kayıt sayısı": pair.record_count,
            "CICY ID'leri": ", ".join(pair.record_ids),
        }
        for rank, pair in enumerate(result.pairs, start=1)
    ]


def hodge_record_rows(result: HodgeSearchResult) -> list[dict[str, Any]]:
    """Expand Hodge pair matches into directly selectable catalog records."""
    return [
        {
            "Sıra": rank,
            "CICY ID": cicy_id,
            "h11": pair.h11,
            "h21": pair.h21,
            "Manhattan uzaklığı": pair.distance,
            "Aynı Hodge çiftindeki kayıt": pair.record_count,
        }
        for rank, pair in enumerate(result.pairs, start=1)
        for cicy_id in pair.record_ids
    ]


def selected_cicy_id_from_dataframe_event(
    event: Any,
    rows: list[dict[str, Any]],
) -> str | None:
    """Extract the CICY ID selected in a single-row Streamlit dataframe."""
    if not isinstance(event, Mapping):
        return None
    selection = event.get("selection")
    if not isinstance(selection, Mapping):
        return None
    selected_rows = selection.get("rows")
    if not isinstance(selected_rows, list) or not selected_rows:
        return None
    row_index = selected_rows[0]
    if (
        isinstance(row_index, bool)
        or not isinstance(row_index, int)
        or not 0 <= row_index < len(rows)
    ):
        return None
    cicy_id = rows[row_index].get("CICY ID")
    if cicy_id is None or not str(cicy_id).strip():
        return None
    return str(cicy_id)


def render_landscape_page() -> None:
    st.set_page_config(
        page_title="CICY Landscape | CY-Scout",
        layout="wide",
    )
    inject_global_styles()
    with st.container(key="cy-landscape-shell"):
        st.title("CICY Feature Landscape — 3B PCA projeksiyonu")
        st.caption(
            "Bilinen klasik CICY kataloğunun öğrenilmiş özellik uzayındaki PCA "
            "projeksiyonu. Fiziksel uzay, modül uzayı veya matematiksel kanıt değildir."
        )

    path = Path(DEFAULT_V4_LANDSCAPE_PATH).expanduser()
    try:
        file_stat = path.stat()
        page_data = _load_catalog_cached(
            str(path.resolve()),
            file_stat.st_mtime_ns,
            file_stat.st_size,
        )
    except FileNotFoundError:
        st.error("V4 landscape model paketi bulunamadı.")
        st.code(str(path), language=None)
        st.info(
            "Colab'den indirdiğin `cy_scout_model_bundle_v4.zip` dosyasını "
            "bu konuma yerleştir veya `CY_SCOUT_V4_LANDSCAPE_PATH` değerini ayarla."
        )
        st.stop()
    except V4LandscapeCompatibilityError as exc:
        st.error("V4 model paketi landscape görüntülemesiyle uyumlu değil.")
        st.code(str(exc), language=None)
        st.stop()

    frame = page_data.frame
    artifact_identity = (str(path.resolve()), file_stat.st_mtime_ns, file_stat.st_size)
    _initialize_page_state(frame, artifact_identity)
    hodge_table_cicy_id: str | None = None

    with st.container(key="cy-landscape-workspace"):
        plot_column, rail_column = st.columns([3.1, 1], gap="large")

        with rail_column:
            with st.container(key="cy-landscape-rail"):
                mode = st.segmented_control(
                    "Görünüm modu",
                    options=("Landscape", "Hodge Ara"),
                    selection_mode="single",
                    default="Landscape",
                    key="landscape_mode",
                    label_visibility="collapsed",
                    width="stretch",
                )
                with st.container(key="cy-landscape-mode-panel"):
                    hodge_result = (
                        _render_hodge_search(frame) if mode == "Hodge Ara" else None
                    )
                    _render_record_picker(frame)
                    _render_selected_record(
                        frame,
                        st.session_state["landscape_selected_cicy_id"],
                    )
                with st.expander(
                    "Harita ayarları",
                    expanded=mode == "Landscape",
                ):
                    color_by = st.selectbox(
                        "Noktaları renklendir",
                        options=tuple(LANDSCAPE_COLOR_LABELS),
                        format_func=LANDSCAPE_COLOR_LABELS.__getitem__,
                        key="landscape_color_by",
                    )
                    st.button(
                        "Görünümü sıfırla",
                        key="landscape-reset-view",
                        on_click=_reset_landscape_view,
                        width="stretch",
                    )
                with st.expander("Katalog özeti"):
                    _render_catalog_metrics(
                        frame,
                        page_data.pca_explained_variance_ratio,
                    )

        selected_cicy_id = st.session_state["landscape_selected_cicy_id"]
        focus_cicy_id = st.session_state["landscape_focus_cicy_id"]
        view_revision = st.session_state["landscape_view_revision"]
        highlighted_pairs = hodge_result.pairs[:3] if hodge_result is not None else ()

        with plot_column:
            with st.container(key="cy-landscape-plot-region"):
                st.caption(
                    "Haritayı döndürmek için sürükle, yakınlaştırmak için kaydır ve "
                    "ayrıntı için bir noktaya gel."
                )
                try:
                    figure = build_landscape_figure(
                        frame,
                        color_by=color_by,
                        highlighted_pairs=highlighted_pairs,
                        selected_cicy_id=selected_cicy_id,
                        focus_cicy_id=focus_cicy_id,
                        view_revision=view_revision,
                    )
                    event = st.plotly_chart(
                        figure,
                        key="cicy-landscape-plot",
                        on_select="rerun",
                        selection_mode="points",
                        width="stretch",
                        height=720,
                    )
                except Exception as exc:
                    st.warning(f"3B harita şu anda oluşturulamadı: {exc}")
                    event = None

                if hodge_result is not None:
                    hodge_table_cicy_id = _render_hodge_results(hodge_result)

    event_cicy_id = selected_cicy_id_from_event(event)
    if (
        event_cicy_id is not None
        and event_cicy_id != st.session_state["landscape_last_plot_selection"]
    ):
        st.session_state["landscape_last_plot_selection"] = event_cicy_id
        _select_landscape_record(event_cicy_id)
        st.rerun()

    if (
        hodge_table_cicy_id is not None
        and hodge_table_cicy_id
        != st.session_state["landscape_last_hodge_selection"]
    ):
        st.session_state["landscape_last_hodge_selection"] = hodge_table_cicy_id
        _select_landscape_record(hodge_table_cicy_id)
        st.rerun()


def _initialize_page_state(
    frame: pd.DataFrame, artifact_identity: tuple[str, int, int]
) -> None:
    if st.session_state.get("landscape_artifact_identity") != artifact_identity:
        st.session_state["landscape_artifact_identity"] = artifact_identity
        st.session_state["landscape_selected_cicy_id"] = None
        st.session_state["landscape_last_plot_selection"] = None
        st.session_state["landscape_hodge_result"] = None
        st.session_state["landscape_hodge_search_revision"] = 0
        st.session_state["landscape_last_hodge_selection"] = None
        st.session_state["landscape_record_picker"] = ""
        st.session_state["landscape_picker_processed"] = ""
        st.session_state["landscape_focus_cicy_id"] = None
        st.session_state["landscape_view_revision"] = 0
    elif st.session_state.get("landscape_selected_cicy_id") not in set(
        frame["cicy_id"].astype(str)
    ):
        st.session_state["landscape_selected_cicy_id"] = None
    st.session_state.setdefault("landscape_hodge_search_revision", 0)
    st.session_state.setdefault("landscape_last_hodge_selection", None)
    st.session_state.setdefault("landscape_focus_cicy_id", None)
    st.session_state.setdefault("landscape_view_revision", 0)


def _render_catalog_metrics(
    frame: pd.DataFrame, pca_explained_variance_ratio: tuple[float, float, float]
) -> None:
    with st.container(key="cy-catalog-metrics"):
        st.html(metric_row_html("Katalog kaydı", f"{len(frame):,}"))
        st.html(metric_row_html("Yapısal grup", f"{frame['group_id'].nunique():,}"))
        st.html(
            metric_row_html(
                "Farklı Hodge çifti",
                f"{frame[['h11', 'h21']].drop_duplicates().shape[0]:,}",
            )
        )
        st.html(
            metric_row_html(
                "3B'de gösterilen varyans",
                f"{sum(pca_explained_variance_ratio):.1%}",
            )
        )
        st.caption(
            "Bu oran, 192 boyutlu özellik bilgisinin 3B PCA görünümünde "
            "korunan bölümünü gösterir."
        )


def _render_hodge_search(frame: pd.DataFrame) -> HodgeSearchResult | None:
    st.html(result_header_html("Hodge çifti ara"))
    st.caption(
        f"Katalog aralıkları: h11={frame['h11'].min()}–{frame['h11'].max()}, "
        f"h21={frame['h21'].min()}–{frame['h21'].max()}. "
        "Bu aralıklar rehberdir; katalog dışında değer girebilirsin."
    )
    previous = st.session_state.get("landscape_hodge_result")
    default_h11 = previous.query_h11 if previous is not None else int(frame["h11"].min())
    default_h21 = previous.query_h21 if previous is not None else int(frame["h21"].min())

    with st.form("landscape_hodge_search_form", clear_on_submit=False):
        h11_column, h21_column = st.columns(2)
        with h11_column:
            h11 = st.number_input("h11", min_value=0, value=default_h11, step=1)
        with h21_column:
            h21 = st.number_input("h21", min_value=0, value=default_h21, step=1)
        submitted = st.form_submit_button(
            "Katalogda ara",
            type="primary",
            width="stretch",
        )

    if submitted:
        with st.status("Hodge komşuları aranıyor…", expanded=False) as status:
            try:
                st.session_state["landscape_hodge_result"] = search_hodge_pairs(
                    frame, int(h11), int(h21)
                )
            except ValueError as exc:
                status.update(label="Hodge araması tamamlanamadı.", state="error")
                st.error(str(exc))
            else:
                st.session_state["landscape_hodge_search_revision"] += 1
                st.session_state["landscape_last_hodge_selection"] = None
                status.update(label="Hodge komşuları hazır.", state="complete")

    return st.session_state.get("landscape_hodge_result")


def _render_hodge_results(result: HodgeSearchResult) -> str | None:
    with st.container(key="cy-hodge-results"):
        st.html(result_header_html("Hodge arama sonuçları", "01"))
        if result.exact:
            st.success(
                f"Tam katalog eşleşmesi: (h11, h21) = "
                f"({result.query_h11}, {result.query_h21}); "
                f"{result.pairs[0].record_count} kayıt."
            )
        else:
            st.info(
                "Tam eşleşme yok. Aşağıdakiler Manhattan Hodge uzaklığına "
                "göre yakın katalog değerleridir; model tahmini değildir."
            )
        st.caption(
            "Bir satır seçtiğinde kayıt haritada vurgulanır ve ayrıntıları "
            "sağ panelde açılır."
        )
        rows = hodge_record_rows(result)
        event = st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            key=(
                "cy-hodge-results-table-"
                f"{st.session_state['landscape_hodge_search_revision']}"
            ),
        )
        return selected_cicy_id_from_dataframe_event(event, rows)


def _render_record_picker(frame: pd.DataFrame) -> None:
    st.html(result_header_html("Kayıt seçimi"))
    options = [""] + frame["cicy_id"].astype(str).tolist()
    picked = st.selectbox(
        "CICY kaydı seç",
        options=options,
        key="landscape_record_picker",
        format_func=lambda value: "Bir CICY ID seç" if value == "" else f"CICY {value}",
    )
    if picked != st.session_state["landscape_picker_processed"]:
        st.session_state["landscape_picker_processed"] = picked
        st.session_state["landscape_selected_cicy_id"] = picked or None
        st.session_state["landscape_focus_cicy_id"] = None
        st.session_state["landscape_view_revision"] += 1


def _render_selected_record(frame: pd.DataFrame, cicy_id: str | None) -> None:
    if cicy_id is None:
        st.caption("Bir nokta veya CICY ID seçtiğinde kayıt özeti burada görünür.")
        return
    record = find_catalog_record(frame, cicy_id)
    if record is None:
        return
    st.html(result_header_html(f"Seçili kayıt · CICY {record['cicy_id']}"))
    st.html(metric_row_html("h11", int(record["h11"])))
    st.html(metric_row_html("h21", int(record["h21"])))
    st.html(metric_row_html("Euler", int(record["euler"])))
    st.html(
        metric_row_html(
            "Matris boyutu",
            f"{record['matrix_shape'][0]} × {record['matrix_shape'][1]}",
        )
    )
    st.html(metric_row_html("Grup ID", int(record["group_id"])))
    st.caption(
        "Model paketi tam konfigürasyon değerlerini değil, yalnızca matris "
        "boyutunu içerir."
    )
    focus_column, clear_column = st.columns(2)
    with focus_column:
        st.button(
            "Grafikte odaklan",
            key=f"landscape-focus-{record['cicy_id']}",
            on_click=_focus_landscape_record,
            args=(str(record["cicy_id"]),),
            disabled=(
                st.session_state["landscape_focus_cicy_id"]
                == str(record["cicy_id"])
            ),
            width="stretch",
        )
    with clear_column:
        st.button(
            "Seçimi temizle",
            key=f"landscape-clear-{record['cicy_id']}",
            on_click=_clear_landscape_selection,
            width="stretch",
        )


def _select_landscape_record(cicy_id: str) -> None:
    st.session_state["landscape_selected_cicy_id"] = str(cicy_id)
    st.session_state["landscape_focus_cicy_id"] = None
    st.session_state["landscape_view_revision"] += 1


def _focus_landscape_record(cicy_id: str) -> None:
    st.session_state["landscape_focus_cicy_id"] = str(cicy_id)
    st.session_state["landscape_view_revision"] += 1


def _reset_landscape_view() -> None:
    st.session_state["landscape_focus_cicy_id"] = None
    st.session_state["landscape_view_revision"] += 1


def _clear_landscape_selection() -> None:
    st.session_state["landscape_selected_cicy_id"] = None
    st.session_state["landscape_last_plot_selection"] = None
    st.session_state["landscape_last_hodge_selection"] = None
    st.session_state["landscape_record_picker"] = ""
    st.session_state["landscape_picker_processed"] = ""
    _reset_landscape_view()
