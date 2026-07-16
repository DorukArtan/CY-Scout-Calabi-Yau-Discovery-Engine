from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from cy_scout.app.landscape_plot import build_landscape_figure
from cy_scout.config import DEFAULT_V4_LANDSCAPE_PATH
from cy_scout.landscape import (
    HodgeSearchResult,
    V4LandscapeCompatibilityError,
    build_catalog_frame,
    find_catalog_record,
    load_v4_landscape_bundle,
    search_hodge_pairs,
)


@dataclass(frozen=True)
class LandscapePageData:
    frame: pd.DataFrame
    pca_explained_variance_ratio: tuple[float, float, float]


@st.cache_resource(show_spinner=False)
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


def render_landscape_page() -> None:
    st.set_page_config(
        page_title="CICY Landscape | CY-Scout",
        page_icon="🧭",
        layout="wide",
    )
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

    mode_column, color_column = st.columns([2, 1])
    with mode_column:
        mode = st.segmented_control(
            "Görünüm modu",
            options=("Landscape", "Hodge Ara"),
            selection_mode="single",
            default="Landscape",
            key="landscape_mode",
            label_visibility="collapsed",
            width="stretch",
        )
    with color_column:
        color_by = st.selectbox(
            "Noktaları renklendir",
            options=("h21", "h11", "Euler"),
            key="landscape_color_by",
        )

    _render_catalog_metrics(frame, page_data.pca_explained_variance_ratio)
    hodge_result = None
    if mode == "Hodge Ara":
        hodge_result = _render_hodge_search(frame)
    else:
        st.caption(
            "Haritayı döndürmek için sürükle, yakınlaştırmak için kaydır ve "
            "ayrıntı için bir noktaya gel."
        )

    _render_record_picker(frame)
    selected_cicy_id = st.session_state["landscape_selected_cicy_id"]
    highlighted_pairs = hodge_result.pairs[:3] if hodge_result is not None else ()

    try:
        figure = build_landscape_figure(
            frame,
            color_by=color_by,
            highlighted_pairs=highlighted_pairs,
            selected_cicy_id=selected_cicy_id,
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

    event_cicy_id = selected_cicy_id_from_event(event)
    if (
        event_cicy_id is not None
        and event_cicy_id != st.session_state["landscape_last_plot_selection"]
    ):
        st.session_state["landscape_last_plot_selection"] = event_cicy_id
        st.session_state["landscape_selected_cicy_id"] = event_cicy_id
        st.rerun()

    _render_selected_record(frame, st.session_state["landscape_selected_cicy_id"])


def _initialize_page_state(
    frame: pd.DataFrame, artifact_identity: tuple[str, int, int]
) -> None:
    if st.session_state.get("landscape_artifact_identity") != artifact_identity:
        st.session_state["landscape_artifact_identity"] = artifact_identity
        st.session_state["landscape_selected_cicy_id"] = None
        st.session_state["landscape_last_plot_selection"] = None
        st.session_state["landscape_hodge_result"] = None
        st.session_state["landscape_record_picker"] = ""
        st.session_state["landscape_picker_processed"] = ""
    elif st.session_state.get("landscape_selected_cicy_id") not in set(
        frame["cicy_id"].astype(str)
    ):
        st.session_state["landscape_selected_cicy_id"] = None


def _render_catalog_metrics(
    frame: pd.DataFrame, pca_explained_variance_ratio: tuple[float, float, float]
) -> None:
    record_metric, group_metric, hodge_metric, pca_metric = st.columns(4)
    record_metric.metric("Katalog kaydı", f"{len(frame):,}")
    group_metric.metric("Yapısal grup", f"{frame['group_id'].nunique():,}")
    hodge_metric.metric(
        "Farklı Hodge çifti",
        f"{frame[['h11', 'h21']].drop_duplicates().shape[0]:,}",
    )
    pca_metric.metric(
        "3B'de gösterilen varyans",
        f"{sum(pca_explained_variance_ratio):.1%}",
    )


def _render_hodge_search(frame: pd.DataFrame) -> HodgeSearchResult | None:
    st.subheader("Hodge çifti ara")
    st.caption(
        f"Katalog aralıkları: h11={frame['h11'].min()}–{frame['h11'].max()}, "
        f"h21={frame['h21'].min()}–{frame['h21'].max()}. "
        "Bu aralıklar rehberdir; katalog dışında değer girebilirsin."
    )
    previous = st.session_state.get("landscape_hodge_result")
    default_h11 = previous.query_h11 if previous is not None else int(frame["h11"].min())
    default_h21 = previous.query_h21 if previous is not None else int(frame["h21"].min())

    with st.form("landscape_hodge_search_form", clear_on_submit=False):
        h11_column, h21_column, submit_column = st.columns([1, 1, 1])
        with h11_column:
            h11 = st.number_input("h11", min_value=0, value=default_h11, step=1)
        with h21_column:
            h21 = st.number_input("h21", min_value=0, value=default_h21, step=1)
        with submit_column:
            st.write("")
            submitted = st.form_submit_button("Katalogda ara", type="primary")

    if submitted:
        try:
            st.session_state["landscape_hodge_result"] = search_hodge_pairs(
                frame, int(h11), int(h21)
            )
        except ValueError as exc:
            st.error(str(exc))

    result = st.session_state.get("landscape_hodge_result")
    if result is None:
        return None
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
    st.dataframe(hodge_result_rows(result), hide_index=True, width="stretch")
    return result


def _render_record_picker(frame: pd.DataFrame) -> None:
    options = [""] + frame["cicy_id"].astype(str).tolist()
    picked = st.selectbox(
        "Erişilebilir alternatif: CICY ID ile kayıt seç",
        options=options,
        key="landscape_record_picker",
        format_func=lambda value: "Bir CICY ID seç" if value == "" else f"CICY {value}",
    )
    if picked != st.session_state["landscape_picker_processed"]:
        st.session_state["landscape_picker_processed"] = picked
        st.session_state["landscape_selected_cicy_id"] = picked or None


def _render_selected_record(frame: pd.DataFrame, cicy_id: str | None) -> None:
    if cicy_id is None:
        st.caption("Bir nokta veya CICY ID seçtiğinde kayıt özeti burada görünür.")
        return
    record = find_catalog_record(frame, cicy_id)
    if record is None:
        return
    st.subheader(f"Seçili kayıt · CICY {record['cicy_id']}")
    h11_metric, h21_metric, euler_metric, shape_metric, group_metric = st.columns(5)
    h11_metric.metric("h11", int(record["h11"]))
    h21_metric.metric("h21", int(record["h21"]))
    euler_metric.metric("Euler", int(record["euler"]))
    shape_metric.metric(
        "Matris boyutu", f"{record['matrix_shape'][0]} × {record['matrix_shape'][1]}"
    )
    group_metric.metric("Grup ID", int(record["group_id"]))
