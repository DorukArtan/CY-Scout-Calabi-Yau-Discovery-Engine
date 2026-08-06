from __future__ import annotations

import importlib
from pathlib import Path

from cy_scout.landscape import HodgePairMatch, HodgeSearchResult

PAGE_PATH = Path("src/cy_scout/app/pages/1_CICY_Landscape.py")
RENDER_PATH = Path("src/cy_scout/app/landscape_page.py")


def _page_api():
    module = importlib.import_module("cy_scout.app.landscape_page")
    return (
        module.hodge_result_rows,
        module.selected_cicy_id_from_event,
        module.LANDSCAPE_COLOR_LABELS,
    )


def test_selected_cicy_id_from_plotly_event():
    _, selected_cicy_id_from_event, _ = _page_api()
    event = {
        "selection": {
            "points": [{"customdata": ["42", 3, 75, -144, "2 × 3"]}]
        }
    }

    assert selected_cicy_id_from_event(event) == "42"


def test_selected_cicy_id_from_empty_or_malformed_event():
    _, selected_cicy_id_from_event, _ = _page_api()

    assert selected_cicy_id_from_event({"selection": {"points": []}}) is None
    assert selected_cicy_id_from_event({"selection": {"points": [{}]}}) is None
    assert selected_cicy_id_from_event(None) is None


def test_hodge_result_rows_include_deltas_and_record_counts():
    hodge_result_rows, _, _ = _page_api()
    result = HodgeSearchResult(
        query_h11=10,
        query_h21=20,
        exact=False,
        pairs=(
            HodgePairMatch(
                h11=8,
                h21=23,
                distance=5,
                record_count=2,
                record_ids=("7", "9"),
            ),
        ),
        highlighted_record_ids=("7", "9"),
    )

    assert hodge_result_rows(result) == [
        {
            "Sıra": 1,
            "h11": 8,
            "h21": 23,
            "Δh11": -2,
            "Δh21": 3,
            "Manhattan uzaklığı": 5,
            "Kayıt sayısı": 2,
            "CICY ID'leri": "7, 9",
        }
    ]


def test_hodge_record_rows_expand_each_cicy_id_for_direct_selection():
    module = importlib.import_module("cy_scout.app.landscape_page")
    result = HodgeSearchResult(
        query_h11=8,
        query_h21=23,
        exact=True,
        pairs=(
            HodgePairMatch(
                h11=8,
                h21=23,
                distance=0,
                record_count=2,
                record_ids=("7", "9"),
            ),
        ),
        highlighted_record_ids=("7", "9"),
    )

    rows = module.hodge_record_rows(result)

    assert [row["CICY ID"] for row in rows] == ["7", "9"]
    assert all(row["Aynı Hodge çiftindeki kayıt"] == 2 for row in rows)
    assert module.selected_cicy_id_from_dataframe_event(
        {"selection": {"rows": [1]}},
        rows,
    ) == "9"


def test_dataframe_selection_rejects_empty_or_invalid_row_indices():
    module = importlib.import_module("cy_scout.app.landscape_page")
    rows = [{"CICY ID": "7"}]

    assert module.selected_cicy_id_from_dataframe_event(None, rows) is None
    assert module.selected_cicy_id_from_dataframe_event(
        {"selection": {"rows": []}}, rows
    ) is None
    assert module.selected_cicy_id_from_dataframe_event(
        {"selection": {"rows": [4]}}, rows
    ) is None


def test_multipage_entry_calls_landscape_renderer():
    source = PAGE_PATH.read_text(encoding="utf-8")

    assert "from cy_scout.app.landscape_page import render_landscape_page" in source
    assert source.count("render_landscape_page()") == 1


def test_render_module_has_approved_stage_one_controls_only():
    source = RENDER_PATH.read_text(encoding="utf-8")

    assert "inject_global_styles" in source
    assert 'key="cy-landscape-shell"' in source
    assert 'key="cy-landscape-plot-region"' in source
    assert 'key="cy-landscape-rail"' in source
    assert "st.columns([3.1, 1]" in source
    assert 'key="cy-landscape-mode-panel"' in source
    assert "st.status(" in source
    assert '"Landscape"' in source
    assert '"Hodge Ara"' in source
    assert '"h11"' in source
    assert '"h21"' in source
    assert '"Euler"' in source
    assert "st.segmented_control" in source
    assert "st.plotly_chart" in source
    assert 'on_select="rerun"' in source
    assert "selection_mode=\"points\"" in source
    assert "Matris Yerleştir" not in source


def test_landscape_rail_prioritizes_tasks_and_collapses_secondary_summary():
    source = RENDER_PATH.read_text(encoding="utf-8")
    mode_index = source.index("mode = st.segmented_control(")
    hodge_index = source.index("_render_hodge_search(frame)")
    picker_index = source.index("_render_record_picker(frame)")
    record_index = source.index("_render_selected_record(")
    settings_index = source.index('"Harita ayarları"')
    summary_index = source.index('st.expander("Katalog özeti")')

    assert mode_index < hodge_index < picker_index < record_index
    assert record_index < settings_index < summary_index
    assert "192 boyutlu özellik bilgisinin 3B PCA görünümünde" in source


def test_landscape_color_labels_explain_the_available_measures():
    _, _, color_labels = _page_api()

    assert color_labels == {
        "h21": "Hodge değeri · h21",
        "h11": "Hodge değeri · h11",
        "Euler": "Euler karakteristiği",
    }


def test_landscape_links_selection_and_focus_controls_without_analysis_handoff():
    source = RENDER_PATH.read_text(encoding="utf-8")

    assert "hodge_record_rows(result)" in source
    assert 'on_select="rerun"' in source
    assert 'selection_mode="single-row"' in source
    assert '"Grafikte odaklan"' in source
    assert '"Seçimi temizle"' in source
    assert '"Görünümü sıfırla"' in source
    assert "focus_cicy_id=focus_cicy_id" in source
    assert "view_revision=view_revision" in source
    assert '"Analiz ekranına geç"' not in source
    assert "LandscapeHandoff(" not in source
    assert 'st.switch_page("streamlit_app.py")' not in source
    assert "tam konfigürasyon değerlerini değil" in source
