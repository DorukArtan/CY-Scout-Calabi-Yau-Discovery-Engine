from __future__ import annotations

import importlib
from pathlib import Path

from cy_scout.landscape import HodgePairMatch, HodgeSearchResult

PAGE_PATH = Path("src/cy_scout/app/pages/1_CICY_Landscape.py")
RENDER_PATH = Path("src/cy_scout/app/landscape_page.py")


def _page_api():
    module = importlib.import_module("cy_scout.app.landscape_page")
    return module.hodge_result_rows, module.selected_cicy_id_from_event


def test_selected_cicy_id_from_plotly_event():
    _, selected_cicy_id_from_event = _page_api()
    event = {
        "selection": {
            "points": [{"customdata": ["42", 3, 75, -144, "2 × 3"]}]
        }
    }

    assert selected_cicy_id_from_event(event) == "42"


def test_selected_cicy_id_from_empty_or_malformed_event():
    _, selected_cicy_id_from_event = _page_api()

    assert selected_cicy_id_from_event({"selection": {"points": []}}) is None
    assert selected_cicy_id_from_event({"selection": {"points": [{}]}}) is None
    assert selected_cicy_id_from_event(None) is None


def test_hodge_result_rows_include_deltas_and_record_counts():
    hodge_result_rows, _ = _page_api()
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
    assert "st.columns([3.4, 1]" in source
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
