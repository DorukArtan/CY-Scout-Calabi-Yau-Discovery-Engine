from pathlib import Path

APP_PATH = Path("src/cy_scout/app/streamlit_app.py")


def test_prediction_page_uses_visual_system_and_preserves_analysis_contract():
    source = APP_PATH.read_text(encoding="utf-8")

    assert "inject_global_styles" in source
    assert 'key="cy-prediction-shell"' in source
    assert 'key="cy-input-workspace"' in source
    assert 'key="cy-analysis-results"' in source
    assert "confidence_bar_html" in source
    assert "result_header_html" in source
    assert "st.status(" in source
    assert "parse_matrix_text(matrix_text)" in source
    assert "predict(" in source
    assert 'if st.button("Analyze"' in source
    assert "st.dataframe" in source
    assert "st.warning" in source
    assert "top_k_card_html" in source
    assert 'key="cy-top-k-results"' in source
    assert "result.h11.top_k" in source
    assert "result.h21.top_k" in source
    assert "candidate.value" in source
    assert "candidate.probability" in source
    assert 'st.slider("Top K", min_value=1, max_value=10, value=3)' in source
