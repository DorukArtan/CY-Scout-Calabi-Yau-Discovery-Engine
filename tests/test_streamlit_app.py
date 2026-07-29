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
    assert "classify_cicy_matrix(matrix)" in source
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
    assert '"Result count (Top K / neighbors)"' in source
    assert "min_value=1" in source
    assert "max_value=10" in source
    assert "value=3" in source
    assert "include_landscape_position=True" in source
    assert "result.landscape_position" in source
    assert "result.landscape_warning" in source
    assert "LandscapeQueryPoint" in source
    assert "build_landscape_figure" in source
    assert "build_catalog_frame" in source
    assert "load_v4_landscape_bundle" in source
    assert (
        '@st.cache_resource(show_spinner="3B CICY kataloğu hazırlanıyor…")' in source
    )
    assert 'key="cy-query-landscape"' in source
    assert 'key="cy-query-landscape-plot"' in source
    assert 'result_header_html("3D Landscape Position", "04")' in source
    assert 'color_by="h11"' in source
    assert "query_neighbors=result.landscape_neighbors" in source
    assert "query_familiarity=result.landscape_familiarity" in source
    assert "query_catalog_match=result.landscape_catalog_match" in source
    assert "result.landscape_familiarity" in source
    assert '"familiar": ("Familiar", "positive")' in source
    assert '"edge": ("Edge of familiar range", "warning")' in source
    assert '"outside": ("Outside familiar range", "danger")' in source
    assert "Nearest 192D distance" in source
    assert "not mathematical validity" in source
    assert "result.landscape_catalog_match" in source
    assert "Near-exact catalog embedding match" in source
    assert "does not establish" in source
    assert 'result_header_html("Nearest CICY records")' in source
    plot_index = source.index("st.plotly_chart(")
    familiarity_index = source.index(
        'f"Embedding familiarity · {familiarity_label}"'
    )
    catalog_match_index = source.index(
        '"Near-exact catalog embedding match · "'
    )
    neighbor_table_index = source.index(
        'result_header_html("Nearest CICY records")'
    )
    assert plot_index < familiarity_index < catalog_match_index < neighbor_table_index
    assert '"Embedding distance": neighbor.distance' in source
    assert "192-dimensional" in source
    assert "similarity signal" in source
    assert 'key="cy-result-matrix-type"' in source
    assert "matrix_type_card_html(matrix_classification)" in source
    assert "result.explanation_source" in source
    assert "Explanation source · Foundry Local" in source
    assert "Explanation source · Deterministic fallback" in source
    assert "ask_analysis_question" in source
    assert "AnalysisQATurn" in source
    assert "st.session_state" in source
    assert 'ANALYSIS_RESULT_KEY = "cy_analysis_result"' in source
    assert 'ANALYSIS_CLASSIFICATION_KEY = "cy_analysis_classification"' in source
    assert 'ANALYSIS_QA_HISTORY_KEY = "cy_analysis_qa_history"' in source
    assert 'result.explanation_source == "foundry_local"' in source
    assert 'key="cy-analysis-qa"' in source
    assert 'st.form("cy-analysis-question-form"' in source
    assert 'st.chat_message("user")' in source
    assert 'st.chat_message("assistant")' in source
    assert "Source · Foundry Local" in source
    assert "Ask about this analysis" in source
    validation_index = source.index('key="cy-result-validation"')
    matrix_type_index = source.index('key="cy-result-matrix-type"')
    predictions_index = source.index('key="cy-result-predictions"')
    assert validation_index < matrix_type_index < predictions_index
