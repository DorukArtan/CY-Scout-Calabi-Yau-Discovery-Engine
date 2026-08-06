from pathlib import Path

APP_PATH = Path("src/cy_scout/app/analysis_page.py")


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
    assert "analyze_button_label" in source
    assert '"Yeniden analiz et" if results_are_stale else "Analiz et"' in source
    assert 'ANALYZED_MATRIX_INPUT_KEY = "cy_analyzed_matrix_input"' in source
    assert "matrix_input_changed(" in source
    assert "if result is not None and not results_are_stale:" in source
    assert "Matris değiştirildi. Güncel sonuçları görmek için yeniden analiz et." in source
    assert "st.dataframe" in source
    assert "st.warning" in source
    assert "top_k_card_html" in source
    assert "VERIFIED_MATRIX_PRESETS" in source
    assert "QUICK_MATRIX_PRESET_IDS" in source
    assert 'key="cy-matrix-presets"' in source
    assert "Örnekle başla" in source
    assert '"Tüm doğrulanmış örnekler"' in source
    assert '"Matris girişi"' in source
    assert "Giriş biçimi · JSON listesi kullan" in source
    assert "LandscapeHandoff" in source
    assert "Landscape’den CICY" in source
    assert "matris otomatik" in source
    assert 'key="cy-top-k-results"' in source
    assert "result.h11.top_k" in source
    assert "result.h21.top_k" in source
    assert "candidate.value" in source
    assert "candidate.probability" in source
    assert '"Sonuç sayısı (Top-K / komşular)"' in source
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
    assert 'result_header_html("3B Landscape konumu", "04")' in source
    assert 'color_by="h11"' in source
    assert "query_neighbors=result.landscape_neighbors" in source
    assert "query_familiarity=result.landscape_familiarity" in source
    assert "query_catalog_match=result.landscape_catalog_match" in source
    assert "familiarity.label == \"outside\"" in source
    assert "p99 referans uzaklığı eşiğinin dışında" in source
    assert "Embedding familiarity ·" not in source
    assert "Near-exact catalog embedding match" not in source
    assert "Nearest 192D distance" not in source
    assert 'result_header_html("En yakın CICY kayıtları")' in source
    plot_index = source.index("st.plotly_chart(")
    neighbor_table_index = source.index(
        'result_header_html("En yakın CICY kayıtları")'
    )
    assert plot_index < neighbor_table_index
    assert '"Özellik uzayı uzaklığı": neighbor.distance' in source
    assert "192 boyutlu ölçeklenmiş özellik uzayındaki" in source
    assert "benzerlik sinyalidir" in source
    assert 'key="cy-result-matrix-type"' in source
    assert "matrix_type_card_html(matrix_classification)" in source
    assert "result.explanation_source" in source
    assert "Açıklama kaynağı · Foundry Local" not in source
    assert "Açıklama kaynağı · Deterministik açıklama" in source
    assert "build_explanation_sections" in source
    assert "explanation_cards_html" in source
    assert 'st.markdown("#### Teknik açıklama")' in source
    assert 'if result.valid and result.explanation:' in source
    assert "ask_analysis_question" in source
    assert "AnalysisQATurn" in source
    assert "st.session_state" in source
    assert 'ANALYSIS_RESULT_KEY = "cy_analysis_result"' in source
    assert 'ANALYSIS_CLASSIFICATION_KEY = "cy_analysis_classification"' in source
    assert 'ANALYSIS_QA_HISTORY_KEY = "cy_analysis_qa_history"' in source
    assert "FoundryLocalClient()" in source
    assert "Foundry Local henüz yapılandırılmamış" in source
    assert "Foundry Local yapılandırması hazır · " in source
    assert "DEFAULT_FOUNDRY_CHAT_MODEL" in source
    assert 'key="cy-analysis-qa"' in source
    assert 'st.form("cy-analysis-question-form"' in source
    assert 'st.chat_message("user")' in source
    assert 'st.chat_message("assistant")' in source
    assert "Kaynak · Foundry Local" in source
    assert "turn.reasoning_summary" in source
    assert '"Yanıt nasıl oluşturuldu?"' in source
    assert 'key=f"cy-reasoning-summary-{turn_index}"' in source
    assert 'type="compact"' in source
    assert "Ham model düşüncesi gösterilmez" in source
    assert "Qwen thinking" in source
    assert "Bu analiz hakkında sor" in source
    assert "açıklamalar bilgilendirme amaçlıdır" in source
    validation_index = source.index('key="cy-result-validation"')
    matrix_type_index = source.index('key="cy-result-matrix-type"')
    predictions_index = source.index('key="cy-result-predictions"')
    assert validation_index < matrix_type_index < predictions_index
