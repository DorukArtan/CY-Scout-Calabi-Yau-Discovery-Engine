"""CY-Scout matrix analysis page."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from cy_scout.app.analysis_explanation import build_explanation_sections
from cy_scout.app.analysis_state import (
    LANDSCAPE_HANDOFF_KEY,
    LandscapeHandoff,
    matrix_input_changed,
)
from cy_scout.app.landscape_plot import LandscapeQueryPoint, build_landscape_figure
from cy_scout.app.matrix_input import (
    QUICK_MATRIX_PRESET_IDS,
    VERIFIED_MATRIX_PRESETS,
    matrix_preset,
)
from cy_scout.app.ui import (
    confidence_bar_html,
    explanation_cards_html,
    inject_global_styles,
    matrix_type_card_html,
    metric_row_html,
    result_header_html,
    status_pill_html,
    top_k_card_html,
)
from cy_scout.config import DEFAULT_FOUNDRY_CHAT_MODEL, DEFAULT_MODEL_PATH
from cy_scout.domain.matrix_io import parse_matrix_text
from cy_scout.domain.matrix_type import (
    MatrixTypeClassification,
    classify_cicy_matrix,
)
from cy_scout.foundry.client import FoundryLocalClient, FoundryUnavailable
from cy_scout.foundry.qa import (
    MAX_QUESTION_LENGTH,
    AnalysisQAReasoningSummary,
    AnalysisQATurn,
    ask_analysis_question,
)
from cy_scout.landscape import build_catalog_frame, load_v4_landscape_bundle
from cy_scout.models.predict import predict
from cy_scout.schemas import PredictionResult

ANALYSIS_RESULT_KEY = "cy_analysis_result"
ANALYSIS_CLASSIFICATION_KEY = "cy_analysis_classification"
ANALYSIS_QA_HISTORY_KEY = "cy_analysis_qa_history"
ANALYZED_MATRIX_INPUT_KEY = "cy_analyzed_matrix_input"
MATRIX_INPUT_KEY = "cy_matrix_input"
MATRIX_PRESET_SELECT_KEY = "cy_matrix_preset_select"
DEFAULT_MATRIX_TEXT = "[[3,0,1],[0,3,1]]"
MAX_STORED_QA_TURNS = 12


@st.cache_resource(show_spinner="3B CICY kataloğu hazırlanıyor…")
def _load_prediction_catalog(path: str, mtime_ns: int, size: int) -> pd.DataFrame:
    del mtime_ns, size
    return build_catalog_frame(load_v4_landscape_bundle(path))


def _render_reasoning_summary(
    summary: AnalysisQAReasoningSummary,
    turn_index: int,
) -> None:
    validation_label = {
        "accepted": "İlk yanıt kanıt sözleşmesini geçti.",
        "repaired": (
            "İlk yanıt sözleşmeyi geçmedi; onaylı güvenli taslakla onarıldı."
        ),
    }[summary.validation]
    rag_label = (
        f"{summary.rag_source_count} izlenen bilimsel kaynak kullanıldı."
        if summary.rag_source_count
        else "Bilimsel RAG kaynağı kullanılmadı."
    )
    with st.expander(
        "Yanıt nasıl oluşturuldu?",
        key=f"cy-reasoning-summary-{turn_index}",
        type="compact",
    ):
        st.caption(
            "Ham model düşüncesi gösterilmez; aşağıdaki kayıt denetlenebilir "
            "yanıt oluşturma özetidir."
        )
        st.markdown(f"**Soru rotası** · {summary.scope_label}")
        st.markdown("**Yanıt modu** · Qwen thinking")
        st.markdown(f"**Kullanılan kanıt** · {', '.join(summary.evidence_labels)}")
        st.markdown(f"**RAG** · {rag_label}")
        st.markdown(f"**Doğrulama** · {validation_label}")


def _render_analysis_qa(
    result: PredictionResult,
    classification: MatrixTypeClassification | None,
) -> None:
    with st.container(key="cy-analysis-qa"):
        st.html(result_header_html("Bu analiz hakkında sor", "07"))
        st.caption(
            "Yanıtlar yalnızca mevcut analiz kanıtına dayanır. Foundry Local "
            "tahminleri değiştiremez; açıklamalar bilgilendirme amaçlıdır ve "
            "matematiksel kanıt yerine geçmez."
        )
        try:
            FoundryLocalClient()
        except FoundryUnavailable:
            st.warning(
                "Foundry Local henüz yapılandırılmamış. `./setup.sh` veya "
                "`./scripts/setup_foundry_local.sh` çalıştırıldığında bu alan "
                f"{DEFAULT_FOUNDRY_CHAT_MODEL} ile etkinleşir."
            )
        else:
            st.html(
                status_pill_html(
                    "Foundry Local yapılandırması hazır · "
                    f"{DEFAULT_FOUNDRY_CHAT_MODEL}",
                    tone="positive",
                )
            )
            st.caption(
                "Yerel servis erişimi, soru gönderildiğinde yeniden kontrol edilir."
            )
        history: list[AnalysisQATurn] = st.session_state.setdefault(
            ANALYSIS_QA_HISTORY_KEY,
            [],
        )
        for turn_index, turn in enumerate(history):
            with st.chat_message("user"):
                st.write(turn.question)
            with st.chat_message("assistant"):
                st.write(turn.answer)
                st.caption("Kaynak · Foundry Local")
                if turn.reasoning_summary is not None:
                    _render_reasoning_summary(turn.reasoning_summary, turn_index)
                if turn.references:
                    with st.expander("Bilimsel RAG kaynakları"):
                        for reference in turn.references:
                            st.markdown(
                                f"- [{reference.title}]({reference.url}) · "
                                f"{reference.section}"
                            )

        with st.form("cy-analysis-question-form", clear_on_submit=True):
            question = st.text_input(
                "Bu analiz hakkındaki sorun",
                max_chars=MAX_QUESTION_LENGTH,
                placeholder="Örn. Top-K sonuçları ne anlama geliyor?",
            )
            submitted = st.form_submit_button(
                "Foundry Local'a sor",
                width="stretch",
            )
        if submitted:
            try:
                with st.spinner("Foundry Local analiz kanıtını inceliyor…"):
                    outcome = ask_analysis_question(
                        result,
                        classification,
                        question,
                        history=history,
                    )
            except ValueError as exc:
                st.warning(str(exc))
            else:
                if outcome.answer is None:
                    st.warning(
                        outcome.error
                        or "Foundry Local güvenli bir yanıt üretemedi."
                    )
                else:
                    history.append(
                        AnalysisQATurn(
                            question=question.strip(),
                            answer=outcome.answer,
                            references=outcome.references,
                            reasoning_summary=outcome.reasoning_summary,
                        )
                    )
                    st.session_state[ANALYSIS_QA_HISTORY_KEY] = history[
                        -MAX_STORED_QA_TURNS:
                    ]
                    st.rerun()

        if history and st.button(
            "Soruları temizle",
            key="cy-clear-analysis-questions",
        ):
            st.session_state[ANALYSIS_QA_HISTORY_KEY] = []
            st.rerun()


st.set_page_config(page_title="CY-Scout", layout="wide")
inject_global_styles()

with st.container(key="cy-prediction-shell"):
    st.title("CY-Scout")
    st.caption(
        "Konfigürasyon matrisi doğrulaması ve model destekli Hodge sayısı keşfi."
    )

result: PredictionResult | None = st.session_state.get(ANALYSIS_RESULT_KEY)
matrix_classification: MatrixTypeClassification | None = st.session_state.get(
    ANALYSIS_CLASSIFICATION_KEY
)
st.session_state.setdefault(MATRIX_INPUT_KEY, DEFAULT_MATRIX_TEXT)
with st.container(key="cy-input-workspace"):
    st.html(result_header_html("Konfigürasyon matrisi", "GİRİŞ"))
    landscape_handoff = st.session_state.get(LANDSCAPE_HANDOFF_KEY)
    if isinstance(landscape_handoff, LandscapeHandoff):
        st.info(
            f"Landscape’den CICY {landscape_handoff.cicy_id} seçildi "
            f"(h11={landscape_handoff.h11}, h21={landscape_handoff.h21}; "
            f"matris boyutu {landscape_handoff.matrix_shape[0]} × "
            f"{landscape_handoff.matrix_shape[1]}). Model paketi tam "
            "konfigürasyon değerlerini içermediği için matris otomatik "
            "doldurulamadı; analiz etmek istediğin matrisi aşağıya gir."
        )
    with st.container(key="cy-matrix-presets"):
        st.markdown("**Örnekle başla**")
        st.caption(
            "Doğrulanmış bir CICY örneğini giriş alanına aktar; analiz yalnızca "
            "sen başlattığında çalışır."
        )
        preset_columns = st.columns(len(QUICK_MATRIX_PRESET_IDS))
        for preset_column, preset_id in zip(
            preset_columns,
            QUICK_MATRIX_PRESET_IDS,
            strict=True,
        ):
            preset = matrix_preset(preset_id)
            with preset_column:
                if st.button(
                    preset.label,
                    key=f"cy-use-preset-{preset.preset_id}",
                    width="stretch",
                ):
                    st.session_state[MATRIX_INPUT_KEY] = preset.matrix_text
                    st.session_state[LANDSCAPE_HANDOFF_KEY] = None

        with st.expander("Tüm doğrulanmış örnekler"):
            preset_options = {
                preset.preset_id: preset for preset in VERIFIED_MATRIX_PRESETS
            }
            selected_preset_id = st.selectbox(
                "Örnek matris",
                options=list(preset_options),
                format_func=lambda preset_id: preset_options[preset_id].label,
                key=MATRIX_PRESET_SELECT_KEY,
            )
            if st.button(
                "Seçili örneği kullan",
                key="cy-use-selected-preset",
                width="stretch",
            ):
                st.session_state[MATRIX_INPUT_KEY] = preset_options[
                    selected_preset_id
                ].matrix_text
                st.session_state[LANDSCAPE_HANDOFF_KEY] = None

        st.caption(
            "Giriş biçimi · JSON listesi kullan veya her satırı boşluklarla ayır. "
            "Örnek: [[3,0,1],[0,3,1]]"
        )
    matrix_text = st.text_area(
        "Matris girişi",
        key=MATRIX_INPUT_KEY,
        height=170,
    )
    explanation_column, top_k_column = st.columns([1, 1])
    with explanation_column:
        include_explanation = st.checkbox("Açıklamayı dahil et", value=True)
    with top_k_column:
        top_k = st.slider(
            "Sonuç sayısı (Top-K / komşular)",
            min_value=1,
            max_value=10,
            value=3,
        )

    results_are_stale = result is not None and matrix_input_changed(
        matrix_text,
        st.session_state.get(ANALYZED_MATRIX_INPUT_KEY),
    )
    if results_are_stale:
        st.info(
            "Matris değiştirildi. Güncel sonuçları görmek için yeniden analiz et."
        )

    analyze_button_label = "Yeniden analiz et" if results_are_stale else "Analiz et"
    if st.button(analyze_button_label, type="primary", width="stretch"):
        st.session_state[LANDSCAPE_HANDOFF_KEY] = None
        result = None
        matrix_classification = None
        st.session_state[ANALYSIS_RESULT_KEY] = None
        st.session_state[ANALYSIS_CLASSIFICATION_KEY] = None
        st.session_state[ANALYSIS_QA_HISTORY_KEY] = []
        with st.status("Geometry is being analyzed…", expanded=False) as status:
            try:
                matrix = parse_matrix_text(matrix_text)
                matrix_classification = classify_cicy_matrix(matrix)
                result = predict(
                    matrix,
                    include_explanation=include_explanation,
                    top_k=top_k,
                    include_landscape_position=True,
                )
            except ValueError as exc:
                status.update(label="Analysis could not be completed.", state="error")
                st.error(str(exc))
            else:
                st.session_state[ANALYSIS_RESULT_KEY] = result
                st.session_state[ANALYSIS_CLASSIFICATION_KEY] = (
                    matrix_classification
                )
                st.session_state[ANALYZED_MATRIX_INPUT_KEY] = matrix_text
                results_are_stale = False
                status.update(label="Analysis is ready.", state="complete")

if result is not None and not results_are_stale:
    with st.container(key="cy-analysis-results"):
        with st.container(key="cy-result-validation"):
            st.html(result_header_html("Validation", "01"))
            if result.valid:
                st.html(status_pill_html("Valid configuration", tone="positive"))
            else:
                st.html(status_pill_html("Invalid configuration", tone="danger"))
            validation_columns = st.columns(2)
            with validation_columns[0]:
                st.html(
                    metric_row_html(
                        "Ambient dimensions",
                        str(result.validation.ambient_dimensions),
                    )
                )
            with validation_columns[1]:
                st.html(
                    metric_row_html(
                        "Complex dimension",
                        str(result.validation.complex_dimension),
                    )
                )

        if matrix_classification is not None:
            with st.container(key="cy-result-matrix-type"):
                st.html(result_header_html("Matris sınıflandırması", "02"))
                st.html(matrix_type_card_html(matrix_classification))

        if result.h11 and result.h21:
            with st.container(key="cy-result-predictions"):
                st.html(result_header_html("Tahminler", "03"))
                h11_column, h21_column, euler_column = st.columns(3)
                with h11_column:
                    st.html(metric_row_html("h11", result.h11.prediction))
                with h21_column:
                    st.html(metric_row_html("h21", result.h21.prediction))
                with euler_column:
                    st.html(metric_row_html("Euler", str(result.euler)))

                h11_confidence, h21_confidence = st.columns(2)
                with h11_confidence:
                    st.html(
                        confidence_bar_html(
                            "h11 model güveni",
                            result.h11.confidence,
                        )
                    )
                with h21_confidence:
                    st.html(
                        confidence_bar_html(
                            "h21 model güveni",
                            result.h21.confidence,
                        )
                    )

                with st.container(key="cy-top-k-results"):
                    h11_top_k_column, h21_top_k_column = st.columns(2)
                    with h11_top_k_column:
                        st.html(
                            top_k_card_html(
                                "h11",
                                result.h11.prediction,
                                [
                                    (candidate.value, candidate.probability)
                                    for candidate in result.h11.top_k
                                ],
                            )
                        )
                    with h21_top_k_column:
                        st.html(
                            top_k_card_html(
                                "h21",
                                result.h21.prediction,
                                [
                                    (candidate.value, candidate.probability)
                                    for candidate in result.h21.top_k
                                ],
                            )
                        )

            if result.landscape_position is not None:
                with st.container(key="cy-query-landscape"):
                    st.html(result_header_html("3B Landscape konumu", "04"))
                    st.caption(
                        "Model embeddinginin 3B PCA projeksiyonu; fiziksel uzay, "
                        "modül uzayı veya matematiksel kanıt değildir."
                    )
                    try:
                        landscape_path = Path(DEFAULT_MODEL_PATH).expanduser()
                        landscape_stat = landscape_path.stat()
                        catalog_frame = _load_prediction_catalog(
                            str(landscape_path.resolve()),
                            landscape_stat.st_mtime_ns,
                            landscape_stat.st_size,
                        )
                        query_point = LandscapeQueryPoint(
                            position=result.landscape_position,
                            h11=result.h11.prediction,
                            h21=result.h21.prediction,
                            euler=result.euler,
                        )
                        figure = build_landscape_figure(
                            catalog_frame,
                            color_by="h11",
                            query_point=query_point,
                            query_neighbors=result.landscape_neighbors,
                            query_familiarity=result.landscape_familiarity,
                            query_catalog_match=result.landscape_catalog_match,
                        )
                        st.plotly_chart(
                            figure,
                            key="cy-query-landscape-plot",
                            width="stretch",
                            height=720,
                            config={"displaylogo": False, "scrollZoom": True},
                        )
                    except Exception as exc:
                        st.warning(f"3B Landscape görselleştirilemedi: {exc}")

                    familiarity = result.landscape_familiarity
                    if familiarity is not None and familiarity.label == "outside":
                        st.warning(
                            "Bu matris p99 referans uzaklığı eşiğinin dışında; "
                            "ML tahmini ek dikkatle yorumlanmalıdır."
                        )

                    if result.landscape_neighbors:
                        st.html(result_header_html("En yakın CICY kayıtları"))
                        st.caption(
                            "Modelin 192 boyutlu ölçeklenmiş özellik uzayındaki "
                            "Öklid uzaklığıdır; benzerlik sinyalidir, geometrik "
                            "veya matematiksel kanıt değildir."
                        )
                        st.dataframe(
                            [
                                {
                                    "Sıra": rank,
                                    "CICY ID": neighbor.cicy_id,
                                    "h11": neighbor.h11,
                                    "h21": neighbor.h21,
                                    "Euler": neighbor.euler,
                                    "Özellik uzayı uzaklığı": neighbor.distance,
                                }
                                for rank, neighbor in enumerate(
                                    result.landscape_neighbors,
                                    start=1,
                                )
                            ],
                            hide_index=True,
                            width="stretch",
                            column_config={
                                "Özellik uzayı uzaklığı": st.column_config.NumberColumn(
                                    format="%.6f"
                                )
                            },
                        )
            elif result.landscape_warning:
                with st.container(key="cy-query-landscape"):
                    st.html(result_header_html("3B Landscape konumu", "04"))
                    st.warning(result.landscape_warning)

        if result.nearest_examples:
            with st.container(key="cy-result-neighbors"):
                st.html(result_header_html("En yakın örnekler", "05"))
                st.dataframe(
                    [example.model_dump() for example in result.nearest_examples],
                    hide_index=True,
                    width="stretch",
                )

        if result.explanation:
            with st.container(key="cy-result-explanation"):
                st.html(result_header_html("Açıklama", "06"))
                if result.explanation_source is not None:
                    st.html(
                        status_pill_html(
                            "Açıklama kaynağı · Deterministik açıklama",
                            tone="neutral",
                        )
                    )
                st.html(
                    explanation_cards_html(
                        build_explanation_sections(result, matrix_classification)
                    )
                )
                st.markdown("#### Teknik açıklama")
                st.write(result.explanation)

        if result.valid and result.explanation:
            _render_analysis_qa(result, matrix_classification)

        if result.warnings:
            for warning in result.warnings:
                st.warning(warning)
