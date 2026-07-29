from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from cy_scout.app.landscape_plot import LandscapeQueryPoint, build_landscape_figure
from cy_scout.app.ui import (
    confidence_bar_html,
    inject_global_styles,
    matrix_type_card_html,
    metric_row_html,
    result_header_html,
    status_pill_html,
    top_k_card_html,
)
from cy_scout.config import DEFAULT_MODEL_PATH
from cy_scout.domain.matrix_io import parse_matrix_text
from cy_scout.domain.matrix_type import (
    MatrixTypeClassification,
    classify_cicy_matrix,
)
from cy_scout.foundry.qa import (
    MAX_QUESTION_LENGTH,
    AnalysisQATurn,
    ask_analysis_question,
)
from cy_scout.landscape import build_catalog_frame, load_v4_landscape_bundle
from cy_scout.models.predict import predict
from cy_scout.schemas import PredictionResult

ANALYSIS_RESULT_KEY = "cy_analysis_result"
ANALYSIS_CLASSIFICATION_KEY = "cy_analysis_classification"
ANALYSIS_QA_HISTORY_KEY = "cy_analysis_qa_history"
MAX_STORED_QA_TURNS = 12


@st.cache_resource(show_spinner="3B CICY kataloğu hazırlanıyor…")
def _load_prediction_catalog(path: str, mtime_ns: int, size: int) -> pd.DataFrame:
    del mtime_ns, size
    return build_catalog_frame(load_v4_landscape_bundle(path))


def _render_analysis_qa(
    result: PredictionResult,
    classification: MatrixTypeClassification | None,
) -> None:
    with st.container(key="cy-analysis-qa"):
        st.html(result_header_html("Ask about this analysis", "07"))
        st.caption(
            "Questions are answered only from this analysis's verified evidence. "
            "Foundry Local cannot change predictions or provide mathematical proof."
        )
        history: list[AnalysisQATurn] = st.session_state.setdefault(
            ANALYSIS_QA_HISTORY_KEY,
            [],
        )
        for turn in history:
            with st.chat_message("user"):
                st.write(turn.question)
            with st.chat_message("assistant"):
                st.write(turn.answer)
                st.caption("Source · Foundry Local")

        with st.form("cy-analysis-question-form", clear_on_submit=True):
            question = st.text_input(
                "Question about this analysis",
                max_chars=MAX_QUESTION_LENGTH,
                placeholder="Örn. Top-K sonuçları ne anlama geliyor?",
            )
            submitted = st.form_submit_button(
                "Ask Foundry Local",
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
                        )
                    )
                    st.session_state[ANALYSIS_QA_HISTORY_KEY] = history[
                        -MAX_STORED_QA_TURNS:
                    ]
                    st.rerun()

        if history and st.button(
            "Clear questions",
            key="cy-clear-analysis-questions",
        ):
            st.session_state[ANALYSIS_QA_HISTORY_KEY] = []
            st.rerun()


st.set_page_config(page_title="CY-Scout", layout="wide")
inject_global_styles()

with st.container(key="cy-prediction-shell"):
    st.title("CY-Scout")
    st.caption(
        "Configuration-matrix validation and model-assisted Hodge number exploration."
    )

result: PredictionResult | None = st.session_state.get(ANALYSIS_RESULT_KEY)
matrix_classification: MatrixTypeClassification | None = st.session_state.get(
    ANALYSIS_CLASSIFICATION_KEY
)
with st.container(key="cy-input-workspace"):
    st.html(result_header_html("Configuration matrix", "INPUT"))
    matrix_text = st.text_area(
        "Matrix input",
        value="[[3,0,1],[0,3,1]]",
        height=170,
    )
    explanation_column, top_k_column = st.columns([1, 1])
    with explanation_column:
        include_explanation = st.checkbox("Include explanation", value=True)
    with top_k_column:
        top_k = st.slider(
            "Result count (Top K / neighbors)",
            min_value=1,
            max_value=10,
            value=3,
        )

    if st.button("Analyze", type="primary", width="stretch"):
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
                status.update(label="Analysis is ready.", state="complete")

if result is not None:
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
                st.html(result_header_html("Matrix classification", "02"))
                st.html(matrix_type_card_html(matrix_classification))

        if result.h11 and result.h21:
            with st.container(key="cy-result-predictions"):
                st.html(result_header_html("Predictions", "03"))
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
                            "h11 confidence",
                            result.h11.confidence,
                        )
                    )
                with h21_confidence:
                    st.html(
                        confidence_bar_html(
                            "h21 confidence",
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
                    st.html(result_header_html("3D Landscape Position", "04"))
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
                        st.warning(f"3B landscape could not be rendered: {exc}")

                    familiarity = result.landscape_familiarity
                    if familiarity is not None:
                        familiarity_label, familiarity_tone = {
                            "familiar": ("Familiar", "positive"),
                            "edge": ("Edge of familiar range", "warning"),
                            "outside": ("Outside familiar range", "danger"),
                        }[familiarity.label]
                        st.html(
                            status_pill_html(
                                f"Embedding familiarity · {familiarity_label}",
                                tone=familiarity_tone,
                            )
                        )
                        st.caption(
                            f"Nearest 192D distance: "
                            f"{familiarity.nearest_distance:.6f} · "
                            f"p90: {familiarity.p90_distance:.6f} · "
                            f"p99: {familiarity.p99_distance:.6f}. "
                            "This is a heuristic model-familiarity signal, "
                            "not mathematical validity."
                        )
                        if familiarity.label == "outside":
                            st.warning(
                                "This matrix lies beyond the p99 reference-distance "
                                "threshold, so its ML prediction should be treated "
                                "with additional caution."
                            )

                    catalog_match = result.landscape_catalog_match
                    if catalog_match is not None:
                        st.html(
                            status_pill_html(
                                "Near-exact catalog embedding match · "
                                f"CICY {catalog_match.cicy_id}",
                                tone="positive",
                            )
                        )
                        st.caption(
                            f"Embedding distance: {catalog_match.distance:.6f}. "
                            "This float32-scale embedding match does not establish "
                            "configuration-matrix identity or mathematical equivalence."
                        )

                    if result.landscape_neighbors:
                        st.html(result_header_html("Nearest CICY records"))
                        st.caption(
                            "Euclidean distance in the model's 192-dimensional "
                            "scaled embedding; it is a similarity signal, not a "
                            "geometric or mathematical proof."
                        )
                        st.dataframe(
                            [
                                {
                                    "Rank": rank,
                                    "CICY ID": neighbor.cicy_id,
                                    "h11": neighbor.h11,
                                    "h21": neighbor.h21,
                                    "Euler": neighbor.euler,
                                    "Embedding distance": neighbor.distance,
                                }
                                for rank, neighbor in enumerate(
                                    result.landscape_neighbors,
                                    start=1,
                                )
                            ],
                            hide_index=True,
                            width="stretch",
                            column_config={
                                "Embedding distance": st.column_config.NumberColumn(
                                    format="%.6f"
                                )
                            },
                        )
            elif result.landscape_warning:
                with st.container(key="cy-query-landscape"):
                    st.html(result_header_html("3D Landscape Position", "04"))
                    st.warning(result.landscape_warning)

        if result.nearest_examples:
            with st.container(key="cy-result-neighbors"):
                st.html(result_header_html("Nearest examples", "05"))
                st.dataframe(
                    [example.model_dump() for example in result.nearest_examples],
                    hide_index=True,
                    width="stretch",
                )

        if result.explanation:
            with st.container(key="cy-result-explanation"):
                st.html(result_header_html("Explanation", "06"))
                if result.explanation_source is not None:
                    explanation_label, explanation_tone = {
                        "foundry_local": (
                            "Explanation source · Foundry Local",
                            "positive",
                        ),
                        "deterministic": (
                            "Explanation source · Deterministic fallback",
                            "neutral",
                        ),
                    }[result.explanation_source]
                    st.html(
                        status_pill_html(
                            explanation_label,
                            tone=explanation_tone,
                        )
                    )
                st.write(result.explanation)

        if result.explanation_source == "foundry_local":
            _render_analysis_qa(result, matrix_classification)

        if result.warnings:
            for warning in result.warnings:
                st.warning(warning)
