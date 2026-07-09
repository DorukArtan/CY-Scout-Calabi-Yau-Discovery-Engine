from __future__ import annotations

import streamlit as st

from cy_scout.domain.matrix_io import parse_matrix_text
from cy_scout.models.predict import predict

st.set_page_config(page_title="CY-Scout")
st.title("CY-Scout")

matrix_text = st.text_area("Matrix input", value="[[3,0,1],[0,3,1]]")
include_explanation = st.checkbox("Include explanation", value=True)
top_k = st.slider("Top K", min_value=1, max_value=10, value=3)

if st.button("Analyze"):
    try:
        matrix = parse_matrix_text(matrix_text)
        result = predict(matrix, include_explanation=include_explanation, top_k=top_k)
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.subheader("Validation")
        st.write("Valid:", result.valid)
        st.write("Ambient dimensions:", result.validation.ambient_dimensions)
        st.write("Complex dimension:", result.validation.complex_dimension)
        if result.h11 and result.h21:
            st.subheader("Predictions")
            st.write("h11:", result.h11.prediction)
            st.write("h21:", result.h21.prediction)
            st.write("Euler:", result.euler)
            st.write("h11 confidence:", result.h11.confidence)
            st.write("h21 confidence:", result.h21.confidence)
        if result.nearest_examples:
            st.subheader("Nearest examples")
            st.dataframe([example.model_dump() for example in result.nearest_examples])
        if result.explanation:
            st.subheader("Explanation")
            st.write(result.explanation)
        if result.warnings:
            st.warning(
                "Train in Google Colab with `notebooks/02_colab_train_baseline_model.ipynb`, "
                "then copy artifacts to `artifacts/models/` and `artifacts/indexes/`."
            )
            for warning in result.warnings:
                st.write(warning)
