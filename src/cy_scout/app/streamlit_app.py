"""Explicit Streamlit navigation with stable, branded page labels."""

from __future__ import annotations

import streamlit as st

analysis_page = st.Page(
    "analysis_page.py",
    title="CY-Scout",
    default=True,
)
landscape_page = st.Page(
    "pages/1_CICY_Landscape.py",
    title="CICY Landscape",
)

navigation = st.navigation([analysis_page, landscape_page], position="sidebar")
navigation.run()
