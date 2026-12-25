"""Streamlit entry point. Run from an installed checkout (see README)."""

import streamlit as st

from steamlensai.config.app_config import STREAMLIT_PAGE_CONFIG
from steamlensai.ui.results_tab import render_results_tab
from steamlensai.ui.sidebar import render_sidebar, render_timing_metrics
from steamlensai.ui.summarize_tab import render_summarize_tab
from steamlensai.ui.upload_tab import render_upload_tab


def main():
    st.set_page_config(**STREAMLIT_PAGE_CONFIG)
    st.title("SteamLensAI")
    st.write("Explore what players love and dislike about each game, grouped by theme.")
    themes = render_sidebar()
    upload, summarize, results = st.tabs(["Upload & Process", "Summarize", "Results"])
    with upload:
        render_upload_tab(themes)
    with summarize:
        render_summarize_tab()
    with results:
        render_results_tab()
    render_timing_metrics()


if __name__ == "__main__":
    main()
