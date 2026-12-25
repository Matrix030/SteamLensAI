from time import perf_counter

import streamlit as st

from ..core.summarize_processor import summarize_report
from ..utils.system_utils import format_time


def render_summarize_tab() -> None:
    st.header("Generate sentiment summaries")
    result = st.session_state.get("result")
    if not result:
        st.info("Process reviews in Upload & Process first.")
        return

    st.write("Generate separate summaries for positive and negative reviews in each theme.")
    if not st.button("Start Summarization"):
        return

    start = perf_counter()
    report = summarize_report(result["final_report"])
    if report is None:
        return
    elapsed = perf_counter() - start
    st.session_state.summary_time = elapsed
    st.session_state.summarized_report = report
    st.success(
        f"Summarized {len(report)} themes in {format_time(elapsed)}. Open Results to explore."
    )
    st.dataframe(report[["steam_appid", "Theme", "Positive_Summary", "Negative_Summary"]].head())
