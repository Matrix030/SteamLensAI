import streamlit as st

from ..core.process_files import process_uploaded_files
from ..data.data_loader import Themes


def render_upload_tab(themes: Themes) -> None:
    st.header("Upload and process reviews")
    st.write(
        "Use one Parquet file per game. Only English reviews for configured games are included."
    )
    files = st.file_uploader("Steam reviews", type=["parquet"], accept_multiple_files=True)
    if not st.button("Start Processing", disabled=not files or not themes):
        return

    result = process_uploaded_files(files, themes)
    if not result:
        return

    st.session_state.result = result
    st.session_state.pop("summarized_report", None)
    st.session_state.pop("summary_time", None)
    st.write(
        f"Processed {len(result['valid_files'])} files. Skipped {len(result['skipped_files'])}."
    )
    if result["skipped_files"]:
        with st.expander("Skipped files"):
            for name, app_id in result["skipped_files"]:
                st.write(f"{name} (App ID: {app_id or 'Unknown'})")
    with st.expander("Preview report"):
        st.dataframe(
            result["final_report"].drop(columns=["Positive_Reviews", "Negative_Reviews"]).head(10)
        )
    st.info("Open Summarize to generate summaries, or Results to explore reviews.")
