import streamlit as st

from ..config.app_config import DEFAULT_THEME_FILE, HARDWARE_CONFIG, PROCESSING_CONFIG
from ..data.data_loader import Themes, parse_themes
from ..utils.system_utils import format_time


def render_sidebar() -> Themes:
    st.sidebar.header("Configuration")
    with st.sidebar.expander("Execution settings"):
        st.slider(
            "Summary beams",
            1,
            6,
            HARDWARE_CONFIG["num_beams"],
            key="summary_beams",
            help="More beams explore more candidate summaries and require more time and memory.",
        )
        st.caption("0 runs directly. Each Dask worker loads another copy of the model.")
        st.number_input("Topic workers", 0, 8, PROCESSING_CONFIG["n_workers"], key="topic_workers")
        st.number_input(
            "Summary workers", 0, 6, HARDWARE_CONFIG["worker_count"], key="summary_workers"
        )
    upload = st.sidebar.file_uploader(
        "Custom themes (JSON)", type=["json"], help="Overrides the bundled themes for this session."
    )
    try:
        themes = parse_themes(upload.getvalue() if upload else DEFAULT_THEME_FILE.read_bytes())
    except (OSError, ValueError) as exc:
        st.sidebar.error(f"Could not load themes: {exc}")
        return {}
    st.sidebar.caption(f"Themes loaded for {len(themes)} games")
    return themes


def render_timing_metrics() -> None:
    result = st.session_state.get("result")
    if not result:
        return
    elapsed = result["processing_time"]
    st.sidebar.header("Execution time")
    st.sidebar.markdown(f"**Processing:** {format_time(elapsed)}")
    if "summary_time" in st.session_state:
        summary_time = st.session_state.summary_time
        st.sidebar.markdown(f"**Summarization:** {format_time(summary_time)}")
        st.sidebar.markdown(f"**Total:** {format_time(elapsed + summary_time)}")
