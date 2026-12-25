from typing import List

import pandas as pd
import streamlit as st


def render_results_tab() -> None:
    st.header("Sentiment analysis results")
    result = st.session_state.get("result")
    if not result:
        st.info("Process reviews in Upload & Process first.")
        return

    report = st.session_state.get("summarized_report", result["final_report"])
    names = result["game_name_mapping"]

    def game_label(app_id):
        return f"{app_id} - {names[app_id]}" if names.get(app_id) else str(app_id)

    app_id = st.selectbox(
        "Select Game", sorted(report["steam_appid"].unique()), format_func=game_label
    )
    game = report.loc[report["steam_appid"] == app_id].set_index("Theme")
    theme = st.selectbox("Select Theme", game.index)
    row = game.loc[theme]

    total, positive, negative = st.columns(3)
    total.metric("Total Reviews", row["#Reviews"])
    positive.metric("Positive Reviews", f"{row['Positive']} ({row['LikeRatio']})")
    negative.metric("Negative Reviews", f"{row['Negative']} ({row['DislikeRatio']})")

    summarized = "Positive_Summary" in report
    if summarized:
        st.subheader("What players love")
        st.success(row["Positive_Summary"])
        st.subheader("What players dislike")
        st.error(row["Negative_Summary"])
    else:
        st.info("Open Summarize to generate summaries for each theme.")

    left, right = st.columns(2)
    with left:
        render_review_samples(row["Positive_Reviews"], "Positive")
    with right:
        render_review_samples(row["Negative_Reviews"], "Negative")

    st.subheader("Download reports")
    if summarized:
        download(report, "Full sentiment report", "sentiment_report")
        download(
            report.drop(columns=["Positive_Reviews", "Negative_Reviews"]),
            "Simplified report",
            "sentiment_summary",
        )
    else:
        download(report, "Basic sentiment report", "basic_sentiment_report")


def render_review_samples(reviews: List[str], sentiment: str) -> None:
    st.subheader(f"Sample {sentiment.lower()} reviews")
    if not reviews:
        st.write("No reviews available.")
        return
    with st.expander(f"Show {min(5, len(reviews))} reviews"):
        for index, review in enumerate(reviews[:5], 1):
            st.write(f"**Review {index}**")
            st.text(review[:300] + ("..." if len(review) > 300 else ""))


def download(report: pd.DataFrame, label: str, filename: str) -> None:
    st.download_button(
        label=f"{label} (CSV)",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name=f"steamLensAI_{filename}.csv",
        mime="text/csv",
    )
