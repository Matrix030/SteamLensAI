"""Schedule theme summaries and join worker results by original report index."""

import math
from typing import List, Optional, Tuple

import pandas as pd
import streamlit as st
from dask.distributed import as_completed

from ..config.app_config import DEFAULT_OUTPUT_PATH, HARDWARE_CONFIG
from .execution import inference_pool
from .summarization import process_partition


def _create_partitions(report: pd.DataFrame, workers: int) -> List[pd.DataFrame]:
    # Aim for two tasks per worker so shorter partitions can finish independently.
    size = max(1, math.ceil(len(report) / (2 * workers)))
    return [report.iloc[start : start + size].copy() for start in range(0, len(report), size)]


def _merge_summaries_with_report(
    final_report: pd.DataFrame, all_results: List[Tuple[int, str, str]]
) -> pd.DataFrame:
    summaries = pd.DataFrame(
        all_results, columns=["index", "Positive_Summary", "Negative_Summary"]
    ).set_index("index")
    return final_report.join(summaries).fillna(
        {"Positive_Summary": "Summary not available", "Negative_Summary": "Summary not available"}
    )


def summary_report(report, config, progress=None, dashboard=None):
    workers = config["worker_count"]
    inputs = report[["Positive_Reviews", "Negative_Reviews"]]
    # Small direct jobs can batch every theme together, including the last reduction level.
    if not workers and sum(inputs[col].map(len).sum() for col in inputs) <= 4096:
        partitions = [inputs]
    else:
        partitions = _create_partitions(inputs, max(1, workers))
    results = []
    with inference_pool(
        min(workers, len(partitions)), config["memory_per_worker"], dashboard
    ) as client:
        if client is None:
            completed = (process_partition(part, config) for part in partitions)
        else:
            futures = [
                client.submit(process_partition, part, config, pure=False) for part in partitions
            ]
            completed = (future.result() for future in as_completed(futures))
        for count, partition in enumerate(completed, start=1):
            results.extend(partition)
            if progress:
                progress(count / len(partitions))
    return _merge_summaries_with_report(report, results)


def summarize_report(final_report: pd.DataFrame) -> Optional[pd.DataFrame]:
    if final_report is None or final_report.empty:
        st.error("No report to summarize.")
        return None

    progress = st.progress(0.0)
    config = dict(
        HARDWARE_CONFIG,
        num_beams=st.session_state.get("summary_beams", HARDWARE_CONFIG["num_beams"]),
        worker_count=st.session_state.get("summary_workers", HARDWARE_CONFIG["worker_count"]),
    )
    try:
        report = summary_report(
            final_report,
            config,
            progress.progress,
            lambda link: st.markdown(f"[Open Dask dashboard]({link})"),
        )
    except Exception as exc:
        st.error(f"Summarization failed: {exc}")
        return None

    try:
        DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(DEFAULT_OUTPUT_PATH, index=False)
    except OSError as exc:
        st.warning(f"Could not save the CSV: {exc}. You can download it from Results.")
    return report
