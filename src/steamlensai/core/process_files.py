"""Stream reviews to inference workers and reduce topic IDs in upload order."""

import tempfile
from collections import defaultdict, deque
from itertools import chain
from pathlib import Path
from time import perf_counter

import pandas as pd
import streamlit as st

from ..config.app_config import DEFAULT_INTERIM_PATH, PROCESSING_CONFIG, display_system_config
from ..data.data_loader import Themes, extract_appid_and_name_from_parquet, iter_reviews
from .execution import inference_pool
from .topic_assignment import assign_topics


def _collect_valid_uploaded_files(uploaded_files, directory, themes, status):
    valid, skipped, names = [], [], {}
    for index, upload in enumerate(uploaded_files):
        path = Path(directory) / f"{index}.parquet"
        path.write_bytes(upload.getbuffer())
        try:
            app_id, name = extract_appid_and_name_from_parquet(str(path))
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            status.write(f"Skipping {upload.name}: {exc}")
            skipped.append((upload.name, None))
            continue
        if app_id not in themes:
            skipped.append((upload.name, app_id))
            continue
        valid.append((str(path), app_id, upload.name))
        if name:
            names[app_id] = name
    return valid, skipped, names


def _chunks(files, themes, size):
    for path, app_id in files:
        seeds = tuple(tuple(group) for group in themes[app_id].values())
        for reviews, votes in iter_reviews(path, app_id, size):
            yield app_id, seeds, reviews, votes


def _predictions(chunks, client, config):
    """Keep at most two batches per worker outstanding, including completed results."""
    pending = deque()
    for app_id, seeds, reviews, votes in chunks:
        if client is None:
            yield app_id, reviews, votes, assign_topics(reviews, seeds, config["use_gpu"])
            continue
        future = client.submit(assign_topics, reviews, seeds, config["use_gpu"], pure=False)
        pending.append((app_id, reviews, votes, future))
        if len(pending) >= 2 * config["n_workers"]:
            game, texts, likes, oldest = pending.popleft()
            yield game, texts, likes, oldest.result()
    for game, texts, likes, future in pending:
        yield game, texts, likes, future.result()


def _report(groups, themes):
    rows = []
    for (app_id, topic), (positive, negative) in sorted(groups.items()):
        count = len(positive) + len(negative)
        rows.append(
            {
                "steam_appid": app_id,
                "Theme": list(themes[app_id])[topic],
                "#Reviews": count,
                "Positive": len(positive),
                "Negative": len(negative),
                "LikeRatio": f"{len(positive) / count:.1%}",
                "DislikeRatio": f"{len(negative) / count:.1%}",
                "Positive_Reviews": positive,
                "Negative_Reviews": negative,
            }
        )
    return pd.DataFrame(rows)


def topic_report(files, themes: Themes, config, progress=None, dashboard=None):
    chunks = _chunks(files, themes, config["chunk_size"])
    first = next(chunks, None)
    if first is None:
        return pd.DataFrame()

    groups = defaultdict(lambda: ([], []))
    processed = 0
    with inference_pool(config["n_workers"], config["memory_per_worker"], dashboard) as client:
        batches = _predictions(chain([first], chunks), client, config)
        for app_id, texts, votes, labels in batches:
            if len(labels) != len(texts):
                raise ValueError("Expected one topic ID per review")
            for text, liked, label in zip(texts, votes, labels):
                groups[app_id, label][0 if liked else 1].append(text)
            processed += len(texts)
            if progress:
                progress(processed)
    return _report(groups, themes)


def process_uploaded_files(uploaded_files, game_themes_dict: Themes):
    start = perf_counter()
    config = dict(
        PROCESSING_CONFIG,
        n_workers=st.session_state.get("topic_workers", PROCESSING_CONFIG["n_workers"]),
    )
    st.info(display_system_config(config))
    status = st.empty()
    try:
        with tempfile.TemporaryDirectory() as directory:
            files, skipped, names = _collect_valid_uploaded_files(
                uploaded_files, directory, game_themes_dict, status
            )
            if not files:
                st.error("No valid files for the configured games.")
                return None
            report = topic_report(
                [(path, app) for path, app, _ in files],
                game_themes_dict,
                config,
                progress=lambda rows: status.write(f"Processed {rows:,} English reviews"),
                dashboard=lambda link: st.markdown(f"[Open Dask dashboard]({link})"),
            )
    except Exception as exc:
        st.error(f"Processing failed: {exc}")
        return None
    if report.empty:
        st.warning("No English reviews found for the configured games.")
        return None
    try:
        DEFAULT_INTERIM_PATH.parent.mkdir(parents=True, exist_ok=True)
        report.to_csv(DEFAULT_INTERIM_PATH, index=False)
    except OSError as exc:
        st.warning(f"Could not save CSV: {exc}. Download it from Results.")

    elapsed = perf_counter() - start
    count = int(report["#Reviews"].sum())
    st.success(f"Processed {count:,} reviews in {elapsed:.2f}s ({count / elapsed:,.0f} reviews/s)")
    return {
        "final_report": report,
        "valid_files": [(name, app) for _, app, name in files],
        "skipped_files": skipped,
        "game_name_mapping": names,
        "processing_time": elapsed,
        "total_rows": count,
    }
