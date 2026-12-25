"""Reproducible local benchmark: python -m steamlensai.benchmark --help."""

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
import threading
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .config.app_config import (
    DEFAULT_THEME_FILE,
    HARDWARE_CONFIG,
    PROCESSING_CONFIG,
    SENTENCE_TRANSFORMER_MODEL,
)
from .core.process_files import topic_report
from .core.summarize_processor import summary_report
from .data.data_loader import extract_appid_and_name_from_parquet, iter_reviews, parse_themes


def sample_resources(stop, samples):
    gpu = shutil.which("nvidia-smi") if torch.cuda.is_available() else None
    while not stop.is_set():
        memory = psutil.virtual_memory()
        samples["ram"].append((memory.total - memory.available) / 2**30)
        if gpu:
            try:
                data = subprocess.check_output(
                    [
                        gpu,
                        "-i",
                        "0",
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    timeout=3,
                    text=True,
                )
                used, utilization = map(int, data.split(","))
                samples["vram"].append(used)
                samples["gpu"].append(utilization)
            except (OSError, ValueError, subprocess.SubprocessError):
                gpu = None
        stop.wait(0.4)


def measure(stage, run, workers, rows, function, *args):
    samples = {"ram": [], "vram": [], "gpu": []}
    stop = threading.Event()
    monitor = threading.Thread(target=sample_resources, args=(stop, samples))
    monitor.start()
    start = perf_counter()
    try:
        result = function(*args)
    finally:
        elapsed = perf_counter() - start
        stop.set()
        monitor.join()
    print(
        json.dumps(
            {
                "stage": stage,
                "run": run,
                "workers": workers,
                "reviews": rows,
                "seconds": round(elapsed, 3),
                "reviews_per_second": round(rows / elapsed, 1),
                "peak_system_ram_gib": round(max(samples["ram"], default=0), 2),
                "peak_vram_mib": max(samples["vram"], default=None),
                "avg_gpu_percent": round(sum(samples["gpu"]) / len(samples["gpu"]), 1)
                if samples["gpu"]
                else None,
            }
        ),
        flush=True,
    )
    return result


def benchmark(args, directory):
    themes = parse_themes(DEFAULT_THEME_FILE.read_bytes())
    app, _ = extract_appid_and_name_from_parquet(args.file)
    if app not in themes:
        raise ValueError("Game is missing from the bundled themes")
    texts, votes = next(iter_reviews(args.file, app, args.rows))
    path = Path(directory) / "sample.parquet"
    pq.write_table(
        pa.table(
            {
                "steam_appid": [app] * len(texts),
                "review_language": ["english"] * len(texts),
                "review": texts,
                "voted_up": votes,
            }
        ),
        path,
    )
    config = dict(PROCESSING_CONFIG, chunk_size=args.chunk_size)
    summary_config = dict(HARDWARE_CONFIG, num_beams=args.beams)
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                "transformers": version("transformers"),
                "distributed": version("distributed"),
                "embedder": SENTENCE_TRANSFORMER_MODEL,
                "topic_config": config,
                "summary_config": summary_config,
                "arguments": vars(args),
            }
        ),
        flush=True,
    )
    reference = None
    for run in range(1, args.repeat + 1):
        for workers in args.workers:
            report = measure(
                "topics",
                run,
                workers,
                len(texts),
                topic_report,
                [(str(path), app)],
                themes,
                dict(config, n_workers=workers),
            )
            if report["#Reviews"].sum() != len(texts):
                raise RuntimeError("Review count changed")
            if reference is None:
                reference = report
            elif not reference.equals(report):
                raise RuntimeError("Topic assignments or review ordering changed between runs")

    if args.summary_workers:
        sample = reference.copy()
        count = 0
        for column in ("Positive_Reviews", "Negative_Reviews"):
            sample[column] = sample[column].map(lambda items: sorted(items)[: args.per_sentiment])
            count += int(sample[column].map(len).sum())
        for run in range(1, args.repeat + 1):
            for workers in args.summary_workers:
                report = measure(
                    "summaries",
                    run,
                    workers,
                    count,
                    summary_report,
                    sample,
                    dict(summary_config, worker_count=workers),
                )
                if (
                    not report.index.equals(sample.index)
                    or report[["Positive_Summary", "Negative_Summary"]]
                    .isin(["Summary not available", ""])
                    .any()
                    .any()
                ):
                    raise RuntimeError("Incomplete summary report")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="demo/1966720.parquet")
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 1, 2, 4, 8])
    parser.add_argument("--summary-workers", type=int, nargs="*", default=[0, 1, 2, 4, 6])
    parser.add_argument("--per-sentiment", type=int, default=20)
    parser.add_argument(
        "--beams", type=int, choices=range(1, 7), default=HARDWARE_CONFIG["num_beams"]
    )
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if min(args.rows, args.chunk_size, args.per_sentiment, args.repeat) < 1:
        parser.error("Sample sizes and repeat count must be positive")
    with tempfile.TemporaryDirectory() as directory:
        benchmark(args, directory)


if __name__ == "__main__":
    main()
