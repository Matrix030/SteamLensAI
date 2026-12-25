"""Application defaults and local worker profiles."""

from contextlib import suppress
from pathlib import Path

import psutil
import torch

STREAMLIT_PAGE_CONFIG = {
    "page_title": "SteamLensAI",
    "layout": "wide",
    "initial_sidebar_state": "expanded",
}

DEFAULT_THEME_FILE = Path(__file__).with_name("game_themes.json")
OUTPUT_CSV_DIR = Path("artifacts/outputs")
DEFAULT_OUTPUT_PATH = OUTPUT_CSV_DIR / "sentiment_summaries.csv"
DEFAULT_INTERIM_PATH = OUTPUT_CSV_DIR / "sentiment_report.csv"

SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
DEFAULT_LANGUAGE = "english"
POTENTIAL_NAME_FIELDS = ["name", "game_name", "title", "short_description", "about_the_game"]
PARQUET_COLUMNS = ["steam_appid", "review", "review_language", "voted_up"]


def processing_config(ram_gb: float, vram_gb: float) -> dict:
    if ram_gb >= 32:
        workers, memory, use_gpu = 4, "4GB", vram_gb >= 8
    elif ram_gb >= 16:
        workers, memory, use_gpu = 4, "3.5GB", vram_gb >= 4
    else:
        workers, memory, use_gpu = 2, "3GB", False
    return {
        "n_workers": 0 if use_gpu else workers,
        "memory_per_worker": memory,
        "chunk_size": 2048,
        "use_gpu": use_gpu,
    }


def summarization_config(ram_gb: float, vram_gb: float) -> dict:
    if ram_gb >= 30 and vram_gb >= 15.5:
        minimum, maximum = 80, 300
    elif ram_gb >= 16:
        minimum, maximum = 60, 200
    else:
        minimum, maximum = 40, 150
    return {
        "worker_count": 0 if vram_gb else 1,
        "memory_per_worker": "6GB" if ram_gb >= 16 else "4GB",
        "model_name": "sshleifer/distilbart-cnn-12-6",
        "batch_size": 8 if vram_gb >= 12 else 2,
        "input_tokens": 1024,
        "max_summary_length": maximum,
        "min_summary_length": minimum,
        "num_beams": 2,
    }


SYSTEM_MEMORY_GB = psutil.virtual_memory().total / 1024**3
CPU_COUNT = psutil.cpu_count(logical=False) or psutil.cpu_count()
GPU_MEMORY_GB = 0.0
if torch.cuda.is_available():
    with suppress(RuntimeError):
        GPU_MEMORY_GB = torch.cuda.get_device_properties(0).total_memory / 1024**3

PROCESSING_CONFIG = processing_config(SYSTEM_MEMORY_GB, GPU_MEMORY_GB)
HARDWARE_CONFIG = summarization_config(SYSTEM_MEMORY_GB, GPU_MEMORY_GB)


def display_system_config(config) -> str:
    return f"""
    **System configuration**
    - RAM: {SYSTEM_MEMORY_GB:.1f} GB
    - CPU cores: {CPU_COUNT}
    - GPU memory: {GPU_MEMORY_GB:.1f} GB
    - Execution: {str(config["n_workers"]) + " Dask workers" if config["n_workers"] else "Direct"}
    - Chunk size: {config["chunk_size"]:,} reviews
    """
