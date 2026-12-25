#!/usr/bin/env python3


from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline


def prepare_partition(start_idx: int, end_idx: int, final_report: pd.DataFrame) -> pd.DataFrame:

    return final_report.iloc[start_idx:end_idx].copy()


# Worker-local cache to avoid reloading model/tokenizer for every partition task.
_SUMMARIZER_CACHE: Dict[Tuple[str, str], Any] = {}
_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}
_TOKENIZER_CACHE: Dict[str, Any] = {}


def _get_summarizer(hardware_config: Dict[str, Any]) -> Any:
    model_name = hardware_config["model_name"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_key = (model_name, device)
    cached_summarizer = _SUMMARIZER_CACHE.get(cache_key)
    if cached_summarizer is not None:
        return cached_summarizer

    tokenizer = _TOKENIZER_CACHE.get(model_name)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        _TOKENIZER_CACHE[model_name] = tokenizer

    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        _MODEL_CACHE[cache_key] = model

    summarizer = pipeline(
        task="summarization",
        model=model,
        tokenizer=tokenizer,
        framework="pt",
        model_kwargs={"use_cache": True, "return_dict_in_generate": True},
    )
    _SUMMARIZER_CACHE[cache_key] = summarizer
    return summarizer


def _summary_kwargs(hardware_config: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "max_length": hardware_config.get("max_summary_length", 150),
        "min_length": hardware_config.get("min_summary_length", 40),
        "truncation": True,
        "do_sample": False,
        "num_beams": hardware_config.get("num_beams", 4),
    }


def _build_published_dataset_summarizer(
    worker_id: int, model_dataset_name: str, tokenizer_dataset_name: str
) -> Any:
    from dask.distributed import get_worker

    worker = get_worker()
    model = worker.client.get_dataset(model_dataset_name)
    tokenizer = worker.client.get_dataset(tokenizer_dataset_name)
    print(f"Worker {worker_id} using model and tokenizer from published datasets")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.to(device).half()
        print(f"Worker {worker_id} moved model to {device} with half precision")
    else:
        model = model.to(device)
        print(f"Worker {worker_id} moved model to {device}")

    return pipeline(
        task="summarization",
        model=model,
        tokenizer=tokenizer,
        framework="pt",
        model_kwargs={"use_cache": True, "return_dict_in_generate": True},
    )


def _resolve_partition_summarizer(
    worker_id: int,
    hardware_config: Dict[str, Any],
    model_dataset_name: Optional[str],
    tokenizer_dataset_name: Optional[str],
) -> Any:
    if model_dataset_name is None or tokenizer_dataset_name is None:
        return _get_summarizer(hardware_config)
    return _build_published_dataset_summarizer(
        worker_id, model_dataset_name, tokenizer_dataset_name
    )


def _normalize_reviews(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value if v is not None]
    if isinstance(value, tuple):
        return [str(v) for v in value if v is not None]
    if isinstance(value, pd.Series):
        return [str(v) for v in value.tolist() if v is not None]
    if hasattr(value, "tolist"):
        try:
            raw = value.tolist()
            if isinstance(raw, list):
                return [str(v) for v in raw if v is not None]
        except Exception:
            return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            import ast

            try:
                parsed = ast.literal_eval(stripped)
                if isinstance(parsed, list):
                    return [str(v) for v in parsed if v is not None]
            except Exception:
                return [stripped]
        return [stripped]
    return []


def _process_chunks_batched(
    chunks: List[str], summarizer: Any, hardware_config: Dict[str, Any], kwargs: Dict[str, Any]
) -> List[str]:
    all_summaries: List[str] = []
    batch_size = hardware_config["gpu_batch_size"]

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        batch_summaries = summarizer(batch, **kwargs)
        all_summaries.extend(summary["summary_text"] for summary in batch_summaries)

        if start % (batch_size * 3) == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_summaries


def _hierarchical_summary(
    reviews: List[str], summarizer: Any, hardware_config: Dict[str, Any], kwargs: Dict[str, Any]
) -> str:
    if not reviews:
        return "No reviews available for summarization."

    if len(reviews) <= hardware_config["chunk_size"]:
        return summarizer("\n\n".join(reviews), **kwargs)[0]["summary_text"]

    chunk_size = hardware_config["chunk_size"]
    review_chunks = [
        "\n\n".join(reviews[i : i + chunk_size]) for i in range(0, len(reviews), chunk_size)
    ]
    intermediate_summaries = _process_chunks_batched(
        review_chunks, summarizer, hardware_config, kwargs
    )
    return summarizer(" ".join(intermediate_summaries), **kwargs)[0]["summary_text"]


def _summarize_partition_rows(
    partition_df: pd.DataFrame,
    worker_id: int,
    summarizer: Any,
    hardware_config: Dict[str, Any],
    kwargs: Dict[str, Any],
) -> List[Tuple[int, str, str]]:
    results: List[Tuple[int, str, str]] = []
    with tqdm(total=len(partition_df), desc=f"Worker {worker_id}", position=worker_id) as pbar:
        for idx, row in partition_df.iterrows():
            positive_reviews = _normalize_reviews(row.get("Positive_Reviews"))
            negative_reviews = _normalize_reviews(row.get("Negative_Reviews"))

            positive_summary = (
                _hierarchical_summary(positive_reviews, summarizer, hardware_config, kwargs)
                if positive_reviews
                else "No positive reviews available."
            )
            negative_summary = (
                _hierarchical_summary(negative_reviews, summarizer, hardware_config, kwargs)
                if negative_reviews
                else "No negative reviews available."
            )
            results.append((idx, positive_summary, negative_summary))

            if (
                len(results) % hardware_config["cleanup_frequency"] == 0
                and torch.cuda.is_available()
            ):
                torch.cuda.empty_cache()
            pbar.update(1)
    return results


def process_partition(
    partition_df: pd.DataFrame,
    worker_id: int,
    hardware_config: Dict[str, Any],
    model_dataset_name: Optional[str] = None,
    tokenizer_dataset_name: Optional[str] = None,
) -> List[Tuple[int, str, str]]:
    kwargs = _summary_kwargs(hardware_config)
    print(
        "Worker "
        f"{worker_id} using summary lengths: min={kwargs['min_length']}, "
        f"max={kwargs['max_length']}, beams={kwargs['num_beams']}"
    )
    print(f"Worker {worker_id} initializing with optimized settings")

    summarizer = _resolve_partition_summarizer(
        worker_id, hardware_config, model_dataset_name, tokenizer_dataset_name
    )
    if torch.cuda.is_available():
        gpu_mem = torch.cuda.memory_allocated(0) / (1024**3)
        print(f"Worker {worker_id}: GPU Memory: {gpu_mem:.2f}GB allocated")

    results = _summarize_partition_rows(
        partition_df, worker_id, summarizer, hardware_config, kwargs
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Worker {worker_id} completed successfully")
    return results


def update_main_progress(
    futures: List[Any], progress_bar: Any, stop_flag: List[bool], final_report_length: int
) -> None:

    import time

    start_time = time.time()

    while not stop_flag[0]:
        # Count completed futures
        completed_count = sum(f.status == "finished" for f in futures)
        completed_percentage = completed_count / len(futures) if len(futures) > 0 else 0

        # Update progress bar
        progress_bar.progress(completed_percentage)

        # Calculate elapsed time
        time.time() - start_time

        # Only check every 2 seconds to reduce overhead
        time.sleep(2)


def pack_tokens(sequences, budget, separator):
    """Preserve review boundaries when possible, splitting oversized reviews losslessly."""
    if budget < 1:
        raise ValueError("The model needs a positive input budget")
    current = []
    for tokens in sequences:
        if not tokens:
            continue
        if current and len(current) + len(separator) + len(tokens) > budget:
            yield current
            current = []
        if current:
            current.extend(separator)
        for start in range(0, len(tokens), budget):
            current.extend(tokens[start : start + budget])
            if len(current) == budget:
                yield current
                current = []
    if current:
        yield current


def _tokenize(tokenizer, texts):
    for start in range(0, len(texts), 256):
        encoded = tokenizer(
            texts[start : start + 256],
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )
        yield from encoded["input_ids"]


@torch.inference_mode()
def _generate(tokenizer, model, sequences, config):
    inputs = [{"input_ids": tokenizer.build_inputs_with_special_tokens(ids)} for ids in sequences]
    batch = tokenizer.pad(inputs, padding=True, return_tensors="pt").to(model.device)
    output = model.generate(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        max_length=config["max_summary_length"],
        min_length=config["min_summary_length"],
        num_beams=config["num_beams"],
        do_sample=False,
        use_cache=True,
    )
    special = set(tokenizer.all_special_ids)
    return [[token for token in row if token not in special] for row in output.tolist()]


def _batched(tokenizer, model, chunks, config):
    """Group by length for padding efficiency, then restore the input order."""
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]), reverse=True)
    results = [None] * len(chunks)
    size = config["batch_size"]
    if size < 1:
        raise ValueError("batch_size must be positive")
    start = 0
    while start < len(order):
        indices = order[start : start + size]
        try:
            outputs = _generate(tokenizer, model, [chunks[i] for i in indices], config)
        except torch.cuda.OutOfMemoryError:
            if len(indices) == 1:
                raise
            # Retry only this batch. Leave the except block to release the failed tensors.
            size = len(indices) // 2
            continue
        for i, tokens in zip(indices, outputs):
            results[i] = tokens
        start += len(indices)
    return results


def summarize_groups(groups, tokenizer, model, config):
    """Batch across themes, but never mix their text during reduction."""
    limit = min(
        config["input_tokens"], tokenizer.model_max_length, model.config.max_position_embeddings
    )
    budget = limit - tokenizer.num_special_tokens_to_add(pair=False)
    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    # Two intermediate outputs must fit together so every level makes progress.
    if 2 * config["max_summary_length"] + len(separator) > budget:
        raise ValueError("Summary length must allow two summaries to fit in one input")
    pending = {}
    summaries = {}
    for key, texts in groups.items():
        chunks = list(pack_tokens(_tokenize(tokenizer, texts), budget, separator))
        if chunks:
            pending[key] = chunks

    while pending:
        flat = [chunk for chunks in pending.values() for chunk in chunks]
        outputs = iter(_batched(tokenizer, model, flat, config))
        next_level = {}
        for key, chunks in pending.items():
            tokens = [next(outputs) for _ in chunks]
            if len(tokens) == 1:
                summaries[key] = tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
            else:
                reduced = list(pack_tokens(tokens, budget, separator))
                if reduced:
                    next_level[key] = reduced
        pending = next_level
    return summaries
