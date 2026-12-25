"""Token-budgeted, batched DistilBART inference for independent sentiment groups."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _runtime(name):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        name,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    return tokenizer, model.to(device).eval()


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


def process_partition(partition, config):
    groups = {
        (index, sentiment): row[f"{sentiment}_Reviews"]
        for index, row in partition.iterrows()
        for sentiment in ("Positive", "Negative")
    }
    tokenizer, model = _runtime(config["model_name"])
    summaries = summarize_groups(groups, tokenizer, model, config)
    return [
        (
            index,
            summaries.get((index, "Positive")) or "No positive reviews available.",
            summaries.get((index, "Negative")) or "No negative reviews available.",
        )
        for index in partition.index
    ]
