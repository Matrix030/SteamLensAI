from types import SimpleNamespace

import torch

from steamlensai.core import summarization as s


def test_pack_tokens_preserves_long_reviews_and_boundaries():
    sequences = [[1, 2], [3], list(range(4, 16)), [], [16]]
    chunks = list(s.pack_tokens(sequences, 5, [0]))
    assert chunks == [[1, 2, 0, 3], [4, 5, 6, 7, 8], [9, 10, 11, 12, 13], [14, 15, 0, 16]]


def test_batch_oom_backoff_preserves_order(monkeypatch):
    sizes = []

    def generate(tokenizer, model, chunks, config):
        sizes.append(len(chunks))
        if len(chunks) > 2:
            raise torch.cuda.OutOfMemoryError()
        return [[chunk[0]] for chunk in chunks]

    monkeypatch.setattr(s, "_generate", generate)
    chunks = [[1], [2, 2, 2], [3, 3], [4, 4, 4, 4]]
    assert s._batched(None, None, chunks, {"batch_size": 4}) == [[1], [2], [3], [4]]
    assert sizes == [4, 2, 2]


class Tokenizer:
    model_max_length = 10

    def num_special_tokens_to_add(self, pair):
        return 2

    def encode(self, text, **kwargs):
        return [0]

    def __call__(self, texts, **kwargs):
        return {"input_ids": [list(map(int, text)) for text in texts]}

    def decode(self, ids, **kwargs):
        return "".join(map(str, ids))


def test_multilevel_reduction_keeps_sentiments_separate(monkeypatch):
    calls = []

    def generate(tokenizer, model, chunks, config):
        calls.extend(chunks)
        return [[tokens[0], tokens[-1]] for tokens in chunks]

    monkeypatch.setattr(s, "_generate", generate)
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=12))
    groups = {"positive": ["1" * 80 + "2"], "negative": ["3334"], "empty": []}
    config = {"batch_size": 4, "input_tokens": 20, "max_summary_length": 3}
    assert s.summarize_groups(groups, Tokenizer(), model, config) == {
        "positive": "12",
        "negative": "34",
    }
    assert all(len(chunk) <= 8 for chunk in calls)
    assert calls.count([1] * 8) == 10
