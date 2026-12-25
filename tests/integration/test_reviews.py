import pandas as pd
import pytest
import torch

from steamlensai.core import process_files, summarization, topic_assignment
from steamlensai.core.summarize_processor import _merge_summaries_with_report
from steamlensai.data.data_loader import extract_appid_and_name_from_parquet, iter_reviews


@pytest.fixture
def reviews(tmp_path):
    path = tmp_path / "reviews.parquet"
    pd.DataFrame(
        {
            "steam_appid": [42, 42, 42, 99, 42, 42],
            "name": ["Example"] * 6,
            "review_language": ["english", "spanish", "english", "english", "english", "english"],
            "review": ["great music", "skip", "slow", "skip", "bad music", "fast"],
            "voted_up": [True, True, False, True, False, True],
        }
    ).to_parquet(path, row_group_size=3)
    return str(path)


def test_filtered_slices_span_row_groups(reviews):
    assert extract_appid_and_name_from_parquet(reviews) == (42, "Example")
    assert list(iter_reviews(reviews, 42, 3)) == [
        (["great music", "slow", "bad music"], [True, False, False]),
        (["fast"], [True]),
    ]
    assert list(iter_reviews(reviews, 100, 3)) == []


def test_topic_report_and_summaries(reviews, monkeypatch):
    themes = {42: {"Audio": ["music"], "Speed": ["speed"]}}
    calls = []

    def encode(texts, device):
        calls.append(texts)
        return torch.tensor([[1.0, 0.0] if "music" in text else [0.0, 1.0] for text in texts])

    monkeypatch.setattr(topic_assignment, "_encode", encode)
    config = dict(process_files.PROCESSING_CONFIG, n_workers=0, chunk_size=2, use_gpu=False)
    topic_assignment._theme_vectors.cache_clear()
    report = process_files.topic_report([(reviews, 42)], themes, config)
    assert calls.count(["music", "speed"]) == 1
    topic_assignment._theme_vectors.cache_clear()
    assert report["Theme"].tolist() == ["Audio", "Speed"]
    assert report["#Reviews"].tolist() == [2, 2]
    assert report["LikeRatio"].tolist() == ["50.0%", "50.0%"]
    assert report["DislikeRatio"].tolist() == ["50.0%", "50.0%"]
    monkeypatch.setattr(summarization, "_runtime", lambda name: (None, None))
    monkeypatch.setattr(
        summarization,
        "summarize_groups",
        lambda groups, *args: {key: texts[0].upper() for key, texts in groups.items()},
    )
    summaries = summarization.process_partition(report, {"model_name": "test"})
    result = _merge_summaries_with_report(report, summaries[::-1])
    assert result["Positive_Summary"].tolist() == ["GREAT MUSIC", "FAST"]
    assert result["Negative_Summary"].tolist() == ["BAD MUSIC", "SLOW"]
