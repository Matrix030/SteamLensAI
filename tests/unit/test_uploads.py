from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from steamlensai.config.app_config import DEFAULT_THEME_FILE
from steamlensai.core import process_files
from steamlensai.data.data_loader import parse_themes


def test_bundled_themes_cover_demo():
    assert 1966720 in parse_themes(DEFAULT_THEME_FILE.read_bytes())


@pytest.mark.parametrize("data", [b"{}", b"[]", b'{"1": {"Audio": "music"}}', b'{"1": {}}'])
def test_invalid_theme_shapes(data):
    with pytest.raises(ValueError):
        parse_themes(data)


def test_upload_names_are_not_used_as_paths(tmp_path):
    uploads = []
    for review in ["first", "second"]:
        upload = BytesIO(
            pd.DataFrame(
                {
                    "steam_appid": [42],
                    "review": [review],
                    "voted_up": [True],
                    "review_language": ["english"],
                }
            ).to_parquet()
        )
        upload.name = "../duplicate.parquet"
        uploads.append(upload)
    valid, skipped, _ = process_files._collect_valid_uploaded_files(
        uploads, str(tmp_path), {42: {"Audio": ["music"]}}, Mock()
    )
    assert not skipped
    assert all(Path(path).parent == tmp_path for path, _, _ in valid)
    assert [pd.read_parquet(path).review.iloc[0] for path, _, _ in valid] == ["first", "second"]


def test_bad_schema_is_skipped_before_starting_workers(monkeypatch):
    upload = BytesIO(pd.DataFrame({"steam_appid": [42]}).to_parquet())
    upload.name = "missing_columns.parquet"
    cluster = Mock()
    monkeypatch.setattr(process_files, "inference_pool", cluster)
    assert process_files.process_uploaded_files([upload], {42: {"Audio": ["music"]}}) is None
    cluster.assert_not_called()
