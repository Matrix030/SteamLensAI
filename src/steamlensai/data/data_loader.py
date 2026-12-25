"""Read game metadata and theme definitions."""

import json
from typing import Dict, Iterator, List, Optional, Tuple

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..config.app_config import DEFAULT_LANGUAGE, PARQUET_COLUMNS, POTENTIAL_NAME_FIELDS

Themes = Dict[int, Dict[str, List[str]]]


def extract_appid_and_name_from_parquet(file_path: str) -> Tuple[Optional[int], Optional[str]]:
    """Identify a single-game upload from a bounded metadata sample."""
    with pq.ParquetFile(file_path) as parquet:
        fields = set(parquet.schema_arrow.names)
        missing = set(PARQUET_COLUMNS) - fields
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
        if not pa.types.is_boolean(parquet.schema_arrow.field("voted_up").type):
            raise ValueError("voted_up must contain booleans")
        if not parquet.num_row_groups:
            return None, None
        names = [field for field in POTENTIAL_NAME_FIELDS if field in fields]
        sample = next(parquet.iter_batches(batch_size=4096, columns=["steam_appid", *names]), None)
        if sample is None:
            return None, None
        frame = sample.to_pandas()

    frame = frame.dropna(subset=["steam_appid"])
    if frame.empty:
        return None, None
    app_id = int(frame["steam_appid"].mode().iloc[0])
    for field in names:
        values = frame[field].mode()
        if not values.empty:
            return app_id, values.iloc[0]
    return app_id, None


def iter_reviews(path: str, app_id: int, chunk_size: int) -> Iterator[Tuple[List[str], List[bool]]]:
    """Scan the selected columns once, filling batches across row group boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    reviews, votes = [], []
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=chunk_size, columns=PARQUET_COLUMNS):
            keep = pc.and_(
                pc.equal(batch.column("steam_appid"), app_id),
                pc.equal(batch.column("review_language"), DEFAULT_LANGUAGE),
            )
            selected = batch.filter(keep)
            vote = selected.column("voted_up")
            if vote.null_count:
                raise ValueError("Each review must have a voted_up value")
            reviews.extend(pc.fill_null(selected.column("review"), "").to_pylist())
            votes.extend(vote.to_pylist())
            if len(reviews) >= chunk_size:
                yield reviews[:chunk_size], votes[:chunk_size]
                reviews, votes = reviews[chunk_size:], votes[chunk_size:]
    if reviews:
        yield reviews, votes


def parse_themes(content: bytes) -> Themes:
    """Preserve theme order: topic IDs are positions in each game's dictionary."""
    raw = json.loads(content)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a JSON object keyed by Steam app ID.")
    themes = {}
    for key, game in raw.items():
        if not isinstance(game, dict) or not game:
            raise ValueError(f"Expected themes for app {key}.")
        for name, seeds in game.items():
            if (
                not isinstance(seeds, list)
                or not seeds
                or not all(isinstance(seed, str) and seed.strip() for seed in seeds)
            ):
                raise ValueError(f"Expected a list of seed phrases for {key}: {name}.")
        themes[int(key)] = game
    return themes
