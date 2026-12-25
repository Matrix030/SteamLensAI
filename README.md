# SteamLensAI

Explore what Steam players like and dislike about a game. SteamLensAI matches English
reviews to themes you define, counts recommendations, and generates separate summaries
for positive and negative reviews.

## Run locally

From the repository root with [uv](https://docs.astral.sh/uv/) installed:

```sh
uv sync --locked --python 3.12
uv run streamlit run src/steamlensai/app.py
```

1. Open **Upload & Process**, choose a Parquet file, and select **Start Processing**.
2. Open **Results** to inspect reviews by game and theme or download a CSV.
3. Optionally run **Summarize** and return to **Results** for the generated text.

The bundled [demo](demo/1966720.parquet) contains 276,996 rows. For a quick trial,
[create a 100-row sample](docs/SETUP.md#try-a-small-sample). The first run downloads
model weights unless they're already cached. CPU execution works; summarization can be slow.

## Input

Use one game per Parquet file with these columns:

| Column | Type | Meaning |
| --- | --- | --- |
| `steam_appid` | integer | Steam game ID |
| `review` | string | Review text |
| `review_language` | string | Only `english` is processed |
| `voted_up` | boolean | `true` for recommended, `false` for not recommended |

The [bundled themes](src/steamlensai/config/game_themes.json) cover 16 games.
Upload a JSON file in the sidebar to replace them for the current session:

```json
{
  "1966720": {
    "Audio": ["music", "sound effects", "soundtrack"],
    "Performance": ["frame rate", "stuttering", "crashes"]
  }
}
```

Each review gets one theme. Sentiment comes from `voted_up`, so a recommended
review that mentions a bug still counts as positive.

## Outputs and development

Local runs overwrite `artifacts/outputs/sentiment_report.csv` and, after summarization,
`artifacts/outputs/sentiment_summaries.csv`. [Example reports](demo/example-reports/)
are stored separately. The [full dataset is on Kaggle](https://www.kaggle.com/datasets/rishikeshgharat/steam-games-data-40-gb).

```sh
make check  # Ruff lint and formatting
make test   # pytest, no model downloads
```

Compare direct inference and Dask worker counts with the real models:

```sh
uv run python -m steamlensai.benchmark --workers 0 1 4 --summary-workers 0 1
```

See [benchmark settings](docs/SETUP.md#benchmarking) for workload and timing details.

See [setup](docs/SETUP.md) for environment details and [architecture](docs/ARCHITECTURE.md)
for the processing pipeline. The active app lives in `src/steamlensai/`. Earlier
experiments live in `archive/`, `notebooks/`, and `scripts/`.
