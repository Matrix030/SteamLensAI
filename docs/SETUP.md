# Setup

Run commands from the repository root. Python 3.12 is the tested environment.

```sh
uv sync --locked --python 3.12
uv run streamlit run src/steamlensai/app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.
For pip, use a virtual environment, `python -m pip install -e .`, then
`python -m streamlit run src/steamlensai/app.py`.

## Try a small sample

The demo is a full game export. Create a smaller file with the same schema:

```sh
uv run python - <<'PY'
import pyarrow as pa
import pyarrow.parquet as pq

with pq.ParquetFile("demo/1966720.parquet") as source:
    batch = next(source.iter_batches(batch_size=100))
pq.write_table(pa.Table.from_batches([batch]), "demo/sample.parquet")
PY
```

Upload `demo/sample.parquet` with the default themes.

## Resources

Model weights are cached by Hugging Face. To check CUDA availability:

```sh
uv run python -c "import torch; print(torch.cuda.is_available())"
```

In **Execution settings**, set either worker count to zero for direct execution
or choose a positive count for Dask. Each worker loads its own model copy.
The default on the tested 16 GB GPU is direct inference for both stages.
**Summary beams** defaults to two. Increasing it explores more candidates,
changes the generated text and increases memory use. The original high-memory
profile used six. Batch sizes live in
[`app_config.py`](../src/steamlensai/config/app_config.py). CPU-only runs can
use `CUDA_VISIBLE_DEVICES="" uv run streamlit run src/steamlensai/app.py` on Linux.

## Benchmarking

```sh
uv run python -m steamlensai.benchmark --help
uv run python -m steamlensai.benchmark --repeat 3 > results.jsonl
# Direct execution with the old high-memory beam count and full token coverage
uv run python -m steamlensai.benchmark --workers 0 --summary-workers 0 --beams 6
# Topics only, using the app's 2,048-row chunk size
uv run python -m steamlensai.benchmark --rows 32768 --chunk-size 2048 --workers 0 1 4 --summary-workers
```

The default benchmark takes the first 8,192 English reviews from the demo and
writes them to a temporary Parquet file. It times the scan, inference, and report
construction using 512-row batches. It checks that the complete topic report
agrees across runs. Summarization uses the first 20 reviews in lexical order per
theme and sentiment from that report. Use `--per-sentiment` to change the limit.

`0` runs directly; positive counts include Dask startup and shutdown. Direct
repeats reuse cached models. Timings exclude sample preparation, UI and CSV
export. Cache weights first to avoid counting downloads. JSON lines include
software versions, settings, timings, throughput and sampled system-wide memory
and GPU measurements (GPU 0 via `nvidia-smi` when available). Other programs
can affect those readings, and sampling can miss short peaks.

## Development

```sh
uv sync --locked --extra dev
make check
make test
make fix
```

`make fix` applies Ruff's safe fixes and formatting to `src/` and `tests/`.
To enable the optional Git hooks, run `uvx pre-commit install`.
Edit dependencies in `pyproject.toml`, then run `uv lock` and commit the lockfile.
