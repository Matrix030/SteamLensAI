# How a review reaches the report

The Streamlit app and the benchmark use the same two functions: `topic_report`
and `summary_report`. Each accepts a configuration dictionary. A worker count
of zero runs locally in the caller. A positive count starts a Dask `LocalCluster`
for that stage, with one inference thread per process.

```mermaid
flowchart TD
    A[Parquet upload] --> B[Arrow scan and filter]
    B --> C[Bounded queue of review batches]
    C --> D[MiniLM and cosine similarity]
    D --> E[Topic IDs in input order]
    E --> F[Group reviews by game, theme and vote]
    F --> G[Session report and CSV]
    F --> H[Token packing per sentiment]
    H --> I[Batched DistilBART inference]
    I --> J{One summary per group?}
    J -->|No| H
    J -->|Yes| K[Join by report index and export]
```

## Topic assignment

1. The sidebar reads the bundled themes or a session upload. JSON key order
   defines topic IDs. Each Parquet file should contain one game. The driver
   samples up to 4,096 metadata rows to identify its most common app ID.
2. `data/data_loader.py` streams the four review columns with PyArrow. It filters
   by app and language and fills batches across row groups without rereading them.
3. The driver retains votes and sends only review text, theme seeds and the
   device preference to workers. It limits the queue to two batches per worker.
4. `core/topic_assignment.py` loads MiniLM once per process and caches theme
   vectors by device and seed phrases. Each theme vector is the normalized mean
   of its seed embeddings. Multiplying normalized review vectors by the transposed
   theme matrix gives cosine similarities. Only the winning IDs return to the driver.
5. The driver consumes results in submission order, preserving review order even
   when workers finish out of order. It groups text by app, theme and `voted_up`,
   derives counts and ratios, and saves the report. No intermediate Parquet files
   or worker access to upload paths are needed.

## Summarization

`core/summarize_processor.py` partitions the two review columns, retaining the
original row index. `core/summarization.py` tokenizes without truncation, reserves
space for the model's special tokens and splits oversized reviews across inputs.
Each chunk contains only one theme and sentiment.

Chunks from different groups can share a generation batch. Length sorting reduces
padding. If CUDA runs out of memory the worker retries with half as many inputs;
a failure at batch size one is reported. The worker restores group order and
packs intermediate summary tokens into another level until one summary remains.
Covering the entire input costs more than discarding everything past the model
limit. It does not guarantee that every detail survives summarization.

## Resource lifetime

Each Dask worker owns its own model and GPU allocations. They persist across tasks
until the stage closes the cluster. Direct mode caches models in the application
process across calls. The final report retains all review text in RAM for the
Results tab. CSV paths are shared across sessions; use the download buttons for
the current session's report.
