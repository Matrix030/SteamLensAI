"""Run directly or use one inference thread per persistent Dask worker process."""

from contextlib import contextmanager

from dask.distributed import Client, LocalCluster


@contextmanager
def inference_pool(workers, memory, dashboard=None):
    if workers < 0:
        raise ValueError("Worker count cannot be negative")
    if workers == 0:
        yield None
        return

    with LocalCluster(
        n_workers=workers,
        threads_per_worker=1,
        processes=True,
        memory_limit=memory,
        dashboard_address=":0",
    ) as cluster, Client(cluster) as client:
        if dashboard:
            dashboard(client.dashboard_link)
        yield client
