"""Storage measurement: file size, and the cost of reading one row, on toy packed rows.

Run: uv run python -m model_input.benchmarks.storage  -> results/toy_storage.json
Times are medians of 5 runs with the file already in the page cache; files go to a temp folder.
"""

from __future__ import annotations

import json
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np

from model_input import packing as pk
from model_input import storage, toy
from model_input.benchmarks.machine import power_policy

SEQ_LEN = 64
BUFFER = 1000
OUT = Path("results/toy_storage.json")


def median_ms(read: Callable[[], object], runs: int = 5) -> float:
    """Median wall time of read() in ms."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        read()
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 3)


def peak_mb(read: Callable[[], object]) -> float:
    """Peak Python memory while read() runs."""
    tracemalloc.start()
    read()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return round(peak / 1e6, 3)


def measure_pickle(rows: list[pk.PackedRow], folder: Path) -> dict[str, float | int]:
    """Pickle: size of the pickle and the cost of reading its middle row."""
    path = folder / "rows.pkl"
    storage.save_pickle(rows, path)
    size = path.stat().st_size
    middle = len(rows) // 2

    def read_one() -> object:
        return storage.read_row_pickle(path, middle)

    return {
        "rows": len(rows),
        "file_mb": round(size / 1e6, 2),
        "bytes_per_slot": round(size / (len(rows) * SEQ_LEN), 2),
        "read_one_row_ms": median_ms(read_one),
        "read_one_row_peak_mb": peak_mb(read_one),
    }


def measure_flat(rows: list[pk.PackedRow], folder: Path) -> dict[str, float | int]:
    """Measure the flat file + index: size, one row with and without opening, all rows mixed."""
    path = folder / f"flat_{len(rows)}"
    storage.write_rows(rows, path, SEQ_LEN)
    size = sum(f.stat().st_size for f in path.iterdir())
    middle = len(rows) // 2
    store = storage.RowStore(path)
    order = np.random.default_rng(0).permutation(len(rows)).tolist()

    def open_and_read() -> object:
        return storage.RowStore(path)[middle]

    def read_all_mixed() -> None:
        for k in order:
            store[k]

    return {
        "rows": len(rows),
        "file_mb": round(size / 1e6, 2),
        "bytes_per_slot": round(size / (len(rows) * SEQ_LEN), 2),
        "read_one_row_ms": median_ms(open_and_read, runs=50),
        "read_one_row_peak_mb": peak_mb(open_and_read),
        "read_all_rows_mixed_order_ms": median_ms(read_all_mixed),
    }


def main() -> None:
    """Measure both storage formats at three corpus sizes."""
    results: dict[str, dict[int, dict[str, float | int]]] = {"pickle": {}, "flat": {}}
    with tempfile.TemporaryDirectory() as tmp:
        for n in (10_000, 20_000, 40_000):
            docs = (d.ids for d in toy.toy_corpus(n, seed=0))
            rows = list(pk.pack_stream(docs, SEQ_LEN, toy.EOS, BUFFER))
            results["pickle"][n] = measure_pickle(rows, Path(tmp))
            results["flat"][n] = measure_flat(rows, Path(tmp))
            print(n, "pickle", results["pickle"][n])
            print(n, "flat  ", results["flat"][n])
    OUT.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": "toy_corpus(n, seed=0), streaming packer, buffer 1000",
                "seq_len": SEQ_LEN,
                "power_policy": power_policy(),
                "by_docs": results,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
