"""Shuffle measurement: how well the batches of each reading order mix the toy corpus.

Run: uv run python -m model_input.benchmarks.shuffle  -> results/toy_shuffle.json
     uv run python -m model_input.benchmarks.shuffle --disk  -> results/laptop_random_reads.json
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import numpy.typing as npt

from model_input import packing as pk
from model_input import shuffle, toy

N_DOCS, SEQ_LEN, BUFFER, BATCH = 40_000, 64, 1000, 32
SOURCES = "ABC"
OUT = Path("results/toy_shuffle.json")
OUT_DISK = Path("results/laptop_random_reads.json")


def row_contents(
    rows: list[pk.PackedRow], source_of_doc: dict[int, str]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """(tokens of each source per row, documents per row), read from the toy token ids."""
    source_tokens = np.zeros((len(rows), len(SOURCES)), dtype=np.int64)
    docs_per_row = np.zeros(len(rows), dtype=np.int64)
    for r, row in enumerate(rows):
        cu = pk.cu_seqlens(row.seg_ids)
        for start, end in pairwise(cu):
            if row.seg_ids[start] == pk.PAD_SEG:
                continue
            doc = toy.doc_of(row.input_ids[start])  # a piece never starts with EOS
            source_tokens[r, SOURCES.index(source_of_doc[doc])] += end - start
            docs_per_row[r] += 1
    return source_tokens, docs_per_row


def strip(order: shuffle.Order, source_tokens: npt.NDArray[np.int64], every: int) -> str:
    """One letter per sampled batch: its main source, lower case if below 90 % of the batch."""
    letters = []
    for batch in list(shuffle.batches(order, BATCH))[::every]:
        per_source = source_tokens[batch].sum(axis=0)
        letter = SOURCES[int(per_source.argmax())]
        letters.append(letter if per_source.max() >= 0.9 * per_source.sum() else letter.lower())
    return "".join(letters)


def main() -> None:
    """Report the skew of every order."""
    corpus = toy.toy_corpus(N_DOCS, seed=0, sources=SOURCES)
    rows = list(pk.pack_stream((d.ids for d in corpus), SEQ_LEN, toy.EOS, BUFFER))
    source_tokens, docs_per_row = row_contents(rows, {d.doc_id: d.source for d in corpus})
    n = len(rows)
    orders = {"file_order": shuffle.file_order(n)}
    for window in (100, 1000, 4000):
        mixed = shuffle.window_shuffle(range(n), window, shuffle.epoch_rng(0, 0))
        orders[f"window_{window}"] = np.fromiter(mixed, dtype=np.int64, count=n)
    for block in (500, 100, 32):
        mixed = shuffle.block_shuffle(n, block, window=1000, seed=0, epoch=0)
        orders[f"block_{block}_window_1000"] = np.fromiter(mixed, dtype=np.int64, count=n)
    orders["global"] = shuffle.global_shuffle(n, seed=0, epoch=0)
    reports = {}
    for name, order in orders.items():
        reports[name] = shuffle.skew_report(order, source_tokens, docs_per_row, BATCH)
        print(name, reports[name])
        print("  main source of every 6th batch:", strip(order, source_tokens, every=6))
    OUT.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": f"toy_corpus({N_DOCS}, seed=0), streaming packer, buffer {BUFFER}",
                "seq_len": SEQ_LEN,
                "rows": len(rows),
                "batch_rows": BATCH,
                "orders": reports,
            },
            indent=1,
        )
        + "\n"
    )


def main_disk(file_gb: float = 2.0, row_bytes: int = 8192, n_random: int = 20_000) -> None:
    """Uncached reads of one row (2,048 tokens x 4 bytes): in file order against random order."""
    n_rows = int(file_gb * 1e9) // row_bytes
    rng = np.random.default_rng(0)
    blocks = (32, 100, 500)  # rows read by one call, blocks in random order
    speeds: dict[str, list[float]] = {"file_order": [], "random_order": []}
    speeds |= {f"block_{b}": [] for b in blocks}
    with tempfile.NamedTemporaryFile(dir=Path.cwd() / "results") as f:  # on the disk, not tmpfs
        chunk = rng.bytes(row_bytes * 1000)
        for _ in range(n_rows // 1000):
            f.write(chunk)
        f.flush()
        fd = f.fileno()
        os.fsync(fd)
        n_rows = n_rows // 1000 * 1000
        for _ in range(3):
            reads: dict[str, tuple[int, list[int]]] = {  # name: (rows per read, first rows)
                "file_order": (1, list(range(n_rows))),
                "random_order": (1, rng.permutation(n_rows)[:n_random].tolist()),
            }
            for b in blocks:
                reads[f"block_{b}"] = (b, (rng.permutation(n_rows // b) * b).tolist())
            for name, (rows_per_read, firsts) in reads.items():
                size = rows_per_read * row_bytes
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # drop the file from the cache
                start = time.perf_counter()
                for k in firsts:
                    os.pread(fd, size, k * row_bytes)
                speeds[name].append(len(firsts) * size / 1e6 / (time.perf_counter() - start))
    result = {name: round(statistics.median(v)) for name, v in speeds.items()}
    print(result, {k: [round(x) for x in v] for k, v in speeds.items()})
    OUT_DISK.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": f"{file_gb} GB file, {row_bytes}-byte reads, one at a time, cache dropped",
                "machine": "laptop SSD",
                "mb_per_s_median_of_3": result,
                "mb_per_s_runs": {k: [round(x) for x in v] for k, v in speeds.items()},
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main_disk() if "--disk" in sys.argv[1:] else main()
