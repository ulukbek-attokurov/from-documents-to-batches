"""The order in which stored rows reach the model, and how well each batch mixes the corpus.

An order is an array of row numbers; the rows themselves never move on disk.
- file order, and the skew it gives to every batch.
- global shuffle (all rows) against window shuffle (a small buffer over the file order).
- block shuffle: blocks of neighbouring rows in random order, then a window over them.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
import numpy.typing as npt

Order = npt.NDArray[np.int64]

# ---------- file order + skew ----------


def file_order(n_rows: int) -> Order:
    """Rows exactly as they were written."""
    return np.arange(n_rows, dtype=np.int64)


def batches(order: Order, batch_size: int) -> Iterator[Order]:
    """Cut an order into full batches of row numbers; an incomplete last batch is dropped."""
    for start in range(0, len(order) - batch_size + 1, batch_size):
        yield order[start : start + batch_size]


def skew_report(
    order: Order,
    source_tokens: npt.NDArray[np.int64],
    docs_per_row: npt.NDArray[np.int64],
    batch_size: int,
) -> dict[str, float | int]:
    """Compare the batches of an order with the whole corpus.

    source_tokens[r, s] = tokens of source s in row r. largest_source_share is the share of the
    most frequent source in a batch, averaged over batches; a perfect mix gives the corpus value.
    """
    largest, n_sources, docs = [], [], []
    for batch in batches(order, batch_size):
        per_source = source_tokens[batch].sum(axis=0)
        largest.append(per_source.max() / per_source.sum())
        n_sources.append(int((per_source > 0).sum()))
        docs.append(float(docs_per_row[batch].mean()))
    corpus = source_tokens.sum(axis=0)
    return {
        "batches": len(largest),
        "largest_source_share": round(float(np.mean(largest)), 4),
        "largest_source_share_corpus": round(float(corpus.max() / corpus.sum()), 4),
        "batches_with_one_source": sum(n == 1 for n in n_sources),
        "docs_per_row_lowest_batch": round(min(docs), 2),
        "docs_per_row_highest_batch": round(max(docs), 2),
        "docs_per_row_corpus": round(float(docs_per_row.mean()), 2),
    }


# ---------- global and window shuffle ----------


def epoch_rng(seed: int, epoch: int) -> np.random.Generator:
    """Return a generator seeded by (seed, epoch): a new order each epoch, the same on rerun."""
    return np.random.default_rng([seed, epoch])


def global_shuffle(n_rows: int, seed: int, epoch: int) -> Order:
    """Every order of the rows is equally likely; reading it jumps across the whole file."""
    return epoch_rng(seed, epoch).permutation(n_rows).astype(np.int64)


def window_shuffle(rows: Iterable[int], window: int, rng: np.random.Generator) -> Iterator[int]:
    """Keep a buffer of `window` rows; emit a random one, put the next row in its place.

    Reads the input in order. A row can leave at most window - 1 positions early (but may wait
    much longer), so the start of training sees only the start of the file.
    """
    buffer: list[int] = []
    for row in rows:
        if len(buffer) < window:
            buffer.append(row)
            continue
        pick = int(rng.integers(window))
        yield buffer[pick]
        buffer[pick] = row
    rng.shuffle(buffer)
    yield from buffer


# ---------- shuffled blocks + window ----------


def block_shuffle(n_rows: int, block: int, window: int, seed: int, epoch: int) -> Iterator[int]:
    """Visit blocks of `block` neighbouring rows in random order, then mix them with a window.

    Reads jump once per block instead of once per row. A window holds about window / block blocks
    at a time, so that ratio decides how many parts of the file can meet in a batch.
    """
    rng = epoch_rng(seed, epoch)
    starts = (rng.permutation(-(-n_rows // block)) * block).tolist()
    rows = (row for start in starts for row in range(start, min(start + block, n_rows)))
    yield from window_shuffle(rows, window, rng)
