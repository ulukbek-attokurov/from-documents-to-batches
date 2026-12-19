"""From the row store to batches for the GPU, through torch.utils.data.

- one process: a map-style Dataset over RowStore, a packed collate, a given row order.
- worker processes. Map-style: correct. Streaming (IterableDataset): every worker runs
the whole stream, so every row arrives num_workers times (the bug, fixed by `shard`).
- each worker of each rank takes its own slice of the same stream.
- resume after a crash at the exact row: map-style by cutting the order; streams by a
per-worker state (rows done) that torchdata's StatefulDataLoader saves and restores.
- speed options; an epoch-aware sampler, so persistent workers still get a new order.
- how many tokens per second a GPU consumes, to compare with what the loader delivers.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any, TypedDict

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler, get_worker_info

from model_input import shuffle
from model_input.packing import ModelInput
from model_input.storage import RowStore


class PackedBatch(TypedDict):
    """B packed rows; cu_seqlens holds every segment of the batch as one long sequence."""

    input_ids: torch.Tensor  # [B, T] int64
    labels: torch.Tensor  # [B, T] int64
    position_ids: torch.Tensor  # [B, T] int64
    cu_seqlens: torch.Tensor  # [segments + 1] int32, offsets into the flattened B * T tokens
    max_seqlen: int  # longest segment, which FlashAttention varlen also needs


# ---------- one process ----------


class RowDataset(Dataset[ModelInput]):
    """Row k of a RowStore folder. The store opens on first use, in whichever process reads."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.n_rows = len(RowStore(folder))
        self._store: RowStore | None = None

    def __len__(self) -> int:
        return self.n_rows

    def __getitem__(self, k: int) -> ModelInput:
        if self._store is None:
            self._store = RowStore(self.folder)
        return self._store[k]


def collate_packed(rows: list[ModelInput]) -> PackedBatch:
    """Stack rows of equal length; join their cu_seqlens with offsets (row b starts at b * T).

    default_collate cannot do this: rows hold different numbers of segments, so their
    cu_seqlens differ in length and torch.stack refuses them.
    """
    seq_len = rows[0].input_ids.shape[0]
    cu = [rows[0].cu_seqlens[:1]] + [r.cu_seqlens[1:] + b * seq_len for b, r in enumerate(rows)]
    cu_seqlens = torch.cat(cu).to(torch.int32)
    return {
        "input_ids": torch.stack([r.input_ids for r in rows]),
        "labels": torch.stack([r.labels for r in rows]),
        "position_ids": torch.stack([r.position_ids for r in rows]),
        "cu_seqlens": cu_seqlens,
        "max_seqlen": int(cu_seqlens.diff().max()),
    }


def make_loader(
    folder: Path, order: Iterable[int], batch_size: int, **options: object
) -> DataLoader[ModelInput]:
    """Build a DataLoader that reads rows in the given order (from shuffle.py) and packs batches."""
    return DataLoader(
        RowDataset(folder),
        batch_size=batch_size,
        sampler=list(order),  # any iterable of indices works as a sampler
        collate_fn=collate_packed,
        drop_last=True,
        **options,  # type: ignore[arg-type]
    )


def train_loop(batches: Iterable[PackedBatch], gpu_step_s: float) -> dict[str, float]:
    """Simulate training: the GPU is busy gpu_step_s per batch; measure how long it waits."""
    waiting = 0.0
    n = 0
    start = time.perf_counter()
    asked = start
    for _batch in batches:
        waiting += time.perf_counter() - asked  # the GPU had nothing to do
        time.sleep(gpu_step_s)  # stands in for forward + backward
        n += 1
        asked = time.perf_counter()
    total = time.perf_counter() - start
    return {
        "batches": n,
        "total_s": round(total, 3),
        "wait_ms_per_batch": round(waiting / n * 1000, 3),
        "gpu_idle_share": round(waiting / total, 4),
    }


# ---------- workers; a streaming dataset ----------


class NaiveStreamDataset(IterableDataset[ModelInput]):
    """Rows in block-shuffle order (`shuffle.block_shuffle`), produced as a stream, not by index.

    KEPT AS A BAD EXAMPLE: with num_workers = W, DataLoader gives each worker its own copy of
    this object and calls __iter__ in each, so the whole epoch is produced W times.
    """

    def __init__(self, folder: Path, seed: int, epoch: int, block: int, window: int) -> None:
        self.folder, self.seed, self.epoch = folder, seed, epoch
        self.block, self.window = block, window
        self.n_rows = len(RowStore(folder))

    def __iter__(self) -> Iterator[ModelInput]:
        store = RowStore(self.folder)
        order = shuffle.block_shuffle(self.n_rows, self.block, self.window, self.seed, self.epoch)
        for k in order:
            yield store[k]


def make_stream_loader(
    dataset: IterableDataset[ModelInput], batch_size: int, **options: object
) -> DataLoader[ModelInput]:
    """Build a DataLoader over a stream: no sampler, the dataset decides the order."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_packed,
        drop_last=True,
        **options,  # type: ignore[arg-type]
    )


# ---------- split the stream by rank and worker ----------


def shard(
    order: Iterable[int], n_rows: int, rank: int, world: int, worker: int, n_workers: int
) -> Iterator[int]:
    """Return this reader's slice of an order that every reader computes identically (same seed).

    Readers are numbered rank * n_workers + worker; reader i takes positions i, i + R, i + 2R, ...
    of the order, R = world * n_workers. The order is first cut to a multiple of R, so every
    reader, and therefore every rank, gets the same number of rows.
    """
    readers = world * n_workers
    reader = rank * n_workers + worker
    usable = n_rows - n_rows % readers
    return islice(order, reader, usable, readers)


class ShardedStreamDataset(IterableDataset[ModelInput]):
    """NaiveStreamDataset, fixed: each worker of each rank reads only its own rows.

    rank and world would come from torch.distributed (one rank per GPU); the worker number comes
    from get_worker_info() inside the worker process. Rows left out per epoch: up to
    world * n_workers - 1 by the cut, plus up to batch_size - 1 per worker, because each worker
    builds its own batches (drop_last). A new shuffle each epoch leaves out different rows.
    """

    def __init__(
        self,
        folder: Path,
        seed: int,
        epoch: int,
        block: int,
        window: int,
        rank: int = 0,
        world: int = 1,
    ) -> None:
        self.folder, self.seed, self.epoch = folder, seed, epoch
        self.block, self.window = block, window
        self.rank, self.world = rank, world
        self.n_rows = len(RowStore(folder))

    def __iter__(self) -> Iterator[ModelInput]:
        info = get_worker_info()
        worker, n_workers = (0, 1) if info is None else (info.id, info.num_workers)
        store = RowStore(self.folder)
        order = shuffle.block_shuffle(self.n_rows, self.block, self.window, self.seed, self.epoch)
        for k in shard(order, self.n_rows, self.rank, self.world, worker, n_workers):
            yield store[k]


# ---------- resume after a crash ----------


def resume_order(order: list[int], batches_done: int, batch_size: int) -> list[int]:
    """Map-style resume: the order is known in advance, so skip the rows already trained.

    The checkpoint needs only (seed, epoch, batches_done); the order is recomputed from the seed.
    """
    return order[batches_done * batch_size :]


class ResumableStreamDataset(ShardedStreamDataset):
    """ShardedStreamDataset with a state: how many rows this worker has produced in this epoch.

    StatefulDataLoader calls state_dict() inside every worker and keeps the state of the last
    batch handed to training; after load_state_dict() each worker skips its rows_done positions
    of the order without reading them.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.rows_done = 0

    def state_dict(self) -> dict[str, int]:
        """Return what a checkpoint must store to resume this epoch exactly."""
        return {"seed": self.seed, "epoch": self.epoch, "rows_done": self.rows_done}

    def load_state_dict(self, state: dict[str, int]) -> None:
        """Restore the position saved by state_dict (same seed required)."""
        if state["seed"] != self.seed:
            raise ValueError("checkpoint was written with another seed")
        self.epoch, self.rows_done = state["epoch"], state["rows_done"]

    def __iter__(self) -> Iterator[ModelInput]:
        info = get_worker_info()
        worker, n_workers = (0, 1) if info is None else (info.id, info.num_workers)
        store = RowStore(self.folder)
        order = shuffle.block_shuffle(self.n_rows, self.block, self.window, self.seed, self.epoch)
        mine = shard(order, self.n_rows, self.rank, self.world, worker, n_workers)
        for k in islice(mine, self.rows_done, None):  # skips positions, reads no rows
            self.rows_done += 1
            yield store[k]
        self.rows_done = 0  # epoch finished: the next one starts from its first row


# ---------- speed options ----------


class EpochSampler(Sampler[int]):
    """Global shuffle with a new order per epoch: call set_epoch(e) before each epoch.

    It runs in the main process, so it also works with persistent_workers. A stream dataset
    would not: each worker keeps its own copy, and setting the epoch in the main process
    never reaches it.
    """

    def __init__(self, n_rows: int, seed: int) -> None:
        self.n_rows, self.seed, self.epoch = n_rows, seed, 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch; the next iteration uses its order."""
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_rows

    def __iter__(self) -> Iterator[int]:
        order: list[int] = shuffle.global_shuffle(self.n_rows, self.seed, self.epoch).tolist()
        return iter(order)


# ---------- GPU appetite ----------


def gpu_tokens_per_s(n_params: float, peak_flops: float, mfu: float) -> float:
    """Training tokens one GPU consumes per second.

    Training costs about 6 FLOPs per parameter per token (2 forward + 4 backward; attention adds
    a term that grows with row length and is left out here). MFU (model FLOPs utilization) is the
    share of the GPU's peak that a real training run reaches.
    """
    return mfu * peak_flops / (6 * n_params)
