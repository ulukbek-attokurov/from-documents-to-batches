"""Dataloader measurements: how long the GPU waits for batches, step by step.

Run: uv run python -m model_input.benchmarks.loader  -> results/toy_loader.json
     uv run python -m model_input.benchmarks.loader --resume  -> results/toy_resume.json
     uv run python -m model_input.benchmarks.loader --options  -> results/toy_loader_options.json
     uv run python -m model_input.benchmarks.loader --appetite  -> results/toy_loader_appetite.json
Rows: 40k toy documents packed at 64 (7,756 rows) in a RowStore; batches of 32 rows; the GPU
step is simulated with sleep. Median of 3 runs, files in the page cache.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model_input import loader, shuffle, storage, toy
from model_input import packing as pk
from model_input.benchmarks.machine import power_policy
from model_input.packing import ModelInput

N_DOCS, SEQ_LEN, BATCH = 40_000, 64, 32
GPU_STEP_S = 0.005  # simulated, not measured
ROW_WORK_S = 0.00015  # simulated per-row work (decode, tokenize on the fly): 4.8 ms per batch
OUT = Path("results/toy_loader.json")
OUT_RESUME = Path("results/toy_resume.json")
OUT_OPTIONS = Path("results/toy_loader_options.json")
OUT_APPETITE = Path("results/toy_loader_appetite.json")


def build_store(folder: Path) -> int:
    """Pack the toy corpus and write it to folder; return the number of rows."""
    docs = (d.ids for d in toy.toy_corpus(N_DOCS, seed=0))
    return storage.write_rows(pk.pack_stream(docs, SEQ_LEN, toy.EOS, 1000), folder, SEQ_LEN)


class BusyRowDataset(loader.RowDataset):
    """RowDataset that also burns ROW_WORK_S of CPU per row (busy wait, so the CPU stays busy)."""

    def __getitem__(self, k: int) -> ModelInput:
        end = time.perf_counter() + ROW_WORK_S
        while time.perf_counter() < end:
            pass
        return super().__getitem__(k)


def run(
    folder: Path, n_rows: int, gpu_step_s: float, busy: bool = False, **options: object
) -> dict[str, object]:
    """Median of 3 simulated epochs (global shuffle, new epoch each run)."""
    runs = []
    for epoch in range(3):
        order = shuffle.global_shuffle(n_rows, seed=0, epoch=epoch).tolist()
        if busy:
            dataset = BusyRowDataset(folder)
            batches = DataLoader(
                dataset,
                batch_size=BATCH,
                sampler=order,
                collate_fn=loader.collate_packed,
                drop_last=True,
                **options,  # type: ignore[arg-type]
            )
        else:
            batches = loader.make_loader(folder, order, BATCH, **options)
        runs.append(loader.train_loop(batches, gpu_step_s))
    best = sorted(runs, key=lambda r: r["total_s"])[1]
    return {**best, "total_s_runs": [r["total_s"] for r in runs]}


def rows_seen(batches: object) -> dict[str, int]:
    """How many rows one epoch delivers, and how many of them are distinct."""
    seen: Counter[bytes] = Counter()
    for batch in batches:  # type: ignore[attr-defined]
        for row in batch["input_ids"]:
            seen[row.numpy().tobytes()] += 1
    return {"rows_delivered": sum(seen.values()), "distinct_rows": len(seen)}


def main() -> None:
    """One process, then workers (map-style), and the stream bug."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        n_rows = build_store(folder)
        results = {
            "one_process_data_only": run(folder, n_rows, 0.0),
            "one_process": run(folder, n_rows, GPU_STEP_S),
        }
        for w in (1, 2, 4):
            results[f"workers_{w}"] = run(folder, n_rows, GPU_STEP_S, num_workers=w)
        for w in (0, 1, 2, 4):
            results[f"heavy_rows_workers_{w}"] = run(
                folder, n_rows, GPU_STEP_S, busy=True, num_workers=w
            )
        stream = {}
        for w in (0, 4):
            dataset = loader.NaiveStreamDataset(folder, seed=0, epoch=0, block=100, window=1000)
            batches = loader.make_stream_loader(dataset, BATCH, num_workers=w)
            stream[f"workers_{w}"] = rows_seen(batches)
            fixed = loader.ShardedStreamDataset(folder, seed=0, epoch=0, block=100, window=1000)
            batches = loader.make_stream_loader(fixed, BATCH, num_workers=w)
            stream[f"sharded_workers_{w}"] = rows_seen(batches)
        for rank in (0, 1):
            fixed = loader.ShardedStreamDataset(folder, 0, 0, 100, 1000, rank=rank, world=2)
            batches = loader.make_stream_loader(fixed, BATCH, num_workers=2)
            stream[f"sharded_rank_{rank}_of_2_workers_2"] = rows_seen(batches)
        results["stream_one_epoch"] = stream  # type: ignore[assignment]
    for name, r in results.items():
        print(name, r)
    OUT.write_text(
        json.dumps(
            {
                "label": "measured; GPU step and heavy-row work are simulated",
                "row_work_s": ROW_WORK_S,
                "data": f"toy_corpus({N_DOCS}, seed=0) packed at {SEQ_LEN}: {n_rows} rows",
                "batch_rows": BATCH,
                "gpu_step_s": GPU_STEP_S,
                "power_policy": power_policy(),
                "runs": results,
                "median_note": "the run with the median total_s",
            },
            indent=1,
        )
        + "\n"
    )


CRASH_AT = 150  # batches trained before the simulated crash


def resume_case(folder: Path, stateful: bool, workers: int) -> dict[str, object]:
    """Crash after CRASH_AT batches, then resume three ways; count repeats and time the resume."""
    from torchdata.stateful_dataloader import StatefulDataLoader

    def dataset() -> torch.utils.data.IterableDataset[ModelInput]:
        kind = loader.ResumableStreamDataset if stateful else loader.ShardedStreamDataset
        return kind(folder, seed=0, epoch=0, block=100, window=1000)

    def make() -> StatefulDataLoader:
        return StatefulDataLoader(
            dataset(),
            batch_size=BATCH,
            collate_fn=loader.collate_packed,
            drop_last=True,
            num_workers=workers,
        )

    full = rows_list(make())
    first = make()
    it = iter(first)
    before = [r.numpy().tobytes() for _ in range(CRASH_AT) for r in next(it)["input_ids"]]
    checkpoint = first.state_dict()
    del it, first

    restart = rows_list(make())  # no checkpoint: the epoch starts again from row 0
    second = make()
    start = time.perf_counter()
    second.load_state_dict(checkpoint)
    it2 = iter(second)
    first_after = next(it2)
    resume_s = time.perf_counter() - start
    after = [r.numpy().tobytes() for r in first_after["input_ids"]] + [
        r.numpy().tobytes() for b in it2 for r in b["input_ids"]
    ]
    return {
        "rows_per_epoch": len(full),
        "rows_before_crash": len(before),
        "restart_from_zero_rows_repeated": len(set(before) & set(restart)),
        "resumed_equals_uninterrupted": before + after == full,
        "first_batch_after_resume_ms": round(resume_s * 1000, 1),
    }


def rows_list(batches: object) -> list[bytes]:
    """Every row of every batch, in order, as bytes."""
    return [r.numpy().tobytes() for b in batches for r in b["input_ids"]]  # type: ignore[attr-defined]


def main_resume() -> None:
    """Crash and resume, with and without a dataset state."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        n_rows = build_store(folder)
        results = {}
        for workers in (0, 2):
            for stateful in (False, True):
                name = f"{'stateful' if stateful else 'fast_forward'}_workers_{workers}"
                results[name] = resume_case(folder, stateful, workers)
                print(name, results[name])
    OUT_RESUME.write_text(
        json.dumps(
            {
                "label": "measured",
                "data": f"toy store, {n_rows} rows, block shuffle 100 / window 1000",
                "batch_rows": BATCH,
                "crash_after_batches": CRASH_AT,
                "power_policy": power_policy(),
                "cases": results,
            },
            indent=1,
        )
        + "\n"
    )


STALL_EVERY, STALL_S = 200, 0.03  # simulated: one row in 200 waits 30 ms (a slow read)


class StallRowDataset(loader.RowDataset):
    """RowDataset where every STALL_EVERY-th row stalls STALL_S without using the CPU."""

    def __getitem__(self, k: int) -> ModelInput:
        if k % STALL_EVERY == 0:
            time.sleep(STALL_S)
        return super().__getitem__(k)


def epoch_starts(folder: Path, n_rows: int, persistent: bool, context: str) -> list[float]:
    """Wait for the first batch of each of 4 epochs, in ms (4 workers)."""
    sampler = loader.EpochSampler(n_rows, seed=0)
    dl = DataLoader(
        loader.RowDataset(folder),
        batch_size=BATCH,
        sampler=sampler,
        collate_fn=loader.collate_packed,
        drop_last=True,
        num_workers=4,
        persistent_workers=persistent,
        multiprocessing_context=context,
    )
    waits = []
    for epoch in range(4):
        sampler.set_epoch(epoch)
        start = time.perf_counter()
        for i, _ in enumerate(dl):
            if i == 0:
                waits.append(round((time.perf_counter() - start) * 1000, 1))
            if i == 20:  # the rest of the epoch does not change the start cost
                break
    return waits


def prefetch_case(folder: Path, n_rows: int, prefetch: int) -> dict[str, object]:
    """2 workers, rows that sometimes stall, simulated 5 ms GPU step; median of 3 epochs."""
    runs = []
    for epoch in range(3):
        order = shuffle.global_shuffle(n_rows, seed=0, epoch=epoch).tolist()
        dl = DataLoader(
            StallRowDataset(folder),
            batch_size=BATCH,
            sampler=order,
            collate_fn=loader.collate_packed,
            drop_last=True,
            num_workers=2,
            prefetch_factor=prefetch,
        )
        runs.append(loader.train_loop(dl, GPU_STEP_S))
    return {
        **sorted(runs, key=lambda r: r["total_s"])[1],
        "total_s_runs": [r["total_s"] for r in runs],
    }


def main_options() -> None:
    """Speed options: persistent_workers (fork and spawn) and prefetch_factor."""
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        n_rows = build_store(folder)
        starts = {
            f"{ctx}_persistent_{p}": epoch_starts(folder, n_rows, p, ctx)
            for ctx in ("fork", "spawn")
            for p in (False, True)
        }
        prefetch = {f"prefetch_{p}": prefetch_case(folder, n_rows, p) for p in (1, 2, 8)}
    for name, r in {**starts, **prefetch}.items():
        print(name, r)
    OUT_OPTIONS.write_text(
        json.dumps(
            {
                "label": "measured; GPU step and row stalls are simulated",
                "data": f"toy store, {n_rows} rows, batches of {BATCH}",
                "first_batch_ms_epochs_0_to_3_workers_4": starts,
                "prefetch_workers_2": prefetch,
                "stall": {"every_rows": STALL_EVERY, "seconds": STALL_S},
                "gpu_step_s": GPU_STEP_S,
                "power_policy": power_policy(),
            },
            indent=1,
        )
        + "\n"
    )


def loader_tokens_per_s(folder: Path, n_rows: int, seq_len: int, batch: int, workers: int) -> float:
    """Tokens per second the loader delivers with nothing else running (median of 3 epochs)."""
    rates = []
    for epoch in range(3):
        order = shuffle.global_shuffle(n_rows, seed=0, epoch=epoch).tolist()
        dl = loader.make_loader(folder, order, batch, num_workers=workers)
        start = time.perf_counter()
        n = sum(1 for _ in dl)
        rates.append(n * batch * seq_len / (time.perf_counter() - start))
    return round(statistics.median(rates))


def main_appetite() -> None:
    """Loader tokens/s at row length 2,048 against GPU tokens/s from 6N."""
    seq_len, batch = 2048, 8
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        docs = (d.ids for d in toy.toy_corpus(100_000, seed=0))
        n_rows = storage.write_rows(pk.pack_stream(docs, seq_len, toy.EOS, 1000), folder, seq_len)
        delivered = {
            f"workers_{w}": loader_tokens_per_s(folder, n_rows, seq_len, batch, w) for w in (0, 2)
        }
    gpus = {"A100": 312e12, "H100": 989e12}  # dense BF16 peak, from NVIDIA datasheets
    models = {"124M": 124e6, "0.5B": 0.5e9, "7B": 7e9}
    mfu = 0.4  # estimate: a well-tuned run reaches roughly 35-50 %
    appetite = {
        f"{g}_{m}": round(loader.gpu_tokens_per_s(n, peak, mfu))
        for g, peak in gpus.items()
        for m, n in models.items()
    }
    print("loader", delivered)
    print("gpu", appetite)
    OUT_APPETITE.write_text(
        json.dumps(
            {
                "label": "loader: measured (toy store, cached); GPU: estimate from 6N",
                "loader_tokens_per_s": delivered,
                "loader_setup": {"rows": n_rows, "seq_len": seq_len, "batch_rows": batch},
                "gpu_tokens_per_s": appetite,
                "gpu_assumptions": {"peak_bf16_flops": gpus, "mfu": mfu, "params": models},
                "power_policy": power_policy(),
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    if "--appetite" in sys.argv[1:]:
        main_appetite()
    elif "--resume" in sys.argv[1:]:
        main_resume()
    elif "--options" in sys.argv[1:]:
        main_options()
    else:
        main()
