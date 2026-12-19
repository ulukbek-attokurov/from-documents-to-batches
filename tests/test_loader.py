"""Loader tests: batches hold exactly the stored rows, in the requested order."""

from pathlib import Path

import pytest
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from model_input import loader, storage, toy
from model_input import packing as pk

SEQ_LEN = 32


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    docs = (d.ids for d in toy.toy_corpus(400, seed=6))
    storage.write_rows(pk.pack_stream(docs, SEQ_LEN, toy.EOS, 50), tmp_path, SEQ_LEN)
    return tmp_path


def test_default_collate_fails_on_packed_rows(folder: Path) -> None:
    store = storage.RowStore(folder)
    sizes = {len(store[k].cu_seqlens) for k in range(len(store))}
    assert len(sizes) > 1  # rows hold different numbers of documents
    as_dicts = [vars(store[k]) for k in range(len(store))]  # the usual form of a dataset item
    with pytest.raises(RuntimeError, match="equal size"):
        torch.utils.data.default_collate(as_dicts)


def test_collate_by_hand() -> None:
    def row(cu: list[int]) -> pk.ModelInput:
        z = torch.zeros(4, dtype=torch.int64)
        return pk.ModelInput(z, z, z, torch.tensor(cu, dtype=torch.int32))

    batch = loader.collate_packed([row([0, 3, 4]), row([0, 1, 4])])
    assert batch["cu_seqlens"].tolist() == [0, 3, 4, 5, 8]  # row 1 starts at token 4
    assert batch["cu_seqlens"].dtype == torch.int32
    assert batch["max_seqlen"] == 3
    assert batch["input_ids"].shape == (2, 4)


def test_batches_follow_the_order(folder: Path) -> None:
    store = storage.RowStore(folder)
    order = list(reversed(range(len(store))))
    got = list(loader.make_loader(folder, order, batch_size=4))
    assert len(got) == len(store) // 4  # drop_last
    for b, batch in enumerate(got):
        rows = order[b * 4 : (b + 1) * 4]
        assert torch.equal(batch["input_ids"], torch.stack([store[k].input_ids for k in rows]))
        segments = sum(len(store[k].cu_seqlens) - 1 for k in rows)
        assert len(batch["cu_seqlens"]) == segments + 1
        assert batch["cu_seqlens"][-1] == 4 * SEQ_LEN


def _rows(batches: object) -> list[bytes]:
    return [r.numpy().tobytes() for b in batches for r in b["input_ids"]]  # type: ignore[attr-defined]


def test_map_style_workers_keep_the_order(folder: Path) -> None:
    order = list(reversed(range(len(storage.RowStore(folder)))))
    one = _rows(loader.make_loader(folder, order, batch_size=4))
    assert _rows(loader.make_loader(folder, order, batch_size=4, num_workers=2)) == one


def test_stream_with_workers_repeats_every_row(folder: Path) -> None:
    def stream() -> loader.NaiveStreamDataset:
        return loader.NaiveStreamDataset(folder, seed=0, epoch=0, block=8, window=32)

    alone = _rows(loader.make_stream_loader(stream(), batch_size=1))
    with_3 = _rows(loader.make_stream_loader(stream(), batch_size=1, num_workers=3))
    assert len(alone) == len(set(alone)) == len(storage.RowStore(folder))
    assert len(with_3) == 3 * len(alone)  # the bug: each worker ran the whole epoch
    assert set(with_3) == set(alone)


def test_shard_by_hand() -> None:
    order = [9, 2, 7, 4, 5, 11, 0, 3, 6, 10, 8, 1]  # 12 rows, 2 ranks x 2 workers = 4 readers
    got = {(r, w): list(loader.shard(order, 12, r, 2, w, 2)) for r in (0, 1) for w in (0, 1)}
    assert got == {(0, 0): [9, 5, 6], (0, 1): [2, 11, 10], (1, 0): [7, 0, 8], (1, 1): [4, 3, 1]}
    assert list(loader.shard(order[:11], 11, 1, 2, 1, 2)) == [4, 3]  # 11 rows: 8 used, 2 each


def test_workers_read_every_row_once(folder: Path) -> None:
    def rows(workers: int) -> list[bytes]:
        dataset = loader.ShardedStreamDataset(folder, seed=0, epoch=0, block=8, window=32)
        return _rows(loader.make_stream_loader(dataset, batch_size=1, num_workers=workers))

    n = len(storage.RowStore(folder))
    for workers in (0, 3):
        got = rows(workers)
        assert len(got) == len(set(got)) == n - n % max(workers, 1)


def test_ranks_split_the_epoch_evenly(folder: Path) -> None:
    per_rank = []
    for rank in (0, 1):
        dataset = loader.ShardedStreamDataset(folder, 0, 0, 8, 32, rank=rank, world=2)
        per_rank.append(_rows(loader.make_stream_loader(dataset, batch_size=1, num_workers=2)))
    assert len(per_rank[0]) == len(per_rank[1])  # unequal counts would hang distributed training
    assert not set(per_rank[0]) & set(per_rank[1])  # no row on both GPUs
    n = len(storage.RowStore(folder))
    assert len(per_rank[0]) * 2 == n - n % 4


def _stateful(dataset: torch.utils.data.Dataset, workers: int) -> StatefulDataLoader:  # type: ignore[type-arg]
    return StatefulDataLoader(
        dataset,
        batch_size=4,
        collate_fn=loader.collate_packed,
        drop_last=True,
        num_workers=workers,
    )


def test_map_style_resume_by_hand() -> None:
    assert loader.resume_order(list(range(10)), batches_done=2, batch_size=3) == [6, 7, 8, 9]


@pytest.mark.parametrize("workers", [0, 2])
def test_crash_and_resume_gives_the_uninterrupted_epoch(folder: Path, workers: int) -> None:
    def dataset() -> loader.ResumableStreamDataset:
        return loader.ResumableStreamDataset(folder, seed=0, epoch=0, block=8, window=32)

    full = _rows(_stateful(dataset(), workers))

    first = _stateful(dataset(), workers)
    it = iter(first)
    before = [r.numpy().tobytes() for _ in range(5) for r in next(it)["input_ids"]]
    checkpoint = first.state_dict()  # saved after 5 batches; then the process "crashes"
    del it, first

    second = _stateful(dataset(), workers)
    second.load_state_dict(checkpoint)
    assert before + _rows(second) == full  # same rows, same order: nothing repeated or skipped


def test_wrong_seed_is_refused(folder: Path) -> None:
    ds = loader.ResumableStreamDataset(folder, seed=0, epoch=0, block=8, window=32)
    with pytest.raises(ValueError, match="another seed"):
        ds.load_state_dict({"seed": 1, "epoch": 0, "rows_done": 3})


def test_epoch_sampler_changes_order_with_persistent_workers(folder: Path) -> None:
    n = len(storage.RowStore(folder))
    sampler = loader.EpochSampler(n, seed=0)
    dl = torch.utils.data.DataLoader(
        loader.RowDataset(folder),
        batch_size=4,
        sampler=sampler,
        collate_fn=loader.collate_packed,
        num_workers=2,
        persistent_workers=True,
    )
    epochs = []
    for e in range(2):
        sampler.set_epoch(e)
        epochs.append(_rows(dl))
    assert epochs[0] != epochs[1]
    assert sorted(epochs[0]) == sorted(epochs[1])  # same rows, new order


def test_stream_with_persistent_workers_repeats_the_old_order(folder: Path) -> None:
    dataset = loader.ShardedStreamDataset(folder, seed=0, epoch=0, block=8, window=32)
    dl = loader.make_stream_loader(dataset, batch_size=4, num_workers=2, persistent_workers=True)
    first = _rows(dl)
    dataset.epoch = 1  # changes the main process copy only
    assert _rows(dl) == first  # the workers still shuffle with epoch 0


def test_gpu_tokens_per_s_by_hand() -> None:
    # 1e9 parameters, 600 TFLOP/s peak, 50 % MFU: 3e14 / 6e9 = 50,000 tokens per second
    assert loader.gpu_tokens_per_s(1e9, 600e12, 0.5) == pytest.approx(50_000)
