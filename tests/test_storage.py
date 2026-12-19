"""Storage tests: rows read back from disk are exactly the rows that were written."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import torch

from model_input import packing as pk
from model_input import shuffle, storage, toy
from model_input.targets import IGNORE


def _rows(n_docs: int = 500, seq_len: int = 32) -> list[pk.PackedRow]:
    docs = (d.ids for d in toy.toy_corpus(n_docs, seed=4))
    return list(pk.pack_stream(docs, seq_len, toy.EOS, buffer_size=100))


def test_pickle_round_trip(tmp_path: Path) -> None:
    rows = _rows()
    storage.save_pickle(rows, tmp_path / "rows.pkl")
    assert storage.load_pickle(tmp_path / "rows.pkl") == rows


def test_read_any_row(tmp_path: Path) -> None:
    rows = _rows()
    storage.save_pickle(rows, tmp_path / "rows.pkl")
    for k in (0, len(rows) // 2, len(rows) - 1):
        assert storage.read_row_pickle(tmp_path / "rows.pkl", k) == rows[k]


def _assert_same(a: pk.ModelInput, b: pk.ModelInput) -> None:
    for name in ("input_ids", "labels", "position_ids", "cu_seqlens"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype, name
        assert torch.equal(x, y), name


def test_files_by_hand(tmp_path: Path) -> None:
    # lengths 4, 5, 3, 6, 2 in buffers of 3 -> rows [5 4 .], [3 .......], [6 2 ..]
    docs = [[d * 100 + i for i in range(n)] for d, n in enumerate([4, 5, 3, 6, 2], start=1)]
    assert storage.write_rows(pk.pack_stream(docs, 10, toy.EOS, 3), tmp_path, 10) == 3
    assert np.fromfile(tmp_path / "ends.bin", dtype="<u4").tolist() == [5, 9, 3, 6, 8]
    assert np.fromfile(tmp_path / "row_ptr.bin", dtype="<u8").tolist() == [0, 2, 3, 5]
    assert (tmp_path / "tokens.bin").stat().st_size == 3 * 10 * 4
    assert storage.RowStore(tmp_path)[2].cu_seqlens.tolist() == [0, 6, 8, 10]


def test_every_row_equals_the_packed_one(tmp_path: Path) -> None:
    for seq_len in (16, 32, 98):
        rows = _rows(seq_len=seq_len)
        folder = tmp_path / str(seq_len)
        storage.write_rows(rows, folder, seq_len)
        store = storage.RowStore(folder)
        assert len(store) == len(rows)
        for k in reversed(range(len(rows))):  # any order works
            _assert_same(store[k], pk.model_input(rows[k]))


def test_large_token_ids_survive(tmp_path: Path) -> None:
    ids = [151_643, 151_000, 70_000, 5]  # above 65,535: uint16 would corrupt them
    storage.write_rows(pk.pack_stream([ids], 4, 0, 1), tmp_path, 4)
    assert storage.RowStore(tmp_path)[0].input_ids.tolist() == ids


def test_refuses_rows_cut_inside_a_document(tmp_path: Path) -> None:
    docs = [d.ids for d in toy.toy_corpus(200, seed=4)]
    with pytest.raises(ValueError, match="inside a document"):
        storage.write_rows(pk.concat_chunk(docs, 32), tmp_path, 32)
    with pytest.raises(FileNotFoundError):  # no meta.json: the unfinished folder is not readable
        storage.RowStore(tmp_path)


# ---------- assembled: documents -> packed rows -> disk -> mixed order ----------


def test_assemble_every_token_and_target_is_read_once_per_epoch(tmp_path: Path) -> None:
    seq_len = 32
    docs = [d.ids for d in toy.toy_corpus(1000, seed=5)]
    stream = pk.pack_stream(docs, seq_len, toy.EOS, buffer_size=100)
    n = storage.write_rows(stream, tmp_path, seq_len)  # rows go to disk one by one
    store = storage.RowStore(tmp_path)

    pairs = sorted(pair for ids in docs for pair in pairwise(ids))
    for epoch in (0, 1):
        seen: list[tuple[int, int]] = []
        for k in shuffle.block_shuffle(n, block=10, window=100, seed=0, epoch=epoch):
            row = store[k]
            kept = row.labels != IGNORE
            seen += zip(row.input_ids[kept].tolist(), row.labels[kept].tolist(), strict=True)
        assert sorted(seen) == pairs  # nothing lost, repeated or joined across documents
