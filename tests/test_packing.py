"""Packing: concat + chunk, boundaries, next-fit, best-fit decreasing, streaming."""

from collections.abc import Iterator
from itertools import count, pairwise

import numpy as np
import torch

from model_input import packing as pk
from model_input import toy
from model_input.targets import IGNORE

E = toy.EOS
DOCS = [[101, 102, 103, E], [201, E], [301, 302, 303, 304, 305, E]]  # 12 tokens


def test_chunk_shifts_labels_by_one() -> None:
    rows = pk.chunk(list(range(10)), 4)
    assert rows == [([0, 1, 2, 3], [1, 2, 3, 4]), ([4, 5, 6, 7], [5, 6, 7, 8])]
    # 10 tokens: row 3 would need labels up to index 12 -> dropped; 8 = last input, 9 never an input


def test_chunk_exact_fit_and_too_short() -> None:
    assert pk.chunk(list(range(9)), 4) == [
        ([0, 1, 2, 3], [1, 2, 3, 4]),
        ([4, 5, 6, 7], [5, 6, 7, 8]),
    ]
    assert pk.chunk(list(range(4)), 4) == []  # 4 inputs need a 5th token as the last label


def test_concat_chunk_on_three_docs() -> None:
    rows = pk.concat_chunk(DOCS, 4)
    assert [r.input_ids for r in rows] == [[101, 102, 103, E], [201, E, 301, 302]]
    assert rows[0].labels == [102, 103, E, 201]  # EOS predicts doc 2's first token: a leak
    assert rows[0].seg_ids == [0, 0, 0, 0] and rows[0].label_seg_ids == [0, 0, 0, 1]
    assert rows[1].seg_ids == [1, 1, 2, 2]  # one row, two documents
    assert all(len(r.input_ids) == len(r.labels) == 4 for r in rows)


def test_every_token_is_a_label_once_on_toy() -> None:
    docs = [d.ids for d in toy.toy_corpus(300, seed=4)]
    rows = pk.concat_chunk(docs, 32)
    stream, _ = pk.concat(docs)
    labels = [t for r in rows for t in r.labels]
    assert labels == stream[1 : 1 + len(labels)]  # contiguous, no gap, no repeat
    assert len(stream) - 1 - len(labels) < 32  # only the tail is dropped


def test_positions_restart_per_segment() -> None:
    assert pk.position_ids([0, 0, 0, 0]) == [0, 1, 2, 3]
    assert pk.position_ids([1, 1, 2, 2]) == [0, 1, 0, 1]
    assert pk.position_ids([7, 8, 8, 9, 9, 9]) == [0, 0, 1, 0, 1, 2]  # row starts mid-doc 7


def test_boundary_labels_by_segment_not_value() -> None:
    rows = pk.concat_chunk(DOCS, 4)
    r0 = pk.boundary_labels(rows[0].labels, rows[0].seg_ids, rows[0].label_seg_ids)
    assert r0 == [102, 103, E, IGNORE]  # real EOS target kept, cross-doc target ignored
    r1 = pk.boundary_labels(rows[1].labels, rows[1].seg_ids, rows[1].label_seg_ids)
    assert r1 == [E, IGNORE, 302, 303]  # doc 2's EOS kept; EOS -> 301 ignored


def test_no_cross_doc_targets_on_toy() -> None:
    for r in pk.concat_chunk([d.ids for d in toy.toy_corpus(300, seed=5)], 32):
        lab = pk.boundary_labels(r.labels, r.seg_ids, r.label_seg_ids)
        for x, y in zip(r.input_ids, lab, strict=True):
            assert y in (IGNORE, E) or toy.doc_of(y) == toy.doc_of(x)


def test_cu_seqlens() -> None:
    assert pk.cu_seqlens([4, 4, 4, 5, 6, 6]) == [0, 3, 4, 6]
    assert pk.cu_seqlens([0, 0, 0, 0]) == [0, 4]
    assert pk.cu_seqlens([1, 2, 3]) == [0, 1, 2, 3]


def test_mask_matches_segments_on_toy() -> None:
    for r in pk.concat_chunk([d.ids for d in toy.toy_corpus(100, seed=6)], 16):
        cu = pk.cu_seqlens(r.seg_ids)
        m = pk.block_causal_mask(cu)
        s = np.array(r.seg_ids)
        want = np.tril(np.ones((16, 16), dtype=bool)) & (s[:, None] == s[None, :])
        assert (m == want).all()
        assert (np.array(pk.position_ids(r.seg_ids)) == m.sum(axis=1) - 1).all()


# ---------- assemble ----------


def test_assemble_three_boundary_views_agree_on_toy() -> None:
    docs = [d.ids for d in toy.toy_corpus(300, seed=7)]
    for seq_len in (8, 32, toy.MAX_LEN):
        for mi in pk.pack_with_boundaries(docs, seq_len):
            cu = mi.cu_seqlens.tolist()
            assert mi.cu_seqlens.dtype == torch.int32 and mi.input_ids.dtype == torch.int64
            assert cu[0] == 0 and cu[-1] == seq_len and cu == sorted(set(cu))
            mask = pk.block_causal_mask(cu)
            # positions agree with the mask: position = visible tokens - 1
            assert (mi.position_ids.numpy() == mask.sum(axis=1) - 1).all()
            # positions restart exactly at the cu_seqlens starts
            assert [i for i, p in enumerate(mi.position_ids.tolist()) if p == 0] == cu[:-1]
            # ignored labels sit only on the last position of a segment
            ignored = [i for i, y in enumerate(mi.labels.tolist()) if y == IGNORE]
            assert set(ignored) <= {c - 1 for c in cu[1:]}
            assert {c - 1 for c in cu[1:-1]} <= set(ignored)  # every inner boundary is ignored


def test_assemble_no_leak_left_on_toy() -> None:
    rows = pk.concat_chunk([d.ids for d in toy.toy_corpus(1000, seed=8)], 32)
    rep = pk.boundary_report(rows)
    assert rep["cross_doc_label_share"] == 0.0
    assert rep["tokens_seeing_other_docs_share"] == 0.0
    assert rep["ignored_label_share"] > 0  # the price: one ignored target per boundary


def test_split_long_keeps_every_pair_once() -> None:
    assert pk.split_long([[1, 2, 3], [1, 2, 3, 4, 5, 6]], 4) == [[1, 2, 3], [1, 2, 3, 4], [4, 5, 6]]
    for n in range(1, 20):
        ids = list(range(n))
        pieces = pk.split_long([ids], 5)
        assert all(len(p) <= 5 for p in pieces)
        pairs = [pair for p in pieces for pair in pairwise(p)]
        assert pairs == list(pairwise(ids))


def test_next_fit_by_hand() -> None:
    assert pk.next_fit([4, 5, 3, 6, 2], 10) == [[0, 1], [2, 3], [4]]


def test_next_fit_exact_fit_shares_the_row() -> None:
    assert pk.next_fit([6, 4, 1], 10) == [[0, 1], [2]]


def test_next_fit_edges() -> None:
    assert pk.next_fit([], 10) == []  # no documents, no rows
    assert pk.next_fit([10, 10], 10) == [[0], [1]]  # no empty row in front
    assert pk.next_fit([3], 10) == [[0]]  # the last open row is kept


def test_next_fit_on_toy() -> None:
    for seq_len in (16, 32, 64, 98):
        docs = pk.split_long([d.ids for d in toy.toy_corpus(1000, seed=9)], seq_len)
        lengths = [len(ids) for ids in docs]
        placement = pk.next_fit(lengths, seq_len)
        assert [d for row in placement for d in row] == list(range(len(docs)))  # order kept
        fill = [sum(lengths[d] for d in row) for row in placement]
        assert max(fill) <= seq_len
        # a new row was opened only because the next document did not fit
        assert all(
            f + lengths[row[0]] > seq_len for f, row in zip(fill, placement[1:], strict=False)
        )


def test_rows_respect_boundaries_and_padding() -> None:
    row = pk.rows_from_placement(DOCS, [[0, 1]], 8, pad_id=E)[0]
    assert row.input_ids == [101, 102, 103, E, 201, E, E, E]  # pad id == EOS: told apart by segment
    mi = pk.model_input(row)
    assert mi.labels.tolist() == [102, 103, E, IGNORE, E, IGNORE, IGNORE, IGNORE]
    assert mi.position_ids.tolist() == [0, 1, 2, 3, 0, 1, 0, 1]
    assert mi.cu_seqlens.tolist() == [0, 4, 6, 8]  # the padding is a segment of its own


def test_bfd_by_hand() -> None:
    # the next-fit example: next-fit needs 3 rows, 20 tokens fit exactly in 2
    assert pk.best_fit_decreasing([4, 5, 3, 6, 2], 10) == [[3, 0], [1, 2, 4]]


def test_bfd_edges() -> None:
    assert pk.best_fit_decreasing([], 10) == []
    assert pk.best_fit_decreasing([10, 10], 10) == [[0], [1]]
    assert pk.best_fit_decreasing([5, 5, 5], 10) == [[0, 1], [2]]  # ties keep arrival order


def test_bfd_takes_the_fullest_row_not_the_first() -> None:
    # after 8, 6, 3 the rooms are [2, 1]: the 1 fills row 1 exactly, although row 0 also has space
    assert pk.best_fit_decreasing([8, 6, 3, 1], 10) == [[0], [1, 2, 3]]


def test_bfd_on_toy() -> None:
    for seq_len in (16, 32, 64, 98):
        docs = pk.split_long([d.ids for d in toy.toy_corpus(1000, seed=9)], seq_len)
        lengths = [len(ids) for ids in docs]
        before = list(lengths)
        placement = pk.best_fit_decreasing(lengths, seq_len)
        assert lengths == before  # the caller's list is not reordered
        assert sorted(d for row in placement for d in row) == list(range(len(docs)))  # each once
        assert max(sum(lengths[d] for d in row) for row in placement) <= seq_len
        assert len(placement) <= len(pk.next_fit(lengths, seq_len))


def _tokens(rows: list[pk.PackedRow]) -> list[int]:
    return [
        t for r in rows for t, seg in zip(r.input_ids, r.seg_ids, strict=True) if seg != pk.PAD_SEG
    ]


def test_stream_by_hand() -> None:
    # lengths 4, 5, 3, 6, 2 in buffers of 3: [4, 5, 3] -> 5+4, 3 and [6, 2] -> 6+2
    docs = [[d * 100 + i for i in range(n)] for d, n in enumerate([4, 5, 3, 6, 2], start=1)]
    rows = list(pk.pack_stream(docs, 10, pad_id=E, buffer_size=3))
    starts = [[t // 100 for t in r.input_ids if t % 100 == 0 and t != E] for r in rows]
    assert starts == [[2, 1], [3], [4, 5]]


def test_one_big_buffer_equals_best_fit_decreasing() -> None:
    docs = [d.ids for d in toy.toy_corpus(1000, seed=9)]
    pieces = pk.split_long(docs, 64)
    placement = pk.best_fit_decreasing([len(p) for p in pieces], 64)
    whole = pk.rows_from_placement(pieces, placement, 64, E)
    assert list(pk.pack_stream(docs, 64, E, buffer_size=len(pieces))) == whole


def test_keeps_every_token_on_toy() -> None:
    docs = [d.ids for d in toy.toy_corpus(1000, seed=9)]
    for seq_len in (16, 32, 64, 98):
        for buffer_size in (1, 7, 100):
            rows = list(pk.pack_stream(docs, seq_len, E, buffer_size))
            expected = [t for p in pk.split_long(docs, seq_len) for t in p]
            assert sorted(_tokens(rows)) == sorted(expected)
            assert all(len(r.input_ids) == seq_len for r in rows)


def test_reads_only_one_buffer_ahead() -> None:
    read = 0

    def endless() -> Iterator[list[int]]:
        nonlocal read
        for d in count(1):
            read += 1
            yield [d * 100 + 1, d * 100 + 2, E]

    rows = pk.pack_stream(endless(), 8, E, buffer_size=10)
    next(rows)  # an endless stream still gives a first row
    assert read == 10


def test_room_index_by_hand() -> None:
    assert pk.best_fit_decreasing_indexed([4, 5, 3, 6, 2], 10) == [[3, 0], [1, 2, 4]]
    assert pk.best_fit_decreasing_indexed([8, 6, 3, 1], 10) == [[0], [1, 2, 3]]
    assert pk.best_fit_decreasing_indexed([5, 5, 5], 10) == [[0, 1], [2]]
    assert pk.best_fit_decreasing_indexed([], 10) == []


def test_stream_same_rows_as_bfd_on_random_lengths() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        seq_len = int(rng.integers(2, 65))
        lengths = rng.integers(1, seq_len + 1, size=int(rng.integers(0, 120))).tolist()
        expected = pk.best_fit_decreasing(lengths, seq_len)
        assert pk.best_fit_decreasing_indexed(lengths, seq_len) == expected


def test_stream_same_rows_as_bfd_on_toy() -> None:
    for seq_len in (16, 32, 64, 98):
        pieces = pk.split_long([d.ids for d in toy.toy_corpus(2000, seed=9)], seq_len)
        lengths = [len(p) for p in pieces]
        expected = pk.best_fit_decreasing(lengths, seq_len)
        assert pk.best_fit_decreasing_indexed(lengths, seq_len) == expected
