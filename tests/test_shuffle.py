"""Order tests: every row is read once, and the skew of a batch is measured correctly."""

import numpy as np

from model_input import shuffle

# 12 rows of 10 tokens: 4 rows of source A, then 4 of B, then 4 of C; 1..4 documents per row
SOURCE_TOKENS = np.repeat(np.eye(3, dtype=np.int64) * 10, 4, axis=0)
DOCS_PER_ROW = np.tile(np.arange(1, 5, dtype=np.int64), 3)


def test_batches_cover_the_order_and_drop_the_rest() -> None:
    got = [b.tolist() for b in shuffle.batches(shuffle.file_order(10), 4)]
    assert got == [[0, 1, 2, 3], [4, 5, 6, 7]]  # rows 8 and 9 do not fill a batch


def test_file_order_gives_one_source_per_batch() -> None:
    rep = shuffle.skew_report(shuffle.file_order(12), SOURCE_TOKENS, DOCS_PER_ROW, 4)
    assert rep["batches"] == rep["batches_with_one_source"] == 3
    assert rep["largest_source_share"] == 1.0
    assert rep["largest_source_share_corpus"] == 0.3333


def test_a_mixed_order_reaches_the_corpus_share() -> None:
    mixed = np.array([0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11])  # A B C A B C ...
    rep = shuffle.skew_report(mixed, SOURCE_TOKENS, DOCS_PER_ROW, 3)
    assert rep["largest_source_share"] == 0.3333
    assert rep["batches_with_one_source"] == 0
    assert (rep["docs_per_row_lowest_batch"], rep["docs_per_row_highest_batch"]) == (1.0, 4.0)


def test_global_shuffle_is_a_permutation_that_changes_per_epoch() -> None:
    first = shuffle.global_shuffle(1000, seed=7, epoch=0)
    assert sorted(first.tolist()) == list(range(1000))  # every row once
    assert np.array_equal(first, shuffle.global_shuffle(1000, seed=7, epoch=0))  # repeatable
    assert not np.array_equal(first, shuffle.global_shuffle(1000, seed=7, epoch=1))


def test_window_shuffle_emits_every_row_once() -> None:
    for n, window in ((0, 5), (3, 5), (5, 5), (1000, 1), (1000, 64)):
        got = list(shuffle.window_shuffle(range(n), window, shuffle.epoch_rng(0, 0)))
        assert sorted(got) == list(range(n))
    assert list(shuffle.window_shuffle(range(9), 1, shuffle.epoch_rng(0, 0))) == list(range(9))


def test_window_shuffle_never_reads_far_ahead() -> None:
    got = list(shuffle.window_shuffle(range(2000), 50, shuffle.epoch_rng(0, 0)))
    assert max(row - position for position, row in enumerate(got)) <= 49


def test_block_shuffle_emits_every_row_once() -> None:
    for n, block, window in ((0, 4, 4), (10, 4, 1), (1000, 64, 200), (1000, 2000, 10)):
        got = list(shuffle.block_shuffle(n, block, window, seed=1, epoch=0))
        assert sorted(got) == list(range(n))


def test_window_of_one_keeps_blocks_whole() -> None:
    got = list(shuffle.block_shuffle(12, 4, 1, seed=3, epoch=0))
    blocks = [got[i : i + 4] for i in range(0, 12, 4)]
    assert sorted(blocks) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]


def test_changes_per_epoch_and_is_repeatable() -> None:
    def order(epoch: int) -> list[int]:
        return list(shuffle.block_shuffle(1000, 50, 200, seed=1, epoch=epoch))

    assert order(0) == order(0)
    assert order(0) != order(1)
