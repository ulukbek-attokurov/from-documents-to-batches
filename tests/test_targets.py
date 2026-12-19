"""Next-token targets and padded rows."""

from model_input import targets, toy


def test_next_token_pairs() -> None:
    inputs, labels = targets.next_token_pairs([301, 302, 303, toy.EOS])
    assert inputs == [301, 302, 303]
    assert labels == [302, 303, toy.EOS]  # the last label is EOS: the model learns to stop
    assert targets.next_token_pairs([toy.EOS]) == ([], [])  # one id: nothing to predict
    for d in toy.toy_corpus(50, seed=2):
        x, y = targets.next_token_pairs(d.ids)
        assert len(x) == len(y) == len(d.ids) - 1
        assert all(b == a + 1 or b == toy.EOS for a, b in zip(x, y, strict=True))


def test_short_doc_is_padded() -> None:
    # toy pad_id == EOS == 0, the same trap as Qwen (pad id 151643 == <|endoftext|>)
    row = targets.pad_row([301, 302, 303, toy.EOS], 6, toy.EOS)
    assert row.input_ids == [301, 302, 303, toy.EOS, toy.EOS, toy.EOS]
    assert row.attention_mask == [1, 1, 1, 0, 0, 0]
    I = targets.IGNORE  # noqa: E741
    assert row.labels == [302, 303, toy.EOS, I, I, I]
    assert row.labels[2] == toy.EOS  # the real EOS target survives: padding is marked by position


def test_exact_fit_and_long_doc() -> None:
    exact = targets.pad_row([301, 302, 303, 304, toy.EOS], 4, toy.EOS)
    assert exact.input_ids == [301, 302, 303, 304]
    assert exact.labels == [302, 303, 304, toy.EOS]
    assert exact.attention_mask == [1, 1, 1, 1]
    long = targets.pad_row([*range(501, 511), toy.EOS], 4, toy.EOS)
    assert long.input_ids == [501, 502, 503, 504]  # truncated: the first 4 pairs
    assert long.labels == [502, 503, 504, 505]  # no EOS target: the model never sees this doc end
    assert long.attention_mask == [1, 1, 1, 1]


def test_every_row_has_seq_len_and_consistent_masks() -> None:
    docs = [d.ids for d in toy.toy_corpus(200, seed=3)]
    for seq_len in (8, 32, toy.MAX_LEN):
        for ids in docs:
            r = targets.pad_row(ids, seq_len, toy.EOS)
            assert len(r.input_ids) == len(r.labels) == len(r.attention_mask) == seq_len
            real = min(len(ids) - 1, seq_len)
            assert r.attention_mask == [1] * real + [0] * (seq_len - real)
            assert r.labels[real:] == [targets.IGNORE] * (seq_len - real)
            assert targets.IGNORE not in r.labels[:real]


def test_pad_batch_returns_one_row_per_doc() -> None:
    docs = [[301, 302, 303, toy.EOS], [401, toy.EOS]]
    rows = targets.pad_batch(docs, 4, toy.EOS)
    assert rows == [targets.pad_row(ids, 4, toy.EOS) for ids in docs]


def test_padding_report() -> None:
    docs = [[301, 302, 303, toy.EOS], [401, toy.EOS]]  # 3 + 1 pairs in 2 rows of 4 slots
    rep = targets.padding_report(docs, 4, toy.EOS)
    assert rep["slots"] == 8
    assert rep["padding_share"] == 0.5  # 4 of 8 slots are padding
    assert rep["truncated_docs"] == 0
    assert rep["targets_lost_share"] == 0.0
