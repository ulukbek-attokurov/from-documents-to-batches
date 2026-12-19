"""Toy corpus tests."""

import statistics

from model_input import toy


def test_tokens_name_their_document_and_end_in_eos() -> None:
    docs = toy.toy_corpus(30, seed=1)
    assert [d.doc_id for d in docs] == list(range(1, 31))
    for d in docs:
        assert d.ids[-1] == toy.EOS
        assert {toy.doc_of(t) for t in d.ids[:-1]} == {d.doc_id}
        assert 2 <= len(d.ids) <= toy.MAX_LEN + 1


def test_sources_come_in_blocks_and_lengths_are_skewed() -> None:
    docs = toy.toy_corpus(3000, seed=0)
    src = "".join(d.source for d in docs)
    assert src == "A" * 1000 + "B" * 1000 + "C" * 1000
    lengths = [len(d.ids) - 1 for d in docs]
    assert 5 <= statistics.median(lengths) <= 8
    assert statistics.mean(lengths) > statistics.median(lengths)  # long tail, like real text
    assert toy.toy_corpus(30, seed=1) == toy.toy_corpus(30, seed=1)  # reproducible


def test_byte_tokenizer_round_trips_any_text() -> None:
    from model_input.byte_tokenizer import byte_decode, byte_encode

    for text in [*toy.TOY_TEXTS, "café", "Привет", "数据 🙂"]:
        ids = byte_encode(text)
        assert all(0 <= i < 256 for i in ids) and byte_decode(ids) == text
    assert len(byte_encode("cat")) == 3
    assert len(byte_encode("é")) == 2 and len(byte_encode("П")) == 2 and len(byte_encode("🙂")) == 4


def test_toy_bpe_merges_shorten_and_round_trip() -> None:
    from model_input import toy_bpe

    assert toy_bpe.merge([1, 2, 1, 2, 2], (1, 2), 9) == [9, 9, 2]
    assert toy_bpe.merge([1, 1, 1], (1, 1), 9) == [9, 1]  # non-overlapping, left to right
    merges = toy_bpe.train(toy.TOY_TEXTS, 10)
    assert [m[1] for m in merges] == list(range(256, 266))
    for t in [*toy.TOY_TEXTS, "the bat sat on a hat.", "Привет"]:
        assert toy_bpe.decode(toy_bpe.encode(t, merges), merges) == t
    from model_input.byte_tokenizer import byte_encode

    before = sum(len(byte_encode(t)) for t in toy.TOY_TEXTS)
    after = sum(len(toy_bpe.encode(t, merges)) for t in toy.TOY_TEXTS)
    assert after < before
