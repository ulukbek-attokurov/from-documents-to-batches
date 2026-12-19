"""Packing masked chats for SFT."""

import pytest

from model_input import chat as ch
from model_input import sft_packing as sp
from model_input.targets import IGNORE


def _small_chat(chat_id: int = 1) -> sp.MaskedChat:
    user = ch.Turn(ch.USER, [chat_id * 1000 + 101])
    answer = ch.Turn(ch.ASSISTANT, [chat_id * 1000 + 201, chat_id * 1000 + 202])
    return sp.masked_chats([ch.ToyChat(chat_id, [user, answer])])[0]


def test_pad_chat_keeps_mask_and_marks_padding() -> None:
    c = _small_chat()  # <s> user \n 1101 </s> \n <s> asst \n 1201 1202 </s> \n  -> 13 ids, 12 pairs
    assert len(c.ids) == 13 and len(c.labels) == 12
    row = sp.pad_chat(c, seq_len=16)
    x = IGNORE
    assert row.labels == [x] * 8 + [1201, 1202, ch.IM_END] + [x] * 5
    assert row.input_ids[12:] == [sp.PAD_ID] * 4 and row.seg_ids == [1] * 12 + [-1] * 4
    cut = sp.pad_chat(c, seq_len=9)  # truncated inside the answer: only its first target survives
    assert cut.labels == [x] * 8 + [1201] and cut.seg_ids == [1] * 9


def test_report_on_toy_chats() -> None:
    chats = sp.masked_chats(ch.toy_chats(1000, seed=0))
    rows = [sp.pad_chat(c, sp.SEQ_LEN) for c in chats]
    rep = sp.row_report(rows, sp.answer_targets(chats))
    assert rep["rows"] == 1000 and rep["slots"] == 1000 * sp.SEQ_LEN
    assert 0.3 < rep["padding_share"] < 0.5  # one chat per row wastes a large share of slots
    assert (
        0 < rep["answer_targets_lost_share"] < 0.05
    )  # the 53 chats longer than the row lose a tail


def test_trains_only_answers() -> None:
    chats = sp.masked_chats(ch.toy_chats(300, seed=1))
    rep = sp.row_report([sp.pad_chat(c, sp.SEQ_LEN) for c in chats], sp.answer_targets(chats))
    assert rep["trained_not_answer_share"] == 0.0


def test_pretraining_packer_fills_rows_but_drops_the_mask() -> None:
    a, b = _small_chat(1), _small_chat(2)  # 13 ids each
    rows = sp.pack_like_pretraining([a, b], seq_len=32)
    assert len(rows) == 1 and rows[0].input_ids[:26] == a.ids + b.ids
    labels = rows[0].labels
    assert labels[:12] == a.ids[1:]  # every next token is a target again: the mask is gone
    assert labels[12] == IGNORE  # boundary: a's last token does not predict b's first
    assert rows[0].answer[8:11] == [True, True, True] and not any(rows[0].answer[:8])
    chats = sp.masked_chats(ch.toy_chats(1000, seed=0))
    rep = sp.row_report(sp.pack_like_pretraining(chats, sp.SEQ_LEN), sp.answer_targets(chats))
    assert rep["padding_share"] < 0.05
    assert rep["trained_not_answer_share"] > 0.5


def test_pack_pairs_by_hand() -> None:
    a, b = _small_chat(1), _small_chat(2)  # 12 pairs each
    (row,) = sp.pack_pairs([a, b], seq_len=32)
    x = IGNORE
    assert row.input_ids == a.inputs + b.inputs + [sp.PAD_ID] * 8
    # the mask travels with the pairs; a's last label is its own (\n, masked), not b's first
    assert (
        row.labels
        == [x] * 8 + [1201, 1202, ch.IM_END, x] + [x] * 8 + [2201, 2202, ch.IM_END, x] + [x] * 8
    )
    mi = sp.model_input(row)
    assert mi.position_ids.tolist() == list(range(12)) + list(range(12)) + list(range(8))
    assert mi.cu_seqlens.tolist() == [0, 12, 24, 32]


def test_on_toy_chats_mask_kept_and_chats_isolated() -> None:
    from model_input.packing import block_causal_mask

    chats = sp.masked_chats(ch.toy_chats(1000, seed=0))
    rows = sp.pack_pairs(chats, sp.SEQ_LEN)
    rep = sp.row_report(rows, sp.answer_targets(chats))
    assert rep["trained_not_answer_share"] == 0.0 and rep["padding_share"] < 0.05
    padded = sp.row_report([sp.pad_chat(c, sp.SEQ_LEN) for c in chats], sp.answer_targets(chats))
    assert rep["answer_targets_lost_share"] == padded["answer_targets_lost_share"]  # same cut
    placed = [
        s
        for r in rows
        for i, s in enumerate(r.seg_ids)
        if s != -1 and (i == 0 or r.seg_ids[i - 1] != s)
    ]
    assert sorted(placed) == [c.chat_id for c in chats]  # every chat once, in one contiguous run
    for r in rows[:50]:
        mask = block_causal_mask(sp.model_input(r).cu_seqlens.tolist())
        seg = r.seg_ids
        i, j = mask.nonzero()
        assert all(seg[p] == seg[q] for p, q in zip(i, j, strict=True))  # no attention across chats


def _two_exchange_chat() -> sp.MaskedChat:
    turns = [
        ch.Turn(ch.USER, [1101]),
        ch.Turn(ch.ASSISTANT, [1201, 1202]),
        ch.Turn(ch.USER, [1301]),
        ch.Turn(ch.ASSISTANT, [1401]),
    ]
    return sp.masked_chats([ch.ToyChat(1, turns)])[0]  # 25 ids, 24 pairs


def test_policies_by_hand() -> None:
    c = _two_exchange_chat()
    assert sp.exchange_starts(c) == [0, 13]
    assert sp.answer_spans(c.labels) == [(8, 11), (21, 23)]
    assert sp.keep_ranges(c, 16, "truncate") == [(0, 16)]
    assert sp.keep_ranges(c, 16, "drop") == []
    assert sp.keep_ranges(c, 16, "split") == [(0, 13), (13, 24)]
    assert sp.keep_ranges(c, 30, "split") == [(0, 24)]  # fits: one piece
    trunc = sp.long_chat_report([c], 22, "truncate")  # answer 2 keeps its first target only
    assert trunc["answers_whole"] == 1 and trunc["answers_cut_stop_lost"] == 1
    assert trunc["answer_targets_lost"] == 1
    split = sp.long_chat_report([c], 16, "split")
    assert (split["answers_whole"], split["answers_without_earlier_turns"]) == (2, 1)
    rows = sp.pack_pairs([c], 16, policy="split")
    segs = {s for r in rows for s in r.seg_ids} - {-1}
    assert segs == {1, 1 + sp.SPLIT_SEG}  # two pieces, two segments, never merged


def test_split_keeps_every_answer_on_toy_chats() -> None:
    chats = sp.masked_chats(ch.toy_chats(1000, seed=0))
    offered = sp.answer_targets(chats)
    rep = {
        p: sp.row_report(sp.pack_pairs(chats, sp.SEQ_LEN, policy=p), offered) for p in sp.POLICIES
    }
    assert rep["split"]["answer_targets_lost_share"] == 0.0
    assert (
        rep["drop"]["answer_targets_lost_share"] > rep["truncate"]["answer_targets_lost_share"] > 0
    )
    assert all(r["trained_not_answer_share"] == 0.0 for r in rep.values())


def test_hf_flattening_trains_the_same_pairs() -> None:
    transformers = pytest.importorskip("transformers")
    collate = transformers.DataCollatorWithFlattening(
        return_tensors="np", return_flash_attn_kwargs=True
    )
    a, b = _small_chat(1), _small_chat(2)
    pieces = sp.make_pieces([a, b], 32, "split")
    out = collate([sp.hf_feature(p) for p in pieces])
    batch = {k: out[k][0].tolist() for k in ("input_ids", "labels", "position_ids")}
    x = IGNORE
    assert batch["input_ids"] == a.ids + b.ids  # HF keeps all 13 tokens of each chat
    #  HF labels are unshifted: [-100] + labels[1:]; the answer sits one slot to the right of ours
    assert batch["labels"] == [x] * 9 + [1201, 1202, ch.IM_END, x] + [x] * 9 + [2201, 2202, 2, x]
    assert out["cu_seq_lens_q"].tolist() == [0, 13, 26]
    (row,) = sp.pack_pairs([a, b], 32, policy="split")
    hf = sp.hf_as_pairs(batch)
    assert hf["input_ids"] == row.input_ids[:24] and hf["labels"] == row.labels[:24]
    assert hf["position_ids"] == sp.model_input(row).position_ids.tolist()[:24]


def test_hf_matches_every_toy_row() -> None:
    transformers = pytest.importorskip("transformers")
    collate = transformers.DataCollatorWithFlattening(return_tensors="np")
    chats = sp.masked_chats(ch.toy_chats(300, seed=2))
    by_seg = {p.seg: p for p in sp.make_pieces(chats, sp.SEQ_LEN, "split")}
    for row in sp.pack_pairs(chats, sp.SEQ_LEN, policy="split"):
        out = collate([sp.hf_feature(p) for p in sp.row_pieces(row, by_seg)])
        batch = {k: out[k][0].tolist() for k in ("input_ids", "labels", "position_ids")}
        real = sum(s != -1 for s in row.seg_ids)
        assert sp.hf_as_pairs(batch)["labels"] == row.labels[:real]


def test_trl_bfd_keeps_mask_and_wrapped_crosses_chats() -> None:
    pytest.importorskip("trl")
    from model_input.benchmarks.sft_packing import trl_report

    chats = sp.masked_chats(ch.toy_chats(200, seed=3))
    bfd = trl_report(chats, "bfd")
    wrapped = trl_report(chats, "wrapped")
    assert bfd["trained_not_answer"] == 0 and bfd["answer_targets_seeing_another_chat"] == 0
    assert isinstance(wrapped["answer_targets_seeing_another_chat"], int)
    assert wrapped["answer_targets_seeing_another_chat"] > 0  # no boundaries: full causal attention
