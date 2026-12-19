"""Packing for supervised fine-tuning (SFT): masked chats into fixed-size rows.

A chat arrives rendered (ChatML ids) with its loss mask applied: labels are IGNORE everywhere
except answer tokens (chat.mask_answers). Packing must keep that mask, keep chats apart, and
lose as few answer tokens as possible.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch

from model_input import chat as ch
from model_input import packing as pk
from model_input.targets import IGNORE

PAD_ID = 0  # toy pad id: not a chat token (specials are 1-6, content >= 1100)
SEQ_LEN = 128  # toy chats: median 72, p90 119, p99 150 rendered tokens (measured, 1000 chats)


@dataclass(frozen=True)
class MaskedChat:
    """A rendered chat and its shifted (inputs, labels), each of length len(ids) - 1."""

    chat_id: int
    ids: list[int]
    inputs: list[int]
    labels: list[int]


def masked_chats(chats: list[ch.ToyChat]) -> list[MaskedChat]:
    """Render every chat and apply the answer-span mask (`chat.mask_answers`)."""
    out = []
    for c in chats:
        ids, _ = ch.render(c)
        inputs, labels = ch.mask_answers(ids)
        out.append(MaskedChat(c.chat_id, ids, inputs, labels))
    return out


def answer_targets(chats: list[MaskedChat]) -> int:
    """All answer targets the chats offer (labels that are not IGNORE)."""
    return sum(lab != IGNORE for c in chats for lab in c.labels)


@dataclass(frozen=True)
class SFTRow:
    """One fixed-size row: inputs, shifted labels, and the chat of every slot (-1 = padding).

    answer[i] says whether label i *should* be an answer target (from the chat mask); it is kept for
    measuring only, so a test can tell "trained" from "trained and meant to be trained".
    """

    input_ids: list[int]
    labels: list[int]
    seg_ids: list[int]
    answer: list[bool]


def row_report(rows: list[SFTRow], offered: int) -> dict[str, float | int]:
    """Slot use of a list of rows: padding, trained answer targets, answer targets lost."""
    slots = sum(len(r.input_ids) for r in rows)
    trained = sum(lab != IGNORE for r in rows for lab in r.labels)
    wrong = sum(
        lab != IGNORE and not a for r in rows for lab, a in zip(r.labels, r.answer, strict=True)
    )
    kept = trained - wrong  # answer targets actually trained
    return {
        "rows": len(rows),
        "slots": slots,
        "padding_share": round(sum(s == -1 for r in rows for s in r.seg_ids) / slots, 4),
        "trained_share_of_slots": round(trained / slots, 4),
        "trained_not_answer_share": round(wrong / trained, 4) if trained else 0.0,
        "answer_targets_offered": offered,
        "answer_targets_lost_share": round(1 - kept / offered, 4),
    }


# -------------------------------------------------------------------------------------------------
# one masked chat per row, padded (or truncated) to seq_len.


def pad_chat(c: MaskedChat, seq_len: int, pad_id: int = PAD_ID) -> SFTRow:
    """One chat -> one row: cut at seq_len, pad the rest (input pad_id, label IGNORE, seg -1)."""
    inputs, labels = c.inputs[:seq_len], c.labels[:seq_len]
    pad = seq_len - len(inputs)
    return SFTRow(
        input_ids=inputs + [pad_id] * pad,
        labels=labels + [IGNORE] * pad,
        seg_ids=[c.chat_id] * len(inputs) + [-1] * pad,
        answer=[lab != IGNORE for lab in labels] + [False] * pad,
    )


# -------------------------------------------------------------------------------------------------
# the pretraining packer from `packing` (split_long -> best-fit decreasing -> rows with
# boundaries), fed with the rendered chats. It packs ids and rebuilds labels as tokens[1:].


def pack_like_pretraining(chats: list[MaskedChat], seq_len: int) -> list[SFTRow]:
    """Pack the chats' ids exactly as `packing` packs documents; boundary labels set to IGNORE."""
    docs = pk.split_long([c.ids for c in chats], seq_len)
    placement = pk.best_fit_decreasing_indexed([len(d) for d in docs], seq_len)
    rows = pk.rows_from_placement(docs, placement, seq_len, PAD_ID)
    # measuring only: run the same placement on 0/1 flags "token j is an answer target"
    flags = pk.split_long([[0] + [int(lab != IGNORE) for lab in c.labels] for c in chats], seq_len)
    flag_rows = pk.rows_from_placement(flags, placement, seq_len, 0)
    return [
        SFTRow(
            input_ids=r.input_ids,
            labels=pk.boundary_labels(r.labels, r.seg_ids, r.label_seg_ids),
            seg_ids=r.seg_ids,
            answer=[f == 1 for f in fr.labels],
        )
        for r, fr in zip(rows, flag_rows, strict=True)
    ]


# -------------------------------------------------------------------------------------------------
# what to keep of a chat longer than seq_len, as pair ranges [a, b).

SPLIT_SEG = 1_000_000
POLICIES = ("truncate", "drop", "split")


def exchange_starts(c: MaskedChat) -> list[int]:
    """Pair index where each exchange starts: 0, then every <s> that opens a user turn."""
    ids = c.inputs
    return [0] + [
        i
        for i in range(1, len(ids) - 1)
        if ids[i] == ch.IM_START and ids[i + 1] == ch.ROLE_ID[ch.USER]
    ]


def keep_ranges(c: MaskedChat, seq_len: int, policy: str) -> list[tuple[int, int]]:
    """Pair ranges to keep: one range = one piece, each at most seq_len pairs.

    split: greedily put whole exchanges (user turn + answer; the system turn joins the first) into
    a piece; start a new piece when the next exchange does not fit. An exchange longer than a row
    is cut at seq_len (its tail is lost).
    """
    n = len(c.inputs)
    if n <= seq_len:
        return [(0, n)]
    if policy == "truncate":
        return [(0, seq_len)]
    if policy == "drop":
        return []
    if policy != "split":
        raise ValueError(f"unknown policy {policy!r}, expected one of {POLICIES}")
    bounds = [*exchange_starts(c), n]
    ranges: list[tuple[int, int]] = []
    start = 0
    for a, b in itertools.pairwise(bounds):
        if b - start > seq_len and a > start:  # this exchange does not fit: close the piece
            ranges.append((start, a))
            start = a
        if b - start > seq_len:  # one exchange alone is longer than a row
            ranges.append((start, start + seq_len))
            start = b
    if start < n:
        ranges.append((start, n))
    return ranges


def answer_spans(labels: list[int]) -> list[tuple[int, int]]:
    """Return the runs of non-IGNORE labels: one per answer (content + its </s>)."""
    spans, i = [], 0
    while i < len(labels):
        if labels[i] != IGNORE:
            j = i
            while j < len(labels) and labels[j] != IGNORE:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def long_chat_report(chats: list[MaskedChat], seq_len: int, policy: str) -> dict[str, str | int]:
    """Count answers a policy keeps whole, cuts (</s> lost), loses, or keeps without context."""
    whole = cut = lost = no_context = 0
    lost_targets = 0
    for c in chats:
        ranges = keep_ranges(c, seq_len, policy)
        for a, b in answer_spans(c.labels):
            inside = [r for r in ranges if r[0] < b and r[1] > a]
            kept = sum(min(b, r[1]) - max(a, r[0]) for r in inside)
            lost_targets += (b - a) - kept
            if kept == b - a:
                whole += 1
                no_context += inside[0][0] > 0  # its piece does not start at the chat start
            elif kept:
                cut += 1
            else:
                lost += 1
    total = whole + cut + lost
    return {
        "policy": policy,
        "answers": total,
        "answers_whole": whole,
        "answers_cut_stop_lost": cut,
        "answers_lost": lost,
        "answers_without_earlier_turns": no_context,
        "answer_targets_lost": lost_targets,
    }


@dataclass(frozen=True)
class Piece:
    """Pairs [a, b) of one chat, packed as one segment with id seg."""

    seg: int
    chat: MaskedChat
    a: int
    b: int


def make_pieces(chats: list[MaskedChat], seq_len: int, policy: str) -> list[Piece]:
    """Every kept range of every chat as a piece; extra pieces of a chat get seg + k * SPLIT_SEG."""
    return [
        Piece(c.chat_id + k * SPLIT_SEG, c, a, b)
        for c in chats
        for k, (a, b) in enumerate(keep_ranges(c, seq_len, policy))
    ]


# -------------------------------------------------------------------------------------------------
# pack (input, label) *pairs*. A chat of n ids is n - 1 pairs; its pairs move together, so
# the mask travels with the tokens, and no label can point into the next chat. Chats longer than a
# row are cut at seq_len here (as in `pad_chat`); `keep_ranges` offers the other options.


def pack_pairs(
    chats: list[MaskedChat], seq_len: int, pad_id: int = PAD_ID, policy: str = "truncate"
) -> list[SFTRow]:
    """Best-fit decreasing over chats' pair lists; each row = whole pieces + padding at the end.

    policy decides what happens to a chat longer than seq_len: "truncate", "drop" or
    "split" (at exchange boundaries). A piece's segment id is its chat id, plus k * 1_000_000 for
    the k-th extra piece of a split chat, so two pieces of one chat never merge into one segment.
    """
    pieces = [
        (p.seg, p.chat.inputs[p.a : p.b], p.chat.labels[p.a : p.b])
        for p in make_pieces(chats, seq_len, policy)
    ]
    placement = pk.best_fit_decreasing_indexed([len(p[1]) for p in pieces], seq_len)
    rows = []
    for members in placement:
        inputs: list[int] = []
        labels: list[int] = []
        seg: list[int] = []
        for k in members:
            chat_id, x, y = pieces[k]
            inputs += x
            labels += y
            seg += [chat_id] * len(x)
        pad = seq_len - len(inputs)
        rows.append(
            SFTRow(
                input_ids=inputs + [pad_id] * pad,
                labels=labels + [IGNORE] * pad,
                seg_ids=seg + [-1] * pad,
                answer=[lab != IGNORE for lab in labels] + [False] * pad,
            )
        )
    return rows


def model_input(row: SFTRow) -> pk.ModelInput:
    """Build what the model receives: positions and cu_seqlens from seg_ids, as in `packing`."""
    return pk.ModelInput(
        input_ids=torch.tensor(row.input_ids, dtype=torch.int64),
        labels=torch.tensor(row.labels, dtype=torch.int64),
        position_ids=torch.tensor(pk.position_ids(row.seg_ids), dtype=torch.int64),
        cu_seqlens=torch.tensor(pk.cu_seqlens(row.seg_ids), dtype=torch.int32),
    )


# -------------------------------------------------------------------------------------------------
# reference check against HF DataCollatorWithFlattening (transformers 5.27.0).
# HF convention: labels have the length of input_ids and are *not* shifted; the model's loss shifts
# them (loss_utils.ForCausalLMLoss: pad one -100 at the end, then labels[..., 1:]). The collator
# writes [-100] + labels[1:] per example, so the last token of a chat never predicts the next chat.


def hf_feature(piece: Piece) -> dict[str, list[int]]:
    """One piece in HF form: its ids (pairs a..b plus the last target token), unshifted labels."""
    c = piece.chat
    return {
        "input_ids": c.ids[piece.a : piece.b + 1],
        "labels": [IGNORE, *c.labels[piece.a : piece.b]],  # label j = target of pair j - 1
    }


def hf_as_pairs(batch: dict[str, list[int]]) -> dict[str, list[int]]:
    """HF's flattened batch -> the (input, target, position) pairs its loss actually trains.

    Target of position p is labels[p + 1] (the model's shift). The last token of every example has
    the separator as target and no pair of its own in our format, so it is removed.
    """
    ids, labels, pos = batch["input_ids"], batch["labels"], batch["position_ids"]
    shifted = [*labels[1:], IGNORE]
    last = [p == len(ids) - 1 or pos[p + 1] == 0 for p in range(len(ids))]
    keep = [p for p in range(len(ids)) if not last[p]]
    return {
        "input_ids": [ids[p] for p in keep],
        "labels": [shifted[p] for p in keep],
        "position_ids": [pos[p] for p in keep],
    }


def row_pieces(row: SFTRow, by_seg: dict[int, Piece]) -> list[Piece]:
    """Return the pieces of a packed row, in row order."""
    order = [
        s for i, s in enumerate(row.seg_ids) if s != -1 and (i == 0 or row.seg_ids[i - 1] != s)
    ]
    return [by_seg[s] for s in order]
