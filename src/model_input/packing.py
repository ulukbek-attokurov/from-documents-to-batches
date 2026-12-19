"""Packing several documents into fixed-size rows, then making each row respect document boundaries.

- join all documents into one token stream and cut it into rows (no padding at all).
- positions restart at 0 per document; labels that cross into another document are ignored.
- cu_seqlens (segment starts, FlashAttention varlen format) and the block-diagonal mask.
- next-fit placement: whole documents per row, padding only at the row end.
- best-fit decreasing: longest documents first, each into the fullest row that still fits.
- streaming: best-fit decreasing on one bounded buffer at a time, rows as a generator.
- room index: open rows kept sorted by free room, so the best row is found by bisection.

Boundaries come from segment ids (which document each token belongs to), never from token
values: the end-of-text id may also be the padding id (Qwen), and a row may start in the
middle of a document.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from itertools import batched

import numpy as np
import numpy.typing as npt
import torch

from model_input.targets import IGNORE


@dataclass(frozen=True)
class PackedRow:
    """One row of seq_len positions cut from the concatenated stream.

    seg_ids[i] is the document of input_ids[i]; label_seg_ids[i] is the document of labels[i].
    The two differ exactly where a label belongs to the next document.
    """

    input_ids: list[int]
    labels: list[int]
    seg_ids: list[int]
    label_seg_ids: list[int]


# ---------- concat + chunk ----------


def concat(docs: list[list[int]]) -> tuple[list[int], list[int]]:
    """Join documents into one stream; also return the document index of every token."""
    tokens: list[int] = []
    seg: list[int] = []
    for d, ids in enumerate(docs):
        tokens += ids
        seg += [d] * len(ids)
    return tokens, seg


def chunk(stream: list[int], seq_len: int) -> list[tuple[list[int], list[int]]]:
    """Cut a stream into rows of (inputs, labels), each of length seq_len.

    Row k: inputs = stream[k*seq_len : (k+1)*seq_len], labels = the same window shifted by one.
    Rows do not overlap in inputs; the last row is dropped if the stream cannot fill its labels.
    """
    chunks = []
    for start in range(0, len(stream), seq_len):
        if start + seq_len + 1 > len(stream):
            break
        inputs = stream[start : start + seq_len]
        labels = stream[start + 1 : start + seq_len + 1]
        chunks.append((inputs, labels))
    return chunks


def concat_chunk(docs: list[list[int]], seq_len: int) -> list[PackedRow]:
    """Concat + chunk end to end: one stream, cut into rows; segment ids are cut the same way."""
    tokens, seg = concat(docs)
    return [
        PackedRow(inputs, labels, seg_in, seg_lab)
        for (inputs, labels), (seg_in, seg_lab) in zip(
            chunk(tokens, seq_len), chunk(seg, seq_len), strict=True
        )
    ]


def leak_report(rows: list[PackedRow]) -> dict[str, float | int]:
    """Measure what plain concat + chunk gets wrong (all shares are of label/input positions)."""
    n = sum(len(r.input_ids) for r in rows)
    return {
        "rows": len(rows),
        "padding_share": 0.0,  # every slot holds a real token by construction
        "rows_with_several_docs": sum(len(set(r.seg_ids)) > 1 for r in rows),
        "cross_doc_label_share": round(
            sum(a != b for r in rows for a, b in zip(r.seg_ids, r.label_seg_ids, strict=True)) / n,
            4,
        ),
        # with a plain causal mask, token i sees token 0 of its row; segments are contiguous,
        # so it sees another document iff its segment differs from the row's first segment
        "tokens_seeing_other_docs_share": round(
            sum(s != r.seg_ids[0] for r in rows for s in r.seg_ids) / n, 4
        ),
        "docs_cut_at_row_edge": sum(
            r.seg_ids[-1] == r.label_seg_ids[-1] for r in rows
        ),  # the row ends inside a document
    }


# ---------- positions + boundary labels ----------


def position_ids(seg_ids: list[int]) -> list[int]:
    """0, 1, 2, ... restarting at 0 at the row start and wherever the segment changes."""
    positions = []
    previous = 0
    for idx, seg in enumerate(seg_ids):
        if idx == 0 or seg_ids[idx - 1] != seg:
            positions.append(0)
            previous = 0
        else:
            positions.append(previous + 1)
            previous += 1
    return positions


def boundary_labels(labels: list[int], seg_ids: list[int], label_seg_ids: list[int]) -> list[int]:
    """Copy of labels with IGNORE wherever the label belongs to another document than its input."""
    return [
        label if seg == label_seg else IGNORE
        for label, seg, label_seg in zip(labels, seg_ids, label_seg_ids, strict=True)
    ]


# ---------- cu_seqlens + block-diagonal mask ----------


def cu_seqlens(seg_ids: list[int]) -> list[int]:
    """Segment start offsets plus the row length, e.g. seg [4,4,4,5,6,6] -> [0, 3, 4, 6]."""
    cu_seqlen = [0]
    for i in range(1, len(seg_ids)):
        if seg_ids[i] != seg_ids[i - 1]:
            cu_seqlen.append(i)
    cu_seqlen.append(len(seg_ids))
    return cu_seqlen


def block_causal_mask(cu: list[int]) -> npt.NDArray[np.bool_]:
    """(n, n) mask: position i may attend to j iff j <= i and both lie in the same segment."""
    n = cu[-1]
    seg = np.repeat(np.arange(len(cu) - 1), np.diff(cu))
    causal = np.tril(np.ones((n, n), dtype=bool))
    mask: npt.NDArray[np.bool_] = causal & (seg[:, None] == seg[None, :])
    return mask


# ---------- assemble: one packed row -> what the model receives ----------


@dataclass(frozen=True)
class ModelInput:
    """The minimal set a causal LM needs for one packed row (shapes [seq_len], cu: [n_docs + 1])."""

    input_ids: torch.Tensor  # int64
    labels: torch.Tensor  # int64, IGNORE at document boundaries (already shifted by one)
    position_ids: torch.Tensor  # int64, restart at 0 per document
    cu_seqlens: torch.Tensor  # int32, the FlashAttention varlen format


def model_input(row: PackedRow) -> ModelInput:
    """Concat + chunk with all boundary views: every boundary field comes from the same seg_ids."""
    return ModelInput(
        input_ids=torch.tensor(row.input_ids, dtype=torch.int64),
        labels=torch.tensor(
            boundary_labels(row.labels, row.seg_ids, row.label_seg_ids), dtype=torch.int64
        ),
        position_ids=torch.tensor(position_ids(row.seg_ids), dtype=torch.int64),
        cu_seqlens=torch.tensor(cu_seqlens(row.seg_ids), dtype=torch.int32),
    )


def pack_with_boundaries(docs: list[list[int]], seq_len: int) -> list[ModelInput]:
    """Concat + chunk, then mark the boundaries in every row."""
    return [model_input(r) for r in concat_chunk(docs, seq_len)]


def boundary_report(rows: list[PackedRow]) -> dict[str, float | int]:
    """Re-measure the concat + chunk leaks after boundaries (labels and attention)."""
    n = cross = seen_other = 0
    for r in rows:
        mi = model_input(r)
        mask = block_causal_mask(mi.cu_seqlens.tolist())
        seg = np.array(r.seg_ids)
        lab_seg = np.array(r.label_seg_ids)
        kept = mi.labels.numpy() != IGNORE
        cross += int((kept & (seg != lab_seg)).sum())  # a kept label from another document
        seen_other += int((mask & (seg[:, None] != seg[None, :])).any(axis=1).sum())
        n += len(r.input_ids)
    return {
        "rows": len(rows),
        "cross_doc_label_share": round(cross / n, 4),
        "tokens_seeing_other_docs_share": round(seen_other / n, 4),
        "ignored_label_share": round(
            sum(a != b for r in rows for a, b in zip(r.seg_ids, r.label_seg_ids, strict=True)) / n,
            4,
        ),
    }


# ---------- whole documents per row (placement) ----------

PAD_SEG = -1  # segment id of padding slots


def split_long(docs: list[list[int]], seq_len: int) -> list[list[int]]:
    """Cut documents longer than seq_len into pieces that fit; shorter ones pass through unchanged.

    Neighbouring pieces share one token: the last token of a piece has no target there, so it
    opens the next piece as an input. Every next-token pair is kept exactly once.
    """
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2 to hold a next-token pair")
    pieces: list[list[int]] = []
    for ids in docs:
        if len(ids) <= seq_len:
            pieces.append(ids)
        else:
            step = seq_len - 1
            pieces += [ids[s : s + seq_len] for s in range(0, len(ids) - 1, step)]
    return pieces


def next_fit(lengths: list[int], seq_len: int) -> list[list[int]]:
    """Place documents into rows in arrival order, keeping only the newest row open.

    Returns one list of document indices per row. Every length must be <= seq_len (split_long).
    """
    rows = []
    room = 0
    for idx, length in enumerate(lengths):
        if length > room:
            room = seq_len
            row = []
            row.append(idx)
            rows.append(row)
        else:
            rows[-1].append(idx)
        room = room - length
    return rows


def best_fit_decreasing(lengths: list[int], seq_len: int) -> list[list[int]]:
    """Place the longest documents first, each into the open row with the least room that fits.

    Returns one list of document indices per row. Every length must be <= seq_len (split_long).
    Ties: equal lengths keep arrival order, equal rooms go to the earliest row.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    rows: list[list[int]] = []
    room: list[int] = []  # free slots per row, same order as rows
    for idx in order:
        best = None
        for i, r in enumerate(room):
            if lengths[idx] <= r and (best is None or r < room[best]):
                best = i
        if best is None:
            rows.append([])
            room.append(seq_len)
            best = len(rows) - 1

        rows[best].append(idx)
        room[best] -= lengths[idx]
    return rows


def rows_from_placement(
    docs: list[list[int]], placement: list[list[int]], seq_len: int, pad_id: int
) -> list[PackedRow]:
    """Build the rows a placement describes; padding goes at the end, marked by PAD_SEG."""
    rows = []
    for members in placement:
        tokens = [t for d in members for t in docs[d]]
        seg = [d for d in members for _ in docs[d]]
        pad = seq_len - len(tokens)
        if pad < 0:
            raise ValueError(f"row holds {len(tokens)} tokens, more than seq_len={seq_len}")
        rows.append(
            PackedRow(
                input_ids=tokens + [pad_id] * pad,
                labels=tokens[1:] + [IGNORE] * (pad + 1),
                seg_ids=seg + [PAD_SEG] * pad,
                label_seg_ids=seg[1:] + [PAD_SEG] * (pad + 1),
            )
        )
    return rows


def placement_report(
    lengths: list[int], placement: list[list[int]], seq_len: int
) -> dict[str, float | int]:
    """Rows used and padding share, next to the fewest rows any placement could reach."""
    used = sum(lengths[d] for members in placement for d in members)
    slots = len(placement) * seq_len
    return {
        "rows": len(placement),
        "rows_lower_bound": -(-used // seq_len),  # ceil(tokens / seq_len)
        "padding_share": round(1 - used / slots, 4),
    }


# ---------- streaming (bounded buffer) ----------


def stream_pieces(docs: Iterable[list[int]], seq_len: int) -> Iterator[list[int]]:
    """split_long, one document at a time: holds a single document in memory."""
    for ids in docs:
        yield from split_long([ids], seq_len)


def best_fit_decreasing_indexed(lengths: list[int], seq_len: int) -> list[list[int]]:
    """Place like best_fit_decreasing, without scanning every row for every document.

    by_room holds (free room, row number), always sorted. The first entry at or after (length, 0)
    is the row with the least room that still fits, and among equal rooms the earliest row.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    rows: list[list[int]] = []
    by_room: list[tuple[int, int]] = []
    for idx in order:
        at = bisect_left(by_room, (lengths[idx], 0))
        if at == len(by_room):  # no open row has enough room
            room, row = seq_len, len(rows)
            rows.append([])
        else:
            room, row = by_room.pop(at)
        rows[row].append(idx)
        insort(by_room, (room - lengths[idx], row))
    return rows


Placer = Callable[[list[int], int], list[list[int]]]


def pack_stream(
    docs: Iterable[list[int]],
    seq_len: int,
    pad_id: int,
    buffer_size: int,
    place: Placer = best_fit_decreasing_indexed,
) -> Iterator[PackedRow]:
    """Pack a stream of documents: fill a buffer, place it with best-fit decreasing, emit, repeat.

    The buffer counts pieces, not documents, so it never holds more than buffer_size * seq_len
    tokens, however long a document is. Segment ids are positions in the buffer: unique within a
    row, reused by later buffers.
    """
    for buffer in batched(stream_pieces(docs, seq_len), buffer_size):
        pieces = list(buffer)
        placement = place([len(p) for p in pieces], seq_len)
        yield from rows_from_placement(pieces, placement, seq_len, pad_id)
