"""Byte-pair encoding in miniature: from bytes, repeatedly merge the most frequent adjacent pair.

Real tokenizers (GPT-2, Qwen2.5) do the same on a large corpus with ~150k merges, after first
splitting text into words; this version skips the word split to keep each merge visible.
"""

from __future__ import annotations

import itertools
from collections import Counter

from model_input.byte_tokenizer import byte_encode

Pair = tuple[int, int]


def pair_counts(seqs: list[list[int]]) -> Counter[Pair]:
    """Count adjacent id pairs over all sequences."""
    c: Counter[Pair] = Counter()
    for s in seqs:
        c.update(itertools.pairwise(s))
    return c


def merge(seq: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of pair in seq (left to right) by new_id."""
    out, i = [], 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def train(texts: list[str], n_merges: int) -> list[tuple[Pair, int, int]]:
    """Learn n_merges merges; return (pair, new_id, count) in the order they were learned.

    Ties are broken by the smaller pair, so training is deterministic.
    """
    seqs = [byte_encode(t) for t in texts]
    merges = []
    for k in range(n_merges):
        counts = pair_counts(seqs)
        pair, n = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        new_id = 256 + k
        seqs = [merge(s, pair, new_id) for s in seqs]
        merges.append((pair, new_id, n))
    return merges


def encode(text: str, merges: list[tuple[Pair, int, int]]) -> list[int]:
    """Encode text by applying the learned merges in training order."""
    seq = byte_encode(text)
    for pair, new_id, _ in merges:
        seq = merge(seq, pair, new_id)
    return seq


def decode(ids: list[int], merges: list[tuple[Pair, int, int]]) -> str:
    """Expand merged ids back to bytes, then to text."""
    pieces = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id, _ in merges:
        pieces[new_id] = pieces[a] + pieces[b]
    return b"".join(pieces[i] for i in ids).decode("utf-8")


def piece(new_id: int, merges: list[tuple[Pair, int, int]]) -> str:
    """Return the text a merged id stands for, e.g. 'the'."""
    return decode([new_id], merges)
