"""Toy data: synthetic documents whose token ids say where each token came from.

Token ids describe themselves: document d holds d*100 + 1, d*100 + 2, ..., then EOS (0). A test can
therefore see at once which document a token came from, and catch leaks, duplicates and skips.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EOS = 0

# Lengths follow a log-normal fitted to measured FineWeb-Edu lengths (Qwen2.5 tokens, 50k docs:
# p50 621, p99 8,460; results/fineweb_edu_tokenize.json), scaled down 100x so documents fit in
# 2-digit positions: median ~6 tokens, p99 ~85.
_MU = math.log(6.21)
_SIGMA = (math.log(84.6) - _MU) / 2.326  # 2.326 = z of the 99th percentile
MAX_LEN = 98  # tokens d*100 + 1 .. d*100 + 98, so the id still names its document


@dataclass(frozen=True)
class ToyDoc:
    """A toy document: its number, its source (a crawl dump) and its token ids ending in EOS."""

    doc_id: int
    source: str
    ids: list[int]


def toy_corpus(n_docs: int, seed: int = 0, sources: str = "ABC") -> list[ToyDoc]:
    """Return n_docs toy documents; sources come in blocks (A..A, B..B, C..C), like real shards."""
    rng = np.random.default_rng(seed)
    lengths = np.clip(np.rint(rng.lognormal(_MU, _SIGMA, size=n_docs)), 1, MAX_LEN).astype(int)
    block = math.ceil(n_docs / len(sources))
    return [
        ToyDoc(d, sources[(d - 1) // block], [d * 100 + i for i in range(1, n + 1)] + [EOS])
        for d, n in zip(range(1, n_docs + 1), lengths, strict=True)
    ]


def doc_of(token: int) -> int:
    """Return the document number a toy token belongs to (EOS returns 0)."""
    return token // 100


TOY_TEXTS = [
    "the cat sat on the mat.",
    "the dog sat on the log.",
    "a cat and a dog met on the mat.",
    "the mat is flat. the log is not.",
]
