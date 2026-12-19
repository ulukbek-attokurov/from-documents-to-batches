"""Batch tokenization with a fast (Rust) tokenizer; an end-of-text token separates documents."""

from __future__ import annotations

import os
import statistics
import time
from typing import Any

from tokenizers import Tokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
EOS = "<|endoftext|>"  # Qwen2.5 base models end documents with this token


def load_tokenizer(model: str = MODEL) -> Tokenizer:
    """Load tokenizer.json from the Hugging Face Hub (about 7 MB, cached after the first call)."""
    from huggingface_hub import hf_hub_download

    return Tokenizer.from_file(hf_hub_download(model, "tokenizer.json"))


def encode_documents(tok: Tokenizer, texts: list[str], batch_size: int = 1000) -> list[list[int]]:
    """Return token ids per document, each followed by the end-of-text id.

    encode_batch runs on a Rust thread pool (RAYON_NUM_THREADS), outside the GIL. Each Encoding
    also holds offsets, masks and token strings, so batches keep memory bounded (one call on 50k
    documents was killed for running out of memory on a 12 GB laptop).
    """
    eos = tok.token_to_id(EOS)
    if eos is None:
        raise ValueError(f"tokenizer has no {EOS} token")
    out: list[list[int]] = []
    for i in range(0, len(texts), batch_size):  # bounded memory: Encoding objects are large
        batch = tok.encode_batch(texts[i : i + batch_size], add_special_tokens=False)
        out += [[*enc.ids, eos] for enc in batch]
    return out


def padding_waste(lengths: list[int], seq_len: int) -> dict[str, float]:
    """Share of padding if every document gets its own row of seq_len (longer ones truncated)."""
    real = sum(min(n, seq_len) for n in lengths)
    return {
        "rows": len(lengths),
        "padding_share": round(1 - real / (len(lengths) * seq_len), 4),
        "truncated_docs_share": round(sum(n > seq_len for n in lengths) / len(lengths), 4),
        "tokens_lost_to_truncation_share": round(1 - real / sum(lengths), 4),
    }


def benchmark(tok: Tokenizer, texts: list[str]) -> dict[str, Any]:
    """Time one-by-one encoding against batch encoding; report lengths and chars per token."""
    t0 = time.perf_counter()
    for t in texts[:2000]:
        tok.encode(t, add_special_tokens=False)
    one_s = (time.perf_counter() - t0) / min(2000, len(texts))
    t0 = time.perf_counter()
    ids = encode_documents(tok, texts)
    batch_s = time.perf_counter() - t0
    lengths = [len(x) for x in ids]
    q = statistics.quantiles(lengths, n=100)
    return {
        "docs": len(texts),
        "tokens": sum(lengths),
        "chars_per_token": round(sum(map(len, texts)) / sum(lengths), 3),
        "length_quantiles": {"p10": q[9], "p50": q[49], "p90": q[89], "p99": q[98]},
        "one_by_one_docs_per_s": round(1 / one_s),
        "batch_docs_per_s": round(len(texts) / batch_s),
        "batch_tokens_per_s": round(sum(lengths) / batch_s),
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "default (all cores)"),
        "padding_one_doc_per_row": {L: padding_waste(lengths, L) for L in (2048, 4096)},
    }
