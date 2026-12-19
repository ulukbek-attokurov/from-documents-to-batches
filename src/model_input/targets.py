"""Training targets for a causal language model: next-token pairs, then fixed-size padded rows."""

from __future__ import annotations

from dataclasses import dataclass

IGNORE = -100  # label value the cross-entropy loss skips (PyTorch ignore_index, HF convention)


def next_token_pairs(ids: list[int]) -> tuple[list[int], list[int]]:
    """Return (inputs, labels): labels[i] is the token that follows inputs[i]."""
    inputs = ids[:-1]
    labels = ids[1:]
    return inputs, labels


@dataclass(frozen=True)
class Row:
    """One training row of fixed length: what the model sees and what it must predict."""

    input_ids: list[int]  # seq_len token ids; padding slots hold pad_id
    labels: list[int]  # seq_len targets; IGNORE where there is nothing to learn
    attention_mask: list[int]  # 1 = real token, 0 = padding


def pad_row(ids: list[int], seq_len: int, pad_id: int) -> Row:
    """Turn one document into one row of exactly seq_len positions.

    Long documents are truncated (the row keeps the first seq_len next-token pairs).
    Short documents are padded at the end: input pad_id, label IGNORE, mask 0.
    Padding is marked by position, never by value: pad_id may equal a real token (Qwen: pad == EOS).
    """
    inputs, labels = next_token_pairs(ids)
    inputs = inputs[:seq_len]
    labels = labels[:seq_len]
    real = len(inputs)
    pad = seq_len - real
    return Row(
        input_ids=inputs + [pad_id] * pad,
        labels=labels + [IGNORE] * pad,
        attention_mask=[1] * real + [0] * pad,
    )


def pad_batch(docs: list[list[int]], seq_len: int, pad_id: int) -> list[Row]:
    """One padded row per document, all of length seq_len, in document order."""
    return [pad_row(ids, seq_len, pad_id) for ids in docs]


def padding_report(docs: list[list[int]], seq_len: int, pad_id: int) -> dict[str, float | int]:
    """Measure what one-document-per-row costs: padded slots, truncated docs, lost targets."""
    rows = pad_batch(docs, seq_len, pad_id)
    slots = len(docs) * seq_len
    trained = sum(lab != IGNORE for r in rows for lab in r.labels)
    available = sum(max(len(ids) - 1, 0) for ids in docs)  # next-token pairs a doc offers
    return {
        "docs": len(docs),
        "seq_len": seq_len,
        "slots": slots,
        "padding_share": round(1 - sum(sum(r.attention_mask) for r in rows) / slots, 4),
        "truncated_docs": sum(len(ids) - 1 > seq_len for ids in docs),
        "targets_lost_share": round(1 - trained / available, 4),
    }
