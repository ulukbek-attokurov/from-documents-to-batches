"""The simplest tokenizer: one token per UTF-8 byte (vocabulary of 256, nothing is ever unknown)."""

from __future__ import annotations


def byte_encode(text: str) -> list[int]:
    """Return the UTF-8 bytes of text as token ids 0..255."""
    return list(text.encode("utf-8"))


def byte_decode(ids: list[int]) -> str:
    """Return the text for byte ids (inverse of byte_encode)."""
    return bytes(ids).decode("utf-8")
