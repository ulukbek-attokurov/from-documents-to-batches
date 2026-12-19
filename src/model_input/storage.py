"""Packed rows on disk, from the simplest format to one that gives direct access to any row.

- pickle the list of rows; reading one row means loading all of them.
- flat uint32 file + index of document ends, memory-mapped: read any row directly.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from model_input.packing import PAD_SEG, ModelInput, PackedRow, cu_seqlens
from model_input.targets import IGNORE

# ---------- pickle ----------


def save_pickle(rows: list[PackedRow], path: Path) -> None:
    """Write all rows as one pickle."""
    with path.open("wb") as f:
        pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> list[PackedRow]:
    """Read every row back. Only for files we wrote: pickle can run code while loading."""
    with path.open("rb") as f:
        rows: list[PackedRow] = pickle.load(f)
    return rows


def read_row_pickle(path: Path, k: int) -> PackedRow:
    """Read row k. A pickle has no row index, so the whole file is loaded first."""
    return load_pickle(path)[k]


# ---------- flat file + index ----------

TOKENS, ENDS, ROW_PTR, META = "tokens.bin", "ends.bin", "row_ptr.bin", "meta.json"
U32, U64 = np.dtype("<u4"), np.dtype("<u8")  # fixed byte order: the files can move between machines


def document_ends(row: PackedRow) -> list[int]:
    """Where each document of the row ends; after the last end there is only padding."""
    cu = cu_seqlens(row.seg_ids)
    return cu[1:-1] if row.seg_ids[-1] == PAD_SEG else cu[1:]


def write_rows(rows: Iterable[PackedRow], folder: Path, seq_len: int) -> int:
    """Write rows one by one; return how many. Memory use does not depend on their number.

    tokens.bin   uint32, row after row: row k starts at token k * seq_len
    ends.bin     uint32, document ends of row 0, then of row 1, ...
    row_ptr.bin  uint64, ends of row k = ends[row_ptr[k] : row_ptr[k + 1]]
    meta.json    written last, so an interrupted write leaves a folder that RowStore refuses

    Labels are not stored: inside a whole piece they are the next token. A row cut in the middle
    of a document (concat + chunk) needs one token more, so it is refused.
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / META).unlink(missing_ok=True)
    row_ptr = [0]
    with (folder / TOKENS).open("wb") as tokens, (folder / ENDS).open("wb") as ends_file:
        for row in rows:
            if len(row.input_ids) != seq_len:
                raise ValueError(f"row has {len(row.input_ids)} tokens, expected {seq_len}")
            if row.seg_ids[-1] != PAD_SEG and row.seg_ids[-1] == row.label_seg_ids[-1]:
                raise ValueError("row ends inside a document: its last label would be lost")
            ends = document_ends(row)
            tokens.write(np.array(row.input_ids, dtype=U32).tobytes())
            ends_file.write(np.array(ends, dtype=U32).tobytes())
            row_ptr.append(row_ptr[-1] + len(ends))
    n_rows = len(row_ptr) - 1
    np.array(row_ptr, dtype=U64).tofile(folder / ROW_PTR)
    (folder / META).write_text(json.dumps({"seq_len": seq_len, "rows": n_rows}) + "\n")
    return n_rows


class RowStore:
    """Read any row of a folder written by write_rows; only the pages it touches are loaded."""

    def __init__(self, folder: Path) -> None:
        meta = json.loads((folder / META).read_text())
        self.seq_len: int = meta["seq_len"]
        self.n_rows: int = meta["rows"]
        shape = (self.n_rows, self.seq_len)
        self.tokens = np.memmap(folder / TOKENS, dtype=U32, mode="r", shape=shape)
        self.ends = np.memmap(folder / ENDS, dtype=U32, mode="r")
        self.row_ptr = np.memmap(folder / ROW_PTR, dtype=U64, mode="r")

    def __len__(self) -> int:
        return self.n_rows

    def __getitem__(self, k: int) -> ModelInput:
        """Rebuild the model input of row k from its tokens and document ends."""
        if not 0 <= k < self.n_rows:
            raise IndexError(k)
        ids = self.tokens[k].astype(np.int64)  # a copy: the file stays read-only
        ends = self.ends[int(self.row_ptr[k]) : int(self.row_ptr[k + 1])].astype(np.int64)
        real = int(ends[-1])
        cu = np.concatenate([[0], ends, [self.seq_len] if real < self.seq_len else []])
        cu = cu.astype(np.int32)

        labels = np.full(self.seq_len, IGNORE, dtype=np.int64)
        labels[: real - 1] = ids[1:real]
        labels[ends - 1] = IGNORE  # the last token of a document has no target
        positions = np.arange(self.seq_len) - np.repeat(cu[:-1], np.diff(cu))
        return ModelInput(
            input_ids=torch.from_numpy(ids),
            labels=torch.from_numpy(labels),
            position_ids=torch.from_numpy(positions.astype(np.int64)),
            cu_seqlens=torch.from_numpy(cu),
        )
