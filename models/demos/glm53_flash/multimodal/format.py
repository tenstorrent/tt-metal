# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stored value of one media item: a Header, then n_tokens bf16 embeddings of width hidden.

Written by the media module's encode and read by the prefill runtime, which knows n_tokens from the media ref and
takes the media kind and the image's grid from the header: MRoPE positions an image's tokens by their merged row and
column, so two images of the same token count can need different positions. Header and embeddings take a C-contiguous
view of any item format, count it in bytes, and keep no view of it when they raise.
"""

import struct
from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np


class MediaKind(str, Enum):
    IMAGE = "image"


class GridLayout(IntEnum):
    """How the header's grid bytes are read: the byte after the kind."""

    NONE = 0
    ROWS_COLUMNS = 1  # token rows, then token columns, uint32 each


KINDS = tuple(MediaKind)  # the header stores the kind's index here
_HEADER = struct.Struct("<BB2x12s")  # kind, grid layout, the grid, padded so the rows stay 16-byte aligned
_ROWS_COLUMNS = struct.Struct("<II")
_BF16_BYTES = 2


@dataclass(frozen=True)
class Header:
    kind: MediaKind
    grid: tuple[int, int] | None = None
    """Rows and columns of the image's tokens (its 2x2-merged patches), or None in a value that records none."""

    def __post_init__(self) -> None:
        if self.grid is not None and not (len(self.grid) == 2 and all(type(n) is int and n > 0 for n in self.grid)):
            raise ValueError(f"grid {self.grid} is not two positive token counts")

    def write(self, buf: memoryview) -> None:
        layout = GridLayout.ROWS_COLUMNS if self.grid else GridLayout.NONE
        _HEADER.pack_into(buf, 0, KINDS.index(self.kind), layout, _ROWS_COLUMNS.pack(*self.grid) if self.grid else b"")

    @classmethod
    def read(cls, buf: memoryview) -> "Header":
        nbytes = memoryview(buf).nbytes
        if nbytes < _HEADER.size:
            raise ValueError(f"stored value of {nbytes} B is shorter than its {_HEADER.size} B header")
        kind, layout, grid = _HEADER.unpack_from(buf)
        if kind >= len(KINDS):
            raise ValueError(f"unknown media kind {kind}")
        if layout == GridLayout.NONE:
            return cls(KINDS[kind])
        if layout != GridLayout.ROWS_COLUMNS:
            raise ValueError(f"unknown grid layout {layout}")
        return cls(KINDS[kind], _ROWS_COLUMNS.unpack_from(grid))


def stored_nbytes(n_tokens: int, hidden: int) -> int:
    return _HEADER.size + n_tokens * hidden * _BF16_BYTES


def embeddings(buf: memoryview, hidden: int) -> np.ndarray:
    """[n_tokens, hidden] view of the rows after the header as bf16 bit patterns (uint16). Row i is the i-th media
    token's."""
    nbytes = memoryview(buf).nbytes
    if nbytes <= _HEADER.size or (nbytes - _HEADER.size) % (hidden * _BF16_BYTES):
        raise ValueError(f"stored value of {nbytes} B is not a header and whole bf16 rows of width {hidden}")
    return np.frombuffer(memoryview(buf).cast("B"), dtype=np.uint16, offset=_HEADER.size).reshape(-1, hidden)
