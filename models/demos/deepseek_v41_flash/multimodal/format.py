# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stored value of one media item: a Header, then n_tokens bf16 embeddings of width hidden.

Written by the media module's encode and read by the prefill runtime, which knows n_tokens from the media ref and
takes the media kind and the image's token grid from the header. An image's value is its whole folded span: one row
per position of `[IMAGE_START] + ([IMAGE] * w + [IMAGE_NEW_LINE]) * h + [IMAGE_END]`, so n_tokens is
`h * (w + 1) + 2` for the header's (h, w) grid and at most MAX_IMAGE_TOKENS. The header is 16 bytes, so every
5120-wide row (10,240 B) stays 16-byte aligned, and the largest value is MAX_STORED_NBYTES.

Header and embeddings take a C-contiguous view of any item format, count it in bytes, and keep no view of it when they
raise.
"""

import struct
from dataclasses import dataclass
from enum import Enum

import numpy as np

from models.demos.deepseek_v41_flash.multimodal.plan import MAX_IMAGE_TOKENS, span_tokens

HIDDEN = 5120  # the LLM's embedding width, which the aligner projects to


class MediaKind(str, Enum):
    IMAGE = "image"


KINDS = tuple(MediaKind)  # the header stores the kind's index here
_HEADER = struct.Struct("<B7xII")  # kind, zero padding, token rows, token columns: 16 bytes, so the rows stay aligned
HEADER_NBYTES = _HEADER.size
_BF16_BYTES = 2
MAX_STORED_NBYTES = HEADER_NBYTES + MAX_IMAGE_TOKENS * HIDDEN * _BF16_BYTES  # 10,485,776 B


@dataclass(frozen=True)
class Header:
    kind: MediaKind
    grid: tuple[int, int]
    """Rows and columns of the image's aligner tokens (its 3x3-merged patches), without the delimiters."""

    def __post_init__(self) -> None:
        if not isinstance(self.kind, MediaKind):
            raise ValueError(f"unknown media kind {self.kind!r}")
        grid = self.grid
        if not (len(grid) == 2 and all(type(n) is int and 0 < n < 2**32 for n in grid)):
            raise ValueError(f"grid {grid} is not two positive token counts")
        if span_tokens(*grid) > MAX_IMAGE_TOKENS:
            raise ValueError(f"grid {grid} folds to {span_tokens(*grid)} tokens, over the {MAX_IMAGE_TOKENS} limit")

    @property
    def n_tokens(self) -> int:
        """Rows of the value: the folded span's positions."""
        return span_tokens(*self.grid)

    def write(self, buf: memoryview) -> None:
        _HEADER.pack_into(buf, 0, KINDS.index(self.kind), *self.grid)

    @classmethod
    def read(cls, buf: memoryview) -> "Header":
        nbytes = memoryview(buf).nbytes
        if nbytes < HEADER_NBYTES:
            raise ValueError(f"stored value of {nbytes} B is shorter than its {HEADER_NBYTES} B header")
        raw = bytes(memoryview(buf).cast("B")[:HEADER_NBYTES])
        kind, rows, cols = _HEADER.unpack(raw)
        if kind >= len(KINDS):
            raise ValueError(f"unknown media kind {kind}")
        if any(raw[1:8]):
            raise ValueError("header padding is not zero: not a DeepSeek-V4.1 stored value")
        return cls(KINDS[kind], (rows, cols))


def stored_nbytes(n_tokens: int, hidden: int = HIDDEN) -> int:
    return HEADER_NBYTES + n_tokens * hidden * _BF16_BYTES


def _bytes(buf) -> memoryview:
    view = memoryview(buf)
    if not view.c_contiguous:
        raise ValueError("a stored value is one C-contiguous run of bytes")
    return view.cast("B")


def embeddings(buf: memoryview, hidden: int = HIDDEN) -> np.ndarray:
    """[n_tokens, hidden] view of the rows after the header as bf16 bit patterns (uint16). Row i is the i-th position
    of the span. The rows must be the header's grid folded: n_tokens = rows * (cols + 1) + 2."""
    view = _bytes(buf)
    header = Header.read(view)
    row = hidden * _BF16_BYTES
    rows = view.nbytes - HEADER_NBYTES
    if rows <= 0 or rows % row:
        raise ValueError(f"stored value of {view.nbytes} B is not a header and whole bf16 rows of width {hidden}")
    if rows // row != header.n_tokens:
        raise ValueError(
            f"stored value of {rows // row} rows for a {header.grid} grid, which folds to {header.n_tokens} tokens"
        )
    return np.frombuffer(view, dtype=np.uint16, offset=HEADER_NBYTES).reshape(-1, hidden)
