# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Stored value of one Qwen3-VL image in the media embedding store: a 64-byte header, then the image's merged
embeddings and its deepstack features, each ``n_tokens`` bf16 rows of width ``hidden``. Written by the media service
(:mod:`.service`), read by the prefill runner (:mod:`models.demos.qwen3_vl.tt.runners.media`).

The header carries the image grid, which prefill needs for the M-RoPE positions and the decode rope delta; so nothing
but the media key passes through the engine. Row ``i`` of each block is the ``i``-th image token of the image's
``<|image_pad|>`` run, in the HF processor's 2x2 merge-block order. Block 0 is what replaces the image tokens' input
embeddings; block ``1 + j`` is the deepstack feature the text model adds after decoder layer ``j``.

Header (little-endian, 64 bytes; the rows start 64-byte aligned):
  0  u32 magic            b"Q3VM"
  4  u16 version          1
  6  u16 media_type       1 = image
  8  u32 n_tokens         rows per block (= grid_t * grid_h * grid_w / merge^2)
  12 u32 hidden           row width
  16 u16 dtype            1 = bf16
  18 u16 merge            spatial merge size (2)
  20 u32 grid_t           HF image_grid_thw
  24 u32 grid_h
  28 u32 grid_w
  32 u32 n_deepstack      deepstack blocks after the embeddings (3 for Qwen3-VL-8B)
  36 ..64                 zero
"""

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"Q3VM"
VERSION = 1
HEADER_BYTES = 64
MEDIA_IMAGE = 1
DTYPE_BF16 = 1
_BF16_BYTES = 2
_LAYOUT = struct.Struct("<4sHHIIHHIIII")  # 36 bytes; the rest of the header is zero


@dataclass(frozen=True)
class Header:
    n_tokens: int
    hidden: int
    grid_thw: tuple
    n_deepstack: int
    merge: int = 2
    media_type: int = MEDIA_IMAGE

    def __post_init__(self):
        t, h, w = self.grid_thw
        if min(t, h, w) <= 0 or h % self.merge or w % self.merge:
            raise ValueError(f"grid {self.grid_thw} is not a positive grid of whole {self.merge}x{self.merge} blocks")
        if t * h * w != self.n_tokens * self.merge * self.merge:
            raise ValueError(f"grid {self.grid_thw} holds {t * h * w // self.merge ** 2} tokens, not {self.n_tokens}")
        if self.hidden <= 0 or self.n_deepstack < 0:
            raise ValueError(f"hidden {self.hidden}, n_deepstack {self.n_deepstack}")

    @property
    def n_blocks(self) -> int:
        return 1 + self.n_deepstack


def stored_nbytes(n_tokens: int, hidden: int, n_deepstack: int) -> int:
    """The value's size: header + (1 + n_deepstack) blocks of rows."""
    return HEADER_BYTES + (1 + n_deepstack) * n_tokens * hidden * _BF16_BYTES


def pack(header: Header, blocks) -> bytes:
    """header + blocks; ``blocks`` are ``header.n_blocks`` arrays [n_tokens, hidden] of bf16 bit patterns (uint16)."""
    if len(blocks) != header.n_blocks:
        raise ValueError(f"{len(blocks)} blocks for a header of {header.n_blocks}")
    buf = bytearray(stored_nbytes(header.n_tokens, header.hidden, header.n_deepstack))
    raw = _LAYOUT.pack(
        MAGIC,
        VERSION,
        header.media_type,
        header.n_tokens,
        header.hidden,
        DTYPE_BF16,
        header.merge,
        *header.grid_thw,
        header.n_deepstack,
    )
    buf[: len(raw)] = raw
    at = HEADER_BYTES
    for b in blocks:
        b = np.ascontiguousarray(b, dtype=np.uint16)
        if b.shape != (header.n_tokens, header.hidden):
            raise ValueError(f"block {b.shape}, want {(header.n_tokens, header.hidden)}")
        buf[at : at + b.nbytes] = b.tobytes()
        at += b.nbytes
    return bytes(buf)


def read_header(buf) -> Header:
    """The header of a stored value; checks magic, version, dtype and that the value is exactly header + blocks."""
    if len(buf) < HEADER_BYTES:
        raise ValueError(f"stored value of {len(buf)} B is shorter than the {HEADER_BYTES} B header")
    magic, version, media_type, n_tokens, hidden, dtype, merge, t, h, w, n_ds = _LAYOUT.unpack_from(buf, 0)
    if magic != MAGIC or version != VERSION:
        raise ValueError(f"not a Qwen3-VL v{VERSION} media value (magic {magic!r}, version {version})")
    if media_type != MEDIA_IMAGE or dtype != DTYPE_BF16:
        raise ValueError(f"media type {media_type} / dtype {dtype}: only bf16 images (1 / 1)")
    header = Header(n_tokens, hidden, (t, h, w), n_ds, merge, media_type)
    if len(buf) != stored_nbytes(n_tokens, hidden, n_ds):
        raise ValueError(f"stored value of {len(buf)} B, its header says {stored_nbytes(n_tokens, hidden, n_ds)} B")
    return header


def parse(buf):
    """(header, [n_blocks, n_tokens, hidden] uint16 view of the rows), without a copy."""
    header = read_header(buf)
    rows = np.frombuffer(buf, dtype=np.uint16, offset=HEADER_BYTES)
    return header, rows.reshape(header.n_blocks, header.n_tokens, header.hidden)
