"""Wire format of the DFlash tap transport (prefill stage hosts -> drafter host). Reference for DESIGN.md section 2.

Pure Python + numpy, no MPI: the header layout, MPI tag encoding, and the drafter's TP feature permutation. Both
sides import this file (or copy it verbatim) so the format has one definition. `python tap_wire.py` self-tests it.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = 0x50544644  # b"DFTP" little-endian
VERSION = 1

# Message kinds (header.kind).
KIND_TAP = 1  # payload: one block of one tap, bf16. "rows" layout: rows [row_start, row_start + row_count), row-major
#              [row_count, hidden]. "device" layout: TP column segment `block`, [context, hidden / num_blocks].
KIND_TOKENS = 2  # payload: int32 token ids [valid_rows] of one sequence (sent by the stage-0 feeder)
KIND_CREDIT = 3  # drafter -> stage: "seq_id may be sent"; no payload
KIND_END = 4  # sender -> drafter: no sequence follows seq_id; no payload
KIND_ABORT = 5  # either way: fatal, `aux` carries an error code; no payload
KIND_HELLO = 6  # sender -> drafter at start-up on CONTROL_TAG; `aux` = byte length of a JSON payload that follows
#                 on CONTROL_TAG + 1: {"rank", "stage", "tap_layers", "tap_site", "rows", "hidden", "tree_sha"}

DTYPE_BF16 = 1

# <  little-endian, 64 bytes:
#   I magic, H version, H kind, Q seq_id, Q dataset_index, H tap_layer, H tap_idx, H num_taps, H sender,
#   I row_start, I row_count, I valid_rows, I hidden, H dtype, H block, H num_blocks, H flags,
#   I payload_crc32 (0 = not checked), I aux
_HEADER = struct.Struct("<IHHQQHHHHIIIIHHHHII")
HEADER_BYTES = 64
assert _HEADER.size <= HEADER_BYTES

FLAG_CRC = 1


@dataclass(frozen=True)
class TapHeader:
    kind: int
    seq_id: int  # ordinal of the sequence in this run, 0-based, after prefill warm-up; same on every stage
    dataset_index: int = 0  # the sample's index in the dataset (for resume and dedup)
    tap_layer: int = 0  # global target layer id (e.g. 51)
    tap_idx: int = 0  # position of tap_layer in the configured tap list (0..num_taps-1)
    num_taps: int = 5
    sender: int = 0  # MPI rank of the sender
    row_start: int = 0
    row_count: int = 0
    valid_rows: int = 0  # real tokens of the sequence (actual_end); rows past it are padding
    hidden: int = 7168
    dtype: int = DTYPE_BF16
    block: int = 0
    num_blocks: int = 1
    flags: int = 0
    payload_crc32: int = 0
    aux: int = 0

    def pack(self) -> bytes:
        raw = _HEADER.pack(
            MAGIC,
            VERSION,
            self.kind,
            self.seq_id,
            self.dataset_index,
            self.tap_layer,
            self.tap_idx,
            self.num_taps,
            self.sender,
            self.row_start,
            self.row_count,
            self.valid_rows,
            self.hidden,
            self.dtype,
            self.block,
            self.num_blocks,
            self.flags,
            self.payload_crc32,
            self.aux,
        )
        return raw.ljust(HEADER_BYTES, b"\0")

    @classmethod
    def unpack(cls, raw: bytes) -> "TapHeader":
        if len(raw) != HEADER_BYTES:
            raise ValueError(f"tap header is {len(raw)} bytes, expected {HEADER_BYTES}")
        f = _HEADER.unpack_from(raw)
        if f[0] != MAGIC or f[1] != VERSION:
            raise ValueError(f"bad tap header magic/version {f[0]:#x}/{f[1]}")
        return cls(*f[2:])

    def payload_bytes(self) -> int:
        if self.kind == KIND_TAP:
            return self.row_count * self.hidden * 2
        if self.kind == KIND_TOKENS:
            return self.valid_rows * 4
        return 0


# MPI tags. Every (seq, tap, block) gets its own tag so the receiver can pre-post receives straight into the
# slot that owns them; the header rides a tag of its own so the payload lands without a bounce buffer.
SEQ_TAG_WINDOW = 4096  # seq_id modulo this; the queue depth must stay far below it
MAX_TAPS = 31  # tap_idx 31 is reserved for KIND_TOKENS
MAX_BLOCKS = 16
CONTROL_TAG = 1  # credits, END, ABORT (headers only)


def tag(seq_id: int, tap_idx: int, block: int, is_header: bool) -> int:
    """Tag for a TAP/TOKENS message. Uses 2 + 12 + 5 + 4 + 1 = 24 bits (OpenMPI's MPI_TAG_UB is far larger;
    the transport asserts MPI_TAG_UB >= 2**24 at start-up)."""
    if not (0 <= tap_idx <= MAX_TAPS and 0 <= block < MAX_BLOCKS):
        raise ValueError(f"tap_idx {tap_idx} / block {block} out of range")
    return (1 << 23) | ((seq_id % SEQ_TAG_WINDOW) << 10) | (tap_idx << 5) | (block << 1) | int(is_header)


def tokens_tap_idx() -> int:
    return MAX_TAPS


def drafter_fc_permutation(num_taps: int, hidden: int, tp: int) -> np.ndarray:
    """Input-feature order of the drafter's row-parallel `fc` when the taps arrive tap-major.

    The H2D global tensor per micro-batch is [N, num_taps, C, hidden] (tap-major, so each received tap lands
    contiguously). Sharding dim 3 over TP gives chip d the columns [d*h, (d+1)*h) of every tap (h = hidden / tp),
    which the device concatenates over taps into [N, 1, C, num_taps*h]. Chip d's local feature k = t*h + j is
    global concat feature t*hidden + d*h + j. Returns P with device-order feature i <- checkpoint feature P[i], so
    W_device = W_ckpt[:, P] (torch [out, in] layout) and W_ckpt[:, P] = W_device on save."""
    if hidden % tp or (hidden // tp) % 32:
        raise ValueError(f"hidden {hidden} does not split into 32-wide tiles over TP {tp}")
    h = hidden // tp
    d, t, j = np.meshgrid(np.arange(tp), np.arange(num_taps), np.arange(h), indexing="ij")
    return (t * hidden + d * h + j).reshape(-1)


def _self_test() -> None:
    hdr = TapHeader(
        KIND_TAP,
        seq_id=12345,
        dataset_index=987654321,
        tap_layer=67,
        tap_idx=3,
        sender=2,
        row_start=1024,
        row_count=1024,
        valid_rows=8000,
        block=1,
        num_blocks=8,
    )
    assert TapHeader.unpack(hdr.pack()) == hdr
    assert hdr.payload_bytes() == 1024 * 7168 * 2
    tags = {tag(s, t, b, h) for s in range(SEQ_TAG_WINDOW) for t in (0, 4, MAX_TAPS) for b in (0, 7) for h in (0, 1)}
    assert len(tags) == SEQ_TAG_WINDOW * 3 * 2 * 2 and max(tags) < 2**24 and CONTROL_TAG not in tags
    # The permutation reproduces the row-parallel fc of the contiguous layout exactly.
    rng = np.random.default_rng(0)
    taps, hidden, tp, out, c = 5, 256, 8, 16, 4
    x = rng.standard_normal((taps, c, hidden)).astype(np.float32)  # tap-major, as received
    w = rng.standard_normal((out, taps * hidden)).astype(np.float32)  # checkpoint fc.weight [out, in]
    ref = np.concatenate(list(x), axis=1) @ w.T  # [c, out]: fc(cat(taps))
    p = drafter_fc_permutation(taps, hidden, tp)
    wd = w[:, p]
    h = hidden // tp
    partials = [
        np.concatenate([x[t, :, d * h : (d + 1) * h] for t in range(taps)], axis=1)
        @ wd[:, d * taps * h : (d + 1) * taps * h].T
        for d in range(tp)
    ]
    assert np.allclose(sum(partials), ref, atol=1e-3)
    assert np.array_equal(np.argsort(p)[p], np.arange(p.size))
    print("tap_wire self-test OK")


if __name__ == "__main__":
    _self_test()
