# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``DraftRingWrite``: the Dflash2 draft ring write (D5 context append and the D6 block's in-place K / V rows) as ONE data-movement program per layer (K-E phase 2).

Replaces the stock ``keep * ring + hit @ rows`` (3 programs per tensor, so 6 per layer in D5 and 6 in D6, plus ~2.7 MB of host-built hit / keep tables per round): the slot of row j of
lane u is ``(p_u + j) mod RS`` computed ON DEVICE from ``pos`` [B] (a persistent tensor), so a trace replays it. ``reference_ring_write`` is the host model
(== ``ring.HostRing.write``), ``kernels/ring_write.cpp`` documents the tensors and the unit decomposition.
"""

from __future__ import annotations

import numpy as np

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp

NAME = "draft_ring"
BF16, UINT32 = ttnn.bfloat16, ttnn.uint32
LANE_ROWS = 8
POS_WORDS = 16  # one 64 B page


def reference_ring_write(ring: np.ndarray, rows: np.ndarray, p, row_layout: int) -> np.ndarray:
    """ring [B, RS, hd] (a copy is returned), rows [32, hd]; row of (lane u, j) = u * 8 + j (layout 0) or j * B + u (layout 1) lands in slot (p_u + j) % RS."""
    out = ring.copy()
    B, RS = ring.shape[0], ring.shape[1]
    for u in range(B):
        for j in range(LANE_ROWS):
            r = u * LANE_ROWS + j if row_layout == 0 else j * B + u
            out[u, (int(p[u]) + j) % RS] = rows[r]
    return out


class DraftRingWrite:
    """The program on persistent tensors: ``ring_k`` / ``ring_v`` [B, 1, RS, hd] TILE bf16 (written in place), ``pos`` uint32 RM [1, 1, 1, 16] (word u = p_u). ``write(rows_k, rows_v)``
    takes the two [1, 1, 32, hd] TILE bf16 row tensors of the call (their addresses are runtime args: the program is rebuilt per call, like ``DraftWalk``).
    """

    def __init__(self, dev, B, RS, hd, ring_k, ring_v, pos, *, row_layout: int, mutant: int = 0):
        if RS % 32 or RS < 64 or hd % 32 or not 1 <= B <= POS_WORDS or row_layout not in (0, 1) or B * LANE_ROWS > 32:
            raise ValueError(f"draft_ring: bad geometry B {B} RS {RS} hd {hd} layout {row_layout}")
        for name, t in (("ring_k", ring_k), ("ring_v", ring_v)):
            if t.dtype != BF16 or t.layout != ttnn.TILE_LAYOUT or tuple(t.shape) != (B, 1, RS, hd):
                raise ValueError(
                    f"draft_ring: {name} must be bf16 TILE {(B, 1, RS, hd)}, got {t.dtype} {t.layout} {tuple(t.shape)}"
                )
        if pos.dtype != UINT32 or pos.layout != ttnn.ROW_MAJOR_LAYOUT or int(np.prod(pos.shape)) != POS_WORDS:
            raise ValueError(
                f"draft_ring: pos must be uint32 RM with {POS_WORDS} words, got {pos.dtype} {tuple(pos.shape)}"
            )
        self.dev, self.B, self.RS, self.hd, self.layout, self.mutant = dev, B, RS, hd, row_layout, int(mutant)
        self.HT = hd // 32
        self.ring_k, self.ring_v, self.pos = ring_k, ring_v, pos
        self.units = 2 * B * self.HT

    def _build(self, rows_k, rows_v):
        work = fp.split_work(self.units, self.dev)
        cores = fp.core_set(work)
        cta = [self.B, self.RS, self.layout, self.HT]
        for t in (rows_k, rows_v, self.pos, self.ring_k, self.ring_v):
            cta.extend(fp.accessor_args(t))
        addrs = [t.buffer_address() for t in (rows_k, rows_v, self.pos, self.ring_k, self.ring_v)]
        rta = [(w.core, addrs + [w.start]) for w in work]
        kernel = fp.reader_kernel(
            fp.kernel_source(NAME, "ring_write.cpp"), cores, cta, rta, defines=[("DR_MUTANT", str(self.mutant))]
        )
        cbs = [fp.cb_descriptor(0, UINT32, 64 + 3 * 2048 + 64, 1, cores)]
        return fp.program_descriptor([kernel], cbs)

    def write(self, rows_k, rows_v):
        for name, t in (("rows_k", rows_k), ("rows_v", rows_v)):
            if t.dtype != BF16 or t.layout != ttnn.TILE_LAYOUT or tuple(t.shape) != (1, 1, 32, self.hd):
                raise ValueError(
                    f"draft_ring: {name} must be bf16 TILE (1, 1, 32, {self.hd}), got {t.dtype} {t.layout} {tuple(t.shape)}"
                )
        return fp.run_program([rows_k, rows_v, self.pos, self.ring_k, self.ring_v], self._build(rows_k, rows_v))
