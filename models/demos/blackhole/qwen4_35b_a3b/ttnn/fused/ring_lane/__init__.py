# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``RingLaneCopy``: snapshot / restore ONE LANE of the draft rings to / from a prefix-cache record tensor, ONE data-movement program each way (K-E phase 2, DFLASH2_PLAN 2.4: the draft ring is one more
carry of the tail record).  A record of one kv head = the 5 layers' K and V of the lane: [2 L, 1, RS, hd] bf16 TILE = 5.3 MB per kv head (10.65 MB for the two kv heads of the draft; the
``iface.ring_record_bytes`` of 2080 slots x 5120 B).  Pure tile copies (the lane's pages of a ring are contiguous), so snapshot / restore are bit-exact; the cost is the DRAM read + write of the record
(5.3 MB x 2 / 460 GB/s = ~23 us per kv head and direction, spread over the cores [E]: the G-E3 criterion is restore <= 0.1 ms)."""

from __future__ import annotations

import numpy as np

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp

NAME = "ring_lane"
BF16 = ttnn.bfloat16


def reference_snapshot(rings, lane: int) -> np.ndarray:
    """rings: NR arrays [B, RS, hd] -> the record [NR, RS, hd] (a copy of the lane)."""
    return np.stack([np.array(r[lane]) for r in rings])


def alloc_record(dev, n_rings: int, RS: int, hd: int = 128):
    """A record tensor [n_rings, 1, RS, hd] bf16 TILE in DRAM (allocated ONCE, like every record arena slot)."""
    return fp.allocate((n_rings, 1, RS, hd), BF16, ttnn.TILE_LAYOUT, dev)


class RingLaneCopy:
    """``rings`` = the 2 L ring tensors [B, 1, RS, hd] in the order K0 V0 K1 V1 ...; ``lane`` is baked in (one op per lane and direction: a trace replays it)."""

    def __init__(self, dev, rings, lane: int, mode: int, cores: int | None = None):
        if mode not in (0, 1) or not rings:
            raise ValueError("ring_lane: mode 0 (snapshot) / 1 (restore), at least one ring")
        s = tuple(rings[0].shape)
        B, one, RS, hd = s
        for i, t in enumerate(rings):
            if t.dtype != BF16 or t.layout != ttnn.TILE_LAYOUT or tuple(t.shape) != s:
                raise ValueError(
                    f"ring_lane: ring {i} must be bf16 TILE {s}, got {t.dtype} {t.layout} {tuple(t.shape)}"
                )
        if one != 1 or RS % 32 or hd % 32 or not 0 <= lane < B:
            raise ValueError(f"ring_lane: bad ring shape {s} / lane {lane}")
        self.dev, self.rings, self.lane, self.mode, self.cores = dev, list(rings), lane, mode, cores
        self.RS, self.hd = RS, hd
        self.TT = RS // 32 * (hd // 32)
        self.TPU = max(d for d in range(1, 17) if self.TT % d == 0)  # tiles per unit (<= 16: 32 KB of L1)
        self.units = len(rings) * (self.TT // self.TPU)

    def run(self, rec):
        want = (len(self.rings), 1, self.RS, self.hd)
        if rec.dtype != BF16 or rec.layout != ttnn.TILE_LAYOUT or tuple(rec.shape) != want:
            raise ValueError(
                f"ring_lane: rec must be bf16 TILE {want}, got {rec.dtype} {rec.layout} {tuple(rec.shape)}"
            )
        work = fp.split_work(self.units, self.dev, cores=self.cores)
        cores = fp.core_set(work)
        cta = (
            [self.mode, self.TPU, self.TT, self.lane, len(self.rings)]
            + fp.accessor_args(self.rings[0])
            + fp.accessor_args(rec)
        )
        addrs = [t.buffer_address() for t in self.rings]
        rta = [(w.core, [rec.buffer_address(), w.start, w.count] + addrs) for w in work]
        kernel = fp.reader_kernel(fp.kernel_source(NAME, "lane_copy.cpp"), cores, cta, rta)
        desc = fp.program_descriptor([kernel], [fp.cb_descriptor(0, ttnn.uint32, self.TPU * 2048 + 64, 1, cores)])
        return fp.run_program([rec, *self.rings], desc)
