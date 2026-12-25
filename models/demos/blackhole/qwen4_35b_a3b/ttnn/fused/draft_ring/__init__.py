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


def reference_ring_write(
    ring: np.ndarray, rows: np.ndarray, p, row_layout: int, lane_rows: int = LANE_ROWS
) -> np.ndarray:  # rows [32 * NT, hd] (D-796: 64 rows at B 8 x 8)
    """ring [B, RS, hd] (a copy is returned), rows [32, hd]; row of (lane u, j) = u * R + j (layout 0) or j * B + u (layout 1) lands in slot (p_u + j) % RS. Layout 2 (a prefill chunk): ``p`` = (lane, p0): row r of the
    ``32 * NT`` consecutive rows (a slab: D-797) lands in slot (p0 + r) % RS of that lane."""
    out = ring.copy()
    B, RS = ring.shape[0], ring.shape[1]
    if row_layout == 2:
        lane, p0 = p
        for r in range(rows.shape[0]):
            out[lane, (int(p0) + r) % RS] = rows[r]
        return out
    for u in range(B):
        for j in range(lane_rows):
            r = u * lane_rows + j if row_layout == 0 else j * B + u
            out[u, (int(p[u]) + j) % RS] = rows[r]
    return out


class DraftRingWrite:
    """The program on persistent tensors: ``ring_k`` / ``ring_v`` [B, 1, RS, hd] TILE bf16 (written in place; a LIST of L of them = L layers in ONE program), ``pos`` uint32 RM [1, 1, 1, 16]
    (word u = p_u). ``write(rows_k, rows_v, k_off, v_off)`` takes the row tensors of the call, bf16 TILE [L, 1, 32, W] (layer l = batch l; K / V are the hd / 32 tile columns from tile
    column ``k_off`` / ``v_off`` of each layer's tile row 0: a V inside a wider matmul output is read in place). Their addresses are runtime args: the program is rebuilt per call,
    like ``DraftWalk``."""

    def __init__(
        self,
        dev,
        B,
        RS,
        hd,
        ring_k,
        ring_v,
        pos,
        *,
        row_layout: int,
        mutant: int = 0,
        cores: int | None = None,
        lane: int = 0,
        lane_rows: int = LANE_ROWS,
        rows_tiles: int = 1,
    ):
        rk = list(ring_k) if isinstance(ring_k, (list, tuple)) else [ring_k]
        rv = list(ring_v) if isinstance(ring_v, (list, tuple)) else [ring_v]
        if (
            RS % 32
            or RS < 64
            or hd % 32
            or not 1 <= B <= POS_WORDS
            or row_layout not in (0, 1, 2)
            or (row_layout != 2 and not 1 <= rows_tiles <= 2)
            or (row_layout != 2 and (not 1 <= lane_rows <= 8 or B * lane_rows > 32 * rows_tiles))
            or (row_layout == 2 and not 1 <= rows_tiles <= RS // 32)
            or not 0 <= lane < B
            or len(rk) != len(rv)
            or not rk
        ):
            raise ValueError(
                f"draft_ring: bad geometry B {B} RS {RS} hd {hd} layout {row_layout} layers {len(rk)}/{len(rv)}"
            )
        for name, t in [(f"ring_k[{i}]", t) for i, t in enumerate(rk)] + [
            (f"ring_v[{i}]", t) for i, t in enumerate(rv)
        ]:
            if t.dtype != BF16 or t.layout != ttnn.TILE_LAYOUT or tuple(t.shape) != (B, 1, RS, hd):
                raise ValueError(
                    f"draft_ring: {name} must be bf16 TILE {(B, 1, RS, hd)}, got {t.dtype} {t.layout} {tuple(t.shape)}"
                )
        if pos.dtype != UINT32 or pos.layout != ttnn.ROW_MAJOR_LAYOUT or int(np.prod(pos.shape)) != POS_WORDS:
            raise ValueError(
                f"draft_ring: pos must be uint32 RM with {POS_WORDS} words, got {pos.dtype} {tuple(pos.shape)}"
            )
        self.dev, self.B, self.RS, self.hd, self.layout, self.mutant = dev, B, RS, hd, row_layout, int(mutant)
        self.HT, self.L = hd // 32, len(rk)
        self.ring_k, self.ring_v, self.pos = rk, rv, pos
        self.lane, self.R, self.NT = lane, lane_rows, rows_tiles
        self.units = self.L * 2 * (1 if row_layout == 2 else B) * self.HT
        self.cores = cores  # None: one unit per core up to the grid (a test forces fewer to run several units per core)

    def _rows_geometry(self, name, t, off):
        w = t.shape[-1]
        if (
            t.dtype != BF16
            or t.layout != ttnn.TILE_LAYOUT
            or tuple(t.shape)[:3] != (self.L, 1, 32 * self.NT)
            or w % 32
            or off < 0
            or off + self.hd // 32 > w // 32
        ):
            raise ValueError(
                f"draft_ring: {name} must be bf16 TILE ({self.L}, 1, {32 * self.NT}, W) with tile columns {off}..{off + self.HT - 1} inside, got {t.dtype} {t.layout} {tuple(t.shape)}"
            )
        return w // 32  # tiles per layer = the page stride

    def _build(self, rows_k, rows_v, k_off, v_off):
        work = fp.split_work(self.units, self.dev, cores=self.cores)
        cores = fp.core_set(work)
        ks, vs = self._rows_geometry("rows_k", rows_k, k_off), self._rows_geometry("rows_v", rows_v, v_off)
        cta = [self.B, self.RS, self.layout, self.HT, self.L, ks, k_off, vs, v_off, self.lane]
        for t in (rows_k, rows_v, self.pos, self.ring_k[0], self.ring_v[0]):
            cta.extend(fp.accessor_args(t))
        cta.append(getattr(self, "kernel_rows", self.R))
        cta.append(self.NT)
        addrs = [t.buffer_address() for t in (rows_k, rows_v, self.pos)]
        rings = [t.buffer_address() for t in self.ring_k + self.ring_v]
        slab = self.layout == 2 and self.NT > 1  # D-797: NG granules per program; NG == 1 keeps ring_write.cpp
        rta = [(w.core, addrs + [w.start, w.count] + ([self.NT] if slab else []) + rings) for w in work]
        kernel = fp.reader_kernel(
            fp.kernel_source(NAME, "ring_write_slab.cpp" if slab else "ring_write.cpp"),
            cores,
            cta,
            rta,
            defines=[("DR_MUTANT", str(self.mutant))],
        )
        cbs = [fp.cb_descriptor(0, UINT32, 64 + (2 + self.NT) * 2048 + 64, 1, cores)]
        return fp.program_descriptor([kernel], cbs)

    def write(self, rows_k, rows_v, k_off: int = 0, v_off: int = 0):
        desc = self._build(rows_k, rows_v, k_off, v_off)
        return fp.run_program([rows_k, rows_v, self.pos, *self.ring_k, *self.ring_v], desc)
