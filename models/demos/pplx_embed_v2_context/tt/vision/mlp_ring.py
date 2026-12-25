# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""MLP branch of a vision block with its residual add, one ttnn.generic_op: y = residual + gelu_tanh(x W1 + b1) W2 + b2.

Every core of the grid owns some tile rows (by grid row) and some hidden columns (by grid column). x is multicast along the
grid rows, two tile rows at a time (after a norm with a Preload they lie ready in the L1 of the core that sends them), the weights down the
grid columns. The hidden activations never leave their core: each core multiplies them with its rows of W2, and the partial sums of the output go around a ring of the G cores of a grid row. Every core works
on another piece of the output columns at each of the G steps, so all cores have the same work. The residual is added
to the finished piece where it lies, and both data movement kernels send the tiles to the cores of the residual. LoFi, bf16 DST.

The biases are extra K steps of the matmuls: a "ones" tile (columns 0 to 2 are 1) times a weight tile whose rows 0 to 2 add
up to the bias, each rounded to what LoFi reads. Kernels: tt/vision/kernels/mlp_ring/."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import TILE
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _accessor, _cb
from models.demos.pplx_embed_v2_context.tt.vision.ln_split import residual_buffer, residual_map, target

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "mlp_ring"
BIAS_TERMS = 3
SLOTS = 2


def _round5(x):
    m, e = torch.frexp(x)
    return torch.ldexp(torch.round(m * 32) / 32, e)


def _bias_rows(b: torch.Tensor) -> torch.Tensor:
    """[N] -> [32, N]: rows 0 .. BIAS_TERMS - 1 sum to b, every value exact in bfp8 (one exponent per 16 values) and
    in the 5 significant bits LoFi reads."""
    rows, rest = torch.zeros(TILE, b.numel(), dtype=torch.float64), b.double().clone()
    for i in range(BIAS_TERMS):
        v = rest
        for _ in range(2):
            g = v.view(-1, 16)
            _, e = torch.frexp(g.abs().amax(dim=1, keepdim=True))
            step = torch.ldexp(torch.ones_like(e, dtype=torch.float64), e - 7)
            v = _round5(torch.round(g / step) * step).view(-1)
        rows[i] = v
        rest = rest - v
    return rows.float()


@dataclass
class MlpRingWeights:
    """The tiles of [K + 32, H] (W1^T, then the tile row of b1) and [H + 32, K] (W2^T, b2) in bfp8, one slice per grid column
    after the other, each laid out for reads of q consecutive tiles per DRAM bank (kernels/mlp_ring/slice.hpp)."""

    w1: ttnn.Tensor
    w2: ttnn.Tensor
    q1: int
    q2: int
    banks: int
    kt: int
    ht: int


def ones_tiles(device):
    t = torch.zeros(1, 1, TILE, TILE)
    t[..., :BIAS_TERMS] = 1.0
    return tuple(
        ttnn.from_torch(t, dtype=d, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
        for d in (ttnn.bfloat16, ttnn.bfloat8_b)
    )


def mlp_ring_weights(device, w1, b1, w2, b2) -> MlpRingWeights:
    """w1 [H, K], w2 [K, H] (torch, already rounded for LoFi), b1 [H], b2 [K]. The kernel's activation gives 2 gelu, so w2 is stored halved (exact in bfp8)."""
    gx, g = device.compute_with_storage_grid_size().x, device.dram_grid_size()
    nb, k, h = g.x * g.y, w1.shape[1] // TILE, w1.shape[0] // TILE
    cols = _split(h + 1, gx)

    def up(w, b, slices):
        t = torch.cat((w.float().T, _bias_rows(b)))
        t = t.view(t.shape[0] // TILE, TILE, -1, TILE).transpose(1, 2)  # [rows, columns, 32, 32]
        parts = [t[r][:, c].reshape(-1, TILE, TILE) for r, c in slices]
        q = -(-max(len(p) for p in parts) // nb)
        out = torch.zeros(len(parts), nb * q, TILE, TILE)
        for o, p in zip(out, parts):
            i = torch.arange(len(p))
            o[i // q + nb * (i % q)] = p
        return (
            ttnn.from_torch(
                out.view(1, 1, -1, TILE),
                dtype=ttnn.bfloat8_b,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            ),
            q,
        )

    every = slice(None)
    a, q1 = up(w1, b1, [(every, slice(s, min(s + n, h))) for s, n in cols])
    b, q2 = up(w2 / 2, b2, [(slice(s, s + n), every) for s, n in cols])
    return MlpRingWeights(a, b, q1, q2, nb, k, h)


def _split(n, parts):
    """[(start, count)] of n items in `parts` parts, the larger parts first"""
    base, extra = divmod(n, parts)
    out, s = [], 0
    for i in range(parts):
        c = base + (i < extra)
        out.append((s, c))
        s += c
    return out


def _pieces(nr, pairs, parts):
    """The nr x pairs units (a unit: 2 output columns of one tile row) in `parts` pieces of nearly equal size, each a list of
    runs (pair, first row, rows): whole pairs first, then a share of the rows of the pairs that are left."""
    base, extra = divmod(pairs, parts)
    out = []
    for i, (u, n) in enumerate(_split(extra * nr, parts)):
        runs = [(i * base + j, 0, nr) for j in range(base)]
        while n:
            q, r = divmod(u, nr)
            m = min(n, nr - r)
            runs.append((base * parts + q, r, m))
            u, n = u + m, n - m
        out.append(runs + [(0, 0, 0)] * (base + 2 - len(runs)))
    return out


class Preload:
    """What ln_split.layer_norm prepares for the mlp_ring that follows: the W1 slices in an L1 buffer, and its input in units of two tile
    rows, each in the L1 of the core that multicasts it (kernels/ln_split/units.hpp)."""

    def __init__(self, device, rows: int, w: MlpRingWeights):
        g = device.compute_with_storage_grid_size()
        self.device, self.gx, self.gy, self.w, self.w1 = device, g.x, g.y, w, w.w1
        self.kt1, self.cols = w.kt + 1, _split(w.ht + 1, g.x)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        tiles = self.kt1 * self.cols[0][1]
        self.buffer = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, tiles * g.x * g.y * TILE, TILE]),
            ttnn.bfloat8_b,
            ttnn.TILE_LAYOUT,
            device,
            ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(cores, [tiles * TILE, TILE], ttnn.ShardOrientation.ROW_MAJOR),
            ),
        )

        self.rows = rows

    def target(self, dtype):
        """None for bf16: with the results of earlier images in L1 there is no room for that"""
        return None if dtype == ttnn.bfloat16 else target(self.device, self.rows, self.w.kt, 2 * self.kt1, dtype, 1)

    def compile_args(self):
        return [1, self.w.banks, self.w.q1, self.gy, *_accessor(self.w1)]

    def runtime_args(self, i):
        c, r = i % self.gx, i // self.gx
        at = [self.device.worker_core_from_logical_core(ttnn.CoreCoord(c, y)) for y in (0, self.gy - 1)]
        tiles = self.kt1 * (self.cols[c][1] - (c == self.gx - 1))
        senders = (c % self.gy, (c + self.gy // 2) % self.gy)  # of the two halves
        return [
            self.w1.buffer_address(),
            self.buffer.buffer_address(),
            c,
            tiles,
            senders.index(r) if r in senders else 2,
            at[0].x,
            *(a.y for a in at),
        ]


def preload(device, rows, w: MlpRingWeights):
    """A Preload when the norm of `rows` tile rows runs on every core and a grid row has a core for each of its units, else None"""
    g = device.compute_with_storage_grid_size()
    return Preload(device, rows, w) if g.x * g.y <= rows <= 2 * g.x * g.y else None


def mlp_ring(x, residual, w: MlpRingWeights, ones, pre: Preload | None = None, zones: int = 0):
    """x [1, 1, M, K] bf16 or bfp8 (normalized input) or, with pre, laid out by Preload.target, residual: core-local (ln_split.py)
    -> a new core-local residual. pre: W1 already in L1"""
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    units_in = x.is_sharded()
    mt, kt, ht = pre.rows if units_in else x.shape[-2] // TILE, w.kt, w.ht
    gy = min(gy, mt)
    kt1 = kt + 1
    y, where = residual_buffer(device, mt, kt), residual_map(device, mt, kt)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    rows, cols = _split(mt, gy), _split(ht + 1, gx)
    nx_units = 4 if x.dtype == ttnn.bfloat8_b else 2  # 2-row units of x in L1; more do not fit in bf16
    ones = (ones[int(x.dtype == ttnn.bfloat8_b)], ones[1])  # a K step of x, a hidden column
    n_runs = kt // 2 // gx + 2
    rmax, cmax = rows[0][1], cols[0][1]
    units = [sum(n for *_, n in p) for p in _pieces(rmax, kt // 2, gx)]
    sl = 2 * max(units)
    at = [[device.worker_core_from_logical_core(ttnn.CoreCoord(c, r)) for c in range(gx)] for r in range(gy)]
    rd, wr, cp = [], [], []
    for r in range(gy):
        pieces = _pieces(rows[r][1], kt // 2, gx)
        # first part of a piece: about half of its first run, in whole subblocks of 8 rows
        cut = 2 * min(8, *(p[0][2] for p in pieces))
        for c in range(gx):
            core, (r0, nr), (_, cw) = ttnn.CoreCoord(c, r), rows[r], cols[c]
            hw = cw - (c == gx - 1)  # the last column also holds the ones tile that picks b2
            plan = [pieces[(c + s) % gx] for s in range(gx)]
            last = [v for run in plan[-1] for v in run]
            rd.append(
                (
                    core,
                    [
                        x.buffer_address(),
                        residual.buffer_address(),
                        ones[0].buffer_address(),
                        ones[1].buffer_address(),
                        r0,
                        nr,
                        c,
                        (r + 5) % gx,
                        at[r][0].y,
                        *(q.x for q in at[r]),
                        cw,
                        hw if hw < cw else 0xFFFF,
                        y.buffer_address(),
                        r,
                        *last,
                    ],
                )
            )
            nx, pv = at[r][(c - 1) % gx], at[r][(c + 1) % gx]
            wr.append(
                (
                    core,
                    [
                        w.w1.buffer_address(),
                        w.w2.buffer_address(),
                        y.buffer_address(),
                        r0,
                        nr,
                        r,
                        at[r][c].x,
                        at[0][c].y,
                        at[gy - 1][c].y,
                        c,
                        hw,
                        cw,
                        nx.x,
                        nx.y,
                        pv.x,
                        pv.y,
                        cut,
                        *(2 * sum(n for *_, n in p) for p in plan),
                        *last,
                    ],
                )
            )
            cp.append((core, [nr, hw, cw, cut, *(v for p in plan for run in p for v in run)]))

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=config,
            defines=[("ZONES", "1")] if zones else [],
        )

    kernels = [
        kernel(
            "reader.cpp",
            [
                kt1,
                kt,
                gx,
                sl,
                n_runs,
                nx_units,
                int(units_in),
                *_accessor(x),
                *_accessor(ones[0]),
                *_accessor(ones[1]),
                *where,
            ],
            rd,
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            "writer.cpp",
            [
                kt1,
                kt,
                gx,
                sl,
                SLOTS,
                w.banks,
                gy,
                n_runs,
                w.q1,
                int(pre is not None),
                w.q2,
                *_accessor(w.w1),
                *_accessor(w.w2),
                *where,
            ],
            wr,
            ttnn.WriterConfigDescriptor(),
        ),
        kernel(
            "compute.cpp",
            [kt1, kt, gx, sl, n_runs],
            cp,
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False
            ),
        ),
    ]
    b16, b8 = ttnn.bfloat16, ttnn.bfloat8_b
    cbs = [
        _cb(0, nx_units * 2 * kt1, x.dtype, cores),
        ttnn.cb_descriptor_from_sharded_tensor(1, pre.buffer) if pre else _cb(1, kt1 * cmax, b8, cores),
        _cb(2, cmax * kt, b8, cores),
        _cb(3, 4, b8, cores),
        _cb(4, sl, b16, cores),
        _cb(5, 1, b8, cores),
        _cb(24, rmax * cmax, b8, cores),
        _cb(25, SLOTS * sl, b16, cores),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(6)]
    ttnn.generic_op(
        [x, residual, w.w1, w.w2, *(ones if ones[0] is not ones[1] else ones[:1]), *([pre.buffer] if pre else []), y],
        ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems),
    )
    return y
