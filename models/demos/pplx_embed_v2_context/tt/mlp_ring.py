# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""SwiGLU MLP of a text layer as one ttnn.generic_op: y = (silu(x Wg) * (x Wu)) Wd. For calls of a few rows.

    y = mlp_ring(x, w_gate_up, w_down)

Core (cx, cy) owns the tile rows of grid column cx and the hidden columns of grid row cy. x is multicast along the grid
columns, both weights along the grid rows. The hidden activations never leave their core: each core multiplies them with
its rows of Wd, and the partial sums of the output go around a ring of the cores of its grid column, every core working on
another piece of the output at each step, so all cores have the same work. LoFi, bf16 DEST, partial sums in bf16.
Kernels: tt/kernels/mlp_ring/."""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import TILE
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _TILE_BYTES, _accessor

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "mlp_ring"
ENABLED = int(os.environ.get("PPLX_MLP_RING", "1"))
FORCE = os.environ.get("PPLX_MLP_RING_PLAN", "")  # "panel width.slots" instead of the built-in choice (probes)
X_OWNERS = int(
    os.environ.get("PPLX_MLP_RING_XS", "0")
)  # cores of a grid column that read and multicast x rows in turn (0: 3 for few rows, 1 for many)
W2_SENDERS = int(os.environ.get("PPLX_MLP_RING_S2", "2"))  # cores of a grid row that read a share of the down weight
SENDERS = int(
    os.environ.get("PPLX_MLP_RING_Q", "1")
)  # cores of a grid row that send gate/up panels in turn (0: one per slot)
EDGE = int(
    os.environ.get("PPLX_MLP_RING_EDGE", "0")
)  # senders at the start of their row or column in NOC direction, not spread
WIN_X = int(
    os.environ.get("PPLX_MLP_RING_WIN_X", "16")
)  # x reads in flight per core when a core has many rows (0: no limit)
WIN_W1 = int(os.environ.get("PPLX_MLP_RING_WIN_W1", "0"))
WIN_W2 = int(os.environ.get("PPLX_MLP_RING_WIN_W2", "0"))
TOKENS = 32
STAGGER = int(os.environ.get("PPLX_MLP_RING_STAGGER", "1"))  # see _order
LOG = [
    None
]  # probes: L1 interleaved tensor of one 64-byte page per core for the time stamps of the data movement kernels
DBG = 0  # probes: 1 no gate/up reads, 2 no down reads, 4 no x reads, 8 no output writes, 16 no swiglu, 32 no matmuls,
# 64 / 128 / 256 no multicast of gate/up, x, down
SMALL_ROWS = 5  # tile rows per core up to which the panels are 4 tiles wide (fewer, larger multicasts), else 2


def _split(n, parts):
    """[(start, count)] of n items in `parts` parts, the larger parts first"""
    base, extra = divmod(n, parts)
    out, s = [], 0
    for i in range(parts):
        c = base + (i < extra)
        out.append((s, c))
        s += c
    return out


def _order(p0, np, pw, row):
    """The panels p0 .. p0 + np - 1 of grid row `row` (as offsets) in the order they are sent. A panel lies in the DRAM banks
    of its `pw` columns only, so the grid rows start in different banks and step through them."""
    phases = max(1, 8 // pw)
    if not STAGGER:
        return list(range(np))
    left, out = list(range(np)), []
    for j in range(np):
        i = min(left, key=lambda i: ((p0 + i - row - j) % phases, i))
        left.remove(i)
        out.append(i)
    return out


def _pieces(nr, pairs, parts):
    """The nr x pairs units (a unit: 2 output columns of one tile row) in `parts` pieces of nearly equal size, each a list
    of runs (pair, first row, rows): whole pairs first, then a share of the rows of the pairs that are left."""
    base, extra = divmod(pairs, parts)
    n_runs = base + 2 + max(0, math.ceil(extra / parts))
    out = []
    for i, (u, n) in enumerate(_split(extra * nr, parts)):
        runs = [(i * base + j, 0, nr) for j in range(base)]
        while n:
            q, r = divmod(u, nr)
            m = min(n, nr - r)
            runs.append((base * parts + q, r, m))
            u, n = u + m, n - m
        out.append(runs + [(0, 0, 0)] * (n_runs - len(runs)))
    return out


def panels(w1, pw):
    """w1 [1, 1, K, 2 H] on the device -> its tiles panel by panel (pw tile columns each), a panel stored such that every DRAM bank holds a run of
    consecutive tiles of it: few long reads instead of one per tile. Same tiles, so the same values."""
    device, g = w1.device(), w1.device().dram_grid_size()
    nb, t = g.x * g.y, ttnn.to_torch(w1)[0, 0].float()
    kt, n = t.shape[0] // TILE, t.shape[1] // TILE
    if n % pw or kt * pw % nb:
        return None
    t = t.view(kt, TILE, n // pw, pw, TILE).permute(2, 0, 3, 1, 4).reshape(n // pw, kt * pw, TILE, TILE)
    q, i = kt * pw // nb, torch.arange(kt * pw)
    out = torch.empty_like(t)
    out[:, i // q + nb * (i % q)] = t
    return ttnn.from_torch(
        out.view(1, 1, -1, TILE),
        dtype=w1.dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _plan(device, M, K, N1, N2, x_dtype, w1_dtype, w2_dtype, slots=2):
    """(panel width, slots, tiles of a partial-sum slot, sizes of the circular buffers) or None for unsupported shapes"""
    g = device.compute_with_storage_grid_size()
    mt, kt, n1, n2 = M // TILE, K // TILE, N1 // TILE, N2 // TILE
    if M % TILE or K % TILE or N1 % (4 * TILE) or n2 % 2 or mt < g.x or g.y < 2 or n1 // 4 < g.y:
        return None
    nr = math.ceil(mt / g.x)
    tb = _TILE_BYTES
    pw, slots = map(int, FORCE.split(".")) if FORCE else (4 if nr <= SMALL_ROWS else 2, slots)
    np = math.ceil(n1 // pw / g.y)
    hs = np * pw // 2
    slots = min(slots, n1 // pw // g.y)
    sl = 2 * max(sum(n for *_, n in p) for p in _pieces(nr, n2 // 2, g.y))
    both = math.lcm(tb[x_dtype], tb[ttnn.bfloat16])  # x and the partial sums share their memory
    xb = math.ceil(max(nr * kt * tb[x_dtype], 2 * sl * tb[ttnn.bfloat16]) / both) * both
    return (
        pw,
        slots,
        sl,
        dict(
            x=xb,
            w1=slots * kt * pw * tb[w1_dtype],
            w2=hs * n2 * tb[w2_dtype],
            hid=nr * hs * tb[ttnn.bfloat8_b],
            tok=TOKENS * 32,
            done=TOKENS * 32,
        ),
    )


def mlp_ring(x, w1, w2, memory_config=None, stored=None):
    """stored: {panel width: panels(w1, panel width)}, used where the plan has such panels.
    x [1, 1, M, K]; w1 [K, 2 H]: tile-pair interleaved [gate | up]; w2 [H, K] -> [1, 1, M, K] bf16, or None when the shape is not
    supported or the circular buffers do not fit below the tensors that are in L1 now"""
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    mt, kt, n1, n2 = x.shape[-2] // TILE, x.shape[-1] // TILE, w1.shape[-1] // TILE, w2.shape[-1] // TILE
    plan = (
        _plan(device, x.shape[-2], x.shape[-1], w1.shape[-1], w2.shape[-1], x.dtype, w1.dtype, w2.dtype)
        if ENABLED
        else None
    )
    if plan is None:
        return None
    pw, slots, sl, size = plan
    long = (stored or {}).get(pw)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, x.shape[-2], n2 * TILE]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        memory_config or ttnn.L1_MEMORY_CONFIG,
    )
    room = ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    if long is not None and not FORCE:  # a third slot, to read ahead
        more = _plan(device, x.shape[-2], x.shape[-1], w1.shape[-1], w2.shape[-1], x.dtype, w1.dtype, w2.dtype, 3)
        if sum(more[3].values()) <= room:
            pw, slots, sl, size = more
    if long is not None:
        w1 = long
    if sum(size.values()) > room:
        ttnn.deallocate(y)
        return None
    rows, panels = _split(mt, gx), _split(n1 // pw, gy)
    at = [[device.worker_core_from_logical_core(ttnn.CoreCoord(c, r)) for c in range(gx)] for r in range(gy)]
    xs, s2, q = (
        min(X_OWNERS or (3 if rows[0][1] <= SMALL_ROWS else 1), gy, 3),
        min(W2_SENDERS, 2),
        min(SENDERS or slots, slots, 4),
    )
    nb = 0 if long is None else device.dram_grid_size().x * device.dram_grid_size().y
    n_runs = len(_pieces(rows[0][1], n2 // 2, gy)[0])
    rd, wr, cp = [], [], []
    for c in range(gx):
        r0, nr = rows[c]
        pieces = _pieces(nr, n2 // 2, gy)
        if EDGE:
            owners = list(range(xs))
        else:  # x owners do not send weights
            free = [
                r
                for r in range(gy)
                if (c - r) % gx not in [i * gx // q for i in range(q)] + [2 + i * gx // s2 for i in range(s2)]
            ]
            owners = [free[(c + i * len(free) // xs) % len(free)] for i in range(xs)]
        for r in range(gy):
            core, me = ttnn.CoreCoord(c, r), at[r][c]
            p0, np = panels[r]
            snd = list(range(q)) if EDGE else [(r + i * gx // q) % gx for i in range(q)]
            snd2 = [gx - 1 - i for i in range(s2)] if EDGE else [(r + 2 + i * gx // s2) % gx for i in range(s2)]
            plan = [pieces[(r + s) % gy] for s in range(gy)]
            last = [v for run in plan[-1] for v in run]
            rd.append(
                (
                    core,
                    [
                        w1.buffer_address(),
                        nr,
                        p0,
                        np,
                        snd.index(c) if c in snd else 0xFF,
                        me.y,
                        at[r][0].x,
                        at[r][gx - 1].x,
                        *(at[r][s].x for s in snd),
                        *_order(p0, np, pw, r),
                    ],
                )
            )
            nx, pv = at[(r - 1) % gy][c], at[(r + 1) % gy][c]
            wr.append(
                (
                    core,
                    [
                        w2.buffer_address(),
                        y.buffer_address(),
                        r0,
                        p0 * pw // 2,
                        np * pw // 2,
                        snd2.index(c) if c in snd2 else 0xFF,
                        me.y,
                        at[r][0].x,
                        at[r][gx - 1].x,
                        x.buffer_address(),
                        nr,
                        owners.index(r) if r in owners else 0xFF,
                        me.x,
                        at[0][c].y,
                        at[gy - 1][c].y,
                        nx.x,
                        nx.y,
                        pv.x,
                        pv.y,
                        *(2 * sum(n for *_, n in p) for p in plan),
                        *last,
                    ],
                )
            )
            cp.append((core, [nr, np, *(v for p in plan for run in p for v in run), *_order(p0, np, pw, r)]))

    log = (
        dict(defines=[("MLP_RING_LOG", "1")], common_runtime_args=[LOG[0].buffer_address()])
        if LOG[0] is not None
        else {}
    )

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            **log,
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=config,
        )

    kernels = [
        kernel(
            "reader.cpp",
            [kt, pw, n1, slots, xs, gx, gy, DBG, q, 0, WIN_W1, nb, *_accessor(w1)],
            rd,
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            "writer.cpp",
            [
                n2,
                gx,
                gy,
                sl,
                s2,
                n_runs,
                DBG,
                WIN_W2,
                xs,
                kt,
                WIN_X if rows[0][1] > SMALL_ROWS else 0,
                *_accessor(w2),
                *_accessor(y),
                *_accessor(x),
            ],
            wr,
            ttnn.WriterConfigDescriptor(),
        ),
        kernel(
            "compute.cpp",
            [kt, pw, n2, gy, sl, n_runs, DBG],
            cp,
            ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False),
        ),
    ]

    def cb(total, *formats):
        return ttnn.CBDescriptor(
            total_size=total,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=p) for i, d, p in formats
            ],
        )

    tb, b16, b8 = _TILE_BYTES, ttnn.bfloat16, ttnn.bfloat8_b
    cbs = [
        cb(size["x"], (0, x.dtype, tb[x.dtype]), (25, b16, tb[b16])),
        cb(size["w1"], (1, w1.dtype, tb[w1.dtype])),
        cb(size["w2"], (2, w2.dtype, tb[w2.dtype])),
        cb(size["hid"], (24, b8, tb[b8])),
        cb(size["tok"], (3, b8, 32)),
        cb(size["done"], (4, b8, 32)),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(16)]
    ttnn.generic_op([x, w1, w2, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return y
