# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Narrow-N matmul y = x @ w (at most 4 output tiles per grid column), one ttnn.generic_op. Kernels: tt/kernels/mm_nn/.

    y = nn_matmul(x, w, out_dtype=ttnn.bfloat16, fidelity="lofi", fp32_acc=True, memory_config=None)

Used for the GDN out projection (K = 2048, N = 1024), where minimal_matmul runs well below the FPU peak at 4k-8k rows.
Grid column cx owns 2-3 output tile columns with their full-K weight slice resident in L1 (read in K-blocks by SW
owner cores of the column, each multicasting its blocks down the column); grid row cy owns ceil(Mt / gy) tile rows
whose x streams in (row, K-block) chunks through a small ring, each chunk read by one of the row's first S cores and
multicast along the row. Every output tile is one full-K DST accumulation; no row passes.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.mm_col import _FID, _FID_ENUM, _acc, _cb, _split, _tb, _xy

TILE = 32
KDIR = Path(__file__).resolve().parent / "kernels" / "mm_nn"

KB = 32  # x chunk / weight block K tiles (largest divisor of Kt <= KB)
WS = 3  # weight K-block owners (readers + multicasters) per grid column
XS = 4  # x chunk owners (DRAM readers + multicasters) per grid row
DEPTH = 8  # x ring depth in chunks (>= XS + 1)
OUT_DEPTH = 8  # output CB tiles
CB_BUDGET = 640 * 1024  # static CB bytes per core
MIN_ROWS = 4  # tile rows per grid row


def plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, out_dtype):
    """(kb, ncmax, cb_bytes) or None."""
    g = device.compute_with_storage_grid_size()
    Mt, Kt, Nt = math.ceil(M / TILE), K // TILE, N // TILE
    if K % TILE or N % TILE or Nt < g.x or Mt < MIN_ROWS * g.y:
        return None
    ncmax = math.ceil(Nt / g.x)
    if ncmax > (4 if fp32_acc else 8):
        return None
    kb = max(d for d in range(1, min(KB, Kt) + 1) if Kt % d == 0)
    if DEPTH < min(XS, g.x) + 1:
        return None
    cb = Kt * ncmax * _tb(w_dtype) + DEPTH * kb * _tb(x_dtype) + OUT_DEPTH * _tb(out_dtype)
    if cb > CB_BUDGET:
        return None
    return kb, ncmax, cb


def use_nn(device, M, K, N, x_dtype, w_dtype, fp32_acc, out_dtype) -> bool:
    return plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, out_dtype) is not None


def nn_matmul(x, w, *, out_dtype=ttnn.bfloat16, fidelity="lofi", fp32_acc=True, memory_config=None):
    device = x.device()
    M, K, N = x.shape[-2], x.shape[-1], w.shape[-1]
    fidelity = _FID_ENUM.get(fidelity, fidelity)
    pl = plan(device, M, K, N, x.dtype, w.dtype, fp32_acc, out_dtype)
    if pl is None:
        raise ValueError(f"nn_matmul: no plan for M={M} K={K} N={N}")
    kb, ncmax, _ = pl
    Mt, Kt, Nt = math.ceil(M / TILE), K // TILE, N // TILE
    g = device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    mem = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out_shape = list(x.shape)
    out_shape[-1] = N
    y = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, mem)
    S = max(1, min(XS, g.x))
    SW = max(1, min(WS, g.y))
    rd, wr, cp = [], [], []
    for cx in range(g.x):
        n0, nc = _split(Nt, g.x, cx)
        top = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, 0))
        bot = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, g.y - 1))
        for cy in range(g.y):
            r0, nr = _split(Mt, g.y, cy)
            lft = device.worker_core_from_logical_core(ttnn.CoreCoord(0, cy))
            rgt = device.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, cy))
            rd.append(((cx, cy), [x.buffer_address(), w.buffer_address(), r0, nr, n0, nc, min(cy, SW),
                                  top.x, top.y, bot.x, bot.y, min(cx, S), lft.x, lft.y, rgt.x, rgt.y]
                       + [v for s_ in range(S) for v in _xy(device, s_, cy)]
                       + [v for s_ in range(SW) for v in _xy(device, cx, s_)]))
            wr.append(((cx, cy), [y.buffer_address(), r0, nr, n0, nc]))
            cp.append(((cx, cy), [nr, nc]))
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "reader.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[Kt, Nt, kb, g.y, g.x, S, SW, *_acc(x), *_acc(w)],
                              runtime_args=rd, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "writer.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[Nt, *_acc(y)], runtime_args=wr,
                              config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "compute.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[kb, Kt // kb], runtime_args=cp,
                              config=ttnn.ComputeConfigDescriptor(math_fidelity=_FID[fidelity],
                                                                  fp32_dest_acc_en=fp32_acc)),
    ]
    cbs = [_cb(0, DEPTH * kb, x.dtype, cores), _cb(1, Kt * ncmax, w.dtype, cores), _cb(16, OUT_DEPTH, out_dtype, cores)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(2 + SW + S)]
    ttnn.generic_op([x, w, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return y
