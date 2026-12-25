# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Narrow-N matmul y = x @ w for N <= ~4 tiles per grid column (N = 1024: the MLP down projection K = 3584 and the
GDN out projection K = 2048), one ttnn.generic_op. Kernels: tt/kernels/mm_nn/.

Why: at M = 4096 / 8192 (8 / 16 rows of 512 tokens) minimal_matmul runs the down projection at 48 / 56 % of the LoFi peak and the K = 2048 out projections at 37 %.
Grid column cx owns nc = 2-3 output tile columns with their full-K weight slice RESIDENT in L1 (read once by the
column's top core, multicast down the column in K-blocks); grid row cy owns ceil(Mt / gy) tile rows whose x is
streamed in (row, K-block) chunks through a small ring, read once by the row's left core and multicast along the row.
Every output tile is one full-K DST accumulation; no row passes (mm_col with pw = 1 and > 1 row pass hung).

    y = nn_matmul(x, w, out_dtype=ttnn.bfloat16, fidelity="lofi", fp32_acc=True, memory_config=None)
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt import placement

from models.demos.pplx_embed_v2_context.tt.mm_col import _FID, _FID_ENUM, _acc, _cb, _split, _tb

TILE = 32
KDIR = Path(__file__).resolve().parent / "kernels" / "mm_nn"

# routing switch: PPLX_MM_NN=0 disables; PPLX_MM_NN_SITES (down, out)
ENABLED = os.environ.get("PPLX_MM_NN", "1") == "1"
# default site: the K = 2048 out projection; down (K = 3584) is slower than with minimal_matmul
SITES = set(os.environ.get("PPLX_MM_NN_SITES", "out").split(","))
KB = int(os.environ.get("PPLX_MM_NN_KB", "32"))  # x chunk / weight block K tiles (largest divisor of Kt <= KB)
WS = int(os.environ.get("PPLX_MM_NN_WS", "3"))  # weight K-block owners (readers + multicasters) per grid column
XS = int(os.environ.get("PPLX_MM_NN_XS", "4"))  # x chunk owners (DRAM readers + multicasters) per grid row
DEPTH = int(os.environ.get("PPLX_MM_NN_DEPTH", "8"))  # x ring depth in chunks (>= XS + 1)
OUT_DEPTH = int(os.environ.get("PPLX_MM_NN_OUT_DEPTH", "8"))
CB_BUDGET = int(os.environ.get("PPLX_MM_NN_CB_KB", "640")) * 1024
RT = int(os.environ.get("PPLX_MM_NN_RT", "1"))  # 2: two tile rows per DST block (full-sync DST if > half)
MIN_ROWS = int(os.environ.get("PPLX_MM_NN_MIN_ROWS", "4"))  # tile rows per grid row
GRID = None  # (gx, gy) override for tests
DBG = 0  # probe only: reader bit0 skip x DRAM reads, bit1 skip x multicast data


def _grid(device):
    if GRID is not None:
        return ttnn.CoreCoord(*GRID)
    return device.compute_with_storage_grid_size()


def _xy(device, cx, cy):
    c = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
    return [c.x, c.y]


def plan(device, M, K, N, x_dtype, w_dtype, fp32_acc, out_dtype):
    """(kb, ncmax, cb_bytes) or None."""
    g = _grid(device)
    Mt, Kt, Nt = math.ceil(M / TILE), K // TILE, N // TILE
    if (
        K % TILE
        or N % TILE
        or Nt < g.x
        or Mt < (min(MIN_ROWS, placement.NN_MIN_ROWS) if placement.active() else MIN_ROWS) * g.y
    ):
        return None
    ncmax = math.ceil(Nt / g.x)
    if RT * ncmax > (8 if fp32_acc else 16) or ncmax > (4 if fp32_acc else 8):
        return None
    kb = max(d for d in range(1, min(KB, Kt) + 1) if Kt % d == 0)
    if DEPTH < min(XS, g.x) + (2 if RT == 2 else 1):
        return None
    cb = Kt * ncmax * _tb(w_dtype) + DEPTH * kb * _tb(x_dtype) + OUT_DEPTH * _tb(out_dtype)
    if cb > CB_BUDGET:
        return None
    return kb, ncmax, cb


def use_nn(device, M, K, N, x_dtype, w_dtype, fp32_acc, out_dtype, site="down") -> bool:
    if not ENABLED or site not in SITES:
        return False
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
    g = _grid(device)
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
            rd.append(
                (
                    (cx, cy),
                    [
                        x.buffer_address(),
                        w.buffer_address(),
                        r0,
                        nr,
                        n0,
                        nc,
                        cy if cy < SW else SW,
                        top.x,
                        top.y,
                        bot.x,
                        bot.y,
                        0,
                        0,
                        cx if cx < S else S,
                        lft.x,
                        lft.y,
                        rgt.x,
                        rgt.y,
                    ]
                    + [v for s_ in range(S) for v in _xy(device, s_, cy)]
                    + [v for s_ in range(SW) for v in _xy(device, cx, s_)],
                )
            )
            wr.append(((cx, cy), [y.buffer_address(), r0, nr, n0, nc]))
            cp.append(((cx, cy), [nr, nc]))
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Kt, Nt, kb, g.y, g.x, DBG, S, SW, RT, *_acc(x), *_acc(w)],
            runtime_args=rd,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[Nt, *_acc(y)],
            runtime_args=wr,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kb, Kt // kb, RT],
            runtime_args=cp,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=_FID[fidelity],
                fp32_dest_acc_en=fp32_acc,
                dst_full_sync_en=RT * ncmax > (4 if fp32_acc else 8),
            ),
        ),
    ]
    cbs = [_cb(0, DEPTH * kb, x.dtype, cores), _cb(1, Kt * ncmax, w.dtype, cores), _cb(16, OUT_DEPTH, out_dtype, cores)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(2 + SW + S)]
    ttnn.generic_op([x, w, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return y
