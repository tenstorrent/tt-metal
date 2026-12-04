# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Gate projection + sigmoid gate in one ttnn.generic_op . Kernels: tt/kernels/gated_proj/.

    gated = gated_proj(x, w_gate, attn)        # = attn * sigmoid(x @ w_gate), out_dtype (bfp8)

x [1, 1, M, K] TILE DRAM (K = hidden); w_gate [1, 1, K, N] TILE DRAM; attn [1, 1, M, N] TILE DRAM (concat heads).
Matmul side = the row-owning design (tt/mm_row.py: x rows resident in L1, full-K weight panels read
once by core (0, 0) and multicast, one DST accumulation per output tile), fp32 DST at the explicit matmul fidelity.
Epilogue: the panel's attn tiles are copied into DST next to the gate tiles and attn * sigmoid(gate) runs on the PACK
thread's SFPU (as mm_row's SwiGLU), so the gate never goes to DRAM and attn is read once.

gate_mul_2d (kernels *2d.cpp) is the 2D variant without the o projection, for too few rows per core to feed the row-owning
design: grid row cy owns an output slice of G2D_ST tiles (its weight slice read once and multicast along the grid row,
resident), grid column cx owns a block of tile rows (x rows multicast down the grid column), and each core reads its own
attn tiles. bf16 DST, pw = G2D_PW, the same block-float sigmoid epilogue.
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.attn_l1 import cb_budget

TILE = 32
KDIR = Path(__file__).resolve().parent / "kernels" / "gated_proj"
_TB = {"BFLOAT16": 2048, "FLOAT32": 4096, "BFLOAT8_B": 1088, "BFLOAT4_B": 576}
_FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3,
        "hifi4": ttnn.MathFidelity.HiFi4}
_FID_INT = {"lofi": 0, "hifi2": 2, "hifi3": 3, "hifi4": 4}
CB_BUDGET = 1100 * 1024
PW = 2  # fp32 DST half = 4 tiles = pw gate + pw attn (bf16 DST: pw = 4)


def _tb(dtype) -> int:
    return _TB[str(dtype).split(".")[-1]]


def _cb(index, pages, dtype, cores):
    return ttnn.CBDescriptor(total_size=pages * _tb(dtype), core_ranges=cores,
                             format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype,
                                                                         page_size=_tb(dtype))])


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def plan(device, M, K, N, x_dtype, w_dtype, a_dtype, out_dtype, pw=PW, na_depth=2, o_dtype=None, n2=0, wdepth=2):
    """rmax (tile rows per core) or None when the CBs do not fit / the shape is not tile aligned.
    o_dtype / n2: o projection fused -> + resident gated rows (rmax x N, out_dtype) + y CB (o_dtype)."""
    if M % TILE or K % TILE or N % (TILE * pw):
        return None
    g = device.compute_with_storage_grid_size()
    G = g.x * g.y
    Mt, Kt = M // TILE, K // TILE
    rmax = math.ceil(Mt / G)
    cb = (rmax * Kt * _tb(x_dtype) + wdepth * Kt * pw * _tb(w_dtype) + na_depth * rmax * pw * _tb(a_dtype)
          + 2 * pw * _tb(out_dtype))
    if o_dtype is not None:
        pw2 = Kt * pw // (N // TILE)
        if pw2 < 1 or Kt * pw % (N // TILE) or n2 % (TILE * pw2):
            return None
        cb += rmax * (N // TILE) * _tb(out_dtype) + 2 * pw2 * _tb(o_dtype) - 2 * pw * _tb(out_dtype)
    return rmax if cb <= cb_budget(device, CB_BUDGET) else None


def gated_proj(x, w, attn, *, out_dtype=ttnn.bfloat8_b, mm_fid="lofi", accurate=True, fp32=True,
               attn_head_tiles=0, attn_writer=0, w_o=None, o_dtype=None, credit=0):
    """fp32: fp32 DST (pw = 2); else bf16 DST (pw = 4).
    attn_head_tiles (bias channel): attn has one pad tile after every attn_head_tiles data tiles (SDPA output
    over D + 32 per head); the reader skips them. 0 = dense attn [M, N].
    attn_writer: > 0 -> the writer reads attn, attn_writer panels deep (cb 2); 0 -> the reader (2 deep).
    w_o: [1, 1, N, N2] -> returns y = gated @ w_o (o_dtype) instead of gated: the gated rows stay in L1 and the
    w_o panels (N x pw2, pw2 = Kt * pw / Nt: same weight-CB pages) stream after the gate panels (o_proj fused).
    credit: > 0 -> that many alternating weight-sender cores with the credit protocol (reader.cpp): every core credits
    panel P + 1 before it waits for P and each sender prefetches its next panel from DRAM during P's multicast, with a
    weight CB of max(3, credit + 1) panels when that fits (else the one-sender ready / valid handshake)."""
    PW = 2 if fp32 else 4
    device = x.device()
    M, K, N = x.shape[-2], x.shape[-1], w.shape[-1]
    ahd = attn_head_tiles
    if attn.shape[-2] != M or attn.shape[-1] != N + (N // ahd if ahd else 0) or (ahd and (N // TILE) % ahd):
        raise ValueError(f"gated_proj: attn {tuple(attn.shape)} vs x {tuple(x.shape)} @ w {tuple(w.shape)}")
    na = attn_writer
    fo = w_o is not None
    n2 = w_o.shape[-1] if fo else 0
    rmax = plan(device, M, K, N, x.dtype, w.dtype, attn.dtype, out_dtype, PW, na_depth=max(2, na),
                o_dtype=o_dtype if fo else None, n2=n2)
    if rmax is None:
        raise ValueError(f"gated_proj: no plan for M={M} K={K} N={N}")
    wd = 2
    if credit:
        wd = max(3, credit + 1)
        if plan(device, M, K, N, x.dtype, w.dtype, a_dtype=attn.dtype, out_dtype=out_dtype, pw=PW, na_depth=max(2, na),
                o_dtype=o_dtype if fo else None, n2=n2, wdepth=wd) is None:
            credit, wd = 0, 2
    Mt, Kt, Nt = M // TILE, K // TILE, N // TILE
    nt2 = n2 // TILE
    pw2 = Kt * PW // Nt if fo else 1
    if fo and (w_o.shape[-2] != N or w_o.dtype != w.dtype):
        raise ValueError(f"gated_proj: w_o {tuple(w_o.shape)} {w_o.dtype} vs N={N} {w.dtype}")
    n_panels = Nt // PW
    g = device.compute_with_storage_grid_size()
    G = g.x * g.y
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    out_shape = list(attn.shape)
    out_shape[-1] = n2 if fo else N
    y = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), o_dtype if fo else out_dtype, ttnn.TILE_LAYOUT, device,
                                       ttnn.DRAM_MEMORY_CONFIG)
    lo = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    hi = device.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, g.y - 1))
    base, extra = divmod(Mt, G)
    S = max(1, min(credit, n_panels, G)) if credit else 1  # weight-panel sender cores
    snd = [device.worker_core_from_logical_core(c) for c in list(ttnn.corerange_to_cores(cores, row_wise=True))[:S]]
    snd_rt = [v for c in snd for v in (c.x, c.y)]
    rd_rt, wr_rt, cp_rt = [], [], []
    row = 0
    for i, c in enumerate(ttnn.corerange_to_cores(cores, row_wise=True)):
        n = base + (1 if i < extra else 0)
        rd_rt.append(((c.x, c.y), [x.buffer_address(), w.buffer_address(), attn.buffer_address(), row, n,
                                   i if i < S else S, lo.x, lo.y, hi.x, hi.y, *snd_rt,
                                   *([w_o.buffer_address()] if fo else [])]))
        wr_rt.append(((c.x, c.y), [y.buffer_address(), row, n, attn.buffer_address()]))
        cp_rt.append(((c.x, c.y), [n]))
        row += n
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "reader.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[Kt, Nt, PW, n_panels, G, rmax, S, *_acc(x), *_acc(w), *_acc(attn),
                                                 ahd, int(na > 0), int(fo), nt2, pw2, Nt, *_acc(w_o if fo else w),
                                                 S if credit else 0, wd],
                              runtime_args=rd_rt, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "writer.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[Nt, PW, n_panels, *_acc(y), na, ahd, rmax, *_acc(attn), int(fo),
                                                 nt2, pw2],
                              runtime_args=wr_rt,
                              config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "compute.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[Kt, PW, n_panels, _FID_INT[mm_fid], int(accurate), rmax, int(fo),
                                                 Nt, nt2, pw2],
                              runtime_args=cp_rt,
                              config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
                                                                  fp32_dest_acc_en=fp32)),
    ]
    cbs = [_cb(0, max(1, rmax) * Kt, x.dtype, cores), _cb(1, wd * Kt * PW, w.dtype, cores),
           _cb(2, max(2, na) * max(1, rmax) * PW, attn.dtype, cores), _cb(16, 1 if fo else 2 * PW, out_dtype, cores)]
    if fo:
        cbs += [_cb(3, max(1, rmax) * Nt, out_dtype, cores), _cb(17, 2 * pw2, o_dtype, cores)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(2 * S)]
    ttnn.generic_op([x, w, attn, y, *([w_o] if fo else [])],
                    ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return y


G2D_ST = 8
G2D_PW = 4


def plan2d(device, M, K, N, x_dtype, w_dtype, a_dtype, out_dtype) -> bool:
    if M % TILE or K % TILE or N % (G2D_ST * TILE):
        return False
    if any(str(t).split(".")[-1] not in _TB for t in (x_dtype, w_dtype, a_dtype, out_dtype)):
        return False
    g = device.compute_with_storage_grid_size()
    if g.y < N // TILE // G2D_ST:
        return False
    kt = K // TILE
    total = 2 * kt * _tb(x_dtype) + kt * G2D_ST * _tb(w_dtype) + 2 * G2D_ST * _tb(a_dtype) + 2 * G2D_ST * _tb(out_dtype)
    return total <= cb_budget(device, CB_BUDGET)


def gate_mul_2d(x, w, attn, *, out_dtype=ttnn.bfloat8_b, mm_fid="lofi", accurate=False, memory_config=None):
    """gated = attn * sigmoid(x @ w) (no o projection). memory_config: output placement (default DRAM)."""
    device = x.device()
    M, K = x.shape[-2], x.shape[-1]
    N = w.shape[-1]
    if tuple(attn.shape)[-2:] != (M, N):
        raise ValueError(f"gate_mul_2d: attn {tuple(attn.shape)} vs x {tuple(x.shape)} w {tuple(w.shape)}")
    mt, kt, nt = M // TILE, K // TILE, N // TILE
    st = G2D_ST
    ns = nt // st
    gx = device.compute_with_storage_grid_size().x
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, N]), out_dtype, ttnn.TILE_LAYOUT, device,
                                       memory_config or ttnn.DRAM_MEMORY_CONFIG)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, ns - 1))])
    base, extra = divmod(mt, gx)

    def phys(cx, cy):
        return device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))

    blocks, row0 = [], 0
    for cx in range(gx):
        n = base + (1 if cx < extra else 0)
        blocks.append((row0, n))
        row0 += n
    rd_rt, wr_rt, cp_rt = [], [], []
    for cy in range(ns):
        ws = phys(0, cy)
        wlo, whi = (phys(1, cy), phys(gx - 1, cy)) if gx > 1 else (ws, ws)
        for cx in range(gx):
            r0, n = blocks[cx]
            xs = phys(cx, 0)
            xlo, xhi = (phys(cx, 1), phys(cx, ns - 1)) if ns > 1 else (xs, xs)
            rd_rt.append(((cx, cy), [x.buffer_address(), w.buffer_address(), attn.buffer_address(), r0, n, cy,
                                     int(cy == 0), xs.x, xs.y, xlo.x, xlo.y, xhi.x, xhi.y,
                                     int(cx == 0), ws.x, ws.y, wlo.x, wlo.y, whi.x, whi.y]))
            wr_rt.append(((cx, cy), [y.buffer_address(), r0, n, cy]))
            cp_rt.append(((cx, cy), [n]))
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "reader2d.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[kt, nt, st, ns - 1, gx - 1, *_acc(x), *_acc(w), *_acc(attn)],
                              runtime_args=rd_rt, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "writer2d.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[nt, st, *_acc(y)], runtime_args=wr_rt,
                              config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "compute2d.cpp"),
                              source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=cores,
                              compile_time_args=[kt, G2D_PW, st, _FID_INT[mm_fid], int(accurate)],
                              runtime_args=cp_rt,
                              config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
                                                                  fp32_dest_acc_en=False)),
    ]
    cbs = [_cb(0, 2 * kt, x.dtype, cores), _cb(1, kt * st, w.dtype, cores), _cb(2, 2 * st, attn.dtype, cores),
           _cb(16, 2 * st, out_dtype, cores)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(4)]
    ttnn.generic_op([x, w, attn, y], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return y
