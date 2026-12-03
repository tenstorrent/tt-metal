# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fused residual add + RMSNorm with gamma, one ttnn.generic_op.

    y, n = add_rms_norm(a, b, gamma, eps=..., norm_dtype=ttnn.bfloat16)   # y = a + b, n = rms_norm(y) * gamma

a, b: [..., W] TILE, DRAM (or L1) interleaved, W tile-aligned; the sum y has a's dtype; gamma from
`make_gamma` ([1, 1, 32, W] fp32 TILE, the weight replicated over 32 rows). The add runs on the SFPU from
operands unpacked straight to DST (exact for fp32 inputs); y^2 and the row sum are fp32; y*rstd and *gamma run on
the FPU (tf32 operands), output rounded to norm_dtype. Kernels: tt/kernels/add_rms_norm/ (adapted from
models/experimental/chronos_forecast/ops/add_rms_norm).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.policy import pick

TILE = 32
KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "add_rms_norm"
STAGE_CB = 5  # gamma replica staging
A_CB, B_CB, SCALER_CB, GAMMA_CB, Y_OUT_CB, N_OUT_CB, Y_CB, SQ_CB, RSTD_CB = 0, 1, 2, 3, 16, 17, 24, 25, 26
_TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576, ttnn.float32: 4096}


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def make_gamma(weight: torch.Tensor, device, zero_centered: bool) -> ttnn.Tensor:
    """HF norm weight [W] -> gamma [1, 1, 32, W] fp32 TILE (1 + w when zero_centered), rows replicated."""
    g = weight.float() + 1.0 if zero_centered else weight.float()
    return ttnn.from_torch(
        g.reshape(1, 1, 1, -1).expand(1, 1, TILE, g.shape[-1]).contiguous(),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


# Per-core gamma replicas (row-major fp32 [copies, W] in DRAM, one 4*W-byte page per core): each core reads its own
# copy in one request instead of all cores reading the same 64 B pieces of one [32, W] tensor, which took 11-39 us of
# the ~50 us op at 1 row/core. The writer kernel (idle until the first y tiles) loads the replica, not the reader.


def make_gamma_rows(gamma_src: torch.Tensor, device) -> ttnn.Tensor:
    """gamma_src [W] (already 1 + w when zero-centered) -> [copies, W] fp32 ROW_MAJOR DRAM, copies = device cores."""
    g = device.compute_with_storage_grid_size()
    n = g.x * g.y
    return ttnn.from_torch(gamma_src.float().reshape(1, -1).expand(n, -1).contiguous(), dtype=ttnn.float32,
                           layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _cb(index, num_pages, dtype, cores):
    page = _TILE_BYTES[dtype]
    return ttnn.CBDescriptor(
        total_size=num_pages * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _accessor(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _split_rows(device, num_units):
    grid = device.compute_with_storage_grid_size()
    _, all_cores, group_1, _, per_core_1, per_core_2 = ttnn.split_work_to_cores(grid, num_units, True)
    n_group_1 = group_1.num_cores()
    cores = ttnn.corerange_to_cores(all_cores, row_wise=True)
    counts = [per_core_1 if i < n_group_1 else per_core_2 for i in range(len(cores))]
    # The cores with one row more go last in row-major order. The first row of every core is DRAM-bound and finishes
    # along a y gradient (grid row 0 last, grid row 9 first), so the extra rows start earlier. Same assignment in
    # every call (core-local layout).
    counts = counts[::-1]
    work, start = [], 0
    for core, n in zip(cores, counts):
        work.append((core, n, start))
        start += n
    return all_cores, work


def add_rms_norm(
    a, b, gamma, *, eps: float, norm_dtype=ttnn.bfloat16, memory_config=None, y_inplace=False, y_memory_config=None,
    a_local=False, y_local=False, logical_shape=None, gamma_rows=None,
):
    """(a + b, rms_norm(a + b) * gamma). n goes to memory_config (default a's); y into a's own buffer when
    y_inplace (safe: each core reads a whole tile row of a before the writer writes that row, and rows are
    core-disjoint; returns a as y), else to y_memory_config (default a's).
    Core-local residual (see local_tensor): a_local = a is in that layout (logical_shape = its real shape;
    b / n have it); y_local = y goes into that layout (in place when a_local and y_inplace, else a new local tensor)."""
    return _run(a, b, gamma, eps, norm_dtype, memory_config, y_inplace, y_memory_config, a_local, y_local,
                logical_shape, gamma_rows)


# HiFi2 (HiFi4 under the precise policy) and 32-tile output CBs (the output CB depth lets compute run ahead of the writer)
FIDELITY = pick(ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4)
READ_BLK = 8  # tiles per read chunk when fused
WRITE_BLK = 4  # tiles per writer flush
OUT_DEPTH = 32  # output CB tiles


# Core-local residual layout. The L1-interleaved residual puts the pages of one tile row on 32 cores chosen
# by the allocator's shuffled bank order, so every add+norm row read and in-place write crosses the NOC mesh: at 1-3
# rows per core (B=8 / 16 at 512 tokens) the op was NOC-bound. In the local layout a core's rows (the _split_rows assignment, identical in
# every call with the same row count and grid) live in its OWN L1 slice of an L1-interleaved buffer: tile (local row
# i, col j) at buffer_address + (i * Wt + j) * page (L1 bank offsets are 0, every bank holds the same address range).
# Only add_rms_norm(a_local / y_local) may touch such a tensor (tt/decoder_layer.py keeps it inside the fused
# add+norm chain); its ttnn shape is [1, 1, 32 * NB * rmax, W].
_NB = {}


def l1_num_banks(device) -> int:
    key = id(device)
    if key not in _NB:
        f = getattr(ttnn, "get_memory_view", None) or getattr(ttnn.device, "get_memory_view", None) or getattr(
            ttnn.device, "GetMemoryView")
        _NB[key] = int(f(device, ttnn.BufferType.L1).num_banks)
    return _NB[key]


def local_rows_max(device, num_rows: int) -> int:
    return max(cnt for _, cnt, _ in _split_rows(device, num_rows)[1])


def local_tensor_bytes_per_core(device, shape, dtype) -> int:
    rows = math.prod(shape[:-1]) // TILE
    return local_rows_max(device, rows) * (shape[-1] // TILE) * _TILE_BYTES[dtype]


def local_tensor(device, shape, dtype):
    """An L1 tensor big enough for the core-local layout of a [.., M, W] TILE tensor (M = prod(shape[:-1]))."""
    rows = math.prod(shape[:-1]) // TILE
    nb = l1_num_banks(device)
    g = device.compute_with_storage_grid_size()
    if g.x * g.y > nb:
        raise RuntimeError(f"core-local residual: {g.x * g.y} cores > {nb} L1 banks")
    r = TILE * nb * local_rows_max(device, rows)
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, r, shape[-1]]), dtype, ttnn.TILE_LAYOUT, device,
                                          ttnn.L1_MEMORY_CONFIG)


def _run(a, b, gamma, eps, norm_dtype, memory_config, y_inplace, y_memory_config, a_local=False, y_local=False,
         logical_shape=None, gamma_rows=None):
    fuse_add = b is not None
    if a_local or y_local:
        if not fuse_add or a.layout != ttnn.TILE_LAYOUT:
            raise ValueError("core-local residual: only the fused add path")
        if a_local and y_local and not y_inplace:
            raise ValueError("core-local residual: a local y must be in place when a is local")
        shp = tuple(logical_shape) if logical_shape is not None else tuple(b.padded_shape)
        if a_local and tuple(b.padded_shape) != shp:
            raise ValueError(f"core-local residual: b {tuple(b.padded_shape)} != logical {shp}")
    ref = b if (a_local or y_local) else a  # the logical-layout operand (shape, row count)
    width = tuple(a.padded_shape)[-1]
    if a.layout != ttnn.TILE_LAYOUT or a.shape[-1] != width:
        raise ValueError("add_rms_norm needs a TILE tensor with a tile-aligned width")
    if fuse_add and ((not a_local and tuple(b.padded_shape) != tuple(a.padded_shape)) or b.layout != ttnn.TILE_LAYOUT
                     or tuple(b.padded_shape)[-1] != width):
        raise ValueError(f"add_rms_norm needs matching shapes, got {a.shape} and {b.shape}")
    wt = width // TILE
    num_rows = math.prod(ref.padded_shape) // (TILE * width)
    device = a.device()
    mem = memory_config or a.memory_config()
    if not fuse_add:
        y = None
    elif y_inplace:
        y = a
    elif y_local:
        y = local_tensor(device, tuple(ref.padded_shape), a.dtype)
    else:
        y = ttnn.allocate_tensor_on_device(a.shape, a.dtype, ttnn.TILE_LAYOUT, device, y_memory_config or mem)
    if a_local or y_local:
        # the local layout must hold this call's row assignment in every core's slice
        need = local_rows_max(device, num_rows) * wt * _TILE_BYTES[a.dtype]
        for t, on in ((a, a_local), (y, y_local)):
            if on and (t.memory_config().buffer_type != ttnn.BufferType.L1
                       or math.prod(t.padded_shape) * _TILE_BYTES[t.dtype] // (TILE * TILE) < need * l1_num_banks(device)):
                raise ValueError("core-local residual: buffer too small / not L1")
    n = ttnn.allocate_tensor_on_device(ref.shape, norm_dtype, ttnn.TILE_LAYOUT, device, mem)
    b_t = b if fuse_add else a
    y_t = y if fuse_add else n

    all_cores, work = _split_rows(device, num_rows)
    fpu_add = fuse_add and a.dtype != ttnn.float32 and b.dtype != ttnn.float32
    blk = 2 if fuse_add else 4  # fp32 DST half = 4 tiles; the fused add holds y and y^2 (or a and b) blocks
    while wt % blk:
        blk //= 2
    # read chunk: 8 tiles (a/b CBs 2 chunks when fused: ~520 KB of CBs per core in all, leaves room for an
    # L1 residual); without the add, a is the y row itself and holds 2 rows.
    rblk = READ_BLK if fuse_add else wt
    while wt % rblk:
        rblk //= 2
    wblk = max(blk, WRITE_BLK)  # tiles per writer flush
    while wt % wblk or wblk % blk:
        wblk //= 2
    # Deep CBs: whole-row reads (2 rows of a/b/y buffered: row r+1 streams in while row r is normalized),
    # outputs buffered one row deep so compute never waits on the writer within a row.
    od = OUT_DEPTH
    if od % wblk or od % blk:
        od = min(wt, max(4 * blk, 2 * wblk))
    cbs = [
        _cb(A_CB, 2 * wt if not fuse_add else 2 * rblk, a.dtype, all_cores),
        _cb(SCALER_CB, 1, ttnn.bfloat16, all_cores),
        _cb(GAMMA_CB, wt, gamma.dtype, all_cores),
        _cb(N_OUT_CB, od, norm_dtype, all_cores),
        _cb(SQ_CB, wt, ttnn.float32, all_cores),
        _cb(RSTD_CB, 1, ttnn.float32, all_cores),
    ]
    if fuse_add:
        cbs += [
            _cb(B_CB, 2 * rblk, b.dtype, all_cores),
            _cb(Y_OUT_CB, od, a.dtype, all_cores),
            _cb(Y_CB, 2 * wt, a.dtype, all_cores),
        ]
    use_rows = (gamma_rows is not None and gamma_rows.layout == ttnn.ROW_MAJOR_LAYOUT
                and gamma_rows.dtype == ttnn.float32 and tuple(gamma_rows.padded_shape)[-1] == width
                and gamma.dtype == ttnn.float32)
    g_t = gamma_rows if use_rows else gamma
    if use_rows:
        cbs.append(_cb(STAGE_CB, math.ceil(width * 4 / 4096), ttnn.float32, all_cores))
    n_copies = tuple(gamma_rows.padded_shape)[0] if use_rows else 1
    a_addr, b_addr, y_addr, n_addr, g_addr = (t.buffer_address() for t in (a, b_t, y_t, n, g_t))
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[wt, blk, int(fuse_add), rblk, *_accessor(a), *_accessor(b_t), *_accessor(g_t),
                           int(not use_rows and gamma.dtype == ttnn.float32
                               and tuple(gamma.padded_shape)[-2] == TILE),
                           int(a_local), 2 if use_rows else 0],
        runtime_args=[((c.x, c.y), [a_addr, b_addr, cnt, start, g_addr, i % n_copies])
                      for i, (c, cnt, start) in enumerate(work)],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[wt, blk, int(fuse_add), wblk, *_accessor(y_t), *_accessor(n), int(y_local),
                           int(use_rows), *_accessor(g_t)],
        runtime_args=[((c.x, c.y), [y_addr, n_addr, cnt, start, g_addr, i % n_copies])
                      for i, (c, cnt, start) in enumerate(work)],
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=FIDELITY, math_approx_mode=False, fp32_dest_acc_en=True
    )
    if fuse_add and not fpu_add:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i, t in ((A_CB, a), (B_CB, b)):
            if t.dtype == ttnn.float32:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[wt, blk, _f32_bits(1.0 / ref.shape[-1]), _f32_bits(eps), int(fuse_add), int(fpu_add)],
        runtime_args=[((c.x, c.y), [cnt]) for c, cnt, _ in work],
        config=cfg,
    )
    io = ([a, b, g_t, n] if y_inplace else [a, b, g_t, y, n]) if fuse_add else [a, g_t, n]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], cbs=cbs))
    return y, n
