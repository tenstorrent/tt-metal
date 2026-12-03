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
    work, start = [], 0
    for i, core in enumerate(ttnn.corerange_to_cores(all_cores, row_wise=True)):
        n = per_core_1 if i < n_group_1 else per_core_2
        work.append((core, n, start))
        start += n
    return all_cores, work


def add_rms_norm(
    a, b, gamma, *, eps: float, norm_dtype=ttnn.bfloat16, memory_config=None, y_inplace=False, y_memory_config=None
):
    """(a + b, rms_norm(a + b) * gamma). n goes to memory_config (default a's); y into a's own buffer when
    y_inplace (safe: each core reads a whole tile row of a before the writer writes that row, and rows are
    core-disjoint; returns a as y), else to y_memory_config (default a's)."""
    return _run(a, b, gamma, eps, norm_dtype, memory_config, y_inplace, y_memory_config)


# HiFi2 (HiFi4 under the precise policy) and 32-tile output CBs (the output CB depth lets compute run ahead of the writer)
FIDELITY = pick(ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4)
READ_BLK = 8  # tiles per read chunk when fused
WRITE_BLK = 4  # tiles per writer flush
OUT_DEPTH = 32  # output CB tiles


def _run(a, b, gamma, eps, norm_dtype, memory_config, y_inplace, y_memory_config):
    fuse_add = b is not None
    width = tuple(a.padded_shape)[-1]
    if a.layout != ttnn.TILE_LAYOUT or a.shape[-1] != width:
        raise ValueError("add_rms_norm needs a TILE tensor with a tile-aligned width")
    if fuse_add and (tuple(b.padded_shape) != tuple(a.padded_shape) or b.layout != ttnn.TILE_LAYOUT):
        raise ValueError(f"add_rms_norm needs matching shapes, got {a.shape} and {b.shape}")
    wt = width // TILE
    num_rows = math.prod(a.padded_shape) // (TILE * width)
    device = a.device()
    mem = memory_config or a.memory_config()
    if not fuse_add:
        y = None
    elif y_inplace:
        y = a
    else:
        y = ttnn.allocate_tensor_on_device(a.shape, a.dtype, ttnn.TILE_LAYOUT, device, y_memory_config or mem)
    n = ttnn.allocate_tensor_on_device(a.shape, norm_dtype, ttnn.TILE_LAYOUT, device, mem)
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
    a_addr, b_addr, y_addr, n_addr, g_addr = (t.buffer_address() for t in (a, b_t, y_t, n, gamma))
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[wt, blk, int(fuse_add), rblk, *_accessor(a), *_accessor(b_t), *_accessor(gamma),
                           int(gamma.dtype == ttnn.float32 and tuple(gamma.padded_shape)[-2] == TILE)],
        runtime_args=[((c.x, c.y), [a_addr, b_addr, cnt, start, g_addr]) for c, cnt, start in work],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=all_cores,
        compile_time_args=[wt, blk, int(fuse_add), wblk, *_accessor(y_t), *_accessor(n)],
        runtime_args=[((c.x, c.y), [y_addr, n_addr, cnt, start]) for c, cnt, start in work],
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
        compile_time_args=[wt, blk, _f32_bits(1.0 / a.shape[-1]), _f32_bits(eps), int(fuse_add), int(fpu_add)],
        runtime_args=[((c.x, c.y), [cnt]) for c, cnt, _ in work],
        config=cfg,
    )
    io = ([a, b, gamma, n] if y_inplace else [a, b, gamma, y, n]) if fuse_add else [a, gamma, n]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=[reader, writer, compute], cbs=cbs))
    return y, n
