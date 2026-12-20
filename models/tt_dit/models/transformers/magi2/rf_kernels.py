# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner kernels, each one `ttnn.generic_op` with fp32 SFPU arithmetic (kernels in `kernels/`):

- `add_sumsq`: the residual add h = x + d (x fp32, d bf16 widened exactly) and the next norm's row sums of squares
  of h (eltwise_kernel.row_sumsq's order) in one pass, instead of typecast + add + row_sumsq reading h back.
- `side_merge`: the merge of the window attention's per-device side-query partials.
- `sum_parts`: x [1, P, R, C] summed over its P parts in order (the order norm_apply sums the norms' row statistics
  gathered over TP in), instead of P slices and P - 1 adds.
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .eltwise_kernel import split_pages
from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines

F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
AS_X, AS_D, AS_ACC, AS_H, AS_SS = 0, 1, 2, 16, 17
_PROGRAMS: dict[tuple, tuple] = {}


def _cb(cores, index, tiles, dtype, page):
    return ttnn.CBDescriptor(
        total_size=tiles * page,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)],
    )


def _ok(t: ttnn.Tensor, dtype) -> bool:
    return t.dtype == dtype and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()


def add_sumsq(x: ttnn.Tensor, d: ttnn.Tensor | list[ttnn.Tensor]) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """x [1, 1, R, C] fp32, d [1, 1, R, C] bf16 (or its two row parts, `eltwise_kernel.split_pages`) -> (h = x + d fp32
    [1, 1, R, C], ss = sum_c h^2 fp32 [1, 1, R, 1], column 0 of each tile)."""
    ds, d_split = split_pages(d)
    d = ds[0]
    assert _ok(x, ttnn.float32) and _ok(d, ttnn.bfloat16), (x.dtype, d.dtype)
    dshape = list(d.padded_shape)
    dshape[-2] *= len(ds)
    assert list(x.padded_shape) == dshape and x.shape[-1] == x.padded_shape[-1], (x.shape, d.shape)
    c = x.padded_shape[-1]
    rows = 1
    for s in list(x.padded_shape)[:-1]:
        rows *= s
    wt, rt = c // TILE, rows // TILE
    block = next(b for b in (8, 4, 2, 1) if wt % b == 0)
    device = x.device()
    h = ttnn.allocate_tensor_on_device(x.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, x.memory_config())
    ss = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x.shape)[:-1] + [1]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                        x.memory_config())  # fmt: skip
    io = [x, *ds, h, ss]
    key = ("rf_addss", id(device), rt, wt, block, d_split) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        ncores = min(rt, grid.x * grid.y)
        wd = [("MHC_TOTAL", str(rt)), ("MHC_NCORES", str(ncores)), ("MHC_GRID_Y", str(grid.y))]
        cbs = [_cb(cores, AS_X, 2 * block, ttnn.float32, F32_TILE), _cb(cores, AS_D, 2 * block, ttnn.bfloat16, BF16_TILE),
               _cb(cores, AS_ACC, 2, ttnn.float32, F32_TILE), _cb(cores, AS_H, 2 * block, ttnn.float32, F32_TILE),
               _cb(cores, AS_SS, 2, ttnn.float32, F32_TILE)]  # fmt: skip
        reader_ct = [AS_X, AS_D, wt, block] + ttnn.TensorAccessorArgs(x).get_compile_time_args()
        reader_ct += ttnn.TensorAccessorArgs(d).get_compile_time_args()
        writer_ct = [AS_H, AS_SS, wt, block] + ttnn.TensorAccessorArgs(h).get_compile_time_args()
        writer_ct += ttnn.TensorAccessorArgs(ss).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[AS_X] = modes[AS_ACC] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_rf_addss.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * (1 + len(ds)), config=ttnn.ReaderConfigDescriptor(),
                                  defines=wd + ([("D_SPLIT", str(d_split))] if d_split else [])),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_rf_addss.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_rf_addss.cpp"), core_ranges=cores,
                                  compile_time_args=[AS_X, AS_D, AS_ACC, AS_H, AS_SS, wt, block],
                                  runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686345 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x.buffer_address()] + [t.buffer_address() for t in ds]
    kernels[1].common_runtime_args = [h.buffer_address(), ss.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return h, ss


SP_X, SP_OUT = 0, 16


def sum_parts(x: ttnn.Tensor) -> ttnn.Tensor:
    """x [1, P, R, C] fp32 -> ((x[:, 0] + x[:, 1]) + x[:, 2]) + ... [1, 1, R, C] fp32 (one tile column, C <= 32)."""
    assert _ok(x, ttnn.float32) and x.padded_shape[-1] == TILE and x.padded_shape[0] == 1, (x.dtype, x.padded_shape)
    p, r = x.padded_shape[1], x.padded_shape[2]
    rt = r // TILE
    device = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, x.shape[2], x.shape[3]]), ttnn.float32, ttnn.TILE_LAYOUT,
                                         device, x.memory_config())  # fmt: skip
    io = [x, out]
    key = ("rf_parts", id(device), p, rt) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(rt, grid)
        wd = _work_defines(rt, grid)
        cbs = [_cb(cores, SP_X, 2 * p, ttnn.float32, F32_TILE), _cb(cores, SP_OUT, 2, ttnn.float32, F32_TILE)]
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[SP_X] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        reader_ct = [SP_X, p, rt] + ttnn.TensorAccessorArgs(x).get_compile_time_args()
        writer_ct = [SP_OUT, 1, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_rf_parts.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0],
                                  config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0],
                                  config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_rf_parts.cpp"), core_ranges=cores,
                                  compile_time_args=[SP_X, SP_OUT, p], runtime_args=ttnn.RuntimeArgs(), config=cfg,
                                  defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686347 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return out


SM_O, SM_ST, SM_MX, SM_W, SM_RD, SM_WN, SM_WHI, SM_WLO, SM_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 16


def side_merge(g: ttnn.Tensor, heads: int, scale: float) -> ttnn.Tensor:
    """The gathered side partials g [1, SP * H, Ts, D + 64] bf16 (shard-major heads; per row the partial output, then
    the (max, sum) stats tiles with the values in column 0) -> [1, H, Ts, D] bf16 = sum_s O_s w_s / sum_s w_s,
    w_s = l_s exp(scale (m_s - max_s m_s)) over the partials with l_s > 0, in fp32 (compute_rf_side_merge.cpp)."""
    from .mhc_mix import f32_bits

    assert _ok(g, ttnn.bfloat16), (g.dtype, g.layout)
    sph, ts, w = g.padded_shape[1], g.padded_shape[2], g.padded_shape[3]
    sp, d = sph // heads, w - 2 * TILE
    assert sp * heads == sph and d % TILE == 0 and ts % TILE == 0, g.padded_shape
    dt, tt = d // TILE, ts // TILE
    device = g.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, heads, ts, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         g.memory_config())  # fmt: skip
    io = [g, out]
    total = heads * tt
    key = ("rf_side_merge", id(device), sp, heads, tt, dt, scale) + tuple(t.memory_config().buffer_type for t in io)
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(total, grid)
        ncores = min(total, grid.x * grid.y)
        wd = [("MHC_TOTAL", str(total)), ("MHC_NCORES", str(ncores)), ("MHC_GRID_Y", str(grid.y))]
        bf, f32 = (ttnn.bfloat16, BF16_TILE), (ttnn.float32, F32_TILE)
        cbs = [_cb(cores, SM_O, sp * dt, *bf), _cb(cores, SM_ST, 2 * sp, *bf), _cb(cores, SM_MX, 1, *f32),
               _cb(cores, SM_W, sp, *f32), _cb(cores, SM_RD, 1, *f32), _cb(cores, SM_WN, sp, *f32),
               _cb(cores, SM_WHI, sp, *bf), _cb(cores, SM_WLO, sp, *f32), _cb(cores, SM_OUT, dt, *bf)]  # fmt: skip
        reader_ct = [SM_O, SM_ST, sp, heads, tt, dt] + ttnn.TensorAccessorArgs(g).get_compile_time_args()
        writer_ct = [SM_OUT, dt, 1] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (SM_MX, SM_W, SM_RD, SM_WN):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
        bits = lambda v: f"{f32_bits(v)}u"  # noqa: E731
        cd = wd + [("BM1", bits(-1.0)), ("BBIG", bits(1.0e30)), ("BSCALE", bits(scale))]
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_rf_side_merge.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_rf_side_merge.cpp"), core_ranges=cores,
                                  compile_time_args=[SM_O, SM_ST, SM_MX, SM_W, SM_RD, SM_WN, SM_WHI, SM_WLO, SM_OUT,
                                                     sp, dt],
                                  runtime_args=ttnn.RuntimeArgs(), config=cfg, defines=cd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686346 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [g.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return out
