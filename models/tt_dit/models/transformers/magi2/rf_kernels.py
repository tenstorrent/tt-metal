# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 refiner layer-chain kernels (stage 4, a45), each one `ttnn.generic_op` with the fp32 SFPU arithmetic of
the ttnn ops it replaces (kernels in `mhc_kernels/`):

- `add_sumsq`: the residual add h = x + d (x fp32, d bf16 widened exactly) and the next norm's row sums of squares
  of h (router_kernel.row_sumsq's order) in one pass: replaces typecast(d) + add + row_sumsq (h read back).
"""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan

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


def add_sumsq(x: ttnn.Tensor, d: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """x [1, 1, R, C] fp32, d [1, 1, R, C] bf16 -> (h = x + d fp32 [1, 1, R, C], ss = sum_c h^2 fp32 [1, 1, R, 1],
    column 0 of each tile)."""
    assert _ok(x, ttnn.float32) and _ok(d, ttnn.bfloat16), (x.dtype, d.dtype)
    assert list(x.padded_shape) == list(d.padded_shape) and x.shape[-1] == x.padded_shape[-1], (x.shape, d.shape)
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
    io = [x, d, h, ss]
    key = ("rf_addss", id(device), rt, wt, block) + tuple(t.memory_config().buffer_type for t in io)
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
                                  common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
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
    kernels[0].common_runtime_args = [x.buffer_address(), d.buffer_address()]
    kernels[1].common_runtime_args = [h.buffer_address(), ss.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    ttnn.generic_op(io, program)
    return h, ss
