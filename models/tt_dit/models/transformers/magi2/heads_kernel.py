# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The MoE layer's head split [1, 1, R, H * D] -> [1, H, R, D] and merge (the inverse) as one tile-permutation
generic_op (kernels mhc_kernels/*_heads.cpp) instead of reshape + permute (ReshapeCodegen + Transpose, ~70 us each at
the test size): with R and D whole tiles both are a reordering of whole tiles, copied as they are (bit-identical)."""

from __future__ import annotations

import os
import zlib

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines

CB = 0
BLOCK = 4
_PAGE = {ttnn.bfloat16: TILE * TILE * 2, ttnn.float32: TILE * TILE * 4}
_PROGRAMS: dict[tuple, tuple] = {}


def can_permute(x: ttnn.Tensor, head_dim: int) -> bool:
    return (x.layout == ttnn.TILE_LAYOUT and x.dtype in _PAGE and not x.memory_config().is_sharded()
            and x.shape[2] % TILE == 0 and head_dim % TILE == 0 and x.shape[-1] % TILE == 0
            and list(x.padded_shape) == list(x.shape) and x.shape[0] == 1)  # fmt: skip


def permute_heads(x: ttnn.Tensor, heads: int, to_heads: bool) -> ttnn.Tensor:
    """to_heads: [1, 1, R, heads * D] -> [1, heads, R, D]; else [1, heads, R, D] -> [1, 1, R, heads * D]."""
    if to_heads:
        _, one, r, hd = x.shape
        assert one == 1 and hd % heads == 0, x.shape
        d = hd // heads
        out_shape = [1, heads, r, d]
    else:
        _, h, r, d = x.shape
        assert h == heads, (x.shape, heads)
        out_shape = [1, 1, r, heads * d]
    assert can_permute(x, d), (x.shape, x.dtype, x.layout)
    assert list(x.padded_shape)[-2] == r, x.padded_shape
    rt, dt = r // TILE, d // TILE
    total = heads * rt * dt
    device = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), x.dtype, ttnn.TILE_LAYOUT, device, x.memory_config())
    key = ("heads", id(device), heads, rt, dt, bool(to_heads), x.dtype) + tuple(
        t.memory_config().buffer_type for t in (x, out))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(total, grid)
        wd = _work_defines(total, grid)
        page = _PAGE[x.dtype]
        cbs = [ttnn.CBDescriptor(total_size=2 * BLOCK * page, core_ranges=cores, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB, data_format=x.dtype, page_size=page)])]  # fmt: skip
        reader_ct = [CB, heads, rt, dt, int(bool(to_heads)), BLOCK] + ttnn.TensorAccessorArgs(x).get_compile_time_args()
        writer_ct = [CB, BLOCK] + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_heads.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.ReaderConfigDescriptor(), defines=wd),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_heads.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=wd),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686313 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [x.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op([x, out], program)
