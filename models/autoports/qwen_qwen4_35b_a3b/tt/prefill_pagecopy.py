# SPDX-License-Identifier: Apache-2.0
"""Page copy / gather at runtime offsets (kernels/prefill_pagecopy.cpp).

ttnn.slice keys its program on the slice bounds, so a slice at the last token's tile row, at a state slot or at a
paged-cache block compiles one program per token count, slot or page. Here the offset (copy) or the page list
(gather) is runtime data: one program per (pages, dtype, mode)."""

from __future__ import annotations

import torch

import ttnn
from models.demos.deepseek_v3_b1.unified_kernel_descriptor import PerCoreRuntimeArgsDescriptor, UnifiedKernelDescriptor

KSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_pagecopy.cpp"
GX = 11
NB = 4


def _split(n, parts):
    q, r = divmod(n, parts)
    out, a = [], 0
    for i in range(parts):
        b = a + q + (1 if i < r else 0)
        out.append((a, b))
        a = b
    return out


def _tile_bytes(dtype):
    return {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.uint32: 4096}[dtype]


def _ntiles(shape):
    n = 1
    for d in shape[:-2]:
        n *= d
    return n * (shape[-2] // 32) * (shape[-1] // 32)


class PrefillPageCopy:
    def __init__(self, mesh):
        self.mesh = mesh
        self._progs = {}
        self.rep = ttnn.ReplicateTensorToMesh(mesh)

    def _prog(self, n, dtype, g, nidx):
        key = (n, dtype, g, nidx)
        if key in self._progs:
            return self._progs[key]
        ncores = max(1, min(64, n // NB))
        cores = [ttnn.CoreCoord(i % GX, i // GX) for i in range(ncores)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        page = _tile_bytes(dtype)
        f = ttnn.CBFormatDescriptor(buffer_index=0, data_format=dtype, page_size=page)
        cbs = [ttnn.CBDescriptor(total_size=page * 2 * NB, core_ranges=crs, format_descriptors=[f])]
        ib = max(32, (nidx * 4 + 31) // 32 * 32)
        fi = ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=ib)
        cbs.append(ttnn.CBDescriptor(total_size=ib, core_ranges=crs, format_descriptors=[fi]))
        named = [("cb_x", 0), ("cb_i", 1), ("nb", NB), ("g", g), ("nidx", max(1, nidx))]
        rta = [(cores[i], [a, b]) for i, (a, b) in enumerate(_split(n, ncores))]
        ukd = UnifiedKernelDescriptor(
            kernel_source=KSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[0, 0],
            brisc_common_runtime_args=[0],
            trisc_common_runtime_args=[],
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rta, brisc_args=rta, trisc_args=rta
            ),
        )
        kr = ukd.get_kernel_descriptors()
        grp = kr.groups[0]
        self._progs[key] = (list(kr.kernels), cbs, grp.ncrisc_kernel_index, grp.brisc_kernel_index)
        return self._progs[key]

    def _go(self, src, arg, out_shape, g, nidx, keep):
        dtype = src.dtype
        kernels, cbs, ki_nc, ki_br = self._prog(_ntiles(out_shape), dtype, g, nidx)
        out = ttnn.empty(
            list(out_shape),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        kernels[ki_nc].common_runtime_args = [src.buffer_address(), int(arg)]
        kernels[ki_br].common_runtime_args = [out.buffer_address()]
        ttnn.generic_op([src] + keep + [out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
        return out

    def copy(self, src, p0, out_shape):
        """src TILE DRAM interleaved -> new TILE tensor of out_shape (same dtype) = src pages [p0, p0 + n)."""
        return self._go(src, p0, out_shape, 0, 0, [])

    def gather(self, src, block_ids, g, out_shape):
        """out page i = src page block_ids[i // g] * g + i % g (block_ids: host ints, len = pages(out) / g)."""
        nidx = len(block_ids)
        assert nidx * g == _ntiles(out_shape)
        idx = ttnn.from_torch(
            torch.as_tensor(block_ids, dtype=torch.int32).reshape(1, nidx),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=self.rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return self._go(src, idx.buffer_address(), out_shape, g, nidx, [idx])

    def gather_idx(self, src, idx, g, out_shape):
        """gather with the block ids already on the device (uint32 RM [1, nidx]; traced prefill)."""
        nidx = idx.shape[-1]
        assert nidx * g == _ntiles(out_shape)
        return self._go(src, idx.buffer_address(), out_shape, g, nidx, [idx])


DSRC = "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill_dyncopy.cpp"


class PrefillDynCopy:
    """Page copies at an offset read from the device (kernels/prefill_dyncopy.cpp), for traced prefill:
    copy_dyn: out = src pages [off, off + n); copy_to: dst pages [off, off + n) = src (in place).
    off = mult * word 0 of a uint32 RM [1, 16] tensor (offset_tensor builds one)."""

    def __init__(self, mesh):
        self.mesh = mesh
        self._progs = {}
        self.rep = ttnn.ReplicateTensorToMesh(mesh)

    def offset_tensor(self, v=0):
        return ttnn.from_torch(
            torch.full((1, 16), int(v), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=self.rep,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def _prog(self, n, dtype, dyn):
        key = (n, dtype, dyn)
        if key in self._progs:
            return self._progs[key]
        ncores = max(1, min(64, n // NB))
        cores = [ttnn.CoreCoord(i % GX, i // GX) for i in range(ncores)]
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        page = _tile_bytes(dtype)
        f = ttnn.CBFormatDescriptor(buffer_index=0, data_format=dtype, page_size=page)
        cbs = [ttnn.CBDescriptor(total_size=page * 2 * NB, core_ranges=crs, format_descriptors=[f])]
        fi = ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.uint32, page_size=64)
        cbs.append(ttnn.CBDescriptor(total_size=64, core_ranges=crs, format_descriptors=[fi]))
        named = [("cb_x", 0), ("cb_i", 1), ("nb", NB), ("dyn", dyn)]
        rta = [(cores[i], [a, b]) for i, (a, b) in enumerate(_split(n, ncores))]
        ukd = UnifiedKernelDescriptor(
            kernel_source=DSRC,
            core_ranges=crs,
            ncrisc_named_compile_time_args=named,
            brisc_named_compile_time_args=named,
            trisc_named_compile_time_args=named,
            ncrisc_common_runtime_args=[0, 0, 0],
            brisc_common_runtime_args=[0, 0, 0],
            trisc_common_runtime_args=[],
            per_core_runtime_args_descriptor=PerCoreRuntimeArgsDescriptor(
                ncrisc_args=rta, brisc_args=rta, trisc_args=rta
            ),
        )
        kr = ukd.get_kernel_descriptors()
        grp = kr.groups[0]
        self._progs[key] = (list(kr.kernels), cbs, grp.ncrisc_kernel_index, grp.brisc_kernel_index)
        return self._progs[key]

    def copy_dyn(self, src, off, mult, out_shape):
        """New TILE tensor of out_shape = src pages [mult * off[0], ... + n)."""
        kernels, cbs, ki_nc, ki_br = self._prog(_ntiles(out_shape), src.dtype, 1)
        out = ttnn.empty(
            list(out_shape),
            dtype=src.dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        kernels[ki_nc].common_runtime_args = [src.buffer_address(), off.buffer_address(), int(mult)]
        kernels[ki_br].common_runtime_args = [out.buffer_address(), 0, 0]
        ttnn.generic_op([src, off, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
        return out

    def copy_to(self, dst, src, off, mult):
        """dst pages [mult * off[0], ... + pages(src)) = src (in place; same dtype, TILE)."""
        assert dst.dtype == src.dtype
        kernels, cbs, ki_nc, ki_br = self._prog(_ntiles(list(src.shape)), src.dtype, 2)
        kernels[ki_nc].common_runtime_args = [src.buffer_address(), 0, 0]
        kernels[ki_br].common_runtime_args = [dst.buffer_address(), off.buffer_address(), int(mult)]
        ttnn.generic_op([src, off, dst], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[]))
        return dst
