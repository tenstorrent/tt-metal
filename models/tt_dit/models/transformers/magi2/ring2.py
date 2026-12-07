# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Routing index, combine and expert balancing of the preview DiT's MoE ("ring2"), as generic_ops.

Every SP device holds the expert weights of its own group (global experts 32 s ...) and of the previous device's
group (s - 1 mod SP): local slot j < 32 of a head is own expert j, j >= 32 the previous group's expert j - 32. Per
call, a ring flow over the groups' routed pairs (mhc_kernels/r2_common.hpp) says how many pairs of each group should
run on the next device; the group's largest experts that fit that share move there whole (each expert's weights are
still read by one device only). The same experts compute the same rows; only which device computes a pair changes
(and so the bf16 order of the reduce-scatter's sums).

The routing goes around as a compact table: per row and head the top-k expert ids and their bf16 routing weights
([1, hl, n, 2k] bf16 TILE, ids in columns 0 .. k - 1), all-gathered over SP so that every device sees every row's
routing and the owner and the helper compute the same cuts. Kernels (mhc_kernels/reader_r2_*.cpp):
  routing_index: scan (per head and token chunk: counts per local slot and per group, tile prefixes, token lists of
    the 64 local slots), gather (the plan, then per local expert its token list -> x_row_index at the expert's output
    rows, the per-expert counts and output offsets, and the info table the combine reads);
  combine: per 32-token tile W @ Y from the compact routing (compute_combine_dense.cpp).
"""

from __future__ import annotations

import os
import zlib
from typing import NamedTuple

import torch

import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines

SLOTS = 64  # local slots per head: 32 own experts, 32 of the previous SP device's group
ROW_WORDS = 128
REGION_ALIGN = 16  # expert output regions start at multiples of 16 rows (64-byte aligned x_row_index writes)
F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2
_PROGRAMS: dict = {}


class RoutingIndex(NamedTuple):
    """routing_index's outputs. x_row_index [1, y_rows]: output row -> x row; counts / offsets [1, hl * 64]: per local
    expert its rows on this device and its first output row (uint32 row-major, the expert op's inputs); info, cnt,
    ltab and chunks: the tables the combine reads."""

    x_row_index: ttnn.Tensor
    counts: ttnn.Tensor
    offsets: ttnn.Tensor
    info: ttnn.Tensor
    cnt: ttnn.Tensor
    ltab: ttnn.Tensor
    chunks: int

    def deallocate(self) -> None:
        for t in (self.x_row_index, self.counts, self.offsets, self.info, self.cnt, self.ltab):
            ttnn.deallocate(t)


def info_words(hl: int) -> int:
    """info: counts [G2], skips [G2], output offsets [G2], then cut_own, cut_prev, total rows, own group, prev group."""
    return (3 * hl * SLOTS + 8 + 15) // 16 * 16


def y_rows(hl: int, n: int, top_k: int) -> int:
    """Rows of the expert output: at most every (head, row) pair of the device's two groups (top_k per row and head),
    plus each expert region's alignment padding."""
    return hl * n * top_k + hl * SLOTS * REGION_ALIGN


def _u32(device, shape) -> ttnn.Tensor:
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device,
                                          ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip


def _geometry(device, hl: int, n: int):
    """(grid, cores, token tiles per head T, chunks per head P, list words LMAX, most tiles per chunk)."""
    grid = device.compute_with_storage_grid_size()
    ncores = grid.x * grid.y
    t = n // TILE
    p = max(1, min(t, ncores // hl))
    ntmax = t // p + (1 if t % p else 0)
    return grid, ncores, t, p, ntmax * TILE, ntmax


def _cb(cores, index, nbytes, dtype=ttnn.uint32, page=None):
    nbytes = (nbytes + 63) // 64 * 64
    return ttnn.CBDescriptor(total_size=nbytes, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page or nbytes)])  # fmt: skip


def _defines(hl, n, t, p, lmax, ntmax, grid, top_k, sp):
    return [("IX_HL", str(hl)), ("IX_N", str(n)), ("IX_T", str(t)), ("IX_P", str(p)), ("IX_LMAX", str(lmax)),
            ("IX_NTMAX", str(ntmax)), ("IX_GRID_Y", str(grid.y)), ("R2_K", str(top_k)), ("R2_SP", str(sp)),
            ("EX_FENCE", "1")]  # fmt: skip


def _acc(x: ttnn.Tensor) -> list[int]:
    return ttnn.TensorAccessorArgs(x).get_compile_time_args()


def _layouts(tensors) -> str:
    return repr([str(x.memory_config()) for x in tensors])


def device_info(layout_) -> ttnn.Tensor:
    """Per device [1, 32] uint32: word 0 = the device's index along SP."""
    dev, sp, sa = layout_.mesh_device, layout_.sp, layout_.sp_axis
    t = torch.zeros(sp, 32, dtype=torch.int32)
    t[:, 0] = torch.arange(sp)
    dims = [None, None]
    dims[sa] = 0
    return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=tuple(dev.shape), dims=dims))  # fmt: skip


def routing_index(r2_all: ttnn.Tensor, dev_info: ttnn.Tensor, top_k: int, sp: int) -> RoutingIndex:
    """r2_all [1, hl, n, 2 top_k] bf16 TILE (ids | weights of every row of the ring) -> the routing index of the
    experts that run on this device (balanced over the ring)."""
    device = r2_all.device()
    hl, n = r2_all.shape[1], r2_all.shape[2]
    assert r2_all.shape[-1] == 2 * top_k and 2 * top_k <= 16 and n % TILE == 0 and sp == 8, (r2_all.shape, sp)
    grid, ncores, t, p, lmax, ntmax = _geometry(device, hl, n)
    g2, words, rows = hl * SLOTS, info_words(hl), y_rows(hl, n, top_k)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    cnt = _u32(device, [hl * p, ROW_WORDS])
    ltab = _u32(device, [hl * t, ROW_WORDS])
    lists = _u32(device, [hl * p * SLOTS, lmax // 2])  # uint16 token offsets, LMAX per page
    xri = _u32(device, [1, rows])
    info = _u32(device, [1, words])
    counts = _u32(device, [1, g2])
    offsets = _u32(device, [1, g2])
    defines = _defines(hl, n, t, p, lmax, ntmax, grid, top_k, sp) + [
        ("R2_UNIT_CORES", str(ncores - 1)), ("R2_XRI_WORDS", str(rows)), ("R2_ALIGN", str(REGION_ALIGN))]  # fmt: skip
    key = ("r2idx", id(device), hl, n, t, p, lmax, grid.x, grid.y, top_k, sp, _layouts((r2_all, dev_info)))
    hit = _PROGRAMS.get(key)
    if hit is None:
        scan = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "reader_r2_scan.cpp"), core_ranges=cores,
            compile_time_args=[0, 1, 2] + _acc(r2_all) + _acc(cnt) + _acc(ltab) + _acc(lists) + _acc(dev_info),
            runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(),
            defines=defines)  # fmt: skip
        scan_cbs = [_cb(cores, 0, 2 * BF16_TILE), _cb(cores, 1, SLOTS * lmax * 2),
                    _cb(cores, 2, (1 + ntmax) * ROW_WORDS * 4 + 128)]  # fmt: skip
        gather = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "reader_r2_gather.cpp"), core_ranges=cores,
            compile_time_args=[0, 1, 2] + _acc(cnt) + _acc(lists) + _acc(xri) + _acc(info) + _acc(dev_info)
            + _acc(counts) + _acc(offsets),
            runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0] * 7, config=ttnn.ReaderConfigDescriptor(),
            defines=defines)  # fmt: skip
        gather_cbs = [_cb(cores, 0, hl * p * ROW_WORDS * 4 + 128), _cb(cores, 1, p * lmax * 2),
                      _cb(cores, 2, max(n, words) * 4 + 64)]  # fmt: skip
        base = zlib.crc32(repr(key[:1] + key[2:]).encode())
        hit = _PROGRAMS[key] = (scan, scan_cbs, base | (0x6D686331 << 32), gather, gather_cbs,
                                base | (0x6D686332 << 32))  # fmt: skip
    scan, scan_cbs, scan_hash, gather, gather_cbs, gather_hash = hit
    scan.common_runtime_args = [r2_all.buffer_address(), cnt.buffer_address(), ltab.buffer_address(),
                                lists.buffer_address(), dev_info.buffer_address()]  # fmt: skip
    program = ttnn.ProgramDescriptor(kernels=[scan], semaphores=[], cbs=scan_cbs)
    program.custom_program_hash = scan_hash
    ttnn.generic_op([r2_all, dev_info, cnt, ltab, lists], program)
    gather.common_runtime_args = [cnt.buffer_address(), lists.buffer_address(), xri.buffer_address(),
                                  info.buffer_address(), dev_info.buffer_address(), counts.buffer_address(),
                                  offsets.buffer_address()]  # fmt: skip
    program = ttnn.ProgramDescriptor(kernels=[gather], semaphores=[], cbs=gather_cbs)
    program.custom_program_hash = gather_hash
    ttnn.generic_op([cnt, lists, dev_info, xri, info, counts, offsets], program)
    ttnn.deallocate(lists)
    return RoutingIndex(xri, counts, offsets, info, cnt, ltab, p)


CC_XRM, CC_W, CC_META, CC_SCR, CC_X, CC_OUT = 0, 1, 2, 3, 4, 16


def combine(y: ttnn.Tensor, r2_all: ttnn.Tensor, index: RoutingIndex, top_k: int, sp: int) -> ttnn.Tensor:
    """Per (head, token) the sum over the pairs this device computed of routing weight * expert output row: y
    [y_rows, d] bf16 row-major (the expert op's output) -> [1, 1, hl * n, d] bf16 TILE (fp32 W @ Y, HiFi4)."""
    d = y.shape[-1]
    hl, n = r2_all.shape[1], r2_all.shape[2]
    device = y.device()
    grid, ncores, t, p, lmax, ntmax = _geometry(device, hl, n)
    assert p == index.chunks
    t_rows = hl * n
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, t_rows, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [y, r2_all, index.cnt, index.ltab, index.info, out]
    key = ("r2comb", id(device), y.shape[0], d, hl, n, p, top_k, sp, _layouts(io))
    hit = _PROGRAMS.get(key)
    if hit is None:
        total, dt = t_rows // TILE, d // TILE
        _, cores = _plan(total, grid)
        defines = _work_defines(total, grid) + _defines(hl, n, t, p, lmax, ntmax, grid, top_k, sp) + [
            ("EX_SLOTS", str(top_k))]  # fmt: skip

        def cb(index_, pages, dtype, page):
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index_, data_format=dtype, page_size=page)])  # fmt: skip

        scr = 2 * (BF16_TILE + ROW_WORDS * 4) + max(d * 2, F32_TILE) + 3 * 32 * top_k * 4 + p * ROW_WORDS * 4
        scr += info_words(hl) * 4 + 128
        cbs = [
            cb(CC_XRM, 2 * top_k * dt, ttnn.bfloat16, BF16_TILE),
            cb(CC_W, 2 * top_k, ttnn.float32, F32_TILE),
            cb(CC_META, 2, ttnn.uint32, 64),
            cb(CC_SCR, 1, ttnn.uint32, (scr + 63) // 64 * 64),
            cb(CC_X, top_k * dt, ttnn.bfloat16, BF16_TILE),
            cb(CC_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        ]
        reader_ct = [CC_XRM, CC_W, CC_META, CC_SCR, dt, y.shape[0]] + _acc(y) + _acc(r2_all) + _acc(index.cnt)
        reader_ct += _acc(index.ltab) + _acc(index.info)
        writer_ct = [CC_OUT, dt, 1] + _acc(out)
        compute_ct = [CC_XRM, CC_W, CC_META, CC_X, CC_OUT, dt]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_r2_combine.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_combine_dense.cpp"),
                                  core_ranges=cores, compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(),
                                  config=compute_cfg, defines=defines),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686333 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [y.buffer_address(), r2_all.buffer_address(), index.cnt.buffer_address(),
                                      index.ltab.buffer_address(), index.info.buffer_address()]  # fmt: skip
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def prev_group_weights(layout_, w: ttnn.Tensor, hl: int, ec: int, d: int) -> ttnn.Tensor:
    """w [hl, ec * d, I] row-major per device (this device's group) -> the previous SP device's [hl, ec * d, I]: an
    all-gather over SP, then each device's rows picked by an embedding with per-device row ids (exact copies)."""
    from .layers_magi2 import all_gather

    dev, sp, sa = layout_.mesh_device, layout_.sp, layout_.sp_axis
    inter = w.shape[-1]
    g = all_gather(layout_.ccl_manager, ttnn.reshape(w, [1, hl, ec * d, inter]), dim=2, mesh_axis=sa)
    table = ttnn.reshape(g, [hl * sp * ec * d, inter])
    ids = torch.zeros(sp, hl * ec * d, dtype=torch.int32)
    r = torch.arange(ec * d)
    for s in range(sp):
        q = (s + sp - 1) % sp
        for h in range(hl):
            ids[s, h * ec * d : (h + 1) * ec * d] = h * sp * ec * d + q * ec * d + r
    dims = [None, None]
    dims[sa] = 0
    idx = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG,
                          mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=tuple(dev.shape), dims=dims))  # fmt: skip
    out = ttnn.embedding(idx, table, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
    ttnn.deallocate(g)
    ttnn.deallocate(idx)
    return ttnn.reshape(out, [hl, ec * d, inter])
