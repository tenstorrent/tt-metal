# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""select_fast bench: the op's generic slab_select program with a choice of select loop, reader /
writer select split, balanced ROW_MAJOR unit size, and (optionally) a core-local resident slab.

Host plan = the op's own compute_generic_plan (imported, unmodified); only the kernels (copies in
./kernels) and the RM chunk cap differ. Never touches the op's files.
"""

from __future__ import annotations

from pathlib import Path

import importlib

torch = importlib.import_module("torch")  # bench artifact, never imported by the ttnn package
import ttnn

from ttnn.operations.gen_gather import gen_gather_program_descriptor as pdm
from ttnn.operations.gen_gather.gen_gather import _rm_pages, _canonical_dim

KDIR = Path(__file__).parent / "kernels"
CB_SYNC = 5
SYNC_PAGE = 16


def grid_key(device):
    g = device.compute_with_storage_grid_size()
    return (int(g.x), int(g.y))


def balanced_chunk(rows, K, grid, cap=4096, quantum=32, unit_cost_elems=64):
    """RM chunk minimizing the busiest core's elements (+ a per-unit overhead), ties -> larger."""
    ncores = grid[0] * grid[1]
    best = None
    for ch in range(quantum, min(cap, -(-K // quantum) * quantum) + 1, quantum):
        units = rows * -(-K // ch)
        per_core = -(-units // ncores)
        cost = per_core * (min(ch, K) + unit_cost_elems)
        if best is None or cost <= best[0]:
            best = (cost, ch)
    return best[1]


def policy_chunk(rows, K, grid, units_per_core=4, quantum=32, cap=1024):
    """RM chunk giving every core ~units_per_core units (so each unit's select overlaps the next
    unit's index read and the busiest core is within one small unit of the mean)."""
    ncores = grid[0] * grid[1]
    target = -(-rows * K // (ncores * units_per_core))
    ch = -(-target // quantum) * quantum
    return max(quantum, min(cap, ch, -(-K // quantum) * quantum))


def make_plan(x, dim, index, out, chunk=None):
    """The op's generic plan (slab_select forced) with an optional RM chunk cap."""
    xs, ixs = tuple(int(v) for v in x.shape), tuple(int(v) for v in index.shape)
    d = _canonical_dim(dim, len(xs))
    pad = max(0, 2 - len(xs))
    xs, ixs = (1,) * pad + xs, (1,) * pad + ixs
    tiled = x.layout == ttnn.TILE_LAYOUT
    window = int(ttnn.get_dram_alignment())
    old = pdm.RM_CHUNK_ELEMS
    if chunk is not None:
        pdm.RM_CHUNK_ELEMS = int(chunk)
    try:
        return pdm.compute_generic_plan(
            xs,
            ixs,
            min(d + pad, len(xs) - 1),
            tiled,
            int(x.element_size()),
            int(index.element_size()),
            window,
            grid_key(x.device()),
            _rm_pages(x),
            _rm_pages(index),
            _rm_pages(out),
            force_regime=pdm.REGIME_SLAB_SELECT,
        )
    finally:
        pdm.RM_CHUNK_ELEMS = old


def make_resident(x_torch, ttdtype, device):
    """L1 HEIGHT_SHARDED replica of x (rank -> [R, W]) on every core: one full copy per core."""
    g = device.compute_with_storage_grid_size()
    ncores = g.x * g.y
    W = x_torch.shape[-1]
    R = x_torch.numel() // W
    rep = x_torch.reshape(R, W).repeat(ncores, 1)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
    spec = ttnn.ShardSpec(grid, (R, W), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    t = ttnn.from_torch(rep, dtype=ttdtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    return t


def build(plan, x, index, out, variant=0, reader_share_64=0, resident=None):
    assert plan.regime == pdm.REGIME_SLAB_SELECT
    _, all_cores, assignment, _ = pdm._split(plan.grid, plan.total_units)
    ue = plan.unit_elems
    split = reader_share_64 > 0
    idx_page, _, stage_page = pdm._generic_pages(ue, plan.idx_bytes, plan.elem_bytes, plan.window_bytes, True)
    cbs = [
        pdm._cb(pdm.CB_G_INDEX, idx_page, plan.depth, index.dtype, all_cores),
        pdm._cb(pdm.CB_G_STAGE, stage_page, 2 if split else 1, x.dtype, all_cores),
    ]
    if resident is None:
        cbs.append(pdm._cb(pdm.CB_G_SLAB, plan.slab_bytes, plan.slab_depth, x.dtype, all_cores))
    if split:
        cbs.append(pdm._cb(CB_SYNC, SYNC_PAGE, 2, x.dtype, all_cores))
    ct = [
        int(plan.tiled),
        plan.dim_case,
        plan.elem_bytes,
        plan.idx_bytes,
        plan.window_bytes,
        ue,
        pdm.CB_G_INDEX,
        pdm.CB_G_WIN,
        pdm.CB_G_STAGE,
        int(plan.x_rm_split),
        int(plan.io_rm_split),
        1,
        pdm.CB_G_SLAB,
    ]
    reader_ct = list(ct)
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer_ct = list(ct)
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    common = [x.buffer_address(), index.buffer_address(), out.buffer_address()] + list(plan.geometry)
    res_base = resident.buffer_address() if resident is not None else 0
    res_stride = int(resident.buffer_aligned_page_size()) if resident is not None else 0
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    for cx, cy, start, count in assignment:
        reader_rt[cx][cy] = [start, count, res_base, res_stride]
        writer_rt[cx][cy] = [start, count, res_base, res_stride]
    defines = [("SELECT_VARIANT", str(variant)), ("READER_SHARE_64", str(reader_share_64)), ("CB_SYNC", str(CB_SYNC))]
    if resident is not None:
        defines.append(("SLAB_RESIDENT", "1"))
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "sf_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        defines=defines,
        runtime_args=reader_rt,
        common_runtime_args=common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "sf_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        defines=defines,
        runtime_args=writer_rt,
        common_runtime_args=list(common),
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)


def run(x, dim, index, variant=0, reader_share_64=0, chunk=None, resident=None, plan=None):
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(index.shape)), x.dtype, x.layout, x.device(), index.memory_config()
    )
    if plan is None:
        plan = make_plan(x, dim, index, out, chunk)
    pd = build(plan, x, index, out, variant, reader_share_64, resident)
    tensors = [x, index] + ([resident] if resident is not None else []) + [out]
    return ttnn.generic_op(tensors, pd), plan
