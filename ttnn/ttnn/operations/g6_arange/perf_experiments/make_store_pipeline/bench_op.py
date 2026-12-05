# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""make_store_pipeline bench: a copy of g6_arange's host path with the staging ring parameterized.

variant = (kernel, max_block_units, staging_depth, flush_mode)
  kernel "baseline" -> kernels/baseline_writer.cpp (the op's current writer, zones stripped)
  kernel "pipe"     -> kernels/writer_pipeline.cpp (extra CT arg flush_mode)
"""
from pathlib import Path

import ttnn

KDIR = Path(__file__).parent / "kernels"
UNIT_ELEMS = 32
ELEM_BYTES = 4
UNIT_STAGE_BYTES = UNIT_ELEMS * ELEM_BYTES
FACE_BYTES = 16 * 16 * ELEM_BYTES

VARIANTS = {
    "baseline": ("baseline", 256, 2, 0),
    # same kernel as candidate, op geometry, sanity that pipe kernel == baseline
    "pipe_b256_d2_all": ("pipe", 256, 2, 0),
}
for b in (1, 2, 4, 8, 16, 32, 64):
    for d in (2, 4, 8, 16):
        VARIANTS[f"pipe_b{b}_d{d}_ck"] = ("pipe", b, d, 1)
        VARIANTS[f"pipe_b{b}_d{d}_all"] = ("pipe", b, d, 0)
for b in (8, 16, 32, 64, 128):
    for d in (2, 4, 8):
        for g in (1, 4, 8, 16):
            VARIANTS[f"poll_b{b}_d{d}_g{g}"] = ("poll", b, d, g)


# recommended: TILE block ring 4 units x depth 8 (4 KB), RM poll 32 units x depth 8, min run 4 (32 KB)
VARIANTS["hybrid"] = ("hybrid", None, None, 4)
VARIANTS["hybrid_g8"] = ("hybrid", None, None, 8)
VARIANTS["hybrid_t16"] = ("hybrid16", None, None, 8)  # TILE ring 16 x 8 instead


def _ceil_div(a, b):
    return -(-a // b)


def _split64(x):
    x &= 0xFFFFFFFFFFFFFFFF
    return x & 0xFFFFFFFF, x >> 32


def run(start, end, step, dtype, layout, device, variant):
    kname, max_block, depth, flush_mode = VARIANTS[variant]
    if kname.startswith("hybrid"):
        if layout == ttnn.TILE_LAYOUT:
            max_block, depth = (16 if kname == "hybrid16" else 4), 8
        else:
            max_block, depth = 32, 8
    n = -((start - end) // step)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([n]), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)
    tensor_units = _ceil_div(n, UNIT_ELEMS)
    grid = device.compute_with_storage_grid_size()
    total = grid.x * grid.y
    if tensor_units >= total:
        work = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    else:
        work = ttnn.num_cores_to_corerangeset(tensor_units, grid, True)
    _, all_cores, g1, g2, u1, u2 = ttnn.split_work_to_cores(work, tensor_units, row_wise=True)
    maxu = max(u1, u2)
    block_units = min(maxu, max_block)
    depth_eff = min(depth, _ceil_div(maxu, block_units))
    is_tile = layout == ttnn.TILE_LAYOUT
    cb = ttnn.CBDescriptor(
        total_size=depth_eff * block_units * UNIT_STAGE_BYTES,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=dtype, page_size=UNIT_STAGE_BYTES)],
    )
    rt = ttnn.RuntimeArgs()
    first = 0
    for group, per in ((g1, u1), (g2, u2)):
        if per == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            rt[core.x][core.y] = [first, per]
            first += per
    assert first == tensor_units
    ct = [
        0,
        UNIT_ELEMS,
        block_units,
        depth_eff,
        0 if is_tile else 1,
        0 if dtype == ttnn.float32 else 1,
        FACE_BYTES,
        ELEM_BYTES,
    ]
    if kname.startswith("hybrid"):
        ct.append(flush_mode)
        src = KDIR / "writer_hybrid.cpp"
    elif kname == "poll":
        ct.append(flush_mode)
        src = KDIR / "writer_poll.cpp"
    elif kname == "pipe":
        ct.append(flush_mode)
        src = KDIR / "writer_pipeline.cpp"
    else:
        src = KDIR / "baseline_writer.cpp"
    ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    s_lo, s_hi = _split64(start)
    t_lo, t_hi = _split64(step)
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(src),
        core_ranges=all_cores,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[out.buffer_address(), s_lo, s_hi, t_lo, t_hi, n],
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.generic_op([out], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb]))
