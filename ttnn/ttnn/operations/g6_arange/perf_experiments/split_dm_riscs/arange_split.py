# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""split_dm_riscs — g6_arange host copy with a `variant` knob (bench only, not the op).

variant:
  base    : the op today — one BRISC kernel per core, contiguous unit range.
  contig  : same per-core range as base, split into two contiguous halves; BRISC (NoC1) gets the
            first ceil(n/2) units, NCRISC (NoC0) the rest.
  inter   : same per-core range, split by unit parity (BRISC even, NCRISC odd). TILE only.
  global  : the global unit list dealt to 2*cores workers (worker 2c = BRISC, 2c+1 = NCRISC on
            core c), cores_used = min(grid, ceil(units/2)); contiguous per worker.
"""
import os
from pathlib import Path

import ttnn

KDIR = Path(__file__).parent / "kernels"
UNIT_ELEMS = 32
ELEM_BYTES = 4
UNIT_STAGE_BYTES = UNIT_ELEMS * ELEM_BYTES
FACE_BYTES = 16 * 16 * ELEM_BYTES
MAX_BLOCK_UNITS = int(os.environ.get("G6_MAX_BLOCK", "256"))  # exploration knob (RM tail overlap)
STAGING_DEPTH = 2
CB_ID = 0


def _cdiv(a, b):
    return -(-a // b)


def _split64(x):
    b = x & 0xFFFFFFFFFFFFFFFF
    return b & 0xFFFFFFFF, b >> 32


def _per_core_ranges(grid, tensor_units):
    total = grid.x * grid.y
    used = min(total, tensor_units)
    if used >= total:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    else:
        crs = ttnn.num_cores_to_corerangeset(used, grid, True)
    _, all_cores, g1, g2, n1, n2 = ttnn.split_work_to_cores(crs, tensor_units, row_wise=True)
    out = []
    first = 0
    for group, per in ((g1, n1), (g2, n2)):
        if per == 0:
            continue
        for c in ttnn.corerange_to_cores(group, None, True):
            out.append((c, first, per))
            first += per
    assert first == tensor_units
    return all_cores, out


def _assign(variant, grid, tensor_units):
    """-> (all_cores, brisc{core:(first,n)}, ncrisc{core:(first,n)} or None, stride)"""
    if variant == "base":
        all_cores, rng = _per_core_ranges(grid, tensor_units)
        return all_cores, {c: (f, n) for c, f, n in rng}, None, 1
    if variant in ("contig", "inter"):
        all_cores, rng = _per_core_ranges(grid, tensor_units)
        b, r = {}, {}
        for c, f, n in rng:
            nb = _cdiv(n, 2)
            if variant == "contig":
                b[c] = (f, nb)
                r[c] = (f + nb, n - nb)
            else:
                b[c] = (f, nb)
                r[c] = (f + 1, n - nb)
        return all_cores, b, r, (1 if variant == "contig" else 2)
    if variant == "global":
        total = grid.x * grid.y
        used = min(total, _cdiv(tensor_units, 2))
        if used >= total:
            all_cores = ttnn.CoreRangeSet(
                [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
            )
        else:
            all_cores = ttnn.num_cores_to_corerangeset(used, grid, True)
        cores = ttnn.corerange_to_cores(all_cores, None, True)
        workers = 2 * len(cores)
        q, rem = divmod(tensor_units, workers)
        b, r = {}, {}
        first = 0
        for i, c in enumerate(cores):
            for risc, d in ((0, b), (1, r)):
                w = 2 * i + risc
                n = q + (1 if w < rem else 0)
                d[c] = (first, n)
                first += n
        assert first == tensor_units
        return all_cores, b, r, 1
    raise ValueError(variant)


def build(output_tensor, start, step, n, device, variant):
    tensor_units = _cdiv(n, UNIT_ELEMS)
    grid = device.compute_with_storage_grid_size()
    is_tile = output_tensor.layout == ttnn.TILE_LAYOUT
    if variant == "inter":
        assert is_tile, "inter split is TILE only"
    all_cores, b, r, stride = _assign(variant, grid, tensor_units)

    max_units = max(v[1] for v in b.values())
    if r:
        max_units = max(max_units, max(v[1] for v in r.values()))
    block_units = max(1, min(max_units, MAX_BLOCK_UNITS))
    depth = max(1, min(STAGING_DEPTH, _cdiv(max_units, block_units)))
    nriscs = 2 if r else 1

    cb = ttnn.CBDescriptor(
        total_size=nriscs * depth * block_units * UNIT_STAGE_BYTES,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_ID, data_format=output_tensor.dtype, page_size=UNIT_STAGE_BYTES)
        ],
    )
    start_lo, start_hi = _split64(start)
    step_lo, step_hi = _split64(step)
    common = [output_tensor.buffer_address(), start_lo, start_hi, step_lo, step_hi, n]
    acc = ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()

    def ct(slot_base):
        return [
            CB_ID,
            UNIT_ELEMS,
            block_units,
            depth,
            0 if is_tile else 1,
            0 if output_tensor.dtype == ttnn.float32 else 1,
            FACE_BYTES,
            ELEM_BYTES,
            slot_base,
            stride,
            *acc,
        ]

    def rtargs(d):
        rt = ttnn.RuntimeArgs()
        for c, (f, k) in d.items():
            rt[c.x][c.y] = [f, k]
        return rt

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "arange_dm.cpp"),
            core_ranges=all_cores,
            compile_time_args=ct(0),
            runtime_args=rtargs(b),
            common_runtime_args=common,
            config=ttnn.WriterConfigDescriptor(),
        )
    ]
    if r:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "arange_dm.cpp"),
                core_ranges=all_cores,
                compile_time_args=ct(depth),
                runtime_args=rtargs(r),
                common_runtime_args=common,
                config=ttnn.ReaderConfigDescriptor(),
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])


def arange(start, end, step, *, dtype, layout, device, variant):
    n = -((start - end) // step)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([n]), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)
    return ttnn.generic_op([out], build(out, start, step, n, device, variant))
