# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""dev_unit_balance: g6_ones descriptor with a unit-granular split (experiment copy).

Work = T = num_pages * units_per_page write units. num_cores = min(grid, T); core k (row-wise
logical index, derived in-kernel) takes units [k*T/N, (k+1)*T/N) (ORDER=0) or k, k+N, ... (ORDER=1).
Per-core runtime args: [dst_addr] only (no per-core table).

Env knobs (experiment only):
  DUB_ORDER        0 contiguous (default) | 1 strided | 2 noc-parity (writer w -> pages of parity w^FLIP)
  DUB_PARITY_FLIP  1 (default: NCRISC/NoC0 -> odd pages, BRISC/NoC1 -> even) | 0
  DUB_CHUNK        write unit bytes (default 512) or "page" (whole page slot)
  DUB_CHUNK_GATE   use DUB_CHUNK only when ceil(num_pages / grid) <= this (default 4, the op's gate)
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

WRITER_SOURCE = str(Path(__file__).parent / "dub_writer.cpp")
CB_ONES_SOURCE = 0
NUM_WRITERS = 2
ONE_WORD = {
    ttnn.bfloat16: 0x3F803F80,
    ttnn.float32: 0x3F800000,
    ttnn.uint32: 0x00000001,
}


def _div_up(a, b):
    return (a + b - 1) // b


def _knobs():
    chunk = os.environ.get("DUB_CHUNK", "512")
    return (
        int(os.environ.get("DUB_ORDER", "0")),
        None if chunk == "page" else int(chunk),
        int(os.environ.get("DUB_CHUNK_GATE", "4")),
        int(os.environ.get("DUB_PARITY_FLIP", "1")),
    )


_CACHE = {}


def _build(device, out, grid_size, num_pages, page_size_bytes, order, chunk, gate, parity_flip):
    align = ttnn.get_dram_alignment()
    source_bytes = _div_up(out.buffer_aligned_page_size(), align) * align
    grid_cores = grid_size.x * grid_size.y
    use_chunk = chunk is not None and _div_up(num_pages, min(grid_cores, num_pages)) <= gate
    unit_bytes = _div_up(chunk, align) * align if use_chunk else source_bytes
    unit_bytes = max(align, min(unit_bytes, source_bytes))
    units_per_page = _div_up(page_size_bytes, unit_bytes)
    total_units = num_pages * units_per_page
    num_cores = min(grid_cores, total_units)
    all_cores = ttnn.num_cores_to_corerangeset(num_cores, grid_size, True)

    cb = ttnn.CBDescriptor(
        total_size=NUM_WRITERS * unit_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_ONES_SOURCE, data_format=out.dtype, page_size=unit_bytes)
        ],
    )

    def ct(writer_id):
        args = [
            CB_ONES_SOURCE,
            ONE_WORD[out.dtype],
            page_size_bytes,
            source_bytes,
            unit_bytes,
            unit_bytes,
            num_pages,
            writer_id,
            NUM_WRITERS,
            num_cores,
            grid_size.x,
            order,
            parity_flip,
        ]
        args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        return args

    dst_addr = out.buffer_address()
    rt = ttnn.RuntimeArgs()
    cores = []
    for core in ttnn.corerange_to_cores(all_cores, None, True):
        rt[core.x][core.y] = [dst_addr]
        cores.append((core.x, core.y))
    configs = [ttnn.WriterConfigDescriptor(), ttnn.ReaderConfigDescriptor()][:NUM_WRITERS]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=WRITER_SOURCE,
            core_ranges=all_cores,
            compile_time_args=ct(w),
            runtime_args=rt,
            config=cfg,
        )
        for w, cfg in enumerate(configs)
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb]), cores


def get_program_descriptor(device, out):
    grid_size = device.compute_with_storage_grid_size()
    num_pages = out.buffer_num_pages()
    page_size_bytes = out.buffer_page_size()
    order, chunk, gate, parity_flip = _knobs()
    key = (
        id(device),
        grid_size.x,
        grid_size.y,
        num_pages,
        page_size_bytes,
        out.dtype,
        out.layout,
        order,
        chunk,
        gate,
        parity_flip,
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _build(device, out, grid_size, num_pages, page_size_bytes, order, chunk, gate, parity_flip)
        _CACHE[key] = entry
        return entry[0]
    descriptor, cores = entry
    dst_addr = out.buffer_address()
    for kernel in descriptor.kernels:
        for x, y in cores:
            kernel.runtime_args[x][y][0] = dst_addr
    return descriptor
