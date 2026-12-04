# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_slice general path (Refinement 7): gather program + output placement of every ttnn.slice call form.

The streaming programs of g6_slice.py (page_copy / row_runs / col_realign / block_rows / stick_copy / shard_gather,
lean) take the production calls: rank 2..4, unit step, the input's own placement. Everything else ttnn.slice takes —
any step, rank 1..8, uint8 / uint16, any interleaved or sharded (height / width / block / ND) input and output
placement, an explicit output memory_config or output_tensor, sub_core_grids — runs ONE gather program
(kernels/g6_slice_gather.cpp): each data-movement RISC of each core gathers a contiguous range of output pages.

This module also resolves the output placement of a call the way ttnn.slice documents and its tests pin: an explicit
memory_config is used verbatim, an output_tensor is written in place, and a sharded input with no memory_config
gives a shard spec rescaled to the output (same shard count per dim, shard extent shrunk, tile-rounded for TILE).
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

KERNEL = str(Path(__file__).parent / "kernels" / "g6_slice_gather.cpp")

MAXR = 8  # g6_slice_gather.cpp MAXR: ranks are left-padded to 8
TILE = 32
READ_ALIGN = 64  # g6_slice_gather.cpp READ_ALIGN: slot alignment and read-window granularity
# --- Knobs (single source; the cache key reads them) --------------------------------------------------------------
GATHER_TILE_IN_SLOTS = 8  # input tiles one band read keeps in flight before its barrier
GATHER_OUT_SLOTS = 4  # output pages (chunks) written before the ring waits on the oldest
GATHER_RM_WINDOW_BYTES = 16 * 1024  # ROW_MAJOR: largest input byte window one read fetches
GATHER_RM_CHUNK_BYTES = 16 * 1024  # ROW_MAJOR: largest output chunk one write stores
GATHER_RISCS = 2  # data-movement RISCs per core that run the kernel (BRISC + NCRISC)
# ROW_MAJOR batch mode: rows read under one barrier (each output row from one input page). Measured on BH (16 x 128 x
# 128 x 16 height-sharded rows, 211600 output rows): one barrier per row 598 us. The batch's scratch (in + out slots)
# is capped at GATHER_RM_BATCH_BYTES per RISC. 1 = off (one row per barrier).
GATHER_RM_BATCH_PAGES = 32
GATHER_RM_BATCH_BYTES = 64 * 1024
# ROW_MAJOR runs mode (both tensors sharded, whole unit-step rows, same aligned page size): a run of rows contiguous in
# both shards moves as one transfer through one of two GATHER_RM_RUN_BYTES slots. Measured on the case above: batch
# mode 95 us (after its no-copy / incremental-index levers; 250 us before them). False = batch mode.
GATHER_RM_RUNS = True
GATHER_RM_RUN_BYTES = 16 * 1024

CB_IN = (0, 2)  # (BRISC, NCRISC) input scratch
CB_OUT = (1, 3)  # (BRISC, NCRISC) output scratch
IN_ADDR_SLOT, OUT_ADDR_SLOT = 0, 1


def _align(value, align):
    return (value + align - 1) // align * align


def _pad(values, fill):
    return [fill] * (MAXR - len(values)) + list(values)


# ---------------------------------------------------------------------------------------------------------------
# Output placement
# ---------------------------------------------------------------------------------------------------------------


def _first_cores(grid, count, orientation):
    return _merged(ttnn.corerange_to_cores(grid, None, orientation == ttnn.ShardOrientation.ROW_MAJOR)[:count])


def _merged(cores):
    """The fewest rectangles covering `cores` (consecutive cores of one row or column merge)."""
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    return crs.merge(ttnn.CoreRangeSet([]))


def _rescaled_nd(mc, in_shape, out_shape, layout):
    """Inherited ND spec: shard count per dim kept, shard extent ceil(out / count), tile-rounded on the last two dims
    of a TILE tensor; a CONTIGUOUS_1D shard total that the grid cannot split is fixed by using fewer cores (a divisor
    > 1 of the total) or, failing that, by growing the shard along its most-split dim."""
    spec = mc.nd_shard_spec
    shard = [int(v) for v in spec.shard_shape]
    k = len(shard)
    rank = len(in_shape)
    if k > rank:
        return mc
    lead = rank - k
    tiled = layout == ttnn.TILE_LAYOUT
    quanta = [TILE if tiled and lead + i >= rank - 2 else 1 for i in range(k)]

    def padded(dim_value, i):
        return _align(dim_value, quanta[i])

    counts = [math.ceil(padded(in_shape[lead + i], i) / shard[i]) for i in range(k)]
    if any(out_shape[lead + i] == 0 for i in range(k)) or 0 in out_shape:
        return mc
    new = [_align(math.ceil(out_shape[lead + i] / counts[i]), quanta[i]) for i in range(k)]
    grid, orientation, strategy = spec.grid, spec.orientation, spec.shard_distribution_strategy
    num_cores = grid.num_cores()

    def total(sh):
        t = math.prod(math.ceil(padded(out_shape[lead + i], i) / sh[i]) for i in range(k))
        return t * math.prod(out_shape[:lead])

    if strategy == ttnn.ShardDistributionStrategy.CONTIGUOUS_1D:
        t = total(new)
        if t < num_cores:
            grid = _first_cores(grid, t, orientation)
        elif t % num_cores:
            d = max(d for d in range(1, num_cores + 1) if t % d == 0)
            if d > 1:
                grid = _first_cores(grid, d, orientation)
            else:
                i = max(range(k), key=lambda j: math.ceil(padded(out_shape[lead + j], j) / new[j]))
                while total(new) % num_cores and total(new) > num_cores:
                    new[i] += quanta[i]
                if total(new) < num_cores:
                    grid = _first_cores(grid, total(new), orientation)
    nd = ttnn.NdShardSpec(ttnn.Shape(new), grid, orientation, strategy)
    return ttnn.MemoryConfig(mc.buffer_type, nd)


def _rescaled_legacy(mc, in_shape, out_shape, in_padded, layout):
    """Inherited HEIGHT / WIDTH / BLOCK spec: the 2D shard over (rows = product of the lead dims, last dim) keeps its
    shard count per axis and shrinks to the output (tile-rounded for TILE)."""
    spec = mc.shard_spec
    sh, sw = (int(v) for v in spec.shape)
    tiled = layout == ttnn.TILE_LAYOUT
    q = TILE if tiled else 1
    in_rows = math.prod(int(v) for v in in_padded[:-1]) if in_padded else 1
    in_w = int(in_padded[-1]) if in_padded else 1
    out_rows = math.prod(out_shape[:-1]) if len(out_shape) > 1 else 1
    if tiled and len(out_shape) > 1:
        out_rows = math.prod(out_shape[:-2]) * _align(out_shape[-2], TILE)
    out_w = out_shape[-1]
    if out_rows == 0 or out_w == 0:
        return mc
    n_h, n_w = math.ceil(in_rows / sh), math.ceil(in_w / sw)
    new_h = _align(math.ceil(out_rows / n_h), q)
    new_w = _align(math.ceil(out_w / n_w), q)
    if (new_h, new_w) == (sh, sw):
        return mc
    return ttnn.MemoryConfig(
        mc.memory_layout, mc.buffer_type, ttnn.ShardSpec(spec.grid, [new_h, new_w], spec.orientation)
    )


def output_memory_config(input_tensor, out_shape, memory_config):
    """The output placement ttnn.slice gives this call (memory_config verbatim when given)."""
    if memory_config is not None:
        return memory_config
    mc = input_tensor.memory_config()
    if not mc.is_sharded():
        return mc
    in_shape = [int(d) for d in input_tensor.shape]
    if list(out_shape) == in_shape:
        return mc
    if (
        mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
        and input_tensor.layout == ttnn.TILE_LAYOUT
        and mc.buffer_type == ttnn.BufferType.L1
    ):
        # The lead's contract for the width-sharded production calls (golden suite, shard_gather): out keeps x's
        # shard spec. Stock ttnn.slice rescales it instead - the one placement where g6_slice keeps the older form.
        return mc
    if mc.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED or mc.shard_spec is None:
        return _rescaled_nd(mc, in_shape, list(out_shape), input_tensor.layout)
    return _rescaled_legacy(mc, in_shape, list(out_shape), list(input_tensor.padded_shape), input_tensor.layout)


# ---------------------------------------------------------------------------------------------------------------
# Plan + program
# ---------------------------------------------------------------------------------------------------------------


def plan(input_tensor, output_tensor, begins, steps, out_shape, sub_core_grids=None):
    rank = len(out_shape)
    if input_tensor.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        raise RuntimeError(f"g6_slice: the gather program moves 1/2/4-byte elements, not {input_tensor.dtype} tiles")
    elem = input_tensor.element_size()
    tiled = input_tensor.layout == ttnn.TILE_LAYOUT
    rm_mode = 0  # 1 batch, 2 runs (g6_slice_gather.cpp RM_MODE)
    out8 = _pad(out_shape, 1)
    b8 = _pad(begins, 0)
    s8 = _pad(steps, 1)
    in8 = _pad([int(d) for d in input_tensor.padded_shape], 1)
    outp8 = _pad([int(d) for d in output_tensor.padded_shape], 1)
    stride = [0] * MAXR
    lead = MAXR - 2 if tiled else MAXR - 1
    acc = 1
    for d in range(lead - 1, -1, -1):
        stride[d] = acc
        acc *= in8[d]
    in_page = input_tensor.buffer_page_size()
    out_page = output_tensor.buffer_page_size()
    if tiled:
        for t in (input_tensor, output_tensor):
            tile = t.tile.tile_shape
            if tuple(int(v) for v in tile) != (TILE, TILE):
                raise RuntimeError(f"g6_slice: TILE tensors must use the 32x32 tile, got {tuple(tile)}")
        geom = [in8[6] // TILE, in8[7] // TILE, outp8[6] // TILE, outp8[7] // TILE]
        total = math.prod(out8[:6]) * geom[2] * geom[3]
        in_slot, in_slots = _align(in_page, READ_ALIGN), GATHER_TILE_IN_SLOTS
        out_slot, out_slots = _align(out_page, READ_ALIGN), GATHER_OUT_SLOTS
    else:
        in_pe, out_pe = in_page // elem, out_page // elem
        geom = [in_pe, math.ceil(in8[7] / in_pe), out_pe, math.ceil(out8[7] / out_pe)]
        total = math.prod(out8[:7]) * geom[3]
        in_slot = min(_align(in_page, READ_ALIGN) + READ_ALIGN, GATHER_RM_WINDOW_BYTES)
        in_slot = max(in_slot, 2 * READ_ALIGN)
        in_slots = 1
        out_slot = min(_align(out_page, READ_ALIGN), GATHER_RM_CHUNK_BYTES)
        out_slots = GATHER_OUT_SLOTS
        # Batch mode: every output page is a whole output row (one segment) drawn from one whole input row page.
        if geom[1] == 1 and geom[3] == 1:
            span_bytes = ((out8[7] - 1) * s8[7] + 1) * elem
            b_in, b_out = _align(span_bytes + READ_ALIGN, READ_ALIGN), _align(out8[7] * elem, READ_ALIGN)
            batch = min(GATHER_RM_BATCH_PAGES, GATHER_RM_BATCH_BYTES // (b_in + b_out))
            if batch >= 2:
                rm_mode = 1
                in_slot, in_slots, out_slot, out_slots = b_in, batch, b_out, batch
            aligned = input_tensor.buffer_aligned_page_size()
            if (
                GATHER_RM_RUNS
                and input_tensor.memory_config().is_sharded()
                and output_tensor.memory_config().is_sharded()
                and b8[7] == 0
                and s8[7] == 1
                and out8[7] == in8[7]
                and aligned == output_tensor.buffer_aligned_page_size()
                and GATHER_RM_RUN_BYTES >= aligned
            ):
                rm_mode = 2
                in_slot, in_slots = GATHER_RM_RUN_BYTES // aligned * aligned, 2
                out_slot, out_slots = READ_ALIGN, 1
    device = input_tensor.device()
    if sub_core_grids is not None:
        cores = ttnn.corerange_to_cores(sub_core_grids, None, True)
    else:
        grid = device.compute_with_storage_grid_size()
        cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]
    workers = len(cores) * GATHER_RISCS
    per, extra = divmod(total, workers)
    # Contiguous page ranges: worker w = (core w // 2, RISC w % 2); the first `extra` workers take one more page.
    ranges, start = [], 0
    for w in range(workers):
        n = per + (1 if w < extra else 0)
        ranges.append((start, n))
        start += n
    used = max(1, min(len(cores), math.ceil(total / GATHER_RISCS)))
    cores = cores[:used] if total < workers else cores
    return {
        "elem": elem,
        "tiled": tiled,
        "in_page_aligned": input_tensor.buffer_aligned_page_size(),
        "in_slot": in_slot,
        "in_slots": in_slots,
        "out_page_aligned": output_tensor.buffer_aligned_page_size(),
        "out_slot": out_slot,
        "out_slots": out_slots,
        "rm_mode": rm_mode,
        "common": out8 + b8 + s8 + stride + geom,
        "cores": cores,
        "ranges": ranges,
        "total": total,
    }


def _patch(descriptor, input_tensor, output_tensor, starts=None):
    for kernel in descriptor.kernels:
        common = kernel.common_runtime_args
        common[IN_ADDR_SLOT] = input_tensor.buffer_address()
        common[OUT_ADDR_SLOT] = output_tensor.buffer_address()


def create_descriptor(input_tensor, output_tensor, p):
    core_set = _merged(p["cores"])
    cbs, kernels = [], []
    accessor = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    accessor += list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    common = [input_tensor.buffer_address(), output_tensor.buffer_address()] + p["common"]
    for risc in range(GATHER_RISCS):
        for index, size in (
            (CB_IN[risc], p["in_slots"] * p["in_slot"] + READ_ALIGN),
            (CB_OUT[risc], p["out_slots"] * p["out_slot"] + READ_ALIGN),
        ):
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=size,
                    core_ranges=core_set,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=index, data_format=input_tensor.dtype, page_size=size)
                    ],
                )
            )
        ct = [
            CB_IN[risc],
            CB_OUT[risc],
            p["elem"],
            int(p["tiled"]),
            p["in_page_aligned"],
            p["in_slot"],
            p["in_slots"],
            p["out_page_aligned"],
            p["out_slot"],
            p["out_slots"],
            p["rm_mode"],
        ] + accessor
        rt = ttnn.RuntimeArgs()
        for k, core in enumerate(p["cores"]):
            start, n = p["ranges"][k * GATHER_RISCS + risc] if k * GATHER_RISCS + risc < len(p["ranges"]) else (0, 0)
            rt[core.x][core.y] = [start, n]
        config = ttnn.WriterConfigDescriptor() if risc == 0 else ttnn.ReaderConfigDescriptor()
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                core_ranges=core_set,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=list(common),
                config=config,
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), _patch


def cache_knobs():
    return (
        GATHER_TILE_IN_SLOTS,
        GATHER_OUT_SLOTS,
        GATHER_RM_WINDOW_BYTES,
        GATHER_RM_CHUNK_BYTES,
        GATHER_RISCS,
        GATHER_RM_BATCH_PAGES,
        GATHER_RM_BATCH_BYTES,
        GATHER_RM_RUNS,
        GATHER_RM_RUN_BYTES,
    )
