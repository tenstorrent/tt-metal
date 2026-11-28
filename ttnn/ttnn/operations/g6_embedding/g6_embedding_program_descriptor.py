# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_embedding ProgramDescriptor: CBs, kernels and per-core args derived from plan_for().

Every CB size, trip count and kernel arg comes from the plan's knobs
(block_width_tiles, width_chunks, block_tile_rows, row/out/index depths); nothing is
sized from a whole-op dimension.
"""

import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# CB slots (semantic names; the numbers are only buffer indices)
CB_INDEX_SLOTS = 0  # reader-private ring of 32-index slots (UInt32, 128 B pages)
CB_GATHERED_ROWS = 1  # gathered RM rows, tile-sized pages, UInt16 (bf16 bits)
CB_OUTPUT_TILES = 2  # tilized output tiles, UInt16 (bf16 bits)

# Stage zones (kernels/g6_embedding_zones.hpp) are compiled in only when the environment asks:
# they cost 40..60 cycles each in a profiled run, which is the whole margin on the one-unit cells.
ZONE_DEFINES = [("G6_EMBEDDING_ZONES", "1")] if os.environ.get("G6_EMBEDDING_ZONES", "0") not in ("", "0") else []

# Runtime-arg slots holding buffer addresses (patched on a descriptor-cache hit).
KERNEL_READER, KERNEL_WRITER = 0, 1
READER_RT_INDEX_ADDR, READER_RT_WEIGHT_ADDR = 0, 1
WRITER_RT_OUT_ADDR = 0


def _cb(index, data_format, page_size, num_pages, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=data_format, page_size=page_size)],
    )


def create_program_descriptor(input_tensor, weight, output_tensor, plan):
    block_width_tiles = plan["block_width_tiles"]
    width_chunks = plan["width_chunks"]
    block_tile_rows = plan["block_tile_rows"]
    all_cores = plan["all_cores"]
    core_group_1, core_group_2 = plan["core_roles"]
    units_g1, units_g2 = plan["units_per_core"]
    tile_bytes = plan["tile_bytes"]
    index_slot_bytes = plan["index_slot_bytes"]

    # --- CBs (sized only from knobs) ---
    cbs = [
        _cb(
            CB_INDEX_SLOTS,
            ttnn.uint32,
            index_slot_bytes,
            plan["index_slot_depth"] * block_tile_rows,
            all_cores,
        ),
        # UInt16 keeps the bf16 bit patterns out of any float conversion (bit-exact tilize).
        _cb(
            CB_GATHERED_ROWS,
            ttnn.uint16,
            tile_bytes,
            plan["row_cb_depth"] * block_tile_rows * block_width_tiles,
            all_cores,
        ),
        _cb(
            CB_OUTPUT_TILES,
            ttnn.uint16,
            tile_bytes,
            plan["out_cb_depth"] * block_width_tiles,
            all_cores,
        ),
    ]

    # --- Kernel args ---
    dual_noc = 1 if plan["dual_noc"] and plan["read_trid_depth"] == 0 else 0
    index_page_bytes = input_tensor.buffer_aligned_page_size()
    weight_page_bytes = weight.buffer_aligned_page_size()
    out_page_bytes = output_tensor.buffer_aligned_page_size()

    reader_ct = [
        CB_INDEX_SLOTS,
        CB_GATHERED_ROWS,
        block_width_tiles,
        width_chunks,
        block_tile_rows,
        plan["index_slot_depth"],
        plan["tensor_rows_per_image"],
        plan["S"],
        index_page_bytes,
        weight_page_bytes,
        1 if input_tensor.layout == ttnn.TILE_LAYOUT else 0,  # index_is_tile (regime R2)
        plan["read_trid_depth"],
        plan["row_cb_depth"],
        plan["token_split"],
        dual_noc,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(weight).get_compile_time_args())

    writer_ct = [
        CB_OUTPUT_TILES,
        block_width_tiles,
        width_chunks,
        plan["tensor_width_tiles"],
        out_page_bytes,
        plan["token_split"],
        dual_noc,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    compute_ct = [CB_GATHERED_ROWS, CB_OUTPUT_TILES, block_width_tiles]

    idx_addr = input_tensor.buffer_address()
    w_addr = weight.buffer_address()
    out_addr = output_tensor.buffer_address()

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    cores = []
    unit_begin = 0
    for group, units in ((core_group_1, units_g1), (core_group_2, units_g2)):
        if units == 0:
            continue
        for core_range in group.ranges():
            for y in range(core_range.start.y, core_range.end.y + 1):
                for x in range(core_range.start.x, core_range.end.x + 1):
                    reader_rt[x][y] = [idx_addr, w_addr, unit_begin, units]
                    # bank_stagger: rotate this core's per-unit tile walk so the grid's writes spread
                    # over the DRAM banks instead of all starting on the same one (0 = in order).
                    stagger = len(cores) % block_width_tiles if plan["write_bank_stagger"] else 0
                    writer_rt[x][y] = [out_addr, unit_begin, units, stagger]
                    compute_rt[x][y] = [units]
                    cores.append((x, y))
                    unit_begin += units
    assert unit_begin == plan["num_units"], (unit_begin, plan["num_units"])

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_embedding_reader.cpp"),
            core_ranges=all_cores,
            compile_time_args=reader_ct,
            runtime_args=reader_rt,
            defines=ZONE_DEFINES,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_embedding_writer.cpp"),
            core_ranges=all_cores,
            compile_time_args=writer_ct,
            runtime_args=writer_rt,
            defines=ZONE_DEFINES,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_embedding_compute.cpp"),
            core_ranges=all_cores,
            compile_time_args=compute_ct,
            runtime_args=compute_rt,
            defines=ZONE_DEFINES,
            config=ttnn.ComputeConfigDescriptor(),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), tuple(cores)


def patch_buffer_addresses(entry, input_tensor, weight, output_tensor):
    """Descriptor-cache hit: rewrite only the buffer addresses in the per-core runtime args."""
    descriptor, cores = entry
    idx_addr = input_tensor.buffer_address()
    w_addr = weight.buffer_address()
    out_addr = output_tensor.buffer_address()
    reader_rt = descriptor.kernels[KERNEL_READER].runtime_args
    writer_rt = descriptor.kernels[KERNEL_WRITER].runtime_args
    for x, y in cores:
        reader_args = reader_rt[x][y]
        reader_args[READER_RT_INDEX_ADDR] = idx_addr
        reader_args[READER_RT_WEIGHT_ADDR] = w_addr
        writer_rt[x][y][WRITER_RT_OUT_ADDR] = out_addr
