# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_embedding ProgramDescriptor: CBs, kernels and per-core args derived from plan_for().

Every CB size, trip count and kernel arg comes from the plan's knobs
(block_width_tiles, width_chunks, block_tile_rows, row/out/index depths); nothing is
sized from a whole-op dimension.
"""

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# CB slots (semantic names; the numbers are only buffer indices)
CB_INDEX_SLOTS = 0  # reader-private ring of 32-index slots (UInt32, 128 B pages)
CB_GATHERED_ROWS = 1  # gathered RM rows, tile-sized pages, UInt16 (bf16 bits)
CB_OUTPUT_TILES = 2  # tilized output tiles, UInt16 (bf16 bits)

TILE = 32
TILE_BYTES = 2048
INDEX_SLOT_BYTES = TILE * 4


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

    # --- CBs (sized only from knobs) ---
    cbs = [
        _cb(
            CB_INDEX_SLOTS,
            ttnn.uint32,
            INDEX_SLOT_BYTES,
            plan["index_slot_depth"] * block_tile_rows,
            all_cores,
        ),
        # UInt16 keeps the bf16 bit patterns out of any float conversion (bit-exact tilize).
        _cb(
            CB_GATHERED_ROWS,
            ttnn.uint16,
            TILE_BYTES,
            plan["row_cb_depth"] * block_tile_rows * block_width_tiles,
            all_cores,
        ),
        _cb(
            CB_OUTPUT_TILES,
            ttnn.uint16,
            TILE_BYTES,
            plan["out_cb_depth"] * block_width_tiles,
            all_cores,
        ),
    ]

    # --- Kernel args ---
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
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(weight).get_compile_time_args())

    writer_ct = [
        CB_OUTPUT_TILES,
        block_width_tiles,
        width_chunks,
        plan["tensor_width_tiles"],
        out_page_bytes,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    compute_ct = [CB_GATHERED_ROWS, CB_OUTPUT_TILES, block_width_tiles]

    idx_addr = input_tensor.buffer_address()
    w_addr = weight.buffer_address()
    out_addr = output_tensor.buffer_address()

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    unit_begin = 0
    for group, units in ((core_group_1, units_g1), (core_group_2, units_g2)):
        if units == 0:
            continue
        for core_range in group.ranges():
            for y in range(core_range.start.y, core_range.end.y + 1):
                for x in range(core_range.start.x, core_range.end.x + 1):
                    reader_rt[x][y] = [idx_addr, w_addr, unit_begin, units]
                    writer_rt[x][y] = [out_addr, unit_begin, units]
                    compute_rt[x][y] = [units]
                    unit_begin += units
    assert unit_begin == plan["num_units"], (unit_begin, plan["num_units"])

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_embedding_reader.cpp"),
            core_ranges=all_cores,
            compile_time_args=reader_ct,
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_embedding_writer.cpp"),
            core_ranges=all_cores,
            compile_time_args=writer_ct,
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_embedding_compute.cpp"),
            core_ranges=all_cores,
            compile_time_args=compute_ct,
            runtime_args=compute_rt,
            config=ttnn.ComputeConfigDescriptor(),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
