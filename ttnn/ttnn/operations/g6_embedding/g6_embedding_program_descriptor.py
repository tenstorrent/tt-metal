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
CB_OUTPUT_TILES = 2  # tilized output tiles, UInt16 (bf16 bits); the result's format for bfloat8_b / float32
CB_WEIGHT_STAGING = 3  # TILE table only: one unit of 64 B face-row windows (reader-private, never pushed)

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
    tile_bytes = plan["tile_bytes"]
    index_slot_bytes = plan["index_slot_bytes"]

    rm_output = output_tensor.layout != ttnn.TILE_LAYOUT
    weight_is_tile = weight.layout == ttnn.TILE_LAYOUT
    rows_at_runtime = plan["runtime_rows"]
    # bf16 result (and every ROW_MAJOR result): UInt16 end to end keeps the bf16 bit patterns out of any float
    # conversion (bit-exact). bfloat8_b / float32 TILE result: the packer converts Float16_b rows to it.
    bit_copy = rm_output or output_tensor.dtype == ttnn.bfloat16
    rows_format = ttnn.uint16 if bit_copy else ttnn.bfloat16
    out_format = ttnn.uint16 if bit_copy else output_tensor.dtype
    out_tile_bytes = output_tensor.buffer_aligned_page_size() if not rm_output else tile_bytes

    # --- CBs (sized only from knobs) ---
    cbs = [
        _cb(
            CB_INDEX_SLOTS,
            ttnn.uint32,
            index_slot_bytes,
            plan["index_slot_depth"] * plan["slot_ring_stride"],
            all_cores,
        ),
        # UInt16 keeps the bf16 bit patterns out of any float conversion (bit-exact tilize).
        _cb(
            CB_GATHERED_ROWS,
            rows_format,
            tile_bytes,
            plan["row_cb_depth"] * block_tile_rows * block_width_tiles,
            all_cores,
        ),
    ]
    if not rm_output:
        cbs.append(
            _cb(CB_OUTPUT_TILES, out_format, out_tile_bytes, plan["out_cb_depth"] * block_width_tiles, all_cores)
        )
    if weight_is_tile:
        cbs.append(_cb(CB_WEIGHT_STAGING, ttnn.uint16, tile_bytes, 2 * block_width_tiles, all_cores))

    # --- Kernel args ---
    dual_noc = 1 if plan["dual_noc"] and plan["read_trid_depth"] == 0 else 0
    tail_dual_noc = 1 if plan["tail_dual_noc"] else 0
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
        0 if rows_at_runtime else plan["tensor_rows_per_image"],
        0 if rows_at_runtime else plan["S"],
        0 if rows_at_runtime else index_page_bytes,
        weight_page_bytes,
        1 if input_tensor.layout == ttnn.TILE_LAYOUT else 0,  # index_is_tile (regime R2)
        plan["read_trid_depth"],
        plan["row_cb_depth"],
        plan["token_split"],
        dual_noc,
        plan["tail_width_tiles"],
        plan["tail_width_chunks"],
        plan["tail_block"],
        tail_dual_noc,
        plan["slot_ring_stride"],
        1 if input_tensor.dtype == ttnn.bfloat16 else 0,  # index_is_bf16
        1 if weight_is_tile else 0,
        1 if rows_at_runtime else 0,
        plan["B"],  # program-cache key only (runtime_rows programs differ by batch, as ttnn's)
        0 if rows_at_runtime else plan["V"],  # program-cache key only (table rows, as ttnn's without the flag)
        CB_WEIGHT_STAGING,
        plan["tensor_width_tiles"],
    ]
    index_accessor_ct = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    if rows_at_runtime:
        # An interleaved accessor's CT args are [config, aligned page size]; the page size of a ROW_MAJOR index
        # follows S. The reader constructs the accessor with the runtime page size (its address math uses only
        # that), so the compile-time word is unused: zero it to keep one program for every length.
        assert len(index_accessor_ct) == 2, index_accessor_ct
        index_accessor_ct[1] = 0
    reader_ct.extend(index_accessor_ct)
    reader_ct.extend(ttnn.TensorAccessorArgs(weight).get_compile_time_args())

    writer_ct = [
        CB_GATHERED_ROWS if rm_output else CB_OUTPUT_TILES,
        block_width_tiles,
        width_chunks,
        plan["tensor_width_tiles"],
        out_page_bytes,
        plan["token_split"],
        1 if (dual_noc or tail_dual_noc) else 0,
        plan["tail_width_tiles"],
        plan["tail_width_chunks"],
        1 if rm_output else 0,
        plan["tensor_rows_per_image"] if rm_output else 0,
        plan["S"] if rm_output else 0,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    compute_ct = [CB_GATHERED_ROWS, CB_OUTPUT_TILES, block_width_tiles, plan["tail_width_tiles"]]

    idx_addr = input_tensor.buffer_address()
    w_addr = weight.buffer_address()
    out_addr = output_tensor.buffer_address()

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    cores = []
    for x, y, unit_begin, units, tail_begin, tail_pieces in plan["core_work"]:
        reader_rt[x][y] = [idx_addr, w_addr, unit_begin, units, tail_begin, tail_pieces] + (
            [plan["S"], plan["tensor_rows_per_image"], index_page_bytes] if rows_at_runtime else []
        )
        # bank_stagger: rotate this core's per-unit tile walk so the grid's writes spread
        # over the DRAM banks instead of all starting on the same one (0 = in order).
        stagger = len(cores) % block_width_tiles if plan["write_bank_stagger"] else 0
        writer_rt[x][y] = [out_addr, unit_begin, units, stagger, tail_begin, tail_pieces]
        compute_rt[x][y] = [units, tail_pieces]
        cores.append((x, y))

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
    ]
    if not rm_output:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_embedding_compute.cpp"),
                core_ranges=all_cores,
                compile_time_args=compute_ct,
                runtime_args=compute_rt,
                defines=ZONE_DEFINES,
                # A converting result (bfloat8_b / float32) packs from an fp32 DEST: the packer then rounds the
                # bfloat8_b mantissas to nearest, as ttnn's typecast does (a 16-bit DEST rounds some of them up).
                config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=not bit_copy, bfp8_pack_precise=not bit_copy),
            )
        )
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


# ---------------------------------------------------------------------------
# Refinement 6: the TILE-table untilize program (the first of the two programs of a TILE-table call)
# ---------------------------------------------------------------------------
CB_TABLE_TILES = 0  # table tiles read from the TILE table, UInt16 (bf16 bits)
CB_TABLE_ROWS = 1  # untilized row-major chunks, UInt16 (bf16 bits)
UNTILIZE_KERNEL_READER, UNTILIZE_KERNEL_WRITER, UNTILIZE_KERNEL_COMPUTE = 0, 1, 2


def create_untilize_descriptor(table, rows, uplan):
    """Everything compiled in depends only on D, the placements and the grid; the table's row count and each
    core's unit range are runtime args (set by set_untilize_runtime_args), so every row count hits one program."""
    w = uplan["chunk_width_tiles"]
    depth_tiles = uplan["cb_depth"] * uplan["block_units"] * w
    all_cores = uplan["all_cores"]
    cbs = [
        _cb(CB_TABLE_TILES, ttnn.uint16, uplan["tile_bytes"], depth_tiles, all_cores),
        _cb(CB_TABLE_ROWS, ttnn.uint16, uplan["tile_bytes"], depth_tiles, all_cores),
    ]
    reader_ct = [CB_TABLE_TILES, w, uplan["width_chunks"], uplan["block_units"], uplan["tile_bytes"]]
    reader_ct.extend(ttnn.TensorAccessorArgs(table).get_compile_time_args())
    writer_ct = [
        CB_TABLE_ROWS,
        w,
        uplan["width_chunks"],
        uplan["block_units"],
        rows.buffer_aligned_page_size(),
        uplan["D"] * 2,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(rows).get_compile_time_args())
    compute_ct = [CB_TABLE_TILES, CB_TABLE_ROWS, w]

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for x, y in uplan["cores"]:
        reader_rt[x][y] = [0, 0, 0]
        writer_rt[x][y] = [0, 0, 0, 0]
        compute_rt[x][y] = [0]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_embedding_untilize_reader.cpp"),
            core_ranges=all_cores,
            compile_time_args=reader_ct,
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_embedding_untilize_writer.cpp"),
            core_ranges=all_cores,
            compile_time_args=writer_ct,
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_embedding_untilize_compute.cpp"),
            core_ranges=all_cores,
            compile_time_args=compute_ct,
            runtime_args=compute_rt,
            config=ttnn.ComputeConfigDescriptor(),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def set_untilize_runtime_args(descriptor, table, rows, uplan, table_rows):
    """Per call: buffer addresses, the table's row count and each core's contiguous unit range."""
    num_units = -(-table_rows // 32) * uplan["width_chunks"]
    cores = uplan["cores"]
    base, extra = divmod(num_units, len(cores))
    t_addr, r_addr = table.buffer_address(), rows.buffer_address()
    reader_rt = descriptor.kernels[UNTILIZE_KERNEL_READER].runtime_args
    writer_rt = descriptor.kernels[UNTILIZE_KERNEL_WRITER].runtime_args
    compute_rt = descriptor.kernels[UNTILIZE_KERNEL_COMPUTE].runtime_args
    begin = 0
    for i, (x, y) in enumerate(cores):
        n = base + (1 if i < extra else 0)
        r, wr, c = reader_rt[x][y], writer_rt[x][y], compute_rt[x][y]
        r[0], r[1], r[2] = t_addr, begin, n
        wr[0], wr[1], wr[2], wr[3] = r_addr, begin, n, table_rows
        c[0] = n
        begin += n
