# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""ProgramDescriptor for g6_slice: one reader (NCRISC/NoC0) and one writer (BRISC/NoC1) per core.

Begins and buffer addresses are runtime args (common to every core); shapes, block size and
regime flags are compile-time args. The descriptor is built once per plan-cache key and a hit
rewrites only the two buffer-address slots (`patch_address`).
"""

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

FACE_DIM = 16  # face height/width of a 32x32 tile (g6_slice::FACE_DIM in g6_slice_runs.hpp)

CB_SLICE_PAGES = 0  # staging pages: reader -> writer
CB_RIGHT_COL_TILE = 1  # col_realign only: right input tile column, reader-private scratch
CB_X_SHARD = 2  # shard_gather only: x's local shard, zero copy (read in place by the reader)
CB_OUT_SHARD = 3  # shard_gather only: out's local shard, zero copy (stored into by the writer)

# Common runtime-arg slot of each kernel's buffer address (patched on a plan-cache hit).
READER_X_ADDR_SLOT = 0
READER_STARTS_ADDR_SLOT = 8  # device_begin_copy: the starts tensor (0 in host-list programs)
WRITER_OUT_ADDR_SLOT = 0
READER_KERNEL_INDEX = 0
WRITER_KERNEL_INDEX = 1


def _cb(index, num_pages, page_bytes, dtype, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_bytes,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_bytes)],
    )


def _dm_config(processor, swap_nocs):
    """noc_placement knob: reader NCRISC / writer BRISC on their default NoCs, or on each other's NoC."""
    reader = processor == ttnn.DataMovementProcessor.RISCV_1
    if not swap_nocs:
        return ttnn.ReaderConfigDescriptor() if reader else ttnn.WriterConfigDescriptor()
    noc = ttnn.NOC.NOC_1 if reader else ttnn.NOC.NOC_0
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)


def _sharded_cbs(input_tensor, output_tensor):
    return [
        ttnn.cb_descriptor_from_sharded_tensor(CB_X_SHARD, input_tensor),
        ttnn.cb_descriptor_from_sharded_tensor(CB_OUT_SHARD, output_tensor),
    ]


def _patch_address(descriptor, input_tensor, output_tensor, starts):
    reader_common = descriptor.kernels[READER_KERNEL_INDEX].common_runtime_args
    reader_common[READER_X_ADDR_SLOT] = input_tensor.buffer_address()
    if isinstance(starts, ttnn.Tensor):
        reader_common[READER_STARTS_ADDR_SLOT] = starts.buffer_address()
    descriptor.kernels[WRITER_KERNEL_INDEX].common_runtime_args[WRITER_OUT_ADDR_SLOT] = output_tensor.buffer_address()
    if input_tensor.memory_config().is_sharded():
        # The shard CBs are the last two: rebind them to this call's buffers.
        cbs = descriptor.cbs
        for i, fresh in zip((len(cbs) - 2, len(cbs) - 1), _sharded_cbs(input_tensor, output_tensor)):
            cbs[i].set_buffer_from_cb(fresh)


def create_program_descriptor(input_tensor, output_tensor, plan, starts=None):
    """Returns (descriptor, patch_address)."""
    if plan.get("lean"):
        return _create_lean_descriptor(input_tensor, output_tensor, plan)
    n4, b4, m4 = plan["n4"], plan["b4"], plan["m4"]
    page_bytes = plan["page_bytes"]
    block_pages = plan["block_pages"]
    cb_depth = plan["cb_depth"]
    all_cores = plan["all_cores"]
    regime = plan["regime"]
    tensor_in_ht_tiles = plan["tensor_in_ht_tiles"]
    tensor_in_wt_tiles = plan["tensor_in_wt_tiles"]
    tensor_out_ht_tiles = plan["tensor_out_ht_tiles"]
    tensor_out_wt_tiles = plan["tensor_out_wt_tiles"]
    rows_last_tile_row = plan["rows_last_tile_row"]
    cols_last_tile_col = plan["cols_last_tile_col"]

    sticks = int(plan["sticks"])  # stick_copy: ROW_MAJOR pages; compiled out of every TILE program
    row_runs = int(regime in ("row_runs", "col_realign"))
    w_shift = int(regime == "col_realign")
    # block_rows: block-format row shift. The reader fetches the (<= 2) whole input tiles and re-composes
    # the output's rows (face rows + their shared-exponent bytes) in place; the writer stores whole pages.
    block_rows = int(regime == "block_rows")

    # The last tile column's right face half (cols 16..31) holds no logical column: leave it unmoved.
    # col_realign chooses its face halves from the column offset instead.
    left_half_last_col = int(not w_shift and not block_rows and cols_last_tile_col <= FACE_DIM)
    if plan["whole_page"] and regime == "page_copy":
        left_half_last_col = 0  # whole_page: whole tiles, padding columns land in output padding
    if input_tensor.dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        left_half_last_col = 0  # shared exponents: block formats move whole tiles / whole face rows

    cbs = [_cb(CB_SLICE_PAGES, cb_depth * block_pages, page_bytes, input_tensor.dtype, all_cores)]
    if w_shift or block_rows:
        cbs.append(_cb(CB_RIGHT_COL_TILE, block_pages, page_bytes, input_tensor.dtype, all_cores))
    sharded = int(plan["sharded"])
    if sharded:
        cbs.extend(_sharded_cbs(input_tensor, output_tensor))  # last two (see _patch_address)

    stagger = plan["stagger_stride"] > 0
    affine = plan["segments"] is not None  # bank_affinity

    device_begin = plan["device_begin"]
    if device_begin is None:
        device_begin = {"slot": 0, "clamp_q": 0, "unit_pages": 0, "unit_bytes": 0}
        starts_args, starts_page_bytes, starts_bytes, starts_addr = ttnn.TensorAccessorArgs(), 0, 0, 0
    else:
        starts_args = ttnn.TensorAccessorArgs(starts)
        starts_page_bytes = starts.buffer_aligned_page_size()
        starts_bytes = starts.buffer_page_size()
        starts_addr = starts.buffer_address()

    reader_ct_args = [
        CB_SLICE_PAGES,
        CB_RIGHT_COL_TILE,
        page_bytes,
        block_pages,
        tensor_in_ht_tiles,
        tensor_in_wt_tiles,
        n4[1],
        tensor_out_ht_tiles,
        tensor_out_wt_tiles,
        m4[1],
        rows_last_tile_row,
        cols_last_tile_col,
        row_runs,
        w_shift,
        left_half_last_col,
        sticks,
        plan["x_page_bytes"],
        plan["stick_bytes"],
        sharded,
        plan["shard_wt"],
        int(plan["device_begin"] is not None),
        device_begin["slot"],
        device_begin["unit_pages"],
        device_begin["unit_bytes"],
        device_begin["clamp_q"],
        starts_page_bytes,
        starts_bytes,
        CB_X_SHARD,
        plan["read_trids"],
        cb_depth,
        int(stagger),
        block_rows,
        int(affine),
        plan["page_stride"],
        plan["coalesce"],
    ]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct_args.extend(starts_args.get_compile_time_args())

    writer_ct_args = [
        CB_SLICE_PAGES,
        page_bytes,
        block_pages,
        tensor_out_ht_tiles,
        tensor_out_wt_tiles,
        rows_last_tile_row,
        row_runs,
        left_half_last_col,
        sticks,
        output_tensor.buffer_aligned_page_size(),
        plan["stick_bytes"],
        sharded,
        plan["shard_wt"],
        CB_OUT_SHARD,
        int(stagger),
        int(affine),
        plan["page_stride"],
        plan["coalesce"],
    ]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    # Begins (normalized, rank 4): lead dims as whole indices, the last two split into tile + in-tile offset.
    reader_common_rt = [
        input_tensor.buffer_address(),  # READER_X_ADDR_SLOT
        b4[0],
        b4[1],
        plan["first_input_tile_row"],
        plan["row_offset_in_tile"],
        plan["first_input_tile_col"],
        plan["col_offset_in_tile"],
        plan["stick_byte_offset"],  # stick_copy: byte begin of the selection inside an input stick
        starts_addr,  # READER_STARTS_ADDR_SLOT
    ]
    writer_common_rt = [
        output_tensor.buffer_address(),  # WRITER_OUT_ADDR_SLOT
        plan["row_offset_in_tile"],
        plan["stick_byte_offset"],
    ]

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    # The walk's tile-column extent: the output width, or one shard's width (shard_gather, where shard k
    # covers output tile columns [k * shard_wt, (k + 1) * shard_wt) of every tile row).
    walk_wt = plan["shard_wt"]
    pages_per_image = tensor_out_ht_tiles * walk_wt

    def coord(page):
        """Output page -> walk coordinates (o0, o1, th, tw), decomposed here so the kernels never divide."""
        image = page // pages_per_image
        return image // m4[1], image % m4[1], (page // walk_wt) % tensor_out_ht_tiles, page % walk_wt

    for k, (core, core_start_page, core_pages, shard) in enumerate(plan["assignment"]):
        o0, o1, th, tw = coord(core_start_page)
        col_base = shard * walk_wt
        rot = (k * plan["stagger_stride"]) % block_pages  # bank_stagger: first page issued in each block
        reader_rt[core.x][core.y] = [core_pages, o0, o1, th, tw, col_base, shard, rot]
        writer_rt[core.x][core.y] = [core_start_page, core_pages, th, tw, col_base, rot]
        if affine:
            # bank_affinity: segment 1's length, then segment 2's start page (decomposed).
            seg1_pages, seg2_page = plan["segments"][k]
            s0, s1, sth, stw = coord(seg2_page)
            reader_rt[core.x][core.y].extend([seg1_pages, s0, s1, sth, stw])
            writer_rt[core.x][core.y].extend([seg1_pages, seg2_page, sth, stw])

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_slice_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        runtime_args=reader_rt,
        common_runtime_args=reader_common_rt,
        defines=plan["defines"],
        config=_dm_config(ttnn.DataMovementProcessor.RISCV_1, plan["swap_nocs"]),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_slice_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        runtime_args=writer_rt,
        common_runtime_args=writer_common_rt,
        defines=plan["defines"],
        config=_dm_config(ttnn.DataMovementProcessor.RISCV_0, plan["swap_nocs"]),
    )

    kernels = [None, None]
    kernels[READER_KERNEL_INDEX] = reader
    kernels[WRITER_KERNEL_INDEX] = writer
    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    return descriptor, _patch_address


# ---------------------------------------------------------------------------------------------------------
# lean_tiny: one fused kernel per core (read -> barrier -> [stick realign] -> write -> barrier).
# ---------------------------------------------------------------------------------------------------------
LEAN_X_ADDR_SLOT = 0
LEAN_OUT_ADDR_SLOT = 1


def _lean_patch_address(descriptor, input_tensor, output_tensor, starts):
    common = descriptor.kernels[0].common_runtime_args
    common[LEAN_X_ADDR_SLOT] = input_tensor.buffer_address()
    common[LEAN_OUT_ADDR_SLOT] = output_tensor.buffer_address()


_LEAN_CONFIG = {
    "nc0": (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
    "nc1": (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
    "br0": (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
    "br1": (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
    "dyn": (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),  # + DM_DYNAMIC_NOC, writes on NoC1
    "dynb": (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
}


def _create_lean_descriptor(input_tensor, output_tensor, plan):
    n4, b4, m4 = plan["n4"], plan["b4"], plan["m4"]
    page_bytes = plan["page_bytes"]
    sticks = int(plan["sticks"])
    all_cores = plan["all_cores"]
    in_ht, in_wt = plan["tensor_in_ht_tiles"], plan["tensor_in_wt_tiles"]
    out_ht, out_wt = plan["tensor_out_ht_tiles"], plan["tensor_out_wt_tiles"]
    core_pages_max = max(pages for _, _, pages, _ in plan["assignment"])
    cbs = [_cb(CB_SLICE_PAGES, core_pages_max, page_bytes, input_tensor.dtype, all_cores)]
    raw = int(plan["lean_raw"])
    ct = [
        CB_SLICE_PAGES,
        page_bytes,
        in_ht,
        in_wt,
        n4[1],
        out_ht,
        out_wt,
        m4[1],
        sticks,
        plan["x_page_bytes"],
        output_tensor.buffer_aligned_page_size(),
        plan["stick_bytes"],
        raw,
        int(input_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM),
        int(output_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM),
        {"": 0, "out": 1, "in": 2}[plan.get("l1own", "")],
        1 if plan["lean"] in ("dyn", "dynb") else 0xFF,
        int(plan.get("lean_stream", False)),
    ]
    ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    common = [input_tensor.buffer_address(), output_tensor.buffer_address(), plan["stick_byte_offset"]]
    pages_per_image = out_ht * out_wt
    rt = ttnn.RuntimeArgs()
    for core, start, pages, _ in plan["assignment"]:
        if plan.get("l1own"):
            # start = [(input page, output page), ...] of this owner core
            rt[core.x][core.y] = [pages] + [v for pair in start for v in pair]
            continue
        image = start // pages_per_image
        o0, o1 = image // m4[1], image % m4[1]
        th, tw = (start // out_wt) % out_ht, start % out_wt
        in_page = (
            (((b4[0] + o0) * n4[1] + b4[1] + o1) * in_ht + plan["first_input_tile_row"] + th) * in_wt
            + plan["first_input_tile_col"]
            + tw
        )
        rt[core.x][core.y] = [pages, start, in_page, o1, th, tw]
    processor, noc = _LEAN_CONFIG[plan["lean"]]
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_slice_lean.cpp"),
        core_ranges=all_cores,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=common,
        defines=plan["defines"],
        config=ttnn.DataMovementConfigDescriptor(
            processor=processor,
            noc=noc,
            noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
            if plan["lean"] in ("dyn", "dynb")
            else ttnn.NOC_MODE.DM_DEDICATED_NOC,
        ),
    )
    descriptor = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=cbs)
    return descriptor, _lean_patch_address
