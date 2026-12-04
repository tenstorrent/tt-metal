# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_sharded_to_interleaved — ProgramDescriptor (regime ``owner_writes``).

Each core holding shard k writes its resident shard rectangle straight from L1
(zero-copy CB ``cb_input_shard`` on the input's shard buffer) to the interleaved
output pages. One NoC crossing per tile, no reader, no compute kernel.

Knobs (single source of truth, see ``Knobs``):
  * ``blocks_per_shard`` — number of store blocks per write lane (Phase 0: 1 =
    the whole resident shard is one block). Block rows derive from it.
  * ``writer_lanes``     — 1: one writer (BRISC / NoC1); 2: the shard rectangle
    is split between a BRISC/NoC1 and an NCRISC/NoC0 instance of the same
    kernel (catalog ``split_reader``). Phase 0: 1.

The descriptor is built once per cache key and patched per call (output
address common RT arg + the shard CB's buffer binding), with
``custom_program_hash`` set from the key (BB-07).
"""

from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
WRITER_KERNEL = str(KERNEL_DIR / "g6_sharded_to_interleaved_writer.cpp")
CONVERT_KERNEL = str(KERNEL_DIR / "g6_sharded_to_interleaved_convert.cpp")

TILE = 32
CB_INPUT_SHARD = 0  # the resident input shard (zero-copy, globally allocated on the input buffer)
CB_CONVERTED = 16  # output_dtype path only: the shard repacked in the output format (compute -> writer)

REGIME = "owner_writes"


@dataclass(frozen=True)
class Knobs:
    blocks_per_shard: int = 1
    writer_lanes: int = 1
    # NoC per lane (lane 0 = BRISC, lane 1 = NCRISC). Default = the Writer/Reader config defaults
    # (BRISC/NoC1, NCRISC/NoC0) -> byte-identical to the Phase 0 kernels. Catalog ``noc_placement``.
    lane_nocs: tuple = (1, 0)
    # Rotate each lane's walk so its first write lands on a different output bank than its
    # neighbours' (catalog ``bank_stagger``). Host-derived start slot per lane:
    #   (first_page // num_output_banks) % lane_slots
    # Lanes whose first pages share a bank (first_page % banks equal) differ in first_page // banks,
    # so they start on different slots. False -> start slot 0 (Phase 0 walk).
    bank_stagger: bool = False
    # One RISC writes on BOTH NoCs (DM_DYNAMIC_NOC, alternate per page): the second NoC's link
    # capacity without a second kernel instance (whose dispatch cost shows up in trace replay).
    dual_noc: bool = False
    # No per-core (unique) RT args: each core derives its shard index from its logical coordinate and
    # the shard grid's ranges (common RT args) and computes its lane geometry on device. Per-call
    # dispatch writes unique RT args core by core, so this trims launch cost on wide grids.
    # With two lanes each instance derives its own half (CT lane id). The host falls back to
    # per-core args when the core-order formula does not
    # reproduce the allocator's (see _derived_ranges). False -> Phase 0 per-core RT args.
    derive_core_args: bool = False


DEFAULT_KNOBS = Knobs()

# Refinement 3: whether the auto plans drop per-core RT args (see Knobs.derive_core_args).
DERIVE_CORE_ARGS = True
AUTO_DEFAULT_KNOBS = Knobs(derive_core_args=DERIVE_CORE_ARGS)

# Plan for an L1-interleaved output (Refinement 2). L1 pages spread over every worker core's bank,
# so the writes are all-to-all across the grid and congest one NoC's links: splitting them over both
# NoCs (dual_noc) and de-clustering the banks the cores hit at each step (bank_stagger) pays.
# Measured on p1 (103 cores, bf8b -> L1): 1939 -> 1289 ns kernel, replay 5931 -> 5882 ns/op.
# A DRAM output stays on DEFAULT_KNOBS: its 8 edge banks are reached best on NoC1 alone (NoC0 doubles
# p2's kernel time) and dual_noc there costs ~+2.7% replay with a flat kernel.
# DM_DYNAMIC_NOC carries a fixed launch cost (~25-40 ns FW / replay), so the plan only pays once the
# grid injects enough pages to congest one NoC: p1 (1030 pages) wins, p2 -> L1 (160 pages) is a
# flat kernel (987 -> 974 ns) and +1.5% replay, so it stays on DEFAULT_KNOBS.
L1_OUTPUT_KNOBS = Knobs(bank_stagger=True, dual_noc=True, derive_core_args=DERIVE_CORE_ARGS)
L1_OUTPUT_MIN_PAGES = 512


# output_dtype path: one writer lane (the single consumer of cb_converted), shard-grid-derived args.
CONVERT_KNOBS = Knobs(derive_core_args=DERIVE_CORE_ARGS)

# ROW_MAJOR input (Refinement 4): one small segment write per shard row, so the store is bound by the
# RISC's per-write issue cost, not by NoC bandwidth: a second write lane (NCRISC on NoC0, the other
# half of each shard's rows, derived on device) nearly halves it, while dual_noc's per-write NoC
# switch costs more than it buys. Measured, group_norm block-sharded (1,1,2048,640) 64 cores -> L1:
# lanes2 6456 ns vs one lane 8863 ns vs one lane + dual_noc/stagger (the L1 plan) 15066 ns; native
# 9822 ns. -> DRAM: 16806 vs 18430 ns; native 18803 ns.
ROW_MAJOR_KNOBS = Knobs(writer_lanes=2, derive_core_args=DERIVE_CORE_ARGS)


def select_knobs(output_buffer_type, num_pages, row_major=False):
    """Host predicate: the plan for this call (reported via last_plan(), part of the cache key)."""
    if row_major:
        return ROW_MAJOR_KNOBS
    if output_buffer_type == ttnn.BufferType.L1 and num_pages >= L1_OUTPUT_MIN_PAGES:
        return L1_OUTPUT_KNOBS
    return AUTO_DEFAULT_KNOBS


# lane index -> data-movement processor (lane 0 = BRISC, lane 1 = NCRISC); NoC from Knobs.lane_nocs
_LANE_PROCESSORS = (ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1)
_NOCS = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)


def _lane_config(lane, knobs):
    mode = ttnn.NOC_MODE.DM_DYNAMIC_NOC if knobs.dual_noc else ttnn.NOC_MODE.DM_DEDICATED_NOC
    return ttnn.DataMovementConfigDescriptor(
        processor=_LANE_PROCESSORS[lane], noc=_NOCS[knobs.lane_nocs[lane]], noc_mode=mode
    )


_SCHEME_CODE = {
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED: 0,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED: 1,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED: 2,
}
SCHEME_HEIGHT, SCHEME_WIDTH, SCHEME_BLOCK = 0, 1, 2


def shard_geometry(input_tensor):
    """Unit-level geometry of the input (Refinement 4: TILE or ROW_MAJOR, height/width/block).

    A *unit* is the input's page grain along each axis:
      * TILE      : rows and cols count tiles of the padded shape; one unit = one tile page.
      * ROW_MAJOR : rows count sticks (logical rows), cols count elements; a shard row is one
                    input page (a stick of shard-width elements) and lands as ONE contiguous
                    segment of an output page (= one logical row: the width padding is dropped).
    ``tensor_cols`` is the extent that is written (logical width for ROW_MAJOR), while the shard
    count along the width follows the input's page layout (padded width).
    """
    padded = tuple(input_tensor.padded_shape)
    logical = tuple(input_tensor.shape)
    spec = input_tensor.memory_config().shard_spec
    rm = input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT
    rows = 1
    for d in padded[:-1]:
        rows *= d
    if rm:
        tensor_rows, tensor_cols, padded_cols = rows, logical[-1], padded[-1]
        shard_rows, shard_cols = spec.shape[0], spec.shape[1]
    else:
        tensor_rows, tensor_cols = rows // TILE, padded[-1] // TILE
        padded_cols = tensor_cols
        shard_rows, shard_cols = spec.shape[0] // TILE, spec.shape[1] // TILE
    scheme = _SCHEME_CODE[input_tensor.memory_config().memory_layout]
    n_shard_rows = 1 if scheme == SCHEME_WIDTH else -(-tensor_rows // shard_rows)
    n_shard_cols = 1 if scheme == SCHEME_HEIGHT else -(-padded_cols // shard_cols)
    num_shards = n_shard_rows * n_shard_cols
    row_wise = spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
    return dict(
        rm=rm,
        scheme=scheme,
        height=scheme == SCHEME_HEIGHT,
        tensor_row_tiles=tensor_rows,  # units (tiles or sticks)
        tensor_col_tiles=tensor_cols,  # units (tiles or elements), written extent
        shard_row_tiles=shard_rows,
        shard_col_tiles=shard_cols,
        n_shard_rows=n_shard_rows,
        n_shard_cols=n_shard_cols,
        num_shards=num_shards,
        grid=spec.grid,
        row_wise=row_wise,
        elem_bytes=(input_tensor.element_size() if rm else 0),
    )


def _shard_rect(geo, i, j):
    """(row0, col0, rows, cols) in units of shard (i, j) (shard row i, shard column j), clamped."""
    row0 = i * geo["shard_row_tiles"]
    col0 = j * geo["shard_col_tiles"]
    rows = max(0, min(geo["shard_row_tiles"], geo["tensor_row_tiles"] - row0))
    cols = max(0, min(geo["shard_col_tiles"], geo["tensor_col_tiles"] - col0))
    return row0, col0, rows, cols


def _core_shards(geo, cores):
    """core -> (i, j) shard coordinates, in the allocator's placement.

    Height / width: shard k (k-th core of the grid walked row- or column-wise) is (k, 0) / (0, k).
    Block: the shard grid maps onto the bounding box of the (single-range) core grid, shard row i
    along y for a ROW_MAJOR orientation (along x for COL_MAJOR)."""
    out = {}
    if geo["scheme"] == SCHEME_BLOCK:
        box = geo["grid"].bounding_box()
        x0, y0 = box.start.x, box.start.y
        for c in cores:
            dx, dy = c.x - x0, c.y - y0
            i, j = (dy, dx) if geo["row_wise"] else (dx, dy)
            if i < geo["n_shard_rows"] and j < geo["n_shard_cols"]:
                out[(c.x, c.y)] = (i, j)
        return out
    for k, c in enumerate(cores):
        if k < geo["num_shards"]:
            out[(c.x, c.y)] = (k, 0) if geo["height"] else (0, k)
    return out


def _split(n, parts):
    """Split n into `parts` contiguous chunks -> list of (offset, length)."""
    base, rem = divmod(n, parts)
    out, off = [], 0
    for i in range(parts):
        ln = base + (1 if i < rem else 0)
        out.append((off, ln))
        off += ln
    return out


def _lane_rects(rows, cols, lanes):
    """Disjoint sub-rectangles (r_off, c_off, rows, cols) of a walk rectangle, one per lane.

    Split along rows when there are enough rows, else along columns."""
    if lanes == 1:
        return [(0, 0, rows, cols)]
    if rows >= lanes:
        return [(off, 0, ln, cols) for off, ln in _split(rows, lanes)]
    return [(0, off, rows, ln) for off, ln in _split(cols, lanes)]


def _walk(geo, rect, out_page_size):
    """Write walk of a shard rectangle: (first_page, walk_cols, page_row_stride, dst_offset, seg_bytes).

    TILE: one full page per unit, pages row-major over the tile grid. ROW_MAJOR: one segment per
    shard row (walk_cols = 1) at byte offset col0 * elem of page row0 + r."""
    row0, col0, rows, cols = rect
    if geo["rm"]:
        return row0, 1, 1, col0 * geo["elem_bytes"], cols * geo["elem_bytes"]
    return row0 * geo["tensor_col_tiles"] + col0, cols, geo["tensor_col_tiles"], 0, out_page_size


def _lane_rt_args(geo, rect, knobs, num_banks, out_page_size, src_row_bytes, in_slot_bytes):
    """RT args [num_blocks, block_rows, walk_cols, total_rows, first_page, src_offset_bytes, start_slot,
    dst_offset, seg_bytes] of one lane (sub-rectangle r_off, c_off, rows x walk_cols of a shard walk)."""
    first_page, page_row_stride, dst_offset, seg_bytes, r_off, c_off, rows, cols = rect
    if rows == 0 or cols == 0 or seg_bytes == 0:
        return [0] * 9
    block_rows = -(-rows // knobs.blocks_per_shard)
    num_blocks = -(-rows // block_rows)
    lane_first = first_page + r_off * page_row_stride + c_off
    src_offset = r_off * src_row_bytes + c_off * in_slot_bytes
    start_slot = (lane_first // num_banks) % (rows * cols) if knobs.bank_stagger else 0
    return [num_blocks, block_rows, cols, rows, lane_first, src_offset, start_slot, dst_offset, seg_bytes]


def _derived_ranges(geo, cores, knobs):
    """Common RT-arg tail [num_ranges, (x0, y0, x1, y1, k_base)*] for derive_core_args, or None.

    None when the mode is off or the kernel's coordinate -> shard formula does not reproduce the
    allocator's shard -> core order (then the per-core RT args are used). With two lanes each kernel
    instance derives its own sub-rectangle of the shard (the same split as ``_lane_rects``).
    Block sharding derives (i, j) from the offset in the grid's bounding box (one range)."""
    if not knobs.derive_core_args:
        return None
    if geo["scheme"] == SCHEME_BLOCK:
        ranges = list(geo["grid"].ranges())
        if len(ranges) != 1:
            return None
        r = ranges[0]
        return [1, r.start.x, r.start.y, r.end.x, r.end.y, 0]
    tail, k_base, derived = [0], 0, {}
    for r in geo["grid"].ranges():
        x0, y0, x1, y1 = r.start.x, r.start.y, r.end.x, r.end.y
        w, h = x1 - x0 + 1, y1 - y0 + 1
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                if (x, y) in derived:
                    return None  # overlapping ranges: first-match lookup would be ambiguous
                derived[(x, y)] = k_base + ((y - y0) * w + (x - x0) if geo["row_wise"] else (x - x0) * h + (y - y0))
        tail += [x0, y0, x1, y1, k_base]
        tail[0] += 1
        k_base += w * h
    if any(derived.get((c.x, c.y)) != k for k, c in enumerate(cores)):
        return None
    return tail


def _convert_fp32_dest(in_dtype, out_dtype):
    """DEST format of the convert path, chosen to reproduce ttnn's own conversion bit for bit:
    a bfloat16 output is the TRUNCATED value (the unpacker's fp32 -> fp16b DEST path), every other
    output is packed from a full-precision fp32 DEST (block-float exponents from the fp32 value)."""
    if out_dtype == ttnn.bfloat16:
        return False
    return in_dtype == ttnn.float32 or out_dtype == ttnn.float32


def build_program_descriptor(input_tensor, output_tensor, knobs: Knobs = DEFAULT_KNOBS):
    """Build the cacheable parts of the program: kernels (with per-core RT args) and extra CBs.

    Returns (kernel_descriptors, plan). The shard CB is bound per call
    (``bind_call``) because it carries the input buffer pointer.

    When the output dtype differs from the input's (``output_dtype``; TILE only) a compute kernel
    converts the resident shard tile by tile (unpack -> DEST -> pack in the output format) into
    ``cb_converted`` and the writer stores from there; otherwise the writer stores straight from the
    zero-copy shard (no compute kernel)."""
    assert knobs.writer_lanes in (1, 2), "writer_lanes must be 1 or 2"
    assert len(knobs.lane_nocs) == 2 and all(n in (0, 1) for n in knobs.lane_nocs)
    assert knobs.blocks_per_shard >= 1
    geo = shard_geometry(input_tensor)
    assert geo["tensor_row_tiles"] * max(geo["tensor_col_tiles"], 1) < 2**32
    convert = output_tensor.dtype != input_tensor.dtype
    assert not (convert and geo["rm"]), "output_dtype conversion is TILE only"

    grid = geo["grid"]
    # The allocator's own shard -> core order (buffer.cpp): ranges in set order, each walked
    # row- or column-wise. Height/width: shard k lives on core k.
    cores = ttnn.corerange_to_cores(grid, row_wise=geo["row_wise"])
    core_shard = _core_shards(geo, cores)
    assert len(core_shard) == geo["num_shards"], "more shards than shard-grid cores"

    out_buffer_type = output_tensor.memory_config().buffer_type
    num_banks = ttnn.get_memory_view(output_tensor.device(), out_buffer_type).num_banks
    common_tail = _derived_ranges(geo, cores, knobs)
    derive = common_tail is not None

    out_page_size = output_tensor.buffer_page_size()
    out_aligned_page_size = output_tensor.buffer_aligned_page_size()
    shard_slots = geo["shard_row_tiles"] * (1 if geo["rm"] else geo["shard_col_tiles"])
    if convert:
        in_slot_bytes = out_page_size  # cb_converted holds the shard in the output format, densely
    else:
        in_slot_bytes = input_tensor.buffer_aligned_page_size()
    src_row_bytes = in_slot_bytes if geo["rm"] else geo["shard_col_tiles"] * in_slot_bytes
    src_cb = CB_CONVERTED if convert else CB_INPUT_SHARD
    ct_args = [
        src_cb,
        geo["shard_col_tiles"],
        geo["tensor_col_tiles"],
        out_aligned_page_size,
        in_slot_bytes,
        int(knobs.dual_noc),
    ]
    ct_args.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    ct_args.extend(
        [
            int(derive),
            geo["scheme"],
            geo["shard_row_tiles"],
            geo["tensor_row_tiles"],
            geo["num_shards"],
            num_banks,
            knobs.blocks_per_shard,
            int(knobs.bank_stagger),
            int(geo["row_wise"]),
            int(geo["rm"]),
            geo["elem_bytes"],
            src_row_bytes,
            out_page_size,
            geo["n_shard_rows"],
            geo["n_shard_cols"],
            int(convert),
            CB_INPUT_SHARD,
            shard_slots,
        ]
    )

    lane_rt = [ttnn.RuntimeArgs() for _ in range(knobs.writer_lanes)]
    if not derive:
        for core in cores:
            ij = core_shard.get((core.x, core.y))
            if ij is None:
                for lane in range(knobs.writer_lanes):
                    lane_rt[lane][core.x][core.y] = [0] * 9
                continue
            rect = _shard_rect(geo, *ij)
            first_page, walk_cols, page_row_stride, dst_offset, seg_bytes = _walk(geo, rect, out_page_size)
            rows = rect[2] if rect[3] > 0 else 0
            for lane, (r_off, c_off, lr, lc) in enumerate(_lane_rects(rows, walk_cols, knobs.writer_lanes)):
                lane_rt[lane][core.x][core.y] = _lane_rt_args(
                    geo,
                    (first_page, page_row_stride, dst_offset, seg_bytes, r_off, c_off, lr, lc),
                    knobs,
                    num_banks,
                    out_page_size,
                    src_row_bytes,
                    in_slot_bytes,
                )

    kernels = []
    for lane in range(knobs.writer_lanes):
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=WRITER_KERNEL,
                core_ranges=grid,
                compile_time_args=ct_args + [knobs.writer_lanes, lane],
                runtime_args=lane_rt[lane],
                common_runtime_args=[output_tensor.buffer_address()] + (common_tail or []),
                config=_lane_config(lane, knobs),
            )
        )
    extra_cbs = []
    if convert:
        assert knobs.writer_lanes == 1, "the convert path has one writer lane (single cb_converted consumer)"
        assert not knobs.bank_stagger, "the convert path streams in slot order (no stagger rotation)"
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=CONVERT_KERNEL,
                core_ranges=grid,
                compile_time_args=[CB_INPUT_SHARD, CB_CONVERTED, shard_slots],
                runtime_args=[],
                config=ttnn.ComputeConfigDescriptor(
                    fp32_dest_acc_en=_convert_fp32_dest(input_tensor.dtype, output_tensor.dtype),
                ),
            )
        )
        extra_cbs.append(
            ttnn.CBDescriptor(
                total_size=shard_slots * out_page_size,
                core_ranges=grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_CONVERTED, data_format=output_tensor.dtype, page_size=out_page_size
                    )
                ],
            )
        )

    plan = {
        "regime": REGIME,
        "layout": "row_major" if geo["rm"] else "tile",
        "scheme": ("height", "width", "block")[geo["scheme"]],
        "convert": convert,
        "num_shards": geo["num_shards"],
        "grid_cores": len(cores),
        "writer_lanes": knobs.writer_lanes,
        "blocks_per_shard": knobs.blocks_per_shard,
        "lane_nocs": tuple(knobs.lane_nocs[: knobs.writer_lanes]),
        "bank_stagger": knobs.bank_stagger,
        "dual_noc": knobs.dual_noc,
        "derive_core_args": derive,
        "common_tail": common_tail or [],
        "extra_cbs": extra_cbs,
        "knobs": knobs,
    }
    return kernels, plan


def bind_call(kernels, input_tensor, output_tensor, program_hash, common_tail=(), extra_cbs=(), writer_lanes=None):
    """Per-call patch of a cached build: output address + the shard CB on the current input.

    Only the output address changes per call; ``common_tail`` (the derive_core_args shard-grid
    ranges) is part of the cached build."""
    out_addr = output_tensor.buffer_address()
    for kd in kernels[: len(kernels) if writer_lanes is None else writer_lanes]:
        kd.common_runtime_args = [out_addr] + list(common_tail)
    cb_input_shard = ttnn.cb_descriptor_from_sharded_tensor(CB_INPUT_SHARD, input_tensor)
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb_input_shard] + list(extra_cbs))
    desc.custom_program_hash = program_hash
    return desc


def core_roles(input_tensor):
    """BB-21: core -> role ('writer' for shard cores, 'idle' for grid cores without a shard)."""
    geo = shard_geometry(input_tensor)
    cores = ttnn.corerange_to_cores(geo["grid"], row_wise=geo["row_wise"])
    owners = _core_shards(geo, cores)
    return {(c.x, c.y): ("writer" if (c.x, c.y) in owners else "idle") for c in cores}
