# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_untilize program descriptor: two regimes, one program per call.

`row_gather` (4-byte elements: uint32, int32, float32): the output rows are split into contiguous balanced
ranges over the cores. On each core the reader gathers the 64-B face-row pieces of its rows from the TILE
input straight into row-major positions of `cb_row_block`; the writer stores the rows. No compute kernel.
A 64-B face row keeps the NoC read alignment of DRAM and L1, which is why the gather is limited to 4-byte
elements.

`tile_untilize` (bfloat16, bfloat8_b, uint16, uint8): units of block_tile_cols tiles of one tile row are
split into contiguous ranges over the cores. The reader reads whole tiles into `cb_tiles`, the compute
kernel's untilize helper writes row-major blocks into `cb_rows` (bfloat8_b unpacks to bfloat16), and the
writer stores the rows.

Both writers share g6_untilize_store.hpp, which maps each row onto the output's pages: interleaved or
sharded (legacy or ND), DRAM or L1. The input is read through a TensorAccessor in any placement.

Every block knob (core limit, block_tile_cols, buffer depth) is set here once and reaches the kernels as a
compile-time arg; the kernels derive every loop bound from those args.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
READER_KERNEL = KERNEL_DIR / "g6_untilize_reader.cpp"
WRITER_KERNEL = KERNEL_DIR / "g6_untilize_writer.cpp"
TILE_READER_KERNEL = KERNEL_DIR / "g6_untilize_tile_reader.cpp"
TILE_COMPUTE_KERNEL = KERNEL_DIR / "g6_untilize_compute.cpp"
TILE_WRITER_KERNEL = KERNEL_DIR / "g6_untilize_tile_writer.cpp"

# Block knobs. None = no cap beyond the work units and the grid.
CORE_LIMIT = None
ROW_BLOCK_DEPTH = 2
# Start each core's tile-column walk at core_idx mod block_tile_cols (gather CT switch).
BANK_STAGGER = True
# Data-movement RISCs issuing the gather: 1 = reader only (NoC0); 2 = reader on NoC0 and writer on NoC1,
# split by tile-column walk step.
GATHER_RISCS = 2
# Free L1 per core the model leaves to the op (BB-05).
L1_OP_BUDGET_BYTES = 1347776
# tile_untilize: CB depth (blocks) of cb_tiles and cb_rows, and the cap on one block's width in tiles.
TILE_BLOCK_DEPTH = 2
TILE_BLOCK_MAX_COLS = 32
# A 4-byte tensor of at most this many valid tiles takes row_gather; a larger one tile_untilize (the face-row
# gather issues one 64-B NoC read per face row, which loses to whole-tile reads + pack_untilize at scale).
GATHER_MAX_TILES = 16

CB_ROW_BLOCK = 0
CB_TILES = 0
CB_ROWS = 16

REGIME_ROW_GATHER = "row_gather"
REGIME_TILE_UNTILIZE = "tile_untilize"
REGIME_LOCAL_SHARD = "local_shard"
# Off: every sharded call takes the NoC paths above (A/B switch for the zero-copy regime).
LOCAL_SHARD = True

# Element sizes the face-row gather keeps NoC-aligned (64-B face rows).
_GATHER_DTYPES = (ttnn.uint32, ttnn.int32, ttnn.float32)
# Input dtype -> output dtype where they differ (block floats untilize to bfloat16).
OUTPUT_DTYPE = {ttnn.bfloat8_b: ttnn.bfloat16, ttnn.bfloat4_b: ttnn.bfloat16}


def output_dtype(input_dtype):
    return OUTPUT_DTYPE.get(input_dtype, input_dtype)


def _valid_tiles(input_tensor):
    shape = tuple(input_tensor.shape)
    batch = 1
    for d in shape[:-2]:
        batch *= d
    rows = shape[-2] if len(shape) >= 2 else 1
    return batch * -(-rows // 32) * -(-shape[-1] // 32)


_LEGACY_SHARDED = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


def local_shard_fits(input_tensor, output_mc) -> bool:
    """True when every core can untilize its own resident shard into its own output shard (zero copy).

    Input and output share one legacy L1 shard spec whose shards are whole tiles and tile the tensor exactly
    (no tile padding, no partial or missing shard). Then a core's input shard holds (h/32) x (w/32) tiles in
    row-major tile order, and pack_untilize of each tile row writes exactly the rows of its output shard.
    """
    in_mc = input_tensor.memory_config()
    if not LOCAL_SHARD or output_mc is None or not in_mc.is_sharded() or not output_mc.is_sharded():
        return False
    if in_mc.memory_layout not in _LEGACY_SHARDED or output_mc.memory_layout != in_mc.memory_layout:
        return False
    if in_mc.buffer_type != ttnn.BufferType.L1 or output_mc.buffer_type != ttnn.BufferType.L1:
        return False
    a, b = in_mc.shard_spec, output_mc.shard_spec
    if a is None or b is None or a.grid != b.grid or list(a.shape) != list(b.shape) or a.orientation != b.orientation:
        return False
    shape = tuple(input_tensor.shape)
    if len(shape) < 2 or shape != tuple(input_tensor.padded_shape):
        return False
    h, w = a.shape
    height = 1
    for d in shape[:-1]:
        height *= d
    if h % 32 or w % 32 or height % h or shape[-1] % w:
        return False
    return (height // h) * (shape[-1] // w) == a.grid.num_cores()


def select_regime(input_tensor, output_mc=None) -> str:
    if local_shard_fits(input_tensor, output_mc):
        return REGIME_LOCAL_SHARD
    if input_tensor.dtype in _GATHER_DTYPES and _valid_tiles(input_tensor) <= GATHER_MAX_TILES:
        return REGIME_ROW_GATHER
    return REGIME_TILE_UNTILIZE


def choose_core_rectangle(num_units, grid, core_limit=None):
    """Largest w x h rectangle with w*h <= min(units, grid, limit); ties go to w >= h, then squarest."""
    cap = min(num_units, grid.x * grid.y)
    if core_limit is not None:
        cap = min(cap, core_limit)
    cap = max(cap, 1)
    best = None
    for h in range(1, grid.y + 1):
        w = min(grid.x, cap // h)
        if w < 1:
            break
        key = (w * h, w >= h, -abs(w - h))
        if best is None or key > best[0]:
            best = (key, w, h)
    return best[1], best[2]


def _core_list(device, num_units, sub_core_grids):
    """The program's cores, in work order: a rectangle at (0,0), or the first cores of sub_core_grids."""
    if sub_core_grids is not None:
        cores = []
        for r in sub_core_grids.ranges():
            for y in range(r.start.y, r.end.y + 1):
                for x in range(r.start.x, r.end.x + 1):
                    cores.append((x, y))
        cap = max(1, min(num_units, len(cores)))
        if CORE_LIMIT is not None:
            cap = min(cap, CORE_LIMIT)
        return cores[:cap]
    grid = device.compute_with_storage_grid_size()
    rect_w, rect_h = choose_core_rectangle(num_units, grid, CORE_LIMIT)
    return [(x, y) for y in range(rect_h) for x in range(rect_w)]


def _core_range_set(cores):
    xs = {x for x, _ in cores}
    ys = {y for _, y in cores}
    if len(cores) == len(xs) * len(ys) and max(xs) - min(xs) + 1 == len(xs) and max(ys) - min(ys) + 1 == len(ys):
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(min(xs), min(ys)), ttnn.CoreCoord(max(xs), max(ys)))])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def l1_cb_budget(device):
    """Bytes the program's CBs may take: the op budget, capped by live L1 occupancy.

    The CB region starts at the L1 allocator base and buffers are allocated top-down, so the CBs must end
    below the lowest allocated L1 address (a resident sharded tensor or an L1 output can sit low).
    """
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    free = view.total_bytes_per_bank
    for block in view.block_table:
        if block.get("allocated") == "yes":
            free = min(free, int(block["address"]))
    return min(L1_OP_BUDGET_BYTES, free)


def _fit_block(tensor_tile_cols, tile_bytes, depth, budget, max_cols=None):
    """(block_tile_cols, depth): the widest block at the requested depth, else single-buffered."""
    for d in (depth, 1) if depth > 1 else (depth,):
        try:
            return derive_block_tile_cols(tensor_tile_cols, tile_bytes, d, budget, max_cols), d
        except ValueError:
            continue
    raise ValueError(f"g6_untilize: one tile column does not fit the {budget}-B free L1 (CB region)")


def derive_block_tile_cols(tensor_tile_cols, tile_bytes, depth, budget, max_cols=None):
    """Largest divisor of tensor_tile_cols (<= max_cols) whose CB at full depth fits the L1 budget.

    A divisor keeps the push quantum identical for every col block, so the CB ring never wraps
    mid-block.
    """
    top = tensor_tile_cols if max_cols is None else max(1, min(tensor_tile_cols, max_cols))
    for cols in range(top, 0, -1):
        if tensor_tile_cols % cols == 0 and depth * cols * tile_bytes <= budget:
            return cols
    raise ValueError(f"g6_untilize: one tile column at depth {depth} exceeds the {budget}-B L1 budget")


def _core_rows(core_idx, tensor_rows, num_cores):
    """Contiguous balanced range of units; the kernels receive it as runtime args."""
    base, extra = divmod(tensor_rows, num_cores)
    return core_idx * base + min(core_idx, extra), base + (1 if core_idx < extra else 0)


def _geometry(input_tensor):
    shape = tuple(input_tensor.shape)
    padded = tuple(input_tensor.padded_shape)
    rank = len(shape)
    batch = 1
    for d in shape[:-2]:
        batch *= d
    rows_per_image = shape[-2] if rank >= 2 else 1
    padded_rows = padded[-2] if rank >= 2 else 32
    tile_h, tile_w = input_tensor.tile.tile_shape
    return {
        "batch": batch,
        "rows_per_image": rows_per_image,
        "row_elems": shape[-1],
        "tile_rows_per_image": padded_rows // tile_h,
        "tensor_tile_cols": padded[-1] // tile_w,
        "valid_tile_cols": -(-shape[-1] // tile_w),
        "tile_bytes": input_tensor.tile.get_tile_size(input_tensor.dtype),
    }


def _store_ct_args(input_tensor, output_tensor, geo):
    """StoreArgs: logical H, output page rows per image, page width, pages per row, element bytes, contiguous."""
    out_padded = tuple(output_tensor.padded_shape)
    out_rows_per_image = out_padded[-2] if len(out_padded) >= 2 else 1
    elem_bytes = output_tensor.element_size()
    page_bytes = output_tensor.buffer_page_size()
    page_elems = page_bytes // elem_bytes
    pages_per_row = -(-out_padded[-1] // page_elems)
    contiguous = int(pages_per_row == 1 and out_rows_per_image == geo["rows_per_image"])
    return [geo["rows_per_image"], out_rows_per_image, page_elems, pages_per_row, elem_bytes, contiguous]


def _plan(input_tensor, sub_core_grids=None, budget=None, output_mc=None):
    geo = _geometry(input_tensor)
    regime = select_regime(input_tensor, output_mc)
    device = input_tensor.device()
    if regime == REGIME_LOCAL_SHARD:
        spec = input_tensor.memory_config().shard_spec
        cores = [(c.x, c.y) for c in ttnn.corerange_to_cores(spec.grid, row_wise=True)]
        h, w = spec.shape
        return {
            "regime": regime,
            "cores": cores,
            "num_cores": len(cores),
            "num_units": len(cores) * (h // 32),
            "tensor_rows": geo["batch"] * geo["rows_per_image"],
            "block_tile_cols": w // 32,
            "num_col_blocks": geo["valid_tile_cols"] // (w // 32),
            "buffer_depth": h // 32,  # the whole shard is resident: every tile row of it at once
            "shard_tile_rows": h // 32,
            **geo,
        }
    if budget is None:
        budget = l1_cb_budget(device)
    if regime == REGIME_ROW_GATHER:
        tensor_rows = geo["batch"] * geo["rows_per_image"]
        cores = _core_list(device, tensor_rows, sub_core_grids)
        num_cores = len(cores)
        # The gather walks the input's padded tile columns (pure-padding faces are skipped in the kernel).
        block_tile_cols, depth = _fit_block(geo["tensor_tile_cols"], geo["tile_bytes"], ROW_BLOCK_DEPTH, budget)
        max_core_rows = -(-tensor_rows // num_cores)
        max_blocks_per_core = -(-max_core_rows // 32) * (geo["tensor_tile_cols"] // block_tile_cols)
        buffer_depth = max(1, min(depth, max_blocks_per_core))
        num_units = tensor_rows
    else:
        out_tile_bytes = input_tensor.tile.get_tile_size(output_dtype(input_tensor.dtype))
        row_units = geo["batch"] * -(-geo["rows_per_image"] // 32)
        grid = device.compute_with_storage_grid_size()
        max_cores = len(_core_list(device, 1 << 30, sub_core_grids)) if sub_core_grids is not None else grid.x * grid.y
        # Split the row into col blocks only as far as needed to give every core a unit; otherwise keep blocks
        # wide (each block pays a fixed handshake + pack_untilize init cost; measured: balancing the busiest
        # core with narrower blocks loses up to 1.8x on [4,4,256,512] bf16).
        want_col_blocks = max(1, -(-max_cores // max(1, row_units)))
        width_cap = max(1, -(-geo["valid_tile_cols"] // want_col_blocks))
        block_tile_cols, buffer_depth = _fit_block(
            geo["valid_tile_cols"],
            geo["tile_bytes"] + out_tile_bytes,
            TILE_BLOCK_DEPTH,
            budget,
            min(TILE_BLOCK_MAX_COLS, width_cap),
        )
        num_units = row_units * (geo["valid_tile_cols"] // block_tile_cols)
        cores = _core_list(device, num_units, sub_core_grids)
        num_cores = len(cores)
        tensor_rows = geo["batch"] * geo["rows_per_image"]
    return {
        "regime": regime,
        "cores": cores,
        "num_cores": num_cores,
        "num_units": num_units,
        "tensor_rows": tensor_rows,
        "block_tile_cols": block_tile_cols,
        "num_col_blocks": geo["valid_tile_cols"] // block_tile_cols,
        "buffer_depth": buffer_depth,
        **geo,
    }


def describe_plan(input_tensor, sub_core_grids=None, memory_config=None) -> dict:
    """Report the plan a call on this input selects. Dispatches nothing."""
    output_mc = memory_config if memory_config is not None else input_tensor.memory_config()
    plan = _plan(input_tensor, sub_core_grids, output_mc=output_mc)
    roles = {}
    for idx, core in enumerate(plan["cores"]):
        start, count = _core_rows(idx, plan["num_units"], plan["num_cores"])
        if plan["regime"] == REGIME_LOCAL_SHARD:
            roles[core] = {"reader": None, "compute": "untilize_resident_shard", "writer": None}
        elif plan["regime"] == REGIME_ROW_GATHER:
            roles[core] = {
                "reader": "gather_row_block",
                "writer": "gather_row_block+store_row_block" if GATHER_RISCS == 2 else "store_row_block",
                "row_start": start,
                "rows": count,
            }
        else:
            roles[core] = {
                "reader": "read_tile_block",
                "compute": "untilize_block",
                "writer": "store_row_block",
                "unit_start": start,
                "units": count,
            }
    return {
        "regime": plan["regime"],
        "core_ranges": _core_range_set(plan["cores"]),
        "num_cores": plan["num_cores"],
        "block_tile_cols": plan["block_tile_cols"],
        "buffer_depth": plan["buffer_depth"],
        "roles": roles,
    }


def _per_core_args(plan, with_core_idx):
    args = []
    for idx, (x, y) in enumerate(plan["cores"]):
        start, count = _core_rows(idx, plan["num_units"], plan["num_cores"])
        args.append((ttnn.CoreCoord(x, y), [idx, start, count] if with_core_idx else [start, count]))
    return args


def _runtime_args(per_core):
    rt = ttnn.RuntimeArgs()
    for core, values in per_core:
        rt[core.x][core.y] = values
    return rt


def _build_row_gather(input_tensor, output_tensor, plan) -> ttnn.ProgramDescriptor:
    core_ranges = _core_range_set(plan["cores"])
    tile_bytes = plan["tile_bytes"]

    cb_row_block = ttnn.CBDescriptor(
        total_size=plan["block_tile_cols"] * plan["buffer_depth"] * tile_bytes,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_ROW_BLOCK, data_format=input_tensor.dtype, page_size=tile_bytes)
        ],
    )

    # Shared prefix: g6_untilize::GatherArgs reads indices 0..10 in both kernels, StoreArgs the next 6.
    gather_ct_args = [
        CB_ROW_BLOCK,
        plan["tensor_rows"],
        plan["num_cores"],
        0,  # unused (was the rectangle width; the core range is now a runtime arg)
        plan["rows_per_image"],
        plan["row_elems"],
        plan["tile_rows_per_image"],
        plan["tensor_tile_cols"],
        plan["block_tile_cols"],
        int(BANK_STAGGER),
        GATHER_RISCS,
    ] + _store_ct_args(input_tensor, output_tensor, plan)
    input_accessor_args = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    reader_ct_args = gather_ct_args + input_accessor_args
    writer_ct_args = (
        gather_ct_args + input_accessor_args + list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    )
    per_core = _per_core_args(plan, with_core_idx=True)

    reader = ttnn.KernelDescriptor(
        kernel_source=str(READER_KERNEL),
        core_ranges=core_ranges,
        compile_time_args=reader_ct_args,
        runtime_args=_runtime_args(per_core),
        common_runtime_args=[input_tensor.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(WRITER_KERNEL),
        core_ranges=core_ranges,
        compile_time_args=writer_ct_args,
        runtime_args=_runtime_args(per_core),
        common_runtime_args=[output_tensor.buffer_address(), input_tensor.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=[cb_row_block])


# Formats the unpacker only moves losslessly straight into a 32-bit DEST (UnpackToDestFp32): through srcA,
# uint8 tiles come out as zeros and 32-bit values are narrowed.
_UNPACK_TO_DEST_DTYPES = (ttnn.uint8, ttnn.uint32, ttnn.int32, ttnn.float32)


def _compute_config(input_dtype):
    config = ttnn.ComputeConfigDescriptor()
    if input_dtype in _UNPACK_TO_DEST_DTYPES:
        config.fp32_dest_acc_en = True
        modes = [ttnn.UnpackToDestMode.Default] * 64  # one entry per circular buffer (NUM_CIRCULAR_BUFFERS)
        modes[CB_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes
    return config


def _build_tile_untilize(input_tensor, output_tensor, plan) -> ttnn.ProgramDescriptor:
    core_ranges = _core_range_set(plan["cores"])
    bt = plan["block_tile_cols"]
    depth = plan["buffer_depth"]
    in_tile_bytes = plan["tile_bytes"]
    out_dtype = output_tensor.dtype
    out_tile_bytes = input_tensor.tile.get_tile_size(out_dtype)

    cb_tiles = ttnn.CBDescriptor(
        total_size=bt * depth * in_tile_bytes,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_TILES, data_format=input_tensor.dtype, page_size=in_tile_bytes)
        ],
    )
    cb_rows = ttnn.CBDescriptor(
        total_size=bt * depth * out_tile_bytes,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_ROWS, data_format=out_dtype, page_size=out_tile_bytes)
        ],
    )
    tile_ct_args = [
        CB_TILES,
        CB_ROWS,
        plan["rows_per_image"],
        plan["row_elems"],
        plan["tile_rows_per_image"],
        plan["tensor_tile_cols"],
        bt,
        plan["num_col_blocks"],
    ]
    per_core = _per_core_args(plan, with_core_idx=False)

    reader = ttnn.KernelDescriptor(
        kernel_source=str(TILE_READER_KERNEL),
        core_ranges=core_ranges,
        compile_time_args=tile_ct_args + list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()),
        runtime_args=_runtime_args(per_core),
        common_runtime_args=[input_tensor.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(TILE_WRITER_KERNEL),
        core_ranges=core_ranges,
        compile_time_args=tile_ct_args
        + _store_ct_args(input_tensor, output_tensor, plan)
        + list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()),
        runtime_args=_runtime_args(per_core),
        common_runtime_args=[output_tensor.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(TILE_COMPUTE_KERNEL),
        core_ranges=core_ranges,
        compile_time_args=[CB_TILES, CB_ROWS, bt, 0],
        runtime_args=_runtime_args([(core, [values[1]]) for core, values in per_core]),
        config=_compute_config(input_tensor.dtype),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=[cb_tiles, cb_rows])


def _shard_cbs(input_tensor, output_tensor):
    """cb_tiles on the input shard and cb_rows on the output shard, both with tile-sized pages."""
    cb_tiles = ttnn.cb_descriptor_from_sharded_tensor(CB_TILES, input_tensor)
    cb_rows = ttnn.cb_descriptor_from_sharded_tensor(CB_ROWS, output_tensor)
    out_tile_bytes = input_tensor.tile.get_tile_size(output_tensor.dtype)
    cb_rows.format_descriptors = [
        ttnn.CBFormatDescriptor(buffer_index=CB_ROWS, data_format=output_tensor.dtype, page_size=out_tile_bytes)
    ]
    return [cb_tiles, cb_rows]


def _build_local_shard(input_tensor, output_tensor, plan) -> ttnn.ProgramDescriptor:
    """One compute kernel per shard core; no data-movement kernel (input and output are the CBs)."""
    core_ranges = input_tensor.memory_config().shard_spec.grid
    bt = plan["block_tile_cols"]
    compute = ttnn.KernelDescriptor(
        kernel_source=str(TILE_COMPUTE_KERNEL),
        core_ranges=core_ranges,
        compile_time_args=[CB_TILES, CB_ROWS, bt, 1],
        runtime_args=_runtime_args([(ttnn.CoreCoord(x, y), [plan["shard_tile_rows"]]) for x, y in plan["cores"]]),
        config=_compute_config(input_tensor.dtype),
    )
    return ttnn.ProgramDescriptor(kernels=[compute], semaphores=[], cbs=_shard_cbs(input_tensor, output_tensor))


READER_IDX, WRITER_IDX = 0, 1

# Built once per program-shaping key; a hit only rewrites the buffer addresses (BB-07).
_DESCRIPTOR_CACHE: dict = {}


def _device_key(device):
    try:
        return device.id()
    except (AttributeError, TypeError):
        return id(device)


def _knob_key():
    """Every module knob that shapes the program. Read at call time, so a tuned knob reaches the cache key."""
    return (
        CORE_LIMIT,
        ROW_BLOCK_DEPTH,
        BANK_STAGGER,
        GATHER_RISCS,
        L1_OP_BUDGET_BYTES,
        TILE_BLOCK_DEPTH,
        TILE_BLOCK_MAX_COLS,
        GATHER_MAX_TILES,
        LOCAL_SHARD,
    )


def _crs_key(crs):
    if crs is None:
        return None
    return tuple((r.start.x, r.start.y, r.end.x, r.end.y) for r in crs.ranges())


_PLAN_CACHE: dict = {}


def get_program_descriptor(input_tensor, output_tensor, sub_core_grids=None) -> ttnn.ProgramDescriptor:
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    static_key = (
        tuple(input_tensor.shape),
        tuple(input_tensor.padded_shape),
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        tuple(output_tensor.padded_shape),
        output_tensor.dtype,
        str(output_tensor.memory_config()),
        _crs_key(sub_core_grids),
        select_regime(input_tensor, output_tensor.memory_config()),
        _device_key(device),
        grid.x,
        grid.y,
        *_knob_key(),
    )
    # The plan depends on live L1 occupancy (the CB budget), so its block shape is part of the key.
    budget = l1_cb_budget(device)
    plan = _PLAN_CACHE.get((static_key, budget))
    if plan is None:
        plan = _plan(input_tensor, sub_core_grids, budget, output_tensor.memory_config())
        _PLAN_CACHE[(static_key, budget)] = plan
    key = (static_key, plan["block_tile_cols"], plan["buffer_depth"])
    descriptor = _DESCRIPTOR_CACHE.get(key)
    if descriptor is None:
        build = {
            REGIME_ROW_GATHER: _build_row_gather,
            REGIME_TILE_UNTILIZE: _build_tile_untilize,
            REGIME_LOCAL_SHARD: _build_local_shard,
        }[plan["regime"]]
        descriptor = build(input_tensor, output_tensor, plan)
        _DESCRIPTOR_CACHE[key] = descriptor
        return descriptor
    if plan["regime"] == REGIME_LOCAL_SHARD:
        # The shard CBs carry the buffers: rebind them to this call's tensors.
        cbs = descriptor.cbs
        for i, fresh in enumerate(_shard_cbs(input_tensor, output_tensor)):
            cbs[i].set_buffer_from_cb(fresh)
        return descriptor
    # Elements of descriptor.kernels alias the stored C++ descriptors, so these writes persist.
    kernels = descriptor.kernels
    kernels[READER_IDX].common_runtime_args[0] = input_tensor.buffer_address()
    kernels[WRITER_IDX].common_runtime_args[0] = output_tensor.buffer_address()
    if len(kernels[WRITER_IDX].common_runtime_args) > 1:
        kernels[WRITER_IDX].common_runtime_args[1] = input_tensor.buffer_address()
    return descriptor
