# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_slice: x[b_0:e_0:s_0, ..., b_{r-1}:e_{r-1}:s_{r-1}] as one data-movement program.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate().
The taggers read one scenario dict (the form eval/golden_tests/g6_slice/feature_spec.py
uses); validate() builds that dict from the call.

Design: op_design.md. The output pages are split over the grid in contiguous ranges; each
core moves its range in blocks of `block_pages` pages through one CB (reader on NoC0, writer
on NoC1). No compute kernel: every byte of out is a byte of x moved by the NoC.
"""

from __future__ import annotations

import math
import os

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .g6_slice_program_descriptor import create_program_descriptor

TILE = 32
RANK = 4  # every kernel sees the op as rank 4 (left-padded with size-1 / begin-0 dims)

# --- Blocking knobs (read at call time so a test can override them) -----------------------
# Overlap lamp of op_design.md, measured on BH (110 cores, p1 = case 703): 32-page blocks start the
# writer sooner and run 1.5 % faster than the L1-filling 329 (2534 vs 2573 us); 16..32 is the
# optimum on cases 795 and 1112 too. The L1 budget still clamps it; None -> the L1 bound alone.
BLOCK_PAGES_CAP = 32
# stick_copy (ROW_MAJOR): sticks are 20 B - 17 KB, so its block is sized in bytes, not pages
# (sticks per block = cap // slot bytes, >= 1). Measured on BH, one session, 4K..64K + L1 bound: 16 KB
# is best or tied on c714 (5120-B sticks, 101.4 us vs 103.8 at 64K), 64-B sticks (558 vs 594 us) and
# c713. None -> the L1 bound alone.
STICK_BLOCK_BYTES_CAP = 16 * 1024
CB_DEPTH = 2  # blocks resident in cb_slice_pages: fetch of k+1 overlaps store of k
MAX_CORES = int(os.environ["G6L_MAX_CORES"]) if os.environ.get("G6L_MAX_CORES") else None  # lean_tiny: env override
# --- Refinement 3 perf levers (master.md); each default is the byte-identical plain path -----------
# trid_double_issue: blocks the reader keeps in flight under per-transaction-id barriers (0 = one full
# barrier per block). cb_slice_pages deepens to READ_TRIDS + 1 blocks so the writer keeps one block.
# Not applied to col_realign (its right-column scratch holds one block) or where a block's reads would
# exceed the NoC's per-id counter.
READ_TRIDS = 0
# bank_stagger: core k issues (and stores) each block starting at page (k * stride) % block_pages, so
# cores whose ranges line up on the DRAM banks spread their requests over banks. 0 = off.
BANK_STAGGER_STRIDE = 0
# noc_placement: core ordering of the contiguous ranges (row-major or column-major over the grid) and
# the NoC of each stream (False: reader NoC0 / writer NoC1, the defaults; True: swapped).
SPLIT_ROW_WISE = True
SWAP_NOCS = False
# --- Refinement 5 perf lever (master.md read_coalescing, "bank affinity"); default = the plain path ------
# bank_affinity: order the output pages bank-major (bank 0's pages 0, B, 2B, ..., then bank 1's, ...) and
# split THAT order over the cores in the same per-core counts, so each core stores (and, when the input page
# sits on the output page's bank, reads) one DRAM bank for its whole range — at most two banks where its
# range crosses a bank boundary. Applies to DRAM-interleaved tile programs with host-list begins.
# Measured on 703 (BH, 110 cores, same session): contiguous 2539 us; affinity 3334 us at its best setting
# (spread cores, per-page transfers), 4831 us with grouped cores; deeper CB / trids / smaller blocks
# 3236-3570 us. A structural loss on this board, so off; the knob stays live (Refinement 5 outcome).
BANK_AFFINITY = False
# With bank_affinity, whole-page programs fetch / store a run of consecutive slots of one bank as one NoC
# transfer (up to a block): the writer's run is the whole block, the reader's ends at a tile-row change.
# Measured on 703 (BH, 1350 MHz): with spread cores 3722 us coalesced vs 3334 us per page -> off.
AFFINE_COALESCE = False
# With bank_affinity, how the bank-major ranges map onto the grid: True interleaves the bank groups over the
# split's core order (core position k takes the ranges of bank ~k % B, so neighbouring cores serve
# different banks); False keeps them on consecutive cores (each bank's group is one contiguous grid region).
AFFINE_SPREAD_CORES = True
# Stage zones (G6_ZONE in g6_slice_runs.hpp): off in the default (timed) build, on for a breakdown.
# Env G6_SLICE_ZONES=1 turns them on too. G6_SLICE_DEFINES="A=1,B" adds kernel defines (ablation only).
ZONES = False
# --- lean_tiny experiment knobs (env, read per process) ----------------------------------------------------
# G6L_WHOLE=1: whole_page routing - a TILE slice whose row AND column begins are tile-aligned copies whole
#   tiles (page_copy, no narrow-last-column runs); rows/cols past the logical end land in output padding.
# G6L_LEAN=<mode>: cores holding <= G6L_LEAN_MAX pages run ONE fused kernel (read -> barrier -> write ->
#   barrier, no CB handshake, no second kernel). mode: nc0 (NCRISC/NoC0), nc1, br0 (BRISC/NoC0), br1. off = "".
# G6L_RAW=1: the lean kernel computes bank addresses by hand (no TensorAccessor).
WHOLE_PAGE = os.environ.get("G6L_WHOLE", "0") == "1"
LEAN_MODE = os.environ.get("G6L_LEAN", "")
LEAN_MAX_PAGES = int(os.environ.get("G6L_LEAN_MAX", "8"))
LEAN_RAW = os.environ.get("G6L_RAW", "0") == "1"
# G6L_L1OWN=out|in: L1-interleaved page_copy with <= one page per L1 bank: run each page on the core that OWNS
#   its output page (out: read straight into the output page, no write) or its input page (in: write straight
#   from the input page, no read). One NoC hop instead of two.
L1OWN = os.environ.get("G6L_L1OWN", "")
# G6L_STREAM=1: multi-page lean cores store page k as soon as its read lands (per-page transaction ids).
LEAN_STREAM = os.environ.get("G6L_STREAM", "0") == "1"
# G6L_LEAN=auto: <= LEAN_AUTO_ONE_NOC cores -> nc0 (everything on NoC0); more cores -> dyn (writes on NoC1).
LEAN_AUTO_ONE_NOC = int(os.environ.get("G6L_AUTO_CORES", "2"))
_L1_OWNER = {}


def _l1_owner_cores(input_tensor):
    """Interleaved L1 page q sits on bank q % num_banks; returns [logical core of bank slot k] (k = q % nb)."""
    device = input_tensor.device()
    if device.id() not in _L1_OWNER:
        nb = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
        addr = input_tensor.buffer_address()
        pages = [p for p in ttnn._ttnn.reports.get_buffer_pages(device) if p.address == addr]
        table = {}
        for p in pages:
            table.setdefault(p.page_index % nb, (p.core_x, p.core_y))
        _L1_OWNER[device.id()] = [table.get(k) for k in range(nb)]
    return _L1_OWNER[device.id()]


def _kernel_defines():
    defines = []
    if ZONES or os.environ.get("G6_SLICE_ZONES") == "1":
        defines.append(("G6_ZONES", "1"))
    for item in filter(None, os.environ.get("G6_SLICE_DEFINES", "").split(",")):
        name, _, value = item.partition("=")
        defines.append((name, value or "1"))
    return defines


NOC_MAX_TRANSACTION_ID = 15
NOC_MAX_TRANSACTION_ID_COUNT = 255
MAX_RUNS_PER_PAGE = 8  # g6_slice::MAX_RUNS: reads one output page can issue in row_runs
L1_BUDGET_BYTES = 1347776  # BB-05: what the model leaves to the op on every core

CB_ALLOC_ALIGN_BYTES = 64  # per-CB allocation alignment charged against the budget
# stick_copy staging slots: a stick lands at its source offset mod this (DRAM read alignment, BH 64 B;
# a multiple of every NoC read/write alignment), so a slot is a multiple of it plus one alignment of slack.
STICK_SLOT_ALIGN_BYTES = 64


# ---------------------------------------------------------------------------
# Scenario helpers
# ---------------------------------------------------------------------------


def _normalize(size, begin, end, step):
    """PyTorch slice normalization of one dim -> (begin, extent)."""
    if begin < 0:
        begin += size
    if end < 0:
        end += size
    begin = min(max(begin, 0), size)
    end = min(max(end, begin), size)
    return begin, (end - begin + step - 1) // step


def _normalized_begins(scenario):
    if scenario["begins_source"] == "device_tensor":
        return [0] * len(scenario["shape"])
    return [_normalize(n, b, b, 1)[0] for n, b in zip(scenario["shape"], scenario["starts"])]


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


def tag_memory_config(inputs, axes):
    return inputs[0]["memory"]


def tag_alignment(inputs, axes):
    scenario = inputs[0]
    begins = _normalized_begins(scenario)
    out_shape = scenario["out_shape"]
    if begins[-1] % TILE or out_shape[-1] % TILE:
        return "w_non_aligned"
    if begins[-2] % TILE or out_shape[-2] % TILE:
        return "h_non_aligned"
    return "tile_aligned"


def tag_rank(inputs, axes):
    return len(inputs[0]["shape"])


def tag_begins_source(inputs, axes):
    return inputs[0]["begins_source"]


def tag_step_mode(inputs, axes):
    steps = inputs[0]["steps"]
    return "unit_step" if steps is None or all(s == 1 for s in steps) else "strided"


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
    "memory_config": tag_memory_config,
    "alignment": tag_alignment,
    "rank": tag_rank,
    "begins_source": tag_begins_source,
    "step_mode": tag_step_mode,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.bfloat8_b, ttnn.bfloat4_b],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    "memory_config": ["dram_interleaved", "l1_interleaved", "l1_width_sharded"],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
    "rank": [2, 3, 4],
    "begins_source": ["host_list", "device_tensor"],
    "step_mode": ["unit_step"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = [
    # A width-sharded ROW_MAJOR tensor's page is one shard-width row segment, not a stick: shard_gather is
    # built on the tile walk only. No production case is ROW_MAJOR width-sharded.
    {"memory_config": "l1_width_sharded", "layout": ttnn.ROW_MAJOR_LAYOUT},
    # Block formats share one exponent per 16-element face row: a column begin or width that is not a
    # multiple of 32 would split or re-pair those groups (requantizing). Rows move natively (block_rows).
    # No production case has a block-format w_non_aligned slice.
    {"dtype": ttnn.bfloat8_b, "alignment": "w_non_aligned"},
    {"dtype": ttnn.bfloat4_b, "alignment": "w_non_aligned"},
]


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _memory(tensor):
    mc = tensor.memory_config()
    if mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        return "l1_width_sharded"
    if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return "l1_interleaved" if mc.buffer_type == ttnn.BufferType.L1 else "dram_interleaved"
    return str(mc.memory_layout)


def _check_begins_tensor(name, tensor, rank):
    if tensor.dtype != ttnn.uint32 or tuple(int(d) for d in tensor.shape) != (rank,):
        raise ValueError(
            f"g6_slice: {name} tensor must be uint32 of shape ({rank},), got {tensor.dtype} {tuple(tensor.shape)}"
        )


def _structural_checks(input_tensor, starts, ends, steps, slice_dim, num_devices):
    """ValueError for malformed calls; returns (scenario, begins, out_shape)."""
    if not ttnn.is_tensor_storage_on_device(input_tensor):
        raise ValueError("g6_slice: input_tensor must be on device")
    shape = tuple(int(d) for d in input_tensor.shape)
    rank = len(shape)
    if rank < 2 or rank > 4:
        raise ValueError(f"g6_slice: rank must be 2 to 4, got {rank}")

    starts_is_tensor = isinstance(starts, ttnn.Tensor)
    ends_is_tensor = isinstance(ends, ttnn.Tensor)
    if starts_is_tensor != ends_is_tensor:
        raise ValueError("g6_slice: starts and ends must both be lists or both be tensors")

    scenario = {
        "id": "call",
        "model": "call",
        "shape": shape,
        "dtype": input_tensor.dtype,
        "layout": input_tensor.layout,
        "memory": _memory(input_tensor),
        "shard": None,
        "slice_dim": slice_dim,
        "num_devices": num_devices,
        "begin_index": None,
    }

    if starts_is_tensor:
        if slice_dim is None or num_devices is None:
            raise ValueError("g6_slice: tensor begins need both slice_dim and num_devices")
        if steps is not None:
            raise ValueError("g6_slice: steps are not accepted with tensor begins")
        if not -rank <= slice_dim <= rank - 1:
            raise ValueError(f"g6_slice: slice_dim {slice_dim} outside [{-rank}, {rank - 1}]")
        sd = slice_dim + rank if slice_dim < 0 else slice_dim
        _check_begins_tensor("starts", starts, rank)
        _check_begins_tensor("ends", ends, rank)
        if num_devices < 1 or shape[sd] % num_devices:
            raise ValueError(f"g6_slice: num_devices {num_devices} does not divide N_{sd} = {shape[sd]}")
        out_shape = list(shape)
        out_shape[sd] = shape[sd] // num_devices
        if any(m == 0 for m in out_shape):
            raise ValueError(f"g6_slice: empty selection, output shape {tuple(out_shape)}")
        scenario.update(
            slice_dim=sd,
            begins_source="device_tensor",
            starts=None,
            ends=None,
            steps=None,
            out_shape=tuple(out_shape),
        )
        return scenario, [0] * rank, out_shape

    if slice_dim is not None or num_devices is not None:
        raise ValueError("g6_slice: slice_dim / num_devices are only accepted with tensor begins")
    starts = [int(v) for v in starts]
    ends = [int(v) for v in ends]
    steps_ = [1] * rank if steps is None else [int(v) for v in steps]
    if len(starts) != rank or len(ends) != rank or len(steps_) != rank:
        raise ValueError(
            f"g6_slice: starts/ends/steps lengths {len(starts)}/{len(ends)}/{len(steps_)} must equal rank {rank}"
        )
    if any(s < 1 for s in steps_):
        raise ValueError(f"g6_slice: every step must be >= 1, got {steps_}")
    begins, out_shape = [], []
    for n, b, e, s in zip(shape, starts, ends, steps_):
        begin, extent = _normalize(n, b, e, s)
        begins.append(begin)
        out_shape.append(extent)
    if any(m == 0 for m in out_shape):
        raise ValueError(f"g6_slice: empty selection, output shape {tuple(out_shape)}")
    scenario.update(
        begins_source="host_list",
        starts=tuple(starts),
        ends=tuple(ends),
        steps=None if steps is None else tuple(steps_),
        out_shape=tuple(out_shape),
    )
    return scenario, begins, out_shape


def validate(input_tensor, starts, ends, steps=None, *, slice_dim=None, num_devices=None):
    """Structural ValueErrors first, then the SUPPORTED / EXCLUSIONS gate.

    Returns (begins, out_shape) of the normalized selection.
    """
    scenario, begins, out_shape = _structural_checks(input_tensor, starts, ends, steps, slice_dim, num_devices)

    axes = {}
    for axis, tagger in INPUT_TAGGERS.items():
        axes[axis] = tagger((scenario,), dict(axes))

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_slice: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_slice: unsupported combination (refinement candidate): {exc}")

    return begins, out_shape


# ---------------------------------------------------------------------------
# Planning (host): regime, work split, block size
# ---------------------------------------------------------------------------


def _pad4(values, fill):
    return [fill] * (RANK - len(values)) + list(values)


BLOCK_FORMATS = (ttnn.bfloat8_b, ttnn.bfloat4_b)


def _select_regime(layout, b4, m4, dtype=ttnn.bfloat16):
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        return "stick_copy"
    if dtype in BLOCK_FORMATS:
        # Shared-exponent tiles: whole tiles only (page_copy), or whole face rows with their exponent
        # bytes re-composed on the RISC (block_rows). Column shifts are EXCLUSIONS (validate()).
        if b4[3] % TILE != 0 or m4[3] % TILE != 0:
            raise ValueError("g6_slice: block-format column selections must be tile-aligned")
        return "page_copy" if b4[2] % TILE == 0 and m4[2] % TILE == 0 else "block_rows"
    if b4[3] % TILE != 0:
        return "col_realign"
    if b4[2] % TILE == 0 and (m4[2] % TILE == 0 or WHOLE_PAGE):
        return "page_copy"
    return "row_runs"


def _core_grid(device):
    grid = device.compute_with_storage_grid_size()
    max_cores = MAX_CORES
    if max_cores is None or max_cores >= grid.x * grid.y:
        return grid, None
    return grid, ttnn.num_cores_to_corerangeset(max_cores, grid, True)


def _split(device, total_out_pages):
    grid, limited = _core_grid(device)
    if limited is None:
        split = ttnn.split_work_to_cores(grid, total_out_pages, row_wise=SPLIT_ROW_WISE)
    else:
        split = ttnn.split_work_to_cores(limited, total_out_pages, row_wise=SPLIT_ROW_WISE)
    num_cores, all_cores, group_1, group_2, pages_1, pages_2 = split
    assignment = []  # (core, core_start_page, core_pages)
    start = 0
    for group, per_core in ((group_1, pages_1), (group_2, pages_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, SPLIT_ROW_WISE):
            assignment.append((core, start, per_core))
            start += per_core
    assert start == total_out_pages, (start, total_out_pages)
    order = os.environ.get("G6L_CORE_ORDER", "")
    if order:
        # lean_tiny probe: re-place the same ranges on a chosen core order.
        if order == "edge":  # rows 0 and gy-1 first, alternating, columns ascending
            cores = [(x, y) for x in range(grid.x) for y in (0, grid.y - 1)]
        elif order == "edge_spread":  # rows 0 / gy-1, columns spread out
            xs = sorted(range(grid.x), key=lambda x: (x % 2, x))
            cores = [(x, y) for x in xs for y in (0, grid.y - 1)]
        else:
            raise ValueError(order)
        cores += [(x, y) for y in range(1, grid.y - 1) for x in range(grid.x)]
        assignment = [(ttnn.CoreCoord(*cores[k]), st, pg) for k, (_, st, pg) in enumerate(assignment)]
        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in assignment])
    return grid, num_cores, all_cores, assignment, pages_1


def _bank_segments(assignment, total_out_pages, num_banks):
    """bank_affinity: re-reads each core's contiguous range [start, start + pages) of the BANK-MAJOR page
    order. Returns per core (core, seg1_start_page, pages, seg1_pages, seg2_start_page) — each segment walks
    every num_banks-th output page — or None when some range would span more than two banks."""
    counts = [(total_out_pages - b + num_banks - 1) // num_banks for b in range(num_banks)]
    prefix = [0]
    for c in counts:
        prefix.append(prefix[-1] + c)
    segmented = []
    for core, start, pages in assignment:
        bank = next(b for b in range(num_banks) if prefix[b] <= start < prefix[b + 1])
        seg1_pages = min(pages, prefix[bank + 1] - start)
        seg1_start = bank + (start - prefix[bank]) * num_banks
        if seg1_pages < pages:
            if bank + 1 >= num_banks or pages - seg1_pages > counts[bank + 1]:
                return None
            seg2_start = bank + 1
        else:
            seg2_start = seg1_start  # single segment: never jumped to
        segmented.append((core, seg1_start, pages, seg1_pages, seg2_start))
    return segmented


def _shard_split(input_tensor, tensor_out_rows_tiles, tensor_out_wt_tiles, page_bytes):
    """shard_gather: out keeps x's shard spec, so the core set is the output shard owners and one block is
    one whole output shard (shard_ht x shard_wt tiles, padding columns of a partial last shard skipped).
    Returns (all_cores, assignment, shard_wt, core_pages, out_shard_bytes)."""
    spec = input_tensor.memory_config().shard_spec
    shard_h, shard_w = (int(v) for v in spec.shape)
    if shard_h % TILE or shard_w % TILE:
        raise ValueError(f"g6_slice: width-sharded shard shape {(shard_h, shard_w)} is not tile-aligned")
    shard_ht, shard_wt = shard_h // TILE, shard_w // TILE
    if tensor_out_rows_tiles > shard_ht:
        raise ValueError(f"g6_slice: {tensor_out_rows_tiles} output tile rows exceed the shard's {shard_ht}")
    row_wise = spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
    shard_cores = ttnn.corerange_to_cores(spec.grid, None, row_wise)
    num_out_shards = math.ceil(tensor_out_wt_tiles / shard_wt)
    core_pages = tensor_out_rows_tiles * shard_wt
    # (core, core_start_page = 0: the writer addresses its own shard, shard index = first output tile column)
    assignment = [(shard_cores[k], 0, core_pages, k) for k in range(num_out_shards)]
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in shard_cores[:num_out_shards]])
    return all_cores, assignment, shard_wt, core_pages, shard_ht * shard_wt * page_bytes


def _device_begin(input_tensor, scenario_dims, sticks, n4, tensor_in_ht_tiles, tensor_in_wt_tiles):
    """device_begin_copy: the reader adds min(idx // 32, clamp_q) begin quanta (32 elements of slice_dim)
    to its input walk, idx = starts[slice_dim] read on device. One quantum is `unit_pages` input pages,
    or (ROW_MAJOR, last dim) `unit_bytes` bytes of the stick."""
    rank, slice_dim, out_extent = scenario_dims
    sd4 = slice_dim + RANK - rank
    clamp_q = (n4[sd4] - out_extent) // TILE
    unit_pages, unit_bytes = 0, 0
    if sticks:
        page_strides = [n4[1] * n4[2], n4[2], 1]  # sticks per unit of dims 0..2
        if sd4 == 3:
            unit_bytes = TILE * input_tensor.element_size()
        else:
            unit_pages = TILE * page_strides[sd4]
    else:
        tiles_per_image = tensor_in_ht_tiles * tensor_in_wt_tiles
        unit_pages = [TILE * n4[1] * tiles_per_image, TILE * tiles_per_image, tensor_in_wt_tiles, 1][sd4]
    return {"slot": slice_dim, "clamp_q": clamp_q, "unit_pages": unit_pages, "unit_bytes": unit_bytes}


def _align_up(value, align):
    return (value + align - 1) // align * align


def _plan(input_tensor, begins, out_shape, slice_dim=None):
    """slice_dim (canonical, device-tensor form only) selects device_begin_copy; begins are then zeros."""
    device = input_tensor.device()
    memory = _memory(input_tensor)
    sharded = memory == "l1_width_sharded"
    n4 = _pad4([int(d) for d in input_tensor.shape], 1)
    b4 = _pad4(begins, 0)
    m4 = _pad4(out_shape, 1)

    regime = _select_regime(input_tensor.layout, b4, m4, input_tensor.dtype)
    page_stride, segments = 1, None  # bank_affinity off: contiguous ranges
    sticks = regime == "stick_copy"
    if sticks:
        # Pages are sticks; the tile walk runs with one-stick "tiles" (wt = 1, ht = sticks per image).
        elem_bytes = input_tensor.element_size()
        stick_bytes = m4[3] * elem_bytes  # the selected bytes of one stick: the only bytes read and written
        stick_byte_offset = b4[3] * elem_bytes
        page_bytes = _align_up(stick_bytes + STICK_SLOT_ALIGN_BYTES - 1, STICK_SLOT_ALIGN_BYTES)  # CB slot
        tensor_in_ht_tiles, tensor_in_wt_tiles = n4[2], 1
        tensor_out_ht_tiles, tensor_out_wt_tiles = m4[2], 1
        first_input_tile_row, row_offset_in_tile = b4[2], 0
        first_input_tile_col, col_offset_in_tile = 0, 0
        if slice_dim is not None:
            # The device-form starts read lands in slot 0 at up to 63 B past its base (+ 4 B per dim).
            page_bytes = max(page_bytes, 2 * STICK_SLOT_ALIGN_BYTES)
        block_cap = None if STICK_BLOCK_BYTES_CAP is None else max(1, STICK_BLOCK_BYTES_CAP // page_bytes)
    else:
        page_bytes = input_tensor.buffer_page_size()
        if page_bytes != input_tensor.buffer_aligned_page_size():
            raise ValueError("g6_slice: tile pages must be DRAM-aligned")
        stick_bytes, stick_byte_offset = page_bytes, 0
        tensor_in_ht_tiles, tensor_in_wt_tiles = math.ceil(n4[2] / TILE), math.ceil(n4[3] / TILE)
        tensor_out_ht_tiles, tensor_out_wt_tiles = math.ceil(m4[2] / TILE), math.ceil(m4[3] / TILE)
        first_input_tile_row, row_offset_in_tile = b4[2] // TILE, b4[2] % TILE
        first_input_tile_col, col_offset_in_tile = b4[3] // TILE, b4[3] % TILE
        block_cap = BLOCK_PAGES_CAP
    total_out_pages = m4[0] * m4[1] * tensor_out_ht_tiles * tensor_out_wt_tiles

    # col_realign: the right input tile column; block_rows: the input tile below (cb_right_col_tile).
    two_tile = regime in ("col_realign", "block_rows")
    num_cbs = 2 if two_tile else 1
    right_col_slots = 1 if two_tile else 0
    shard_wt = tensor_out_wt_tiles  # the walk's tile-column extent: the whole output width unless sharded
    if sharded:
        all_cores, assignment, shard_wt, core_pages_max, out_l1_bytes_per_core = _shard_split(
            input_tensor, m4[0] * m4[1] * tensor_out_ht_tiles, tensor_out_wt_tiles, page_bytes
        )
        grid = device.compute_with_storage_grid_size()
        num_cores = len(assignment)
    else:
        grid, num_cores, all_cores, assignment, core_pages_max = _split(device, total_out_pages)
        assignment = [(core, start, pages, 0) for core, start, pages in assignment]
        out_l1_bytes_per_core = 0  # out in DRAM
        if BANK_AFFINITY and memory == "dram_interleaved" and not sticks and slice_dim is None:
            num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
            segmented = _bank_segments(
                [(core, start, pages) for core, start, pages, _ in assignment], total_out_pages, num_banks
            )
            if segmented is not None:
                page_stride = num_banks
                segments = [(seg1_pages, seg2_start) for _, _, _, seg1_pages, seg2_start in segmented]
                if AFFINE_SPREAD_CORES:
                    cores = [core for core, _, _, _, _ in segmented]
                    order = sorted(range(len(cores)), key=lambda k: (k % num_banks, k // num_banks))
                    segmented = [(cores[order[i]],) + seg[1:] for i, seg in enumerate(segmented)]
                assignment = [(core, seg1_start, pages, 0) for core, seg1_start, pages, _, _ in segmented]
        if memory == "l1_interleaved":
            num_l1_banks = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
            out_page_bytes = input_tensor.buffer_aligned_page_size() if sticks else page_bytes
            out_l1_bytes_per_core = math.ceil(total_out_pages / num_l1_banks) * out_page_bytes
    l1_budget = min(L1_BUDGET_BYTES, ttnn.device.get_max_worker_l1_unreserved_size())
    fixed_bytes = out_l1_bytes_per_core + CB_ALLOC_ALIGN_BYTES * num_cbs
    # trid ring: READ_TRIDS blocks in flight plus one the writer drains (col_realign keeps the full barrier).
    trids = READ_TRIDS if READ_TRIDS >= 2 and not two_tile else 0
    min_depth = max(CB_DEPTH, trids + 1) if trids else CB_DEPTH
    block_pages_cap = (l1_budget - fixed_bytes) // ((min_depth + right_col_slots) * page_bytes)
    if block_cap is not None:
        block_pages_cap = min(block_pages_cap, block_cap)
    if block_pages_cap < 1:
        raise ValueError(f"g6_slice: one page per CB slot exceeds the {l1_budget} B L1 budget (BB-05)")
    block_pages = min(core_pages_max, block_pages_cap)
    if sharded and block_pages < core_pages_max:
        raise ValueError(f"g6_slice: one output shard ({core_pages_max} pages) exceeds the L1 budget (BB-05)")
    num_blocks_max = math.ceil(core_pages_max / block_pages)
    # A core with a single block never has a second block in flight: a deeper ring would never be live.
    cb_depth = min(min_depth, num_blocks_max)
    reads_per_page = 1 if regime in ("page_copy", "stick_copy") and m4[3] % TILE == 0 else MAX_RUNS_PER_PAGE
    if trids and (trids > NOC_MAX_TRANSACTION_ID or block_pages * reads_per_page > NOC_MAX_TRANSACTION_ID_COUNT):
        trids = 0
    read_trids = min(trids, cb_depth) if trids and num_blocks_max > 1 and cb_depth >= 2 else 0
    l1_bytes_per_core = (cb_depth + right_col_slots) * block_pages * page_bytes + out_l1_bytes_per_core

    device_begin = None
    if slice_dim is not None:
        rank = int(len(input_tensor.shape))
        device_begin = _device_begin(
            input_tensor, (rank, slice_dim, out_shape[slice_dim]), sticks, n4, tensor_in_ht_tiles, tensor_in_wt_tiles
        )

    l1own = ""
    stick_ok = not sticks or stick_byte_offset % STICK_SLOT_ALIGN_BYTES == 0
    if (
        L1OWN
        and LEAN_MODE != ""
        and memory == "l1_interleaved"
        and regime in ("page_copy", "stick_copy")
        and stick_ok
        and device_begin is None
    ):
        owners = _l1_owner_cores(input_tensor)
        nb = len(owners)
        if total_out_pages <= nb * LEAN_MAX_PAGES and None not in owners:
            # Every output page runs on the core owning its output page (out) or its input page (in).
            l1own = L1OWN
            pages_per_image = tensor_out_ht_tiles * tensor_out_wt_tiles
            per_core = {}
            for page in range(total_out_pages):
                image = page // pages_per_image
                o0, o1 = image // m4[1], image % m4[1]
                th, tw = (page // tensor_out_wt_tiles) % tensor_out_ht_tiles, page % tensor_out_wt_tiles
                q = (
                    (((b4[0] + o0) * n4[1] + b4[1] + o1) * tensor_in_ht_tiles + first_input_tile_row + th)
                    * tensor_in_wt_tiles
                    + first_input_tile_col
                    + tw
                )
                per_core.setdefault(owners[(page if L1OWN == "out" else q) % nb], []).append((q, page))
            if max(len(v) for v in per_core.values()) > LEAN_MAX_PAGES:
                l1own = ""
            else:
                assignment = [(ttnn.CoreCoord(*xy), pairs, len(pairs), 0) for xy, pairs in per_core.items()]
                all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _, _ in assignment])
                num_cores = len(assignment)
                core_pages_max = max(len(v) for v in per_core.values())
    lean = (
        LEAN_MODE != ""
        and regime in ("page_copy", "stick_copy")
        and not sharded
        and device_begin is None
        and segments is None
        and core_pages_max <= LEAN_MAX_PAGES
    )
    lean_mode = LEAN_MODE
    if lean_mode == "auto":
        lean_mode = "nc0" if (num_cores <= LEAN_AUTO_ONE_NOC or l1own) else "dyn"
    return {
        "lean": lean_mode if lean else "",
        "lean_stream": LEAN_STREAM and core_pages_max <= 15,
        "lean_raw": LEAN_RAW,
        "l1own": l1own,
        "whole_page": WHOLE_PAGE,
        "regime": regime,
        "sticks": sticks,
        "sharded": sharded,
        "shard_wt": shard_wt,
        "device_begin": device_begin,
        "num_cores": num_cores,
        "block_pages": block_pages,
        "block_pages_cap": block_pages_cap,
        "cb_depth": cb_depth,
        "read_trids": read_trids,
        "stagger_stride": BANK_STAGGER_STRIDE if block_pages > 1 and segments is None else 0,
        "page_stride": page_stride,
        "segments": segments,
        # Whole pages only (no face-row runs, no narrow last column, no row re-composition).
        "coalesce": int(segments is not None and AFFINE_COALESCE and regime == "page_copy" and m4[3] % TILE == 0),
        "swap_nocs": SWAP_NOCS,
        "defines": _kernel_defines(),
        "num_blocks_max": num_blocks_max,
        "l1_bytes_per_core": l1_bytes_per_core,
        "core_roles": {(core.x, core.y): "reader+writer" for core, _, _, _ in assignment},
        "n4": n4,
        "b4": b4,
        "m4": m4,
        "page_bytes": page_bytes,
        "x_page_bytes": input_tensor.buffer_aligned_page_size(),
        "stick_bytes": stick_bytes,
        "stick_byte_offset": stick_byte_offset,
        "tensor_in_ht_tiles": tensor_in_ht_tiles,
        "tensor_in_wt_tiles": tensor_in_wt_tiles,
        "tensor_out_ht_tiles": tensor_out_ht_tiles,
        "tensor_out_wt_tiles": tensor_out_wt_tiles,
        "rows_last_tile_row": TILE if sticks else m4[2] - TILE * (tensor_out_ht_tiles - 1),
        "cols_last_tile_col": TILE if sticks else m4[3] - TILE * (tensor_out_wt_tiles - 1),
        "first_input_tile_row": first_input_tile_row,
        "row_offset_in_tile": row_offset_in_tile,
        "first_input_tile_col": first_input_tile_col,
        "col_offset_in_tile": col_offset_in_tile,
        "total_out_pages": total_out_pages,
        "all_cores": all_cores,
        "assignment": assignment,
        "grid": (grid.x, grid.y),
    }


_REPORT_KEYS = (
    "regime",
    "num_cores",
    "block_pages",
    "cb_depth",
    "read_trids",
    "page_stride",
    "num_blocks_max",
    "l1_bytes_per_core",
    "core_roles",
)


def describe_plan(input_tensor, starts, ends, steps=None, *, slice_dim=None, num_devices=None):
    """The plan g6_slice would run for this call (BB-08), without dispatching."""
    begins, out_shape = validate(input_tensor, starts, ends, steps, slice_dim=slice_dim, num_devices=num_devices)
    plan = _plan(input_tensor, begins, out_shape, _canonical_slice_dim(input_tensor, starts, slice_dim))
    return {key: plan[key] for key in _REPORT_KEYS}


def _canonical_slice_dim(input_tensor, starts, slice_dim):
    if not isinstance(starts, ttnn.Tensor):
        return None
    rank = len(input_tensor.shape)
    return slice_dim + rank if slice_dim < 0 else slice_dim


# ---------------------------------------------------------------------------
# Plan cache (BB-07): a hit patches only the buffer addresses
# ---------------------------------------------------------------------------

_PLAN_CACHE = {}
_SCAN_K = 0


def _cache_key(input_tensor, starts, begins, out_shape, slice_dim, num_devices):
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    return (
        tuple(int(d) for d in input_tensor.shape),
        tuple(int(d) for d in input_tensor.padded_shape),
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        tuple(_pad4(begins, 0)),
        tuple(_pad4(out_shape, 1)),
        None if slice_dim is None else _canonical_slice_dim(input_tensor, starts, slice_dim),
        device.id(),
        (grid.x, grid.y),
        BLOCK_PAGES_CAP,
        STICK_BLOCK_BYTES_CAP,
        CB_DEPTH,
        MAX_CORES,
        READ_TRIDS,
        BANK_STAGGER_STRIDE,
        SPLIT_ROW_WISE,
        SWAP_NOCS,
        BANK_AFFINITY,
        AFFINE_COALESCE,
        AFFINE_SPREAD_CORES,
        L1_BUDGET_BYTES,
        tuple(_kernel_defines()),
        WHOLE_PAGE,
        LEAN_MODE,
        LEAN_MAX_PAGES,
        LEAN_RAW,
        L1OWN,
        LEAN_STREAM,
        LEAN_AUTO_ONE_NOC,
        slice_dim,
        num_devices,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def g6_slice(input_tensor, starts, ends, steps=None, *, slice_dim=None, num_devices=None):
    """Return x[starts:ends:steps] (PyTorch semantics) in x's dtype, layout and placement."""
    begins, out_shape = validate(input_tensor, starts, ends, steps, slice_dim=slice_dim, num_devices=num_devices)

    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        input_tensor.dtype,
        input_tensor.layout,
        input_tensor.device(),
        input_tensor.memory_config(),
    )

    key = _cache_key(input_tensor, starts, begins, out_shape, slice_dim, num_devices)
    if os.environ.get("G6L_CORE_SCAN") == "1":
        # lean_tiny probe: launch k runs the (single-core) plan on logical core k mod grid, no plan cache.
        global _SCAN_K
        plan = _plan(input_tensor, begins, out_shape, _canonical_slice_dim(input_tensor, starts, slice_dim))
        gx, gy = plan["grid"]
        k = _SCAN_K % (gx * gy)
        _SCAN_K += 1
        core = ttnn.CoreCoord(k % gx, k // gx)
        assert len(plan["assignment"]) == 1
        _, start, pages, shard = plan["assignment"][0]
        plan["assignment"] = [(core, start, pages, shard)]
        plan["all_cores"] = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        descriptor, _ = create_program_descriptor(input_tensor, output_tensor, plan, starts)
        return ttnn.generic_op([input_tensor, output_tensor], descriptor)
    cached = _PLAN_CACHE.get(key)
    if cached is None:
        plan = _plan(input_tensor, begins, out_shape, _canonical_slice_dim(input_tensor, starts, slice_dim))
        descriptor, patch_address = create_program_descriptor(input_tensor, output_tensor, plan, starts)
        _PLAN_CACHE[key] = (descriptor, patch_address)
    else:
        descriptor, patch_address = cached
        patch_address(descriptor, input_tensor, output_tensor, starts)

    return ttnn.generic_op([input_tensor, output_tensor], descriptor)
