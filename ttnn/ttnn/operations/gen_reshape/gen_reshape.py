# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""gen_reshape: torch.reshape on the logical values, laid out again in the input's own layout.

Where native ttnn.reshape returns a view of the input's buffer (last dim unchanged and, for TILE, no tile
padding moves; stock_reshape_is_view), gen_reshape returns that same view and launches no program. Every
other call: one generic_op dispatch, data-movement kernels only. Output-stationary: each mover owns whole output
atoms, gathers their input face-rows into L1 staging with coalesced reads, permutes them into an
image in output byte order with RISC-V copies, and writes contiguous output runs. TILE inputs take
tile_face_row / tile_element_run (gen_reshape_mover.cpp); ROW_MAJOR inputs take rm_row_gather
(gen_reshape_rm_mover.cpp: atom = one DRAM-alignment chunk of an output page slot, folded bank-affine so a
block stores as one write per bank); ROW_MAJOR calls whose two row sizes are multiples of the buffer alignment take
rm_page_runs (whole output pages moved by NoC alone). Refinement 6: inputs may be DRAM / L1 interleaved or L1
height / width / block sharded (Refinement 6b: TILE sharded copies take native's output shard placement), bfloat8_b (views, whole-face-row copies and re-quantizing
element-run copies, Refinement 6c; bfloat4_b likewise, Refinement 13), and the
three-argument form reshape(x, shape, padded_shape). Refinement 7: gen_reshape answers every ttnn.reshape call itself
(no native fallback): host tensors, zero-volume and rank-N shapes, uint16, memory_config (sharded outputs included),
pad_value, sub_core_grids, and native's volume-changing views (relabel / ttnn.Shape shrink) as one copy program.
Refinement 9: those relabel / shrink calls (a view on a buffer larger than the spec needs, a rank-1 view of a padded
tile tensor) return native's view of the same buffer with no program (ttnn._ttnn.tensor.experimental_tensor_view);
the copy program remains the fallback on a ttnn build without that binding.
Design: op_design.md; L1 accounting: l1_ledger.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

KERNEL = Path(__file__).parent / "kernels" / "gen_reshape_mover.cpp"
RM_KERNEL = Path(__file__).parent / "kernels" / "gen_reshape_rm_mover.cpp"
BAND_KERNEL = Path(__file__).parent / "kernels" / "gen_reshape_band_mover.cpp"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def tag_dtype(inputs, axes):
    return inputs[0]["dtype"]


def tag_layout(inputs, axes):
    return inputs[0]["layout"]


INPUT_TAGGERS = {
    "dtype": tag_dtype,
    "layout": tag_layout,
}

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.bfloat8_b, ttnn.bfloat4_b],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}

EXCLUSIONS = [
    # bfloat8_b is a tile (block-float) format: a ROW_MAJOR bfloat8_b tensor cannot be built.
    {"dtype": ttnn.bfloat8_b, "layout": ttnn.ROW_MAJOR_LAYOUT},
    {"dtype": ttnn.bfloat4_b, "layout": ttnn.ROW_MAJOR_LAYOUT},
]

# Block-float tile formats (Refinement 6: bfloat8_b; Refinement 13: bfloat4_b): mantissa bits per element. Their tiles
# hold a 64-byte exponent section (one shared exponent per 16-element face-row) ahead of the four mantissa faces.
_BFP_MANTISSA_BITS = {ttnn.bfloat8_b: 8, ttnn.bfloat4_b: 4}

# Sharded memory layouts (Refinement 6: L1 inputs; Refinement 7: DRAM sharded inputs and sharded memory_config outputs
# too). A copy's output takes memory_config, else the input's placement or native's derived shard placement.
_SHARDED_LAYOUTS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


# ---------------------------------------------------------------------------
# Block knobs (each defined once; CB sizes, trip counts and RT ranges derive from them)
# ---------------------------------------------------------------------------

MAX_CORES = None  # None: the whole compute grid
MOVERS_PER_CORE = 2
MAX_BLOCK_ATOMS = None  # None: the coarsest block that fits (one block per mover unless L1 caps it)
STAGE_DEPTH = 1
IMAGE_DEPTH = 1
# rm_row_gather: a covering read run reads through a gap of up to this many bytes inside one input page
# instead of opening a new run (None: one DRAM alignment word). Bounded by the DRAM alignment so the
# per-piece staging bound below stays 3·A.
RM_READ_GAP_BYTES = None
# rm_row_gather atom fold. "linear": a block is one contiguous stream range (each input byte read once, so a
# single hot input bank serves no stride amplification) with a bank-grouped image (<= NB writes per block).
# "bank": bank-affine fold (one write per (block, bank), but a mover's input elements are NB pages apart).
RM_FOLD = "linear"
# rm_row_gather shared read (Refinement 3): with the linear fold and one block per mover, one mover per core reads
# the whole core's stream range into one staging CB and hands it to its partner through a local semaphore; the
# reading mover alternates by core between the two NoCs. Halves the requests every NoC carries to the input's
# (often single, hot) DRAM bank, whose per-NoC request queue sets the read-await tail. False: each mover reads its
# own block (Refinement 2 behaviour).
RM_SHARED_READ = True
# rm_row_gather bank split (Refinement 3; needs the shared read and one atom per output page): a core's movers
# take alternate bank groups of the core's whole staged range instead of its two stream halves, so each mover
# issues ~NB / movers writes instead of ~NB, with the same atom count.
RM_BANK_SPLIT = True
# rm_page_runs (Refinement 6): when both row sizes are multiples of the buffer alignment, every output page is aligned
# byte runs of the input stream, moved by NoC alone (no atoms, no image, no CPU copy). False: rm_row_gather for every
# ROW_MAJOR call. Measured on row split / merge forms (L1 and DRAM): rm_row_gather lost to native 1.4-3.9x there.
RM_PAGE_RUNS = True
# rm_page_runs work split: a core takes at least this many bytes of output pages before another core is taken (0: one
# page per core while pages last). On tiny tensors launch and latency dominate, so fewer, fuller cores win:
# swept 0 / 256 / 512 / 1024 / 2048 on six L1 + DRAM split / merge forms, 256 best or tied on every one.
RM_PAGE_RUNS_MIN_CORE_BYTES = 256

# Refinement 6b: read runs the tile image path's gather keeps open at once (gen_reshape_mover.cpp kReadLanes), per input
# placement. Output face-rows alternating between input pages (a W halving / doubling) then coalesce into one read per
# contiguous face-row range instead of one per face-row. That pays where read REQUESTS bind: a sharded input's few
# source cores serve every mover's reads (measured, 5 sharded copies: 2 lanes 0.74-0.90x of 1 lane, 4 lanes worse
# than 2). On interleaved inputs the requests spread over every bank and the lane bookkeeping in the walk costs more
# than it saves (2 lanes measured +6-11% on four L1 interleaved copies), so they keep 1: the single open run issued
# during the walk (pre-6b program). Block-float tiles: face-row copies take these too (Refinement 13: a width-sharded
# bfloat4_b W halving measured 1.28x native with 1 lane, 0.90x with 2); element-run copies always 1.
TILE_READ_LANES = {"interleaved": 1, "sharded": 2}
# With read lanes: a run reads through a gap of up to this many bytes of its input page rather than open a new run
# (None: one face-row, so stride-2 face-rows coalesce at 2x bytes). Each copy then stages at most this much extra.
TILE_READ_GAP_BYTES = None
RUN_ENTRY_BYTES = 4  # read-lane run table entry: the run's staging address
# Refinement 6c: when a tile copy's (atom, face-column half) work units fit the grid's movers, give each mover exactly
# one unit (a two-half atom becomes two units on two movers, a one-half atom one unit) instead of splitting atom
# ranges per core. Pays where atoms are coarse: bfloat8_b atoms are a whole face band (16 rows, so each 16-byte face
# exponent row has one owner), and 128 such atoms on 110 cores left 18 cores with two atoms setting the kernel's max
# (bf8 (1,1,2048,24)->(1,1,1024,48)). Per placement class: "bfp8" / "other".
TILE_UNIT_SPLIT = {"bfp8": True, "other": False}
# Perf 2 (whole_tile_band): tile_bands, the regime of every TILE copy with no tile padding (W_in, W_out, H_in, H_out all
# multiples of 32, not block-float). Its permute is unrolled per (unit, parity); a unit of more face-rows than this
# keeps the image path (kernel code size: the unrolled copies of one unit and its items).
BAND_MAX_FACE_ROWS = 128

# BB-05: L1 the model leaves to the op on every core.
L1_OP_BUDGET = 1347776
# Refinement 7: the budget a plan is fitted to is min(L1_OP_BUDGET, the L1 free on the device) (a caller may hold most
# of L1, e.g. ttnn's L1-pressure tests); set by gen_reshape around planning, None outside it.
_active_l1_budget = None
# L1 left free beside a plan's CBs when the budget is capped by the device's free L1. Refinement 12: 0, the free L1
# is measured exactly (below the lowest L1 buffer, the output included), so the plan fits wherever native's does.
L1_FREE_MARGIN = 0
# Plans up to this many bytes of L1 per core skip the free-L1 query on a cache hit (it costs ~2.5 us of host time).
L1_CHECK_BYTES = 64 * 1024

TILE = 32
FACE = 16
COPY_ENTRY_BYTES = 8
SHARED_READ_SEM = 0  # semaphore id of the rm shared-read handoff
TILE_ENTRY_BYTES = 16
# Perf 1: the image path's store list, built in the read shadow: <= 4 merged write runs per output tile (one tile
# per atom at most), 16 B each. The direct path's write list (12 B per output face-row) fits in the same room.
STORE_ENTRY_BYTES_PER_ATOM = 64
# bfloat8_b tiles (Refinement 6): a 64-byte exponent section (one byte per face-row, face by face) ahead of the four
# mantissa faces (one byte per element); each face exponent row a mover fills is one more 16-byte store entry.
BFP8_EXP_BYTES = 64
BFP8_STORE_EXTRA_BYTES = 32  # <= two exponent-row writes per tile (one per face of the atom's band and halves)
PAD_STORE_EXTRA_BYTES = 64  # pad_value (Refinement 7): <= four padding writes per tile, 16 B each
CB_ALIGN = 64

# Mover m's NoC (noc_placement knob): reader/writer-native (RISCV_1 on NoC0, RISCV_0 on NoC1). Refinement 2
# measured the swapped placement ~7% slower on the flagged [1,4096]->[4096,1] int32 and on the tile
# (16,1,5120)->(1,1,16,5120) guard, neutral elsewhere.
MOVER_NOCS = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)

# Mover m: CB ids (stage, image, plan) and the RISC-V it runs on (mover 0: RISCV_1, mover 1: RISCV_0).
MOVERS = (
    ((0, 1, 2), ttnn.DataMovementProcessor.RISCV_1),
    ((3, 4, 5), ttnn.DataMovementProcessor.RISCV_0),
)
assert 1 <= MOVERS_PER_CORE <= len(MOVERS) == len(MOVER_NOCS)


def _knobs():
    """Every module-level knob that changes the program; part of the descriptor cache key."""
    return (
        MAX_CORES,
        MOVERS_PER_CORE,
        MAX_BLOCK_ATOMS,
        STAGE_DEPTH,
        IMAGE_DEPTH,
        RM_READ_GAP_BYTES,
        RM_FOLD,
        RM_SHARED_READ,
        RM_BANK_SPLIT,
        RM_PAGE_RUNS,
        RM_PAGE_RUNS_MIN_CORE_BYTES,
        MOVER_NOCS,
        L1_OP_BUDGET,
        tuple(sorted(TILE_READ_LANES.items())),
        TILE_READ_GAP_BYTES,
        tuple(sorted(TILE_UNIT_SPLIT.items())),
        BAND_MAX_FACE_ROWS,
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _int_entries(shape, what):
    """A list / tuple / ttnn.Shape of ints (the models pass ttnn.Shape objects too)."""
    try:
        return [int(s) for s in shape]
    except TypeError as exc:
        raise TypeError(f"gen_reshape: {what} must be a list, tuple or ttnn.Shape of ints, got {shape!r}") from exc


# Refinement 7: a call ttnn.reshape itself rejects is rejected here as ttnn does, with a RuntimeError (TT_FATAL in
# native), never with a support refusal; the messages carry native's wording where ttnn's tests match on it.
_VOLUME_MISMATCH = "Attempting to reshape between two shapes with different volumes"
_VOLUME_OVERFLOW = "Invalid arguments to reshape: the volume of the new shape overflows"


def _resolve_shape(numel, shape):
    """torch's resolution of `shape` (one -1 inferred) against `numel` elements. Zero entries are legal (native and
    torch take zero-volume tensors). A product that differs from numel is returned as is: the caller decides."""
    entries = _int_entries(shape, "shape")
    if any(s < -1 for s in entries):
        raise RuntimeError(f"gen_reshape: invalid shape entry in {entries} (entries are >= 0 or a single -1)")
    inferred = [i for i, s in enumerate(entries) if s == -1]
    if len(inferred) > 1:
        raise RuntimeError(f"gen_reshape: at most one -1 entry, got {entries}")
    known = math.prod(s for s in entries if s != -1)
    if known >= 2**63:
        raise RuntimeError(f"gen_reshape: {_VOLUME_OVERFLOW}: {entries}")
    if inferred:
        if known == 0 or numel % known != 0:
            raise RuntimeError(f"gen_reshape: cannot infer -1 in {entries} for {numel} elements")
        entries[inferred[0]] = numel // known
    return tuple(entries)


def _natural_padded(shape, layout):
    """The padded shape a tensor of logical `shape` gets in `layout` (TILE: last two dims up to the tile; a rank-1 or
    rank-0 TILE tensor is one row of a [32, W] tile row)."""
    if layout != ttnn.TILE_LAYOUT:
        return tuple(shape)
    padded = list(shape)
    while len(padded) < 2:
        padded.insert(0, 1)
    for k in (1, 2):
        padded[-k] = -(-padded[-k] // TILE) * TILE
    return tuple(padded)


def _is_sharded(memory_config):
    return memory_config.memory_layout in _SHARDED_LAYOUTS


def _check_axes(input_tensor):
    axes = {"dtype": input_tensor.dtype, "layout": input_tensor.layout}
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"gen_reshape: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"gen_reshape: unsupported combination (refinement candidate): {exc}")


@dataclass(frozen=True)
class _Request:
    """What a call asks for. kind:
    - "reshape": torch.reshape of the logical values (out volume == in volume);
    - "relabel": the three-argument form whose logical volume differs (native: a view that relabels the input's
      buffer under padded_shape); output element at padded position p = the input's element at padded position p;
    - "shrink": a ttnn.Shape target with fewer elements, last dim kept and no tile padding (native: a view of the
      first pages of the input's buffer).
    relabel / shrink are returned as a view of the input's buffer with spec (out_shape, dst_geom = its padded shape)
    (Refinement 9, _tensor_view). Without that binding they move the buffer's leading pages verbatim, planned as a
    reshape of the input's padded geometry (src_geom) into the output's (dst_geom)."""

    out_shape: tuple
    kind: str
    src_geom: tuple
    dst_geom: tuple


def _resolve_request(input_tensor, shape, padded_shape):
    in_shape = tuple(int(d) for d in input_tensor.shape)
    in_padded = tuple(int(d) for d in input_tensor.padded_shape)
    numel = math.prod(in_shape)
    layout = input_tensor.layout
    out_shape = _resolve_shape(numel, shape)
    out_numel = math.prod(out_shape)
    if out_numel == numel:
        # Native ignores a padded_shape that does not relabel (the volume matches): the two-argument call.
        return _Request(out_shape, "reshape", in_shape, out_shape)
    if padded_shape is not None:
        padded = tuple(_int_entries(padded_shape, "padded_shape"))
        # A rank-1 TILE tensor's padded shape is rank 2 ([40] pads to [32, 64]): the padded shape may carry more
        # leading dims than the shape (a view expresses it; Refinement 9). Compare right-aligned, missing dims = 1.
        extra = len(padded) - len(out_shape)
        if (
            extra < 0
            or (extra > 0 and _tensor_view is None)
            or any(l > p for l, p in zip((1,) * extra + tuple(out_shape), padded))
        ):
            raise RuntimeError(f"gen_reshape: shape {list(out_shape)} is not within padded_shape {list(padded)}")
        if math.prod(padded) > math.prod(in_padded):
            raise RuntimeError(
                f"gen_reshape: padded_shape {list(padded)} needs more than the input's buffer ({list(in_padded)})"
            )
        if _tensor_view is None and (padded[-1] != in_padded[-1] or padded != _natural_padded(out_shape, layout)):
            raise NotImplementedError(
                f"gen_reshape: padded_shape {list(padded)} for shape {list(out_shape)} (input padded {list(in_padded)}) "
                "is a relabel no allocatable output expresses"
            )
        return _Request(out_shape, "relabel", in_padded, padded)
    if (
        isinstance(shape, ttnn.Shape)
        and len(out_shape) >= 1
        and out_shape[-1] == in_shape[-1]
        and _natural_padded(out_shape, layout) == out_shape
        and out_shape[-1] == in_padded[-1]
        and out_numel < math.prod(in_padded)
    ):
        return _Request(out_shape, "shrink", in_padded, out_shape)
    raise RuntimeError(f"gen_reshape: {_VOLUME_MISMATCH}: {list(in_shape)} -> {list(out_shape)}")


def validate(input_tensor, shape, padded_shape=None):
    """Support refusal (SUPPORTED, then EXCLUSIONS), then the shape checks. Returns the resolved output (logical)
    shape."""
    _check_axes(input_tensor)
    return _resolve_request(input_tensor, shape, padded_shape).out_shape


def native_sharded_output_config(input_mc, out_padded_shape):
    """Refinement 6b: the MemoryConfig native ttnn.reshape gives the output of a COPY of a TILE input sharded as
    `input_mc` (L1 height / width / block, ROW_MAJOR orientation), whose output padded shape is `out_padded_shape`;
    None where the rule is not derived (that call stays refused). Observed on 400+ native samples
    (test_gen_reshape_sharded_copy.py), with R = flat padded rows, W = padded width, Rt / Wt their tile counts:
    - HEIGHT on the input's grid (N cores): [ru32(ceil(R/N)), W]; when that one shard holds every row the output is
      WIDTH_SHARDED [R, W] on the same grid (native labels a single-shard height split as width).
    - WIDTH on the input's grid: [R, ru32(ceil(W/N))].
    - BLOCK on a (gx, gy) rectangle: nx = the largest divisor of Wt <= gx, ny = the largest divisor of Rt <= gy;
      shard [Rt/ny tiles, Wt/nx tiles] on the grid trimmed to nx x ny from its start.
    - A rank-3 output is native's own rank-3 work tensor and keeps its ND shard spec (created_with_nd_shard_spec);
      every other rank is a view of it, which keeps the 2D shard spec only. For rank 3 this returns the ND config
      (NdShardSpec of the 2D shard), which TTNN resolves to native's legacy-plus-ND form when the output is allocated
      with it; Python has no constructor for the resolved form itself."""
    spec = input_mc.shard_spec
    if spec is None or spec.orientation != ttnn.ShardOrientation.ROW_MAJOR:
        return None
    padded = [int(d) for d in out_padded_shape]
    if len(padded) < 2:
        return None  # rank-1 outputs: not sampled against native
    rows, width = math.prod(padded[:-1]), padded[-1]
    grid = spec.grid
    num_cores = grid.num_cores()
    layout = input_mc.memory_layout
    if layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        shard = [_round_up(-(-rows // num_cores), TILE), width]
        if shard[0] >= rows:
            layout, shard = ttnn.TensorMemoryLayout.WIDTH_SHARDED, [rows, width]
    elif layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        shard = [rows, _round_up(-(-width // num_cores), TILE)]
    elif layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        ranges = list(grid.ranges())
        if len(ranges) != 1:
            return None
        start, end = ranges[0].start, ranges[0].end
        gx, gy = end.x - start.x + 1, end.y - start.y + 1
        rows_t, width_t = rows // TILE, width // TILE
        nx = max(d for d in range(1, min(width_t, gx) + 1) if width_t % d == 0)
        ny = max(d for d in range(1, min(rows_t, gy) + 1) if rows_t % d == 0)
        shard = [rows_t // ny * TILE, width_t // nx * TILE]
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(start, ttnn.CoreCoord(start.x + nx - 1, start.y + ny - 1))])
    else:
        return None
    if len(padded) == 3:
        # Native's ND spec distributes a block split over the 2D grid (GRID_2D), height / width splits round-robin.
        strategy = (
            ttnn.ShardDistributionStrategy.GRID_2D
            if input_mc.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
            else ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D
        )
        nd_spec = ttnn.NdShardSpec(ttnn.Shape(shard), grid, ttnn.ShardOrientation.ROW_MAJOR, strategy)
        return ttnn.MemoryConfig(input_mc.buffer_type, nd_spec)
    return ttnn.MemoryConfig(layout, input_mc.buffer_type, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR))


def _native_rm_sharded_output_config(input_mc, out_shape):
    """Refinement 7: native's output MemoryConfig for a copy of a HEIGHT-sharded ROW_MAJOR input (ROW_MAJOR
    orientation): rows split over the input's grid, [ceil(R / N), W] (observed: [1, 1, 256, 32] on 8 cores ->
    [1, 1, 32, 256] in [4, 256] shards). Other ROW_MAJOR shardings: not derived (None)."""
    spec = input_mc.shard_spec
    if (
        spec is None
        or spec.orientation != ttnn.ShardOrientation.ROW_MAJOR
        or input_mc.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        or len(out_shape) < 2
    ):
        return None
    rows, width = math.prod(out_shape[:-1]), out_shape[-1]
    shard = [-(-rows // spec.grid.num_cores()), width]
    return ttnn.MemoryConfig(
        input_mc.memory_layout, input_mc.buffer_type, ttnn.ShardSpec(spec.grid, shard, ttnn.ShardOrientation.ROW_MAJOR)
    )


def _block_shard_fits(memory_config, out_padded_shape):
    """True when a BLOCK_SHARDED request already is a valid tile placement of the output: tile-aligned shard on a
    single-rectangle grid that holds every shard (rows over the grid's height, columns over its width)."""
    spec = memory_config.shard_spec
    ranges = list(spec.grid.ranges())
    if len(ranges) != 1:
        return False
    shard_h, shard_w = (int(d) for d in spec.shape)
    if shard_h % TILE or shard_w % TILE:
        return False
    padded = [int(d) for d in out_padded_shape]
    rows, width = math.prod(padded[:-1]), padded[-1]
    start, end = ranges[0].start, ranges[0].end
    return -(-rows // shard_h) <= end.y - start.y + 1 and -(-width // shard_w) <= end.x - start.x + 1


def _requested_sharded_output_config(memory_config, out_shape):
    """Refinement 10: the MemoryConfig native gives a TILE copy the caller asks to shard as `memory_config` (probed,
    25 samples, probes/probe_041.py): HEIGHT / WIDTH requests are re-derived like a sharded input's placement
    (native_sharded_output_config on the requested grid: tile-rounded shards, a one-shard height split labelled
    width, rank 3 in ND form), whatever shard shape was asked; a BLOCK request is kept when it already is a valid
    tile placement (_block_shard_fits), else re-derived. A requested shard that is not tile sized ([120, 10] for
    [12, 10, 10]) therefore never reaches the allocator. Not derivable (COL_MAJOR, multi-range grid): as given."""
    padded = _natural_padded(out_shape, ttnn.TILE_LAYOUT)
    if memory_config.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED and _block_shard_fits(
        memory_config, padded
    ):
        return memory_config
    derived = native_sharded_output_config(memory_config, padded)
    return memory_config if derived is None else derived


def _output_memory_config(input_tensor, out_shape, memory_config=None):
    """The output's MemoryConfig on a copy: the caller's memory_config when given (a sharded TILE request in the
    placement native gives it, _requested_sharded_output_config); else the input's own when interleaved, native's
    derived placement when sharded (None: not derived, the copy is refused)."""
    input_mc = input_tensor.memory_config()
    if memory_config is not None:
        if (
            memory_config != input_mc
            and input_tensor.layout == ttnn.TILE_LAYOUT
            and _is_sharded(memory_config)
            and memory_config.shard_spec is not None
        ):
            return _requested_sharded_output_config(memory_config, out_shape)
        return memory_config
    if not _is_sharded(input_mc):
        return input_mc
    if input_tensor.layout != ttnn.TILE_LAYOUT:
        return _native_rm_sharded_output_config(input_mc, out_shape)
    return native_sharded_output_config(input_mc, _natural_padded(out_shape, ttnn.TILE_LAYOUT))


# ---------------------------------------------------------------------------
# Stock view (Refinement 5): the calls native ttnn.reshape serves with no device program
# ---------------------------------------------------------------------------


def stock_reshape_is_view(in_shape, out_shape, layout, tile_h=TILE) -> bool:
    """True when native ttnn.reshape returns a view of the input's buffer for this call (no device program).

    Native rule (reshape_dispatch, output config = the input's own, as gen_reshape always keeps it; for a DRAM
    interleaved input the sharded / L1 parity terms hold trivially): the last dim is unchanged AND the layout is
    ROW_MAJOR, or the second-to-last dim is unchanged, or both second-to-last dims are multiples of 32 (no tile
    padding moves). Rank < 2 counts the missing dim as 1. Every other call launches a program (native copies)."""
    in_last = in_shape[-1] if len(in_shape) >= 1 else 1
    out_last = out_shape[-1] if len(out_shape) >= 1 else 1
    if in_last != out_last:
        return False
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        return True
    in_h = in_shape[-2] if len(in_shape) >= 2 else 1
    out_h = out_shape[-2] if len(out_shape) >= 2 else 1
    return in_h == out_h or (in_h % tile_h == 0 and out_h % tile_h == 0)


# Refinement 9: the tensor-level metadata view (tt::tt_metal::view, bound as ttnn._ttnn.tensor.experimental_tensor_view):
# same buffer and tensor topology under a new (logical, padded) spec, with no device program and no same-volume
# requirement. It is how native serves its relabel / shrink calls (a view on a buffer larger than the spec needs).
# None on a ttnn build without the binding: relabel / shrink then fall back to one program copying the leading pages.
_tensor_view = getattr(ttnn._ttnn.tensor, "experimental_tensor_view", None)


def _stock_view(input_tensor, out_shape):
    """The tensor native ttnn.reshape returns on a view call: the input itself when nothing changes, else
    ttnn.view (native PerformView: same buffer and tensor topology, padded shape recomputed for the new logical
    shape). Metadata only: no device program."""
    if tuple(out_shape) == tuple(int(d) for d in input_tensor.shape) and tuple(out_shape) == tuple(
        int(d) for d in input_tensor.padded_shape
    ):
        return input_tensor
    if _tensor_view is None:
        raise RuntimeError(
            "gen_reshape: this ttnn build lacks ttnn._ttnn.tensor.experimental_tensor_view, the metadata view the op returns "
            "where ttnn returns a view (ops/gen_reshape/outside.patch; the library's setup applies it)"
        )
    padded = _natural_padded(list(out_shape), input_tensor.layout)
    return _tensor_view(input_tensor, ttnn.Shape(list(out_shape)), ttnn.Shape(list(padded)))


def _empty_output(input_tensor, out_shape, memory_config):
    """A zero-volume result (native: a view of the empty buffer). ttnn.view keeps the buffer where its last-dim rule
    allows; otherwise an empty tensor of the same placement: no device program either way."""
    if out_shape and tuple(input_tensor.shape) and out_shape[-1] == int(input_tensor.shape[-1]):
        try:
            return _stock_view(input_tensor, out_shape)
        except RuntimeError:
            pass
    out = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape(list(out_shape)),
            input_tensor.dtype,
            input_tensor.layout,
            memory_config if memory_config is not None else input_tensor.memory_config(),
            tile=input_tensor.tile,
        ),
        input_tensor.device(),
    )
    out.update_tensor_topology(input_tensor.tensor_topology())
    return out


def _host_reshape(input_tensor, shape, padded_shape):
    """A host tensor (native: a metadata reshape on host, no device program): torch.reshape of its logical values,
    rebuilt in the input's dtype and layout."""
    import torch  # noqa: F401  (ttnn.to_torch returns torch tensors)

    in_shape = tuple(int(d) for d in input_tensor.shape)
    out_shape = _resolve_shape(math.prod(in_shape), shape)
    if math.prod(out_shape) != math.prod(in_shape):
        raise RuntimeError(f"gen_reshape: {_VOLUME_MISMATCH}: {list(in_shape)} -> {list(out_shape)}")
    values = ttnn.to_torch(input_tensor).reshape(out_shape)
    return ttnn.from_torch(values, dtype=input_tensor.dtype, layout=input_tensor.layout, tile=input_tensor.tile)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Geometry:
    B: int
    H: int
    W: int
    Ht: int
    Wt: int

    @classmethod
    def of(cls, shape):
        W = shape[-1]
        H = shape[-2] if len(shape) >= 2 else 1
        B = math.prod(shape[:-2]) if len(shape) > 2 else 1
        return cls(B=B, H=H, W=W, Ht=-(-H // TILE), Wt=-(-W // TILE))

    @property
    def num_pages(self):
        return self.B * self.Ht * self.Wt


def _worker_cores(device, sub_core_grids=None):
    """The cores a program may use, row-major: the whole compute grid, or the caller's sub_core_grids (Refinement 7,
    ttnn.reshape's sub_core_grids keyword). Work is split over a prefix of this list."""
    if sub_core_grids is None:
        grid = device.compute_with_storage_grid_size()
        return tuple((x, y) for y in range(grid.y) for x in range(grid.x))
    cores = set()
    for r in sub_core_grids.ranges():
        for y in range(r.start.y, r.end.y + 1):
            for x in range(r.start.x, r.end.x + 1):
                cores.add((x, y))
    if not cores:
        raise RuntimeError("gen_reshape: sub_core_grids holds no core")
    return tuple(sorted(cores, key=lambda c: (c[1], c[0])))


class _CoreRangesMixin:
    def core_ranges(self):
        """The used cores (a prefix of self.cores) as one CoreRange per row run of consecutive x."""
        ranges = []
        run = None
        for x, y in self.cores[: self.num_cores]:
            if run is not None and run[1] == y and run[2] + 1 == x:
                run[2] = x
                continue
            if run is not None:
                ranges.append(ttnn.CoreRange(ttnn.CoreCoord(run[0], run[1]), ttnn.CoreCoord(run[2], run[1])))
            run = [x, y, x]
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(run[0], run[1]), ttnn.CoreCoord(run[2], run[1])))
        return ttnn.CoreRangeSet(ranges)

    @property
    def movers(self):
        """Movers per core: MOVERS_PER_CORE, or 1 where L1 holds no two-mover plan (_fit_movers)."""
        return len(self.roles)

    @property
    def stage_bytes(self):
        return STAGE_DEPTH * self.stage_slot_bytes

    @property
    def image_bytes(self):
        return IMAGE_DEPTH * self.image_slot_bytes


@dataclass(frozen=True)
class _Plan(_CoreRangesMixin):
    elem: int
    src: _Geometry
    dst: _Geometry
    regime: str
    atom_rows: int
    atoms_total: int
    block_atoms: int
    src_face_rows_bound: int
    dram_align: int
    stage_slot_bytes: int
    image_slot_bytes: int
    plan_bytes: int
    max_copies: int
    cores: tuple  # the worker cores, row-major (_worker_cores); the plan uses the first num_cores
    num_cores: int
    roles: tuple  # per mover: tuple of ((x, y), atom_begin, atom_count, half_lo, half_hi)
    bfp8: bool = False  # block-float tiles: bfloat8_b (Refinement 6) or bfloat4_b (Refinement 13, with bfp4)
    bfp4: bool = False  # Refinement 13: bfloat4_b (4-bit elements, 8-byte face-rows)
    read_lanes: int = 1  # Refinement 6b: open read runs of the gather (TILE_READ_LANES)
    exp_stage_off: int = 0  # bfloat8_b: offset of the exponent-row staging region in a staging slot
    exp_image_off: int = 0  # bfloat8_b: offset of the tiles' exponent sections in an image slot
    pad_bits: int = None  # Refinement 7, pad_value: the padding element's bits (None: padding left unspecified)
    pad_face_off: int = 0  # pad fill: offset of the pad face in the plan CB

    @property
    def l1_bytes_per_core(self):
        return _core_bytes(self.stage_slot_bytes, self.image_slot_bytes, self.plan_bytes, self.movers)

    @property
    def out_pages(self):
        return self.dst.num_pages


def _round_up(x, m):
    return -(-x // m) * m


def _max_copies(trs, s_bound):
    """Copy entries of a block: <= s_bound pieces per output face-row, two face-rows per TRS."""
    return 2 * trs * s_bound


def _read_lanes(bfp8, sharded, aligned=True):
    # Block-float element-run copies keep one lane (their copy entries are not run-relative; bfloat4_b's address
    # nibbles). Refinement 13: block-float face-row copies take the lanes too (a width-sharded bfloat4_b W halving
    # measured 1.28x native with one lane).
    if bfp8 and not aligned:
        return 1
    return TILE_READ_LANES["sharded" if sharded else "interleaved"]


def _read_gap_bytes(face_row_bytes, read_lanes):
    if read_lanes == 1:
        return 0
    return face_row_bytes if TILE_READ_GAP_BYTES is None else TILE_READ_GAP_BYTES


def _slot_bytes(atoms, atom_rows, s_bound, face_row_bytes, dram_align, bfp8=False, read_lanes=1, pad_fill=False):
    """Unrounded (staging slot, image slot, plan) bytes of one mover for a block of `atoms` atoms. Staging
    holds each source face-row plus up to `dram_align` of phase pad for the run it opens. An atom never
    straddles an output tile, so the tile table needs at most one entry per atom.

    bfloat8_b (one atom = one face band of an output tile): staging also holds each copy's 16-byte source exponent row (+ phase pad)
    after the mantissa region (_bfp8_regions), the image one 64-byte exponent section per tile after the mantissas,
    the plan one exponent copy entry per copy, and the store list one more write per tile."""
    trs = atoms * atom_rows
    max_copies = _max_copies(trs, s_bound)
    stage, image = _bfp8_regions(max_copies, trs, face_row_bytes, dram_align)
    plan = max_copies * COPY_ENTRY_BYTES + atoms * (TILE_ENTRY_BYTES + STORE_ENTRY_BYTES_PER_ATOM)
    if pad_fill:
        plan += atoms * PAD_STORE_EXTRA_BYTES  # <= 4 padding writes per tile (store list)
    if read_lanes > 1:
        if (
            bfp8 or s_bound != 1
        ):  # Perf 2: the closed-form lane walk (face-row copies, not block-float) has no run table
            plan += max_copies * RUN_ENTRY_BYTES  # the run table: <= one run per copy
        stage += max_copies * _read_gap_bytes(face_row_bytes, read_lanes)  # bytes read through gaps
    if not bfp8:
        return stage, image, plan
    return (
        stage + max_copies * (FACE + dram_align),
        image + atoms * BFP8_EXP_BYTES,
        plan + max_copies * COPY_ENTRY_BYTES + atoms * BFP8_STORE_EXTRA_BYTES,
    )


def _bfp8_regions(max_copies, trs, face_row_bytes, dram_align):
    """(mantissa staging, mantissa image) bytes of a block: the offsets of the bfloat8_b exponent regions."""
    return max_copies * (face_row_bytes + dram_align), 2 * trs * face_row_bytes


def _core_bytes(stage_slot, image_slot, plan, movers=None):
    """L1 per core: every mover's staging and image at their buffer depths, plus its plan."""
    movers = MOVERS_PER_CORE if movers is None else movers
    return movers * (STAGE_DEPTH * stage_slot + IMAGE_DEPTH * image_slot + plan)


def _split_atoms(atoms_total, cores, two_halves=None, atoms_share_tiles=False, min_core_atoms=1, movers=None):
    """Atoms [0, atoms_total) over min(max_cores, atoms_total) cores taken in order from `cores`, each
    core's range split over its movers. Returns (num_cores, roles per mover, max atoms of any mover).

    Tile regimes pass two_halves(atom) -> bool; each role is then (xy, begin, count, half_lo, half_hi). Sub-atom
    half split (Perf 1, two_mover_split): both movers take the core's whole atom range and mover m does face-column
    half m. Carve-outs, each measured: atoms with one half (W_out % 32 in 1..16, only the last tile column, i.e.
    the core's last atom) would idle mover 1 (f120 +14%); with one atom per output tile (dst H <= atom_rows) and
    several atoms per core, both movers would walk every tile of the core (q364 +13%)."""
    movers = MOVERS_PER_CORE if movers is None else movers
    max_cores = len(cores) if MAX_CORES is None else min(MAX_CORES, len(cores))
    num_cores = max(1, min(max_cores, -(-atoms_total // min_core_atoms)))
    roles = [[] for _ in range(movers)]
    max_mover_atoms = 0
    for i in range(num_cores):
        begin = i * atoms_total // num_cores
        count = (i + 1) * atoms_total // num_cores - begin
        xy = cores[i]
        if (
            two_halves is not None
            and movers == 2
            and count > 0
            and two_halves(begin + count - 1)
            and (count == 1 or atoms_share_tiles)
        ):
            for m in range(2):
                roles[m].append((xy, begin, count, m, m + 1))
            max_mover_atoms = max(max_mover_atoms, count)
            continue
        for m in range(movers):
            share = count // movers + (1 if m < count % movers else 0)
            roles[m].append((xy, begin, share) + ((0, 2) if two_halves is not None else ()))
            begin += share
            max_mover_atoms = max(max_mover_atoms, share)
    return num_cores, tuple(tuple(r) for r in roles), max_mover_atoms


def _split_units(atoms_total, cores, two_halves, movers=None):
    """TILE_UNIT_SPLIT: one (atom, face-column half) unit per mover, units in atom order over cores taken row-major.
    Returns (num_cores, roles, 1), or None (the atom split applies). A mover left without a unit
    (odd unit count) gets an empty range."""
    movers = MOVERS_PER_CORE if movers is None else movers
    units = []
    for a in range(atoms_total):
        units += [(a, 0, 1), (a, 1, 2)] if two_halves(a) else [(a, 0, 2)]
    max_cores = len(cores) if MAX_CORES is None else min(MAX_CORES, len(cores))
    # Only where the atom split would stack atoms on a core (measured: (1,185)->(1,1,185,1), 12 atoms, 5.7 us on 12
    # cores vs 6.2 us on 6 under the unit split), and only while every mover can take one unit.
    if atoms_total <= max_cores or len(units) > max_cores * movers:
        return None
    num_cores = -(-len(units) // movers)
    roles = [[] for _ in range(movers)]
    for i in range(num_cores):
        xy = cores[i]
        for m in range(movers):
            u = i * movers + m
            a, lo, hi = units[u] if u < len(units) else (0, 0, 2)
            roles[m].append((xy, a, int(u < len(units)), lo, hi))
    return num_cores, tuple(tuple(r) for r in roles), 1


def _l1_budget():
    return L1_OP_BUDGET if _active_l1_budget is None else min(L1_OP_BUDGET, _active_l1_budget)


class _L1DoesNotFit(RuntimeError):
    """No block of the plan fits the L1 budget."""


def _fit_block_atoms(max_mover_atoms, slot_bytes_fn, movers=None):
    """The coarsest block (≤ the largest mover's share, ≤ MAX_BLOCK_ATOMS) whose CB_ALIGN-rounded
    footprint fits L1_OP_BUDGET. slot_bytes_fn(atoms) -> unrounded (stage slot, image slot, plan) bytes,
    linear in atoms. Returns (block_atoms, rounded slot bytes)."""
    budget = _l1_budget()
    # The CB_ALIGN-rounded one-atom footprint: the smallest plan there is.
    one_atom = _core_bytes(*(_round_up(b, CB_ALIGN) for b in slot_bytes_fn(1)), movers)
    if one_atom > budget:
        raise _L1DoesNotFit(f"gen_reshape: one atom needs {one_atom} B of L1 per core, more than the {budget} B free")
    bytes_per_atom = _core_bytes(*slot_bytes_fn(1), movers)
    l1_cap_atoms = budget // bytes_per_atom
    block_atoms = max(1, min(max_mover_atoms, l1_cap_atoms))
    if MAX_BLOCK_ATOMS is not None:
        block_atoms = max(1, min(block_atoms, MAX_BLOCK_ATOMS))
    while True:
        slots = tuple(_round_up(b, CB_ALIGN) for b in slot_bytes_fn(block_atoms))
        total = _core_bytes(*slots, movers)
        if total <= budget or block_atoms == 1:
            break
        block_atoms -= 1
    if total > budget:
        raise _L1DoesNotFit(f"gen_reshape: {total} B of L1 per core exceeds the {budget} B budget")
    return block_atoms, slots


def _fit_movers(split_fn, slot_bytes_fn):
    """Refinement 12: the work split and block over MOVERS_PER_CORE movers per core, or, only where L1 holds no
    block of that plan (a caller holding nearly all of L1), over one mover: a single mover's buffers are the
    smallest plan there is. split_fn(movers) -> (num_cores, roles, max mover atoms).
    Returns (num_cores, roles, max mover atoms, block_atoms, rounded slot bytes)."""
    for movers in sorted({MOVERS_PER_CORE, 1}, reverse=True):
        num_cores, roles, max_mover_atoms = split_fn(movers)
        try:
            return (num_cores, roles, max_mover_atoms, *_fit_block_atoms(max_mover_atoms, slot_bytes_fn, movers))
        except _L1DoesNotFit:
            if movers == 1:
                raise


def _make_plan(in_shape, out_shape, elem, cores, dram_align, bfp8=False, sharded=False, pad_bits=None, bfp4=False):
    """bfp8: block-float tiles (elem = 1 mantissa byte; bfp4 too: bfloat4_b, half a byte per element). Face-row moves
    carry each row's exponent byte; element-run moves (Refinement 6c / 13) re-quantize every output face-row under a new
    shared exponent, as native's bfloat16 round trip does.
    """
    src, dst = _Geometry.of(in_shape), _Geometry.of(out_shape)
    face_row_bytes = FACE // 2 if bfp4 else FACE * elem
    aligned = src.W % FACE == 0 and dst.W % FACE == 0
    regime = "tile_face_row" if aligned else "tile_element_run"
    # Input face-rows one output face-row can touch.
    if aligned:
        s_bound = 1
    elif src.W >= FACE:
        s_bound = 3
    else:
        s_bound = -(-(FACE - 1) // src.W) + 1

    # The ownership atom: rows sharing one DRAM-alignment word of a face never split across movers. bfloat8_b: one
    # face band (16 rows), so each 16-byte face exponent row belongs to one (atom, face-column half). Measured: whole
    # tile atoms (no half split) put (1,1,64,128)->(1,1,128,64) on 8 movers, 1.96x native.
    atom_rows = FACE if bfp8 else max(1, dram_align // face_row_bytes)
    atoms_per_col = dst.B * -(-dst.H // atom_rows)
    atoms_total = dst.Wt * atoms_per_col

    read_lanes = _read_lanes(bfp8, sharded, aligned)
    if aligned and not bfp8 and dst.W // math.gcd(src.W, dst.W) == 2:
        # Perf 2 (lane_walk): face-row copies walk closed-form lanes on every placement (gen_reshape_mover.cpp kCfWalk).
        # Where consecutive face-rows of a lane are two input face-rows apart (W_out / gcd == 2) a run reads through the
        # skipped one; read lanes > 1 sizes that gap (kReadGapBytes = one face-row) into the staging.
        read_lanes = max(2, read_lanes)
    two_halves = lambda a: dst.W - TILE * (a // atoms_per_col) > FACE

    def split_fn(movers):
        split = None
        if TILE_UNIT_SPLIT["bfp8" if bfp8 else "other"]:
            split = _split_units(atoms_total, cores, two_halves, movers)
        if split is None:
            split = _split_atoms(
                atoms_total, cores, two_halves=two_halves, atoms_share_tiles=dst.H > atom_rows, movers=movers
            )
        return split

    # Unrounded footprint is linear in atoms, so one atom gives the BB-05 cap on block_atoms.
    pad_fill = pad_bits is not None
    num_cores, roles, _, block_atoms, (stage_slot, image_slot, plan_bytes) = _fit_movers(
        split_fn,
        lambda n: _slot_bytes(n, atom_rows, s_bound, face_row_bytes, dram_align, bfp8, read_lanes, pad_fill),
    )
    # Pad fill: one face of the pad value after the plan proper (CB_ALIGN-rounded, so NoC-aligned).
    pad_face_off = plan_bytes
    if pad_fill:
        plan_bytes += FACE * face_row_bytes
    max_copies = _max_copies(block_atoms * atom_rows, s_bound)
    exp_stage_off, exp_image_off = _bfp8_regions(max_copies, block_atoms * atom_rows, face_row_bytes, dram_align)
    exp_stage_off += max_copies * _read_gap_bytes(face_row_bytes, read_lanes)  # bytes read lanes read through gaps

    return _Plan(
        elem=elem,
        src=src,
        dst=dst,
        regime=regime,
        atom_rows=atom_rows,
        atoms_total=atoms_total,
        block_atoms=block_atoms,
        src_face_rows_bound=s_bound,
        dram_align=dram_align,
        stage_slot_bytes=stage_slot,
        image_slot_bytes=image_slot,
        plan_bytes=plan_bytes,
        max_copies=max_copies,
        cores=cores,
        num_cores=num_cores,
        roles=roles,
        bfp8=bfp8,
        bfp4=bfp4,
        read_lanes=read_lanes,
        exp_stage_off=exp_stage_off if bfp8 else 0,
        exp_image_off=exp_image_off if bfp8 else 0,
        pad_bits=pad_bits,
        pad_face_off=pad_face_off if pad_fill else 0,
    )


@dataclass(frozen=True)
class _BandPlan(_CoreRangesMixin):
    """tile_bands (Perf 2, whole_tile_band; gen_reshape_band_mover.cpp). Unit = a pair of matching row bands:
    Bo = 16 * W_in / g output rows <- Bi = 16 * W_out / g input rows (g = gcd(W_in, W_out)), read and written as whole
    faces, permuted in L1. Both movers of a core take the same units, mover m face parity m. Each core takes
    floor(units / cores) whole units (in blocks of block_units); the remainder units are items (unit, output
    half-band, parity) spread over every mover."""

    elem: int
    src: _Geometry
    dst: _Geometry
    face_row_bytes: int
    bih: int  # input half-bands per unit (Bi / 16)
    boh: int  # output half-bands per unit (Bo / 16)
    units: int
    block_units: int
    stage_slot_bytes: int  # per mover: block_units unit slots + the item slots
    image_slot_bytes: int
    cores: tuple
    num_cores: int
    roles: tuple  # per mover: tuple of ((x, y), unit_begin, unit_count, parity, item_begin, item_count)
    regime: str = "tile_bands"
    plan_bytes: int = 0
    src_face_rows_bound: int = 1

    @property
    def atom_rows(self):  # output rows of a unit
        return 16 * self.boh

    @property
    def atoms_total(self):
        return self.units

    @property
    def block_atoms(self):
        return max(1, self.block_units)

    @property
    def stage_bytes(self):
        return self.stage_slot_bytes

    @property
    def image_bytes(self):
        return self.image_slot_bytes

    @property
    def l1_bytes_per_core(self):
        return self.movers * (self.stage_slot_bytes + self.image_slot_bytes)

    @property
    def out_pages(self):
        return self.dst.num_pages


def _band_plan(in_shape, out_shape, elem, cores, bfp8=False, pad_bits=None):
    """The tile_bands plan, or None where it cannot apply (each a carve-out, not an allow-list):
    - block-float tiles (bfloat8_b / bfloat4_b): exponent sections need the image path's requant / exponent copies;
    - tile padding anywhere (W_in, W_out, H_in or H_out not a multiple of 32): the flat face-row correspondence of a
      unit breaks across padding rows / columns (pad_value only exists there);
    - an output row count that is not a whole number of units (16 * W_in / g rows);
    - a unit of more than BAND_MAX_FACE_ROWS face-rows per parity (unrolled permute: kernel code size);
    - L1: no block of one unit (plus the item slots) fits the budget."""
    if bfp8 or pad_bits is not None:
        return None
    src, dst = _Geometry.of(in_shape), _Geometry.of(out_shape)
    if any(v % TILE for v in (src.W, dst.W, src.H, dst.H)):
        return None
    g = math.gcd(src.W, dst.W)
    boh, bih = src.W // g, dst.W // g
    rows_out = dst.B * dst.H
    if rows_out % (16 * boh):
        return None
    if boh * 16 * dst.Wt > BAND_MAX_FACE_ROWS:
        return None
    units = rows_out // (16 * boh)
    face_bytes = FACE * FACE * elem
    unit_in, unit_out = bih * src.Wt * face_bytes, boh * dst.Wt * face_bytes
    max_cores = len(cores) if MAX_CORES is None else min(MAX_CORES, len(cores))
    per, rem = divmod(units, max_cores)
    items = rem * 2 * boh
    num_cores = max_cores if per > 0 else max(1, min(max_cores, -(-items // 2)))
    slots = 2 * num_cores
    ip, ir = divmod(items, slots)
    max_items = ip + (1 if ir else 0)
    budget = _l1_budget()
    block_units = per
    while True:
        stage = _round_up(block_units * unit_in + max_items * unit_in, CB_ALIGN)
        image = _round_up(block_units * unit_out + max_items * unit_out, CB_ALIGN)
        if 2 * (stage + image) <= budget or block_units <= 1:
            break
        block_units = max(1, block_units // 2)
    if 2 * (stage + image) > budget:
        return None
    roles = ([], [])
    item = per * num_cores * 2 * boh
    for k in range(num_cores):
        xy = cores[k]
        for m in range(2):
            n_items = ip + (1 if 2 * k + m < ir else 0)
            roles[m].append((xy, k * per, per, m, item, n_items))
            item += n_items
    assert item == units * 2 * boh
    return _BandPlan(
        elem=elem,
        src=src,
        dst=dst,
        face_row_bytes=FACE * elem,
        bih=bih,
        boh=boh,
        units=units,
        block_units=block_units,
        stage_slot_bytes=stage,
        image_slot_bytes=image,
        cores=cores,
        num_cores=num_cores,
        roles=(tuple(roles[0]), tuple(roles[1])),
    )


def _band_compile_args(plan, cb_stage, cb_image, cb_plan, mover):  # cb_plan, mover: unused
    return [
        plan.src.Wt,
        plan.dst.Wt,
        plan.bih,
        plan.boh,
        plan.face_row_bytes,
        cb_stage,
        cb_image,
        plan.block_units,
    ]


@dataclass(frozen=True)
class _RmPlan(_CoreRangesMixin):
    """rm_row_gather: page = one logical row; atom = one A-byte chunk of an output page slot
    (align(W_out·e, A) bytes), folded bank-affine on the device (see gen_reshape_rm_mover.cpp)."""

    elem: int
    w_in: int
    rows_in: int
    w_out: int
    rows_out: int
    atoms_per_page: int
    atoms_total: int
    block_atoms: int
    src_face_rows_bound: int  # input pieces one atom can touch (the regime's S)
    dram_align: int
    read_gap: int
    stage_slot_bytes: int
    image_slot_bytes: int
    plan_bytes: int
    max_copies: int
    cores: tuple
    num_cores: int
    roles: tuple
    shared_read: bool  # one covering read per core, shared by its movers (RM_SHARED_READ)
    bank_split: bool  # movers split the core's bank groups (RM_BANK_SPLIT)
    l1_banks: bool  # the tensors are L1 interleaved (NUM_L1_BANKS banks, L1 alignment), else DRAM
    page_runs: bool  # rm_page_runs: atom = one whole output page, moved by NoC alone (RM_PAGE_RUNS)

    atom_rows = 1

    @property
    def regime(self):
        return "rm_page_runs" if self.page_runs else "rm_row_gather"

    @property
    def out_page_slot_bytes(self):
        """The output page slot the plan assumes (checked against the allocated output)."""
        return self.w_out * self.elem if self.page_runs else self.atoms_per_page * self.dram_align

    @property
    def out_pages(self):
        return self.rows_out

    @property
    def l1_bytes_per_core(self):
        return _core_bytes(self.stage_slot_bytes, self.image_slot_bytes, self.plan_bytes, self.movers)

    def mover_runtime_args(self, mover, core_index):
        """[atom_begin, atom_count] (+ [core_begin, core_count, role] under the shared read). Role: 0 waits for
        the partner's read, 1 reads alone (the partner owns no atoms), 2 reads and signals the partner. The
        reader is the mover whose NoC matches the core's checkerboard parity, so readers split evenly over the
        NoCs, unless that mover owns no atoms."""
        (x, y), begin, count = self.roles[mover][core_index]
        if not self.shared_read:
            return [begin, count]
        shares = [self.roles[m][core_index] for m in range(self.movers)]
        core_begin = shares[0][1]
        core_count = sum(share[2] for share in shares)
        reader = (x + y) % self.movers
        if shares[reader][2] == 0:
            reader = 0
        partner_waits = any(share[2] > 0 for m, share in enumerate(shares) if m != reader)
        role = (2 if partner_waits else 1) if mover == reader else 0
        return [begin, count, core_begin, core_count, role]


def _rm_slot_bytes(atoms, s_bound, dram_align, read_gap, linear_fold):
    """Unrounded (staging slot, image slot, plan) bytes of one rm_row_gather mover for a block of `atoms`.
    A piece is <= A bytes; it opens an A-aligned run (< 3A staged) or extends the open one by at most
    gap + piece + A. The image is A bytes per atom. Staging and image carry A bytes of slack so the kernel
    can start them DRAM-aligned. The linear fold copies plan-free (closed-form sources), so it has no plan."""
    per_piece = 2 * dram_align + max(dram_align, read_gap)
    return (
        atoms * s_bound * per_piece + dram_align,
        atoms * dram_align + dram_align,
        0 if linear_fold else atoms * s_bound * COPY_ENTRY_BYTES,
    )


def _make_rm_plan(in_shape, out_shape, elem, cores, dram_align, l1_banks=False):
    """dram_align: the buffer's page-slot alignment (DRAM, or L1 for an L1 interleaved tensor: l1_banks). in_shape /
    out_shape: the page geometry (last dim = the page width: the row, or a width / block shard's row segment)."""
    numel = math.prod(in_shape)
    w_in, w_out = in_shape[-1], out_shape[-1]
    atom_elems = dram_align // elem
    atoms_per_page = -(-(w_out * elem) // dram_align)
    rows_out = math.prod(out_shape) // w_out
    atoms_total = rows_out * atoms_per_page
    # Input pieces of one atom: atom_elems consecutive stream elements cross at most this many input rows.
    s_bound = min(atom_elems, -(-(atom_elems - 1) // w_in) + 1)
    if RM_FOLD not in ("linear", "bank"):
        raise ValueError(f"gen_reshape: RM_FOLD must be 'linear' or 'bank', got {RM_FOLD!r}")
    read_gap = dram_align if RM_READ_GAP_BYTES is None else RM_READ_GAP_BYTES
    if not 0 <= read_gap <= dram_align:
        raise ValueError(f"gen_reshape: RM_READ_GAP_BYTES must be in [0, {dram_align}], got {read_gap}")

    page_runs = RM_PAGE_RUNS and (w_in * elem) % dram_align == 0 and (w_out * elem) % dram_align == 0
    if page_runs:
        # atom = one output page; staging holds a block's stream range (+ A of slack to start it aligned).
        atoms_per_page, atoms_total, s_bound = 1, rows_out, 1
        slot_fn = lambda n: (n * w_out * elem + dram_align, 0, 0)
    else:
        slot_fn = lambda n: _rm_slot_bytes(n, s_bound, dram_align, read_gap, RM_FOLD == "linear")
    min_core_atoms = max(1, -(-RM_PAGE_RUNS_MIN_CORE_BYTES // (w_out * elem))) if page_runs else 1
    num_cores, roles, max_mover_atoms, block_atoms, (stage_slot, image_slot, plan_bytes) = _fit_movers(
        lambda movers: _split_atoms(atoms_total, cores, min_core_atoms=min_core_atoms, movers=movers), slot_fn
    )
    # The shared read stages the core's whole range (every mover's single block) in one CB.
    shared_read = (
        not page_runs
        and RM_SHARED_READ
        and RM_FOLD == "linear"
        and len(roles) > 1
        and STAGE_DEPTH == 1
        and block_atoms >= max_mover_atoms
    )
    return _RmPlan(
        elem=elem,
        w_in=w_in,
        rows_in=numel // w_in,
        w_out=w_out,
        rows_out=rows_out,
        atoms_per_page=atoms_per_page,
        atoms_total=atoms_total,
        block_atoms=block_atoms,
        src_face_rows_bound=s_bound,
        dram_align=dram_align,
        read_gap=read_gap,
        stage_slot_bytes=stage_slot,
        image_slot_bytes=image_slot,
        plan_bytes=plan_bytes,
        max_copies=block_atoms * s_bound,
        cores=cores,
        num_cores=num_cores,
        roles=roles,
        shared_read=shared_read,
        # L1 interleaved: the L1 bank count's parity is a device define, so the bank split (NB a multiple of the
        # mover count) stays DRAM-only.
        bank_split=shared_read and RM_BANK_SPLIT and atoms_per_page == 1 and not l1_banks,
        l1_banks=l1_banks,
        page_runs=page_runs,
    )


def _alignment(memory_config):
    """The page-slot alignment of a buffer placed by `memory_config`: DRAM or L1."""
    if memory_config.buffer_type == ttnn.BufferType.L1:
        return ttnn.get_l1_alignment()
    return ttnn.get_dram_alignment()


def _rm_page_width(memory_config, width):
    """A ROW_MAJOR tensor's page width: the row, or under a width / block shard the shard's row segment (a page of
    a sharded ROW_MAJOR buffer is one shard row)."""
    spec = memory_config.shard_spec if _is_sharded(memory_config) else None
    if spec is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        return int(spec.shape[1])
    return width


def _interleaved(memory_config):
    return memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _tile_hw(tensor):
    th, tw = tensor.tile.tile_shape
    return int(th), int(tw)


def _num_pages(padded_shape, layout, tile_hw, memory_config):
    """Pages of a buffer of `padded_shape`: tiles (TILE), or rows / shard row segments (ROW_MAJOR)."""
    if layout == ttnn.TILE_LAYOUT:
        dims = list(padded_shape)
        while len(dims) < 2:
            dims.insert(0, 1)
        return math.prod(dims[:-2]) * (dims[-2] // tile_hw[0]) * (dims[-1] // tile_hw[1])
    width = padded_shape[-1] if padded_shape else 1
    return math.prod(padded_shape) // _rm_page_width(memory_config, width)


def _page_copy_plan(input_tensor, req, out_mc, cores):
    """relabel / shrink (native: views): output page p = input page p, for every output page. Planned as rm_page_runs
    over a page geometry (one "row" per page), which moves whole pages by NoC alone and is blind to the tile shape and
    the element format (bfloat8_b included)."""
    in_mc = input_tensor.memory_config()
    page_bytes = input_tensor.buffer_page_size()
    elem = 4 if page_bytes % 4 == 0 else 2
    out_pages = _num_pages(req.dst_geom, input_tensor.layout, _tile_hw(input_tensor), out_mc)
    in_pages = input_tensor.buffer_num_pages()
    align = max(_alignment(in_mc), _alignment(out_mc))
    if page_bytes % align != 0 or page_bytes % elem != 0:
        if not (_interleaved(in_mc) and in_mc == out_mc) or input_tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise NotImplementedError("gen_reshape: a relabel / shrink of pages that are not alignment multiples")
        align = _alignment(in_mc)
    plan = _make_rm_plan(
        (in_pages, page_bytes // elem),
        (out_pages, page_bytes // elem),
        elem,
        cores,
        align,
        out_mc.buffer_type == ttnn.BufferType.L1,
    )
    return plan


def _plan_for(input_tensor, req, out_mc, cores, pad_bits=None):
    """The plan for request `req` (geometry req.src_geom -> req.dst_geom) into an output placed by out_mc."""
    in_mc = input_tensor.memory_config()
    in_geom, out_geom = req.src_geom, req.dst_geom
    if req.kind != "reshape":
        return _page_copy_plan(input_tensor, req, out_mc, cores)
    if input_tensor.layout == ttnn.TILE_LAYOUT and _tile_hw(input_tensor) != (TILE, TILE):
        raise NotImplementedError(f"gen_reshape: a TILE copy of {_tile_hw(input_tensor)} tiles (movers assume 32x32)")
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        elem = input_tensor.element_size()
        pw_in, pw_out = _rm_page_width(in_mc, in_geom[-1]), _rm_page_width(out_mc, out_geom[-1])
        if in_geom[-1] % pw_in or out_geom[-1] % pw_out:
            raise NotImplementedError("gen_reshape: a ROW_MAJOR shard width that does not divide the row")
        align = max(_alignment(in_mc), _alignment(out_mc))
        page_geom_in = (math.prod(in_geom) // pw_in, pw_in)
        page_geom_out = (math.prod(out_geom) // pw_out, pw_out)
        same_interleaved = _interleaved(in_mc) and _interleaved(out_mc) and in_mc.buffer_type == out_mc.buffer_type
        aligned = (pw_in * elem) % align == 0 and (pw_out * elem) % align == 0
        if not RM_PAGE_RUNS or not aligned:
            if not same_interleaved:
                # rm_row_gather stores one write per (block, bank) of an interleaved buffer of one alignment.
                raise NotImplementedError(
                    "gen_reshape: a ROW_MAJOR copy between different or sharded placements whose page sizes are not "
                    "multiples of the alignment"
                )
            align = _alignment(in_mc)
        plan = _make_rm_plan(page_geom_in, page_geom_out, elem, cores, align, out_mc.buffer_type == ttnn.BufferType.L1)
        if input_tensor.buffer_num_pages() < plan.rows_in:
            raise RuntimeError(
                f"gen_reshape: input holds {input_tensor.buffer_num_pages()} pages, geometry expects {plan.rows_in}"
            )
        return plan
    bfp_bits = _BFP_MANTISSA_BITS.get(input_tensor.dtype)
    bfp8 = bfp_bits is not None
    plan = None if bfp8 else _band_plan(in_geom, out_geom, input_tensor.element_size(), cores, bfp8, pad_bits)
    if plan is not None:
        if input_tensor.buffer_num_pages() < plan.src.num_pages:
            raise RuntimeError(
                f"gen_reshape: input holds {input_tensor.buffer_num_pages()} pages, geometry expects {plan.src.num_pages}"
            )
        return plan
    plan = _make_plan(
        in_geom,
        out_geom,
        1 if bfp8 else input_tensor.element_size(),
        cores,
        max(ttnn.get_dram_alignment(), _alignment(out_mc)),
        bfp8,
        _is_sharded(in_mc),
        pad_bits,
        bfp_bits == 4,
    )
    if input_tensor.buffer_num_pages() < plan.src.num_pages:
        raise RuntimeError(
            f"gen_reshape: input holds {input_tensor.buffer_num_pages()} pages, geometry expects {plan.src.num_pages}"
        )
    return plan


# ---------------------------------------------------------------------------
# Program descriptor
# ---------------------------------------------------------------------------


def _tile_compile_args(plan, cb_stage, cb_image, cb_plan, mover):  # mover: unused (same program per mover)
    src, dst = plan.src, plan.dst
    return [
        plan.elem,
        src.W,
        src.H,
        src.Wt,
        src.Ht,
        dst.W,
        dst.H,
        dst.B,
        dst.Wt,
        dst.Ht,
        int(plan.regime == "tile_face_row"),
        plan.atom_rows,
        plan.block_atoms,
        plan.dram_align,
        STAGE_DEPTH,
        IMAGE_DEPTH,
        plan.stage_slot_bytes,
        plan.image_slot_bytes,
        plan.max_copies,
        cb_stage,
        cb_image,
        cb_plan,
        int(_store_direct(plan)),
        int(any(role[4] - role[3] == 1 for roles in plan.roles for role in roles)),  # kHalfSplit
        (4 if plan.bfp4 else 8) if plan.bfp8 else 0,  # kBfpBits: block-float mantissa bits (0: not block-float)
        plan.exp_stage_off,
        plan.exp_image_off,
        plan.read_lanes,
        _read_gap_bytes(FACE * plan.elem, plan.read_lanes),
        int(plan.pad_bits is not None),
        plan.pad_bits or 0,
        plan.pad_face_off,
    ]


def _store_direct(plan):
    """Perf 1: tile_face_row with one logical row per output tile (H_out == 1) writes its output face-rows
    straight from staging (plan-free). Carve-out, not an allow-list: elsewhere the image path's merged writes
    (2-16 face-rows per write) are needed; tile_element_run pieces are element-granular (inexpressible
    without the image), and per-face-row writes on H_out > 1 measured slower (host_move_list zero-copy
    variant: q349 3341 vs 2937 ns with merged writes)."""
    return plan.regime == "tile_face_row" and plan.dst.H == 1 and not plan.bfp8 and plan.pad_bits is None


def _rm_compile_args(plan, cb_stage, cb_image, cb_plan, mover):
    # Under the shared read the staging slot is the core's: every mover's slot, pooled in one CB.
    stage_slot_bytes = plan.stage_slot_bytes * (plan.movers if plan.shared_read else 1)
    return [
        plan.elem,
        plan.w_in,
        plan.w_out,
        plan.rows_out,
        plan.atoms_per_page,
        plan.block_atoms,
        plan.dram_align,
        plan.read_gap,
        STAGE_DEPTH,
        IMAGE_DEPTH,
        stage_slot_bytes,
        plan.image_slot_bytes,
        plan.max_copies,
        cb_stage,
        cb_image,
        cb_plan,
        int(RM_FOLD == "linear"),
        int(plan.shared_read),
        SHARED_READ_SEM,
        int(plan.bank_split),
        mover,
        plan.movers,
        int(plan.l1_banks),
        int(plan.page_runs),
    ]


def _build_descriptor(plan, input_tensor, output_tensor):
    core_ranges = plan.core_ranges()
    in_accessor = ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
    out_accessor = ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
    common_args = [input_tensor.buffer_address(), output_tensor.buffer_address()]
    row_major = isinstance(plan, _RmPlan)
    band = isinstance(plan, _BandPlan)
    kernel_source = RM_KERNEL if row_major else (BAND_KERNEL if band else KERNEL)
    compile_args_fn = _rm_compile_args if row_major else (_band_compile_args if band else _tile_compile_args)

    # rm shared read: every mover stages into mover 0's staging CB, which pools all movers' slots.
    shared_read = row_major and plan.shared_read
    kernels = []
    cbs = []
    semaphores = []
    if shared_read:
        semaphores.append(ttnn.SemaphoreDescriptor(id=SHARED_READ_SEM, core_ranges=core_ranges, initial_value=0))
    for mover in range(plan.movers):
        (cb_stage, cb_image, cb_plan), processor = MOVERS[mover]
        noc = MOVER_NOCS[mover]
        stage_cb = MOVERS[0][0][0] if shared_read else cb_stage
        stage_bytes = (plan.movers * plan.stage_bytes if mover == 0 else 0) if shared_read else plan.stage_bytes
        compile_args = [*compile_args_fn(plan, stage_cb, cb_image, cb_plan, mover), *in_accessor, *out_accessor]
        runtime_args = ttnn.RuntimeArgs()
        for i, ((x, y), *role_args) in enumerate(plan.roles[mover]):
            runtime_args[x][y] = plan.mover_runtime_args(mover, i) if row_major else role_args
        config = ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(kernel_source),
                core_ranges=core_ranges,
                compile_time_args=compile_args,
                runtime_args=runtime_args,
                common_runtime_args=common_args,
                config=config,
            )
        )
        # The movers address the CBs as raw bytes; a block-float tile format would only constrain the page size.
        data_fmt = ttnn.uint32 if input_tensor.dtype in _BFP_MANTISSA_BITS else input_tensor.dtype
        for cb_id, size, fmt in (
            (cb_stage, stage_bytes, data_fmt),
            (cb_image, plan.image_bytes, data_fmt),
            (cb_plan, plan.plan_bytes, ttnn.uint32),
        ):
            if size == 0:  # no plan (rm linear fold) / pooled staging (shared read): the kernel never touches it
                continue
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=size,
                    core_ranges=core_ranges,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=fmt, page_size=size)],
                )
            )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)


# BB-07: one descriptor per program-changing signature; a hit patches only the buffer addresses.
_DESCRIPTOR_CACHE = {}


def _cache_key(input_tensor, req, out_mc, cores, pad_bits):
    device = input_tensor.device()
    return (
        tuple(int(d) for d in input_tensor.shape),
        tuple(int(d) for d in input_tensor.padded_shape),
        req,
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        str(out_mc),
        device.id(),
        cores,
        pad_bits,
        _knobs(),
    )


def _free_l1_budget(device):
    """None when L1 holds the whole L1_OP_BUDGET free; else the free L1 per bank less L1_FREE_MARGIN (the CBs of a
    plan must fit under the L1 buffers the caller holds).

    Refinement 12: the CBs occupy L1 from the allocator base up, so the room is the free block at the base, i.e. the
    lowest allocated L1 address (block addresses are base-relative), not the largest free block anywhere: a hole
    freed above a small buffer at the bottom is no room for CBs."""
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    free = min(
        (int(block["address"]) for block in view.block_table if block["allocated"] == "yes"),
        default=view.total_bytes_per_bank,
    )
    if free >= L1_OP_BUDGET + L1_FREE_MARGIN:
        return None
    return max(0, free - L1_FREE_MARGIN)


def _pad_bits(pad_value, dtype):
    """pad_value as the bits of one element of `dtype`, replicated to 32 bits for a 2-byte element."""
    import struct

    if dtype == ttnn.float32:
        return struct.unpack("<I", struct.pack("<f", float(pad_value)))[0]
    if dtype == ttnn.bfloat16:
        import torch

        bits = int(torch.tensor([float(pad_value)], dtype=torch.bfloat16).view(torch.int16)[0]) & 0xFFFF
        return bits | (bits << 16)
    if dtype == ttnn.uint16:
        bits = int(pad_value) & 0xFFFF
        return bits | (bits << 16)
    return int(pad_value) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def gen_reshape(
    input_tensor: ttnn.Tensor,
    shape,
    padded_shape=None,
    *,
    memory_config=None,
    pad_value=None,
    reshape_tile_mode=None,
    sub_core_grids=None,
) -> ttnn.Tensor:
    """The ttnn.reshape signature: (input_tensor, shape, padded_shape=None, *, memory_config, pad_value, reshape_tile_mode,
    sub_core_grids), answered by gen_reshape itself (Refinement 7: no native fallback).

    torch.reshape on the logical values, in the input's dtype and layout:
    - a host tensor: reshaped on host (no device program, as native);
    - a metadata-only view (no program) exactly where native returns one and an allocatable view expresses it
      (stock_reshape_is_view; zero-volume results likewise launch nothing);
    - otherwise one device program (one generic_op dispatch) into memory_config (default: the input's placement,
      native's derived shard placement for a sharded input). The three-argument relabel and the ttnn.Shape volume
      shrink, which native serves as views whose logical volume differs from the buffer's, return that same view
      (Refinement 9; one program copying the leading pages on a ttnn build without experimental_tensor_view).
    pad_value: the output's tile padding holds it (native fills it only when asked). reshape_tile_mode selects
    among native's own programs and has no meaning here. sub_core_grids: the program runs on those cores only."""
    del reshape_tile_mode  # native's program-selection hint
    if input_tensor.storage_type() != ttnn.StorageType.DEVICE:
        return _host_reshape(input_tensor, shape, padded_shape)
    _check_axes(input_tensor)
    req = _resolve_request(input_tensor, shape, padded_shape)
    out_shape = req.out_shape
    in_shape = tuple(int(d) for d in input_tensor.shape)
    input_mc = input_tensor.memory_config()
    same_placement = memory_config is None or memory_config == input_mc
    if math.prod(out_shape) == 0:
        return _empty_output(input_tensor, out_shape, None if same_placement else memory_config)
    tile_h = _tile_hw(input_tensor)[0] if input_tensor.layout == ttnn.TILE_LAYOUT else TILE
    if (
        req.kind == "reshape"
        and same_placement
        and stock_reshape_is_view(in_shape, out_shape, input_tensor.layout, tile_h)
    ):
        # Refinement 5: native serves this call as a view of the same buffer; a copy can only lose to it.
        # Refinement 6: the same rule holds on L1 interleaved, sharded and bfloat8_b inputs (probed against native).
        return _stock_view(input_tensor, out_shape)
    if req.kind != "reshape" and _tensor_view is not None:
        # Refinement 9: relabel / shrink are native views on the input's (larger) buffer; return the same view.
        # Native's views ignore memory_config, pad_value and sub_core_grids, so this does too.
        return _tensor_view(input_tensor, ttnn.Shape(list(out_shape)), ttnn.Shape(list(req.dst_geom)))
    # relabel / shrink keep the input's placement exactly (native's views ignore memory_config).
    if req.kind == "reshape":
        out_mc = _output_memory_config(input_tensor, out_shape, memory_config)
    else:
        out_mc = input_mc
    if out_mc is None:
        raise NotImplementedError(
            "gen_reshape: unsupported (refinement candidate): a sharded input whose reshape is not a view and whose "
            "native output shard placement is not derived (COL_MAJOR orientation, multi-range block grid, rank-1 "
            "output, width / block sharded ROW_MAJOR)"
        )
    pad_bits = None
    if (
        pad_value is not None
        and req.kind == "reshape"
        and input_tensor.layout == ttnn.TILE_LAYOUT
        and _natural_padded(out_shape, ttnn.TILE_LAYOUT)[-2:] != tuple(([1] + list(out_shape))[-2:])
    ):
        if input_tensor.dtype in _BFP_MANTISSA_BITS:
            raise NotImplementedError(f"gen_reshape: pad_value on a {input_tensor.dtype} output with tile padding")
        pad_bits = _pad_bits(pad_value, input_tensor.dtype)
    device = input_tensor.device()
    cores = _worker_cores(device, sub_core_grids)
    key = _cache_key(input_tensor, req, out_mc, cores, pad_bits)
    entry = _DESCRIPTOR_CACHE.get(key)
    # Refinement 12: the output is allocated before L1 is measured, so an L1 output's own pages are not counted as
    # room for the plan's CBs (exact, no margin).
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.TensorSpec(
            ttnn.Shape(list(out_shape)), input_tensor.dtype, input_tensor.layout, out_mc, tile=input_tensor.tile
        ),
        device,
    )
    budget = None
    if entry is None or entry[1] > L1_CHECK_BYTES:
        # A plan this large may not fit beside the L1 the caller holds: fit it to the free L1 instead.
        budget = _free_l1_budget(device)
        if budget is not None and (entry is None or entry[1] > budget):
            key = key + (budget,)
            entry = _DESCRIPTOR_CACHE.get(key)
    descriptor = None if entry is None else entry[0]
    plan = None
    if descriptor is None:
        global _active_l1_budget
        _active_l1_budget = budget
        try:
            plan = _plan_for(input_tensor, req, out_mc, cores, pad_bits)
        except Exception:
            ttnn.deallocate(output_tensor)  # a refusal leaves nothing allocated
            raise
        finally:
            _active_l1_budget = None
    if req.kind != "reshape":
        # Native returns a view here, which keeps the input's tensor topology.
        output_tensor.update_tensor_topology(input_tensor.tensor_topology())
    if descriptor is None:
        if output_tensor.buffer_num_pages() != plan.out_pages:
            raise RuntimeError(
                f"gen_reshape: output holds {output_tensor.buffer_num_pages()} pages, geometry expects {plan.out_pages}"
            )
        if isinstance(plan, _RmPlan) and output_tensor.buffer_aligned_page_size() != plan.out_page_slot_bytes:
            raise RuntimeError(
                f"gen_reshape: output page slot is {output_tensor.buffer_aligned_page_size()} B, "
                f"{plan.regime} assumes {plan.out_page_slot_bytes} B"
            )
        descriptor = _build_descriptor(plan, input_tensor, output_tensor)
        _DESCRIPTOR_CACHE[key] = (descriptor, plan.l1_bytes_per_core)
    else:
        addresses = [input_tensor.buffer_address(), output_tensor.buffer_address()]
        for kernel in descriptor.kernels:
            kernel.common_runtime_args = addresses
    return ttnn.generic_op([input_tensor, output_tensor], descriptor)


def describe_plan(
    input_tensor: ttnn.Tensor, shape, padded_shape=None, *, memory_config=None, sub_core_grids=None
) -> dict:
    """The plan gen_reshape selects for this call (BB-08, BB-21). Validates; never dispatches."""
    _check_axes(input_tensor)
    req = _resolve_request(input_tensor, shape, padded_shape)
    out_shape = req.out_shape
    out_mc = _output_memory_config(input_tensor, out_shape, memory_config)
    plan = _plan_for(input_tensor, req, out_mc, _worker_cores(input_tensor.device(), sub_core_grids))
    roles = []
    for mover in range(plan.movers):
        _, processor = MOVERS[mover]
        noc = MOVER_NOCS[mover]
        for xy, begin, count, *halves in plan.roles[mover]:
            if isinstance(plan, _BandPlan):  # tile_bands: (parity, item_begin, item_count); units = atoms
                halves = (halves[0], halves[0] + 1)
            half_lo, half_hi = halves or (0, 2)
            roles.append(
                {
                    "core": xy,
                    "mover": mover,
                    "risc": processor.name,
                    "noc": noc.name,
                    "atom_begin": begin,
                    "atom_count": count,
                    "half_lo": half_lo,  # face-column halves of each atom this mover handles
                    "half_hi": half_hi,
                }
            )
    return {
        # True: gen_reshape returns a view for this call and never dispatches the plan below (Refinement 5).
        "stock_view": (req.kind != "reshape" and _tensor_view is not None)
        or (
            req.kind == "reshape"
            and stock_reshape_is_view(tuple(int(d) for d in input_tensor.shape), out_shape, input_tensor.layout)
        ),
        "kind": req.kind,
        "regime": plan.regime,
        "read_lanes": getattr(plan, "read_lanes", 1),
        "output_shape": out_shape,
        "num_cores": plan.num_cores,
        "core_ranges": plan.core_ranges(),
        "atoms_total": plan.atoms_total,
        "atom_rows": plan.atom_rows,
        "block_atoms": plan.block_atoms,
        "max_blocks_per_mover": -(-max(r["atom_count"] for r in roles) // plan.block_atoms),
        "src_face_rows_bound": plan.src_face_rows_bound,
        "stage_bytes": plan.stage_bytes,
        "image_bytes": plan.image_bytes,
        "plan_bytes": plan.plan_bytes,
        "l1_bytes_per_core": plan.l1_bytes_per_core,
        "shared_read": getattr(plan, "shared_read", False),
        "bank_split": getattr(plan, "bank_split", False),
        "roles": roles,
    }


def _support_doc():
    """The docstring's support section, derived from SUPPORTED / EXCLUSIONS in ttnn.reshape's own format (ttnn's
    docstring-driven tests parametrize from the op's "Supported dtypes and layouts" table and Memory Support list)."""

    def name(value):
        return str(value).split(".")[-1]

    groups = {}  # layouts -> dtypes, in SUPPORTED order
    for dtype in SUPPORTED["dtype"]:
        layouts = tuple(
            name(layout) for layout in SUPPORTED["layout"] if {"dtype": dtype, "layout": layout} not in EXCLUSIONS
        )
        if layouts:
            groups.setdefault(layouts, []).append(name(dtype))
    rows = "".join(
        f"           * - {', '.join(dtypes)}\n             - {', '.join(layouts)}\n"
        for layouts, dtypes in groups.items()
    )
    return (
        "\n\n    Note:\n        Supported dtypes and layouts:\n\n        .. list-table::\n           :header-rows: 1\n\n"
        "           * - Dtypes\n             - Layouts\n"
        f"{rows}\n"
        "        ``BFLOAT8_B`` and ``BFLOAT4_B`` copies that re-tile partial face-rows re-quantize each output face-row "
        "as native's ``BFLOAT16`` round trip does.\n\n"
        "    Memory Support:\n"
        "        - Interleaved: DRAM and L1\n"
        "        - Sharded: HEIGHT_SHARDED, WIDTH_SHARDED and BLOCK_SHARDED input and output\n"
    )


gen_reshape.__doc__ = (gen_reshape.__doc__ or "") + _support_doc()
