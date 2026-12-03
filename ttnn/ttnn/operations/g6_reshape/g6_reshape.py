# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""g6_reshape: torch.reshape on the logical values, laid out again in the input's own layout.

Where native ttnn.reshape returns a view of the input's buffer (last dim unchanged and, for TILE, no tile
padding moves; stock_reshape_is_view), g6_reshape returns that same view and launches no program. Every
other call: one generic_op dispatch, data-movement kernels only. Output-stationary: each mover owns whole output
atoms, gathers their input face-rows into L1 staging with coalesced reads, permutes them into an
image in output byte order with RISC-V copies, and writes contiguous output runs. TILE inputs take
tile_face_row / tile_element_run (g6_reshape_mover.cpp); ROW_MAJOR inputs take rm_row_gather
(g6_reshape_rm_mover.cpp: atom = one DRAM-alignment chunk of an output page slot, folded bank-affine so a
block stores as one write per bank); ROW_MAJOR calls whose two row sizes are multiples of the buffer alignment take
rm_page_runs (whole output pages moved by NoC alone). Refinement 6: inputs may be DRAM / L1 interleaved or L1
height / width / block sharded (Refinement 6b: TILE sharded copies take native's output shard placement), bfloat8_b (views, whole-face-row copies and re-quantizing
element-run copies, Refinement 6c), and the
three-argument form reshape(x, shape, padded_shape). Design: op_design.md; L1 accounting: l1_ledger.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import ttnn
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

KERNEL = Path(__file__).parent / "kernels" / "g6_reshape_mover.cpp"
RM_KERNEL = Path(__file__).parent / "kernels" / "g6_reshape_rm_mover.cpp"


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
    "dtype": [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.bfloat8_b],
    "layout": [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
}

EXCLUSIONS = [
    # bfloat8_b is a tile (block-float) format: a ROW_MAJOR bfloat8_b tensor cannot be built.
    {"dtype": ttnn.bfloat8_b, "layout": ttnn.ROW_MAJOR_LAYOUT},
]

# Refinement 6: placements g6_reshape accepts (the output always keeps the input's placement on a view or an
# interleaved copy). Sharded inputs: L1 HEIGHT / WIDTH / BLOCK; their copies are gated in _copy_refusal.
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

# Refinement 6b: read runs the tile image path's gather keeps open at once (g6_reshape_mover.cpp kReadLanes), per input
# placement. Output face-rows alternating between input pages (a W halving / doubling) then coalesce into one read per
# contiguous face-row range instead of one per face-row. That pays where read REQUESTS bind: a sharded input's few
# source cores serve every mover's reads (measured, 5 sharded copies: 2 lanes 0.74-0.90x of 1 lane, 4 lanes worse
# than 2). On interleaved inputs the requests spread over every bank and the lane bookkeeping in the walk costs more
# than it saves (2 lanes measured +6-11% on four L1 interleaved copies), so they keep 1: the single open run issued
# during the walk (pre-6b program). bfloat8_b: always 1.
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

# BB-05: L1 the model leaves to the op on every core.
L1_OP_BUDGET = 1347776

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
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _int_entries(shape, what):
    """A list / tuple / ttnn.Shape of ints (the models pass ttnn.Shape objects too)."""
    try:
        return [int(s) for s in shape]
    except TypeError as exc:
        raise ValueError(f"g6_reshape: {what} must be a list, tuple or ttnn.Shape of ints, got {shape!r}") from exc


def _resolve_shape(numel, shape):
    entries = _int_entries(shape, "shape")
    if not 1 <= len(entries) <= 4:
        raise ValueError(f"g6_reshape: output rank must be 1..4, got {len(entries)}")
    if any(s == 0 or s < -1 for s in entries):
        raise ValueError(f"g6_reshape: shape entries must be positive or a single -1, got {entries}")
    inferred = [i for i, s in enumerate(entries) if s == -1]
    if len(inferred) > 1:
        raise ValueError(f"g6_reshape: at most one -1 entry, got {entries}")
    if inferred:
        known = math.prod(s for s in entries if s != -1)
        if numel % known != 0:
            raise ValueError(f"g6_reshape: cannot infer -1 in {entries} for {numel} elements")
        entries[inferred[0]] = numel // known
    if math.prod(entries) != numel:
        raise ValueError(f"g6_reshape: shape {entries} holds {math.prod(entries)} elements, input holds {numel}")
    return tuple(entries)


def _natural_padded(shape, layout):
    """The padded shape a tensor of logical `shape` gets in `layout` (TILE: last two dims up to the tile)."""
    if layout != ttnn.TILE_LAYOUT:
        return tuple(shape)
    padded = list(shape)
    for k in range(1, min(2, len(padded)) + 1):
        padded[-k] = -(-padded[-k] // TILE) * TILE
    return tuple(padded)


def _is_sharded(memory_config):
    return memory_config.memory_layout in _SHARDED_LAYOUTS


def _check_placement(input_tensor):
    memory_config = input_tensor.memory_config()
    interleaved = memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and memory_config.buffer_type in (
        ttnn.BufferType.DRAM,
        ttnn.BufferType.L1,
    )
    sharded = _is_sharded(memory_config) and memory_config.buffer_type == ttnn.BufferType.L1
    if not (interleaved or sharded):
        raise UnsupportedAxisValue(
            f"g6_reshape: input must be DRAM / L1 interleaved or L1 height / width / block sharded, got {memory_config}"
        )


def _resolve_padded_form(input_tensor, shape, padded_shape):
    """Three-argument form reshape(x, shape, padded_shape). Returns (out_shape, relabel):
    - padded_shape is the natural padding of a volume-preserving `shape`: the two-argument call (relabel False);
    - else a pure relabel of the input's buffer (same padded volume, same page layout: last padded dim kept and, in
      TILE, tile-aligned padded heights; a sharded input keeps its padded shape exactly): relabel True, served as a
      metadata view like native;
    - anything else is refused."""
    logical = _int_entries(shape, "shape")
    padded = tuple(_int_entries(padded_shape, "padded_shape"))
    layout = input_tensor.layout
    numel = math.prod(int(d) for d in input_tensor.shape)
    if not 1 <= len(logical) <= 4 or len(padded) != len(logical):
        raise ValueError(f"g6_reshape: shape {logical} and padded_shape {list(padded)} must have one rank in 1..4")
    if -1 in logical and padded == _natural_padded(tuple(_resolve_shape(numel, logical)), layout):
        logical = list(_resolve_shape(numel, logical))
    if any(s < 1 for s in logical) or any(l > p for l, p in zip(logical, padded)):
        raise ValueError(f"g6_reshape: shape {logical} must be positive and within padded_shape {list(padded)}")
    logical = tuple(logical)
    if padded == _natural_padded(logical, layout) and math.prod(logical) == numel:
        return logical, False
    in_padded = tuple(int(d) for d in input_tensor.padded_shape)
    relabel = (
        math.prod(padded) == math.prod(in_padded)
        and padded[-1] == in_padded[-1]
        and (layout != ttnn.TILE_LAYOUT or (len(padded) >= 2 and padded[-2] % TILE == 0 and padded[-1] % TILE == 0))
        and (not _is_sharded(input_tensor.memory_config()) or padded == in_padded)
    )
    if not relabel:
        raise ValueError(
            f"g6_reshape: padded_shape {list(padded)} for shape {list(logical)} is neither the natural padding of a "
            f"volume-preserving reshape nor a relabel of the input's padded shape {list(in_padded)}"
        )
    return logical, True


def validate(input_tensor, shape, padded_shape=None):
    """Support refusal (SUPPORTED, then EXCLUSIONS), placement guard, then shape checks. Returns the
    resolved output (logical) shape."""
    return _validate(input_tensor, shape, padded_shape)[0]


def _validate(input_tensor, shape, padded_shape):
    axes = {"dtype": input_tensor.dtype, "layout": input_tensor.layout}
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"g6_reshape: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"g6_reshape: unsupported combination (refinement candidate): {exc}")

    _check_placement(input_tensor)

    in_shape = tuple(int(d) for d in input_tensor.shape)
    if not 1 <= len(in_shape) <= 4:
        raise ValueError(f"g6_reshape: input rank must be 1..4, got {len(in_shape)}")
    if padded_shape is None:
        return _resolve_shape(math.prod(in_shape), shape), False
    return _resolve_padded_form(input_tensor, shape, padded_shape)


def native_sharded_output_config(input_mc, out_padded_shape):
    """Refinement 6b: the MemoryConfig native ttnn.reshape gives the output of a COPY of a TILE input sharded as
    `input_mc` (L1 height / width / block, ROW_MAJOR orientation), whose output padded shape is `out_padded_shape`;
    None where the rule is not derived (that call stays refused). Observed on 400+ native samples
    (test_g6_reshape_sharded_copy.py), with R = flat padded rows, W = padded width, Rt / Wt their tile counts:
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


def _output_memory_config(input_tensor, out_shape):
    """The output's MemoryConfig on a copy: the input's own when interleaved, native's derived placement when
    sharded (None: not derived, the copy is refused)."""
    input_mc = input_tensor.memory_config()
    if not _is_sharded(input_mc):
        return input_mc
    if input_tensor.layout != ttnn.TILE_LAYOUT:
        return None  # ROW_MAJOR sharded: native's output placement not derived
    return native_sharded_output_config(input_mc, _natural_padded(out_shape, ttnn.TILE_LAYOUT))


def _copy_refusal(input_tensor, out_shape):
    """Why g6_reshape refuses to COPY this call (native launches a program for it), or None."""
    if _is_sharded(input_tensor.memory_config()) and _output_memory_config(input_tensor, out_shape) is None:
        return (
            "a sharded input whose reshape is not a view and whose native output shard placement is not derived "
            "(ROW_MAJOR, COL_MAJOR orientation, multi-range block grid or rank-1 output)"
        )
    # bfloat8_b partial face-rows (Refinement 6c): served; the mover re-quantizes them as native's bfloat16 round trip does.
    return None


# ---------------------------------------------------------------------------
# Stock view (Refinement 5): the calls native ttnn.reshape serves with no device program
# ---------------------------------------------------------------------------


def stock_reshape_is_view(in_shape, out_shape, layout) -> bool:
    """True when native ttnn.reshape returns a view of the input's buffer for this call (no device program).

    Native rule (reshape_dispatch, output config = the input's own, as g6_reshape always keeps it; for a DRAM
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
    return in_h == out_h or (in_h % TILE == 0 and out_h % TILE == 0)


def _stock_view(input_tensor, out_shape):
    """The tensor native ttnn.reshape returns on a view call: the input itself when nothing changes, else
    ttnn.view (native PerformView: same buffer and tensor topology, padded shape recomputed for the new logical
    shape). Metadata only: no device program."""
    if tuple(out_shape) == tuple(int(d) for d in input_tensor.shape) and tuple(out_shape) == tuple(
        int(d) for d in input_tensor.padded_shape
    ):
        return input_tensor
    return ttnn.view(input_tensor, ttnn.Shape(list(out_shape)))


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


class _CoreRangesMixin:
    def core_ranges(self):
        full_rows, rem = divmod(self.num_cores, self.grid_x)
        ranges = []
        if full_rows:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(self.grid_x - 1, full_rows - 1)))
        if rem:
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
        return ttnn.CoreRangeSet(ranges)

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
    grid_x: int
    num_cores: int
    roles: tuple  # per mover: tuple of ((x, y), atom_begin, atom_count, half_lo, half_hi)
    bfp8: bool = False  # bfloat8_b tiles (Refinement 6)
    read_lanes: int = 1  # Refinement 6b: open read runs of the gather (TILE_READ_LANES)
    exp_stage_off: int = 0  # bfloat8_b: offset of the exponent-row staging region in a staging slot
    exp_image_off: int = 0  # bfloat8_b: offset of the tiles' exponent sections in an image slot

    @property
    def l1_bytes_per_core(self):
        return _core_bytes(self.stage_slot_bytes, self.image_slot_bytes, self.plan_bytes)

    @property
    def out_pages(self):
        return self.dst.num_pages


def _round_up(x, m):
    return -(-x // m) * m


def _max_copies(trs, s_bound):
    """Copy entries of a block: <= s_bound pieces per output face-row, two face-rows per TRS."""
    return 2 * trs * s_bound


def _read_lanes(bfp8, sharded):
    return 1 if bfp8 else TILE_READ_LANES["sharded" if sharded else "interleaved"]


def _read_gap_bytes(face_row_bytes, read_lanes):
    if read_lanes == 1:
        return 0
    return face_row_bytes if TILE_READ_GAP_BYTES is None else TILE_READ_GAP_BYTES


def _slot_bytes(atoms, atom_rows, s_bound, face_row_bytes, dram_align, bfp8=False, read_lanes=1):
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
    if read_lanes > 1:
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


def _core_bytes(stage_slot, image_slot, plan):
    """L1 per core: every mover's staging and image at their buffer depths, plus its plan."""
    return MOVERS_PER_CORE * (STAGE_DEPTH * stage_slot + IMAGE_DEPTH * image_slot + plan)


def _split_atoms(atoms_total, grid, two_halves=None, atoms_share_tiles=False, min_core_atoms=1):
    """Atoms [0, atoms_total) over min(max_cores, atoms_total) cores taken row-major from the grid, each
    core's range split over its movers. Returns (num_cores, roles per mover, max atoms of any mover).

    Tile regimes pass two_halves(atom) -> bool; each role is then (xy, begin, count, half_lo, half_hi). Sub-atom
    half split (Perf 1, two_mover_split): both movers take the core's whole atom range and mover m does face-column
    half m. Carve-outs, each measured: atoms with one half (W_out % 32 in 1..16, only the last tile column, i.e.
    the core's last atom) would idle mover 1 (f120 +14%); with one atom per output tile (dst H <= atom_rows) and
    several atoms per core, both movers would walk every tile of the core (q364 +13%)."""
    max_cores = grid.x * grid.y if MAX_CORES is None else min(MAX_CORES, grid.x * grid.y)
    num_cores = min(max_cores, -(-atoms_total // min_core_atoms))
    roles = [[] for _ in range(MOVERS_PER_CORE)]
    max_mover_atoms = 0
    for i in range(num_cores):
        begin = i * atoms_total // num_cores
        count = (i + 1) * atoms_total // num_cores - begin
        xy = (i % grid.x, i // grid.x)
        if (
            two_halves is not None
            and MOVERS_PER_CORE == 2
            and count > 0
            and two_halves(begin + count - 1)
            and (count == 1 or atoms_share_tiles)
        ):
            for m in range(2):
                roles[m].append((xy, begin, count, m, m + 1))
            max_mover_atoms = max(max_mover_atoms, count)
            continue
        for m in range(MOVERS_PER_CORE):
            share = count // MOVERS_PER_CORE + (1 if m < count % MOVERS_PER_CORE else 0)
            roles[m].append((xy, begin, share) + ((0, 2) if two_halves is not None else ()))
            begin += share
            max_mover_atoms = max(max_mover_atoms, share)
    return num_cores, tuple(tuple(r) for r in roles), max_mover_atoms


def _split_units(atoms_total, grid, two_halves):
    """TILE_UNIT_SPLIT: one (atom, face-column half) unit per mover, units in atom order over cores taken row-major.
    Returns (num_cores, roles, 1), or None (the atom split applies). A mover left without a unit
    (odd unit count) gets an empty range."""
    units = []
    for a in range(atoms_total):
        units += [(a, 0, 1), (a, 1, 2)] if two_halves(a) else [(a, 0, 2)]
    max_cores = grid.x * grid.y if MAX_CORES is None else min(MAX_CORES, grid.x * grid.y)
    # Only where the atom split would stack atoms on a core (measured: (1,185)->(1,1,185,1), 12 atoms, 5.7 us on 12
    # cores vs 6.2 us on 6 under the unit split), and only while every mover can take one unit.
    if atoms_total <= max_cores or len(units) > max_cores * MOVERS_PER_CORE:
        return None
    num_cores = -(-len(units) // MOVERS_PER_CORE)
    roles = [[] for _ in range(MOVERS_PER_CORE)]
    for i in range(num_cores):
        xy = (i % grid.x, i // grid.x)
        for m in range(MOVERS_PER_CORE):
            u = i * MOVERS_PER_CORE + m
            a, lo, hi = units[u] if u < len(units) else (0, 0, 2)
            roles[m].append((xy, a, int(u < len(units)), lo, hi))
    return num_cores, tuple(tuple(r) for r in roles), 1


def _fit_block_atoms(max_mover_atoms, slot_bytes_fn):
    """The coarsest block (≤ the largest mover's share, ≤ MAX_BLOCK_ATOMS) whose CB_ALIGN-rounded
    footprint fits L1_OP_BUDGET. slot_bytes_fn(atoms) -> unrounded (stage slot, image slot, plan) bytes,
    linear in atoms. Returns (block_atoms, rounded slot bytes)."""
    bytes_per_atom = _core_bytes(*slot_bytes_fn(1))
    l1_cap_atoms = L1_OP_BUDGET // bytes_per_atom
    if l1_cap_atoms < 1:
        raise ValueError(f"g6_reshape: one atom needs more than {L1_OP_BUDGET} B of L1 per core")
    block_atoms = max(1, min(max_mover_atoms, l1_cap_atoms))
    if MAX_BLOCK_ATOMS is not None:
        block_atoms = max(1, min(block_atoms, MAX_BLOCK_ATOMS))
    while True:
        slots = tuple(_round_up(b, CB_ALIGN) for b in slot_bytes_fn(block_atoms))
        total = _core_bytes(*slots)
        if total <= L1_OP_BUDGET or block_atoms == 1:
            break
        block_atoms -= 1
    if total > L1_OP_BUDGET:
        raise ValueError(f"g6_reshape: {total} B of L1 per core exceeds the {L1_OP_BUDGET} B budget")
    return block_atoms, slots


def _make_plan(in_shape, out_shape, elem, grid, dram_align, bfp8=False, sharded=False):
    """bfp8: bfloat8_b tiles (elem = 1 mantissa byte). Face-row moves carry each row's exponent byte; element-run moves
    (Refinement 6c) re-quantize every output face-row under a new shared exponent, as native's bfloat16 round trip does.
    """
    src, dst = _Geometry.of(in_shape), _Geometry.of(out_shape)
    face_row_bytes = FACE * elem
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

    read_lanes = _read_lanes(bfp8, sharded)
    two_halves = lambda a: dst.W - TILE * (a // atoms_per_col) > FACE
    split = _split_units(atoms_total, grid, two_halves) if TILE_UNIT_SPLIT["bfp8" if bfp8 else "other"] else None
    if split is None:
        split = _split_atoms(atoms_total, grid, two_halves=two_halves, atoms_share_tiles=dst.H > atom_rows)
    num_cores, roles, max_mover_atoms = split

    # Unrounded footprint is linear in atoms, so one atom gives the BB-05 cap on block_atoms.
    block_atoms, (stage_slot, image_slot, plan_bytes) = _fit_block_atoms(
        max_mover_atoms, lambda n: _slot_bytes(n, atom_rows, s_bound, face_row_bytes, dram_align, bfp8, read_lanes)
    )
    max_copies = _max_copies(block_atoms * atom_rows, s_bound)
    exp_stage_off, exp_image_off = _bfp8_regions(max_copies, block_atoms * atom_rows, face_row_bytes, dram_align)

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
        grid_x=grid.x,
        num_cores=num_cores,
        roles=roles,
        bfp8=bfp8,
        read_lanes=read_lanes,
        exp_stage_off=exp_stage_off if bfp8 else 0,
        exp_image_off=exp_image_off if bfp8 else 0,
    )


@dataclass(frozen=True)
class _RmPlan(_CoreRangesMixin):
    """rm_row_gather: page = one logical row; atom = one A-byte chunk of an output page slot
    (align(W_out·e, A) bytes), folded bank-affine on the device (see g6_reshape_rm_mover.cpp)."""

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
    grid_x: int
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
        return _core_bytes(self.stage_slot_bytes, self.image_slot_bytes, self.plan_bytes)

    def mover_runtime_args(self, mover, core_index):
        """[atom_begin, atom_count] (+ [core_begin, core_count, role] under the shared read). Role: 0 waits for
        the partner's read, 1 reads alone (the partner owns no atoms), 2 reads and signals the partner. The
        reader is the mover whose NoC matches the core's checkerboard parity, so readers split evenly over the
        NoCs, unless that mover owns no atoms."""
        (x, y), begin, count = self.roles[mover][core_index]
        if not self.shared_read:
            return [begin, count]
        shares = [self.roles[m][core_index] for m in range(MOVERS_PER_CORE)]
        core_begin = shares[0][1]
        core_count = sum(share[2] for share in shares)
        reader = (x + y) % MOVERS_PER_CORE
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


def _make_rm_plan(in_shape, out_shape, elem, grid, dram_align, l1_banks=False):
    """dram_align: the buffer's page-slot alignment (DRAM, or L1 for an L1 interleaved tensor: l1_banks)."""
    numel = math.prod(in_shape)
    w_in, w_out = in_shape[-1], out_shape[-1]
    atom_elems = dram_align // elem
    atoms_per_page = -(-(w_out * elem) // dram_align)
    rows_out = numel // w_out
    atoms_total = rows_out * atoms_per_page
    # Input pieces of one atom: atom_elems consecutive stream elements cross at most this many input rows.
    s_bound = min(atom_elems, -(-(atom_elems - 1) // w_in) + 1)
    if RM_FOLD not in ("linear", "bank"):
        raise ValueError(f"g6_reshape: RM_FOLD must be 'linear' or 'bank', got {RM_FOLD!r}")
    read_gap = dram_align if RM_READ_GAP_BYTES is None else RM_READ_GAP_BYTES
    if not 0 <= read_gap <= dram_align:
        raise ValueError(f"g6_reshape: RM_READ_GAP_BYTES must be in [0, {dram_align}], got {read_gap}")

    page_runs = RM_PAGE_RUNS and (w_in * elem) % dram_align == 0 and (w_out * elem) % dram_align == 0
    if page_runs:
        # atom = one output page; staging holds a block's stream range (+ A of slack to start it aligned).
        atoms_per_page, atoms_total, s_bound = 1, rows_out, 1
        slot_fn = lambda n: (n * w_out * elem + dram_align, 0, 0)
    else:
        slot_fn = lambda n: _rm_slot_bytes(n, s_bound, dram_align, read_gap, RM_FOLD == "linear")
    num_cores, roles, max_mover_atoms = _split_atoms(
        atoms_total, grid, min_core_atoms=max(1, -(-RM_PAGE_RUNS_MIN_CORE_BYTES // (w_out * elem))) if page_runs else 1
    )
    block_atoms, (stage_slot, image_slot, plan_bytes) = _fit_block_atoms(max_mover_atoms, slot_fn)
    # The shared read stages the core's whole range (every mover's single block) in one CB.
    shared_read = (
        not page_runs
        and RM_SHARED_READ
        and RM_FOLD == "linear"
        and MOVERS_PER_CORE > 1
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
        grid_x=grid.x,
        num_cores=num_cores,
        roles=roles,
        shared_read=shared_read,
        # L1 interleaved: the L1 bank count's parity is a device define, so the bank split (NB a multiple of the
        # mover count) stays DRAM-only.
        bank_split=shared_read and RM_BANK_SPLIT and atoms_per_page == 1 and not l1_banks,
        l1_banks=l1_banks,
        page_runs=page_runs,
    )


def _buffer_alignment(tensor):
    """The page-slot alignment of the tensor's buffer (input and output share the placement): DRAM or L1."""
    if tensor.memory_config().buffer_type == ttnn.BufferType.L1:
        return ttnn.get_l1_alignment()
    return ttnn.get_dram_alignment()


def _plan_for(input_tensor, out_shape):
    device = input_tensor.device()
    in_shape = tuple(int(d) for d in input_tensor.shape)
    if input_tensor.layout == ttnn.ROW_MAJOR_LAYOUT:
        if tuple(int(d) for d in input_tensor.padded_shape) != in_shape:
            raise RuntimeError(f"g6_reshape: ROW_MAJOR input with padding {input_tensor.padded_shape} is not supported")
        plan = _make_rm_plan(
            in_shape,
            out_shape,
            input_tensor.element_size(),
            device.compute_with_storage_grid_size(),
            _buffer_alignment(input_tensor),
            input_tensor.memory_config().buffer_type == ttnn.BufferType.L1,
        )
        if input_tensor.buffer_num_pages() != plan.rows_in:
            raise RuntimeError(
                f"g6_reshape: input holds {input_tensor.buffer_num_pages()} pages, geometry expects {plan.rows_in}"
            )
        return plan
    bfp8 = input_tensor.dtype == ttnn.bfloat8_b
    plan = _make_plan(
        in_shape,
        out_shape,
        1 if bfp8 else input_tensor.element_size(),
        device.compute_with_storage_grid_size(),
        ttnn.get_dram_alignment(),
        bfp8,
        _is_sharded(input_tensor.memory_config()),
    )
    if input_tensor.buffer_num_pages() != plan.src.num_pages:
        raise RuntimeError(
            f"g6_reshape: input holds {input_tensor.buffer_num_pages()} pages, geometry expects {plan.src.num_pages}"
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
        int(plan.bfp8),
        plan.exp_stage_off,
        plan.exp_image_off,
        plan.read_lanes,
        _read_gap_bytes(FACE * plan.elem, plan.read_lanes),
    ]


def _store_direct(plan):
    """Perf 1: tile_face_row with one logical row per output tile (H_out == 1) writes its output face-rows
    straight from staging (plan-free). Carve-out, not an allow-list: elsewhere the image path's merged writes
    (2-16 face-rows per write) are needed; tile_element_run pieces are element-granular (inexpressible
    without the image), and per-face-row writes on H_out > 1 measured slower (host_move_list zero-copy
    variant: q349 3341 vs 2937 ns with merged writes)."""
    return plan.regime == "tile_face_row" and plan.dst.H == 1 and not plan.bfp8


def _rm_compile_args(plan, cb_stage, cb_image, cb_plan, mover):
    # Under the shared read the staging slot is the core's: every mover's slot, pooled in one CB.
    stage_slot_bytes = plan.stage_slot_bytes * (MOVERS_PER_CORE if plan.shared_read else 1)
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
        MOVERS_PER_CORE,
        int(plan.l1_banks),
        int(plan.page_runs),
    ]


def _build_descriptor(plan, input_tensor, output_tensor):
    core_ranges = plan.core_ranges()
    in_accessor = ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
    out_accessor = ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
    common_args = [input_tensor.buffer_address(), output_tensor.buffer_address()]
    row_major = isinstance(plan, _RmPlan)
    kernel_source = RM_KERNEL if row_major else KERNEL
    compile_args_fn = _rm_compile_args if row_major else _tile_compile_args

    # rm shared read: every mover stages into mover 0's staging CB, which pools all movers' slots.
    shared_read = row_major and plan.shared_read
    kernels = []
    cbs = []
    semaphores = []
    if shared_read:
        semaphores.append(ttnn.SemaphoreDescriptor(id=SHARED_READ_SEM, core_ranges=core_ranges, initial_value=0))
    for mover in range(MOVERS_PER_CORE):
        (cb_stage, cb_image, cb_plan), processor = MOVERS[mover]
        noc = MOVER_NOCS[mover]
        stage_cb = MOVERS[0][0][0] if shared_read else cb_stage
        stage_bytes = (MOVERS_PER_CORE * plan.stage_bytes if mover == 0 else 0) if shared_read else plan.stage_bytes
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
        data_fmt = ttnn.uint32 if input_tensor.dtype == ttnn.bfloat8_b else input_tensor.dtype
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


def _cache_key(input_tensor, out_shape):
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    return (
        tuple(int(d) for d in input_tensor.shape),
        tuple(int(d) for d in input_tensor.padded_shape),
        out_shape,
        input_tensor.dtype,
        input_tensor.layout,
        str(input_tensor.memory_config()),
        device.id(),
        (grid.x, grid.y),
        _knobs(),
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _g6_reshape_impl(input_tensor: ttnn.Tensor, shape, padded_shape=None) -> ttnn.Tensor:
    """torch.reshape(input_tensor, shape) on the logical values, in the input's dtype, layout and
    memory configuration (a sharded TILE input's copy: native's output shard placement,
    native_sharded_output_config): a metadata-only view (no program) exactly where native ttnn.reshape returns one,
    otherwise one device program. `shape` / `padded_shape`: lists, tuples or ttnn.Shape. The optional
    padded_shape (native's three-argument form) is either the natural padding of `shape` (the two-argument call)
    or a relabel of the input's own padded shape, which native serves as a view."""
    out_shape, relabel = _validate(input_tensor, shape, padded_shape)
    if relabel:
        # Refinement 6: a view whose logical volume differs from the input's (the padding is relabelled, e.g. Qwen's
        # reshape(x[16,32,1536], (16,1,1536), (16,32,1536))). ttnn.view only takes volume-preserving logical
        # shapes, and the only Python API that sets a padded shape on a view is native reshape's metadata path,
        # which the relabel gate in _resolve_padded_form guarantees: same buffer, no device program.
        return ttnn.reshape(input_tensor, ttnn.Shape(list(out_shape)), ttnn.Shape([int(d) for d in padded_shape]))
    in_shape = tuple(int(d) for d in input_tensor.shape)
    if stock_reshape_is_view(in_shape, out_shape, input_tensor.layout):
        # Refinement 5: native serves this call as a view of the same buffer; a copy can only lose to it.
        # Refinement 6: the same rule holds on L1 interleaved, sharded and bfloat8_b inputs (probed against native).
        return _stock_view(input_tensor, out_shape)
    refusal = _copy_refusal(input_tensor, out_shape)
    if refusal is not None:
        raise ExcludedCell(f"g6_reshape: unsupported (refinement candidate): {refusal}")
    device = input_tensor.device()
    output_tensor = ttnn.allocate_tensor_on_device(
        ttnn.Shape(out_shape),
        input_tensor.dtype,
        input_tensor.layout,
        device,
        _output_memory_config(input_tensor, out_shape),
    )
    key = _cache_key(input_tensor, out_shape)
    descriptor = _DESCRIPTOR_CACHE.get(key)
    if descriptor is None:
        plan = _plan_for(input_tensor, out_shape)
        if output_tensor.buffer_num_pages() != plan.out_pages:
            raise RuntimeError(
                f"g6_reshape: output holds {output_tensor.buffer_num_pages()} pages, geometry expects {plan.out_pages}"
            )
        if isinstance(plan, _RmPlan) and output_tensor.buffer_aligned_page_size() != plan.out_page_slot_bytes:
            raise RuntimeError(
                f"g6_reshape: output page slot is {output_tensor.buffer_aligned_page_size()} B, "
                f"{plan.regime} assumes {plan.out_page_slot_bytes} B"
            )
        descriptor = _build_descriptor(plan, input_tensor, output_tensor)
        _DESCRIPTOR_CACHE[key] = descriptor
    else:
        addresses = [input_tensor.buffer_address(), output_tensor.buffer_address()]
        for kernel in descriptor.kernels:
            kernel.common_runtime_args = addresses
    return ttnn.generic_op([input_tensor, output_tensor], descriptor)


def describe_plan(input_tensor: ttnn.Tensor, shape, padded_shape=None) -> dict:
    """The plan g6_reshape selects for this call (BB-08, BB-21). Validates; never dispatches."""
    out_shape = validate(input_tensor, shape, padded_shape)
    plan = _plan_for(input_tensor, out_shape)
    roles = []
    for mover in range(MOVERS_PER_CORE):
        _, processor = MOVERS[mover]
        noc = MOVER_NOCS[mover]
        for xy, begin, count, *halves in plan.roles[mover]:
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
        # True: g6_reshape returns a view for this call and never dispatches the plan below (Refinement 5).
        "stock_view": stock_reshape_is_view(tuple(int(d) for d in input_tensor.shape), out_shape, input_tensor.layout),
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


# --- ttnn call signature (2026-12-03) ---

def _sig_refuse(op, **given):
    """ValueError for every argument given a value that is not its default and that this op cannot honour."""
    bad = {k: v for k, v in given.items() if v is not None}
    if bad:
        raise ValueError(f"%s: {', '.join(bad)} not supported (ttnn takes them; this op keeps the input's placement and dtype)" % op)


def _sig_same_placement(op, input_tensor, memory_config):
    """memory_config None or equal to the input's: the placement every one of this op's programs writes."""
    if memory_config is not None and memory_config != input_tensor.memory_config():
        raise ValueError(f"{op}: memory_config {memory_config} differs from the input's {input_tensor.memory_config()}: not supported")

def _g6_reshape_strict(input_tensor, shape, padded_shape=None, *, memory_config=None):
    _sig_same_placement("g6_reshape", input_tensor, memory_config)
    return _g6_reshape_impl(input_tensor, shape, padded_shape)


# --- native fallback (2026-12-03) ---
import functools as _functools

from ttnn.operations._op_contract import ExcludedCell as _ExcludedCell, UnsupportedAxisValue as _UnsupportedAxisValue

# True: a call this op cannot take (refused before any program is built: unsupported dtype, layout, rank, placement, an argument it does not
# have, ...) runs ttnn's own reshape and returns what ttnn returns, so the op takes every call ttnn takes. False: the strict contract of the
# golden suite, a refusal raises (the golden suites and the unit tests of this op set it).
NATIVE_FALLBACK = True
FALLBACK_CALLS = 0  # calls that ran ttnn's own op
_FALLBACK_ERRORS = (_ExcludedCell, _UnsupportedAxisValue, ValueError, TypeError, NotImplementedError, AttributeError, KeyError, IndexError)

def _prefer_native(args, kwargs):
    return False


@_functools.wraps(_g6_reshape_strict)
def g6_reshape(*args, **kwargs):
    global FALLBACK_CALLS
    if not NATIVE_FALLBACK:
        return _g6_reshape_strict(*args, **kwargs)
    if _prefer_native(args, kwargs):
        FALLBACK_CALLS += 1
        return ttnn.reshape(*args, **kwargs)
    try:
        return _g6_reshape_strict(*args, **kwargs)
    except _FALLBACK_ERRORS:
        FALLBACK_CALLS += 1
        return ttnn.reshape(*args, **kwargs)
    except RuntimeError as exc:  # a refusal of this op's own validation, raised before any program is built
        if not str(exc).startswith("g6_"):
            raise
        FALLBACK_CALLS += 1
        return ttnn.reshape(*args, **kwargs)
