# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_reduce: PyTorch's reductions as one fused TTNN program per call (registry model).

Phase 0 builds float32 `sum` / `mean` over x's last dim with keepdim (op_design.md). Two regimes, chosen by
`select_cores_per_row` from (tile rows T, W tiles Wt, grid cores P):

- row_split (G == 1): each core streams whole tile rows; one reduce() call per core.
- w_split_gather (G >= 2): each tile row's Wt tiles are split over G cores; contributors send their float32 partial
  to the group's root (NoC write + semaphore), and the root combines it into the output tile. Refinement 3: the
  partial is the contributor's uncollapsed packer accumulator, signalled by a per-member flag write; the root
  packer-accumulates them onto its own and collapses once (kernels/aten_reduce_compute.cpp head).

Refinement 1 (masked_partial_tiles) adds non-aligned x in both regimes: the reader overwrites columns [W mod 32, 32)
of each row's last W tile with the op's identity by selection, and the writer zeroes rows [H mod 32, 32) of each
image's last output tile. Both are compile-time-gated, so the tile-aligned path is unchanged.

Refinement 2 (general_dims_strided_stream) adds any set of reduced dims and keepdim=False as a second compile-time
variant (the last-dim keepdim path above is unchanged). The work is a list of output tiles (OT), each made of units
(one collapsed tile each: kept outer dims x kept tile rows x kept tile cols, spread over the grid), each unit a
reduction stream (reduced outer dims x reduced H tiles x reduced W tiles) the reader walks with a mixed-radix cursor
(_stream_geometry). Compute folds each stream elementwise in float32 on the SFPU and collapses within the tile
(ROW / COL / ROW then COL / none); the writer assembles whole output tiles from the units' valid lanes (a keepdim=False
reduction moves a kept outer dim into the tile's rows), with zeros in every padding element. Few output tiles with
long streams split each stream over a group of cores with the same select_cores_per_row / gather structure.

Refinement 4 (index_carrying_select) adds amax / amin / max / min / argmax / argmin, float32, on the general stream
(every dim kind and keepdim; the last-dim keepdim path stays sum / mean only). Compute folds each stream elementwise
on the SFPU with an order key (NaN largest, -0 == +0) and an int32 index per lane, collapses within the tile with
ties to the smaller index, and the root of a group merges the members' (key, index) partials in member order. max /
min return (values, indices) from the one program; argmax / argmin return int32 indices (torch's int64 in its
holder); with dims None the index is the row-major flat index over x's logical shape.

Refinement 5 (bf16_in_fp32_dest) adds a bfloat16 x to every op and path above: x unpacks into the float32 DEST
(lossless), sums and means fold in float32 on the SFPU / packer, partials stay float32, and only the result CBs take
the output's bfloat16, so the packer rounds each result once (to nearest even). Selections are exact.

Refinement 7 (int32_bool) adds int32 and bool x and prod / all / any, every op on every dim kind / alignment /
keepdim (minus torch's undefined cells): an int32 sum runs the general sum on the reduce helper's Int32 SFPU path
(add_int_tile, wrapping mod 2^32; the reader masks the padding with 0); int32 selections run the R4 select with int
order keys (kernels/aten_reduce_select.hpp, INT KEYS); prod (every dtype), all, any and the bool sum run a third
compute variant on the general stream, the elementwise fold (kernels/aten_reduce_fold.hpp: a per-lane transform,
int add / or / float32 multiply / int32 multiply, padding masked by selection in compute). A bool x is held in bfloat16
as 0 / 1 and reuses R5's input path. Results take torch's dtypes in their holders (_result_dtype). The last-dim keepdim
variant stays float sum / mean only.

Refinement 6 (row-split perf): face_sparse_read (a last-dim x whose H mod 32 is in [1, 16] has rows 16-31 of each
image's last tile row as padding: the reader reads faces 0 / 1 of those tiles only), the packer fold for the float32
row split, and the reader's RowCursor for general-stream selections on the last-dim keepdim geometry.

Refinement 8 (greedy decoding's argmax over the vocabulary, (1, 151936)): two selection levers on the general stream.
row_packed_read (x's H is 1, the stream is x's W alone, 4-byte x): the reader reads only row 0 of each tile (one
1088-B span per tile into landing sub-blocks, then local NoC copies) and packs 32 tiles' rows per CB page, so compute
folds once per 32 tiles and collapses to a point. point_gather (single-element output tiles): members ship one 16-B
(key, index) chunk each into one root tile, the root masks the rest and collapses once, and G fills the grid. The
SCALAR collapse became a pairwise tree.

All of them are one program (one generic_op dispatch). The knob constants below are the single sources for every block
extent, buffer depth and the core assignment.
"""

from __future__ import annotations

import math
import struct

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_reduce_program_descriptor import (
    FACE_SPARSE_OT,
    FACE_SPARSE_RED,
    COLLAPSE_COL,
    COLLAPSE_NONE,
    COLLAPSE_ROW,
    COLLAPSE_SCALAR,
    PLACE_COL_TO_COL,
    PLACE_COL_TO_ROW,
    PLACE_DIRECT,
    PLACE_POINT,
    PLACE_ROW_TO_ROW,
    SELECT_OPS,
    CorePlan,
    ReducePlan,
    StreamGeometry,
    create_program_descriptor,
)

# ---------------------------------------------------------------------------------------------------------------------
# Verbatim from the prompt (feature_spec.py's expected tags come from this code).
# ---------------------------------------------------------------------------------------------------------------------

TILE = 32
DTYPE_CLASS = {
    "float32": "float32",
    "bfloat16": "bfloat16",
    "bool": "bool",
    "int64": "int32",
    "int32": "int32",
    "int16": "int32",
    "int8": "int32",
    "uint8": "int32",
}


def _canonical_dims(shape, dims):
    """The reduced dims as sorted indices into shape, torch's rule: None is every dim; -rank <= d < rank, once."""
    rank = len(shape)
    if dims is None:
        return tuple(range(rank))
    if len(dims) == 0:
        raise ValueError("aten_reduce: dims is empty (the caller resolves torch's dim=[])")
    for d in dims:
        if not -rank <= d < rank:
            raise ValueError(f"aten_reduce: dim {d} out of range for a rank-{rank} x")
    out = tuple(sorted({d % rank for d in dims}))
    if len(out) != len(dims):
        raise ValueError(f"aten_reduce: dims {tuple(dims)} name a dim twice")
    return out


def tag_dim_kind(inputs, axes):
    """last | second_last | last_two | outer | mixed: which of x's dims the reduction runs over."""
    shape, dims = inputs
    rank = len(shape)
    red = set(_canonical_dims(shape, dims))
    inner = red & {rank - 1, rank - 2}  # rank 1: only rank - 1 = 0 exists
    if red == inner:
        if inner == {rank - 1}:
            return "last"
        return "second_last" if inner == {rank - 2} else "last_two"
    return "outer" if not inner else "mixed"


def tag_alignment(inputs, axes):
    """tile_aligned when x's last two dims are multiples of 32 (rank 1: (W,) counts as (1, W))."""
    shape, _ = inputs
    h = shape[-2] if len(shape) > 1 else 1
    return "tile_aligned" if shape[-1] % TILE == 0 and h % TILE == 0 else "non_aligned"


INPUT_TAGGERS = {"dim_kind": tag_dim_kind, "alignment": tag_alignment}

# ---------------------------------------------------------------------------------------------------------------------
# 2. SUPPORTED (Phase 0 + Refinements 1, 2, 4, 5, 7) / 3. EXCLUSIONS
# ---------------------------------------------------------------------------------------------------------------------

SUPPORTED = {
    "op": ["sum", "mean", "prod", "amax", "amin", "max", "min", "argmax", "argmin", "all", "any"],
    "dtype": ["float32", "bfloat16", "int32", "bool"],
    "layout": [ttnn.TILE_LAYOUT],
    "keepdim": [True, False],
    "dim_kind": ["last", "second_last", "last_two", "outer", "mixed"],
    "alignment": ["tile_aligned", "non_aligned"],
}

EXCLUSIONS = []

# ---------------------------------------------------------------------------------------------------------------------
# Contract tables
# ---------------------------------------------------------------------------------------------------------------------

OPS = ("sum", "mean", "prod", "amax", "amin", "max", "min", "argmax", "argmin", "all", "any")
SRC_NAMES = ("float32", "bfloat16", "bool", "int64", "int32", "int16", "int8", "uint8")
_INTEGER_SRCS = ("int64", "int32", "int16", "int8", "uint8")
HOLDER = {
    "float32": ttnn.float32,
    "bfloat16": ttnn.bfloat16,
    "bool": ttnn.bfloat16,
    "int64": ttnn.int32,
    "int32": ttnn.int32,
    "int16": ttnn.int32,
    "int8": ttnn.int32,
    "uint8": ttnn.int32,
}


def _holder_name(dtype):
    """x's holder dtype as its src name (float32 / bfloat16 / int32), or None for any other dtype."""
    for name, holder in (("float32", ttnn.float32), ("bfloat16", ttnn.bfloat16), ("int32", ttnn.int32)):
        if dtype == holder:
            return name
    return None


def _result_dtype(op, src_name, x_dtype):
    """torch's result dtype of op on an x of torch dtype src_name, as its holder: sum / prod of a bool or an integer
    give int64 (int32 holder, wrapping), all / any give bool (bfloat16 0 / 1) or uint8 for a uint8 x (int32), and
    every other result keeps x's dtype (its holder: bool in bfloat16). Indices are int32 (allocated separately)."""
    integral = src_name == "bool" or src_name in _INTEGER_SRCS
    if op in ("sum", "prod"):
        return ttnn.int32 if integral else x_dtype
    if op in ("all", "any"):
        return ttnn.int32 if src_name == "uint8" else ttnn.bfloat16
    return x_dtype


def _dims_tuple(dims):
    """dims as the taggers take them: a tuple of ints, or None (every dim). An int d is (d,)."""
    if dims is None:
        return None
    if isinstance(dims, int):
        return (dims,)
    return tuple(int(d) for d in dims)


# ---------------------------------------------------------------------------------------------------------------------
# Knob constants (single sources; op_design.md "Knob constants")
# ---------------------------------------------------------------------------------------------------------------------

# Reader pipeline (trid_double_issue): blocks of READ_BATCH_TILES pages, INPUT_BUFFER_DEPTH blocks in flight, each with
# its own transaction id; compute starts on the first block. Measured on BH p150b (perf shapes, ns): block 8 / depth 2
# with one drain-everything barrier per block left compute idle until a core's whole slice had landed; block 1 /
# depth 12 is the best of {8/2, 4/2, 2/2, 2/6, 1/8, 1/12} on the W-split shapes and within noise on the row split.
READ_BATCH_TILES = 1  # pages per reader block: one transaction id, one barrier, one push (upper bound)
INPUT_BUFFER_DEPTH = 12  # reader blocks in flight; cb_input_tiles = depth x block pages
OUTPUT_BUFFER_DEPTH = 2  # cb_output_tiles capacity in tiles
COMBINE_WEIGHT = 1.0  # cost of one combine fold relative to one slice fold (select_cores_per_row; general dims)
# The last-dim variant's G inside the W-split regime (Refinement 3). Its slice folds through the packer (~190 cycles per
# float32 tile) and the root packer-folds the members' accumulators as they land, mostly overlapped with the arrivals,
# so one more member costs well under a slice tile (0.5). And ~20 cores folding at ~190 cycles per 4 KiB tile together
# match DRAM bandwidth (~350 B/cycle on BH p150b): past T * G = 20 the slice is DRAM-bound and more members only add
# NoC traffic and skew. Measured on BH (ns, G, final code with bank_stagger): (1,128,1024) mean 4: 3584, 5: 3593,
# 6: 3630, 8: 3741; (1,128,3072) sum 4: 6048, 5: 5996, 6: 5960, 8: 6219, 11: 6422; (64,5120) mean 8: 5937,
# 10: 5897, 12: 6189, 16: 6708. Without bank_stagger G was jagged (big sum G = 6: 6893-7128) where slices started on
# one bank.
LAST_DIM_COMBINE_WEIGHT = 0.5
DRAM_FOLD_CORES = 20
# bank_stagger (last dim): core c starts each row of its slice at the W tile that lies in DRAM bank c mod B (B banks,
# interleaved pages round-robin) and wraps, so the cores' first reads spread over every bank instead of piling onto
# the few their slices happen to start in (all on one bank when the slice width and Wt are multiples of B). False is
# the plain walk. Measured on BH p150b (ns, plain -> staggered): (64,5120) mean 6447-6775 -> 5870-5902,
# (1,16,128,128) sum 4744-4835 -> 3883-3936; (1,128,1024) mean and (1,128,3072) sum within noise (their slices already
# start on spread banks). A blind c mod (slice width) rotation instead cost (1,128,1024) ~5%.
BANK_STAGGER = True
MAX_CORES_PER_ROW = 64  # clamp on G: bounds the gather buffer at ceil((G - 1) / 2) <= 32 tiles
# The last-dim cross-tile float32 fold is the packer's (Refinement 3: copy_tile into DEST, the packer accumulates onto
# one float32 L1 tile, ~190 cycles per tile vs ~360 for the helper's copy_tile + add_binary_tile fold; Refinement 6
# made it the row split's too: q_norm -9%). Perf 2 retired the parked alternative (SLICE_FOLD "sfpu", the reduce
# helper's own fold + collapse): every last-dim collapse is now one raw SFPU pass (kernels: last_dim_finalize), and a
# W-split member ships its COLLAPSED row sums (1 KiB) instead of its 4-KiB accumulator.
# face_sparse_read (Refinement 6; op_design.md regime table): when x's H mod 32 is in [1, 16], rows [16, 32) of every
# image's last tile row are tile padding, i.e. the second half of each of its tile pages (faces 2 / 3). The last-dim
# reader then reads faces 0 / 1 only (half the page); the stale faces 2 / 3 of the CB slot feed only result rows
# 16-31, which the writer already zeroes (masked_partial_tiles' H step). False reads whole tiles.
# Perf 1: the general stream too (StreamCursor, and the general selections' RowCursor on the last-dim keepdim geometry),
# on x's last H tile, H kept or reduced. H kept: faces 2 / 3 feed only result rows / lanes >= 16, which no assembled
# placement copies and DIRECT's zero_output_padding zeroes. H reduced: rows [H mod 32, 32) (all of faces 2 / 3) are
# overwritten with the identity anyway (the reader's mask_tile_rows for sums; the compute select / fold masks).
# Measured (BH p150b, device ns, perf_experiments/general_face_sparse_read): (6,40,1000) d0 sum 5599 -> 4838,
# amax (4,33,1000) keepdim 9162 -> 8822; flat where compute binds ((4,33,1000) mean keepdim=False, CLIP pool), whose
# read stage still shrinks (-25% / -17% of x's bytes).
FACE_SPARSE_READ = True
# The last-dim row split's core count (Refinement 6, the rows-per-core vs grid trade). "min_cores": ceil(T / P) rows on
# every core but the last, on as few cores as that takes (Phase 0). "fill_grid": min(T, P) cores, T // cores rows each
# and one more on the last T mod cores (the last cores read fastest on NoC0): the same busiest core, the rest of the
# grid sharing the reads and the per-row compute. Measured on q_norm (1,128,16,128) (BH p150b, ns, 3-4 runs):
# min_cores (64 x 2 rows) 5272 / 5275 / 5300 / 5623, fill_grid (18 x 2 + 92 x 1 on 110 cores) 4945 / 5303 / 5352,
# extra rows on the first cores instead 5067: a null (the 2-row cores still set the end, and the reads are DRAM-bound),
# so the default stays the Phase 0 split, which dispatches fewer cores.
ROW_SPLIT_CORES = "min_cores"
# Refinement 8 (greedy decoding's argmax over the vocabulary, (1, 151936)): two selection-only levers on the general
# stream, each its own compile-time switch.
# row_packed_read: a selection whose x has ONE row per tile (x's H == 1, or a rank-1 x) and whose reduction stream is
# x's W alone (every other reduced dim of size 1), with 4-byte elements, has 31 padding rows in every tile it reads.
# The reader then reads only row 0 of each tile (64 B of face 0 + 64 B of face 1: 1/32 of the bytes) and packs the
# rows of up to 32 consecutive stream tiles into ONE CB tile (dense row r = stream tile r of the block); compute folds
# the packed tile with lane index base + 32 r + c and collapses it to a point (SCALAR), so the select fold runs once per
# 32 source tiles. False reads and folds whole tiles. Measured (1,151936) argmax: see op_requirements.md R8.
# Perf 1: a 2-byte x (bfloat16, and bool held in bf16) takes it too, through the landing path only (a bf16 row is 32 B,
# below Blackhole's 64-B DRAM read alignment, so the direct two-reads-per-tile path cannot place it; the landing read
# lands at a 64-B-aligned slot and only local L1 -> L1 copies, 16-B aligned, touch the 32-B rows). Measured (BH p150b,
# device ns): bf16 max (1,32000) 13843 -> 7190, bf16 argmax (1,151936) 41042 -> 15281, bool amax (1,40000)
# 12973 -> 6501, bf16 max (4,1,32000) 77693 -> 43033 (perf_experiments/bf16_row_packed).
ROW_PACKED_READ = True
# row_packed_read's DRAM requests (Refinement 8): the read is bound by the DRAM controllers' small-request rate
# (~0.47 requests / cycle chip-wide on BH p150b, the same on NoC0 and NoC1), not bytes. 0: two 64-B reads per tile
# straight into the packed page. SLOTS > 0: ONE read per tile of bytes [0, 1088) of its page (row 0's two face rows
# and the 15 face-0 rows between them) into reader-private landing sub-blocks of ROW_PACKED_LANDING_ROWS slots (SLOTS of
# them in flight, one transaction id each), then two local 64-B NoC writes per row into the packed page as each
# sub-block lands. Measured (1,151936) argmax, slowest reads: 2 x 64 B ~17.5 us, 1 x 1088 B alone ~13.9 us.
ROW_PACKED_LANDING_SLOTS = 8
ROW_PACKED_LANDING_ROWS = 8
# point_gather: a group whose output tile holds ONE element (the output's last two dims are 1 x 1) gathers each member's
# (key, index) pair as one 16-B chunk (chunk = member) of a single root tile per stream, instead of one full partial
# tile per member; the root masks the uncovered lanes by selection and runs ONE point collapse (ties -> the smaller
# index) instead of G full-tile merges. The gather buffer is one tile whatever G is, so G is no longer bounded by
# MAX_CORES_PER_ROW: it fills the grid (P // T) down to POINT_GATHER_MIN_TILES stream tiles per member, at most
# POINT_GATHER_MAX_CORES (the 16-B chunks of one 4 KiB tile). False keeps the full-tile merge (and MAX_CORES_PER_ROW).
POINT_GATHER = True
POINT_GATHER_MAX_CORES = 256
POINT_GATHER_MIN_TILES = 8
# Perf 1, the general stream's group threshold: a group (G >= 2) pays a fixed tail (each member collapses and ships its
# partial, the root waits for the slowest and combines, then stores) that a short stream does not earn back by splitting.
# An output tile whose stream is at most GROUP_MIN_STREAM_TILES sum-fold tile equivalents runs as a row split. A
# whole-tile selection's per-tile fold costs ~4x the sum's batched fold (~740-1000 vs ~250 cycles: SELECT_TILE_WEIGHT);
# the row_packed selection's per-tile cost is the sum's order or less. Measured (BH p150b, perf_experiments/
# general_group_policy, device ns, G = 1 vs the sqrt rule's G): pool (2,128,1024) d1 (S 8) 4629 vs 5361, CLIP bf16
# (2,77,768) d1 (S 6) 3327 vs 3619, BN (4,16,30,30) (S 4) 3139 vs 3365, (6,50,70) d0 3174 vs 3447, (2,320,1024) d1
# (S 20) 8556 vs 10041, (12,128,128) d0 (S 12) 4147 vs 4805, f32 / int32 prod (1024,256) (S 8) 6287 / 8121 vs 7289 /
# 8466, row_packed argmax (40,1,600) (S 19) 5317 vs 6447; groups win from S 32 ((4,256,512) d1: G 1 9376, G 4 7758)
# and for whole-tile selections at S 16 (max (2,256,256) d1: G 1 15821, G 4 9007). The G1 - G2 gap crosses zero near
# S 24 (S 20: -712 ns, S 32: +1293). Above the threshold the sqrt rule (select_cores_per_row) is unchanged.
GROUP_MIN_STREAM_TILES = 24
SELECT_TILE_WEIGHT = 4

_NOC_MAX_TRANSACTION_ID = 15  # transaction ids 1..15 (NOC_MAX_TRANSACTION_ID on Blackhole); one per block in flight
assert 1 <= INPUT_BUFFER_DEPTH <= _NOC_MAX_TRANSACTION_ID, "INPUT_BUFFER_DEPTH blocks need distinct transaction ids"
assert 0 <= ROW_PACKED_LANDING_SLOTS <= _NOC_MAX_TRANSACTION_ID, "one transaction id per landing sub-block"
assert ROW_PACKED_LANDING_SLOTS == 0 or 1 <= ROW_PACKED_LANDING_ROWS <= 32, "a sub-block fits one packed page"


def select_cores_per_row(
    tile_rows: int, w_tiles: int, num_cores: int, *, combine_weight: float = COMBINE_WEIGHT, fold_cores: int = None
) -> int:
    """G, the cores sharing one tile row (op_design.md, "Regime selection function", pinned).

    1 (row_split) when the tile rows alone fill at least half the grid; else round(sqrt(Wt / COMBINE_WEIGHT)) clamped
    to Wt, P // T (so T * G <= P: one tile row per group, a single-shot gather) and MAX_CORES_PER_ROW.
    With fold_cores (the last-dim variant, Refinement 3), the same regime, but G inside it is
    min(round(sqrt(Wt / combine_weight)), ceil(fold_cores / T)), same clamps, at least 2.
    """
    if 2 * tile_rows > num_cores:
        return 1
    g = int(math.sqrt(w_tiles / COMBINE_WEIGHT) + 0.5)
    g = min(g, w_tiles, num_cores // tile_rows, MAX_CORES_PER_ROW)
    if g < 2:
        return 1
    if fold_cores is not None:
        # Tuned G inside the W-split regime (the regime decision above is unchanged): balance the slice against the
        # combine at this variant's combine_weight, but use no more cores than it takes for the group folds to keep
        # pace with DRAM (fold_cores in all, so ceil(fold_cores / T) per tile row); past that the slice is
        # DRAM-bound and more members only lengthen the combine.
        g = int(math.sqrt(w_tiles / combine_weight) + 0.5)
        g = min(g, -(-fold_cores // tile_rows), w_tiles, num_cores // tile_rows, MAX_CORES_PER_ROW)
        g = max(g, 2)
    return g


# ---------------------------------------------------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------------------------------------------------


def validate(x, dims, *, op, keepdim=False, src=None, memory_config=None):
    """Contract checks (ValueError, op_design.md "Contract validation" order), then SUPPORTED, then EXCLUSIONS."""
    # 1. op
    if op not in OPS:
        raise ValueError(f"aten_reduce: op {op!r} is not one of {OPS}")
    # 2. src name
    if src is not None and src not in SRC_NAMES:
        raise ValueError(f"aten_reduce: src {src!r} is not one of {SRC_NAMES}")
    # 3. x's holder
    holder_name = _holder_name(x.dtype)
    if src is None:
        if holder_name is None:
            raise ValueError(f"aten_reduce: x dtype {x.dtype} is not a holder (float32, bfloat16, int32)")
    elif x.dtype != HOLDER[src]:
        raise ValueError(f"aten_reduce: x dtype {x.dtype} is not src {src}'s holder {HOLDER[src]}")
    # 4. rank-0 / empty x
    shape = tuple(int(d) for d in x.shape)
    if len(shape) == 0:
        raise ValueError("aten_reduce: x is rank 0 (pass a 0-dim tensor as shape [1])")
    if any(d == 0 for d in shape):
        raise ValueError(f"aten_reduce: x shape {shape} has a dim of size 0")
    # 5. dims
    dims_t = _dims_tuple(dims)
    red = _canonical_dims(shape, dims_t)
    # 6. / 7. index-returning ops take one dim
    if op in ("max", "min") and (dims_t is None or len(red) != 1):
        raise ValueError(f"aten_reduce: {op} takes exactly one dim (values and indices), got {dims}")
    if op in ("argmax", "argmin") and dims_t is not None and len(red) > 1:
        raise ValueError(f"aten_reduce: {op} takes one dim or None, got {dims}")
    # 8. torch raises for these
    src_name = src if src is not None else holder_name
    if op == "mean" and (src_name == "bool" or src_name in _INTEGER_SRCS):
        raise ValueError(f"aten_reduce: mean of a {src_name} x is undefined (torch raises)")
    if op in ("argmax", "argmin") and src_name == "bool":
        raise ValueError(f"aten_reduce: {op} of a bool x is undefined (torch raises)")
    # 9. placement
    if x.memory_config().is_sharded():
        raise ValueError("aten_reduce: x must be interleaved, not sharded")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError("aten_reduce: memory_config must be interleaved, not sharded")

    # 10. SUPPORTED, per axis
    axes = {
        "op": op,
        "dtype": DTYPE_CLASS[src_name],
        "layout": x.layout,
        "keepdim": bool(keepdim),
    }
    inputs = (shape, dims_t)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_reduce: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    # 11. EXCLUSIONS, per cell
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_reduce: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------------------------------------------------
# Plan (op_design.md "Plan derived from G", "Work Distribution")
# ---------------------------------------------------------------------------------------------------------------------


def _output_shape(shape, red, keepdim):
    """torch's result shape: reduced dims kept as 1 (keepdim) or dropped; a 0-dim result is [1]."""
    if keepdim:
        return [1 if i in red else d for i, d in enumerate(shape)]
    out = [d for i, d in enumerate(shape) if i not in red]
    return out if out else [1]


def _float32_bits(value: float) -> int:
    """The bits of float32(value), correctly rounded from the float64 value."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _stream_geometry(shape, red, keepdim) -> StreamGeometry:
    """The op's work as output tiles x units x reduction streams (op_design.md "general_dims_strided_stream";
    kernels/aten_reduce_reader.cpp file head). A rank-1 x (W,) is (1, W): a kept phantom H of size 1."""
    xs = list(shape) if len(shape) >= 2 else [1, shape[0]]
    redi = {d + len(xs) - len(shape) for d in red}
    rank = len(xs)
    hd, wd = rank - 2, rank - 1
    h, w = xs[hd], xs[wd]
    h_tiles, w_tiles = math.ceil(h / TILE), math.ceil(w / TILE)
    # x's tile-id stride per dim (page = ((outer flat) * Ht + ht) * Wt + wt)
    stride = [0] * rank
    stride[wd], stride[hd] = 1, w_tiles
    acc = h_tiles * w_tiles
    for i in reversed(range(rank - 2)):
        stride[i] = acc
        acc *= xs[i]

    # R4 index ops: an element's index is sum(coord_d * index_stride[d]) over the reduced dims d, index_stride[d] the
    # row-major stride inside the reduced dims (one dim: 1; dims None: x's logical flat index).
    index_stride = [0] * rank
    acc = 1
    for d in reversed(range(rank)):
        if d in redi:
            index_stride[d] = acc
            acc *= xs[d]

    # Reduction axes, inner -> outer, [extent, x tile-id stride, index stride per digit]. W and H stay their own axes
    # (their last tile's padding is masked); adjacent reduced outer dims merge when contiguous (the merged digit is
    # their row-major flat index, so the inner dim's index stride carries over); size-1 outer dims add nothing.
    red_axes = []
    h_axis = 0
    if wd in redi:
        red_axes.append([w_tiles, 1, TILE * index_stride[wd]])
    if hd in redi:
        h_axis = len(red_axes)
        red_axes.append([h_tiles, w_tiles, TILE * index_stride[hd]])
    n_fixed = len(red_axes)
    for i in reversed(range(rank - 2)):
        if i not in redi or xs[i] == 1:
            continue
        if len(red_axes) > n_fixed and red_axes[-1][0] * red_axes[-1][1] == stride[i]:
            red_axes[-1][0] *= xs[i]
        else:
            red_axes.append([xs[i], stride[i], index_stride[i]])

    # The output's dims, each mapped to the x dim it keeps.
    if keepdim:
        out_map = list(range(rank))
        out_dims = [1 if i in redi else xs[i] for i in range(rank)]
    else:
        out_map = [i for i in range(rank) if i not in redi]
        out_dims = [xs[i] for i in out_map]

    def tile_axis(j):
        """(tile extent, x tile-id stride per output tile, x tile-id stride per unit) of output dim j as a tile axis
        (the output's last two dims). A kept outer dim spreads one element per tile row / col (one unit each)."""
        i, size = out_map[j], out_dims[j]
        if i in redi:  # keepdim: a reduced dim of size 1
            return 1, 0, 0
        if i == wd:
            return math.ceil(size / TILE), 1, 0
        if i == hd:
            return math.ceil(size / TILE), w_tiles, 0
        return math.ceil(size / TILE), TILE * stride[i], stride[i]

    n_out = len(out_dims)
    out_w = out_dims[-1] if n_out >= 1 else 1
    out_h = out_dims[-2] if n_out >= 2 else 1
    owt, ow_stride, unit_col_stride = tile_axis(n_out - 1) if n_out >= 1 else (1, 0, 0)
    oht, oh_stride, unit_row_stride = tile_axis(n_out - 2) if n_out >= 2 else (1, 0, 0)
    ot_axes = []
    for j in range(n_out - 2):
        extent = out_dims[j]
        if extent == 1:
            continue
        s_ = stride[out_map[j]]
        if ot_axes and ot_axes[-1][1] == s_ * extent:  # contiguous with the next-outer axis: merge
            ot_axes[-1] = [ot_axes[-1][0] * extent, s_]
        else:
            ot_axes.append([extent, s_])
    ot_axes += [[oht, oh_stride], [owt, ow_stride]]

    w_red, h_red = wd in redi, hd in redi
    # general face_sparse_read: where x's H tile digit lives (the reader's fs_kind / fs_axis)
    if h_red:
        h_digit = (FACE_SPARSE_RED, h_axis)
    else:
        from_end = n_out - out_map.index(hd)
        assert from_end in (1, 2), "a kept H is one of the output's last two dims"
        h_digit = (FACE_SPARSE_OT, from_end)
    if w_red and h_red:
        collapse, placement = COLLAPSE_SCALAR, PLACE_POINT
    elif w_red:
        collapse = COLLAPSE_ROW
        placement = PLACE_COL_TO_COL if keepdim else PLACE_COL_TO_ROW
    elif h_red:
        collapse, placement = COLLAPSE_COL, PLACE_ROW_TO_ROW
    else:
        collapse, placement = COLLAPSE_NONE, PLACE_DIRECT
    return StreamGeometry(
        ot_axes=[tuple(a) for a in ot_axes],
        red_axes=[(a[0], a[1]) for a in red_axes],
        out_h=out_h,
        out_w=out_w,
        unit_row_stride=unit_row_stride,
        unit_col_stride=unit_col_stride,
        collapse=collapse,
        placement=placement,
        mask_w_cols=w % TILE if w_red else 0,
        mask_h_rows=h % TILE if h_red else 0,
        h_axis=h_axis,
        unit_stream=math.prod(a[0] for a in red_axes),
        reduced_count=math.prod(xs[i] for i in redi),
        num_output_tiles=math.prod(e for e, _ in ot_axes),
        red_index_strides=[a[2] for a in red_axes],
        lane_s_h=index_stride[hd] if hd in redi else 0,
        lane_s_w=index_stride[wd] if wd in redi else 0,
        x_h_mod=h % TILE,
        h_digit=h_digit,
    )


def _bank_stagger_rotation(c: int, first_page: int, core_w: int, num_banks: int) -> int:
    """The W tile (inside a core_w-tile slice starting at page first_page) core c's reader starts each row at, so its
    first read lands in DRAM bank c mod num_banks (bank_stagger); 0 (the plain walk) without BANK_STAGGER."""
    if not BANK_STAGGER:
        return 0
    rot = (c - first_page) % num_banks
    return rot if rot < core_w else rot % core_w


def _logical(c, grid):
    return ttnn.CoreCoord(c % grid.x, c // grid.x)


def _finish_plan(
    general, geo, g, cores, grid, h_tiles, h_valid_rows, face_sparse=False, row_packed=False, point_gather=False
) -> ReducePlan:
    read_batch_tiles = min(READ_BATCH_TILES, max(cp.stream_tiles for cp in cores))
    # The result CB never holds more pages than a core produces (last dim: the rows a storing core owns; general:
    # its unit results). Only the CB size depends on it (no kernel reads it), so the clamp costs no extra binary.
    if general:
        most = max(cp.n_units for cp in cores)
    else:
        most = max(cp.n_units for cp in cores if cp.is_root)
    return ReducePlan(
        general=general,
        geometry=geo,
        cores_per_row=g,
        core_range_set=ttnn.num_cores_to_corerangeset(len(cores), grid, row_wise=True),
        cores=cores,
        read_batch_tiles=read_batch_tiles,
        input_buffer_depth=INPUT_BUFFER_DEPTH,
        output_buffer_depth=min(OUTPUT_BUFFER_DEPTH, most),
        inv_n_bits=_float32_bits(1.0 / geo.reduced_count),  # n, the logical count
        h_tiles=h_tiles,
        h_valid_rows=h_valid_rows,
        face_sparse=face_sparse,
        row_packed=row_packed,
        point_gather=point_gather and g > 1,
        row_landing_slots=ROW_PACKED_LANDING_SLOTS if row_packed else 0,
        row_landing_rows=ROW_PACKED_LANDING_ROWS if row_packed else 0,
    )


def _plan_last_dim(shape, geo, grid, num_banks) -> ReducePlan:
    """The per-core work split for a last-dim keepdim reduction (Phase 0). Every count is ceil-based and per image.
    An output tile is a tile row with one unit (its Wt tiles)."""
    h = shape[-2] if len(shape) > 1 else 1
    tile_rows = geo.num_output_tiles
    w_tiles = geo.unit_stream
    num_grid_cores = grid.x * grid.y

    g = select_cores_per_row(
        tile_rows, w_tiles, num_grid_cores, combine_weight=LAST_DIM_COMBINE_WEIGHT, fold_cores=DRAM_FOLD_CORES
    )
    cores = []
    if g == 1:
        # row_split: ceil(T/P) rows on the busiest core (ROW_SPLIT_CORES picks how many cores share the rest).
        if ROW_SPLIT_CORES == "fill_grid":
            num_cores = min(tile_rows, num_grid_cores)
            base, extra = divmod(tile_rows, num_cores)
            light = num_cores - extra  # the last `extra` cores take one more row
            splits = [(c * base + max(0, c - light), base + (1 if c >= light else 0)) for c in range(num_cores)]
        else:
            assert ROW_SPLIT_CORES == "min_cores", ROW_SPLIT_CORES
            rows_per_core = math.ceil(tile_rows / num_grid_cores)
            num_cores = math.ceil(tile_rows / rows_per_core)
            splits = [
                (c * rows_per_core, min(tile_rows, (c + 1) * rows_per_core) - c * rows_per_core)
                for c in range(num_cores)
            ]
        for c, (row_start, core_rows) in enumerate(splits):
            cores.append(
                CorePlan(
                    logical=_logical(c, grid),
                    ot_start=row_start,
                    u0=0,
                    s0=0,
                    stream_tiles=core_rows * w_tiles,
                    n_units=core_rows,
                    member=0,
                    root_logical=_logical(c, grid),
                    group_size=1,
                    read_rotation=_bank_stagger_rotation(c, row_start * w_tiles, w_tiles, num_banks),
                )
            )
    else:
        # w_split_gather: core c is group c // G (tile row), member c % G; member 0 is the root. Even W split; the
        # LAST Wt mod G members hold one more tile, so the root, which also folds the members' partials after its
        # slice, takes the smaller one (root load balance).
        base, rem = divmod(w_tiles, g)
        for c in range(tile_rows * g):
            row, k = divmod(c, g)
            extra = max(0, k - (g - rem))  # longer slices before member k
            core_w = base + (1 if k >= g - rem else 0)
            cores.append(
                CorePlan(
                    logical=_logical(c, grid),
                    ot_start=row,
                    u0=0,
                    s0=k * base + extra,
                    stream_tiles=core_w,
                    read_rotation=_bank_stagger_rotation(c, row * w_tiles + k * base + extra, core_w, num_banks),
                    n_units=1,
                    member=k,
                    root_logical=_logical(row * g, grid),
                    group_size=g,
                )
            )
    face_sparse = FACE_SPARSE_READ and 1 <= h % TILE <= TILE // 2
    return _finish_plan(False, geo, g, cores, grid, math.ceil(h / TILE), h % TILE, face_sparse)


def point_gather_cores(tile_count: int, stream_tiles: int, num_cores: int) -> int:
    """G for a point_gather group (Refinement 8): the root's combine is one tile whatever G is, so fill the grid
    (P // T groups' worth), down to POINT_GATHER_MIN_TILES stream tiles per member, at most POINT_GATHER_MAX_CORES
    (the 16-B chunks of one gather tile); at least 2 (the caller already chose the group regime)."""
    g = min(num_cores // tile_count, -(-stream_tiles // POINT_GATHER_MIN_TILES), POINT_GATHER_MAX_CORES)
    return max(g, 2)


def _plan_general(geo, grid, *, row_packed=False, point_gather=False, select=False) -> ReducePlan:
    """The per-core work split for the general-dims variant (op_design.md "general_dims_strided_stream").

    Independent axis: output tiles. Row split (G == 1): ceil(T / P) whole output tiles per core. Groups (G >= 2, when
    the output tiles alone fill less than half the grid): one output tile per group of min(G, its stream) cores,
    its unit-major stream split evenly; partials are combined on the group's root. G = select_cores_per_row(T, the
    longest output-tile stream, P), so T * G <= P (single-shot gather); with point_gather (R8) G =
    point_gather_cores(T, the stream, P) inside the same group regime.
    """
    num_grid_cores = grid.x * grid.y
    tile_count = geo.num_output_tiles
    unit_stream = geo.unit_stream

    def ot_units(ot):
        return geo.units_before(ot + 1) - geo.units_before(ot)

    max_units = (min(TILE, geo.out_h) if geo.unit_row_stride else 1) * (
        min(TILE, geo.out_w) if geo.unit_col_stride else 1
    )
    g = select_cores_per_row(tile_count, max_units * unit_stream, num_grid_cores)
    # Perf 1: a short stream runs as a row split (GROUP_MIN_STREAM_TILES, in sum-fold tile equivalents)
    stream_weight = SELECT_TILE_WEIGHT if (select and not row_packed) else 1
    if g > 1 and max_units * unit_stream * stream_weight <= GROUP_MIN_STREAM_TILES:
        g = 1
    if g > 1 and point_gather:
        assert max_units == 1, "a point gather's output tile holds one element (one unit)"
        g = point_gather_cores(tile_count, unit_stream, num_grid_cores)
    cores = []
    if g == 1:
        per_core = math.ceil(tile_count / num_grid_cores)
        for c in range(math.ceil(tile_count / per_core)):
            a, b = c * per_core, min(tile_count, (c + 1) * per_core)
            units = geo.units_before(b) - geo.units_before(a)
            cores.append(
                CorePlan(
                    logical=_logical(c, grid),
                    ot_start=a,
                    u0=0,
                    s0=0,
                    stream_tiles=units * unit_stream,
                    n_units=units,
                    member=0,
                    root_logical=_logical(c, grid),
                    group_size=1,
                )
            )
    else:
        for ot in range(tile_count):
            stream = ot_units(ot) * unit_stream
            members = min(g, stream)
            root = len(cores)
            base, rem = divmod(stream, members)
            start = 0
            for k in range(members):
                length = base + (1 if k < rem else 0)
                u0, s0 = divmod(start, unit_stream)
                cores.append(
                    CorePlan(
                        logical=_logical(len(cores), grid),
                        ot_start=ot,
                        u0=u0,
                        s0=s0,
                        stream_tiles=length,
                        n_units=(start + length - 1) // unit_stream - u0 + 1,
                        member=k,
                        root_logical=_logical(root, grid),
                        group_size=members,
                    )
                )
                start += length
    return _finish_plan(True, geo, g, cores, grid, 1, 0, row_packed=row_packed, point_gather=point_gather)


# ---------------------------------------------------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------------------------------------------------


def aten_reduce(
    x: ttnn.Tensor,
    dims,
    *,
    op: str,
    keepdim: bool = False,
    src: str = None,
    memory_config: ttnn.MemoryConfig = None,
):
    """torch's `op` over `dims` of x (see the module docstring and op_design.md). One program per call.

    Returns one tensor, or (values, indices) for max / min (indices int32: torch's int64 in its holder)."""
    axes = validate(x, dims, op=op, keepdim=keepdim, src=src, memory_config=memory_config)
    src_name = src if src is not None else _holder_name(x.dtype)

    device = x.device()
    shape = tuple(int(d) for d in x.shape)
    red = set(_canonical_dims(shape, _dims_tuple(dims)))
    out_shape = _output_shape(shape, red, keepdim)
    out_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG

    def allocate(dtype):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), dtype, ttnn.TILE_LAYOUT, device, out_memory_config)

    select = op in SELECT_OPS
    with_values = not select or SELECT_OPS[op][2]
    with_indices = select and SELECT_OPS[op][1]
    values = allocate(_result_dtype(op, src_name, x.dtype)) if with_values else None  # torch's result dtype
    indices = allocate(ttnn.int32) if with_indices else None

    grid = device.compute_with_storage_grid_size()
    geo = _stream_geometry(shape, red, keepdim)
    float_sum = op in ("sum", "mean") and axes["dtype"] in ("float32", "bfloat16")
    if float_sum and keepdim and red == {len(shape) - 1}:
        dram = device.dram_grid_size()
        plan = _plan_last_dim(shape, geo, grid, dram.x * dram.y)  # the last-dim keepdim variant (Phase 0 / R1 / R3)
    else:
        # general dims, every selection (R4), every int / bool x and fold (R7); R8's selection levers
        x_h = shape[-2] if len(shape) > 1 else 1
        w_red = len(shape) - 1 in red
        # 4-byte rows (64 B, Blackhole's DRAM read alignment) on either read path; 2-byte rows only through landing
        packed_dtypes = (ttnn.float32, ttnn.int32) + ((ttnn.bfloat16,) if ROW_PACKED_LANDING_SLOTS > 0 else ())
        row_packed = (
            ROW_PACKED_READ
            and select
            and x.dtype in packed_dtypes
            and x_h == 1
            and w_red
            and geo.unit_stream == geo.red_axes[0][0]  # the stream is x's W alone (other reduced dims of size 1)
        )
        point_gather = POINT_GATHER and select and geo.out_h == 1 and geo.out_w == 1
        plan = _plan_general(geo, grid, row_packed=row_packed, point_gather=point_gather, select=select)
        # face_sparse_read on the general stream (Perf 1): x's last H tile holds <= 16 valid rows -> half pages
        if FACE_SPARSE_READ and not row_packed and 1 <= geo.x_h_mod <= TILE // 2:
            if geo.is_last_dim_keepdim():
                plan.face_sparse = True  # the general selections' RowCursor (R6's face_sparse)
            else:
                plan.general_face_sparse = geo.h_digit
    program_descriptor = create_program_descriptor(x, values, plan, op=op, indices=indices, dtype_class=axes["dtype"])
    io = [x] + [t for t in (values, indices) if t is not None]
    ttnn.generic_op(io, program_descriptor)
    if values is not None and indices is not None:
        return values, indices
    return values if values is not None else indices
