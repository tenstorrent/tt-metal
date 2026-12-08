# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_where — ProgramDescriptor: walk split over the grid, CBs, kernels, compute config.

Blocking Model (op_design.md): the output's tiles (tensor_mat x tensor_ht x tensor_wt) are linearized into one walk in
`walk_order`; every core owns one contiguous walk range of `core_tiles`, processed in blocks of `block_tiles` walk
positions, with `cb_depth` blocks in flight per CB. Every knob below is defined ONCE here; CB page counts, loop trip
counts and the grid are derived from them.
"""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
_TILE = 32

# ---- Blocking knobs (host constants; single source of truth) --------------------------------------------------------
# Grid-synchronization lamp: fewer, fuller cores. num_cores = min(grid cores, ceil(total_tiles / MIN_TILES_PER_CORE)).
MIN_TILES_PER_CORE = 1
# L1 budget for the streaming CBs; caps block_tiles (block_tiles_cap = floor(budget / (2 * stream_bytes_per_tile))).
CB_L1_BUDGET_BYTES = 1 << 20
# Overlap lamp: tiles per CB handoff inside a block. The reader tags each group of `push_tiles` output tiles' reads with
# its own NoC transaction id and pushes the group as soon as those reads land, so compute and the writer start on the
# block's first tiles while its later reads are still in flight. push_tiles >= block_tiles = one handoff per block.
PUSH_TILES = 1
# A group's reads share one transaction id, whose pending-read counter tops out at NOC_MAX_TRANSACTION_ID_COUNT (255;
# the reader static_asserts the same bound from the same operand modes, see stream_reads_per_tile in
# kernels/aten_where_walk.hpp).
_NOC_MAX_TRANSACTION_ID_COUNT = 255
# Compute lane block: output tiles per DEST window (the select sequence's window; waits / pops / reserves / pushes per
# window). The compute kernel emits its format setup once per kernel (Perf 2), so a wider window has little left to
# amortize. Measured (Refinement 3, masked_fill f32 / bf16): the full op gets slower (bf16 3.8 -> 4.4 us: compute waits
# for 3 reads instead of starting on the first). Measured (Perf 2, perf_experiments/compute_tile_cost): a window of more
# than one tile DEADLOCKS next to a split-read operand (MODE_STREAM_NOC1): compute waits for the window's second tile
# of an operand the writer reads, the writer waits for the window's first output tile before handing that tile over.
# Parked at 1; do not raise it without making the writer hand over a whole window first.
DEST_BLOCK_TILES = 1
# Full-sync DEST (dst_full_sync_en): doubles the DEST tiles a window can use (no math/pack double buffering), so a
# 32-bit DEST fits more than one 3-slot output tile per window. Only useful with DEST_BLOCK_TILES > 1; parked.
DST_FULL_SYNC = False
# DEST slots per output tile in the select chain (cond, a, b; the output reuses cond's slot). Must match
# kernels/aten_where_walk.hpp DEST_SLOTS_PER_TILE.
DEST_SLOTS_PER_TILE = 3

# Bank-stagger lamp (catalog `bank_stagger`): contiguous per-core ranges start on a handful of DRAM banks (page p lives
# in bank p % num_banks), so if every core issues its block in walk order the grid queues on one or two banks at a
# time. With STAGGER_BANKS each core rotates its block's ISSUE order so its first read lands on bank (core index %
# num_banks) when the block is long enough. Same reads, same L1 slots, FIFO pushes unchanged. Measured (changelog.md):
# loses once SPREAD_REMAINDER de-clusters the range starts (and it delays the FIFO front, defeating push_tiles=1), so
# it is parked at its no-op default (rotation 0 = in-order issue).
STAGGER_BANKS = False
# Spread the split's remainder: the `rem` cores that get one extra tile are spaced evenly along the core order
# (Bresenham) instead of being the first `rem` cores. Ranges stay contiguous and in core order; with mixed range
# lengths the cores' start pages (and so their first DRAM banks) stop lining up. Measured: -4.2 us at (1,128,3072).
SPREAD_REMAINDER = True

# Start de-clustering (Refinement 5). An exact division whose per-core range length shares a factor with the DRAM bank
# count starts every range on one or two banks (440 tiles over 110 cores: 4 per core, starts on banks 0 / 4 only; the
# remainder spread has nothing to spread). The plain split then drops the fewest cores whose (now uneven) range starts
# hit every bank (_declustered_cores; DRAM tensors, plain split only). Measured (bf16 stream, device us): 440 tiles
# 10.2-10.4 -> 8.9-9.6, 880 tiles 20.5 -> 17.8-18.3, both on 109 cores; 220 tiles (4 start banks) is unchanged either
# way and keeps 110. False: the plain split always uses every core it can.
DECLUSTER_STARTS = True

# DRAM-bank affinity (Refinement 3). When every pass of the walk's innermost axis stays on one DRAM bank (its page
# stride is a multiple of the bank count: e.g. masked_fill's MAT_INNER walk over (1,16,128,128), stride 16 pages over
# 8 banks), the split is cut at those bank-pure segments (each core's range lies on ONE bank, and so reads one tile of
# an operand broadcast over the innermost axis), and each segment is placed on the cores nearest its bank. Data flows
# bank -> core on NoC0 (east, then south) and core -> bank on NoC1 (west, then north), so the cores just east / south
# of a bank's endpoints (device.get_optimal_dram_bank_to_logical_worker_assignment) share the fewest NoC links with
# other cores' traffic. Measured: masked_fill f32 6.87 -> 5.47 us, bf16 3.97 -> 3.28 us. Multi-bank ranges (page-order
# walks) keep the plain split: placing them by the same cost measured slower (stream bf16 9.1 -> 10.7 us), so the
# affine split is gated, not applied blindly (and only on DRAM-interleaved tensors: the anchors are DRAM endpoints).
BANK_AFFINITY = True
# With BANK_AFFINITY: give the cores left over once every segment has its minimum (ceil(segment / core_tiles_max))
# to their nearest segments (False: leave them idle; the per-core maximum is the same either way).
AFFINITY_EXTRA_CORES = False
# With BANK_AFFINITY (Perf 1): the affine split may raise the plain split's per-core maximum by up to this many tiles
# when no affine split fits at that maximum (the smallest maximum that fits wins, so every walk the strict gate already
# accepted keeps its split). Measured (device us): (2,16,128,128) f32 with a (2,1,128,128) mask, 16 segments x 7 cores
# > 110 at <= 5 tiles: 96 cores x <= 6 tiles 20.4 -> 19.7 alone, 14.7 together with the batch split reader below
# (_noc1_operands); 64 x 8 and 80 x 7 measured the same as 96 x 6 there. 0 = the strict Refinement 3 gate.
AFFINITY_SLACK_TILES = 1

# Split reader (Refinement 5, catalog `noc_placement` / `split_reader`). The stream regime moves every byte over DRAM
# once already, and its reads alone measured ~369 GB/s on NoC0 at (1,128,3072) bf16 (2 KiB pages; the NoC0 read path,
# not DRAM, binds: reads + writes together reach ~410 GB/s, and splitting the reads over both NoCs lifts reads alone to
# ~421 GB/s). With SPLIT_READS the host moves whole stream operands' reads onto NoC1 (MODE_STREAM_NOC1: the writer
# kernel, which already owns NoC1, reads them) when that lowers the larger of the two NoCs' per-tile bytes
# (_noc1_operands; stream operands next to any operand regime). Measured: (1,128,3072) bf16 ~8.9 -> ~8.0 us, f32
# ~14.3 -> ~13.3 us, L1-interleaved f32 ~6.8 -> ~5.0 us; next to a col broadcast (Perf 2, `_safe_softmax`'s col cond
# over (1,16,128,128) f32) 9.36 -> 8.35 us together with the reader's broadcast-head ids. False: every operand stays on
# the reader (the pre-Refinement-5 dataflow).
SPLIT_READS = True

# Ablation kit (perf debugging only, never set in production): ATEN_WHERE_ABLATE = comma-separated stages whose payload
# is compiled out while every CB handshake, barrier and trip count stays ("compute": CKL_ELTWISE_CHAIN_SKIP_COMPUTE,
# "reads": every operand read / local copy, "writes": the output writes). Output is garbage when set. Peel
# stages cumulatively (they overlap): see changelog.md "Perf 1" for the table this kit produced.
_ABLATE_ENV = "ATEN_WHERE_ABLATE"


def _ablation_defines():
    """(reader, writer, compute) kernel defines for the ATEN_WHERE_ABLATE stages (empty lists when unset)."""
    stages = {s for s in os.environ.get(_ABLATE_ENV, "").split(",") if s}
    unknown = stages - {"compute", "reads", "writes"}
    if unknown:
        raise ValueError(f"{_ABLATE_ENV}: unknown stages {sorted(unknown)}")
    reads = [("AW_ABLATE_READS", "1")] if "reads" in stages else []
    writes = [("AW_ABLATE_WRITES", "1")] if "writes" in stages else []
    compute = [("CKL_ELTWISE_CHAIN_SKIP_COMPUTE", "1")] if "compute" in stages else []
    return reads, reads + writes, compute


# ---- Walk orders (CT arg `walk_order`; must match kernels/aten_where_walk.hpp) --------------------------------------
WALK_W_INNER = 0  # (m, h, w): page order
WALK_H_INNER = 1  # (m, w, h)
WALK_MAT_INNER = 2  # (h, w, m)

# ---- Operand reader modes (CT arg per operand; must match kernels/aten_where_walk.hpp) ------------------------------
MODE_STREAM = 0  # kind "none": one page per output tile, bijective tile map
# One-element tensor (Perf 2, perf_experiments/elem_lreg): its element in a 64-B page, read by the writer on NoC1; a
# value's word is held in an SFPU register like a number, a cond's word is tested once (every element picks one side).
# Replaced a reader-read, L1-replicated tile CopyTile'd every output tile (device ns, median of 3): gpt2_f32 6606 ->
# 5804, scalarrow_f32 (one-element cond) 4567 -> 3264; the number cells (shared number_select) flat.
MODE_ELEMENT = 1
MODE_BCAST_BATCH = 2  # fetch once per block: the tile as is, reused over the leading dims it broadcasts over
MODE_BCAST_ROW = 3  # fetch once per block: face row 0 of faces 0/1; compute expands row 0 down the tile in DEST
MODE_BCAST_COL = 4  # fetch once per block: faces 0/2; compute expands column 0 across the tile in DEST
MODE_BCAST_SCALAR = 5  # fetch once per block: element (0,0); compute expands it over the tile in DEST
MODE_NUMBER = 6  # Python number: no CB; compute holds its DEST word (number_word) in an SFPU register (Perf 1)
MODE_STREAM_NOC1 = 7  # MODE_STREAM read by the writer kernel on NoC1 (split reader; assigned by _noc1_operands)
_WORD_MODES = (MODE_ELEMENT, MODE_NUMBER)  # no page per output tile (one 64-B page per core; a number has none)
_ELEM_PAGE_BYTES = 64  # one aligned DRAM read (kernels/aten_where_walk.hpp ELEM_READ_BYTES): the element is word 0
_BCAST_MODES = (MODE_BCAST_BATCH, MODE_BCAST_ROW, MODE_BCAST_COL, MODE_BCAST_SCALAR)

# ---- Compute paths (data-format regimes; CT arg `compute_path`; must match kernels/aten_where_walk.hpp) -------------
# V = value holder width (32: FLOAT32 / INT32; 16: BFLOAT16, holding bfloat16 and bool), C = cond holder width (16:
# BFLOAT16; 32: FLOAT32 / INT32). Every path moves raw bits: no CB is ever read through a float format that could
# flush a subnormal, drop -0.0's sign, turn a NaN into inf, or drop float32 mantissa bits in the 19-bit srcA.
PATH_V32_C16 = 0  # 32-bit DEST; the bf16 cond's UInt16 bits sit in the low half of the DEST word
PATH_V32_C32 = 1  # 32-bit DEST; every operand a raw 32-bit word
PATH_V16_C16 = 2  # 16-bit DEST; every operand raw UInt16 bits
PATH_V16_C32 = 3  # 32-bit DEST (the cond's word); UInt16 values moved as whole DEST words (no half swap)

# CB format per tensor holder: the holder's raw bits. A bfloat16 holder (bfloat16 / bool values, a bool mask) is read
# as UInt16, never Float16_b; 32-bit holders keep their own format (_WORD32), are unpacked straight to DEST and need a
# 32-bit DEST.
_RAW_FORMAT = {ttnn.bfloat16: ttnn.uint16, ttnn.float32: ttnn.float32, ttnn.int32: ttnn.int32}
_WORD32 = (ttnn.float32, ttnn.int32)

# Cond-bit masks by cond holder: true iff (bits & mask) != 0, torch's cond != 0. bfloat16: the value bits (-0.0 is
# false); in a 32-bit DEST word this also clears the garbage high half above the UInt16 bits. float32: every bit but
# the sign. int32: every bit counts, so the mask step is compiled out (COND_MASK_NONE).
COND_MASK_NONE = 0
COND_MASK = {ttnn.bfloat16: 0x7FFF, ttnn.float32: 0x7FFFFFFF, ttnn.int32: COND_MASK_NONE}

# ---- CB indices (semantic names) -------------------------------------------------------------------------------------
CB_COND_TILES = 0
CB_A_TILES = 1
CB_B_TILES = 2
CB_OUT_TILES = 3


def _operand_mode(kind, shape):
    """Regime-selection function (op_design.md, exact): per operand kind -> reader mode."""
    if kind == "number":
        return MODE_NUMBER
    if kind == "scalar" and math.prod(shape) == 1:
        return MODE_ELEMENT
    if kind == "none":
        return MODE_STREAM
    return {"batch": MODE_BCAST_BATCH, "row": MODE_BCAST_ROW, "col": MODE_BCAST_COL, "scalar": MODE_BCAST_SCALAR}[kind]


def _lead_map(out_shape, operand_shapes):
    """The output's leading dims (all but the last two) coalesced into digits, outermost first, over which every
    operand either varies or broadcasts (size-1 output dims dropped), and each operand's stride over them: operand x's
    leading-dim matrix index is sum(digit[d] * strides[x][d]), 0 where x broadcasts (torch's size-1 -> index 0 map).
    A number (shape None) broadcasts everywhere. Returns (sizes, strides[3])."""
    lead_out = tuple(out_shape[:-2])
    dims = []  # [size, (varies_cond, varies_a, varies_b)]
    for i, size in enumerate(lead_out):
        if size == 1:
            continue
        varies = []
        for shape in operand_shapes:
            lead_x = () if shape is None else tuple(shape[:-2])
            j = i - (len(lead_out) - len(lead_x))  # right-aligned
            varies.append(j >= 0 and lead_x[j] != 1)
        varies = tuple(varies)
        if dims and dims[-1][1] == varies:
            dims[-1][0] *= size
        else:
            dims.append([size, varies])
    sizes = [size for size, _ in dims]
    strides = []
    for x in range(3):
        stride, acc = [0] * len(dims), 1
        for d in reversed(range(len(dims))):
            if dims[d][1][x]:
                stride[d] = acc
                acc *= dims[d][0]
        strides.append(stride)
    return sizes, strides


def _lead_digits(m, sizes):
    """The digits of output matrix index m over the coalesced leading dims (outermost first)."""
    digits = []
    for size in reversed(sizes):
        digits.append(m % size)
        m //= size
    return digits[::-1]


def _lead_reuse(sizes, strides_x):
    """Matrices in a row that reuse one operand tile: the product of the innermost leading dims the operand broadcasts
    over, up to the first it varies along (its reuse run under a MAT_INNER walk, before the per-core cap)."""
    r_m = 1
    for d in reversed(range(len(sizes))):
        if strides_x[d] != 0:
            break
        r_m *= sizes[d]
    return r_m


def _walk_order(modes, page_bytes, sizes, strides, tensor_ht, tensor_wt, core_tiles_max):
    """Reuse-first walk order (op_design.md "Work Distribution", exact): each broadcast operand scores the bytes a run of
    reuse along an axis saves, capped by the per-core range; the best axis goes innermost. Ties W > H > MAT."""
    score = {WALK_W_INNER: 0.0, WALK_H_INNER: 0.0, WALK_MAT_INNER: 0.0}
    for x, mode in enumerate(modes):
        if mode not in _BCAST_MODES:
            continue
        r_w = tensor_wt if mode in (MODE_BCAST_COL, MODE_BCAST_SCALAR) else 1
        r_h = tensor_ht if mode in (MODE_BCAST_ROW, MODE_BCAST_SCALAR) else 1
        r_m = _lead_reuse(sizes, strides[x])
        for axis, reuse in ((WALK_W_INNER, r_w), (WALK_H_INNER, r_h), (WALK_MAT_INNER, r_m)):
            score[axis] += page_bytes[x] * (1 - 1 / min(reuse, core_tiles_max))
    return max((WALK_W_INNER, WALK_H_INNER, WALK_MAT_INNER), key=lambda axis: (score[axis], -axis))


def _noc1_operands(modes, page_bytes, out_page, batch_runs=(1, 1, 1)):
    """Split-reader assignment (SPLIT_READS): the stream operands whose reads move to NoC1 (the writer kernel), as
    operand indices. Per output tile NoC0 carries the reader's stream pages (plus a batch-broadcast operand's page
    amortized over `batch_runs[x]`, the output tiles that reuse one of its reads) and NoC1 the output page plus the
    moved pages. The set minimizes the larger NoC's bytes; ties go to the lighter NoC0, then to fewer and later operands.
    Measured (Refinement 5, device us): (1,128,3072) f32 moving b (NoC0 / NoC1 = 6 / 8 KiB per tile) 13.3 beats
    moving cond (8 / 6 KiB) 13.8 and nothing (10 / 4 KiB) 14.3; bf16 moving one operand (4 / 4 KiB) ~8.0 beats none
    (6 / 2) ~8.9 and two (2 / 6) ~9.9; two streams + a number (256 tiles) move cond on the tie (f32: 4 / 6 KiB 6.8-7.1
    vs 6 / 4 KiB 7.1-7.3; bf16 4.2-4.4 vs 4.6-4.8), never a value (f32 2 / 8 KiB: 7.9).
    A batch broadcast (whole tiles, no replication) splits like a stream cell (Perf 1): (2,16,128,128) f32 with a
    (2,1,128,128) mask moves b (8.3 / 4 -> 4.3 / 8 KiB), 20.4 -> 18.6 us alone, 14.7 with the affine slack. A row / col
    / scalar broadcast's DRAM bytes (a face row, half a tile or one element per run) are left out of the NoC0 count, and
    it no longer keeps the streams on the reader (Perf 2, perf_experiments/bcast_head_path): Refinement 5 measured
    `_safe_softmax`'s col cond 9.3 -> 10.4 us with the split when the reader was bound by its replication; after Perf 1's
    cheaper replication the split (b moved, 8 / 4 -> 4 / 8 KiB) measured 9.07 -> 8.59 us (median of 3), and 9.36 ->
    8.35 us with the reader's broadcast-head ids.
    """
    batch = sum(page_bytes[x] / batch_runs[x] for x, mode in enumerate(modes) if mode == MODE_BCAST_BATCH)
    stream = [x for x, mode in enumerate(modes) if mode == MODE_STREAM]
    best_key, best = None, ()
    for mask in range(1 << len(stream)):
        moved = tuple(x for i, x in enumerate(stream) if mask >> i & 1)
        noc0 = batch + sum(page_bytes[x] for x in stream if x not in moved)
        noc1 = out_page + sum(page_bytes[x] for x in moved)
        key = (max(noc0, noc1), noc0, len(moved), tuple(-x for x in moved))
        if best_key is None or key < best_key:
            best_key, best = key, moved
    return best


def number_word(bits, value_holder, fp32_dest_acc_en):
    """The DEST word a number's SFPU store must write so the packer emits its bits (16-bit patterns in the low half;
    aten_where.number_bits). A 32-bit value, or a 16-bit value in a 16-bit DEST: the bits as they are. A UInt16 value in
    a 32-bit DEST (V16_C32): the UInt16 packer reads the word's HIGH half as bfloat16 fields [s | e8 | m7] and emits
    s << 15 | m7 << 8 | e8 (measured, perf_experiments/number_lreg test_probe_v16_word; the low half is ignored), so the
    word is the inverse of that remap. Exhaustively checked on every bfloat16 sign x exponent x 5 mantissas + NaN."""
    if value_holder in _WORD32 or not fp32_dest_acc_en:
        return bits
    v = bits & 0xFFFF
    return ((v & 0x8000) | ((v & 0xFF) << 7) | ((v >> 8) & 0x7F)) << 16


def _compute_path(cond_dtype, value_holder):
    """Compute-path selection function (op_design.md, exact): depends only on dtypes. Returns (path, fp32_dest_acc_en):
    a 32-bit DEST iff any operand is a 32-bit word."""
    c32 = cond_dtype in _WORD32
    v32 = value_holder in _WORD32
    path = {
        (True, False): PATH_V32_C16,
        (True, True): PATH_V32_C32,
        (False, False): PATH_V16_C16,
        (False, True): PATH_V16_C32,
    }[(v32, c32)]
    return path, path != PATH_V16_C16


def _tile_space(out_shape):
    """(tensor_mat, tensor_ht, tensor_wt): per-matrix ceil, rank 1 counts as (1, W)."""
    tensor_mat = math.prod(out_shape[:-2]) if len(out_shape) > 2 else 1
    tensor_ht = -(-out_shape[-2] // _TILE) if len(out_shape) > 1 else 1
    tensor_wt = -(-out_shape[-1] // _TILE)
    return tensor_mat, tensor_ht, tensor_wt


def _valid_last(out_shape):
    """(valid_rows_last, valid_cols_last): logical rows of the last tile row and columns of the last tile column, 32
    for a tile-aligned dim (rank 1 counts as (1, W)). The writer's edge-tile zeroing epilogue (CT) zeroes the rest of
    those tiles and compiles out when both are 32."""
    h = out_shape[-2] if len(out_shape) > 1 else 1
    w = out_shape[-1]
    return (h % _TILE or _TILE), (w % _TILE or _TILE)


def _walk_coords(k, walk_order, tensor_mat, tensor_ht, tensor_wt):
    """Coordinates (m, h, w) of walk position k (host-side division; the kernels advance an odometer)."""
    if walk_order == WALK_W_INNER:
        return k // (tensor_ht * tensor_wt), (k // tensor_wt) % tensor_ht, k % tensor_wt
    if walk_order == WALK_H_INNER:
        return k // (tensor_ht * tensor_wt), k % tensor_ht, (k // tensor_ht) % tensor_wt
    assert walk_order == WALK_MAT_INNER
    return k % tensor_mat, k // (tensor_mat * tensor_wt), (k // tensor_mat) % tensor_wt


def _range_lengths(total_tiles, num_cores):
    """Per-core range lengths of the plain split, in core order: floor(total / cores) each, plus one for `rem` cores
    (spaced evenly along the core order with SPREAD_REMAINDER, else the first `rem`)."""
    base, rem = divmod(total_tiles, num_cores)
    if SPREAD_REMAINDER:
        return [base + ((i + 1) * rem) // num_cores - (i * rem) // num_cores for i in range(num_cores)]
    return [base + (1 if i < rem else 0) for i in range(num_cores)]


def _split_walk(grid_size, total_tiles, num_cores=None):
    """Contiguous walk ranges over num_cores (default min(grid cores, ceil(total_tiles / MIN_TILES_PER_CORE))) cores,
    placed row-wise. Same contract as ttnn.split_work_to_cores(grid, total_tiles, row_wise=True) (group 1: ceil tiles
    per core, group 2: floor, in core order), which only takes the full grid; the MIN_TILES_PER_CORE knob and the
    start de-clustering (_declustered_cores) need a sub-grid core count, so the split is computed here. Returns
    (all_cores, [(core, start, core_tiles)], core_tiles_max).
    """
    if num_cores is None:
        num_cores = min(grid_size.x * grid_size.y, -(-total_tiles // MIN_TILES_PER_CORE))
    all_cores = ttnn.num_cores_to_corerangeset(num_cores, grid_size, True)
    cores = ttnn.corerange_to_cores(all_cores, None, True)
    assignment, start = [], 0
    for core, n in zip(cores, _range_lengths(total_tiles, num_cores)):
        assignment.append((core, start, n))
        start += n
    assert start == total_tiles
    return all_cores, assignment, max(n for _, _, n in assignment)


@functools.lru_cache(maxsize=64)
def _declustered_cores(num_cores, walk_order, tensor_dims, num_banks):
    """Start de-clustering (DECLUSTER_STARTS): the plain split's core count, lowered when its range starts land on
    fewer than half of the DRAM banks. Every core issues its first page's reads at once, so if the starts share a
    bank or two the grid queues on them (an exact division whose range length shares a factor with the bank count:
    e.g. 440 tiles = 4 per core on 110 cores starts every range on bank 0 or 4, and each core then reads only banks
    0-3 or only 4-7). A core fewer gives a remainder, whose spread ranges shift the starts across every bank; the
    largest count (down to num_cores - num_banks) whose starts hit every bank wins, else num_cores is kept."""
    total_tiles = math.prod(tensor_dims)

    def start_banks(n):
        banks, start = set(), 0
        for length in _range_lengths(total_tiles, n):
            m, h, w = _walk_coords(start, walk_order, *tensor_dims)
            banks.add(((m * tensor_dims[1] + h) * tensor_dims[2] + w) % num_banks)
            start += length
        return len(banks)

    if 2 * start_banks(num_cores) >= min(num_banks, num_cores):
        return num_cores
    for n in range(num_cores - 1, max(num_cores - num_banks, 0), -1):
        if start_banks(n) >= min(num_banks, n):
            return n
    return num_cores


_DRAM_ANCHORS = {}  # device id -> (num_banks, NoC0 anchors, NoC1 anchors) as (x, y) tuples


def _dram_anchors(device):
    """Per DRAM bank, the logical worker nearest its NoC0 (read) and NoC1 (write) endpoints. Queried once per device."""
    key = device.id()
    if key not in _DRAM_ANCHORS:
        num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
        anchors = tuple(
            tuple((c.x, c.y) for c in device.get_optimal_dram_bank_to_logical_worker_assignment(noc))
            for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
        )
        _DRAM_ANCHORS[key] = (num_banks, *anchors)
    return _DRAM_ANCHORS[key]


def _innermost(walk_order, tensor_mat, tensor_ht, tensor_wt):
    """(extent, page stride) of the walk's innermost axis."""
    return {
        WALK_W_INNER: (tensor_wt, 1),
        WALK_H_INNER: (tensor_ht, tensor_wt),
        WALK_MAT_INNER: (tensor_mat, tensor_ht * tensor_wt),
    }[walk_order]


def _affine_split(grid, num_cores, core_tiles_max, walk_order, tensor_dims, dram):
    """The bank-affine split at the smallest per-core maximum in [core_tiles_max, core_tiles_max +
    AFFINITY_SLACK_TILES] that fits (_affine_split_at), or None."""
    for tiles_max in range(core_tiles_max, core_tiles_max + AFFINITY_SLACK_TILES + 1):
        split = _affine_split_at(grid, num_cores, tiles_max, walk_order, tensor_dims, dram)
        if split is not None:
            return split
    return None


@functools.lru_cache(maxsize=64)
def _affine_split_at(grid, num_cores, core_tiles_max, walk_order, tensor_dims, dram):
    """Bank-affine split (BANK_AFFINITY). The walk is cut into bank-pure segments (one pass of the innermost axis); each
    segment gets at least ceil(segment / core_tiles_max) cores, so no core does more than the plain split's maximum;
    cores are handed to segments nearest-first by the directional NoC distance from the segment's bank anchors; each
    segment is split into contiguous ranges (remainder spread) over its cores. Returns the _split_walk contract, or None
    when the walk has no bank-pure segments a core range of at most core_tiles_max fits in."""
    gx, gy = grid
    num_banks, anchor0, anchor1 = dram
    seg_len, stride = _innermost(walk_order, *tensor_dims)
    total_tiles = math.prod(tensor_dims)
    num_segs = total_tiles // seg_len
    if (
        stride % num_banks != 0
        or len(anchor0) != num_banks
        or len(anchor1) != num_banks
        or seg_len < core_tiles_max
        or num_segs * -(-seg_len // core_tiles_max) > num_cores
    ):
        return None

    def page(k):
        m, h, w = _walk_coords(k, walk_order, *tensor_dims)
        return (m * tensor_dims[1] + h) * tensor_dims[2] + w

    def cost(bank, core):
        # Bank -> core on NoC0 (east, then south) and core -> bank on NoC1 (west, then north): both grow as the core
        # sits further east / south of the anchor, wrapping around the grid.
        return sum((core[0] - a[bank][0]) % gx + (core[1] - a[bank][1]) % gy for a in (anchor0, anchor1))

    cores = [(i % gx, i // gx) for i in range(num_cores)]  # row-wise, as _split_walk
    seg_bank = [page(j * seg_len) % num_banks for j in range(num_segs)]
    need = -(-seg_len // core_tiles_max)
    pairs = sorted((cost(seg_bank[j], c), ci, j) for ci, c in enumerate(cores) for j in range(num_segs))
    owner, count = {}, [0] * num_segs
    for _, ci, j in pairs:  # every segment's minimum, nearest cores first
        if ci not in owner and count[j] < need:
            owner[ci] = j
            count[j] += 1
    if AFFINITY_EXTRA_CORES:
        for _, ci, j in pairs:  # leftover cores to their nearest segment that can still use one
            if ci not in owner and count[j] < seg_len:
                owner[ci] = j
                count[j] += 1
    by_seg = [[] for _ in range(num_segs)]
    for ci in sorted(owner, key=lambda ci: (cost(seg_bank[owner[ci]], cores[ci]), ci)):
        by_seg[owner[ci]].append(ci)
    assignment = []
    for j, seg_cores in enumerate(by_seg):
        base, rem = divmod(seg_len, len(seg_cores))
        start = j * seg_len
        for i, ci in enumerate(seg_cores):
            n = base + ((i + 1) * rem) // len(seg_cores) - (i * rem) // len(seg_cores)
            assignment.append((ttnn.CoreCoord(*cores[ci]), start, n))
            start += n
    used = sorted(owner)
    all_cores = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(*cores[ci]), ttnn.CoreCoord(*cores[ci])) for ci in used]
    )
    return all_cores, assignment, max(n for _, _, n in assignment)


def _cb(index, data_format, page_size, num_pages, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=data_format, page_size=page_size)],
    )


def create_program_descriptor(cond, a, b, output, axes, number_a, number_b) -> ttnn.ProgramDescriptor:
    device = output.device()
    out_shape = tuple(int(d) for d in output.shape)
    value_holder = output.dtype

    # ---- operand regimes and the compute path (CT; depend only on shapes / dtypes) ----
    shapes = tuple(None if not isinstance(t, ttnn.Tensor) else tuple(int(d) for d in t.shape) for t in (cond, a, b))
    modes = tuple(_operand_mode(axes[kind], shape) for kind, shape in zip(("cond_bcast", "a_bcast", "b_bcast"), shapes))
    mode_cond, mode_a, mode_b = modes
    compute_path, fp32_dest_acc_en = _compute_path(cond.dtype, value_holder)

    # CB formats: each holder's raw bits (a value CB, a one-element value page and the output share the value format).
    cond_format = _RAW_FORMAT[cond.dtype]
    value_format = _RAW_FORMAT[value_holder]
    cond_mask = COND_MASK[cond.dtype]
    cond_page = ttnn.tile_size(cond_format)
    value_page = ttnn.tile_size(value_format)
    assert cond_page == cond.buffer_page_size() and value_page == output.buffer_page_size()

    # ---- tile index space and the walk ----
    tensor_mat, tensor_ht, tensor_wt = _tile_space(out_shape)
    total_tiles = tensor_mat * tensor_ht * tensor_wt
    lead_sizes, lead_strides = _lead_map(out_shape, shapes)
    assert math.prod(lead_sizes) == tensor_mat

    grid_size = device.compute_with_storage_grid_size()
    all_cores, assignment, core_tiles_max = _split_walk(grid_size, total_tiles)
    page_bytes = (cond_page, value_page, value_page)
    walk_order = _walk_order(modes, page_bytes, lead_sizes, lead_strides, tensor_ht, tensor_wt, core_tiles_max)
    # The affine split's cost model is the DRAM banks' NoC endpoints: it applies when every tensor is DRAM-interleaved
    # (an L1-interleaved placement keeps the plain split; measured neutral there).
    tensors = [t for t in (cond, a, b, output) if isinstance(t, ttnn.Tensor)]
    all_dram = all(t.memory_config().buffer_type == ttnn.BufferType.DRAM for t in tensors)
    affine = None
    num_dram_banks = _dram_anchors(device)[0] if all_dram else 0
    if BANK_AFFINITY and all_dram:
        affine = _affine_split(
            (grid_size.x, grid_size.y),
            len(assignment),
            core_tiles_max,
            walk_order,
            (tensor_mat, tensor_ht, tensor_wt),
            _dram_anchors(device),
        )
        if affine is not None:
            all_cores, assignment, core_tiles_max = affine
    if DECLUSTER_STARTS and all_dram and affine is None:
        num_cores = _declustered_cores(len(assignment), walk_order, (tensor_mat, tensor_ht, tensor_wt), num_dram_banks)
        if num_cores != len(assignment):
            all_cores, assignment, core_tiles_max = _split_walk(grid_size, total_tiles, num_cores)

    # Split reader: stream operands whose reads the writer issues on NoC1 (after the walk order / split, which only
    # look at broadcast operands and the tile count).
    if SPLIT_READS:
        # A batch-broadcast operand is read once per run of the matrices that reuse its tile: its leading-dim reuse,
        # capped by the per-core range, under a MAT_INNER walk; every tile under the other walks (it spans h and w).
        batch_runs = tuple(
            min(_lead_reuse(lead_sizes, lead_strides[x]), core_tiles_max) if walk_order == WALK_MAT_INNER else 1
            for x in range(3)
        )
        moved = _noc1_operands(modes, page_bytes, value_page, batch_runs)
        modes = tuple(MODE_STREAM_NOC1 if x in moved else mode for x, mode in enumerate(modes))
        mode_cond, mode_a, mode_b = modes

    # ---- block knobs (derived once) ----
    # Streaming CBs: every operand that is not a word (stream and broadcast modes: one page per output tile).
    streaming = tuple(mode not in _WORD_MODES for mode in modes)
    stream_bytes_per_tile = sum(pb for pb, on in zip(page_bytes, streaming) if on) + value_page  # + cb_out_tiles
    block_tiles_cap = CB_L1_BUDGET_BYTES // (2 * stream_bytes_per_tile)
    block_tiles = min(core_tiles_max, block_tiles_cap)
    cb_depth = 2 if -(-core_tiles_max // block_tiles) > 1 else 1
    # Reads tagged with a push group's id per output tile: a stream read or a broadcast local copy per streaming operand
    # (kernels/aten_where_walk.hpp group_reads_per_tile, which the reader static_asserts against the same bound).
    reads_per_tile = sum(streaming)
    push_tiles = min(PUSH_TILES, block_tiles, _NOC_MAX_TRANSACTION_ID_COUNT // max(reads_per_tile, 1))
    stream_pages = cb_depth * block_tiles
    # DEST tiles per window: (16-bit, 32-bit) DEST x (half, full) sync = 8 / 4 / 16 / 8 (kernel_lib dest_helpers.hpp).
    dest_tiles = (16 if DST_FULL_SYNC else 8) // (2 if fp32_dest_acc_en else 1)
    dest_block = max(1, min(DEST_BLOCK_TILES, block_tiles, dest_tiles // DEST_SLOTS_PER_TILE))
    # A window of more than one tile deadlocks next to a split-read operand (see DEST_BLOCK_TILES): compute waits for the
    # window's second tile of an operand the writer hands over only after the window's first output tile.
    assert dest_block == 1 or MODE_STREAM_NOC1 not in modes, "dest_block > 1 deadlocks with a split-read operand"

    # ---- circular buffers ---- (a streaming operand: stream_pages; a one-element tensor: one 64-B page; a number: none)
    cbs = [
        _cb(index, fmt, _ELEM_PAGE_BYTES if mode == MODE_ELEMENT else pb, stream_pages if on else 1, all_cores)
        for index, fmt, pb, on, mode in zip(
            (CB_COND_TILES, CB_A_TILES, CB_B_TILES),
            (cond_format, value_format, value_format),
            page_bytes,
            streaming,
            modes,
        )
        if mode != MODE_NUMBER
    ]
    cbs.append(_cb(CB_OUT_TILES, value_format, value_page, stream_pages, all_cores))

    # ---- kernels ----
    walk_ct = [block_tiles, push_tiles, walk_order, tensor_mat, tensor_ht, tensor_wt]

    def _accessor(t):
        return ttnn.TensorAccessorArgs(t) if isinstance(t, ttnn.Tensor) else ttnn.TensorAccessorArgs()

    reader_ct = [CB_COND_TILES, CB_A_TILES, CB_B_TILES, *walk_ct, mode_cond, mode_a, mode_b, cond_page, value_page]
    reader_ct += [len(lead_sizes), *lead_sizes, *lead_strides[0], *lead_strides[1], *lead_strides[2]]
    for t in (cond, a, b):
        reader_ct.extend(_accessor(t).get_compile_time_args())

    # Edge-tile zeroing epilogue (non_aligned outputs): zeros in the output's tile padding, off when both are 32.
    valid_rows_last, valid_cols_last = _valid_last(out_shape)
    assert (valid_rows_last, valid_cols_last) == (_TILE, _TILE) or axes["alignment"] == "non_aligned"
    writer_ct = [CB_OUT_TILES, *walk_ct, value_page, valid_rows_last, valid_cols_last]
    writer_ct += [CB_COND_TILES, CB_A_TILES, CB_B_TILES, mode_cond, mode_a, mode_b, cond_page, value_page]
    writer_ct.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    for t in (cond, a, b):  # the writer reads MODE_STREAM_NOC1 (split reader) and MODE_ELEMENT operands
        writer_ct.extend(_accessor(t).get_compile_time_args())

    compute_ct = [
        CB_COND_TILES,
        CB_A_TILES,
        CB_B_TILES,
        CB_OUT_TILES,
        block_tiles,
        push_tiles,
        compute_path,
        cond_mask,
        mode_cond,
        mode_a,
        mode_b,
        dest_block,
    ]

    def _addr(t):
        return t.buffer_address() if isinstance(t, ttnn.Tensor) else 0

    cond_addr, a_addr, b_addr, out_addr = _addr(cond), _addr(a), _addr(b), output.buffer_address()
    # Number words are always present (0 when unused): the RT-arg vector length is constant per program variant.
    word_a = number_word(number_a, value_holder, fp32_dest_acc_en) if number_a is not None else 0
    word_b = number_word(number_b, value_holder, fp32_dest_acc_en) if number_b is not None else 0

    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks if STAGGER_BANKS else 1

    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core_idx, (core, start, core_tiles) in enumerate(assignment):
        m, h, w = _walk_coords(start, walk_order, tensor_mat, tensor_ht, tensor_wt)
        # Issue rotation (the reader applies it mod each block's extent): first page on bank core_idx % num_banks.
        issue_rot = (core_idx - start) % num_banks if STAGGER_BANKS else 0
        digits = _lead_digits(m, lead_sizes)
        lead_index = [sum(dg * st for dg, st in zip(digits, lead_strides[x])) for x in range(3)]
        reader_rt[core.x][core.y] = [
            *(cond_addr, a_addr, b_addr, m, h, w, core_tiles, issue_rot),
            *digits,
            *lead_index,
        ]
        writer_rt[core.x][core.y] = [out_addr, m, h, w, core_tiles, cond_addr, a_addr, b_addr]
        compute_rt[core.x][core.y] = [core_tiles, word_a, word_b]

    reader_defines, writer_defines, compute_defines = _ablation_defines()
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_where_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        defines=reader_defines,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_where_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        defines=writer_defines,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )

    # The DEST width is forced by bit-exactness, not a precision knob (no compute_kernel_config: the signature is fixed).
    compute_cfg = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=fp32_dest_acc_en, dst_full_sync_en=DST_FULL_SYNC)
    # 32-bit CBs unpack straight to DEST: never through the 19-bit srcA (float32 would drop 13 mantissa bits, int32 its
    # high bits). UInt16 CBs go through srcA as 16-bit integers (exact).
    unpack_modes = [ttnn.UnpackToDestMode.Default] * 64
    for index, fmt in ((CB_COND_TILES, cond_format), (CB_A_TILES, value_format), (CB_B_TILES, value_format)):
        if fmt in _WORD32:
            unpack_modes[index] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_cfg.unpack_to_dest_mode = unpack_modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_where_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        defines=compute_defines,
        runtime_args=compute_rt,
        config=compute_cfg,
    )

    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
