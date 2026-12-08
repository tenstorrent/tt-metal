# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_pool program descriptor: regime `separable_gather` (op_design.md, Blocking Model).

The work unit is a block: `block_planes` planes x a band of `block_out_h_tiles` output tile rows x a chunk of
`block_out_w_tiles` output tile columns. Its input footprint is staged in L1 once and runs through four compute
passes on the core that owns it:

    reader : load_footprint_block   DRAM -> cb_in_tiles (a batch of input tile rows per push)
    P1     : transpose_rows_step    cb_in_tiles -> cb_cols_rm (one RM row per input column)
    P2     : pool_w_step            W taps gathered from cb_cols_rm (strided tilize unpack), folded -> cb_wpool_tiles
    P2b    : transpose_wpool_block  cb_wpool_tiles -> cb_wpool_rm (one RM row per input row)
    P3     : pool_h_block           H taps gathered from cb_wpool_rm, folded -> cb_out_tiles
    writer : store_block            cb_out_tiles -> DRAM

Streaming (Refinement 3): P1 and P2 of an input tile row need only that row, so when a read batch (READ_BATCH_TILES)
is less than a plane's footprint, they run per batch as it lands (a "step"): P1 writes the batch's column block of
every cb_cols_rm row, and P2 folds the batch's W-pooled tiles; P2b and P3 run once per block, each waiting per row on
its input. One batch per plane is the whole-block schedule.

Depth fold (Refinement 4, regime `depth_fold`, nd = 3): a block is one output plane (n, c, od) (x a band x a chunk).
Its sections are the input depth planes of od's window that lie inside x (`dD` input planes apart), each run through
P1 / P2 / P2b exactly like a plane of a 2-D multi-plane block; P3 folds the (e, a) taps across the sections (D after H,
torch's (d, h, w) order). A depth tap outside x is absent: no section, no read.

Average (Refinement 5, variants AVG_BF16 / AVG_F32): the same schedule with a float32 sum fold in 32-bit DEST, identity
0, P2 scaling the W sums by 1 / Dw(j) and P3 the H (and depth) sums by 1 / (Dh(i) Dd(od)) or the override's
reciprocal, and AVG_BF16 rounded once to nearest even (CT args 56-58).

Refinement 6 (perf, Inception's branch average pool): avg folds sum AVG_TAPS_PER_PASS gathered taps per SFPU pass;
units are interleaved across cores (INTERLEAVE_UNITS: core k owns units k, k + N, ..., a runtime unit stride), so the
first wave of blocks spans every DRAM bank; and IDENTITY_ROWS_ONCE un-aliases cb_cols_rm / cb_wpool_rm on plans with
identity rows and several uniform blocks per core, so the identity tile-rows are packed once per core.

Adaptive pools (Refinement 7): each pooled axis of an adaptive pool is a uniform pool when its bins
[floor(i n / o), ceil((i + 1) n / o)) equal the windows of some (k, s, p = 0) clipped to [0, n) (adaptive_axis: o divides
n, the global pool, and every clipped-uniform axis), and runs through separable_gather / depth_fold as such. Otherwise
the axis is ragged (regime `ragged_restride`): its footprint comes from the bins, and between the pass that writes its
RM buffer (P1: cb_cols_rm for W; P2b: cb_wpool_rm for H) and the gather pass that reads it, the writer re-strides the
rows L1 -> L1 into cb_cols_rs / cb_wpool_rs (one DM <-> compute handshake per buffer per block): tap b of output q of
an output tile holding m outputs at row b m + q (tap-major), so the gather reads each tap with pitch 1, and taps past a
bin's end are identity rows (copied from the source buffer's post identity tile-row). A ragged depth axis is a
depth_fold whose section count is each output depth's bin size.

Global window (Refinement 8, regime `global_window`): an average whose every pooled dim's window is the whole dim
(adaptive_avg to o = 1, or avg with k = n, p = 0) over 2-D planes that fit one tile face (H, W <= 16) skips the four
passes. A block is one packed tile of `planes_per_tile` planes: the reader reads only the H valid face rows of each
plane's tile into its plane slot (`slot_rows` face rows of one face) of the block's tile, the compute copies the tile to
DEST and sums each slot on the vector unit (columns past W masked, sfpi lanes reduced by SFPTRANSP and lane
rotations), scales by 1 / (H W) (or the override's reciprocal) and rounds AVG_BF16 to nearest even, and packs one
values tile per block; the writer places each value in a zeroed output tile it stages in L1 and writes the whole tile.

Every block knob below (BLOCK_PLANES, READ_BATCH_TILES, IN_BATCHES_IN_FLIGHT, READ_BATCHES_ON_WIRE, TRIM_PADDED_READS,
OUT_TILES_IN_FLIGHT, AVG_TAPS_PER_PASS, INTERLEAVE_UNITS, IDENTITY_ROWS_ONCE, the GW_* knobs of
global_window, and the solved block_out_h_tiles / block_out_w_tiles) is defined once here and reaches the kernels as a compile-time (or, for the unit stride, runtime) arg;
every CB size, read batch and loop trip count derives from them.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE = 32

# ---- block knobs (single source of truth) ---------------------------------------------------------------------
BLOCK_PLANES = 1  # 2-D planes per block (lamp L3: >1 amortizes the four pass inits on tiny planes). A 3-D block is one
#                  output plane whose sections are its kD depth taps (DepthFold), so the knob is 2-D only.
READ_BATCH_TILES = 8  # reads per barrier the reader aims for: whole input tile rows (a divisor of the footprint's),
#                        issued in row-major page order so a batch spreads over consecutive DRAM banks (lamps L1, L6).
#                        A batch below the footprint is also the compute step (streaming). 1 = one row per barrier.
IN_BATCHES_IN_FLIGHT = 2  # cb_in_tiles depth, in read batches (the ring of landed and in-flight batches)
READ_BATCHES_ON_WIRE = 1  # read batches issued but not landed (one transaction id each, <= IN_BATCHES_IN_FLIGHT).
#                           1 (measured, Refinement 3): batch k+1 is issued as batch k lands, so the first batch lands
#                           at about half the read time instead of near its end (every core's requests share the DRAM
#                           banks), and a streaming step starts that much earlier.
TRIM_PADDED_READS = False  # lamp L7: skip the tile-padding faces of x's last tile row / column (H%32, W%32 <= 16).
#                            Parked off (Refinement 3, measured null on the stem: 10.90 vs 10.72 us, median of 3):
#                            every plane starts at DRAM bank 0, and the trimmed faces sit on banks 3-7 while banks 0-2
#                            still serve two full tiles per plane, so the bank-bound read time does not move.
OUT_TILES_IN_FLIGHT = 2  # cb_out_tiles depth, in tiles
AVG_TAPS_PER_PASS = 4  # avg (Refinement 6): taps gathered into DEST slots per SFPU sum pass, clamped to [2, DEST slots]
#                       (32-bit DEST: 4). 2 = one SFPU pass per tap, the Refinement 5 schedule. A 32-bit tap unpacks
#                       straight to DEST, and that unpack waits for the SFPU to go idle, so per-tap passes serialize it.
IDENTITY_ROWS_ONCE = True  # Refinement 6: when windows read identity rows (padding, overhang, dilation), some core owns
#                            several blocks, every block has the same footprint and the RM buffers fit L1 un-aliased,
#                            cb_cols_rm and cb_wpool_rm get their own bytes (no alias group A) and their identity
#                            tile-rows are packed in a core's first block only: later blocks find them in place (P1 /
#                            P2b push those pages unwritten). False: alias group A, identity rows packed every block.
INTERLEAVE_UNITS = True  # Refinement 6: core k of N owns units k, k + N, k + 2N, ... (the same count per core as
#                          split_work_to_cores' contiguous ranges), so the grid's first wave of blocks is N consecutive
#                          units: consecutive pages, every DRAM bank. False: core k owns a contiguous unit range; then
#                          with two whole-plane blocks per core every core's first block starts at page 2k*plane_pages,
#                          and on Inception's 4-page planes every first read batch lands on banks 0-3 of 8.
# Global window (Refinement 8, regime global_window: whole-dim avg windows over planes of at most one tile face).
GLOBAL_WINDOW = True  # build global_window where it applies; False: those pools run separable_gather
GW_MIN_SLOT_ROWS = 4  # face rows of a plane slot at least (4, 8 or 16; the slot is the smallest of them >= H): the
#                       block is 4 * 16 / slot_rows planes (16 planes of <= 4 rows, 8 of <= 8, 4 of <= 16). 16 = four
#                       planes per block whatever H.
GW_IN_TILES_IN_FLIGHT = 4  # cb_gw_plane_slots depth, in packed tiles (blocks)
GW_READ_TILES_ON_WIRE = 2  # blocks whose reads are issued and not landed (one transaction id each, <= the depth)
GW_OUT_SLOTS = 32  # zeroed output tiles the writer stages (a ring, flushed per lap); capped at a core's plane count
GW_ZERO_FIRST = True  # the writer writes each output tile's zero body (all but its first 64 B) up front, before any
#                       value exists, then each value's 64-B head as values arrive (disjoint bytes, no ordering needed).
#                       Alone it measured flat; it is what lets GW_READER_BODY_STRIDE move body bytes onto NoC0.
GW_READER_BODY_STRIDE = {2048: 8, 4096: 3}  # with GW_ZERO_FIRST, per output page size (or one int for every size):
#                            the reader (NCRISC, NoC0; idle after its reads) writes the zero bodies of its core's planes
#                            i with i % stride == 0, the writer (NoC1) the others, so part of the body bytes ride
#                            NoC0's links. 0: the writer writes them all. Measured (resnet50_global, median of 3): bf16
#                            15.9 (off) / 18.4 (2) / 15.8 (3) / 14.5 (6) / 14.3 (8) / 14.8 (12) us; f32 31.1 (off) /
#                            32.8 (2) / 26.2 (3) / 29.3 (6) / 29.6 (8) us. Every body on NoC0 (1): 26 / 51 us.
GW_BANK_AFFINE = False  # with the output in DRAM: each core owns planes whose pages (output and input: page p is
#                         plane p, in DRAM bank p % banks) sit in the bank nearest it along NoC1's -x / -y routes, so a
#                         bank's writes (and reads) come from the cores beside it (examples read_coalescing: bank
#                         affinity). Parked off: measured 26.9 vs 15.9 us bf16 and 35.9 vs 30.9 us f32 (25.6 us f32 with
#                         GW_ZERO_FIRST, but 18.0 bf16, and 24-48 us with any reader body share).
# Max with indices (Refinement 9).
PACKED_INDEX = True  # MAX_BF16_IDX: P2 carries each W-pooled element's flat index in the low half of its 32-bit value
#                      word (a bfloat16 value leaves it 0) where every index the fold can hold fits 16 bits
#                      (packed_index_applies), so P2b transposes and P3 gathers one tile per position instead of a value
#                      and an index tile, and cb_wpool_idx_tiles / cb_wpool_idx_rm are not allocated. False: separate
#                      index tiles (the Refinement 2 datapath).
ROTATE_OUT_TILES = True  # with the output in DRAM: P3 and the output drains visit each output plane's block tiles from
#                          tile (plane / (banks / g)) % g, g = gcd(plane_pages, banks) (mod the block's tiles) on,
#                          cyclically (Perf 1; aten_pool_common.hpp out_rotation), so the cores that write their planes'
#                          tiles at the same moment spread over the DRAM banks (unrotated, 64 stem planes of 4 pages
#                          write each step's 64 tiles to 2 of 8 banks). False: row-major in every block.
GW_FACE = 16  # a plane slot lives in one tile face: H, W <= 16 (a mechanism cap, not a knob)
L1_CB_BUDGET = 1 << 20  # bytes of CB L1 a block may use (Work Distribution step B)
GATHER_PITCH_LIMIT = 1 << 20  # bytes: the unpacker's tilize row pitch register is 16 bits in 16-B units
READS_PER_TRANSACTION_ID = 255  # NOC_MAX_TRANSACTION_ID_COUNT: a read batch carries one transaction id

# Perf ablation only (empty in production): ("ATEN_POOL_SKIP_READ", "1") / ("ATEN_POOL_SKIP_WRITE", "1") stub the
# reader's / writer's NoC payload, ("ATEN_POOL_SKIP_COMPUTE", "1") the compute passes' payload; CB synchronization
# and trip counts stay. The per-stage device-profiler zones are permanent since Perf 1 (MaybeDeviceZoneScope in every
# kernel, free when the profiler is off); the old ("ATEN_POOL_ZONES", "1") define is a no-op.
KERNEL_DEFINES = []

# ---- CB indices (semantic names) -------------------------------------------------------------------------------
CB_IN_TILES = 0  # reader -> P1: footprint tiles, one input tile column per push
CB_COLS_RM = 1  # P1 -> P2: RM rows = input columns (alias group A)
CB_WPOOL_TILES = 2  # P2 -> P2b: W-pooled tiles (rows = output columns, columns = input rows)
CB_WPOOL_RM = 3  # P2b -> P3: RM rows = input rows (alias group A)
CB_OUT_TILES = 4  # P3 -> writer: output tiles
# Refinement 2, variants *_IDX only (op_design.md "CBs added by later refinements"):
CB_WPOOL_IDX_TILES = 5  # P2 -> P2b: the W-pooled tiles' int32 indices
CB_WPOOL_IDX_RM = 6  # P2b -> P3: RM rows of indices (live with cb_wpool_rm, so its own allocation)
CB_OUT_IDX_TILES = 7  # P3 -> writer: output index tiles (int32)
# Refinement 7, ragged adaptive axes only (regime ragged_restride): the writer's re-strided copies of the RM buffers.
CB_COLS_RS = 8  # writer -> P2: cb_cols_rm's rows re-strided (ragged W)
CB_WPOOL_RS = 9  # writer -> P3: cb_wpool_rm's rows re-strided (ragged H)
CB_WPOOL_IDX_RS = 10  # writer -> P3: cb_wpool_idx_rm's rows re-strided (ragged H, with indices)
# Refinement 8, regime global_window only (no separable CB is allocated there):
CB_GW_PLANE_SLOTS = 11  # reader -> compute: packed tiles of plane slots (each plane's H valid face rows)
CB_GW_VALUES = 12  # compute -> writer: one values tile per block (plane s's average at face 0 row s, column 0)
CB_GW_OUT_STAGING = 13  # writer only: zeroed output tiles, one value placed at (0, 0) per plane
CB_GW_ZERO_BODY = 14  # reader only (GW_ZERO_FIRST with GW_READER_BODY_STRIDE): the zero tile its body writes copy
NUM_CB_SLOTS = 64  # length of ComputeConfigDescriptor.unpack_to_dest_mode
DEST_SLOTS_32BIT = 4  # tiles in one half of a 32-bit DEST (half-sync): avg's fold always runs in 32-bit DEST


def _cdiv(a, b):
    return -(-a // b)


def _largest_divisor_le(n, cap):
    return max(d for d in range(1, min(n, cap) + 1) if n % d == 0)


@dataclass(frozen=True)
class Variant:
    """The compile-time variant (op_design.md, Compile-time variants): MAX_BF16, MAX_BF16_IDX, MAX_F32[_IDX],
    MAX_I32[_IDX], AVG_BF16, AVG_F32. Every 32-bit CB is labelled Int32, so the unpacker (unpack-to-dest) and packer
    move its bits raw: float32 values, int32 values, int32 index bit patterns and float32 partial sums alike (no format
    conversion, no denormal flush), and value and index taps share one unpack / pack configuration."""

    value_32bit: bool  # x is float32 or int32: values pass through 32-bit DEST and Int32-labelled CBs
    int_values: bool  # x is int32: the fold orders signed integers (no NaN, no signed zero)
    with_indices: bool  # return_indices: the fold carries an int32 index per element
    avg: bool = False  # mode avg (Refinement 5): float32 window sums in 32-bit DEST, times the reciprocal divisor
    # Refinement 9 (PACKED_INDEX, packed_index_applies): MAX_BF16_IDX's index rides in the low half of the value words.
    packed_index: bool = False

    @property
    def idx_tiles(self):  # the index travels in its own tiles through P2 / P2b / P3 (cb_wpool_idx_tiles / _rm)
        return self.with_indices and not self.packed_index

    @property
    def dest_32bit(self):
        # AVG_BF16 too: its partial sums are float32 (cb_wpool_* Int32-labelled, raw float32 bits).
        return self.value_32bit or self.with_indices or self.avg

    @property
    def in_format(self):  # cb_in_tiles: x's pages
        return ttnn.int32 if self.value_32bit else ttnn.bfloat16

    @property
    def cols_format(self):
        """cb_cols_rm: x's values. MAX_BF16_IDX and AVG_BF16 keep them bfloat16 (half the L1 and gather bytes of a
        widened copy): P2 gathers them through srcA into 32-bit DEST, exactly."""
        return self.in_format

    @property
    def wpool_format(self):  # cb_wpool_tiles / cb_wpool_rm: 32-bit whenever DEST is (value and index taps share it)
        return ttnn.int32 if self.dest_32bit else ttnn.bfloat16

    @property
    def out_format(self):  # cb_out_tiles: the output's bits
        return ttnn.int32 if self.value_32bit else ttnn.bfloat16


def variant_of(dtype, return_indices, mode="max"):
    # adaptive_avg is AVG_* (its bins' divisors), adaptive_max is MAX_* (torch's max rule and index).
    avg = mode in ("avg", "adaptive_avg")
    return Variant(dtype in (ttnn.float32, ttnn.int32), dtype == ttnn.int32, bool(return_indices), avg)


def packed_index_applies(variant, x_shape, geometry):
    """PACKED_INDEX's predicate (Refinement 9): MAX_BF16_IDX on uniform axes with kW <= the 32-bit DEST slots (one P2 SFPU
    pass per W-pooled tile), where every index a fold state can hold fits the low 16 bits of a value word. P2 folds whole
    input tile rows (rows up to 32 ceil(H / 32) - 1, x's tile padding included, masked later), and a W start moves past
    the padding by whole dilation steps, so the bound is (D H + 32) W + kW dW (D = 1 in 2-D)."""
    if not (variant.with_indices and not variant.value_32bit and not variant.avg):
        return False
    axes = axis_geometries(x_shape, geometry)
    if any(a.ragged for a in axes):
        return False
    geom_w = axes[-1]
    if geom_w.k > DEST_SLOTS_32BIT:
        return False
    depth = axes[0].n if len(axes) == 3 else 1
    H, W = axes[-2].n, geom_w.n
    return (depth * H + TILE) * W + geom_w.k * geom_w.d < (1 << 16)


def recip_bits(d):
    """float32 bits of 1/d, correctly rounded (ties to even), for a non-zero int d (|d| < 2^125): the reciprocal of an
    avg divisor. The same integer long division as aten_pool_common.hpp `recip_bits` (which covers the per-output
    divisors on the device), here for any Python int (divisor_override)."""
    sign = 0x80000000 if d < 0 else 0
    m = abs(int(d))
    e = m.bit_length() - 1  # floor(log2 m)
    if m & (m - 1) == 0:
        return sign | ((127 - e) << 23)
    # 1/m = 2^-(e+1) * (2^(e+1) / m), the second factor in (1, 2): its 24 significant bits, rounded to nearest even.
    q, r = divmod(1 << (e + 1 + 23), m)
    if 2 * r > m or (2 * r == m and q & 1):
        q += 1
    if q >> 24:
        return sign | ((127 - e) << 23)
    return sign | ((127 - (e + 1)) << 23) | (q & 0x7FFFFF)


def _tile_bytes(fmt):
    return TILE * TILE * (4 if fmt == ttnn.int32 else 2)


@dataclass(frozen=True)
class AxisFootprint:
    """The input footprint of one pooled axis for a given output-block extent (in output tiles)."""

    block_in_tiles: int  # max over blocks of the footprint's input tile count (the nominal pitch)
    pre_tile_rows: int  # identity tile-rows before the footprint in the RM buffers (padding reach)
    post_tile_rows: int  # identity tile-rows after the footprint (rows past it that any gather reads)
    uniform: bool = True  # every block's footprint has block_in_tiles input tiles (its identity rows sit alike)
    # Ragged adaptive axis (Refinement 7): tile-rows of one section of the re-strided copy the gathers read (0: none).
    restride_tile_rows: int = 0


@dataclass(frozen=True)
class AxisGeom:
    """One pooled axis as the gather passes see it: input size n, output size o, kernel k, stride s, padding p,
    dilation d. A ragged adaptive axis (Refinement 7) is gathered from its re-strided copy: k = the largest bin, s = 1
    (the gather pitch: tap-major rows), p = 0, d = 1; its footprint and divisors come from the adaptive bins."""

    n: int
    o: int
    k: int
    s: int
    p: int
    d: int
    ragged: bool = False


def _as_axis(geom):
    """An AxisGeom, or a plain (n, o, k, s, p, d) tuple (a uniform axis)."""
    return geom if isinstance(geom, AxisGeom) else AxisGeom(*geom)


def adaptive_bins(n, o):
    """torch's adaptive bins of one axis: starts floor(i n / o), ends ceil((i + 1) n / o)."""
    return [(i * n) // o for i in range(o)], [-(-(i + 1) * n // o) for i in range(o)]


def adaptive_axis(n, o):
    """The gather geometry of one adaptive axis. Uniform when the bins are the windows of (k, s, p = 0) clipped to
    [0, n) (_verify_adaptive_axis): o | n (k = s = n / o), the global pool (o = 1: k = n; s = 1 keeps the output tile's
    unused rows' gathers next to the footprint), and every clipped-uniform axis (k = the first bin, s = the second
    start; a clipped last window reads identity rows, and the avg divisor counts the real elements). Else ragged."""
    if o == 1:
        return AxisGeom(n, 1, n, 1, 0, 1)
    starts, ends = adaptive_bins(n, o)
    k, s = ends[0], starts[1]
    if s >= 1 and all(starts[i] == i * s and ends[i] == min(i * s + k, n) for i in range(o)):
        return AxisGeom(n, o, k, s, 0, 1)
    return AxisGeom(n, o, max(e - b for b, e in zip(starts, ends)), 1, 0, 1, ragged=True)


def axis_geometries(x_shape, geometry):
    """The pooled axes (outermost first: D, H, W), each as the gather passes see it."""
    if len(geometry) == 1:  # adaptive: (output_size,)
        out = geometry[0]
        return [adaptive_axis(n, o) for n, o in zip(x_shape[-len(out) :], out)]
    from .aten_pool import _out_size  # local import: aten_pool imports this module

    kernel, stride, padding, dilation, ceil_mode = geometry
    return [
        AxisGeom(n, _out_size(n, k, s, p, d, ceil_mode), k, s, p, d)
        for n, k, s, p, d in zip(x_shape[-len(kernel) :], kernel, stride, padding, dilation)
    ]


def axis_reads_identity(geom):
    """The axis's RM buffer carries identity tile-rows: windows reaching outside the input, or a ragged axis (its
    re-stride copies the identity rows past each short bin from the post tile-row)."""
    return geom.ragged or reads_identity_rows(geom.n, geom.o, geom.k, geom.s, geom.p, geom.d)


def footprint(geom, block_out_tiles):
    """The footprint of one pooled axis (uniform: axis_footprint; ragged: ragged_footprint)."""
    if geom.ragged:
        return ragged_footprint(geom.n, geom.o, geom.k, block_out_tiles)
    return axis_footprint(geom.n, geom.o, geom.k, geom.s, geom.p, geom.d, block_out_tiles)


def ragged_footprint(n, o, k, block_out_tiles):
    """Footprint of a ragged adaptive axis (largest bin k): block blk's outputs [i0, i1) read input rows
    [start(i0), end(i1 - 1)). The source RM buffer has no pre identity tile-row and one post identity tile-row (the
    re-stride's identity source). The re-strided copy holds, per output tile with m outputs, tap b of output q at row
    b m + q of the tile's 32 k rows; the tensor's last, partial tile needs only (k - 1) m + 32 of them (its gathers read
    32 rows from each tap's start). Mirrors aten_pool_common.hpp `axis_block_ragged`."""
    starts, ends = adaptive_bins(n, o)
    out_tiles = _cdiv(o, TILE)
    max_in, min_in, max_rows = 1, None, 0
    for blk in range(_cdiv(out_tiles, block_out_tiles)):
        i0 = TILE * blk * block_out_tiles
        i1 = min(i0 + TILE * block_out_tiles, o)
        first, last = starts[i0] // TILE, (ends[i1 - 1] - 1) // TILE
        max_in = max(max_in, last - first + 1)
        min_in = last - first + 1 if min_in is None else min(min_in, last - first + 1)
        tiles_valid = _cdiv(i1 - i0, TILE)
        m_last = i1 - i0 - TILE * (tiles_valid - 1)
        max_rows = max(max_rows, (tiles_valid - 1) * TILE * k + (k - 1) * m_last + TILE)
    return AxisFootprint(max_in, 0, 1, min_in == max_in, _cdiv(max_rows, TILE))


def axis_footprint(n, o, k, s, p, d, block_out_tiles):
    """Footprint of one pooled axis: input size n, output size o, kernel k, stride s, padding p, dilation d,
    blocks of `block_out_tiles` output tiles. Mirrors aten_pool_common.hpp `axis_block` exactly."""
    out_tiles = _cdiv(o, TILE)
    pre = _cdiv(p, TILE)
    max_in = 1
    min_in = None
    max_rows = 0
    for blk in range(_cdiv(out_tiles, block_out_tiles)):
        i0 = TILE * blk * block_out_tiles
        i1 = min(i0 + TILE * block_out_tiles, o)
        lo = max(i0 * s - p, 0)
        hi = min((i1 - 1) * s - p + (k - 1) * d, n - 1)
        first = lo // TILE
        last = max(hi // TILE, first)
        max_in = max(max_in, last - first + 1)
        min_in = last - first + 1 if min_in is None else min(min_in, last - first + 1)
        # The last buffer row any gather of a (whole) valid output tile reads, garbage rows of a partial tile included.
        tiles_valid = _cdiv(i1 - i0, TILE)
        r_max = pre * TILE + (i0 + TILE * tiles_valid - 1) * s - p + (k - 1) * d - TILE * first
        max_rows = max(max_rows, r_max + 1)
    post = max(0, _cdiv(max_rows, TILE) - pre - max_in)
    return AxisFootprint(max_in, pre, post, min_in == max_in)


@dataclass(frozen=True)
class DepthFold:
    """The depth axis of a 3-D pool (regime `depth_fold`): input depth D, output depth OD, kernel k, stride s, padding
    p, dilation d. A block's sections are the depth taps of one output plane, so every block-sized CB holds k of them.
    """

    D: int
    OD: int
    k: int
    s: int
    p: int
    d: int
    ragged: bool = False  # Refinement 7: adaptive depth bins that are not clipped-uniform (k = the largest bin)


@dataclass(frozen=True)
class BlockPlan:
    block_out_h_tiles: int
    block_out_w_tiles: int
    h: AxisFootprint
    w: AxisFootprint
    planes: int  # output planes: N*C (2-D), N*C*OD (3-D)
    num_units: int
    alias_pages: int  # pages of alias group A in cb_cols_rm's page size (cb_cols_rm / cb_wpool_rm share the bytes)
    alias_pages_wpool: int  # the same bytes in cb_wpool_rm's page size (differs when the two page sizes differ)
    wpool_rm_pages: int  # pages of one block in cb_wpool_rm (cb_wpool_idx_rm's capacity)
    in_rows_per_batch: int  # input tile rows per reader barrier, a divisor of block_in_h_tiles (streaming when less)
    in_rows_in_flight: int  # cb_in_tiles depth in input tile rows
    cb_pages: dict  # CB name -> pages
    cb_bytes: dict  # CB name -> bytes
    depth: DepthFold | None = None  # 3-D: the depth fold (None for 2-D)
    sections: int = 1  # plane sections in every block-sized CB: BLOCK_PLANES (2-D), kD (3-D)
    # IDENTITY_ROWS_ONCE: cb_cols_rm and cb_wpool_rm have their own bytes (no alias group A), so their identity tile-rows
    # stay in place from a core's first block on.
    identity_rows_once: bool = False
    geom_h: AxisGeom | None = None  # the pooled H / W axes as the gather passes see them (Refinement 7)
    geom_w: AxisGeom | None = None


def _plan(planes, out_ht, out_wt, bh, bw, geom_h, geom_w, variant, depth=None, identity_rows_once=False):
    """CB plan for block extents (bh, bw) and the variant: the single source of every CB size. `planes` counts output
    planes; with `depth` (3-D) a block is one output plane of depth.k sections (Work Distribution step B's fit predicate
    counts them through every block-sized CB). `identity_rows_once`: cb_cols_rm and cb_wpool_rm un-aliased.
    geom_h / geom_w: AxisGeom, or plain (n, o, k, s, p, d) tuples (uniform axes)."""
    geom_h, geom_w = _as_axis(geom_h), _as_axis(geom_w)
    sections = depth.k if depth is not None else BLOCK_PLANES
    block_out_planes = 1 if depth is not None else BLOCK_PLANES
    fh = footprint(geom_h, bh)
    fw = footprint(geom_w, bw)
    block_cols_rm_tile_rows = fw.pre_tile_rows + fw.block_in_tiles + fw.post_tile_rows
    block_wpool_rm_tile_rows = fh.pre_tile_rows + fh.block_in_tiles + fh.post_tile_rows
    cols_rm_pages = sections * block_cols_rm_tile_rows * fh.block_in_tiles
    wpool_rm_pages = sections * block_wpool_rm_tile_rows * bw
    tb_cols, tb_wpool = _tile_bytes(variant.cols_format), _tile_bytes(variant.wpool_format)
    if identity_rows_once:  # two allocations: each RM buffer's fifo is exactly its block (no alias tail)
        alias_pages, alias_pages_wpool = cols_rm_pages, wpool_rm_pages
        rm_pages = {"cb_cols_rm": cols_rm_pages, "cb_wpool_rm": wpool_rm_pages}
        rm_bytes = {"cb_cols_rm": cols_rm_pages * tb_cols, "cb_wpool_rm": wpool_rm_pages * tb_wpool}
    else:
        # Alias group A: one allocation, a whole number of pages of either member (the page sizes divide each other).
        alias_unit = max(tb_cols, tb_wpool)
        alias_bytes = _cdiv(max(cols_rm_pages * tb_cols, wpool_rm_pages * tb_wpool), alias_unit) * alias_unit
        alias_pages = alias_bytes // tb_cols
        alias_pages_wpool = alias_bytes // tb_wpool
        rm_pages = {"alias_group_a": alias_pages}
        rm_bytes = {"alias_group_a": alias_bytes}
    # Read batch = compute step: whole input tile rows of one plane, a divisor of the footprint's rows (a step writes
    # one column block of cb_cols_rm); a trimmed last column takes two reads per row.
    rows_target = max(
        1, min(_cdiv(READ_BATCH_TILES, fw.block_in_tiles), READS_PER_TRANSACTION_ID // (fw.block_in_tiles + 1))
    )
    # Ragged W (Refinement 7): P1 still streams per batch, and P2 runs once per block on the writer's re-strided copy.
    in_rows_per_batch = _largest_divisor_le(fh.block_in_tiles, rows_target)
    in_rows_in_flight = IN_BATCHES_IN_FLIGHT * in_rows_per_batch
    cb_pages = {
        "cb_in_tiles": in_rows_in_flight * fw.block_in_tiles,
        **rm_pages,
        "cb_wpool_tiles": sections * bw * fh.block_in_tiles,
        "cb_out_tiles": OUT_TILES_IN_FLIGHT,
    }
    cb_bytes = {
        "cb_in_tiles": cb_pages["cb_in_tiles"] * _tile_bytes(variant.in_format),
        **rm_bytes,
        "cb_wpool_tiles": cb_pages["cb_wpool_tiles"] * tb_wpool,
        "cb_out_tiles": OUT_TILES_IN_FLIGHT * _tile_bytes(variant.out_format),
    }
    # Ragged axes (Refinement 7): the re-strided copies, rows as long as their source's.
    if geom_w.ragged:
        cb_pages["cb_cols_rs"] = sections * fw.restride_tile_rows * fh.block_in_tiles
        cb_bytes["cb_cols_rs"] = cb_pages["cb_cols_rs"] * tb_cols
    if geom_h.ragged:
        cb_pages["cb_wpool_rs"] = sections * fh.restride_tile_rows * bw
        cb_bytes["cb_wpool_rs"] = cb_pages["cb_wpool_rs"] * tb_wpool
        if variant.with_indices:
            cb_pages["cb_wpool_idx_rs"] = cb_pages["cb_wpool_rs"]
            cb_bytes["cb_wpool_idx_rs"] = cb_pages["cb_wpool_rs"] * _tile_bytes(ttnn.int32)
    if variant.with_indices:  # the index twins of cb_wpool_tiles / cb_wpool_rm (unless packed) / cb_out_tiles, int32
        cb_pages["cb_out_idx_tiles"] = OUT_TILES_IN_FLIGHT
        if variant.idx_tiles:
            cb_pages.update(cb_wpool_idx_tiles=cb_pages["cb_wpool_tiles"], cb_wpool_idx_rm=wpool_rm_pages)
        tb_idx = _tile_bytes(ttnn.int32)
        cb_bytes.update(
            {
                name: cb_pages[name] * tb_idx
                for name in ("cb_wpool_idx_tiles", "cb_wpool_idx_rm", "cb_out_idx_tiles")
                if name in cb_pages
            }
        )
    num_units = _cdiv(planes, block_out_planes) * _cdiv(out_ht, bh) * _cdiv(out_wt, bw)
    return BlockPlan(
        bh,
        bw,
        fh,
        fw,
        planes,
        num_units,
        alias_pages,
        alias_pages_wpool,
        wpool_rm_pages,
        in_rows_per_batch,
        in_rows_in_flight,
        cb_pages,
        cb_bytes,
        depth,
        sections,
        identity_rows_once,
        geom_h,
        geom_w,
    )


def _fits(plan, variant, s_h, s_w):
    l1 = sum(plan.cb_bytes.values())
    p2_pitch = s_w * plan.h.block_in_tiles * TILE * (_tile_bytes(variant.cols_format) // (TILE * TILE))
    p3_pitch = s_h * plan.block_out_w_tiles * TILE * (_tile_bytes(variant.wpool_format) // (TILE * TILE))
    return (
        l1 <= L1_CB_BUDGET
        and p2_pitch < GATHER_PITCH_LIMIT
        and p3_pitch < GATHER_PITCH_LIMIT
        # A read batch carries one transaction id (a trimmed last column takes two reads per row).
        and plan.in_rows_per_batch * (plan.w.block_in_tiles + 1) <= READS_PER_TRANSACTION_ID
    )


BALANCED_SPLIT = True  # Work Distribution step C, balance (Perf 1): when step B's blocks fill the grid, cut every free
#                        axis (_free_cut: no halo re-read, no identity tile-rows) to one output tile per block, so the
#                        units spread evenly and a core's next block reads while it computes (segnet (2,64,64,128) k2 +
#                        indices 17.15 -> 13.44 us; perf_experiments/balanced_split). False: no split once step B's
#                        blocks fill half the grid (the occupancy rule alone; test_aten_pool_knobs pins step B's cuts).


def _axis_blocks(geom, block_out_tiles):
    """[(output tiles, footprint input tiles)] of every block along one pooled axis: aten_pool_common.hpp axis_block's
    valid counts (axis_block_ragged's for a ragged adaptive axis), halo re-reads included."""
    g = _as_axis(geom)
    out = []
    starts, ends = adaptive_bins(g.n, g.o) if g.ragged else (None, None)
    for blk in range(_cdiv(_cdiv(g.o, TILE), block_out_tiles)):
        i0 = TILE * blk * block_out_tiles
        i1 = min(i0 + TILE * block_out_tiles, g.o)
        if g.ragged:
            first, last = starts[i0] // TILE, (ends[i1 - 1] - 1) // TILE
        else:
            first = max(i0 * g.s - g.p, 0) // TILE
            last = max(min((i1 - 1) * g.s - g.p + (g.k - 1) * g.d, g.n - 1) // TILE, first)
        out.append((_cdiv(i1 - i0, TILE), last - first + 1))
    return out


def _free_cut(geom, block_out_tiles):
    """A cut of one pooled axis into blocks of block_out_tiles output tiles is free when it re-reads nothing (the blocks'
    footprints add up to the whole axis's) and repeats no identity tile-rows (the axis reads none: no padding, ceil
    overhang or ragged bins). Halo and padded cuts measured +10 to +100% (perf_experiments/balanced_split)."""
    g = _as_axis(geom)
    if axis_reads_identity(g):
        return False
    whole = _axis_blocks(g, _cdiv(g.o, TILE))[0][1]
    return sum(in_tiles for _, in_tiles in _axis_blocks(g, block_out_tiles)) == whole


def solve_blocks(x_shape, geometry, num_cores, variant):
    """Work Distribution steps A (traffic), B (L1 and pitch caps), C (occupancy). The single source of
    block_out_h_tiles / block_out_w_tiles."""
    axes = axis_geometries(x_shape, geometry)  # (D,) H, W as the gather passes see them (adaptive: Refinement 7)
    nd = len(axes)
    H, W = x_shape[-2], x_shape[-1]
    from .aten_pool import output_shape  # local import: aten_pool imports this module

    out_shape = output_shape((x_shape, geometry))
    OH, OW = out_shape[-2:]
    out_ht, out_wt = _cdiv(OH, TILE), _cdiv(OW, TILE)
    # H and W are the last two pooled dims; 3-D adds the depth fold over the first.
    geom_h, geom_w = axes[-2], axes[-1]
    depth = None
    if nd == 3:
        g = axes[0]
        depth = DepthFold(g.n, g.o, g.k, g.s, g.p, g.d, g.ragged)
    # Output planes: x's leading dims (and, in 3-D, the output depth): one per (n, c[, od]).
    planes = math.prod(out_shape[:-2])

    def plan(bh, bw, identity_rows_once=False):
        return _plan(planes, out_ht, out_wt, bh, bw, geom_h, geom_w, variant, depth, identity_rows_once)

    # A: whole planes.
    bh, bw = out_ht, out_wt
    # B: cut bands first, then chunks, until the block fits L1 and the gather pitch caps.
    while not _fits(plan(bh, bw), variant, geom_h.s, geom_w.s):
        if bh > 1:
            bh -= 1
        elif bw > 1:
            bw -= 1
        else:
            raise NotImplementedError(
                f"aten_pool: one output tile's input footprint does not fit L1 for x {x_shape}, geometry {geometry}"
            )
    # C: occupancy. If the blocks fill less than half the grid, take the finest split (bands first, then chunks)
    # that still has at most one block per core.
    if plan(bh, bw).num_units < num_cores / 2:
        while bh > 1 and plan(bh - 1, bw).num_units <= num_cores:
            bh -= 1
        if bh == 1:
            while bw > 1 and plan(bh, bw - 1).num_units <= num_cores:
                bw -= 1
    # C, balance (BALANCED_SPLIT, Perf 1): if they fill the grid, cut every free axis to one output tile per block (bands
    # first; chunks once bands are single tile rows). Between half the grid and the grid, cuts measured mixed (-7% to
    # +7%), and halo or padded axes are not free.
    elif BALANCED_SPLIT and plan(bh, bw).num_units >= num_cores:
        eh = 1 if _free_cut(geom_h, 1) else bh
        ew = 1 if (eh == 1 and _free_cut(geom_w, 1)) else bw
        if (eh, ew) != (bh, bw) and _fits(plan(eh, ew), variant, geom_h.s, geom_w.s):
            bh, bw = eh, ew
    # Identity rows once (IDENTITY_ROWS_ONCE): worth un-aliasing the RM buffers only when windows read identity rows and
    # some core owns several blocks; legal when every block's footprint (so its identity rows) sits alike and the two
    # buffers fit L1 apart. The extents stay those solved above.
    chosen = plan(bh, bw)
    if (
        IDENTITY_ROWS_ONCE
        and (axis_reads_identity(geom_h) or axis_reads_identity(geom_w))
        and chosen.num_units > num_cores
        and chosen.h.uniform
        and chosen.w.uniform
    ):
        unaliased = plan(bh, bw, identity_rows_once=True)
        if _fits(unaliased, variant, geom_h.s, geom_w.s):
            chosen = unaliased
    return chosen, (H, W, OH, OW, out_ht, out_wt)


def reads_identity_rows(n, o, k, s, p, d):
    """True when some valid window of one pooled axis has a tap outside [0, n): left padding, or a last window that
    runs past the input (right padding, ceil_mode overhang, dilation). Its RM buffer's non-data tile-rows (pre, ragged
    filler, post) then must hold the max identity (-inf). Inside windows never read them."""
    return p > 0 or (o - 1) * s - p + (k - 1) * d > n - 1


@dataclass(frozen=True)
class GlobalWindowPlan:
    """Regime global_window (Refinement 8): a block is one packed tile of planes_per_tile plane slots; slot s sits in
    face s // slots_per_face, face rows (s % slots_per_face) * slot_rows onward, and holds its plane's H valid face rows
    (the rows past H stay 0: the reader zeroes its ring once and never writes them)."""

    slot_rows: int  # face rows per plane slot (4, 8 or 16)
    planes: int  # planes = units (one output tile each)
    out_slots: int  # zeroed output tiles the writer stages
    cb_pages: dict  # CB name -> pages
    cb_bytes: dict  # CB name -> bytes

    @property
    def planes_per_tile(self):
        return 4 * (GW_FACE // self.slot_rows)

    @property
    def num_units(self):
        return self.planes


def gw_reader_body_stride(out_page_bytes):
    """GW_READER_BODY_STRIDE for this output page size (an int applies to every size)."""
    knob = GW_READER_BODY_STRIDE
    return knob.get(out_page_bytes, 0) if isinstance(knob, dict) else int(knob)


def global_window_axes(x_shape, geometry, variant):
    """The regime predicate (op_design.md, Regimes): every pooled dim's window covers the whole dim (adaptive o = 1, or
    k = n with p = 0, d = 1: one output per plane), an average without indices, 2-D, and the plane fits one tile face
    (H, W <= GW_FACE, so a plane slot is one face's rows). Max pools and larger planes run separable_gather."""
    if not GLOBAL_WINDOW or not variant.avg or variant.with_indices:
        return False
    axes = axis_geometries(x_shape, geometry)
    return len(axes) == 2 and all(
        g.o == 1 and g.k == g.n and g.p == 0 and g.d == 1 and not g.ragged and g.n <= GW_FACE for g in axes
    )


def global_window_plan(x_shape, geometry, num_cores, variant, per_core_max=None):
    """global_window's plan, or None where the regime does not apply. The single source of its CB sizes.
    per_core_max: the most planes a core owns (default: an even split over num_cores)."""
    if not global_window_axes(x_shape, geometry, variant):
        return None
    H = x_shape[-2]
    slot_rows = max(GW_MIN_SLOT_ROWS, next(r for r in (4, 8, GW_FACE) if r >= H))
    assert slot_rows in (4, 8, GW_FACE), slot_rows
    planes = math.prod(x_shape[:-2])
    tb_in, tb_out = _tile_bytes(variant.in_format), _tile_bytes(variant.out_format)
    per_core_max = _cdiv(planes, num_cores) if per_core_max is None else per_core_max
    out_slots = max(1, min(GW_OUT_SLOTS, per_core_max))
    # GW_ZERO_FIRST: the zero body every output tile's body write copies (one tile), then the ring of 64-B heads (an
    # output tile's first DRAM burst: the value at (0, 0) and zeros); else a ring of whole output tiles.
    head_bytes = _cdiv(TILE // 2 * tb_out // (TILE * TILE), 64) * 64  # aten_pool_common.hpp gw_head_bytes
    staged = 1 + _cdiv(out_slots * head_bytes, tb_out) if GW_ZERO_FIRST else out_slots
    cb_pages = {"cb_gw_plane_slots": GW_IN_TILES_IN_FLIGHT, "cb_gw_values": 2, "cb_gw_out_staging": staged}
    if GW_ZERO_FIRST and gw_reader_body_stride(tb_out) > 0:
        cb_pages["cb_gw_zero_body"] = 1
    cb_bytes = {name: pages * (tb_in if name == "cb_gw_plane_slots" else tb_out) for name, pages in cb_pages.items()}
    return GlobalWindowPlan(slot_rows, planes, out_slots, cb_pages, cb_bytes)


def bank_affine_assignment(device, grid, num_units):
    """GW_BANK_AFFINE: [(core, unit_start, count, unit_stride)] for every core of the grid. Unit (plane) p's pages sit
    in DRAM bank p % banks. Each core serves the bank whose NoC1-optimal worker (the device's DRAM bank -> worker map)
    it reaches downstream on NoC1 (-x, -y: that worker at or left of and above it) in the fewest hops, so its writes
    (and NoC0's read returns, +x / +y) stay short; the n cores of a bank take its units round robin."""
    optimal = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(device, ttnn.NOC.NOC_1)
    banks = len(optimal)
    cores = [ttnn.CoreCoord(x, y) for y in range(grid.y) for x in range(grid.x)]

    def hops(c, b):
        return abs(c.x - optimal[b].x) + abs(c.y - optimal[b].y)

    def bank_of(c):
        downstream = [b for b in range(banks) if optimal[b].x <= c.x and optimal[b].y <= c.y]
        return min(downstream or range(banks), key=lambda b: (hops(c, b), b))

    served = {b: [] for b in range(banks)}
    for c in cores:
        served[bank_of(c)].append(c)
    assert all(served.values()), "every DRAM bank needs a core"
    assignment = []
    for b, cs in served.items():
        stride = banks * len(cs)
        for j, c in enumerate(cs):
            start = b + banks * j
            assignment.append((c, start, len(range(start, num_units, stride)), stride))
    assert sum(a[2] for a in assignment) == num_units
    return assignment


def _cb(index, pages, page_size, data_format, core_ranges):
    return ttnn.CBDescriptor(
        total_size=pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=data_format, page_size=page_size)],
    )


def create_program_descriptor(
    x, out, *, x_shape, geometry, axes, out_idx=None, count_include_pad=True, divisor_override=None
):
    """One program for the call. `out_idx` is the int32 index output (return_indices), else None. count_include_pad /
    divisor_override: avg's divisor rule (ignored by max)."""
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    num_grid_cores = grid.x * grid.y

    variant = variant_of(x.dtype, axes["return_indices"], axes["mode"])
    assert variant.with_indices == (out_idx is not None)
    if PACKED_INDEX and packed_index_applies(variant, x_shape, geometry):
        variant = dataclasses.replace(variant, packed_index=True)
    adaptive = axes["mode"] in ("adaptive_avg", "adaptive_max")
    plan, (H, W, OH, OW, out_ht, out_wt) = solve_blocks(x_shape, geometry, num_grid_cores, variant)
    # The pooled H and W are the last two dims, as the gather passes see them (a ragged adaptive axis: k = its largest
    # bin, s = 1, read from its re-strided copy); a 3-D pool's depth is plan.depth.
    geom_h, geom_w = plan.geom_h, plan.geom_w
    (kH, kW), (sH, sW), (pT, pL), (dH, dW) = (
        (geom_h.k, geom_w.k),
        (geom_h.s, geom_w.s),
        (geom_h.p, geom_w.p),
        (geom_h.d, geom_w.d),
    )
    # 2-D: the identity depth fold (one tap, which compiles it out).
    depth = plan.depth if plan.depth is not None else DepthFold(1, 1, 1, 1, 0, 1)

    # Regime global_window (Refinement 8): units are planes. The separable plan above still sets the shared CT args (the
    # kernels compile the separable path's constants; global_window runs none of it, and allocates none of its CBs).
    gw_applies = global_window_axes(x_shape, geometry, variant)
    num_units = math.prod(x_shape[:-2]) if gw_applies else plan.num_units

    # ---- work assignment: [(core, unit_start, count, unit_stride)]; a core owns units unit_start + i unit_stride ----
    if gw_applies and GW_BANK_AFFINE and out.memory_config().buffer_type == ttnn.BufferType.DRAM:
        assignment = bank_affine_assignment(device, grid, num_units)
        all_cores = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
        )  # every core runs (a core may own no unit)
    else:
        # Interleaved (INTERLEAVE_UNITS): core k of the row-wise core order owns units k, k + N, ... (N = num_cores);
        # the first per_core_2 * N + (cores of group 1) units give group 1 its extra unit, exactly split_work_to_cores'
        # counts. Contiguous: core k owns the next per_core units.
        num_cores, all_cores, core_group_1, core_group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(
            grid, num_units, row_wise=True
        )
        assignment = []
        owned = 0
        for group, per_core in ((core_group_1, per_core_1), (core_group_2, per_core_2)):
            if per_core == 0:
                continue
            for core in ttnn.corerange_to_cores(group, None, True):
                unit_start = len(assignment) if INTERLEAVE_UNITS else owned
                assignment.append((core, unit_start, per_core, num_cores if INTERLEAVE_UNITS else 1))
                owned += per_core
        assert owned == num_units and len(assignment) == num_cores, (owned, num_units, len(assignment), num_cores)
    for _, unit_start, count, unit_stride in assignment:
        assert count == 0 or unit_start + (count - 1) * unit_stride < num_units
    gw = (
        global_window_plan(x_shape, geometry, num_grid_cores, variant, max(a[2] for a in assignment))
        if gw_applies
        else None
    )

    # ---- circular buffers (formats: Variant) ----
    in_page_bytes = x.buffer_page_size()
    assert in_page_bytes == _tile_bytes(variant.in_format), (in_page_bytes, x.dtype)
    in_fmt, cols_fmt, wpool_fmt, out_fmt = (
        variant.in_format,
        variant.cols_format,
        variant.wpool_format,
        variant.out_format,
    )
    tb_cols, tb_wpool, tb_idx = _tile_bytes(cols_fmt), _tile_bytes(wpool_fmt), _tile_bytes(ttnn.int32)
    out_page_bytes = out.buffer_page_size()
    assert out_page_bytes == _tile_bytes(out_fmt), (out_page_bytes, out.dtype)
    if gw is not None:  # global_window: its three CBs only (a plane slot tile is one of x's pages)
        cbs = [
            _cb(CB_GW_PLANE_SLOTS, gw.cb_pages["cb_gw_plane_slots"], in_page_bytes, in_fmt, all_cores),
            _cb(CB_GW_VALUES, gw.cb_pages["cb_gw_values"], out_page_bytes, out_fmt, all_cores),
            _cb(CB_GW_OUT_STAGING, gw.cb_pages["cb_gw_out_staging"], out_page_bytes, out_fmt, all_cores),
        ]
        if "cb_gw_zero_body" in gw.cb_pages:
            cbs.append(_cb(CB_GW_ZERO_BODY, gw.cb_pages["cb_gw_zero_body"], out_page_bytes, out_fmt, all_cores))
    else:
        cbs = [
            _cb(CB_IN_TILES, plan.cb_pages["cb_in_tiles"], in_page_bytes, in_fmt, all_cores),
            _cb(CB_WPOOL_TILES, plan.cb_pages["cb_wpool_tiles"], tb_wpool, wpool_fmt, all_cores),
            _cb(CB_OUT_TILES, plan.cb_pages["cb_out_tiles"], out_page_bytes, out_fmt, all_cores),
        ]
    if gw is None and plan.identity_rows_once:  # their own bytes: the identity tile-rows stay in place across blocks
        cbs += [
            _cb(CB_COLS_RM, plan.cb_pages["cb_cols_rm"], tb_cols, cols_fmt, all_cores),
            _cb(CB_WPOOL_RM, plan.cb_pages["cb_wpool_rm"], tb_wpool, wpool_fmt, all_cores),
        ]
    elif gw is None:
        # Alias group A: cb_cols_rm (P1 -> P2) and cb_wpool_rm (P2b -> P3) have disjoint lifetimes and share bytes.
        cbs.append(
            ttnn.CBDescriptor(
                total_size=plan.cb_bytes["alias_group_a"],
                core_ranges=all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_COLS_RM, data_format=cols_fmt, page_size=tb_cols),
                    ttnn.CBFormatDescriptor(buffer_index=CB_WPOOL_RM, data_format=wpool_fmt, page_size=tb_wpool),
                ],
            )
        )
    if variant.with_indices:  # (never global_window: it takes no indices)
        cbs.append(_cb(CB_OUT_IDX_TILES, plan.cb_pages["cb_out_idx_tiles"], tb_idx, ttnn.int32, all_cores))
    if variant.idx_tiles:
        cbs += [
            _cb(CB_WPOOL_IDX_TILES, plan.cb_pages["cb_wpool_idx_tiles"], tb_idx, ttnn.int32, all_cores),
            _cb(CB_WPOOL_IDX_RM, plan.cb_pages["cb_wpool_idx_rm"], tb_idx, ttnn.int32, all_cores),
        ]
    # Ragged adaptive axes (Refinement 7): the re-strided copies (live together with their sources during the
    # writer's copy, so their own allocations).
    if geom_w.ragged:  # (never global_window: its axes are o = 1, never ragged)
        cbs.append(_cb(CB_COLS_RS, plan.cb_pages["cb_cols_rs"], tb_cols, cols_fmt, all_cores))
    if geom_h.ragged:
        cbs.append(_cb(CB_WPOOL_RS, plan.cb_pages["cb_wpool_rs"], tb_wpool, wpool_fmt, all_cores))
        if variant.with_indices:
            cbs.append(_cb(CB_WPOOL_IDX_RS, plan.cb_pages["cb_wpool_idx_rs"], tb_idx, ttnn.int32, all_cores))

    # Output tile order (Refinement 9, ROTATE_OUT_TILES): the DRAM banks the output pages interleave over.
    dram_grid = device.dram_grid_size()
    out_in_dram = out.memory_config().buffer_type == ttnn.BufferType.DRAM
    out_rot_banks = dram_grid.x * dram_grid.y if (ROTATE_OUT_TILES and out_in_dram and gw is None) else 0

    # ---- compile-time args shared by all three kernels (aten_pool_common.hpp reads them by index) ----
    shared_ct_args = [
        CB_IN_TILES,  # 0
        CB_COLS_RM,  # 1
        CB_WPOOL_TILES,  # 2
        CB_WPOOL_RM,  # 3
        CB_OUT_TILES,  # 4
        H,  # 5
        W,  # 6
        OH,  # 7
        OW,  # 8
        kH,  # 9
        kW,  # 10
        sH,  # 11
        sW,  # 12
        pT,  # 13
        pL,  # 14
        dH,  # 15
        dW,  # 16
        plan.planes,  # 17 output planes (2-D: N*C; 3-D: N*C*OD)
        plan.sections,  # 18 block_planes: plane sections per block (2-D: BLOCK_PLANES; 3-D: kD)
        plan.block_out_h_tiles,  # 19
        plan.block_out_w_tiles,  # 20
        plan.h.block_in_tiles,  # 21 block_in_h_tiles
        plan.w.block_in_tiles,  # 22 block_in_w_tiles
        plan.h.pre_tile_rows,  # 23
        plan.h.post_tile_rows,  # 24
        plan.w.pre_tile_rows,  # 25
        plan.w.post_tile_rows,  # 26
        plan.alias_pages,  # 27 cb_cols_rm's fifo in its pages (alias group A, or its own bytes)
        in_page_bytes,  # 28 input page bytes
        out_page_bytes,  # 29 output page bytes
        plan.in_rows_per_batch,  # 30 input tile rows per read batch (= compute step when < block_in_h_tiles)
        plan.in_rows_in_flight,  # 31 cb_in_tiles depth in input tile rows
        # Edges (Refinement 1). Each is 0 on a tile-aligned plane with inside windows, where the kernels compile the
        # Phase 0 code path unchanged.
        W % TILE,  # 32 in_w_valid_rows: P1 selects -inf into rows >= W%32 of the last input tile column (transposed)
        H % TILE,  # 33 in_h_valid_rows: P2b selects -inf into rows >= H%32 of the last input tile row (transposed)
        int(axis_reads_identity(geom_w)),  # 34 fill_identity_w (a ragged axis: its post tile-row, the re-stride's)
        int(axis_reads_identity(geom_h)),  # 35 fill_identity_h
        OH % TILE,  # 36 out_valid_rows: P3 selects 0 into rows >= OH%32 of the last output tile row
        OW % TILE,  # 37 out_valid_cols: P3 selects 0 into columns >= OW%32 of the last output tile column
        # Variant (Refinement 2). All 0 for MAX_BF16, which compiles the Refinement 1 code path unchanged.
        int(variant.value_32bit),  # 38 value_32bit: float32 / int32 values in 32-bit DEST, Int32-labelled CBs
        int(variant.int_values),  # 39 int_values: signed-integer order
        int(variant.with_indices),  # 40 with_indices: carry int32 indices, write the index output
        CB_WPOOL_IDX_TILES,  # 41
        CB_WPOOL_IDX_RM,  # 42
        CB_OUT_IDX_TILES,  # 43
        plan.alias_pages_wpool,  # 44 cb_wpool_rm's fifo in its pages (alias group A, or its own bytes)
        tb_idx,  # 45 index page bytes
        # Trimmed reads (Refinement 3, lamp L7): x's last tile row / column holds <= 16 valid rows / columns, so only
        # its faces 0-1 / 0 and 2 are read. 0 on aligned planes (and with TRIM_PADDED_READS off).
        int(TRIM_PADDED_READS and 0 < H % TILE <= TILE // 2),  # 46 trim_last_row
        int(TRIM_PADDED_READS and 0 < W % TILE <= TILE // 2),  # 47 trim_last_col
        min(READ_BATCHES_ON_WIRE, IN_BATCHES_IN_FLIGHT),  # 48 read batches on the wire (transaction ids)
        # Depth fold (Refinement 4, nd = 3). 2-D passes the identity fold (depth_fold = 0 compiles it out).
        int(plan.depth is not None),  # 49 depth_fold
        depth.D,  # 50 D
        depth.OD,  # 51 OD
        depth.k,  # 52 kD
        depth.s,  # 53 sD
        depth.p,  # 54 pD
        depth.d,  # 55 dD
        # Average (Refinement 5, variants AVG_BF16 / AVG_F32). All 0 for max (one program per max geometry, whatever
        # avg's arguments). The kernels derive every reciprocal from these (compile-time recip_bits; aten_pool_common.hpp).
        int(variant.avg),  # 56 avg: sum fold, identity 0, x 1/divisor, bfloat16 rounded to nearest even
        # 57 count_include_pad: the divisor counts padding inside [-p, n + p). adaptive_avg divides by the bin's size:
        # the real elements of its (clipped) window.
        int(variant.avg and count_include_pad and not adaptive),
        # 58 divisor_override's reciprocal (float32 bits, never 0), or 0 for none: replaces every divisor.
        recip_bits(divisor_override) if (variant.avg and divisor_override is not None) else 0,
        # Avg chunking (Refinement 6): taps per SFPU pass, at most the 32-bit DEST's 4 tile slots; 0 for max.
        max(2, min(AVG_TAPS_PER_PASS, DEST_SLOTS_32BIT)) if variant.avg else 0,  # 59
        # 60 identity rows once (Refinement 6, IDENTITY_ROWS_ONCE): RM buffers un-aliased, identity tile-rows packed in a
        # core's first block only.
        int(plan.identity_rows_once),
        # Adaptive pools (Refinement 7). All 0 for max / avg. A ragged axis is gathered (k = its largest bin, pitch 1)
        # from the writer's re-strided copy of its RM buffer; a ragged depth folds each output depth's bin.
        int(geom_h.ragged),  # 61 ragged_h: P3 gathers cb_wpool_rs (+ cb_wpool_idx_rs)
        int(geom_w.ragged),  # 62 ragged_w: P2 gathers cb_cols_rs
        int(depth.ragged),  # 63 ragged_d: a block's sections are its output depth's bin
        int(adaptive),  # 64 adaptive: bins never reach outside x, so the START fix-up is the first tap's index already
        CB_COLS_RS,  # 65
        CB_WPOOL_RS,  # 66
        CB_WPOOL_IDX_RS,  # 67
        plan.w.restride_tile_rows,  # 68 tile-rows per section of cb_cols_rs (0 unless ragged_w)
        plan.h.restride_tile_rows,  # 69 tile-rows per section of cb_wpool_rs (0 unless ragged_h)
        # Global window (Refinement 8, regime global_window). All 0 elsewhere. A block is one packed tile of plane slots.
        int(gw is not None),  # 70 global_window
        gw.slot_rows if gw else 0,  # 71 face rows per plane slot
        gw.planes_per_tile if gw else 0,  # 72 plane slots per block (packed tile)
        CB_GW_PLANE_SLOTS,  # 73
        CB_GW_VALUES,  # 74
        CB_GW_OUT_STAGING,  # 75
        GW_IN_TILES_IN_FLIGHT,  # 76 cb_gw_plane_slots depth, in blocks
        min(GW_READ_TILES_ON_WIRE, GW_IN_TILES_IN_FLIGHT),  # 77 blocks on the wire (transaction ids)
        gw.out_slots if gw else 0,  # 78 zeroed output tiles the writer stages
        int(GW_ZERO_FIRST),  # 79 zero bodies first, first face rows as values arrive
        gw_reader_body_stride(out_page_bytes) if (gw and GW_ZERO_FIRST) else 0,  # 80 reader: bodies of i % it == 0
        CB_GW_ZERO_BODY,  # 81
        # Packed index (Refinement 9, PACKED_INDEX): MAX_BF16_IDX's flat index in the low half of the value words.
        int(variant.packed_index),  # 82 packed_index
        out_rot_banks,  # 83 the output's DRAM banks (ROTATE_OUT_TILES), else 0: P3 / writer tile order rotated per plane
    ]

    reader_ct_args = list(shared_ct_args)
    reader_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    # Always declared (chained after x's): global_window's reader may write output bodies (GW_READER_BODY_STRIDE).
    reader_ct_args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer_ct_args = list(shared_ct_args)
    writer_ct_args.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    # Always declared (chained after the values accessor); the index output's when present, else the values' again.
    writer_ct_args.extend(ttnn.TensorAccessorArgs(out_idx if out_idx is not None else out).get_compile_time_args())
    compute_ct_args = list(shared_ct_args)

    # ---- runtime args: each core owns `count` units: unit_start, unit_start + unit_stride, ... (the assignment) ----
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    x_addr, out_addr = x.buffer_address(), out.buffer_address()
    idx_addr = out_idx.buffer_address() if out_idx is not None else 0
    for core, unit_start, count, unit_stride in assignment:
        reader_rt[core.x][core.y] = [x_addr, unit_start, count, unit_stride, out_addr]
        writer_rt[core.x][core.y] = [out_addr, unit_start, count, idx_addr, unit_stride]
        compute_rt[core.x][core.y] = [unit_start, count, unit_stride]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_pool_reader.cpp"),
        defines=list(KERNEL_DEFINES),
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_pool_writer.cpp"),
        defines=list(KERNEL_DEFINES),
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    # MAX_BF16: 16-bit DEST (a max has no math; bfloat16 moves exactly through srcA). Every other variant: 32-bit
    # DEST, and every Int32-labelled CB tagged unpack-to-dest (the op has no compute_kernel_config: the variant fixes
    # it). The tag only arms UnpackToDestEn: an Int32 CB unpacks to DEST whatever its tag, a bfloat16 one through srcA.
    compute_config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=variant.dest_32bit, math_approx_mode=False)
    if variant.dest_32bit:
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CB_SLOTS
        cb_formats = {CB_IN_TILES: in_fmt, CB_COLS_RM: cols_fmt, CB_WPOOL_TILES: wpool_fmt, CB_WPOOL_RM: wpool_fmt}
        if gw is not None:  # the copy's source (AVG_F32: Int32-labelled float32 bits, straight to DEST)
            cb_formats = {CB_GW_PLANE_SLOTS: in_fmt}
        if variant.idx_tiles:
            cb_formats.update({CB_WPOOL_IDX_TILES: ttnn.int32, CB_WPOOL_IDX_RM: ttnn.int32})
        if geom_w.ragged:  # the gathers' sources (Refinement 7)
            cb_formats[CB_COLS_RS] = cols_fmt
        if geom_h.ragged:
            cb_formats[CB_WPOOL_RS] = wpool_fmt
            if variant.with_indices:
                cb_formats[CB_WPOOL_IDX_RS] = ttnn.int32
        for cb, fmt in cb_formats.items():
            if fmt == ttnn.int32:
                modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_config.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_pool_compute.cpp"),
        defines=list(KERNEL_DEFINES),
        core_ranges=all_cores,
        compile_time_args=compute_ct_args,
        runtime_args=compute_rt,
        config=compute_config,
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
