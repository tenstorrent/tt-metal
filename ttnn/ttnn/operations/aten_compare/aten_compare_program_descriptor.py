# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program descriptor for aten_compare — the `tile_stream` and `row1_gather` regimes (op_design.md, Blocking Model).

Regime selection (host, compile time): `row1_gather` when the output has one row (out_H == 1, so every output tile has
one valid row), `tile_stream` otherwise. Both run the same three kernels, CB names and compare element; row1_gather
only changes the reader's load (gather_row0_block) and the writer's store (scatter_row0_block), see below.

Work split (S1): contiguous runs of the output-tile walk over the full compute grid
(`split_work_to_cores(..., row_wise=True)`); each core streams its run in blocks of `block_tiles` output tiles:

    reader  (NCRISC, NoC0): load_operand_block — stream operands (none / batch kinds): block_extent pages per block,
                            bottom-edge tiles read only their valid rows; READ_AHEAD_BLOCKS blocks in flight, each
                            retired by a per-transaction-id barrier
                            expand_bcast_block — resident operands (row / col / scalar kinds): one expanded page per run
                            of output tiles sharing the operand's page, only the valid source bytes read
    compute (TRISC)       : compare_block      — one eltwise_chain call per block segment (CompareBits element); a
                            resident page is pinned across its run and popped when it ends; a padded output's edge
                            tiles are packed with the packer's edge mask, so their padding leaves as zeros (Perf 2)
    writer  (BRISC, NoC1) : store_block        — block_extent output tiles, one write flush per block

Holders (HOLDER_* tables, single source): bfloat16 bits as UInt16 pages through a 16-bit DEST; float32 / int32 in their
own 32-bit page formats, UnpackToDestFp32, 32-bit DEST. Each operand CB takes its own holder's format (Refinement 4:
a mixed pair — operand_kinds — runs a 32-bit DEST, its bf16 operand still UInt16; each operand's load kind converts it
into the comparison domain in the compare element; the logical ops read each operand's truth in its own holder). A Python number b has no CB and no reader work (EXPAND_ABSENT):
its converted bits and class are two per-core compute runtime words, so every number shares one compiled program.

The walk (kernels/aten_compare_walk.hpp) is a 5-level odometer over the output tiles — three leading dims, then the
matrix's tile axes in the walk order (row-major, or ht-fastest when only row-kind operands are broadcast so a row page
stays resident down a tile column). Each tensor maps it to page ids by strides (0 along broadcast dims); the kernels
step page ids by per-level deltas (common runtime args), so the descriptor's structure — and the compiled kernels —
depend on the shapes only through the compile-time variant (expansion modes, walk order, block_tiles).

row1_gather (out_H == 1): the core's run is consumed in working tiles (aten_compare_walk.hpp, walk_working_tile) of up
to `gather_tiles` output tiles:
    reader  : gather_row0_block   — row 0 of each stream operand tile (2 face-row pieces) into row j of one working
                                    page; a resident operand (a (.., 1, 1) one, expanded as a scalar) keeps one page
                                    per run; the working tile ends where its run can end (an output row's end)
    compute : compare_block       — one chain call per working tile (the same element)
    writer  : scatter_row0_block  — each result row -> row 0 of a staging page (2 local copies), the staging pages
                                    pre-zeroed once (rows 1-31 stay zero); store_block writes whole staging pages,
                                    STAGING_BATCH per read barrier, each batch on its own write transaction id so a
                                    batch's pages are refilled only once their earlier writes have left L1

Knobs (single source of truth; every CB page count, loop trip count and the grid derive from them):
    BLOCK_TILES_MAX     -> block_tiles = min(BLOCK_TILES_MAX, ceil(tiles_per_core_g1 / MIN_BLOCKS_PER_CORE))  (CT arg of
                           all three kernels); BLOCK_TILES_MAX / CB_DEPTH / READ_AHEAD_BLOCKS govern row1_gather,
                           STREAM_BLOCK_TILES_MAX / STREAM_CB_DEPTH / STREAM_READ_AHEAD_BLOCKS every tile_stream program
                           (stream-only and resident-operand alike, Perf 2)
    MIN_BLOCKS_PER_CORE -> blocks a core's run is cut into at least (when it has that many tiles): read -> compute -> write
                           pipeline inside a short run
    CB_DEPTH            -> every stream CB holds block_tiles * CB_DEPTH pages (reader CT arg: its ring size)
    READ_AHEAD_BLOCKS   -> blocks of operand reads in flight in the reader (NoC transaction ids), <= CB_DEPTH; a
                           resident CB holds READ_AHEAD_BLOCKS * block_tiles + 1 pages (every page in flight + the one
                           compute holds)
    LINEAR_SPLIT_CYCLIC -> walk_linear cells: core k takes tiles k, k + num_cores, ... (else one contiguous run)
    MIN_TILES_PER_CORE  -> core count cap = min(grid cores, ceil(num_output_tiles / min_tiles)), min_tiles =
                           MIN_TILES_PER_CORE, raised to MIN_TILES_PER_CORE_BCAST in a tile_stream program with a resident
                           (row / col / scalar) operand
    BCAST_IN_COMPUTE    -> a resident operand is broadcast by the compute's load (else expanded by the reader in L1)
    RESIDENT_NOC1_READ_SHARE -> tile_stream, walked resident programs: share of resident source pieces read on NoC1
                           (DM_DYNAMIC_NOC when non-zero)
    INVARIANT_NOC1_READ_SHARE -> tile_stream, invariant-resident programs: share of the CORES that read the invariant
                           page's source piece on NoC1 (a per-core phase), so the one hot piece is not queued by every
                           core at one DRAM channel endpoint on one NoC
    GATHER_TILES_MAX    -> row1_gather: gather_tiles = min(GATHER_TILES_MAX, the holder's alignment cap) output tiles
                           per working tile (one block = one working tile, so stream CBs hold CB_DEPTH working pages)
    STAGING_TILES       -> row1_gather: writer staging ring pages; STAGING_BATCH pages per write batch (trid group)
    GATHER_NOC0_WRITE_SHARE -> row1_gather: share of output pages written on NoC0 (DM_DYNAMIC_NOC when non-zero)
    GATHER_NOC1_READ_SHARE  -> row1_gather: share of row-0 pieces read on NoC1 (DM_DYNAMIC_NOC when non-zero)
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- Blocking-model knobs (op_design.md, Parameters) ----
# Measured (Blackhole p150b, device kernel ns; see the commit log): with READ_AHEAD_BLOCKS blocks of reads in flight,
# small blocks pipeline read -> compute -> write inside a core's short run, while the reader keeps the DRAM queue full.
# 384 tiles (3-4 per core): BT8/D2/RA1 9.6-9.75 us -> BT2/D4/RA3 9.0-9.2 us; 4096 tiles (~37 per core): 65.0 -> 63.3
# us (~400 GB/s, DRAM-bound). BT1/D5/RA4 is within noise on both and up to 5% faster on 128-256 tiles.
# These three govern row1_gather programs (Perf 2 moved the resident-operand tile_stream programs to the STREAM_* point).
BLOCK_TILES_MAX = 2  # output tiles per block (per pipeline pass)
CB_DEPTH = 4  # blocks resident per streaming CB
READ_AHEAD_BLOCKS = 3  # blocks of operand reads the reader keeps in flight (NoC transaction ids); <= CB_DEPTH
# ... and these every tile_stream program: the stream-only ones (every tensor operand streams: none / batch kinds, a
# number b) and, since Perf 2, those with a resident (row / col / scalar) operand.
# Refinement 6 (Blackhole p150b, 110 cores, cyclic split, guard set twice each, against BT2 / D4 / RA3): the 384-tile
# float32 cell 12.5 -> 11.9 us, the 384-tile bf16 number cell 4.74 -> 4.52 us, 256 tiles bf16 5.41-5.53 -> 5.09-5.37
# us, the 4096-tile mixed cells 2-4 % faster: one-tile blocks shorten the compute + write tail behind a core's last
# read. On the resident-operand cells the same point was mixed in R6 (col 256 tiles -9 %, scalar 384 tiles +4.5 %);
# Perf 2 (Blackhole p150b, medians of 3) moved the scalar cell to the invariant-resident stream path (below), after
# which this point is flat or faster on every resident program: (1,16,128,128) col 4621 -> 4160, row 4653 -> 4383 ns,
# f32 col 384 tiles -7.5 %, row / col / outer 1024-4096 tiles flat.
STREAM_BLOCK_TILES_MAX = 1
STREAM_CB_DEPTH = 5
STREAM_READ_AHEAD_BLOCKS = 4
MIN_TILES_PER_CORE = 1  # core-count cap: at least this many output tiles per core
# ... in a tile_stream program with a resident (broadcast) operand, whose page every core of its run re-reads, so each
# extra core adds a read of the same DRAM page (Refinement 5; Blackhole p150b, int32 causal mask (1,1,1,1024) <=
# (1,1,128,1), 128 tiles): with the broadcast in the compute's load, 2 tiles on 64 cores beats 1-2 tiles on 110
# (5.14 -> 4.16 us at BT2; 4.62 -> 3.76 us at BT1): fewer cores share each of the 4 col tiles' DRAM banks, and the
# run pipelines. 3 tiles per core 3.97 us, 4 tiles 4.95 us (compute, ~0.5 us per tile, then binds). A stream-only
# cell has no shared page and keeps its cores: (1,1,32,1024) bf16 measured 2.30 us on 32 cores, 2.90 us on 16.
MIN_TILES_PER_CORE_BCAST = 2
# A core's run is cut into at least this many blocks when it has the tiles: with one block, read -> compute -> write
# serialize (the causal mask at 2 tiles per core: BT2 4.16 us -> BT1 3.71-3.76 us).
MIN_BLOCKS_PER_CORE = 2
# Where a resident (row / col / scalar) operand page is broadcast (Refinement 5). True: the reader reads only the valid
# source bytes and the compute broadcasts them while loading the page into DEST (the library's UnaryBcast element);
# False: the reader expands the page in L1 (RISC-V stores + local NoC copies) and the compute copies it. Measured
# (Blackhole p150b, int32 causal mask, 128 tiles, 110 cores): the L1 expansion is ~2.4 us of the reader's critical path
# (col RISC-V fill ~1.6 us, row copy rounds ~0.7 us). Applied per operand where the broadcast load is bit-exact
# (bcast_site_compute); elsewhere the L1 expansion stays.
BCAST_IN_COMPUTE = True

# row1_gather knobs (op_design.md, Parameters). A working tile stacks the row 0s of gather_tiles output tiles; the cap
# is the NoC alignment: a gathered DRAM piece (one face row, 16 x elem bytes) must land at its source offset mod
# DRAM_READ_ALIGNMENT, so 4-byte holders fill every working-tile row (32) and 2-byte holders every second row (16).
GATHER_TILES_MAX = 32  # output tiles per working tile (clamped to the holder's cap)
STAGING_TILES = 16  # writer staging ring: pre-zeroed whole output pages whose row 0 is refilled per output tile
STAGING_BATCH = 8  # staging pages per write batch: one read barrier and one write transaction id per batch
DRAM_READ_ALIGNMENT = 64  # Blackhole DRAM reads: l1 % 64 == dram % 64 (Wormhole: 32; 64 is safe on both)
# Split writes (row1_gather): (num, den) — num of every den output pages are written on NoC0 instead of the writer's
# NoC1 (both data-movement kernels then run DM_DYNAMIC_NOC). (0, 1) = every page on NoC1, dedicated NoCs. Measured
# (Blackhole p150b, 110 cores, 9.27 MiB of 2 KiB pages, write-only ablation): all on NoC1 ~35 us, all on NoC0 ~59 us,
# 1/2 on NoC0 ~34 us, 1/3 on NoC0 ~26 us — a full-grid write stream is NoC-route bound and the two routes add up.
GATHER_NOC0_WRITE_SHARE = (1, 3)
# Split reads (row1_gather): (num, den) — num of every den row-0 pieces are read on NoC1 instead of the reader's NoC0.
# A full grid of 64-B DRAM reads is bound by each DRAM channel's NoC endpoint request rate, and NoC0 / NoC1 reach a
# channel through different endpoints. Measured (reader-only ablation, top-k warper): all on NoC0 ~22 us, 1/2 ~15 us.
GATHER_NOC1_READ_SHARE = (1, 2)
# Split reads (tile_stream, Refinement 5): (num, den) of a resident (row / col / scalar) operand's source pieces read on
# NoC1. Every core of a broadcast run reads the same few pages (the causal mask's 4 col tiles: ~27 cores per DRAM bank
# at 110 cores), so those reads queue at one DRAM channel's NoC endpoint; NoC0 / NoC1 reach it through different
# endpoints. (0, 1): every piece on the reader's NoC0, dedicated NoCs.
# Measured (causal mask): on 110 cores 4.62 -> 4.04 us (int32) and 4.25 -> 3.45 us (bf16); on 64 cores (the default
# split) within noise (3.74 vs 3.85, 3.68 vs 3.56 us): the col banks there serve 16 cores, and DM_DYNAMIC_NOC delays the
# data-movement kernels' start by ~0.1-0.2 us. Parked (live knob).
RESIDENT_NOC1_READ_SHARE = (0, 1)
# Invariant-resident programs (Perf 2): every core reads the same source piece of the one invariant page (a (1,) or
# (1, 1, 1, 1) operand), all at kernel start, so ~110 reads of one 64-B piece queue at one DRAM channel's NoC endpoint.
# (num, den): num of every den cores (by a per-core phase) read it on NoC1. Measured (Blackhole p150b, (1,) le
# (1,128,3072) bf16, medians of 3): the invariant stream path 5190 -> 4369 ns with (1, 2); (1, 1) (every core on NoC1)
# 4933 ns. On walked resident programs the same per-core alternation regresses (partial col +7.7 %, causal mask
# +4.1 %), so they keep RESIDENT_NOC1_READ_SHARE.
INVARIANT_NOC1_READ_SHARE = (1, 2)
# tile_stream writer: blocks written per writes-flushed wait + pop (write batching, the writer twin of the reader's
# read-ahead; capped at CB_DEPTH). 1: flush every block. Refinement 6 (Blackhole p150b, bf16 gt, R6 defaults otherwise):
# 1 / 2 / 4 measured within noise on 192-4096 tiles (see changelog) — the writer is never the binding stage there: per
# core, the output CB holds the whole short run, and on long runs the compute (~0.6 us per tile) paces the writer.
WRITE_FLUSH_BLOCKS = 1

# Split reads / writes (stream-only tile_stream programs, Refinement 6): (num, den) of the stream pages read on NoC1 and
# of the output pages written on NoC0 (both data-movement kernels then run DM_DYNAMIC_NOC), applied to *burst* programs
# only — every core's run fits the reader's in-flight window (tiles_per_core <= read_ahead * block_tiles), so the
# grid's reads go out as one burst, and the run has at least STREAM_SPLIT_MIN_TILES_PER_CORE tiles. Measured (Blackhole
# p150b, 110 cores, bf16 gt, cyclic split, BT1 / D5 / RA4; no split -> reads 1/2 -> reads 1/2 + writes 1/3):
#   384 tiles 7.73 -> 6.01 -> 5.93 us; 256 tiles 5.09 -> 4.75 -> 4.66 us; 192 tiles 4.13 -> 4.00 -> 3.83 us
# A burst of 2 KiB reads queues at each DRAM channel's NoC endpoint and the two NoCs reach a channel through different
# endpoints (Refinement 3's finding on the row-0 reads). Outside the gate the split costs: in a steady stream NoC1 also
# carries the writes (2048 tiles 31.2 -> 33.9 us, 4096 tiles 61.6 -> 64.2 us; 768 / 1152 tiles within noise), and on
# 1-tile runs DM_DYNAMIC_NOC's later kernel start shows (32 tiles 2.38 -> 2.49 us).
STREAM_NOC1_READ_SHARE = (1, 2)
STREAM_NOC0_WRITE_SHARE = (1, 3)
STREAM_SPLIT_MIN_TILES_PER_CORE = 2

# walk_linear cells (none / none operands, tile-aligned: every page id is the walk index): core k of num_cores takes
# output tiles k, k + num_cores, k + 2 num_cores, ... instead of one contiguous run (Refinement 6). Interleaved pages
# sit on bank (page % 8), so a contiguous run of a few tiles reads a few adjacent banks — at 384 tiles on 110 cores the
# 4-tile runs start on bank 0 or 4 only, and the cores reading banks 0-3 finished their reads ~3 us after the cores
# reading banks 4-7 (per-core profile). A cyclic split puts every core on a spread of banks and, at each step, the
# grid's requests on consecutive pages (every bank). Same per-core tile counts, same transfers.
LINEAR_SPLIT_CYCLIC = True

# Perf-ablation hooks (off by default; set only by the perf harness, never in production): per-kernel defines that gate
# a stage's payload while keeping its synchronization — reader / writer: ATEN_COMPARE_ABLATE_DM (no NoC transfers);
# compute: ATEN_COMPARE_ABLATE_SFPU (no CompareBits) or CKL_ELTWISE_CHAIN_SKIP_COMPUTE=1 (no compute payload at all).
PERF_ABLATION_DEFINES = {"reader": [], "writer": [], "compute": []}
# Per-stage profiler zones (MaybeDeviceZoneScope, ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp): permanent in the
# kernels, compiled in only for a breakdown run (environment PERF_STAGE_ZONES=1 under scripts/run_safe_pytest.sh
# --profile). Off, a profiled run measures the op without the markers' cost (0.3-0.7 us on the short cells).
STAGE_ZONE_DEFINES = [("PERF_STAGE_ZONES", "1")] if os.environ.get("PERF_STAGE_ZONES") == "1" else []

# ---- CB indices (semantic names; the numbers are only slots) ----
CB_A_TILES = 0  # a's tiles, reader -> compute
CB_B_TILES = 1  # b's tiles, reader -> compute
CB_OUT_TILES = 2  # result tiles (BFLOAT16 1.0 / 0.0), compute -> writer
CB_OUT_STAGING = 4  # row1_gather: writer-private ring of pre-zeroed output pages (the output's padding stays zero)
# (slot 3 held cb_zero_fill, the writer's zero source for padding copies, until Perf 2 moved the zeroing into the
# compute's packer: an edge mask while the edge tile is packed)

# ---- reader expansion modes (compile-time, per operand; must match aten_compare_reader.cpp) ----
EXPAND_NONE = 0  # stream operand: one page per output tile (none / batch kinds)
EXPAND_ROWS = 1  # row 0 replicated down (row kind)
EXPAND_COLS = 2  # col 0 replicated across (col kind)
EXPAND_BOTH = 3  # element (0,0) replicated (scalar kind)
EXPAND_ABSENT = 4  # no tensor operand (b is a Python number): no reads, no CB

TILE = 32
WALK_DIMS = 5  # three leading dims + the matrix's two tile axes (kernels/aten_compare_walk.hpp)
LEAD_DIMS = WALK_DIMS - 2  # rank <= 5

# ---- compute variant codes (compile-time; must match aten_compare_compute.cpp) ----
OP_CODE = {"eq": 0, "ne": 1, "lt": 2, "le": 3, "gt": 4, "ge": 5, "logical_and": 6, "logical_or": 7, "logical_xor": 8}
LOGICAL_OPS = ("logical_and", "logical_or", "logical_xor")
# Comparison domain (the compute's `holder` CT arg): 0 — bfloat16 bits held as UInt16, 16-bit keys in a 16-bit DEST
# (every operand bf16); 1 — 32-bit float keys (float32, and every mixed pair: bf16 widened, int32 rounded); 2 — int32.
HOLDER_CODE = {ttnn.bfloat16: 0, ttnn.float32: 1, ttnn.int32: 2}
DOMAIN_FLOAT32 = HOLDER_CODE[ttnn.float32]

# Operand load kinds (per operand compute CT args; must match aten_compare_compute.cpp KIND_*): how an operand's DEST
# datum becomes its key in the comparison domain. The holder's own kind for promotion "none" (= HOLDER_CODE) and for
# the logical ops (each truth in its own holder); the conversions of promotion "mixed" otherwise.
KIND_BF16_SM16 = 0  # bf16 bits in a 16-bit DEST
KIND_FLOAT32 = 1
KIND_INT32 = 2
KIND_BF16_WIDE = 3  # bf16 bits in a 32-bit DEST (low half of the word): widened exactly to float32 (bits << 16)
KIND_INT32_TO_FLOAT32 = 4  # rounded to nearest even
KIND_INT32_TO_BF16 = 5  # rounded to float32, then to bfloat16 (two nearest-even roundings)

# The CB page format of each operand holder: bf16 bits travel as 16-bit integers (UInt16) so no float-format
# unpack can flush a subnormal or canonicalize -0.0; the SFPU reads them as integers. float32 / int32 travel in their
# own 32-bit formats, unpacked straight to DEST (UnpackToDestFp32: never through the 19-bit source registers).
HOLDER_CB_FORMAT = {ttnn.bfloat16: ttnn.uint16, ttnn.float32: ttnn.float32, ttnn.int32: ttnn.int32}

# DEST width per holder. A UInt16 tile must go through a 16-bit DEST: with fp32_dest_acc_en the UInt16 datacopy does
# not leave one datum per 32-bit DEST word (probed: an U16 SFPU load then sees only rows 0-7 of face 0), while in a
# 16-bit DEST the U16 load reads the raw datum (the stock binary_ng UInt16 compares run this way too). The 32-bit
# holders need a 32-bit DEST (a 16-bit one cannot hold their patterns); their operand CBs are UnpackToDestFp32.
HOLDER_FP32_DEST = {ttnn.bfloat16: False, ttnn.float32: True, ttnn.int32: True}
# A mixed program with a bf16 operand runs a 32-bit DEST (its other operand needs one): its UInt16 tile then lands one
# datum per 32-bit word, in the word's low half (probed, probes/probe_004.py) — KIND_BF16_WIDE reads it there. A Float16_b
# label instead would flush subnormals, turn -0.0 into +0.0 and NaN 0x7f81 into inf (same probe), so bf16 stays UInt16.

NUM_CB_SLOTS = 64  # length of the per-CB unpack_to_dest_mode vector (NUM_CIRCULAR_BUFFERS)


# Bytes per element of each operand holder's CB page (the reader's piece / expansion byte math is written against it).
HOLDER_ELEM_BYTES = {ttnn.bfloat16: 2, ttnn.float32: 4, ttnn.int32: 4}

# The compute load's broadcast of a resident operand (ckl::BroadcastDim codes; must match aten_compare_compute.cpp).
BCAST_DIM = {EXPAND_ROWS: 2, EXPAND_COLS: 1, EXPAND_BOTH: 3}  # Row, Col, Scalar; 0 = no broadcast in the load


def bcast_site_compute(expand, holder, fp32_dest):
    """Whether a resident operand is broadcast by the compute's load (else the reader expands it in L1). The load's
    broadcast is bit-exact for a 32-bit page (unpack-to-DEST, then 16-bit-half moves) and for a UInt16 page in a 16-bit
    DEST (srcB); a UInt16 page in a 32-bit DEST (a mixed pair's bf16 operand) takes a broadcast path that places the
    datum in a different half of the DEST word than CopyTile does (KIND_BF16_WIDE reads the low half), so it keeps the
    L1 expansion."""
    if not BCAST_IN_COMPUTE or expand not in BCAST_DIM:
        return False
    return HOLDER_FP32_DEST[holder] or not fp32_dest


def _cb(index, dtype, page_size, num_pages, core_ranges):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def select_regime(out_shape):
    """The regime of a call (pinned, host side): row1_gather when the output has one row (out_H == 1)."""
    return "row1_gather" if _geometry(out_shape, out_shape)[1] == 1 else "tile_stream"


def gather_row_stride(elem_bytes):
    """Face-tile rows per working-tile row for an operand holder of `elem_bytes`: a gathered face-row piece
    (16 x elem_bytes) lands only at rows whose offset is a multiple of DRAM_READ_ALIGNMENT."""
    return max(1, DRAM_READ_ALIGNMENT // (16 * elem_bytes))


def _dm_config(processor, noc, dynamic_noc):
    """A data-movement kernel's RISC and default NoC: the stock reader / writer config (dedicated NoCs), or the same
    RISC and default NoC in DM_DYNAMIC_NOC mode when the kernels share both NoCs (split writes)."""
    if not dynamic_noc:
        is_reader = processor == ttnn.DataMovementProcessor.RISCV_1
        return ttnn.ReaderConfigDescriptor() if is_reader else ttnn.WriterConfigDescriptor()
    config = ttnn.DataMovementConfigDescriptor()
    config.processor = processor
    config.noc = noc
    config.noc_mode = ttnn.NOC_MODE.DM_DYNAMIC_NOC
    return config


def _work_split(device, num_output_tiles, min_tiles_per_core):
    """S1: contiguous runs of the output-tile walk over (up to) the full grid, row-wise core order."""
    grid = device.compute_with_storage_grid_size()
    grid_cores = grid.x * grid.y
    num_cores_target = min(grid_cores, -(-num_output_tiles // min_tiles_per_core))
    core_pool = ttnn.num_cores_to_corerangeset(num_cores_target, grid, True)
    return ttnn.split_work_to_cores(core_pool, num_output_tiles, True)


# ---------------------------------------------------------------------------
# The walk plan: extents, per-tensor strides / deltas, expansion modes (kernels/aten_compare_walk.hpp)
# ---------------------------------------------------------------------------


def _tiles(n):
    return -(-n // TILE)


def _prod(xs):
    p = 1
    for x in xs:
        p *= x
    return p


def _geometry(shape, out_shape):
    """(lead, H, W) of `shape` left-padded with ones to the output's rank: `lead` the LEAD_DIMS leading dims (ones
    first), (H, W) the last two — a rank-1 shape (W,) counts as (1, W)."""
    rank = len(out_shape)
    s = (1,) * (rank - len(shape)) + tuple(shape)
    h, w = (s[-2], s[-1]) if rank > 1 else (1, s[0])
    lead = s[:-2] if rank > 2 else ()
    assert len(lead) <= LEAD_DIMS, (shape, out_shape)
    return (1,) * (LEAD_DIMS - len(lead)) + tuple(lead), h, w


def _deltas(strides, ext):
    """Per-level page-id deltas of an odometer walk: stride[d] minus the wrap of every faster level, mod 2^32."""
    out = []
    for d in range(WALK_DIMS):
        delta = strides[d] - sum((ext[j] - 1) * strides[j] for j in range(d + 1, WALK_DIMS))
        out.append(delta & 0xFFFFFFFF)
    return out


class _WalkPlan:
    """How the output-tile walk maps to the pages of the output and of each tensor operand."""

    def __init__(self, a_shape, b_shape, out_shape):
        """b_shape None: b is a Python number (no tensor, EXPAND_ABSENT, strides 0)."""
        out_lead, self.out_h, self.out_w = _geometry(out_shape, out_shape)
        out_ht, out_wt = _tiles(self.out_h), _tiles(self.out_w)

        # Per operand: expansion mode and strides along (lead..., ht, wt).
        self.expand, axis_strides = [], []
        for shape in (a_shape, b_shape):
            if shape is None:
                self.expand.append(EXPAND_ABSENT)
                axis_strides.append([0] * WALK_DIMS)
                continue
            lead, h, w = _geometry(shape, out_shape)
            op_ht, op_wt = _tiles(h), _tiles(w)
            rows = h == 1 and self.out_h > 1  # one row replicated down
            cols = w == 1 and self.out_w > 1  # one column replicated across
            self.expand.append(
                EXPAND_BOTH if rows and cols else EXPAND_ROWS if rows else EXPAND_COLS if cols else EXPAND_NONE
            )
            lead_strides = [_prod(lead[i + 1 :]) * op_ht * op_wt if lead[i] > 1 else 0 for i in range(LEAD_DIMS)]
            axis_strides.append(lead_strides + [op_wt if op_ht > 1 else 0, 1 if op_wt > 1 else 0])
        # 0 along an extent-1 dim (its counter never moves), so a none-kind operand's strides equal the output's.
        out_axis_strides = [
            _prod(out_lead[i + 1 :]) * out_ht * out_wt if out_lead[i] > 1 else 0 for i in range(LEAD_DIMS)
        ]
        out_axis_strides += [out_wt if out_ht > 1 else 0, 1 if out_wt > 1 else 0]

        # An invariant operand: resident (row / col / scalar kind) with every page stride 0 — one page serves the
        # whole output (a (1,) or (1, 1, 1, 1) operand), so the walk order never moves it.
        self.invariant = [
            e in (EXPAND_ROWS, EXPAND_COLS, EXPAND_BOTH) and not any(st) for e, st in zip(self.expand, axis_strides)
        ]
        # Walk order: ht fastest when a walked (non-invariant) row page is broadcast and no col page is (the row page
        # is then resident down a tile column); row-major (wt fastest) otherwise, which keeps a col page resident along
        # a tile row.
        walked_rows = any(e == EXPAND_ROWS and not inv for e, inv in zip(self.expand, self.invariant))
        self.ht_fastest = walked_rows and EXPAND_COLS not in self.expand
        order = list(range(LEAD_DIMS)) + ([LEAD_DIMS + 1, LEAD_DIMS] if self.ht_fastest else [LEAD_DIMS, LEAD_DIMS + 1])
        axis_ext = list(out_lead) + [out_ht, out_wt]
        self.ext = [axis_ext[i] for i in order]
        self.ht_level = order.index(LEAD_DIMS)
        self.out_strides = [out_axis_strides[i] for i in order]
        self.op_strides = [[st[i] for i in order] for st in axis_strides]
        self.num_tiles = _prod(self.ext)

        self.out_deltas = _deltas(self.out_strides, self.ext)
        self.op_deltas = [_deltas(st, self.ext) for st in self.op_strides]
        # Valid rows of the last tile-row / cols of the last tile-col (32 when aligned).
        self.last_row_valid_rows = self.out_h - TILE * (out_ht - 1)
        self.last_col_valid_cols = self.out_w - TILE * (out_wt - 1)

    @property
    def has_padding(self):
        return self.last_row_valid_rows < TILE or self.last_col_valid_cols < TILE

    @property
    def linear(self):
        """Every stream tensor's page id is the walk index and every resident operand is invariant (tile-aligned,
        row-major walk): the kernels step a counter and read no walk args — measured: the walk's arg loads and per-tile
        stepping cost 0.1-0.9 us on short runs. An invariant operand keeps its one page (Perf 2: invariant-resident
        programs run as stream programs)."""
        if self.has_padding or self.ht_fastest:
            return False
        for e, inv, st in zip(self.expand, self.invariant, self.op_strides):
            if e == EXPAND_NONE and st != self.out_strides:
                return False
            if e in (EXPAND_ROWS, EXPAND_COLS, EXPAND_BOTH) and not inv:
                return False
        return True

    def position(self, walk_index):
        """The walk counters at `walk_index` (mixed radix, outermost first)."""
        ctr = [0] * WALK_DIMS
        for d in reversed(range(WALK_DIMS)):
            ctr[d] = walk_index % self.ext[d]
            walk_index //= self.ext[d]
        return ctr

    @staticmethod
    def page(ctr, strides):
        return sum(c * st for c, st in zip(ctr, strides))


def operand_kinds(holders, dtype, op):
    """(domain, kinds): the comparison domain code and each tensor operand's load kind, from the operands' holders
    (ttnn dtypes), the comparison dtype ("bfloat16" / "float32" / "int32", aten_compare.promote) and the op."""
    wide = any(HOLDER_FP32_DEST[h] for h in holders)
    if not wide:
        return HOLDER_CODE[ttnn.bfloat16], [KIND_BF16_SM16] * len(holders)
    if dtype == "int32":  # every tensor operand holds int32 (an int32 comparison never converts)
        return HOLDER_CODE[ttnn.int32], [KIND_INT32] * len(holders)
    own = {ttnn.bfloat16: KIND_BF16_WIDE, ttnn.float32: KIND_FLOAT32, ttnn.int32: KIND_INT32}
    if op in LOGICAL_OPS:  # each operand's truth in its own holder: no conversion
        return DOMAIN_FLOAT32, [own[h] for h in holders]
    int_kind = KIND_INT32_TO_FLOAT32 if dtype == "float32" else KIND_INT32_TO_BF16
    return DOMAIN_FLOAT32, [int_kind if h == ttnn.int32 else own[h] for h in holders]


def create_program_descriptor(a, b, output, *, op, dtype, number=None):
    """One program: reader / compute / writer on every participating core; only runtime args differ per core.

    b is a tensor, or None with `number` = (bits, number_class): a Python number converted on the host (aten_compare.py
    number_operand) — compute runtime args only, so every number shares one compiled program. dtype is the comparison
    dtype (aten_compare.promote): an operand whose holder differs from it is converted in the kernel (promotion "mixed").
    """
    device = a.device()
    b_is_number = b is None
    assert b_is_number == (number is not None), "pass b or number"
    a_holder = a.dtype
    b_holder = a.dtype if b_is_number else b.dtype  # a number has no holder: a's stands in (no CB, no reads)
    domain, kinds = operand_kinds([a_holder] + ([] if b_is_number else [b_holder]), dtype, op)
    a_kind, b_kind = kinds[0], kinds[-1]
    fp32_dest = domain != HOLDER_CODE[ttnn.bfloat16]
    plan = _WalkPlan(tuple(a.shape), None if b_is_number else tuple(b.shape), tuple(output.shape))
    num_output_tiles = output.buffer_num_pages()
    assert plan.num_tiles == num_output_tiles, (plan.num_tiles, num_output_tiles)

    a_expand, b_expand = plan.expand
    gather = select_regime(tuple(output.shape)) == "row1_gather"
    resident_kinds = (EXPAND_ROWS, EXPAND_COLS, EXPAND_BOTH)
    any_resident = a_expand in resident_kinds or b_expand in resident_kinds
    # walk_linear (tile_stream): stream pages are the walk index, every resident page is invariant (Perf 2: an
    # invariant-resident program — a (1,) / (1, 1, 1, 1) operand — runs as a stream program: cyclic split, burst split)
    linear = plan.linear and not gather
    invariant_resident = linear and any_resident
    # the program class's blocking knobs (block_tiles_max, cb_depth, read_ahead): every later size derives from them
    if gather:
        block_tiles_max, cb_depth, read_ahead = BLOCK_TILES_MAX, CB_DEPTH, READ_AHEAD_BLOCKS
    else:
        block_tiles_max, cb_depth, read_ahead = STREAM_BLOCK_TILES_MAX, STREAM_CB_DEPTH, STREAM_READ_AHEAD_BLOCKS
    min_tiles = max(MIN_TILES_PER_CORE, MIN_TILES_PER_CORE_BCAST) if any_resident and not gather else MIN_TILES_PER_CORE
    (num_cores, all_cores, core_group_1, core_group_2, tiles_per_core_g1, tiles_per_core_g2) = _work_split(
        device, num_output_tiles, min_tiles
    )
    if gather:
        # out_H == 1: a broadcast operand is (.., 1, 1) at its last two dims (a row / col kind needs out_H / out_W > 1
        # of its own), so its one valid element serves every output tile of its run — expanded as a scalar, since
        # every working-tile row is a different output tile's row 0.
        assert not plan.ht_fastest and EXPAND_ROWS not in plan.expand and EXPAND_BOTH not in plan.expand, plan.expand
        a_expand, b_expand = (EXPAND_BOTH if e == EXPAND_COLS else e for e in (a_expand, b_expand))
        # one block = one working tile (its row count is the block extent); the narrowest operand holder's alignment
        # caps the rows (both operands' working tiles must put output tile j's row 0 at the same working-tile row)
        row_stride = max(gather_row_stride(HOLDER_ELEM_BYTES[h]) for h in (a_holder, b_holder))
        gather_tiles = min(GATHER_TILES_MAX, TILE // row_stride)
        block_tiles = 1
        assert gather_tiles >= 1 and STAGING_TILES % STAGING_BATCH == 0, (gather_tiles, STAGING_TILES, STAGING_BATCH)
        assert STAGING_TILES // STAGING_BATCH <= 15, "one write transaction id per staging batch (ids 1..15)"
        noc0_share = GATHER_NOC0_WRITE_SHARE if GATHER_NOC0_WRITE_SHARE[0] else (0, 1)
        noc1_share = GATHER_NOC1_READ_SHARE if GATHER_NOC1_READ_SHARE[0] else (0, 1)
        # transaction ids per NoC: NoC0 — reader reads 1 .. RA + 1, writer writes 15 down; NoC1 — writer writes 1 up,
        # reader reads 15 down (a per-id counter counts both RISCs' requests on a NoC)
        assert read_ahead + 1 + STAGING_TILES // STAGING_BATCH <= 15, "transaction ids overlap"
        assert 0 <= noc0_share[0] <= noc0_share[1] and 0 <= noc1_share[0] <= noc1_share[1], (noc0_share, noc1_share)
    else:
        row_stride, gather_tiles = 1, 0
        block_tiles = min(block_tiles_max, -(-tiles_per_core_g1 // MIN_BLOCKS_PER_CORE))
        # a burst program (see STREAM_NOC1_READ_SHARE) splits its stream reads and writes over both NoCs: stream-only
        # and invariant-resident programs (on walked resident programs the split measured +5..+11 % on the partial col
        # and the row-kind mask combinators, Perf 2)
        in_window = STREAM_SPLIT_MIN_TILES_PER_CORE <= tiles_per_core_g1 <= read_ahead * block_tiles
        burst = in_window and (not any_resident or invariant_resident)
        noc0_share = STREAM_NOC0_WRITE_SHARE if burst else (0, 1)
        noc1_share = STREAM_NOC1_READ_SHARE if burst else (0, 1)
        noc0_share = noc0_share if noc0_share[0] else (0, 1)
        noc1_share = noc1_share if noc1_share[0] else (0, 1)
        # NoC0 read ids 1 .. read_ahead + 1 (expansion), NoC1 read ids 15 down: disjoint
        assert 0 <= noc1_share[0] <= noc1_share[1] and 2 * read_ahead + 1 <= 15, (noc1_share, read_ahead)
        assert 0 <= noc0_share[0] <= noc0_share[1], noc0_share
    stream_pages = block_tiles * cb_depth
    resident_pages = read_ahead * block_tiles + 1
    write_flush_blocks = min(WRITE_FLUSH_BLOCKS, cb_depth)  # a write batch fits the output ring
    a_pages = stream_pages if a_expand == EXPAND_NONE else resident_pages
    b_pages = stream_pages if b_expand == EXPAND_NONE else resident_pages
    # per operand: broadcast by the compute's load (BCAST_DIM code), or expanded by the reader in L1 (0)
    a_bcast = BCAST_DIM[a_expand] if bcast_site_compute(a_expand, a_holder, fp32_dest) else 0
    b_bcast = BCAST_DIM[b_expand] if bcast_site_compute(b_expand, b_holder, fp32_dest) else 0
    # resident source pieces' NoC chooser (tile_stream): invariant-resident programs alternate by CORE (a per-core
    # phase, INVARIANT_NOC1_READ_SHARE), walked resident programs by piece (RESIDENT_NOC1_READ_SHARE)
    res_share = INVARIANT_NOC1_READ_SHARE if invariant_resident else RESIDENT_NOC1_READ_SHARE
    res_share = res_share if (res_share[0] and any_resident and not gather) else (0, 1)
    # row1_gather: a working tile ends at an output row's end when a resident operand's run may end there
    gather_breaks = int(gather and (a_expand in resident_kinds or b_expand in resident_kinds))

    out_page_size = output.buffer_page_size()

    cbs = [_cb(CB_A_TILES, HOLDER_CB_FORMAT[a_holder], a.buffer_page_size(), a_pages, all_cores)]
    if not b_is_number:
        cbs.append(_cb(CB_B_TILES, HOLDER_CB_FORMAT[b_holder], b.buffer_page_size(), b_pages, all_cores))
    cbs.append(_cb(CB_OUT_TILES, ttnn.bfloat16, out_page_size, stream_pages, all_cores))
    if gather:
        cbs.append(_cb(CB_OUT_STAGING, ttnn.bfloat16, out_page_size, STAGING_TILES, all_cores))

    # ---- per-core runtime args: the core's first walk position (and page ids there) + its tile count ----
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    b_addr = 0 if b_is_number else b.buffer_address()
    number_bits, number_class = number if b_is_number else (0, 0)
    # walk_linear: the core's tiles are a contiguous run (stride 1), or cyclic (LINEAR_SPLIT_CYCLIC: core k of
    # num_cores takes tiles k, k + num_cores, ...; the same per-core counts, group 1 first)
    linear_stride = num_cores if linear and LINEAR_SPLIT_CYCLIC else 1
    start_tile = 0
    ordinal = 0
    for group, core_tiles in ((core_group_1, tiles_per_core_g1), (core_group_2, tiles_per_core_g2)):
        if core_tiles == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            first_tile = ordinal if linear_stride != 1 else start_tile
            ctr = plan.position(first_tile)
            a_idx, b_idx = (plan.page(ctr, st) for st in plan.op_strides)
            out_idx = plan.page(ctr, plan.out_strides)
            # the resident pieces' NoC phase: invariant-resident programs alternate by core, walked ones start at 0
            res_phase = (ordinal * res_share[0]) % res_share[1] if invariant_resident else 0
            reader_rt[core.x][core.y] = [a.buffer_address(), b_addr, core_tiles, *ctr, a_idx, b_idx, res_phase]
            writer_rt[core.x][core.y] = [output.buffer_address(), core_tiles, *ctr, out_idx]
            # the number's bits / class are runtime values: a different number reuses the cached program
            compute_rt[core.x][core.y] = [core_tiles, *ctr, a_idx, b_idx, number_bits, number_class]
            start_tile += core_tiles
            ordinal += 1
    assert start_tile == num_output_tiles, (start_tile, num_output_tiles)

    # ---- common runtime args (shape-dependent, same on every core) ----
    a_deltas, b_deltas = plan.op_deltas
    reader_common = [*plan.ext, *a_deltas, *b_deltas, plan.last_row_valid_rows, linear_stride]
    writer_common = [*plan.ext, *plan.out_deltas, plan.last_row_valid_rows, plan.last_col_valid_cols, linear_stride]
    # + the output's edge geometry: the compute's packer edge mask zeroes a padded output's padding (Perf 2)
    compute_common = [*plan.ext, *a_deltas, *b_deltas, plan.last_row_valid_rows, plan.last_col_valid_cols]

    # ---- kernels: scalar CT args first, TensorAccessorArgs last ----
    assert 1 <= read_ahead <= cb_depth, (read_ahead, cb_depth)
    reader_ct = [
        block_tiles,
        cb_depth,
        read_ahead,
        CB_A_TILES,
        CB_B_TILES,
        a_expand,
        b_expand,
        HOLDER_ELEM_BYTES[a_holder],
        HOLDER_ELEM_BYTES[b_holder],
        plan.ht_level,
        a_pages,
        b_pages,
        int(linear),
        int(plan.last_row_valid_rows < TILE),
        gather_tiles,
        row_stride,
        gather_breaks,
        *noc1_share,
        int(a_bcast == 0),  # a resident page expanded in L1 by the reader (else only its source bytes are read)
        int(b_bcast == 0),
        int(not gather and noc1_share[0] != 0),  # split reads (noc1_share) apply to the stream pages
        *res_share,  # resident source pieces on NoC1 (num, den), from the per-core phase (reader RT arg)
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    # b's accessor args are declared unconditionally by the reader; a number has no tensor, so a's stand in (unused)
    reader_ct.extend(ttnn.TensorAccessorArgs(a if b_is_number else b).get_compile_time_args())

    writer_ct = [
        block_tiles,
        CB_OUT_TILES,
        plan.ht_level,
        int(linear),
        gather_tiles,
        row_stride,
        gather_breaks,
        CB_OUT_STAGING,
        STAGING_TILES,
        STAGING_BATCH,
        *noc0_share,
        write_flush_blocks,
        stream_pages,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())

    compute_ct = [
        block_tiles,
        OP_CODE[op],
        domain,
        CB_A_TILES,
        CB_B_TILES,
        CB_OUT_TILES,
        int(a_expand not in (EXPAND_NONE, EXPAND_ABSENT)),
        int(b_expand not in (EXPAND_NONE, EXPAND_ABSENT)),
        int(b_is_number),
        gather_tiles,
        gather_breaks,
        a_kind,
        b_kind,
        a_bcast,
        b_bcast,
        int(plan.has_padding and not gather),  # padded: edge tiles packed with the packer's edge mask
        plan.ht_level,
    ]

    # split writes / reads put writer pages on NoC0 and reader pieces on NoC1: both data-movement kernels then share
    # the NoCs in DM_DYNAMIC_NOC mode (per-RISC command buffers and barrier counters); otherwise each owns its NoC
    dynamic_noc = noc0_share[0] != 0 or noc1_share[0] != 0 or res_share[0] != 0

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_compare_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=reader_common,
        defines=list(PERF_ABLATION_DEFINES["reader"]) + STAGE_ZONE_DEFINES,
        config=_dm_config(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0, dynamic_noc),  # NCRISC, NoC0
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_compare_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=writer_common,
        defines=list(PERF_ABLATION_DEFINES["writer"]) + STAGE_ZONE_DEFINES,
        config=_dm_config(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1, dynamic_noc),  # BRISC, NoC1
    )
    compute_config = ttnn.ComputeConfigDescriptor()
    compute_config.fp32_dest_acc_en = fp32_dest
    if fp32_dest:
        # 32-bit holders' operand CBs unpack straight to DEST (their only consumer is CopyTile -> the SFPU element); a
        # bf16 operand of a mixed pair stays a UInt16 CB through srcA (KIND_BF16_WIDE)
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CB_SLOTS
        if HOLDER_FP32_DEST[a_holder]:
            modes[CB_A_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if not b_is_number and HOLDER_FP32_DEST[b_holder]:
            modes[CB_B_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_config.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_compare_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        common_runtime_args=compute_common,
        defines=list(PERF_ABLATION_DEFINES["compute"]) + STAGE_ZONE_DEFINES,
        config=compute_config,
    )

    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
