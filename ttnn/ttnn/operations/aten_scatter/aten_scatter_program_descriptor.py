# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_scatter: ProgramDescriptors for the index_copy and scatter variants (op_design.md, Blocking Model).

The host picks one kernel set per variant from the canonical dim d (never a per-tile runtime branch on the axes):

- index_copy_rows (d = rank - 2), regimes rows_src_partition / rows_src_partition_streamed:
  the flattened src tiles (matrix x src_row_tile x col_tile, src page order) are split into contiguous ranges over one
  row-major rectangle of cores; each core's whole range is one block (streamed above MAX_BLOCK_BYTES).
  - reader (NCRISC, NoC0): one valid-row span read per src tile into cb_src_block, one barrier per block.
  - writer (BRISC, NoC1): index face rows -> cb_index_entries, clamp, whole-tile or face-row-run writes into x.
- index_copy_outer (d < rank - 2), regime outer_tile_move (knob-turn of the above): the SAME src-tile split and the SAME
  reader; only the writer's destination map differs (one entry per src tile, always a whole-tile write).
- index_copy_cols (d = rank - 1), regime cols_dest_rmw (scheme-change: destination ownership):
  - unit = R consecutive rows of one matrix (R = COLS_UNIT_ROWS divides 16: never crosses a face-row half) x one column
    group of x tile columns. Units are split over the rectangle; a unit's x bytes belong to exactly one core. A core
    walks its range as steps (its consecutive units inside one face-row half, merged: one piece per touched column).
  - reader (NCRISC, NoC0): per unit, the unit's rows of every src tile of the block (a face-pair piece per tile);
    then it places the second half of the unit's rows (the RISC-V copies are load-latency bound: two RISCs, half each).
  - writer (BRISC, NoC1): the block's index entries (every core reads all of them), clamp; per column group a plan
    (touched x tile columns + their column halves, runs of consecutive (src col, x col)); per unit: read the touched x
    pieces (only the unit's rows, only the touched column halves), place src columns with RISC-V copies, write back
    exactly what was read.

- scatter (any d), regime scatter_route (R2, scheme-change: cross-core routing): every core of the rectangle is a
  sender (a contiguous range of index tiles, halved between its two data-movement RISCs: a two-pass counting sort
  groups the records per virtual owner in its L1, reads pipelined in transaction-id groups) and an owner (virtual
  owners of Q x tiles: after one global barrier it pulls its records from every sender and applies them to an L1 image
  of its x tiles, then writes back the valid-row spans (dense: both RISCs own, each half the senders and half the
  tiles) or the touched face rows (touched-only: the writer alone)). kernels/scatter_route_args.hpp has the record
  formats and the argument layout.
- value_src (R2, knob-turn on every variant): a Python-number src is converted the way torch converts it
  (value_bits) and rides as a runtime arg; the writers fill one L1 tile / slot with it and read no src.
- reductions (R4, regime dest_rmw_reduce: sum / prod / mean / amax / amin, include_self either way):
  - index_copy (any d): index_reduce.cpp on both data-movement RISCs. Destination ownership: the unit is one x face
    (16 x 16), units split over the rectangle and each core's units halved between its RISCs. A RISC reads the index,
    counting-sorts it by band, and per unit reads the face, combines every term aimed at it (a src face row / column /
    face, or the value) in float32 and writes the face back.
  - scatter: scatter_route, unchanged senders; the owners run touched-only on one RISC and combine each record into a
    float32 accumulator word per element instead of storing it (scatter_route_owner.hpp).
  The combine (kernels/reduce_math.hpp) runs on the RISC-V: float32 in software (no F extension), rounded once.

No variant uses the Tensix engine: bytes move DRAM -> L1 -> DRAM and never pass through the unpacker / packer. Since R8
the scatter variant also launches a compute kernel (scatter_route_router.cpp). Its three TRISCs run RISC-V scalar code
on L1: extra routers of the sender's counting sort, then apply helpers of the dense owners.

Knobs (module constants, read at call time so tests can monkeypatch them to pin regimes):
- MIN_SRC_TILES_PER_CORE: rows / outer grid lamp; the core count is ceil(total / this), capped by the grid.
- MAX_BLOCK_BYTES: the L1 cap on one block (cb_src_block; cols: src pieces + x pieces of one block).
- STREAMED_SRC_BLOCK_DEPTH: source CB depth in blocks when a core has more than one block step.
- COLS_UNIT_ROWS: cols ownership unit height in x rows (1, 2, 4, 8 or 16): the core split's granularity.
- MIN_COLS_UNITS_PER_CORE: cols grid lamp; the core count is ceil(units / this), capped by the grid.
- MIN_VALUE_TILES_PER_CORE: rows / outer grid lamp for a number src (no reads: write-issue bound).
- ROWS_SPLIT_WRITES / ROWS_SPLIT_MIN_WRITES / ROWS_SPLIT_STREAMED / ROWS_POSTED_WRITES / ROWS_TIGHT_SPAN_MAX_ROWS:
  index_copy rows' write-path levers (Refinement 6: the reader RISC takes half of a block's writes when the block has
  many, decided per block on device; posted writes + a per-bank fence; the last band's valid face rows read without
  the span's padding rows).
- SCATTER_*: scatter_route's grid lamp, owner image cap, sender block, receive buffer, read-span and owner-regime
  knobs (see their comments).
Everything else (core counts, column groups, block extents, depths, CB sizes, ranges) is derived from these, the grid
and the shapes.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# --- knobs -----------------------------------------------------------------------------------------------------------
MIN_SRC_TILES_PER_CORE = 4
# value_src on rows / outer: no reads, so a core's time is its write issue; the grid fills sooner. Measured on
# kv_evict_fill (32 region tiles, 32 random slots): 1 / 2 / 4 / 8 tiles per core = 5.8 / 7.6 / 11.1 / 19.6 us.
MIN_VALUE_TILES_PER_CORE = 1
MAX_BLOCK_BYTES = 256 * 1024
# index_copy rows write path (Refinement 6). ROWS_SPLIT_WRITES: the src-tile reader (NCRISC, NoC0) issues the second
# half of each band segment's tile columns after its reads (catalog split_reader: one RISC was issue-bound); applied
# when every core has one block (single-block regime). 0: the writer issues every write.
ROWS_SPLIT_WRITES = 1
# ROWS_SPLIT_STREAMED: also offer the split in the streamed regime (several blocks per core; the reader's writes then
# serialize with its next block's reads, and the slots are handed back per block). 0: single-block regime only.
ROWS_SPLIT_STREAMED = 0
# ROWS_SPLIT_MIN_WRITES: a block splits iff its estimated writes reach this (decided on device by both RISCs from the
# entries: an aligned band counts one write per tile, a contiguous range two per run, a scattered band two per row).
# The host launches the split-capable kernels only when a core's upper bound (two per valid row per tile) reaches it.
ROWS_SPLIT_MIN_WRITES = 32
# ROWS_POSTED_WRITES: data writes posted, the last write to each DRAM bank re-issued non-posted (the completion fence).
ROWS_POSTED_WRITES = 0
# ROWS_TIGHT_SPAN_MAX_ROWS: last-band tiles with <= this many valid rows are read as their valid face rows only (two or
# three reads) instead of one span from offset 0 (decode: 544 B for one 64-B row). 0: always the span.
ROWS_TIGHT_SPAN_MAX_ROWS = 0
STREAMED_SRC_BLOCK_DEPTH = 2  # source CB depth when a core has more than one block step (the overlap lamp's knob)
COLS_UNIT_ROWS = 16  # cols: x rows per ownership unit (1, 2, 4, 8 or 16): the core split's granularity; a core's
# consecutive units inside one face-row half merge into one step. Measured on kt_cache_cols: 16 (64 cores, one step
# each) 8.8 us; 1 (110 cores, ~9 rows, half of them two steps at ~1.2 us fixed cost each) 10.9 us.
MIN_COLS_UNITS_PER_CORE = 1  # cols: the grid lamp (each unit already carries R rows x every entry of placement)
# scatter_route (R2): every core of the rectangle is a sender (index tiles) and an owner (x tiles).
SCATTER_MIN_ELEMS_PER_CORE = 256  # grid lamp: index elements per sender core (RISC-V routing work per element)
SCATTER_OWNER_IMAGE_BYTES = 256 * 1024  # L1 cap on one owner's x image (tile_bytes per x tile): Q's cap
SCATTER_SENDER_BLOCK_BYTES = 128 * 1024  # L1 cap on one sender read block (index + src tile slots)
SCATTER_RECV_BYTES = 32 * 1024  # owner receive buffer (pulled records per flush), split between the owner RISCs
SCATTER_TIGHT_MAX_ROWS = 0  # READS only: tiles with <= this many valid rows are read as exact face-row runs (two
# transfers) instead of one span from offset 0. Small DRAM reads are request-bound, so spans win (Perf 2 sc_tight_dram:
# two 32-B pieces cost more than one 544-B span). The dense owners' write-back always writes exact face rows (DRAM
# writes are byte-bound), whatever this says.
SCATTER_INDEX_TIGHT_MAX_ROWS = 0  # R8: the same lamp for the sender's index reads alone (int32 tiles: a 1-row tile's
# span is 1088 B for 128 useful bytes)
SCATTER_READ_GROUP_TILES = 4  # sender read pipeline: index tiles per transaction-id group (routed as soon as it lands)
SCATTER_READ_GROUPS_AHEAD = 2  # sender read pipeline: groups in flight (1..15; group >= block with 1 ahead = one batch)
SCATTER_ROUTER_TRISCS = 3  # R8: TRISCs that join the sender's counting sort as extra routers (0..3; 0 = the two
# data-movement RISCs alone, as R3). scatter_route_router.cpp; scatter_route_route.hpp
SCATTER_TRISC_MIN_ELEMS_PER_CORE = 512  # R8: TRISC routers only when the fullest sender core routes >= this many
# index elements (below it the extra kernel's launch and the semaphore rounds outweigh the shared routing)
SCATTER_TRISC_LAND_GROUPS = 1  # R8: a TRISC slice's index reads land in this many groups (own transaction ids), so
# the TRISC counts under its later groups (1 = the whole slice at once); capped by the transaction ids left
SCATTER_ISSUER_FLIP_ROWS = 0  # R8: the first this-many rows of the rectangle read two of the three TRISC slices on
# BRISC (NoC1) instead of NCRISC (NoC0)
SCATTER_APPLY_TRISCS = 3  # R8: TRISC routers that then apply part of each dense owner flush (<= the router TRISCs;
# 0 = the owner RISCs apply alone, as R3). scatter_route_apply.hpp
SCATTER_APPLY_DM_PARTS = 2  # R8: an owner RISC's weight in its flush's split (each TRISC helper weighs 1): the owner
# RISCs also issue the pulls, the image reads and the write-back
SCATTER_DENSE_MIN_ELEMS_PER_X_TILE = 1  # dense owner regime (read every x tile up front) iff index elements >= this
# times x's tiles; else touched-only (read and write back only the face rows records hit)
SCATTER_REDUCE_UNITS_PER_CORE = 4  # reduce (R4) grid lamp: owners own units of 2^k elements, k the largest (<= 10, a
# whole tile) with x's units >= this x cores, down to 2 face rows (k = 5): a small x still spreads over the grid
# Fixed regions (kernels/scatter_route_args.hpp, ct::fixed): one region of C record slots per owner on every sender, its
# count in a 16-B header, pulled in one read (no table). C covers an owner's records from one sender when every element
# spreads uniformly over the owners its entry can reach (Poisson), up to SCATTER_FIXED_TAIL expected spilled regions per
# launch; a region over C spills to a variable bucket (a second read). Off (HEAD's table) when C would exceed
# SCATTER_FIXED_MAX_RECORDS or the regions SCATTER_FIXED_MAX_BYTES: a scatter that concentrates each sender's records on
# a few owners (unsort_cols forced onto regions: C = 304, 84.1 vs 46.1 us, every owner pulling mostly empty regions).
SCATTER_FIXED_TAIL = 1e-3  # expected spilled (sender, owner) regions per launch under a uniform spread
SCATTER_FIXED_MAX_RECORDS = 64  # C cap (records per region)
SCATTER_FIXED_MAX_BYTES = 192 * 1024  # L1 cap on the regions of a sender core
SCATTER_SPILL_BYTES = 2 * 1024  # touched-only owners: the spill chunk before the regions in the receive part
SCATTER_FIXED_FORCE_RECORDS = None  # tests: force fixed regions with this capacity (0: every non-empty region spills)
# index_copy reductions (R4, index_reduce.cpp): a unit is R rows of one x face (R = 16, 8, 4, 2 or 1)
REDUCE_UNITS_PER_RISC = 4  # grid lamp: the largest R whose units number >= this x the grid's RISCs (else R = 1); more
# units per RISC even out a data-dependent load at the price of more, smaller transfers
REDUCE_MIN_UNITS_PER_CORE = 2  # core split: units per core (one per data-movement RISC)
REDUCE_ENTRY_BLOCK_ENTRIES = 8192  # entries loaded and counting-sorted at once (multiple of 32); beyond it the index
# is processed in entry blocks per unit block
REDUCE_UNIT_BLOCK_BYTES = 96 * 1024  # per RISC: L1 for the resident units (face copy + float32 accumulator + counts)
REDUCE_STAGE_PIECES = 32  # src pieces per staging buffer
REDUCE_STAGE_BUFS = 4  # Perf 1: staging buffers per data-movement RISC (2..8; one NoC read transaction id each): the
# TRISC helpers may lag this many - 1 chunks behind the reads (measured: 2 -> 4 buffers -7% on moe_combine, 8 flat)
# Perf 1 (trisc_combine): the owner sequence of each data-movement RISC's (unit, lane) tasks — task q = unit * lanes +
# lane is combined by (0 the data-movement RISC, 1 + h TRISC helper h) = digit q % len. The DM RISC also sorts, issues
# the reads and writes back, so it owns 2 of 9 lanes; BRISC's sequence mirrors the TRISCs so their load evens out.
REDUCE_OWNER_SEQ = ("012301230", "032103210")  # NCRISC (role 0), BRISC (role 1)
REDUCE_MAX_KEYS = 4096  # bucket count cap; past it a bucket holds 2^key_shift bands (filtered per unit)

# --- geometry (hardware facts, not knobs) ----------------------------------------------------------------------------
TILE_HW = 32  # a tile is 32 x 32 elements
FACES_PER_TILE = 4  # four 16 x 16 faces, row-major inside, stored one after another
FACE_ROWS = 16
INDEX_SLOT_ENTRIES = TILE_HW  # one index slot: the 32 entries of one index tile's row 0 (face 0 row 0 + face 1 row 0)

# --- CB slots (semantic names) ---------------------------------------------------------------------------------------
CB_SRC_BLOCK = 0  # src tiles (rows / outer) or src pieces (cols) of one block: raw bytes at their natural offsets
CB_INDEX_ENTRIES = 1  # writer scratch: one 32-entry slot per index band a block needs
CB_X_PIECES = 2  # cols writer scratch: the touched x pieces of one unit (read, placed into, written back)
CB_COLS_PLAN = 3  # cols writer scratch (read by the reader too): run count, column -> slot map, touched columns, runs
CB_X_READY = 4  # cols signal writer -> reader: a unit's plan and x pieces are in L1 (1 page, no payload)
CB_PLACED = 5  # cols signal reader -> writer: the reader placed its rows of the unit (1 page, no payload)
CB_INDEX_READY = 2  # rows, split writes: signal writer -> reader, a block's index slots landed (1 page, no payload)
CB_INDEX_FREE = 3  # rows, split writes: signal reader -> writer, the reader is done with them (1 page, no payload)
SIGNAL_PAGE_BYTES = 16  # the signal CBs' page (no payload: a push / pop is the message)
# scatter_route CBs (raw scratch at the same L1 address on every core of the rectangle; one page each)
CB_SC_INDEX_BLOCK = 0  # sender routers: index tile slots of one read block each (one region per router)
CB_SC_SRC_BLOCK = 1  # sender routers: src tile slots of one read block each (one region per router)
CB_SC_BUCKETS = 3  # sender: the core's records grouped per owner (read by the owners' NoC); id 2 is free (R3)
CB_SC_TABLE = 4  # sender: {bucket address, count} per owner (read by the owners' NoC)
CB_SC_COUNTS = 5  # sender routers: [cnt_0 | .. | cnt_{P-1} | cur_0 | .. | cur_{P-1}] per owner
CB_SC_SYNC_TO_WRITER = 6  # signal reader -> writer: counts final, placed; then per owner round x landed, applied
CB_SC_SYNC_TO_READER = 7  # signal writer -> reader: counts final, go; then per owner round x landed, applied
CB_SC_IMAGE = 8  # owner: the x image (tile_bytes per owned x tile, natural offsets)
CB_SC_HDR = 9  # owner: the pulled table entries, then each owner RISC's pending pieces
CB_SC_RECV = 10  # owner: pulled records (one part per owner RISC)
CB_SC_BITMAP = 11  # owner (touched-only): touched face rows, 64 bits per x tile
SC_DM_ROUTERS = 2  # kernels/scatter_route_route.hpp::DM_ROUTERS: both data-movement RISCs route (and issue every read)
SC_ROUTER_SEMS = 8  # kernels/scatter_route_route.hpp::ROUTER_SEMS: program semaphores 0..7 (phases, TRISC slices
# landed); the barrier's multicast semaphores follow
SC_OWNER_RISCS = 2  # dense owners: both data-movement RISCs share the owner role (scatter_route_owner.hpp)
SC_MAX_TRIDS = 15  # NoC read transaction ids 1..15 (0 = untagged)
SC_SIGNAL_PAGES = 4  # signal CB depth: at most two signals are ever outstanding per direction (kernel handshakes)
SC_ALIGN = 64  # slot / CB granule: DRAM reads land at their tile offset mod 64
SC_MAX_LEAD = 6  # kernels/scatter_route_args.hpp::MAX_LEAD
SC_ELEM_OFFSET_BITS = (
    20  # kernels/scatter_route_args.hpp::ELEM_OFFSET_BITS: element offsets < 2^20 (owner_tiles <= 1024)
)
SC_TILE_ELEMS_LOG2 = 10  # kernels/scatter_route_args.hpp::TILE_ELEMS_LOG2: an owner unit of a whole tile
SC_MIN_UNIT_LOG2 = 5  # scatter_route_owner.hpp: units of >= two face rows (an owner's first face row is even)
SC_COMPACT_OFFSET_BITS = 16  # kernels/scatter_route_args.hpp::COMPACT_OFFSET_BITS: compact records (owner_tiles <= 64)
SC_L1_GRANULE = 16  # kernels/scatter_route_args.hpp::L1_GRANULE_BYTES: L1-to-L1 reads move whole 16-B granules
SC_DIM_KIND = {"rows": 0, "cols": 1, "outer": 2}  # kernels/scatter_route_args.hpp::DimKind
SC_APPLY_SLOT_BYTES = 2 * 16 + 3 * 2 * 4  # kernels/scatter_route_apply.hpp::ApplyLayout: descriptors + ack words
CB_SC_REDUCE = 2  # owner (reduce): an accumulator word per image element, then a term count per element
# index_reduce.cpp scratch (each CB holds one region per data-movement RISC: role 0, then role 1)
CB_IR_ENTRIES = 0  # clamped entries of one entry block
CB_IR_BUCKETS = 1  # bucket bounds, then the entry ids sorted by band key
CB_IR_UNITS = 2  # per resident unit: its face copy, float32 accumulator, lane term counts, flags
CB_IR_STAGE = 3  # REDUCE_STAGE_BUFS staging buffers of src pieces
CB_IR_SYNC = 4  # Perf 1: the descriptor rings to the TRISC helpers (kernels/index_reduce_combine.hpp), one per DM RISC
IR_SLOTS = 8  # kernels/index_reduce_combine.hpp::SLOTS
IR_SLOT_BYTES = 64  # ::SLOT_BYTES
IR_HELPER_SEMS = 8  # ::HELPER_SEMS: program semaphores 0, 1 (items published) and 2..7 (items acked per helper)
IR_SEMS = IR_HELPER_SEMS + 1  # + SEM_IDX 8 (index_reduce.cpp: the core's shared index array has landed; Perf 2: the
# reader posts it once the multicast index arrived). The index multicast's own semaphore follows (ttnn.Mcast attach).
IR_ACC_ROW_BYTES = 4 * 16  # kernels/index_reduce_args.hpp::ACC_ROW_BYTES
IR_LANE_BYTES = 4 * 16  # ::LANE_BYTES
IR_FLAG_BYTES = 16  # ::FLAG_BYTES
IR_ROW_PIECE_SLOT = 64  # ::ROW_PIECE_SLOT
# kernels/reduce_math.hpp::Op / ::Elem
REDUCE_OP = {None: 0, "sum": 1, "prod": 2, "mean": 3, "amax": 4, "amin": 5}
ELEM_KIND = {ttnn.bfloat16: 0, ttnn.float32: 1, ttnn.int32: 2}

# The common runtime arg orders; kernels/*_args.hpp mirror them (same order). Keep each pair in step.
COMMON_ARGS = (
    "index_addr",
    "src_addr",
    "x_addr",
    "n",
    "H",
    "Ht_x",
    "Ht_s",
    "Wt",
    "block_src_tiles",
    "index_pages",
    "value_bits",
    "Wv",
    "split_min_writes",
)
SRC_READER_ARGS = ("src_addr", "src_rows", "src_tile_rows", "src_tile_cols", "block_src_tiles", "src_cols_valid")
OUTER_WRITER_ARGS = (
    "index_addr",
    "x_addr",
    "n",
    "D",
    "slice_tiles",
    "block_src_tiles",
    "value_bits",
    "Ht",
    "Wt",
    "Hv",
    "Wv",
)
COLS_ARGS = (
    "index_addr",
    "src_addr",
    "x_addr",
    "W",
    "H",
    "Ht",
    "Wt_x",
    "Nt",
    "unit_rows",
    "units_per_matrix",
    "row_units",
    "group_cols",
    "block_src_cols",
    "x_slots",
    "value_bits",
    "n",
)


# kernels/index_reduce_args.hpp::common_arg
INDEX_REDUCE_ARGS = (
    "index_addr",
    "src_addr",
    "x_addr",
    "value_bits",
    "n",
    "D",
    "H",
    "Ht",
    "Wt",
    "inner",
    "src_Ht",
    "src_Wt",
    "key_shift",
    "num_keys",
    "entry_block",
    "unit_block",
    "stage_pieces",
    "unit_rows_log2",
    "Wv",
)

# kernels/scatter_route_args.hpp::common_arg, then the lead table and the rectangle's NoC coordinates
SCATTER_ARGS = (
    "index_addr",
    "src_addr",
    "x_addr",
    "value_bits",
    "H_i",
    "Ht_i",
    "Wt_i",
    "Ht_s",
    "Wt_s",
    "H_x",
    "Ht_x",
    "Wt_x",
    "D",
    "dstride_tiles",
    "x_units",
    "owner_tiles",
    "owner_magic",
    "num_owners",
    "rounds",
    "num_cores",
    "num_senders",
    "block_tiles",
    "idx_slot_bytes",
    "src_slot_bytes",
    "recv_records",
    "rect_w",
    "n_lead",
    "Wv_i",
)


def _launch_rectangle(needed, gx, gy):
    """The smallest-area w x h rectangle (w <= gx, h <= gy) holding >= needed cores; the smallest h on a tie."""
    best = None
    for h in range(1, gy + 1):
        w = -(-needed // h)
        if w > gx:
            continue
        if best is None or w * h < best[0] * best[1]:
            best = (w, h)
    return best


def _split(total, num_cores):
    """split_work_to_cores semantics: core i owns q + (i < r) units starting at i*q + min(i, r)."""
    q, r = divmod(total, num_cores)
    return [(i * q + min(i, r), q + (1 if i < r else 0)) for i in range(num_cores)]


def _grid_split(device, total_units, min_units_per_core):
    """Fill the grid first: one row-major rectangle of ceil(total / min_units_per_core) cores (capped by the grid),
    contiguous unit ranges per core (cores numbered x fastest). Returns (core_ranges, per-core RuntimeArgs, max units
    per core)."""
    grid = device.compute_with_storage_grid_size()
    needed = max(1, min(grid.x * grid.y, -(-total_units // min_units_per_core)))
    w, h = _launch_rectangle(needed, grid.x, grid.y)
    num_cores = w * h
    core_args = ttnn.RuntimeArgs()
    for i, (begin, count) in enumerate(_split(total_units, num_cores)):
        core_args[i % w][i // w] = [begin, count]
    core_ranges = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(w - 1, h - 1))])
    return core_ranges, core_args, -(-total_units // num_cores)


def _dtype_geometry(x, index):
    """CT dtype geometry of x's and the index's tiles."""
    tile_bytes = x.buffer_page_size()  # 2048 bf16
    face_bytes = tile_bytes // FACES_PER_TILE
    index_tile_bytes = index.buffer_page_size()  # int32 tile: 4096
    index_face_bytes = index_tile_bytes // FACES_PER_TILE  # face 1 starts here (1024)
    return {
        "tile_bytes": tile_bytes,
        "face_bytes": face_bytes,
        "face_row_bytes": face_bytes // FACE_ROWS,
        "index_tile_bytes": index_tile_bytes,
        "index_face_bytes": index_face_bytes,
        "index_face_row_bytes": index_face_bytes // FACE_ROWS,  # 16 entries (64 B)
        "index_slot_bytes": 2 * (index_face_bytes // FACE_ROWS),  # 32 entries: one band's row 0 (faces 0 and 1)
    }


def _cb(index, total_size, core_ranges, dtype, page_size):
    return ttnn.CBDescriptor(
        total_size=total_size,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def value_bits(dtype, value) -> int:
    """A Python-number src's bits in x's dtype, converted the way torch converts a scalar for index_fill_ / scatter_
    (a bfloat16 x: the double to float32, then to bfloat16 with round-to-nearest-even; an int32 x: truncation toward
    zero), as an unsigned word (low bits). torch itself does the conversion, so the bits are exactly torch's."""
    import torch  # host-side scalar conversion only (no global torch import in ttnn)

    torch_dtype = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}[dtype]
    bits_dtype = torch.int16 if dtype == ttnn.bfloat16 else torch.int32
    held = torch.full((1,), value, dtype=torch_dtype)
    bits = int(held.view(bits_dtype)[0])
    return bits & (0xFFFF if dtype == ttnn.bfloat16 else 0xFFFFFFFF)


def create_program_descriptor(
    x, d, index, src, mode="index_copy", reduce=None, include_self=True
) -> ttnn.ProgramDescriptor:
    """The variant of (mode, canonical dim d, reduce), from a src tensor or a Python number (value_src) (validate()
    gates everything else)."""
    rank = len(x.shape)
    if mode == "scatter":
        return _scatter_descriptor(x, d, index, src, reduce, include_self)
    if reduce is not None:
        return _index_reduce_descriptor(x, d, index, src, reduce, include_self)
    if d == rank - 1:
        return _cols_descriptor(x, index, src)
    if d == rank - 2:
        return _rows_descriptor(x, d, index, src)
    return _outer_descriptor(x, d, index, src)


def _src_view(x, d, index, src):
    """(src shape, src buffer address, value bits, src_is_value) of an index_copy call: a number src acts as a src
    tensor of the region's shape (x's shape with len(index) at d) that is never read."""
    if isinstance(src, ttnn.Tensor):
        return tuple(src.shape), src.buffer_address(), 0, False
    region = list(x.shape)
    region[d] = int(index.shape[0])
    return tuple(region), 0, value_bits(x.dtype, src), True


# --- src-tile split: index_copy_rows and index_copy_outer ------------------------------------------------------------


def _src_tile_program(
    x,
    index,
    src,
    *,
    src_shape,
    src_rows,
    writer_source,
    writer_common,
    index_pages_of,
    whole_tiles,
    value_tiles,
    partial,
    rows=False,
):
    """The shared src-tile split + reader of rows / outer: src tiles in src page order over the rectangle, each core's
    range one block (streamed above MAX_BLOCK_BYTES). `src_shape` is src's (a number src: the region's) and `src_rows`
    src_shape[-2] (the reader's valid-row geometry); `index_pages_of(block_src_tiles)` sizes cb_index_entries; the
    writer gets the variant's own common args. A number src (value_src) launches no reader: the writer fills
    `value_tiles` tiles of cb_src_block with the value (one, plus the partial_tiles variants) and writes from them.
    `whole_tiles` (outer): every src tile is written whole, so the reader also zeros a matrix's padding rows.
    `partial` (CT, both kernels): some tile ends mid-tile (partial_tiles); an aligned call's kernels carry none of it.
    `rows` (index_copy_rows): the write-path levers apply (ROWS_*; the writer's rows-only CT args, and with a src
    tensor in the single-block regime the reader's half of the writes).
    """
    geo = _dtype_geometry(x, index)
    tile_bytes = geo["tile_bytes"]
    src_is_value = not isinstance(src, ttnn.Tensor)
    src_tile_rows = -(-src_rows // TILE_HW)
    src_tile_cols = -(-int(src_shape[-1]) // TILE_HW)
    total_src_tiles = math.prod(tuple(src_shape)[:-2]) * src_tile_rows * src_tile_cols

    min_per_core = MIN_VALUE_TILES_PER_CORE if src_is_value else MIN_SRC_TILES_PER_CORE
    core_ranges, core_args, max_core_tiles = _grid_split(x.device(), total_src_tiles, min_per_core)

    # --- block knobs (single source: MAX_BLOCK_BYTES, the per-core assignment) ---
    block_src_tiles = max(1, min(max_core_tiles, MAX_BLOCK_BYTES // tile_bytes))
    # multi-buffer only when a next block exists (one block per core: nothing to overlap with)
    src_block_depth = STREAMED_SRC_BLOCK_DEPTH if max_core_tiles > block_src_tiles else 1
    index_pages = index_pages_of(block_src_tiles)
    # value_src: cb_src_block is the one value tile (the writer's source for every write)
    src_cb_bytes = value_tiles * tile_bytes if src_is_value else src_block_depth * block_src_tiles * tile_bytes

    cbs = [
        _cb(CB_SRC_BLOCK, src_cb_bytes, core_ranges, x.dtype, tile_bytes),
        _cb(CB_INDEX_ENTRIES, index_pages * geo["index_slot_bytes"], core_ranges, ttnn.int32, geo["index_slot_bytes"]),
    ]
    # Refinement 6: the reader RISC issues half of a block's writes when the block has many (decided per block on
    # device). In the single-block regime (nothing to overlap the reader's writes with; ROWS_SPLIT_STREAMED opens the
    # streamed one), and only when a block's write count can reach the threshold at all: at most two face writes per
    # valid src row of each of its tiles.
    max_block_writes = 2 * block_src_tiles * min(src_rows, TILE_HW)
    split_writes = (
        rows
        and not src_is_value
        and bool(ROWS_SPLIT_WRITES)
        and (src_block_depth == 1 or bool(ROWS_SPLIT_STREAMED))
        and max_block_writes >= ROWS_SPLIT_MIN_WRITES
    )
    posted = int(rows and bool(ROWS_POSTED_WRITES))
    if split_writes:  # the reader reads the writer's index slots in place: two one-page signals
        cbs += [
            _cb(cb, SIGNAL_PAGE_BYTES, core_ranges, ttnn.int32, SIGNAL_PAGE_BYTES)
            for cb in (CB_INDEX_READY, CB_INDEX_FREE)
        ]

    writer_ct = [
        CB_SRC_BLOCK,
        CB_INDEX_ENTRIES,
        tile_bytes,
        geo["face_bytes"],
        geo["face_row_bytes"],
        geo["index_tile_bytes"],
        geo["index_face_bytes"],
        geo["index_face_row_bytes"],
        int(src_is_value),
        int(partial),
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    if rows:  # kernels/index_copy_rows_writer.cpp: share (index_copy_rows_store.hpp::Share), posted, signal CBs
        writer_ct.extend([1 if split_writes else 0, posted, CB_INDEX_READY, CB_INDEX_FREE])
    common = writer_common(block_src_tiles, index_pages)
    zones = [("ROWS_ZONES", "1")] if os.environ.get("ATEN_ROWS_ZONES") == "1" else []  # per-phase device zones
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / writer_source),
        core_ranges=core_ranges,
        compile_time_args=writer_ct,
        runtime_args=core_args,
        common_runtime_args=common,
        defines=zones,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )
    if src_is_value:
        return ttnn.ProgramDescriptor(kernels=[writer], semaphores=[], cbs=cbs)

    reader_common = {
        "src_addr": src.buffer_address(),
        "src_rows": src_rows,
        "src_tile_rows": src_tile_rows,
        "src_tile_cols": src_tile_cols,
        "block_src_tiles": block_src_tiles,
        "src_cols_valid": _last_valid(int(src_shape[-1])),
    }
    reader_ct = [CB_SRC_BLOCK, tile_bytes, geo["face_bytes"], geo["face_row_bytes"], int(whole_tiles), int(partial)]
    reader_ct.extend(ttnn.TensorAccessorArgs(src).get_compile_time_args())
    # kernels/index_copy_rows_reader.cpp, Refinement 6 (outer: split and tight off)
    reader_ct.extend(
        [
            int(split_writes),
            ROWS_TIGHT_SPAN_MAX_ROWS if rows else 0,
            CB_INDEX_ENTRIES,
            CB_INDEX_READY,
            CB_INDEX_FREE,
            geo["index_face_bytes"],
            geo["index_face_row_bytes"],
            posted,
        ]
    )
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_common_args = [reader_common[name] for name in SRC_READER_ARGS]
    if split_writes:  # the store's geometry: the writer's common args, at base reader_arg::count
        reader_common_args += common
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "index_copy_rows_reader.cpp"),
        core_ranges=core_ranges,
        compile_time_args=reader_ct,
        runtime_args=core_args,
        common_runtime_args=reader_common_args,
        defines=zones,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)


def _rows_descriptor(x, d, index, src):
    """Variant index_copy_rows: index_copy along x's second-to-last dim."""
    x_shape = tuple(x.shape)
    n = int(index.shape[0])
    H = x_shape[d]
    Ht_s = -(-n // TILE_HW)
    Wt = -(-x_shape[-1] // TILE_HW)
    Wv = _last_valid(x_shape[-1])  # < 32: the last tile column ends mid-tile (partial_tiles)
    src_shape, src_addr, bits, _ = _src_view(x, d, index, src)

    def writer_common(block_src_tiles, index_pages):
        common = {
            "index_addr": index.buffer_address(),
            "src_addr": src_addr,
            "x_addr": x.buffer_address(),
            "n": n,
            "H": H,
            "Ht_x": -(-H // TILE_HW),
            "Ht_s": Ht_s,
            "Wt": Wt,
            "block_src_tiles": block_src_tiles,
            "index_pages": index_pages,
            "value_bits": bits,
            "Wv": Wv,
            "split_min_writes": ROWS_SPLIT_MIN_WRITES,
        }
        return [common[name] for name in COMMON_ARGS]

    return _src_tile_program(
        x,
        index,
        src,
        src_shape=src_shape,
        src_rows=n,
        writer_source="index_copy_rows_writer.cpp",
        writer_common=writer_common,
        # one slot per band the block touches, capped by the distinct bands
        index_pages_of=lambda block: min(Ht_s, -(-(block + Wt - 1) // Wt)),
        whole_tiles=False,
        value_tiles=1 if Wv == TILE_HW else 2,  # value_src: the value tile, and the last tile column's (masked)
        partial=Wv < TILE_HW,
        rows=True,
    )


def _outer_descriptor(x, d, index, src):
    """Variant index_copy_outer (regime outer_tile_move): index_copy along a dim before the last two. Every src tile
    is a whole x tile: src page g = (a * n + k) * slice_tiles + s goes to x page (a * D + clamp(index[k])) * slice_tiles
    + s. Matrices ending mid-tile (partial_tiles): their padding rows / columns are zeroed in L1 before the write."""
    x_shape = tuple(x.shape)
    n = int(index.shape[0])
    D = x_shape[d]
    Ht, Wt = -(-x_shape[-2] // TILE_HW), -(-x_shape[-1] // TILE_HW)
    Hv, Wv = _last_valid(x_shape[-2]), _last_valid(x_shape[-1])
    slice_tiles = math.prod(x_shape[d + 1 : -2]) * Ht * Wt
    src_shape, _, bits, _ = _src_view(x, d, index, src)

    def writer_common(block_src_tiles, index_pages):
        common = {
            "index_addr": index.buffer_address(),
            "x_addr": x.buffer_address(),
            "n": n,
            "D": D,
            "slice_tiles": slice_tiles,
            "block_src_tiles": block_src_tiles,
            "value_bits": bits,
            "Ht": Ht,
            "Wt": Wt,
            "Hv": Hv,
            "Wv": Wv,
        }
        return [common[name] for name in OUTER_WRITER_ARGS]

    return _src_tile_program(
        x,
        index,
        src,
        src_shape=src_shape,
        src_rows=x_shape[-2],
        writer_source="index_copy_outer_writer.cpp",
        writer_common=writer_common,
        # one slot per slice (index entry) a block spans: a new slot only when the entry's band changes
        index_pages_of=lambda block: min(block, (block + slice_tiles - 2) // slice_tiles + 1),
        whole_tiles=True,
        # value_src: one source tile per (last tile row?, last tile column?) variant (kernels/index_copy_outer_writer)
        value_tiles=1 if Hv == TILE_HW and Wv == TILE_HW else 4,
        partial=Hv < TILE_HW or Wv < TILE_HW,
    )


# --- destination ownership: index_copy_cols ---------------------------------------------------------------------------


def _cols_geometry(x, index):
    """Shape scalars of index_copy_cols (d = rank - 1). A 1-D x is one row (ttnn pads it as one row of a 2-D tensor)."""
    x_shape = tuple(x.shape)
    rank = len(x_shape)
    H = x_shape[-2] if rank >= 2 else 1
    n = int(index.shape[0])
    return {
        "B": math.prod(x_shape[:-2]) if rank > 2 else 1,
        "H": H,
        "Ht": -(-H // TILE_HW),
        "W": x_shape[-1],
        "Wt_x": -(-x_shape[-1] // TILE_HW),
        "Nt": -(-n // TILE_HW),  # partial_tiles: the last index / src tile column holds n % 32 entries
        "n": n,
    }


def _cols_descriptor(x, index, src):
    """Variant index_copy_cols (regime cols_dest_rmw): x[b, h, clamp(index[k])] = src[b, h, k]. A number src
    (value_src): no src pieces are read; the writer fills one piece slot with the value and every run places from it."""
    geo = _dtype_geometry(x, index)
    cg = _cols_geometry(x, index)
    src_is_value = not isinstance(src, ttnn.Tensor)
    _, src_addr, bits, _ = _src_view(x, len(x.shape) - 1, index, src)
    slot_bytes = 2 * geo["face_bytes"]  # one piece slot: a face pair at its natural in-pair offsets
    unit_rows = COLS_UNIT_ROWS
    assert FACE_ROWS % unit_rows == 0, "COLS_UNIT_ROWS must divide 16 (a unit never crosses a face-row half)"

    # --- ownership units: R-row bands of each matrix x column groups of x tile columns ---
    grid = x.device().compute_with_storage_grid_size()
    units_per_matrix = -(-cg["H"] // unit_rows)
    row_units = cg["B"] * units_per_matrix
    # Column groups only when the row units alone cannot fill the grid (a group's balance depends on the data).
    want_groups = max(1, min(cg["Wt_x"], (grid.x * grid.y) // row_units))
    group_cols = -(-cg["Wt_x"] // want_groups)
    col_groups = -(-cg["Wt_x"] // group_cols)
    total_units = row_units * col_groups

    core_ranges, core_args, max_core_units = _grid_split(x.device(), total_units, MIN_COLS_UNITS_PER_CORE)

    # --- block over src tile columns (entries): the coarsest that fits MAX_BLOCK_BYTES with its x pieces ---
    def block_bytes(cols):
        return cols * slot_bytes + min(group_cols, TILE_HW * cols) * slot_bytes

    block_src_cols = cg["Nt"]
    while block_src_cols > 1 and block_bytes(block_src_cols) > MAX_BLOCK_BYTES:
        block_src_cols = -(-block_src_cols // 2)
    blocks = -(-cg["Nt"] // block_src_cols)
    x_slots = min(group_cols, TILE_HW * block_src_cols)  # distinct x tile columns one (unit, block) can touch
    src_block_depth = STREAMED_SRC_BLOCK_DEPTH if max_core_units * blocks > 1 else 1

    # plan scratch (kernels/index_copy_cols_args.hpp::plan_layout): 16-B header (run count), column -> slot map (u16
    # per group column, padded to 16 B), touched (column, halves), runs (3 u32)
    map_bytes = -(-2 * group_cols // 16) * 16
    plan_bytes = 16 + map_bytes + 8 * x_slots + 12 * TILE_HW * block_src_cols

    # value_src: cb_src_block is the one value slot every run places from
    src_cb_bytes = slot_bytes if src_is_value else src_block_depth * block_src_cols * slot_bytes
    cbs = [
        _cb(CB_SRC_BLOCK, src_cb_bytes, core_ranges, x.dtype, slot_bytes),
        _cb(
            CB_INDEX_ENTRIES,
            block_src_cols * geo["index_slot_bytes"],
            core_ranges,
            ttnn.int32,
            geo["index_slot_bytes"],
        ),
        _cb(CB_X_PIECES, x_slots * slot_bytes, core_ranges, x.dtype, slot_bytes),
        _cb(CB_COLS_PLAN, plan_bytes, core_ranges, ttnn.int32, plan_bytes),
        _cb(CB_X_READY, SIGNAL_PAGE_BYTES, core_ranges, ttnn.int32, SIGNAL_PAGE_BYTES),
        _cb(CB_PLACED, SIGNAL_PAGE_BYTES, core_ranges, ttnn.int32, SIGNAL_PAGE_BYTES),
    ]

    common = {
        "index_addr": index.buffer_address(),
        "src_addr": src_addr,
        "x_addr": x.buffer_address(),
        "W": cg["W"],
        "H": cg["H"],
        "Ht": cg["Ht"],
        "Wt_x": cg["Wt_x"],
        "Nt": cg["Nt"],
        "unit_rows": unit_rows,
        "units_per_matrix": units_per_matrix,
        "row_units": row_units,
        "group_cols": group_cols,
        "block_src_cols": block_src_cols,
        "x_slots": x_slots,
        "value_bits": bits,
        "n": cg["n"],
    }
    common_args = [common[name] for name in COLS_ARGS]

    reader_ct = [
        CB_SRC_BLOCK,
        geo["face_bytes"],
        geo["face_row_bytes"],
        geo["tile_bytes"],
        CB_X_PIECES,
        CB_COLS_PLAN,
        CB_X_READY,
        CB_PLACED,
        int(src_is_value),
    ]
    # a number src has no tensor: x's accessor args stand in (never used)
    reader_ct.extend(ttnn.TensorAccessorArgs(x if src_is_value else src).get_compile_time_args())
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "index_copy_cols_reader.cpp"),
        core_ranges=core_ranges,
        compile_time_args=reader_ct,
        runtime_args=core_args,
        common_runtime_args=common_args,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )

    writer_ct = [
        CB_SRC_BLOCK,
        CB_INDEX_ENTRIES,
        CB_X_PIECES,
        CB_COLS_PLAN,
        geo["face_bytes"],
        geo["face_row_bytes"],
        geo["tile_bytes"],
        geo["index_tile_bytes"],
        geo["index_face_bytes"],
        geo["index_face_row_bytes"],
        CB_X_READY,
        CB_PLACED,
        int(src_is_value),
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "index_copy_cols_writer.cpp"),
        core_ranges=core_ranges,
        compile_time_args=writer_ct,
        runtime_args=core_args,
        common_runtime_args=common_args,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )

    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)


# --- destination-owned reductions: index_copy with a reduce ----------------------------------------------------------


def _index_reduce_l1(kind, E, num_keys, U, stage_pieces, R, face_row_bytes, stage_bufs):
    """One RISC's region of each index_reduce scratch CB, and the unit's x-rows slot
    (kernels/index_reduce_args.hpp::l1_layout)."""
    xslot = _round_up(R * face_row_bytes + 32, 64)  # R face rows at their DRAM offset mod 64
    piece_slot = IR_ROW_PIECE_SLOT if kind == "rows" else xslot
    unit_bytes = xslot + R * IR_ACC_ROW_BYTES + IR_LANE_BYTES + IR_FLAG_BYTES
    regions = {
        CB_IR_ENTRIES: _round_up(4 * E, 64),
        CB_IR_BUCKETS: _round_up(4 * (num_keys + 1) + 8 * E, 64),  # bounds + 2 E words (fixed-capacity buckets)
        CB_IR_UNITS: _round_up(U * unit_bytes, 64),
        CB_IR_STAGE: _round_up(stage_bufs * stage_pieces * piece_slot, 64),
        CB_IR_SYNC: IR_SLOTS * IR_SLOT_BYTES,
    }
    return regions, unit_bytes


def _index_reduce_descriptor(x, d, index, src, reduce, include_self):
    """Variant index_copy with a reduce (regime dest_rmw_reduce): x[a, clamp(index[k]), s] (+)= src[a, k, s] along d.
    Units are R-row groups of x faces (u = ((4 * x page + face) << (4 - log2 R)) + group), split over the rectangle;
    each core's units are halved between its two data-movement RISCs (the same kernel source, CT role). Perf 1: the
    three TRISCs of every core join the float32 combine as helpers (kernels/index_reduce_helper.cpp): each DM RISC
    publishes its chunks once their reads landed, and every lane of a unit is combined by one owner from
    REDUCE_OWNER_SEQ, in entry order (bit-identical whatever the split). See kernels/index_reduce.cpp and
    kernels/index_reduce_combine.hpp."""
    geo = _dtype_geometry(x, index)
    face_row_bytes = geo["face_row_bytes"]
    x_shape = tuple(x.shape)
    rank = len(x_shape)
    kind = "cols" if rank == 1 or d == rank - 1 else "rows" if d == rank - 2 else "outer"
    src_is_value = not isinstance(src, ttnn.Tensor)
    n = int(index.shape[0])
    D = x_shape[d]
    Lx, H, W = _tile_view(x_shape)
    Ht, Wt = -(-H // TILE_HW), -(-W // TILE_HW)
    inner = math.prod(x_shape[d + 1 : -2]) if kind == "outer" else 1
    src_Ht = -(-n // TILE_HW) if kind == "rows" else Ht
    src_Wt = -(-n // TILE_HW) if kind == "cols" else Wt
    x_tiles = math.prod(Lx) * Ht * Wt

    # unit rows R: the largest power of two <= 16 whose units fill the grid's RISCs REDUCE_UNITS_PER_RISC deep
    grid = x.device().compute_with_storage_grid_size()
    risc_target = REDUCE_UNITS_PER_RISC * 2 * grid.x * grid.y
    rlog = 4
    while rlog > 0 and FACES_PER_TILE * x_tiles * (FACE_ROWS >> rlog) < risc_target:
        rlog -= 1
    R = 1 << rlog
    units = FACES_PER_TILE * x_tiles * (FACE_ROWS >> rlog)

    bands = D if kind == "outer" else -(-D // (R if kind == "rows" else 16))
    key_shift = 0
    while -(-bands // (1 << key_shift)) > REDUCE_MAX_KEYS:
        key_shift += 1
    num_keys = -(-bands // (1 << key_shift))
    entry_cap = max(TILE_HW, REDUCE_ENTRY_BLOCK_ENTRIES // TILE_HW * TILE_HW)
    E = min(_round_up(n, TILE_HW), entry_cap)
    # Perf 2 (ir_prefix): a bucket-list word carries the entry id in its low 16 bits and the term's lane above
    # (kernels/index_reduce_combine.hpp::list_word)
    assert E <= 1 << 16, f"entry block {E} exceeds the bucket list word's 16-bit entry id"

    core_ranges, core_args, max_core_units = _grid_split(x.device(), units, REDUCE_MIN_UNITS_PER_CORE)
    risc_units = -(-max_core_units // 2)  # the reader RISC takes ceil(core units / 2)
    stage_pieces = max(1, REDUCE_STAGE_PIECES)
    stage_bufs = REDUCE_STAGE_BUFS
    _, unit_bytes = _index_reduce_l1(kind, E, num_keys, 1, stage_pieces, R, face_row_bytes, stage_bufs)
    U = max(1, min(risc_units, REDUCE_UNIT_BLOCK_BYTES // unit_bytes))
    regions, _ = _index_reduce_l1(kind, E, num_keys, U, stage_pieces, R, face_row_bytes, stage_bufs)
    cbs = [_cb(cb_id, 2 * nbytes, core_ranges, ttnn.uint32, 2 * nbytes) for cb_id, nbytes in regions.items()]

    common = {
        "index_addr": index.buffer_address(),
        "src_addr": 0 if src_is_value else src.buffer_address(),
        "x_addr": x.buffer_address(),
        "value_bits": value_bits(x.dtype, src) if src_is_value else 0,
        "n": n,
        "D": D,
        "H": H,
        "Ht": Ht,
        "Wt": Wt,
        "inner": inner,
        "src_Ht": src_Ht,
        "src_Wt": src_Wt,
        "key_shift": key_shift,
        "num_keys": num_keys,
        "entry_block": E,
        "unit_block": U,
        "stage_pieces": stage_pieces,
        "unit_rows_log2": rlog,
        "Wv": _last_valid(W),  # < 32: the last tile column's faces hold padding columns (partial_tiles)
    }
    common_args = [common[name] for name in INDEX_REDUCE_ARGS]

    def seq_word(seq):  # 2 bits per task, task 0 lowest
        return sum(int(owner) << (2 * i) for i, owner in enumerate(seq))

    def ct_args(role):  # kernels/index_reduce_combine.hpp::ct (role 2: the TRISC helpers; their sequence is unused)
        seq = REDUCE_OWNER_SEQ[role] if role < 2 else REDUCE_OWNER_SEQ[0]
        args = [
            SC_DIM_KIND[kind],
            int(src_is_value),
            ELEM_KIND[x.dtype],
            REDUCE_OP[reduce],
            int(include_self),
            role,
            geo["tile_bytes"],
            geo["face_bytes"],
            face_row_bytes,
            geo["index_tile_bytes"],
            geo["index_face_bytes"],
            geo["index_face_row_bytes"],
            CB_IR_ENTRIES,
            CB_IR_BUCKETS,
            CB_IR_UNITS,
            CB_IR_STAGE,
            int(W % TILE_HW != 0),  # partial_cols: faces of the last tile column hold padding columns
            stage_bufs,
            CB_IR_SYNC,
            len(seq),
            seq_word(seq),
        ]
        args.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
        # a number src has no tensor: x's accessor args stand in (never used)
        args.extend(ttnn.TensorAccessorArgs(x if src_is_value else src).get_compile_time_args())
        args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        return args

    # Perf 2 (ir_prefix): when the index is one entry block, core 0's reader reads it once and multicasts it over the
    # rectangle (INDEX_MCAST; kernel_lib Mcast on the reader's NoC0, attached below) instead of every core reading the
    # same index tiles at the same moment
    index_mcast = n <= E
    # per-stage device zones are permanent in these kernels (MaybeDeviceZoneScope: compiled in only under the profiler)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "index_reduce.cpp"),
            core_ranges=core_ranges,
            compile_time_args=ct_args(role),
            defines=[("INDEX_MCAST", "1")] if index_mcast and role == 0 else [],
            runtime_args=core_args,
            common_runtime_args=common_args,
            config=config,
        )
        for role, config in ((0, ttnn.ReaderConfigDescriptor()), (1, ttnn.WriterConfigDescriptor()))  # NoC0 / NoC1
    ]
    # the TRISC helpers (RISC-V scalar code on L1 only: no unpack / math / pack work, so the compute config is moot)
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "index_reduce_helper.cpp"),
            core_ranges=core_ranges,
            compile_time_args=ct_args(2),
            defines=[],
            runtime_args=core_args,
            common_runtime_args=common_args,
            config=ttnn.ComputeConfigDescriptor(),
        )
    )
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_ranges, initial_value=0) for i in range(IR_SEMS)]
    if not index_mcast:
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
    # the index multicast: no handshake (a one-shot write into this launch's own entry array, read by nobody before
    # its semaphore is set)
    descriptor = ttnn.ProgramDescriptor(kernels=[], semaphores=semaphores, cbs=cbs)
    index_mcast_channel = ttnn.Mcast(
        x.device(),
        ttnn.McastConfig(noc=ttnn.NOC.NOC_0, handshake=False),
        core_ranges,
        core_ranges.num_cores(),
        ttnn.McastFixedSenderConfig(sender_index=0),
    )
    index_mcast_channel.attach(descriptor, "imc", [kernels[0]], IR_SEMS)
    descriptor.kernels = kernels
    return descriptor


# --- cross-core routing: scatter -------------------------------------------------------------------------------------


def _tile_view(shape):
    """(leading dims, rows, columns) of a tensor's tile view; ttnn holds a 1-D tensor as one row."""
    shape = tuple(shape)
    if len(shape) == 1:
        return (), 1, shape[0]
    return shape[:-2], shape[-2], shape[-1]


def _suffix_strides(dims):
    strides, acc = [], 1
    for e in reversed(dims):
        strides.append(acc)
        acc *= e
    return strides[::-1]


def _scatter_lead_walk(Li, Lx, Ls, d_lead):
    """The index's leading dims as (extent, x stride, src stride) in matrices, innermost last: extent-1 dims dropped,
    neighbours merged where both x and src are contiguous across them. x's stride of the scattered dim d_lead (outer)
    is 0: its coordinate is the entry, added per element (dstride)."""
    sx, ss = _suffix_strides(Lx), _suffix_strides(Ls)
    walk = []
    for k, e in enumerate(Li):
        if e == 1:
            continue
        dim = [e, 0 if k == d_lead else sx[k], ss[k]]
        if walk and walk[-1][1] == dim[0] * dim[1] and walk[-1][2] == dim[0] * dim[2]:
            walk[-1] = [walk[-1][0] * dim[0], dim[1], dim[2]]
        else:
            walk.append(dim)
    assert len(walk) <= SC_MAX_LEAD
    return walk


def _round_up(v, a):
    return -(-v // a) * a


def _last_valid(extent):
    """Valid lines (rows or columns) of the last tile along an extent: 1..32 (< 32: partial_tiles, R5)."""
    return extent - TILE_HW * (-(-extent // TILE_HW) - 1)


def _slice_tiles(p, routers, s_count, unit_rows):
    """Tiles touched by router p's slice of a core's s_count index tiles (kernels/scatter_route_route.hpp::slice_of):
    units u of the core's U (tiles, or tile rows when unit_rows) with ceil(p U / P) <= u < ceil((p + 1) U / P)."""
    U = s_count * unit_rows if unit_rows else s_count
    b = -(-p * U // routers)
    e = -(-(p + 1) * U // routers)
    if e <= b:
        return 0
    if not unit_rows:
        return e - b
    return (e - 1) // unit_rows - b // unit_rows + 1


def _poisson_tail(lam, c):
    """P(X > c) for X ~ Poisson(lam) (log-space terms: no underflow at a large lam)."""
    if lam <= 0:
        return 0.0
    cdf = sum(math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1)) for k in range(c + 1))
    return max(0.0, 1.0 - cdf)


def _fixed_regions(kind, core_records, num_owners, q_tiles, Wt_x, Ht_x, D, dstride_tiles, num_senders, record_bytes):
    """(fixed regions on, records per region C): the owners an index element can reach (its candidate x tiles along d,
    q_tiles x tiles per owner), the fullest sender's records spread uniformly over them (lam per region), C the smallest
    whole-granule capacity whose Poisson tail, summed over every (sender, reachable owner), stays under
    SCATTER_FIXED_TAIL."""
    granule = SC_L1_GRANULE // record_bytes
    if kind == "cols":
        reach = -(-Wt_x // q_tiles) + 1
    elif kind == "rows":
        reach = min(Ht_x, -(-Ht_x * Wt_x // q_tiles))
    else:
        reach = min(D, -(-D * dstride_tiles // q_tiles))
    reach = max(1, min(num_owners, reach))
    if SCATTER_FIXED_FORCE_RECORDS is not None:
        return True, _round_up(SCATTER_FIXED_FORCE_RECORDS, granule)
    lam = core_records / reach
    cells = max(1, num_senders * reach)
    C = granule
    while C <= SCATTER_FIXED_MAX_RECORDS and _poisson_tail(lam, C) * cells > SCATTER_FIXED_TAIL:
        C += granule
    regions_bytes = num_owners * (SC_L1_GRANULE + C * record_bytes)
    return C <= SCATTER_FIXED_MAX_RECORDS and regions_bytes <= SCATTER_FIXED_MAX_BYTES, C


def _scatter_descriptor(x, d, index, src, reduce=None, include_self=True):
    """Variant scatter (regime scatter_route): x[i with clamp(index[i]) at d] = src[i] for every element i of the index.
    Every core of the rectangle is a sender (a contiguous range of index tiles: records grouped per owner in its L1)
    and an owner (virtual owners of Q x tiles: after one global barrier it pulls its records from every sender and
    applies them to an L1 image of its x tiles). See kernels/scatter_route_args.hpp. With a reduce (R4) the owners run
    touched-only on one RISC and combine each record into a float32 accumulator word per image element."""
    geo = _dtype_geometry(x, index)
    tile_bytes = geo["tile_bytes"]
    x_shape = tuple(x.shape)
    rank = len(x_shape)
    src_is_value = not isinstance(src, ttnn.Tensor)
    i_shape = tuple(index.shape)
    s_shape = i_shape if src_is_value else tuple(src.shape)

    if rank == 1 or d == rank - 1:
        kind, d_lead = "cols", None
    elif d == rank - 2:
        kind, d_lead = "rows", None
    else:
        kind, d_lead = "outer", d

    Lx, H_x, W_x = _tile_view(x_shape)
    Li, H_i, W_i = _tile_view(i_shape)
    Ls, H_s, W_s = _tile_view(s_shape)
    Ht_x, Wt_x = -(-H_x // TILE_HW), -(-W_x // TILE_HW)
    Ht_i, Wt_i = -(-H_i // TILE_HW), -(-W_i // TILE_HW)
    Ht_s, Wt_s = -(-H_s // TILE_HW), -(-W_s // TILE_HW)
    walk = _scatter_lead_walk(Li, Lx, Ls, d_lead)
    dstride_tiles = _suffix_strides(Lx)[d_lead] * Ht_x * Wt_x if kind == "outer" else 0

    x_tiles = math.prod(Lx) * Ht_x * Wt_x
    index_tiles = math.prod(Li) * Ht_i * Wt_i
    index_elems = math.prod(i_shape)

    # --- cores: senders fill the grid by routing work, owners by image capacity; every core is both ---
    grid = x.device().compute_with_storage_grid_size()
    # reduce: each image element also holds an accumulator word and a term count (8 B)
    reduce_bytes = 0 if reduce is None else 8 * TILE_HW * TILE_HW
    owner_cap = max(2, min(1 << (SC_ELEM_OFFSET_BITS - 10), SCATTER_OWNER_IMAGE_BYTES // (tile_bytes + reduce_bytes)))
    needed = max(1, -(-index_elems // SCATTER_MIN_ELEMS_PER_CORE), -(-x_tiles // owner_cap))
    w, h = _launch_rectangle(min(grid.x * grid.y, needed), grid.x, grid.y)
    num_cores = w * h
    # owner units: whole tiles; under a reduce, smaller (down to two face rows) until x's units fill the cores
    unit_log2 = SC_TILE_ELEMS_LOG2
    if reduce is not None:
        while (
            unit_log2 > SC_MIN_UNIT_LOG2
            and (x_tiles << (SC_TILE_ELEMS_LOG2 - unit_log2)) < SCATTER_REDUCE_UNITS_PER_CORE * num_cores
        ):
            unit_log2 -= 1
    unit_shift = SC_TILE_ELEMS_LOG2 - unit_log2
    x_units = x_tiles << unit_shift
    owner_cap = max(
        2,
        min(
            (1 << SC_ELEM_OFFSET_BITS) >> unit_log2,
            1 << 10,  # owner_of's multiply is exact for units < 2^20 and Q <= 2^10
            (SCATTER_OWNER_IMAGE_BYTES << unit_shift) // (tile_bytes + reduce_bytes),
        ),
    )
    owner_tiles = min(owner_cap, max(2, -(-x_units // num_cores)))  # Q: owner units per virtual owner
    num_owners = -(-x_units // owner_tiles)
    rounds = -(-num_owners // num_cores)
    assert x_units < (1 << 20), "x too large for the owner division (owner_of: unit < 2^20)"
    owner_magic = -(-(1 << 32) // owner_tiles)
    unit_elems = 1 << unit_log2
    # a reduce runs touched-only (one owner RISC applies every record of an element: no read-modify-write race)
    dense = reduce is None and index_elems >= SCATTER_DENSE_MIN_ELEMS_PER_X_TILE * x_tiles

    # --- senders: contiguous index tile ranges; each core's range split into slices, one per router (R8: the two
    # data-movement RISCs, plus the TRISCs when a core routes enough elements) ---
    split = _split(index_tiles, num_cores)
    num_senders = min(num_cores, index_tiles)
    max_core_tiles = -(-index_tiles // num_cores)
    v_max = min(TILE_HW, H_i)  # valid rows of the fullest index tile
    core_records = max_core_tiles * TILE_HW * v_max  # records of the fullest sender core
    # record format (kernels/scatter_route_args.hpp::RecordFormat): one word (offset << 16 | value) for 2-byte elements
    # when an owner image has <= 2^16 elements, else two words {offset, value}
    compact = geo["face_row_bytes"] // FACE_ROWS == 2 and owner_tiles * unit_elems <= 1 << SC_COMPACT_OFFSET_BITS
    record_bytes = 4 if compact else 8
    granule = SC_L1_GRANULE // record_bytes  # records per 16-B granule: buckets and receive pieces are whole granules

    def span(face_bytes, face_row_bytes, v):
        face_rows = face_bytes // face_row_bytes
        if v >= 2 * face_rows:
            return 4 * face_bytes
        return face_bytes + v * face_row_bytes if v <= face_rows else 3 * face_bytes + (v - face_rows) * face_row_bytes

    idx_slot = _round_up(span(geo["index_face_bytes"], geo["index_face_row_bytes"], v_max), SC_ALIGN)
    src_slot = 0 if src_is_value else _round_up(span(geo["face_bytes"], geo["face_row_bytes"], v_max), SC_ALIGN)

    def slicing(routers):
        # (slice_unit_rows, the most tiles any router's slice touches): whole-tile slices, or tile-row slices when a
        # core holds fewer tiles than routers (kernels/scatter_route_route.hpp::slice_of, mirrored by _slice_tiles)
        unit_rows = 0 if max_core_tiles >= routers else v_max
        most = max(_slice_tiles(p, routers, count, unit_rows) for p in range(routers) for _, count in split)
        return unit_rows, max(1, most)

    block_cap = max(1, SCATTER_SENDER_BLOCK_BYTES // (idx_slot + src_slot))
    triscs = max(0, min(3, SCATTER_ROUTER_TRISCS))
    if core_records < SCATTER_TRISC_MIN_ELEMS_PER_CORE:
        triscs = 0
    routers = SC_DM_ROUTERS + triscs
    slice_unit_rows, slice_tiles = slicing(routers)
    if triscs and slice_tiles > block_cap:  # a TRISC slice is read in one block (no slot handshakes with a TRISC)
        triscs, routers = 0, SC_DM_ROUTERS
        slice_unit_rows, slice_tiles = slicing(routers)
    block_tiles = min(slice_tiles, block_cap)
    # owner RISCs: dense, both data-movement RISCs share the owner role (scatter_route_owner.hpp); touched-only, the
    # writer alone. Each owner RISC has its own part of the receive buffer and of the pending-piece list.
    owner_riscs = SC_OWNER_RISCS if dense else 1
    # R8: the TRISC routers that also apply (dense owners on both data-movement RISCs; plain writes only)
    appliers = min(triscs, max(0, SCATTER_APPLY_TRISCS)) if owner_riscs == SC_OWNER_RISCS else 0
    recv_records = max(granule, min(SCATTER_RECV_BYTES // record_bytes // owner_riscs, _round_up(index_elems, granule)))
    recv_records -= recv_records % granule
    # fixed regions (_fixed_regions; kernels/scatter_route_args.hpp): cb_buckets holds the M regions, then the spilled
    # buckets; an owner RISC pulls recv_regions regions per flush into its receive part (dense: then the spilled buckets
    # through the same part; touched-only: each spilled bucket in its place, through the spill chunk before the regions)
    fixed, region_records = _fixed_regions(
        kind,
        core_records,
        num_owners,
        max(owner_tiles >> unit_shift, 1),
        Wt_x,
        Ht_x,
        x_shape[d],
        dstride_tiles,
        num_senders,
        record_bytes,
    )
    region_bytes = SC_L1_GRANULE + region_records * record_bytes
    recv_regions = spill_records = 0
    if fixed:
        recv_regions = max(1, min(-(-num_senders // owner_riscs), SCATTER_RECV_BYTES // owner_riscs // region_bytes))
        if dense:
            recv_records = max(recv_records, recv_regions * region_bytes // record_bytes)
        else:
            spill_records = max(granule, min(recv_records, SCATTER_SPILL_BYTES // record_bytes) // granule * granule)
            recv_records = recv_regions * region_bytes // record_bytes + spill_records

    core_ranges = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(w - 1, h - 1))])
    core_args = ttnn.RuntimeArgs()
    for i, (begin, count) in enumerate(split):
        core_args[i % w][i // w] = [i, begin, count, int(i // w < SCATTER_ISSUER_FLIP_ROWS)]

    def scratch(cb_id, nbytes):
        nbytes = _round_up(max(nbytes, SC_ALIGN), SC_ALIGN)
        return _cb(cb_id, nbytes, core_ranges, ttnn.uint32, nbytes)

    cbs = [
        scratch(CB_SC_INDEX_BLOCK, routers * block_tiles * idx_slot),
        scratch(CB_SC_SRC_BLOCK, routers * block_tiles * src_slot),
        # fixed regions: the regions, then the spill area (variable buckets: every record of the fullest core at worst)
        scratch(
            CB_SC_BUCKETS,
            (num_owners * region_bytes if fixed else 0)
            + (core_records + num_owners * (granule - 1)) * record_bytes
            + SC_L1_GRANULE,
        ),
        scratch(CB_SC_TABLE, 0 if fixed else num_owners * 16),
        scratch(CB_SC_COUNTS, 2 * routers * num_owners * 4),  # every router's counts, then its cursors
        _cb(CB_SC_SYNC_TO_WRITER, SC_SIGNAL_PAGES * SIGNAL_PAGE_BYTES, core_ranges, ttnn.uint32, SIGNAL_PAGE_BYTES),
        _cb(CB_SC_SYNC_TO_READER, SC_SIGNAL_PAGES * SIGNAL_PAGE_BYTES, core_ranges, ttnn.uint32, SIGNAL_PAGE_BYTES),
        scratch(CB_SC_IMAGE, (owner_tiles * tile_bytes) >> unit_shift),
        # table entries, each owner RISC's pieces, then (R8) the apply descriptors and the helpers' ack words
        scratch(CB_SC_HDR, num_senders * (16 + 8 * owner_riscs) + SC_APPLY_SLOT_BYTES),
        scratch(CB_SC_RECV, owner_riscs * recv_records * record_bytes),
        scratch(CB_SC_BITMAP, 0 if dense else 4 * -(-((owner_tiles * unit_elems) // FACE_ROWS) // 32)),
        scratch(CB_SC_REDUCE, (owner_tiles * reduce_bytes) >> unit_shift),
    ]

    device = x.device()
    xs = [device.worker_core_from_logical_core(ttnn.CoreCoord(cx, 0)).x for cx in range(w)]
    ys = [device.worker_core_from_logical_core(ttnn.CoreCoord(0, cy)).y for cy in range(h)]
    common = {
        "index_addr": index.buffer_address(),
        "src_addr": 0 if src_is_value else src.buffer_address(),
        "x_addr": x.buffer_address(),
        "value_bits": value_bits(x.dtype, src) if src_is_value else 0,
        "H_i": H_i,
        "Ht_i": Ht_i,
        "Wt_i": Wt_i,
        "Ht_s": Ht_s,
        "Wt_s": Wt_s,
        "H_x": H_x,
        "Ht_x": Ht_x,
        "Wt_x": Wt_x,
        "D": x_shape[d],
        "dstride_tiles": dstride_tiles,
        "x_units": x_units,
        "owner_tiles": owner_tiles,
        "owner_magic": owner_magic,
        "num_owners": num_owners,
        "rounds": rounds,
        "num_cores": num_cores,
        "num_senders": num_senders,
        "block_tiles": block_tiles,
        "idx_slot_bytes": idx_slot,
        "src_slot_bytes": src_slot,
        "recv_records": recv_records,
        "rect_w": w,
        "n_lead": len(walk),
        "Wv_i": _last_valid(W_i),  # < 32: the index's last tile column holds padding columns (partial_tiles)
    }
    lead = [v for dim in walk for v in dim] + [0] * (3 * (SC_MAX_LEAD - len(walk)))
    # the TRISC slices' landing groups take the top transaction ids (kernels/scatter_route_sender.hpp::trisc_trid), the
    # read pipeline the ids below them
    land_groups = max(1, min(SCATTER_TRISC_LAND_GROUPS, (SC_MAX_TRIDS - 1) // max(1, triscs)))
    read_groups_ahead = max(1, min(SC_MAX_TRIDS - triscs * land_groups, SCATTER_READ_GROUPS_AHEAD))
    common_args = (
        [common[name] for name in SCATTER_ARGS]
        + lead
        + [SCATTER_TIGHT_MAX_ROWS, max(1, SCATTER_READ_GROUP_TILES), read_groups_ahead, slice_unit_rows]
        + [SCATTER_INDEX_TIGHT_MAX_ROWS, land_groups]
        + [region_records if fixed else 0, recv_regions, spill_records]
        + xs
        + ys
    )

    # One compile-time layout for both kernels (kernels/scatter_route_sender.hpp::ct); only `half` differs.
    def ct_args(half):
        args = [
            SC_DIM_KIND[kind],
            int(src_is_value),
            tile_bytes,
            geo["face_bytes"],
            geo["face_row_bytes"],
            geo["index_tile_bytes"],
            geo["index_face_bytes"],
            geo["index_face_row_bytes"],
            half,
            int(dense),
            CB_SC_INDEX_BLOCK,
            CB_SC_SRC_BLOCK,
            int(compact),
            CB_SC_BUCKETS,
            CB_SC_TABLE,
            CB_SC_COUNTS,
            CB_SC_SYNC_TO_WRITER,
            CB_SC_SYNC_TO_READER,
            CB_SC_IMAGE,
            CB_SC_HDR,
            CB_SC_RECV,
            CB_SC_BITMAP,
            REDUCE_OP[reduce],
            int(include_self),
            ELEM_KIND[x.dtype],
            CB_SC_REDUCE,
            unit_log2,
            int(W_i % TILE_HW != 0),  # partial_cols: the index's last tile column ends mid-tile
            routers,
            appliers,
            max(1, SCATTER_APPLY_DM_PARTS),
            int(fixed),
        ]
        args.extend(ttnn.TensorAccessorArgs(index).get_compile_time_args())
        # a number src has no tensor: x's accessor args stand in (never used)
        args.extend(ttnn.TensorAccessorArgs(x if src_is_value else src).get_compile_time_args())
        args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        return args

    # per-phase device zones (kernels/scatter_route_args.hpp::SCATTER_ZONE), off unless profiling asks for them
    # ATEN_SCATTER_ZONES: 1 the data-movement kernels, 2 the router kernel (TRISCs), 3 both (all three together can
    # exceed the kernel config buffer: the zones' code grows every kernel's text)
    zones = int(os.environ.get("ATEN_SCATTER_ZONES", "0") or 0)
    defines = [("SCATTER_ZONES", "1")] if zones & 1 else []
    router_defines = [("SCATTER_ZONES", "1")] if zones & 2 else []
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "scatter_route_reader.cpp"),
        core_ranges=core_ranges,
        compile_time_args=ct_args(0),
        defines=defines,
        runtime_args=core_args,
        common_runtime_args=common_args,
        config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "scatter_route_writer.cpp"),
        core_ranges=core_ranges,
        compile_time_args=ct_args(1),
        defines=defines,
        runtime_args=core_args,
        common_runtime_args=common_args,
        config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1
    )

    # R8: the TRISC routers (one compute kernel; each TRISC routes one slice, no Tensix-engine work)
    kernels = [reader, writer]
    if triscs:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "scatter_route_router.cpp"),
                core_ranges=core_ranges,
                compile_time_args=ct_args(SC_DM_ROUTERS),
                defines=router_defines,
                runtime_args=core_args,
                common_runtime_args=common_args,
                config=ttnn.ComputeConfigDescriptor(),
            )
        )

    # the routers' program semaphores (reset on every launch): phases and TRISC slices landed
    semaphores = [
        ttnn.SemaphoreDescriptor(id=i, core_ranges=core_ranges, initial_value=0) for i in range(SC_ROUTER_SEMS)
    ]
    descriptor = ttnn.ProgramDescriptor(kernels=[], semaphores=semaphores, cbs=cbs)
    # The one global barrier (every sender's buckets are final): core 0 gathers every other core's ready and
    # multicasts the go flag over the rectangle (kernel_lib Mcast, a control signal on the writer's NoC).
    barrier = ttnn.Mcast(
        device,
        ttnn.McastConfig(noc=ttnn.NOC.NOC_1),
        core_ranges,
        num_cores,
        ttnn.McastFixedSenderConfig(sender_index=0),
    )
    barrier.attach(descriptor, "mcast", [writer], SC_ROUTER_SEMS)
    descriptor.kernels = kernels
    return descriptor
