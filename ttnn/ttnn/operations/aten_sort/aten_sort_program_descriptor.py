# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_sort ProgramDescriptor: CBs, kernels and per-core arguments for the built regimes (op_design.md, Regimes):

- slab_sort     (line_tiles_padded == 2): one tile row per DEST residency, no work area.
- resident_sort (4 <= line_tiles_padded <= 64): block_tile_rows tile rows resident in an aliased ping-pong work area.
- topk (mode "topk", output line = the first k ranks, ceil(k/32) tiles): topk_select for k <= SELECT_RUN (8)
  (Refinement 3: one SyncFull DEST residency per tile row, the line through it in chunks of <= SELECT_CHUNK_TILES,
  an unstable in-register top-8 network on raw x words); otherwise slab_sort for line_tiles_padded == 2;
  topk_tournament (k <= TOPK_RUN = 64, resident work area, a tournament over the slab runs instead of the full
  network); topk_via_sort (k > 64: resident_sort emitting only the first ceil(k/32) tiles).
- long_line_sort (mode "sort", lines of more than LONG_PATH_MIN_LINE_TILES - 1 tiles, Refinement 2): each line is
  split over a group of cores (contiguous slices of its source tiles, valid row only), sorted per core as one
  sequence, then a splitter exchange (regular samples -> coordinator -> splitters multicast -> counts -> table
  multicast -> bucket pulls) leaves every core one bucket, which it sorts and writes as whole output chunks. topk with
  k > TOPK_RUN on a long line takes it too, writing only the first ceil(k/32) output tiles (Refinement 4).
- long_line_topk (mode "topk", k <= TOPK_RUN, long lines, Refinement 4; Refinement 6 for speed): the line split over a
  group of cores as long_line_sort's slices; per core, the slice's valid rows read half by each data-movement RISC on its
  own NoC (split reads) and pushed one dense tile at a time, every dense slab's 32 columns sorted on the SFPU and the
  slice's first k selected from them on the reader's RISC (loser tree in local memory); the k-run unicast into the
  collector's landing slot of its ticket (arrival order, NoC increment-and-get) + a tag word; the collector's writer
  keeps the k best run heads as the runs land, merges only those runs, restores, nan-patches and writes the line's k.

Blocking knobs (single source, op_design.md Blocking Model / l1_ledger.md): WORK_L1_BUDGET_BYTES -> block_tile_rows,
IN_DEPTH_SLABS, OUT_DEPTH_SLABS, NAN_FETCH_SLOTS; work split: tile rows across cores via split_work_to_cores.
Everything shape-, order- and regime-dependent is a compile-time argument; only buffer addresses and the per-core
tile-row range are runtime arguments (program-cache stable).
"""

from __future__ import annotations

from math import prod
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- blocking knobs (single source of truth) ----
TILE = 32
# topk network slab: 2 key tiles (+ 2 position tiles) per DEST residency. A mechanism cap
# (ckernel_sfpu_topk.h dst_indices_offset), not a tunable knob; passed to every kernel as a compile-time arg so the
# CB capacities below and every kernel push / pop quantum derive from this one value (compute static_asserts it).
SLAB_TILES = 2
WORK_L1_BUDGET_BYTES = 512 * 1024  # resident work area (keys + positions) per core; bounds the short-line length
IN_DEPTH_SLABS = 2  # cb_x_tiles depth, in slabs
OUT_DEPTH_SLABS = 2  # cb_values_out / cb_indices_out depth, in slabs
NAN_FETCH_SLOTS = 16  # outstanding 64-B x face-row reads per barrier (nan_patch)
NAN_FETCH_ROW_BYTES = 64  # one face row of a 32-bit tile (DRAM read alignment)
MAX_LINE_POSITIONS = 1 << 29  # position word (tie bit 30) | (2 * pos + 1) < SENT_POS (aten_sort_common.h)
# topk tournament run: one slab column (the topk merge cap k <= 64, topk.h); k above it takes the full sort.
TOPK_RUN = SLAB_TILES * TILE
# topk_select (Refinement 3). Mechanism caps, not tunables: the in-register network keeps one run of 8 (two SFPU
# vectors of 4 rows, aten_sort_sfpu.h sel::RUN); a chunk's x tiles sit in DEST tiles 0..3 below the running top 8 (acc,
# tiles 4..5) of the 8 32-bit tiles of a SyncFull DEST; positions ride a 12-bit signed immediate (n <= 2048, every
# short line).
SELECT_RUN = 8
SELECT_CHUNK_TILES = 4
IN_DEPTH_CHUNKS = 2  # topk_select's cb_x_tiles depth, in chunks (reader fills chunk c + 1 while compute selects c)

# ---- long_line_sort knobs (single source of truth; op_design.md long_line_sort) ----
LONG_PATH_MIN_LINE_TILES = 65  # lines of more tiles than a short resident line (row_length "long") split over cores
LONG_SLICE_TILES = 40  # source tiles per core's slice (fewer when the grid runs out): under 2/3 of the minimum dense
#                        block (2 tiles = 64 source rows), so a bucket (about one slice, plus <= 6 granule neighbours
#                        per pulled piece) still sorts as a 2-tile block
LONG_SAMPLES = 32  # regular samples per core: >= 32 keeps every bucket >= 32 elements (one left neighbour per lead)
# Refinement 8: the sample block holds T_S = pow2(G x LONG_SAMPLES / 1024) tiles whatever it is filled with, and the
# bucket spread shrinks with more samples per core (each core's share of a bucket is known to m / s elements), so every
# core sends as many as fill the block (a multiple of 4: 16-B slots), up to this cap (hf_topp, G = 110: 36 samples; the
# fullest bucket of 20 random lines over 2048 slots, i.e. a 4-tile bucket sort, on 1 of 20, 2 of 20 with 32 samples)
LONG_SAMPLES_MAX = 64
LONG_GRANULE = 4  # words per 16-B NoC granule: a pulled piece lands congruent to its source mod 4 words (< 4 gap slots)
LONG_L1_BUDGET_BYTES = 1024 * 1024  # per-core CB budget of the long path (raises instead of an allocation failure)
# Split reads (Refinement 8, long_line_topk's lever on long_line_sort): half 0 of every valid row read by the reader's
# RISC on NoC 0, half 1 by the writer's RISC on NoC 1 (the scattered 64-B reads are bound by the DRAM request rate per
# NoC), and the writer's zero rows start only once its half landed, so the loads have the DRAM to themselves (hf_topp:
# the zero rows' ~38 MB of DRAM writes, issued first, slowed the loads to 28-43 us). False: Refinement 2's load (both
# halves on the reader's RISC; zero rows first).
LONG_SORT_SPLIT_READS = True
# Writer assist (Refinement 8): the writer's RISC (idle between its zero rows and the bucket's output) takes half the
# splitter searches and the positions' bucket pulls (hf_topp: search 26 -> 13 us, pulls 24 -> 11 us). False: the
# reader does both alone.
LONG_SORT_WRITER_ASSIST = True
# Reader index rows (Refinement 8, parked): in the last round the reader's RISC (idle after its pulls) writes the
# bucket's indices rows on NoC 0 while the writer writes the values rows. Measured on hf_topp: the final writes stay
# 7.5-9.8 us (they are bound by the DRAM's small-write rate, ~19K 64-B writes from 110 cores at once, not by the
# issuing RISC). False: the writer writes both.
LONG_SORT_READER_INDEX_ROWS = False
# Zero rows (Perf 1): every program with zero rows shares each core's range between its reader's RISC (sub-units from
# the front, NoC 0, in its idle windows: gated W1 while compute sorts the slice, W3 after the last round) and its
# writer's RISC (pages from the back, NoC 1), and pulls the bucket from both ends while they are pending
# (aten_sort_long_reader.cpp). hf_topp 174.8 -> 152.9 us. Replaced Refinement 8's parked LONG_SORT_READER_ZERO_HELP (an
# ungated phase-A-only page help, now the default in this form) and deleted LONG_SORT_ZERO_CHUNK (dynamic claims from
# one counter: 200-204 us in Refinement 8, 184-187 us re-measured in Perf 1 — every writer busy until the pool ran dry).

# ---- long_line_topk knobs (single source of truth; op_design.md long_line_topk) ----
LONG_TOPK_SLICE_TILES = 64  # source tiles per core's slice (group size = ceil(line tiles / this), at most the grid);
#                             one dense slab: a slice up to 64 is one SFPU sort and one select per core and round, and a
#                             longer slice (the grid ran out) streams through further slabs. Refinement 6: the full slab
#                             (64, not 40) — the per-core sort / select cost is per slab and the valid-row reads are
#                             bound by the DRAM request rate over all cores, so fuller slices only cut the collector's
#                             runs (hf_topk: 110 -> 75 cores, 33.0 -> 31.4 us)
RUN_DEPTH_SLABS = 2  # cb_run_* depth in slabs (long_line_topk): compute sorts slab s + 1 while the reader selects s
# Split reads (Refinement 6): the scattered 64-B valid-row reads are bound by the DRAM endpoints' request rate per NoC
# (measured on the hf_topk shape: 2 reads per source tile on one NoC 17.3 us, 1 read 9.3 us, the 2 split over both
# NoCs 10.6 us), so the reader's RISC reads half 0 of every valid row on NoC 0 and the writer's RISC half 1 on NoC 1.
# False: the reader reads both halves itself (Refinement 4's reads; the rest of the schedule is the same).
LONG_TOPK_SPLIT_READS = True

# ---- long_merge_split knobs (Refinement 5b; single source of truth; op_design.md long_merge_split) ----
# A long line down a column / across tiles: the unit's padded line (N tiles, a power of 2) split into contiguous
# ranges of `split_tiles` tiles over a group of N / split_tiles cores; the short resident network runs on every range
# and its cross-core steps exchange whole ranges between partner cores (bitonic merge-split, all 32 / 1024 lanes).
SPLIT_MIN_TILES = SLAB_TILES  # a range holds at least one slab
SPLIT_MAX_TILES = 32  # L1: work area + the partner's landed range, keys + positions = 4 x 32 x 4 KiB = 512 KiB

# ---- circular buffer indices (semantic names) ----
CB_X_TILES = 0
CB_POS_BASE = 1  # one resident position base tile (element (r, c) = c)
CB_WORK_KEYS_A = 2
CB_WORK_KEYS_B = 3
CB_WORK_POS_A = 4
CB_WORK_POS_B = 5
CB_VALUES_OUT = 16
CB_INDICES_OUT = 17
CB_NAN_FETCH = 18
# long_line_sort
CB_RUN_KEYS = 6  # this core's sorted run (canonical pairs), double-buffered by round
CB_RUN_POS = 7
CB_LAND_KEYS = 8  # the bucket pulled from every core (reader -> compute)
CB_LAND_POS = 9
CB_SAMP_KEYS = 10  # coordinator: the gathered samples (remote writes; reader -> compute)
CB_SAMP_POS = 11
CB_SAMP_SORTED_KEYS = 12  # coordinator: the sorted samples (compute -> reader)
CB_SAMP_SORTED_POS = 13
CB_CTRL = 14  # bucket block size (reader -> compute)
CB_SENTINEL = 15  # sentinel key tile, sentinel position tile (compute -> reader)
CB_WCTRL = 19  # bucket geometry (reader -> writer)
CB_SCRATCH = 20  # raw L1: table, splitters, staging, the writer's inbox and zero tile (same address on every core)
CB_POOL = 23  # raw L1 (two sample sorters): both sorted halves, keys then positions (multicast by the coordinator)
CB_TASK = 24  # writer assist: reader -> writer task page (a search range or the positions' pulls)
CB_TASK_DONE = 25  # writer assist: writer -> reader, the task is done
CB_ZERO_GO = 26  # zero-row gate: reader -> writer, every core of the group loaded its slice
CB_WTASK = 27  # writer assist, the other way: writer -> reader (the last round's indices rows)
CB_WTASK_DONE = 28  # reader -> writer: the indices rows are written
CB_RUN_LIN = 29  # long_line_sort (Perf 2): the run restaged rank-linear for the splitter search and the bucket pulls
# long_merge_split
CB_SPLIT_LAND_KEYS = 8  # the exchange partner's range, pulled by the reader (reader -> compute)
CB_SPLIT_LAND_POS = 9
CB_SPLIT_SYNC = 14  # one token per exchange: this core's work area is final for the step (compute -> reader)
# split reads (long_line_topk, Refinement 6; long_line_sort, Refinement 8)
CB_HALF_GO = 21  # reader -> writer: the L1 address of a slab whose half 1 the writer reads
CB_HALF_DONE = 22  # writer -> reader: half 1 of a dense tile of the slab landed

# semaphores (long_line_sort)
SEM_SAMPLES = 0  # sample sorters: sample slots written
SEM_TABLE = 1  # coordinator: count rows written
SEM_TAIL = 2  # every core: the left neighbour's boundary chunk pushed
SEM_POOL = 3  # coordinator (two sorters): the second sorted half landed
SEM_SPLITTERS = 4  # coordinator (two sorters): splitters written
SEM_LOADED = 5  # coordinator (zero-row gate): cores whose slice landed
SEM_PULLED = 6  # coordinator (Perf 2): readers whose last bucket landed (the W3 zero-row barrier)
SEM_MCAST_BASE = 7  # the multicast helper allocates its semaphores from here
# semaphores (long_line_topk; the runs' arrivals are tag words in the landing area, Refinement 6)
SEM_FREE = 0  # every core: the collector zeroed the arrival tags / merged a round (its slot parity is free again)
# semaphores (long_merge_split): SEM_PARTNER_BASE + b counts the events ("ready", then "pulled") of the exchange
# partner rank ^ (1 << b), one per partner so a partner further ahead can never be mistaken for another
SEM_PARTNER_BASE = 0
CTRL_PAGE_BYTES = 64

# Every compute CB moves raw 32-bit words (no float interpretation anywhere).
WORD_FORMAT = ttnn.int32
# x's dtype -> the kernels' VALUE_KIND (aten_sort_common.h KIND_*). The network keys are the same canonical 32-bit words
# for all three (Refinement 7); only canonicalize's input word and restore's output word change.
VALUE_KINDS = {ttnn.float32: 0, ttnn.bfloat16: 1, ttnn.int32: 2}
KIND_INT32 = VALUE_KINDS[ttnn.int32]
# bfloat16 x / values on the whole-tile paths: UInt16 CBs (2048-B pages), unpacked raw into the low half of DEST
# (measured, test_aten_sort_format_probe.py: a Float16_b CB goes through srcA, which turns NaN into inf and flushes
# subnormals and -0.0) and packed from the HI16 layout restore stores. The long paths keep 32-bit dense tiles and output
# blocks (their dataflow RISCs widen / narrow the rows).
HALF_FORMAT = ttnn.uint16


def _next_pow2(v):
    return 1 << (v - 1).bit_length()


def select_chunk_tiles(tensor_line_tiles):
    """topk_select's chunk: the DEST tiles of one pass through DEST (cb_x_tiles push quantum). Perf 2 (half tile rows):
    each DEST tile / cb_x_tiles page holds two x tiles' halves, so a line of T x tiles needs ceil(T / 2) DEST tiles."""
    return min(SELECT_CHUNK_TILES, -(-tensor_line_tiles // 2))


# dim kinds (op_design.md Regimes): where a line along d lies in x's tiles; the compute / reader / writer variant.
DIM_LAST = 0  # along a tile row: lines are tile rows, transposed in DEST so a line runs down a column
DIM_DOWN = 1  # second_last (down_columns): lines run down tile columns, which the network sorts as they are
DIM_ACROSS = 2  # outer (across_tiles): every element position of a tile is its own line, one element per tile
DIM_KINDS = {"last": DIM_LAST, "second_last": DIM_DOWN, "outer": DIM_ACROSS}
# across_tiles carries a NaN's sign + mantissa in the low 24 bits of its position word and the position above them
# (aten_sort_common.h ACROSS_POS_SHIFT): lines of at most 64 positions (short).
ACROSS_MAX_LINE = 64


def dim_kind_of(rank, d):
    """last | second_last | outer, as the op's tag_dim_kind (rank 1: last)."""
    return "last" if d == rank - 1 else "second_last" if d == rank - 2 else "outer"


def sort_geometry(shape, d, k=None, int_keys=False):
    """Tile geometry of a sort (k None) or topk (k) of `shape` along d (dict of host-derived quantities).

    A work unit is the set of lines one core sorts together, `units` of them: a tile row (last: 32 lines along the
    row's tiles), a tile column (second_last: 32 lines down the column's tiles) or a tile-position set (outer: 1024
    lines, one element of each of the x.shape[d] tiles at one position of the other dims). The line tiles of unit g
    are x pages (g // unit_stride * line_tiles + t) * unit_stride + g % unit_stride, t < line_tiles (output pages
    likewise with out_line_tiles). int_keys (int32 x): topk_select's unstable network orders raw words, which int32's
    two's complement does not fit (and its sign-magnitude form has a -0 = -1 that the network would tie with 0), so k <= 8
    takes the stable regimes."""
    rank = len(shape)
    kind = dim_kind_of(rank, d)
    n = shape[d]
    out_n = n if k is None else k
    matrix_rows = shape[-2] if rank >= 2 else 1
    matrix_tile_rows = -(-matrix_rows // TILE)
    matrix_tile_cols = -(-shape[-1] // TILE)
    batch = prod(shape[:-2]) if rank >= 2 else 1
    if kind == "outer":
        tensor_line_tiles = n  # one tile per position along d
        out_line_tiles = out_n
        unit_stride = prod(shape[d + 1 : -2]) * matrix_tile_rows * matrix_tile_cols  # tiles per position along d
        units = prod(shape[:d]) * unit_stride
    else:
        tensor_line_tiles = -(-n // TILE)
        out_line_tiles = -(-out_n // TILE)
        unit_stride = matrix_tile_cols if kind == "second_last" else 1
        units = batch * (matrix_tile_cols if kind == "second_last" else matrix_tile_rows)
    line_tiles_padded = max(SLAB_TILES, _next_pow2(tensor_line_tiles))
    assert n < MAX_LINE_POSITIONS
    if tensor_line_tiles >= LONG_PATH_MIN_LINE_TILES and kind != "last":
        # a long line down a column / across tiles: whole tiles are dense (32 / 1024 lines each), so the unit's line is
        # split into tile ranges over a group of cores, merged by whole-range exchanges; topk emits the first k ranks
        regime = "long_merge_split"
    elif tensor_line_tiles >= LONG_PATH_MIN_LINE_TILES:
        # a long line is split over cores; topk of at most one slab run selects per core, a longer k sorts it
        regime = "long_line_topk" if k is not None and k <= TOPK_RUN else "long_line_sort"
    elif kind == "outer":
        # cross-tile compare-exchange network over line_tiles_padded whole tiles; topk emits the first k tiles
        assert n <= ACROSS_MAX_LINE
        regime = "across_tiles"
    elif k is not None and k <= SELECT_RUN and not int_keys:
        regime = "topk_select"
        # whole chunks of DEST tiles (two x tiles' halves each; the last chunk's pages past the line pushed unread); no
        # power-of-2 padding
        chunk = select_chunk_tiles(tensor_line_tiles)
        line_tiles_padded = -(-(-(-tensor_line_tiles // 2)) // chunk) * chunk
    elif line_tiles_padded == SLAB_TILES:
        regime = "slab_sort"
    elif k is None:
        regime = "resident_sort"
    else:
        regime = "topk_tournament" if k <= TOPK_RUN else "topk_via_sort"
    return {
        "n": n,
        "out_n": out_n,  # output line length: n (sort) or k (topk)
        "is_topk": k is not None,
        "dim_kind": kind,
        "matrix_rows": matrix_rows,
        "matrix_tile_rows": matrix_tile_rows,
        "matrix_tile_cols": matrix_tile_cols,
        # valid columns of a matrix's last tile column: lanes past it are garbage lines on second_last / outer
        "last_tile_cols": shape[-1] - TILE * (matrix_tile_cols - 1) if rank >= 2 else TILE,
        "tensor_tile_rows": batch * matrix_tile_rows,
        "units": units,
        "unit_stride": unit_stride,
        "tensor_line_tiles": tensor_line_tiles,
        "out_line_tiles": out_line_tiles,
        "line_tiles_padded": line_tiles_padded,
        "log2_line": (TILE * line_tiles_padded).bit_length() - 1,
        "regime": regime,
        # one DEST residency per unit (no work area): a single slab, or topk_select's chunked residency;
        # long_merge_split always runs the resident network on its range (its line is the whole group's)
        "resident": regime == "long_merge_split" or (regime != "topk_select" and line_tiles_padded > SLAB_TILES),
    }


def dim_kind_compute_args(geom):
    """Compute compile-time args 35..37: the dim kind, a matrix's tile columns and its last tile column's valid
    columns (the lanes past them are garbage lines, zeroed after restore on second_last / outer)."""
    return [DIM_KINDS[geom["dim_kind"]], geom["matrix_tile_cols"], geom["last_tile_cols"]]


def split_topk_tiles(geom):
    """long_merge_split topk: the candidate run each core keeps for the tournament, in tiles (the output tiles rounded
    up to a power of 2, at least a slab); 0 (the full merge-split sort, its first k ranks emitted) for a sort or when
    the run would not fit a range."""
    if not geom["is_topk"]:
        return 0
    run = max(SLAB_TILES, _next_pow2(geom["out_line_tiles"]))
    return run if run <= SPLIT_MAX_TILES else 0


def split_geometry(geom, grid_cores):
    """long_merge_split (Refinement 5b): tiles per core (split_tiles, a power of 2) and groups of a long line down a
    column / across tiles (dict). The finest split the grid holds at once (every unit's group side by side), at least
    a slab (a topk tournament: its candidate run) and at most SPLIT_MAX_TILES per core (L1); groups take the units
    round-robin when they do not all fit."""
    line_tiles = geom["line_tiles_padded"]  # N, a power of 2
    units = geom["units"]
    topk_tiles = split_topk_tiles(geom)
    max_group = 1 << (grid_cores.bit_length() - 1)  # the largest power of 2 the grid holds
    # every group side by side
    finest = max(SPLIT_MIN_TILES, topk_tiles, _next_pow2(-(-units * line_tiles // grid_cores)))
    split_tiles = min(line_tiles, max(min(finest, SPLIT_MAX_TILES), line_tiles // max_group))
    if split_tiles > SPLIT_MAX_TILES:
        raise ValueError(
            f"aten_sort: a line of {geom['n']} elements along dim kind {geom['dim_kind']} needs {line_tiles} tiles, "
            f"more than {max_group} cores x {SPLIT_MAX_TILES} tiles of L1 each"
        )
    group = line_tiles // split_tiles
    return {
        "split_tiles": split_tiles,
        "topk_tiles": topk_tiles,
        "group": group,
        "partner_bits": group.bit_length() - 1,  # log2(group): one exchange partner per bit of the rank
        "num_groups": min(units, grid_cores // group),
    }


def block_tile_rows_for(geom, rows_g1, rows_g2, tile_bytes):
    """block_tile_rows: the coarsest block that fits WORK_L1_BUDGET_BYTES (keys + positions), at most a core's whole
    assignment; slab_sort's block is one DEST residency (one tile row). The budget also bounds the resident line
    length: one tile row's work area must fit (row_length "short", <= 64 tiles, is exactly that at 512 KiB)."""
    if not geom["resident"]:
        return 1
    l1_cap = WORK_L1_BUDGET_BYTES // (2 * geom["line_tiles_padded"] * tile_bytes)
    assert l1_cap >= 1, (
        f"a line of {geom['line_tiles_padded']} padded tiles does not fit the resident work area "
        f"({WORK_L1_BUDGET_BYTES} B): long lines need the line-split regimes"
    )
    return min(max(rows_g1, rows_g2), l1_cap)


def _cb(index, num_pages, page_bytes, core_ranges, aliases=(), data_format=WORD_FORMAT):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_bytes,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=data_format, page_size=page_bytes)
            for i in (index, *aliases)
        ],
    )


# ---------------------------------------------------------------------------
# Perf 2 (short_lines_split): short lines on the line-split regimes when few cores would otherwise work
# ---------------------------------------------------------------------------
# sort_geometry picks a regime from the line length alone (grid-free); route_short_lines then moves a short line
# (<= 64 tiles) onto the split regime of its dim kind when a cost rule over MEASURED per-round costs (Blackhole p150b,
# 110-core grid, perf_experiments/short_lines_split/results.jsonl) says it wins: the one-core-per-unit regime takes
# ceil(units / grid) rounds of its per-unit cost, the split ceil(lines / grid) rounds of its per-line cost (last dim) or
# one round when every unit gets a group of >= 2 cores (other dims). Last dim, sort or topk k > 64 -> dense_row (one
# core per line: the line's valid row in one dense slab, sorted + restored in one DEST residency); topk k <= 64 ->
# long_line_topk (a short line is one slab: a group of 1); second_last / outer -> long_merge_split.
# Measured: golden sort_one_row 922 -> 33 us, sort_2048 922 -> 38, topk_large_k 870 -> 31, knn_16 164 -> 13,
# head_topk_tokens 157 -> 29; (2048, 256) d0 896 -> 174; (64, 64, 128) d0 628 -> 146. Where the rule keeps the old
# regime it is a measured loss for the split: 2-tile lines ((4096, 64): 25 -> 887 us), many lines of <= 32 tiles
# ((1024, 128): 32 -> 236 us; attn_topk_32: 25 -> 228 us), a second round of long_merge_split ((2048, 2048) d0:
# 929 -> 989 us).
DENSE_ROW_MAX_LINE = SLAB_TILES * TILE * TILE  # one dense slab: 2048 elements (every short last-dim line)
DENSE_ROUND_US = 25.0  # dense_row: one line per core per round (the one-slab block sort ~21 us + restore; I/O overlaps)
# bfloat16 lines of more than 1024: the reader's widen / the writer's narrow + 32-B row writes outlast the sort
DENSE_ROUND_BF16_LONG_US = 34.0
# one unit per core-round, by padded line tiles: resident_sort = topk_via_sort = down_columns; topk_tournament
RESIDENT_ROUND_US = {4: 30.0, 8: 66.0, 16: 155.0, 32: 377.0, 64: 920.0}
TOURNAMENT_ROUND_US = {4: 25.0, 8: 45.0, 16: 86.0, 32: 164.0, 64: 324.0}


def _ltopk_round_us(k):
    """long_line_topk with a group of 1 (a short line is one dense slab): one line per core per round."""
    return 10.0 + k / 6.0


def _select_unit_us(line_tiles):
    """topk_select (k <= 8): one half tile row per core-round."""
    return 0.45 * line_tiles


def _as_split(geom):
    """A short-line geometry re-targeted at its dim kind's split regime (dense_row / long_line_topk /
    long_merge_split), the line padded to a power of 2 again (topk_select's chunk padding undone)."""
    g = dict(geom)
    k = g["out_n"] if g["is_topk"] else None
    ltp = max(SLAB_TILES, _next_pow2(g["tensor_line_tiles"]))
    g["line_tiles_padded"] = ltp
    g["log2_line"] = (TILE * ltp).bit_length() - 1
    if g["dim_kind"] != "last":
        g["regime"] = "long_merge_split"
    elif k is not None and k <= TOPK_RUN:
        g["regime"] = "long_line_topk"
    else:
        g["regime"] = "dense_row"
    g["resident"] = g["regime"] == "long_merge_split"
    return g


def route_short_lines(geom, grid_cores, bf16):
    """Perf 2: the geometry the program runs — geom as sort_geometry chose it, or its split form (_as_split) where the
    measured cost rule above predicts the split is faster on this grid."""
    if geom["regime"] in ("long_line_sort", "long_line_topk", "long_merge_split"):
        return geom
    tiles = geom["tensor_line_tiles"]
    tp = max(SLAB_TILES, _next_pow2(tiles))
    if tp == SLAB_TILES:
        return geom  # one slab per unit: one DEST residency already, nothing to split
    units = geom["units"]
    split = _as_split(geom)
    if geom["dim_kind"] != "last":
        if geom["regime"] == "topk_select":
            # carve-out (measured): topk_select's half-tile-column units beat long_merge_split down a column —
            # (1024, 128) d0 k 8: 13.8 us (topk_select) vs 30.6 us (long_merge_split)
            return geom
        # long_merge_split: only when every unit gets a group of >= 2 cores in ONE round
        if 2 * units > grid_cores:
            return geom
        sg = split_geometry(split, grid_cores)
        return split if sg["group"] >= 2 and sg["num_groups"] >= units else geom
    lines = (geom["tensor_tile_rows"] // geom["matrix_tile_rows"]) * geom["matrix_rows"]
    split_rounds = -(-lines // grid_cores)
    regime = geom["regime"]
    if regime == "topk_select":
        wins = _ltopk_round_us(geom["out_n"]) * split_rounds < _select_unit_us(tiles) * -(-2 * units // grid_cores)
    elif regime == "topk_tournament":
        wins = _ltopk_round_us(geom["out_n"]) * split_rounds < TOURNAMENT_ROUND_US[tp] * -(-units // grid_cores)
    else:  # resident_sort / topk_via_sort -> dense_row
        dense_us = DENSE_ROUND_BF16_LONG_US if bf16 and geom["n"] > 1024 else DENSE_ROUND_US
        wins = dense_us * split_rounds < RESIDENT_ROUND_US[tp] * -(-units // grid_cores)
    return split if wins else geom


def create_program_descriptor(x, values, indices, *, dim, descending, k=None):
    shape = [int(s) for s in x.shape]
    value_kind = VALUE_KINDS[x.dtype]
    geom = sort_geometry(shape, dim, k, int_keys=value_kind == KIND_INT32)
    grid = x.device().compute_with_storage_grid_size()
    geom = route_short_lines(geom, grid.x * grid.y, x.dtype == ttnn.bfloat16)
    tile_bytes = ttnn.tile_size(WORD_FORMAT)
    x_page_bytes = ttnn.tile_size(x.dtype)
    assert x.buffer_page_size() == x_page_bytes and values.buffer_page_size() == x_page_bytes
    assert indices.buffer_page_size() == tile_bytes
    if geom["regime"] == "dense_row":
        return _dense_row_descriptor(x, values, indices, shape, geom, descending, tile_bytes, value_kind)
    if geom["regime"] == "long_line_sort":
        return _long_line_sort_descriptor(x, values, indices, shape, geom, descending, tile_bytes, value_kind)
    if geom["regime"] == "long_line_topk":
        return _long_line_topk_descriptor(x, values, indices, shape, geom, descending, tile_bytes, value_kind)
    # bfloat16: x and values in UInt16 CBs (HALF_FORMAT); every other CB 32-bit
    io16 = x.dtype == ttnn.bfloat16
    x_format = HALF_FORMAT if io16 else WORD_FORMAT
    x_cb_bytes = ttnn.tile_size(x_format)

    # ---- work distribution ----
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    split = geom["regime"] == "long_merge_split"
    # assignment: per core (core, first_unit, core_units, unit_step, tile_base, partner NoC xy per rank bit); the core
    # sorts units first_unit + i * unit_step (i < core_units), line tiles [tile_base, tile_base + local_tiles)
    assignment = []
    if split:
        # long_merge_split: groups of `group` consecutive cores, rank r owning line tiles [r * split_tiles, +split_tiles)
        # of every unit of its group (units round-robin over the groups)
        sg = split_geometry(geom, grid.x * grid.y)
        group, num_groups, local_tiles = sg["group"], sg["num_groups"], sg["split_tiles"]
        logical, all_cores, noc_xy = _long_cores(device, grid, group * num_groups)
        for i, core in enumerate(logical):
            grp, rank = divmod(i, group)
            rounds = (geom["units"] - grp + num_groups - 1) // num_groups
            partners = [noc_xy[grp * group + (rank ^ (1 << b))] for b in range(sg["partner_bits"])]
            assignment.append((core, grp, rounds, num_groups, rank * local_tiles, partners))
        block_tile_rows = 1  # one unit's range per round
    else:
        # contiguous unit ranges (tile rows / tile columns / tile-position sets) across the grid; topk_select (Perf 2):
        # the unit is HALF a tile row / column (unit u = half u % 2 of tile row u / 2), so twice as many units
        units = 2 * geom["units"] if geom["regime"] == "topk_select" else geom["units"]
        _, all_cores, group1, group2, rows_g1, rows_g2 = ttnn.split_work_to_cores(grid, units, row_wise=True)
        start = 0
        for cores, rows in ((group1, rows_g1), (group2, rows_g2)):
            if rows == 0:
                continue
            for core in ttnn.corerange_to_cores(cores, None, True):
                assignment.append((core, start, rows, 1, 0, []))
                start += rows
        assert start == units
        local_tiles = geom["line_tiles_padded"]
        block_tile_rows = block_tile_rows_for(geom, rows_g1, rows_g2, tile_bytes)
    block_tiles = block_tile_rows * local_tiles
    is_select = geom["regime"] == "topk_select"
    # the position base tile (element (r, c) = c) serves the last dim's transposed lines; second_last / outer
    # positions are computed per lane in canonicalize, topk_select's in registers
    gen_pos_base = geom["dim_kind"] == "last" and not is_select
    # cb_x_tiles push quantum: a slab, or topk_select's chunk
    x_push_tiles = select_chunk_tiles(geom["tensor_line_tiles"]) if is_select else SLAB_TILES
    x_depth = IN_DEPTH_CHUNKS if is_select else IN_DEPTH_SLABS

    # ---- circular buffers ----
    cbs = [
        _cb(CB_X_TILES, x_push_tiles * x_depth, x_cb_bytes, all_cores, data_format=x_format),
        _cb(CB_VALUES_OUT, SLAB_TILES * OUT_DEPTH_SLABS, x_cb_bytes, all_cores, data_format=x_format),
        _cb(CB_INDICES_OUT, SLAB_TILES * OUT_DEPTH_SLABS, tile_bytes, all_cores),
        # +1 slot: the writer aligns the scratch base up to a 64-B face row.
        _cb(CB_NAN_FETCH, NAN_FETCH_SLOTS + 1, NAN_FETCH_ROW_BYTES, all_cores),
    ]
    if gen_pos_base:
        cbs.append(_cb(CB_POS_BASE, 1, tile_bytes, all_cores))
    if geom["resident"]:
        # Ping-pong work area: one L1 region per alias group, two ids (two credit counters = the pass barrier).
        cbs.append(_cb(CB_WORK_KEYS_A, block_tiles, tile_bytes, all_cores, aliases=(CB_WORK_KEYS_B,)))
        cbs.append(_cb(CB_WORK_POS_A, block_tiles, tile_bytes, all_cores, aliases=(CB_WORK_POS_B,)))
    if split:
        # the exchange partner's whole range (pulled into it in one go) and the compute -> reader step token
        cbs.append(_cb(CB_SPLIT_LAND_KEYS, local_tiles, tile_bytes, all_cores))
        cbs.append(_cb(CB_SPLIT_LAND_POS, local_tiles, tile_bytes, all_cores))
        cbs.append(_cb(CB_SPLIT_SYNC, 1, CTRL_PAGE_BYTES, all_cores))

    # ---- kernels ----
    reader_ct = [
        geom["tensor_line_tiles"],
        local_tiles,
        CB_X_TILES,
        CB_POS_BASE,
        x_push_tiles,
        int(gen_pos_base),
        geom["unit_stride"],
        int(split),
        geom["log2_line"],
        CB_SPLIT_LAND_KEYS,
        CB_SPLIT_LAND_POS,
        CB_SPLIT_SYNC,
        CB_WORK_KEYS_A,
        CB_WORK_POS_A,
        SEM_PARTNER_BASE,
        sg["topk_tiles"] if split else 0,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer_ct = [
        geom["tensor_line_tiles"],
        geom["out_n"],
        int(bool(descending)),
        geom["matrix_rows"],
        geom["matrix_tile_rows"],
        NAN_FETCH_SLOTS,
        CB_VALUES_OUT,
        CB_INDICES_OUT,
        CB_NAN_FETCH,
        SLAB_TILES,
        DIM_KINDS[geom["dim_kind"]],
        geom["unit_stride"],
        geom["matrix_tile_cols"],
        geom["last_tile_cols"],
        local_tiles,
        int(split),
        value_kind,
        x_page_bytes,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(values).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(indices).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    compute_ct = [
        geom["n"],
        geom["tensor_line_tiles"],
        local_tiles,
        geom["log2_line"],  # the whole line's network (long_merge_split: its cross-core steps are exchanges)
        block_tile_rows,
        int(bool(descending)),
        CB_X_TILES,
        CB_POS_BASE,
        CB_WORK_KEYS_A,
        CB_WORK_KEYS_B,
        CB_WORK_POS_A,
        CB_WORK_POS_B,
        CB_VALUES_OUT,
        CB_INDICES_OUT,
        SLAB_TILES,
        geom["out_n"],
        int(geom["is_topk"]),
        *([0] * _LONG_COMPUTE_ARGS),  # long_line_sort's arguments: unused on the short regimes
        int(is_select),
        x_push_tiles,  # topk_select's chunk
        0,  # long_line_topk
        *dim_kind_compute_args(geom),
        *split_compute_args(split, sg["topk_tiles"] if split else 0),
        value_kind,
        int(io16),
    ]
    assert len(compute_ct) == _COMPUTE_ARGS

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    for core, first_unit, core_units, unit_step, tile_base, partners in assignment:
        reader_rt[core.x][core.y] = [x.buffer_address(), first_unit, core_units, unit_step, tile_base, *partners]
        writer_rt[core.x][core.y] = [
            values.buffer_address(),
            indices.buffer_address(),
            x.buffer_address(),
            first_unit,
            core_units,
            unit_step,
            tile_base,
        ]
        compute_rt[core.x][core.y] = [core_units, first_unit, unit_step, tile_base]

    defines = select_half_defines(geom) if is_select else []
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_reader.cpp"),
        defines=defines,
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_writer.cpp"),
        defines=defines,
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_compute.cpp"),
        defines=defines,
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            fp32_dest_acc_en=True,  # 32-bit DEST: keys and positions are raw 32-bit words
            # SyncHalf: 4 x 32-bit tiles per half = one slab; topk_select: SyncFull, 8 tiles = a line + its positions
            dst_full_sync_en=is_select,
        ),
    )
    semaphores = []
    if split:
        semaphores = [
            ttnn.SemaphoreDescriptor(id=SEM_PARTNER_BASE + b, core_ranges=all_cores, initial_value=0)
            for b in range(sg["partner_bits"])
        ]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=semaphores, cbs=cbs)


def select_half_defines(geom):
    """topk_select's half-tile-row units (Perf 2, moe_face_split): FACE_SPLIT, and per matrix the tile rows (tile
    columns on second_last) and the valid lines of the last one — a last tile row / column of <= 16 lines has no half 1
    (skipped on every RISC; its half 0 writes the whole output page). FS_DOWN: second_last (a half = faces h, 2 + h)."""
    if geom["dim_kind"] == "second_last":
        period, last_valid = geom["matrix_tile_cols"], geom["last_tile_cols"]
    else:
        period = geom["matrix_tile_rows"]
        last_valid = geom["matrix_rows"] - TILE * (geom["matrix_tile_rows"] - 1)
    defines = [("FACE_SPLIT", "1"), ("FS_PERIOD", str(period)), ("FS_LAST_VALID", str(last_valid))]
    if geom["dim_kind"] == "second_last":
        defines.append(("FS_DOWN", "1"))
    return defines


def split_compute_args(split, topk_tiles=0):
    """Compute compile-time args 38..42 (long_merge_split): the flag, the landing CBs, the step token CB, the topk
    tournament's run tiles (0: the merge-split sort)."""
    return [int(split), CB_SPLIT_LAND_KEYS, CB_SPLIT_LAND_POS, CB_SPLIT_SYNC, topk_tiles]


# ---------------------------------------------------------------------------
# long_line_sort (Refinement 2)
# ---------------------------------------------------------------------------
_LONG_COMPUTE_ARGS = 15  # compute compile-time args 17..31
_COMPUTE_ARGS = 17 + _LONG_COMPUTE_ARGS + 3 + 3 + 5 + 2  # + topk_select (32, 33), long_line_topk (34), dim kind
# (35..37), long_merge_split (38..42)


def _pow2_at_least(v):
    return max(SLAB_TILES, _next_pow2(max(1, v)))


def long_groups(shape, geom, grid_cores, slice_tiles, min_group):
    """Line split of a long path: `group` consecutive cores per line (ceil(line tiles / slice_tiles), clamped to
    [min_group, grid]), balanced contiguous slices [starts[j], starts[j + 1]) of the line's source tiles, and
    num_groups groups side by side taking the lines round-robin (dict)."""
    line_tiles = geom["tensor_line_tiles"]
    lines = prod(shape[:-1]) if len(shape) >= 2 else 1
    group = min(max(min_group, -(-line_tiles // slice_tiles)), grid_cores, line_tiles)
    return {
        "group": group,
        "starts": [j * line_tiles // group for j in range(group + 1)],
        "lines": lines,
        "num_groups": min(lines, grid_cores // group),
    }


def long_geometry(shape, geom, grid_cores):
    """Group size, slices and block sizes of a long_line_sort of `shape` along the last dim (dict)."""
    n = geom["n"]
    line_tiles = geom["tensor_line_tiles"]
    split = long_groups(shape, geom, grid_cores, LONG_SLICE_TILES, min_group=2)
    group, starts, lines = split["group"], split["starts"], split["lines"]
    slice_tiles = -(-line_tiles // group)  # the longest slice
    block_a = _pow2_at_least(-(-slice_tiles // TILE))  # dense tiles: 32 source rows per dense tile
    slice_elems = [min(TILE * starts[j + 1], n) - TILE * starts[j] for j in range(group)]
    assert min(slice_elems) >= LONG_SAMPLES, "every slice must hold LONG_SAMPLES distinct samples"
    # Sample pool (Refinement 8): every sorter sorts one slab block (the in-DEST block sort); a group whose samples
    # need more sorts them as two halves on two cores in parallel and picks the splitters by co-rank searches
    block_s = SLAB_TILES
    sorters = 1 if group * LONG_SAMPLES <= block_s * TILE * TILE else 2
    half = -(-group // sorters)  # ranks [0, half) -> sorter 0, [half, group) -> sorter rank half
    assert half * LONG_SAMPLES <= block_s * TILE * TILE, "at most two sorters' blocks of samples"
    # fill the sample block; a whole number of 16-B granules per core (its slot in the block is a NoC write)
    samples = min(LONG_SAMPLES_MAX, block_s * TILE * TILE // half, min(slice_elems)) // LONG_GRANULE * LONG_GRANULE
    assert samples >= LONG_SAMPLES
    assert group * max(slice_elems) < 1 << 32, "the reader steps sample ranks in 32 bits"
    # Bucket bound (regular sampling): core c holds at most (a_c + 1) ceil(m_c / s) elements of a bucket that holds
    # a_c of its samples, and every bucket holds exactly s samples: (s + group) ceil(m_max / s). Plus the lead (< 32)
    # and the gap slots before the pulled pieces (each lands congruent to its source mod 16 B: < 4 per piece).
    m_max = max(slice_elems)
    bound = (samples + group) * -(-m_max // samples) + (TILE - 1) + (LONG_GRANULE - 1) * group
    land_cap = _pow2_at_least(-(-bound // (TILE * TILE)))
    num_groups = split["num_groups"]
    return {
        "group": group,
        "starts": starts,
        "block_a": block_a,
        "block_s": block_s,
        "samples": samples,
        "sorters": sorters,
        "half": half if sorters == 2 else group,
        "land_cap": land_cap,
        "work_cap": max(block_a, block_s, land_cap),
        "lines": lines,
        "num_groups": num_groups,
    }


def _round_up(v, a):
    return -(-v // a) * a


def _long_cores(device, grid, num_cores):
    """The first num_cores of the grid in row-major order (groups = consecutive runs of cores; the multicast helper
    partitions its receivers the same way): logical coords, their CoreRangeSet, NoC x | y << 16 of each."""
    logical = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(num_cores)]
    ranges = []
    for y in range(-(-num_cores // grid.x)):
        x_end = min(grid.x, num_cores - y * grid.x) - 1
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(x_end, y)))
    noc_xy = []
    for core in logical:
        v = device.worker_core_from_logical_core(core)
        noc_xy.append(v.x | (v.y << 16))
    return logical, ttnn.CoreRangeSet(ranges), noc_xy


def _zero_units(shape, geom, out_line_tiles):
    """Output pages whose rows >= h_valid the long writers zero (the last tile row of every matrix; none when every
    output row is a line's): batch x out_line_tiles."""
    if geom["matrix_rows"] % TILE == 0:
        return 0
    return (prod(shape[:-2]) if len(shape) >= 2 else 1) * out_line_tiles


def _long_line_sort_descriptor(x, values, indices, shape, geom, descending, tile_bytes, value_kind):
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    lg = long_geometry(shape, geom, grid.x * grid.y)
    group = lg["group"]
    num_groups = lg["num_groups"]
    num_cores = group * num_groups

    # rank 0 of each group its coordinator
    logical, all_cores, noc_xy = _long_cores(device, grid, num_cores)

    # ---- scratch layout (bytes, 64-B aligned pieces) ----
    table_stride = _round_up(group + 1, LONG_GRANULE)
    split_stride = _round_up(group, LONG_GRANULE)
    table_off = 0
    split_off = _round_up(table_off + group * table_stride * 4, 64)
    stage_off = _round_up(split_off + 2 * split_stride * 4, 64)
    inbox_off = _round_up(stage_off + (2 * lg["samples"] + table_stride) * 4, 64)
    zero_off = _round_up(inbox_off + 2 * 2 * TILE * 4, 64)
    plan_off = _round_up(zero_off + tile_bytes, 64)  # the bucket's pull plan: 4 words per piece
    gate_off = _round_up(plan_off + group * 4 * 4, 64)  # the zero-row gate's 16-B multicast payload
    pull_off = gate_off + 64  # the bucket's published plan: claim word, publication word 16 B later (Perf 2)
    checkin_off = gate_off + 128  # Perf 2: the writer's check-in (WSTATE) and the reader's CLOSED word, 16 B apart
    scratch_bytes = checkin_off + 64

    block_a, block_s, land_cap, work_cap = lg["block_a"], lg["block_s"], lg["land_cap"], lg["work_cap"]
    cbs = [
        _cb(CB_X_TILES, SLAB_TILES * IN_DEPTH_SLABS, tile_bytes, all_cores),
        _cb(CB_WORK_KEYS_A, work_cap, tile_bytes, all_cores, aliases=(CB_WORK_KEYS_B,)),
        _cb(CB_WORK_POS_A, work_cap, tile_bytes, all_cores, aliases=(CB_WORK_POS_B,)),
        _cb(CB_RUN_KEYS, 2 * block_a, tile_bytes, all_cores),
        _cb(CB_RUN_POS, 2 * block_a, tile_bytes, all_cores),
        _cb(CB_LAND_KEYS, land_cap, tile_bytes, all_cores),
        _cb(CB_LAND_POS, land_cap, tile_bytes, all_cores),
        _cb(CB_SAMP_KEYS, block_s, tile_bytes, all_cores),
        _cb(CB_SAMP_POS, block_s, tile_bytes, all_cores),
        _cb(CB_SAMP_SORTED_KEYS, block_s, tile_bytes, all_cores),
        _cb(CB_SAMP_SORTED_POS, block_s, tile_bytes, all_cores),
        _cb(CB_CTRL, 1, CTRL_PAGE_BYTES, all_cores),
        _cb(CB_SENTINEL, 2, tile_bytes, all_cores),
        _cb(CB_VALUES_OUT, land_cap, tile_bytes, all_cores),
        _cb(CB_INDICES_OUT, land_cap, tile_bytes, all_cores),
        _cb(CB_NAN_FETCH, NAN_FETCH_SLOTS + 1, NAN_FETCH_ROW_BYTES, all_cores),
        _cb(CB_WCTRL, 1, CTRL_PAGE_BYTES, all_cores),
        _cb(CB_SCRATCH, 1, scratch_bytes, all_cores),
    ]
    if LONG_SORT_SPLIT_READS:
        # one go per slab; one done per dense tile of it (the reader pushes each dense tile once both halves landed)
        cbs += [
            _cb(CB_HALF_GO, 1, CTRL_PAGE_BYTES, all_cores),
            _cb(CB_HALF_DONE, SLAB_TILES, CTRL_PAGE_BYTES, all_cores),
        ]
    split_ct = [int(LONG_SORT_SPLIT_READS), CB_HALF_GO, CB_HALF_DONE]
    if lg["sorters"] == 2:
        cbs.append(_cb(CB_POOL, 1, 2 * 2 * block_s * tile_bytes, all_cores))
    if LONG_SORT_WRITER_ASSIST:
        cbs += [_cb(cb, 1, CTRL_PAGE_BYTES, all_cores) for cb in (CB_TASK, CB_TASK_DONE)]
    if LONG_SORT_READER_INDEX_ROWS:
        cbs += [_cb(cb, 1, CTRL_PAGE_BYTES, all_cores) for cb in (CB_WTASK, CB_WTASK_DONE)]
    index_rows_ct = [int(LONG_SORT_READER_INDEX_ROWS), CB_WTASK, CB_WTASK_DONE]
    assist_ct = [int(LONG_SORT_WRITER_ASSIST), CB_TASK, CB_TASK_DONE]
    # topk with k > TOPK_RUN takes this sort and writes the first ceil(k/32) output tiles of every line
    zero_units = _zero_units(shape, geom, -(-geom["out_n"] // TILE))
    # zero-row gate: only a program with zero rows to write (every line's tile row partial) waits for the loads
    zero_gate = int(zero_units > 0)
    cbs.append(_cb(CB_ZERO_GO, 1, CTRL_PAGE_BYTES, all_cores))
    # Perf 2 (hftopp_exchange): the run restaged rank-linear (keys, positions) x 2 round parities, block_a tiles each
    cbs.append(_cb(CB_RUN_LIN, 4 * block_a, tile_bytes, all_cores))
    l1_bytes = sum(cb.total_size for cb in cbs)
    if l1_bytes > LONG_L1_BUDGET_BYTES:
        raise ValueError(
            f"aten_sort: a line of {geom['n']} elements needs {l1_bytes} B of L1 per core on {group} cores "
            f"(budget {LONG_L1_BUDGET_BYTES} B)"
        )

    matrix_rows = geom["matrix_rows"]

    reader_ct = [
        geom["tensor_line_tiles"],
        geom["n"],
        matrix_rows,
        geom["matrix_tile_rows"],
        int(bool(descending)),
        group,
        lg["samples"],
        block_a,
        block_s,
        land_cap,
        CB_X_TILES,
        CB_RUN_KEYS,
        CB_RUN_POS,
        CB_LAND_KEYS,
        CB_LAND_POS,
        CB_SAMP_KEYS,
        CB_SAMP_POS,
        CB_SAMP_SORTED_KEYS,
        CB_SAMP_SORTED_POS,
        CB_CTRL,
        CB_WCTRL,
        CB_SENTINEL,
        CB_SCRATCH,
        table_off,
        table_stride,
        split_off,
        split_stride,
        stage_off,
        SEM_SAMPLES,
        SEM_TABLE,
        value_kind,
        *split_ct,
        lg["sorters"],
        lg["half"],
        CB_POOL,
        SEM_POOL,
        SEM_SPLITTERS,
        *assist_ct,
        plan_off,
        zero_gate,
        CB_ZERO_GO,
        SEM_LOADED,
        gate_off,
        pull_off,
        zero_off,
        -(-geom["out_n"] // TILE),
        *index_rows_ct,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(values).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(indices).get_compile_time_args())
    writer_ct = [
        geom["tensor_line_tiles"],
        geom["n"],
        matrix_rows,
        geom["matrix_tile_rows"],
        int(bool(descending)),
        group,
        NAN_FETCH_SLOTS,
        land_cap,
        CB_VALUES_OUT,
        CB_INDICES_OUT,
        CB_NAN_FETCH,
        CB_WCTRL,
        CB_SCRATCH,
        inbox_off,
        zero_off,
        SEM_TAIL,
        geom["out_n"],
        value_kind,
        *split_ct,
        block_a,
        *assist_ct,
        zero_gate,
        CB_ZERO_GO,
        gate_off + 16,  # the zero-row frontier words (ZFRONT; ZBACK 16 B later)
        *index_rows_ct,
        pull_off,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(values).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(indices).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    compute_ct = [
        geom["n"],
        geom["tensor_line_tiles"],
        geom["line_tiles_padded"],
        geom["log2_line"],
        1,  # block_tile_rows (short regimes only)
        int(bool(descending)),
        CB_X_TILES,
        CB_X_TILES,  # cb_pos_base (short regimes only)
        CB_WORK_KEYS_A,
        CB_WORK_KEYS_B,
        CB_WORK_POS_A,
        CB_WORK_POS_B,
        CB_VALUES_OUT,
        CB_INDICES_OUT,
        SLAB_TILES,
        geom["out_n"],
        0,  # is_topk
        1,  # is_long
        block_a,
        block_s,
        work_cap,
        land_cap,
        CB_RUN_KEYS,
        CB_RUN_POS,
        CB_LAND_KEYS,
        CB_LAND_POS,
        CB_SAMP_KEYS,
        CB_SAMP_POS,
        CB_SAMP_SORTED_KEYS,
        CB_SAMP_SORTED_POS,
        CB_CTRL,
        CB_SENTINEL,
        0,  # topk_select
        1,  # topk_select's chunk
        0,  # long_line_topk
        *dim_kind_compute_args(geom),
        *split_compute_args(False),
        value_kind,
        0,  # io16: the long paths' blocks are 32-bit (bfloat16 widened / narrowed by the dataflow RISCs)
    ]
    assert len(compute_ct) == _COMPUTE_ARGS

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    starts = lg["starts"]
    lines = lg["lines"]
    for i, core in enumerate(logical):
        grp, rank = divmod(i, group)
        rounds = (lines - grp + num_groups - 1) // num_groups
        t0, t1 = starts[rank], starts[rank + 1]
        peers = noc_xy[grp * group : (grp + 1) * group]
        right = noc_xy[i + 1] if rank + 1 < group else 0
        z0, z1 = i * zero_units // num_cores, (i + 1) * zero_units // num_cores
        reader_rt[core.x][core.y] = [
            x.buffer_address(),
            rank,
            rounds,
            grp,
            num_groups,
            t0,
            t1,
            values.buffer_address(),
            indices.buffer_address(),
            z0,
            z1,
            *peers,
        ]
        writer_rt[core.x][core.y] = [
            values.buffer_address(),
            indices.buffer_address(),
            x.buffer_address(),
            rank,
            rounds,
            z0,
            z1,
            right,
            grp,
            num_groups,
            t0,
            t1,
        ]
        pos2_end = 2 * min(TILE * t1, geom["n"])
        sorts = rank == 0 or (lg["sorters"] == 2 and rank == lg["half"])  # sorts (a half of) the samples
        compute_rt[core.x][core.y] = [rounds, int(sorts), 2 * TILE * t0, pos2_end]

    # Perf 2 (hftopp_exchange): the linear run copies' CB and the check-in words (kernel defines)
    long_sort_defines = [
        ("LS_CB_LIN", str(CB_RUN_LIN)),
        ("LS_CHECKIN_OFF", str(checkin_off)),
        ("LS_SEM_PULLED", str(SEM_PULLED)),
    ]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_long_reader.cpp"),
        defines=long_sort_defines,
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_long_writer.cpp"),
        defines=long_sort_defines,
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=False),
    )
    semaphores = [
        ttnn.SemaphoreDescriptor(id=sem, core_ranges=all_cores, initial_value=0)
        for sem in (SEM_SAMPLES, SEM_TABLE, SEM_TAIL, SEM_POOL, SEM_SPLITTERS, SEM_LOADED, SEM_PULLED)
    ]
    descriptor = ttnn.ProgramDescriptor(semaphores=semaphores, cbs=cbs)
    # Coordinator (rank 0) -> its group: the splitters, then the count table, every round.
    mcast = ttnn.Mcast(
        device,
        ttnn.McastConfig(),
        all_cores,
        group,
        ttnn.McastFixedSenderConfig(sender_index=0),
        ttnn.McastCoreOrder.RowMajor,
    )
    mcast.attach(descriptor, "mcast", [reader], SEM_MCAST_BASE)
    descriptor.kernels = [reader, writer, compute]
    return descriptor


# ---------------------------------------------------------------------------
# dense_row (Perf 2, short_lines_split)
# ---------------------------------------------------------------------------
def _dense_row_descriptor(x, values, indices, shape, geom, descending, tile_bytes, value_kind):
    """dense_row: one core per line (lines round-robin over the grid), the line's valid row packed into ONE dense slab,
    sorted + restored in one DEST residency (the long compute's one-slab block sort, DENSE_ROW), written by the long
    writer with a group of 1 (no lead / tail, no assist, no zero-row gate); the last round's indices rows by the reader.
    Output CBs double-buffered (compute sorts line i + 1 while the writer writes line i)."""
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    grid_cores = grid.x * grid.y
    n = geom["n"]
    assert n <= DENSE_ROW_MAX_LINE
    lines = prod(shape[:-1]) if len(shape) >= 2 else 1
    num_cores = min(lines, grid_cores)
    logical, all_cores, _ = _long_cores(device, grid, num_cores)
    block = SLAB_TILES  # T_A = land_cap = one slab
    out_line_tiles = -(-geom["out_n"] // TILE)
    zero_units = _zero_units(shape, geom, out_line_tiles)
    # cb_scratch: the writer's inbox (unused with a group of 1) and zero tile; the long writer's frontier / pull /
    # check-in words are compiled in but unused (no zero-row gate, no writer assist)
    inbox_off = 0
    zero_off = _round_up(inbox_off + 2 * 2 * TILE * 4, 64)
    zfront_off = zero_off + tile_bytes
    pull_off = zfront_off + 64
    checkin_off = pull_off + 64
    scratch_bytes = checkin_off + 64
    split_reads = int(LONG_SORT_SPLIT_READS)
    cbs = [
        _cb(CB_X_TILES, SLAB_TILES * IN_DEPTH_SLABS, tile_bytes, all_cores),
        _cb(CB_WORK_KEYS_A, block, tile_bytes, all_cores, aliases=(CB_WORK_KEYS_B,)),
        _cb(CB_WORK_POS_A, block, tile_bytes, all_cores, aliases=(CB_WORK_POS_B,)),
        _cb(CB_SENTINEL, 2, tile_bytes, all_cores),
        _cb(CB_VALUES_OUT, 2 * block, tile_bytes, all_cores),
        _cb(CB_INDICES_OUT, 2 * block, tile_bytes, all_cores),
        _cb(CB_NAN_FETCH, NAN_FETCH_SLOTS + 1, NAN_FETCH_ROW_BYTES, all_cores),
        _cb(CB_WCTRL, 2, CTRL_PAGE_BYTES, all_cores),
        _cb(CB_SCRATCH, 1, scratch_bytes, all_cores),
        _cb(CB_HALF_GO, 1, CTRL_PAGE_BYTES, all_cores),
        _cb(CB_HALF_DONE, SLAB_TILES, CTRL_PAGE_BYTES, all_cores),
        _cb(CB_WTASK, 1, CTRL_PAGE_BYTES, all_cores),
        _cb(CB_WTASK_DONE, 1, CTRL_PAGE_BYTES, all_cores),
    ]
    reader_ct = [
        geom["tensor_line_tiles"],
        n,
        geom["matrix_rows"],
        geom["matrix_tile_rows"],
        block,
        CB_X_TILES,
        CB_WCTRL,
        value_kind,
        split_reads,
        CB_HALF_GO,
        CB_HALF_DONE,
        1,  # the last round's indices rows on this RISC
        CB_WTASK,
        CB_WTASK_DONE,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(indices).get_compile_time_args())
    writer_ct = [
        geom["tensor_line_tiles"],
        n,
        geom["matrix_rows"],
        geom["matrix_tile_rows"],
        int(bool(descending)),
        1,  # group
        NAN_FETCH_SLOTS,
        block,
        CB_VALUES_OUT,
        CB_INDICES_OUT,
        CB_NAN_FETCH,
        CB_WCTRL,
        CB_SCRATCH,
        inbox_off,
        zero_off,
        SEM_TAIL,
        geom["out_n"],
        value_kind,
        split_reads,
        CB_HALF_GO,
        CB_HALF_DONE,
        block,
        0,  # no writer assist
        CB_TASK,
        CB_TASK_DONE,
        0,  # no zero-row gate
        CB_ZERO_GO,
        zfront_off,
        1,  # the reader writes the last round's indices rows
        CB_WTASK,
        CB_WTASK_DONE,
        pull_off,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(values).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(indices).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    compute_ct = [
        n,
        geom["tensor_line_tiles"],
        geom["line_tiles_padded"],
        geom["log2_line"],
        1,  # block_tile_rows (short regimes only)
        int(bool(descending)),
        CB_X_TILES,
        CB_X_TILES,  # cb_pos_base (short regimes only)
        CB_WORK_KEYS_A,
        CB_WORK_KEYS_B,
        CB_WORK_POS_A,
        CB_WORK_POS_B,
        CB_VALUES_OUT,
        CB_INDICES_OUT,
        SLAB_TILES,
        geom["out_n"],
        0,  # is_topk (the writer emits ranks < out_n)
        1,  # is_long
        block,  # T_A, T_S, work_cap, land_cap
        block,
        block,
        block,
        CB_RUN_KEYS,
        CB_RUN_POS,
        CB_LAND_KEYS,
        CB_LAND_POS,
        CB_SAMP_KEYS,
        CB_SAMP_POS,
        CB_SAMP_SORTED_KEYS,
        CB_SAMP_SORTED_POS,
        CB_CTRL,
        CB_SENTINEL,
        0,  # topk_select
        1,  # topk_select's chunk
        0,  # long_line_topk
        *dim_kind_compute_args(geom),
        *split_compute_args(False),
        value_kind,
        0,  # io16: 32-bit blocks (bfloat16 widened / narrowed by the dataflow RISCs)
    ]
    assert len(compute_ct) == _COMPUTE_ARGS
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    for i, core in enumerate(logical):
        rounds = (lines - i + num_cores - 1) // num_cores
        z0, z1 = i * zero_units // num_cores, (i + 1) * zero_units // num_cores
        reader_rt[core.x][core.y] = [x.buffer_address(), rounds, i, num_cores, indices.buffer_address()]
        writer_rt[core.x][core.y] = [
            values.buffer_address(),
            indices.buffer_address(),
            x.buffer_address(),
            0,  # rank
            rounds,
            z0,
            z1,
            0,  # no right neighbour
            i,  # first line
            num_cores,  # line stride
            0,  # the slice: the whole line
            geom["tensor_line_tiles"],
        ]
        compute_rt[core.x][core.y] = [rounds, 0, 0, 2 * n]
    long_sort_defines = [("LS_CB_LIN", str(CB_RUN_LIN)), ("LS_CHECKIN_OFF", str(checkin_off))]  # compiled, unused
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_dense_row_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_long_writer.cpp"),
        defines=long_sort_defines,
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_compute.cpp"),
        defines=[("DENSE_ROW", "1")],
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=False),
    )
    semaphores = [ttnn.SemaphoreDescriptor(id=SEM_TAIL, core_ranges=all_cores, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=semaphores, cbs=cbs)


# ---------------------------------------------------------------------------
# long_line_topk (Refinement 4)
# ---------------------------------------------------------------------------
def long_topk_geometry(shape, geom, grid_cores):
    """Line split, slabs and scratch layout of a long_line_topk (k <= TOPK_RUN) along the last dim (dict)."""
    split = long_groups(shape, geom, grid_cores, LONG_TOPK_SLICE_TILES, min_group=1)
    group, starts = split["group"], split["starts"]
    slab_source_tiles = SLAB_TILES * TILE  # dense rows per slab: one source tile each
    k = geom["out_n"]
    run_stride = _round_up(k, LONG_GRANULE)  # words per array of a run slot (16-B NoC granules)
    slot_bytes = 2 * run_stride * 4  # keys, then positions
    out_ranks = _round_up(k, TILE)
    # cb_scratch (raw L1, the same address on every core): the landing area and its arrival tags (written by the
    # group's readers, read by the collector's writer), the reader's two staging runs, the output row, a zero tile.
    # (The worker's loser tree and the collector's running first k live in each RISC's local memory.)
    # Arrivals: 2 x group tag words, 2 ticket counters (one per round parity) and each core's atomic return word.
    # Perf 2 (hftopk_tail): the collector core's co-collector area (its reader RISC's sorted k best heads of the odd
    # tickets: published / count / consumed flags, three arrays of k, the two RISCs' ceil(k/2)-th head keys per parity).
    land_off = 0
    tags_off = _round_up(land_off + 2 * group * slot_bytes, 64)
    tickets_off = _round_up(tags_off + 2 * group * 4 * 2, 16)
    ret_off = tickets_off + 16 * 2
    stage_off = _round_up(ret_off + 16 * 2, 64)
    co_off = _round_up(stage_off + 2 * slot_bytes, 64)
    out_off = _round_up(co_off + 16 + 12 * k + 16, 64)
    zero_off = _round_up(out_off + 2 * out_ranks * 4, 64)
    return {
        **split,
        "slabs": [-(-(starts[j + 1] - starts[j]) // slab_source_tiles) for j in range(group)],
        "run_stride": run_stride,
        "land_off": land_off,
        "tags_off": tags_off,
        "tickets_off": tickets_off,
        "ret_off": ret_off,
        "stage_off": stage_off,
        "co_off": co_off,
        "out_off": out_off,
        "zero_off": zero_off,
        "scratch_bytes": zero_off + ttnn.tile_size(WORD_FORMAT),
    }


def _long_line_topk_descriptor(x, values, indices, shape, geom, descending, tile_bytes, value_kind):
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    grid_cores = grid.x * grid.y
    lt = long_topk_geometry(shape, geom, grid_cores)
    group, num_groups, lines, starts = lt["group"], lt["num_groups"], lt["lines"], lt["starts"]
    k = geom["out_n"]
    # Perf 2 (hftopk_tail; perf_experiments/hftopk_tail, hf_topk 26.3 -> 22.2 us). The collector keeps the k best run
    # heads sorted and walks them (TK_WALK) and, when the grid has the core, a dedicated collector core per group (rank
    # 0, no slice: its writer RISC takes the even tickets, its reader RISC the odd ones; TK_COLLECTOR_CORE). Carve-outs,
    # measured: with fewer runs than k (group < k) the walk degenerates into a 2-way merge per run (llama_topk_50, G = 16
    # < k = 50: +10.3 %), so the loser-tree collector stays there; the collector core only where it does not add a round
    # ((32, 20480) k 8: +3.9 % when it did).
    walk = group >= k
    dedc = walk and group + 1 <= grid_cores
    if dedc:
        rounds_of = lambda cores_per_group: -(-lines // min(lines, grid_cores // cores_per_group))  # noqa: E731
        dedc = rounds_of(group + 1) <= rounds_of(group)
    cpg = group + 1 if dedc else group  # cores per group
    if dedc:
        num_groups = min(lines, grid_cores // cpg)
    num_cores = cpg * num_groups
    # rank 0 of each group its collector (with TK_COLLECTOR_CORE a core of its own, the slices on ranks 1..group)
    logical, all_cores, noc_xy = _long_cores(device, grid, num_cores)

    cbs = [
        _cb(CB_X_TILES, SLAB_TILES * IN_DEPTH_SLABS, tile_bytes, all_cores),
        _cb(CB_RUN_KEYS, SLAB_TILES * RUN_DEPTH_SLABS, tile_bytes, all_cores),
        _cb(CB_RUN_POS, SLAB_TILES * RUN_DEPTH_SLABS, tile_bytes, all_cores),
        _cb(CB_NAN_FETCH, NAN_FETCH_SLOTS + 1, NAN_FETCH_ROW_BYTES, all_cores),
        _cb(CB_SCRATCH, 1, lt["scratch_bytes"], all_cores),
    ]
    if LONG_TOPK_SPLIT_READS:
        # one go per slab; one done per dense tile of it (the reader pushes each dense tile once both halves landed)
        cbs += [
            _cb(CB_HALF_GO, 1, CTRL_PAGE_BYTES, all_cores),
            _cb(CB_HALF_DONE, SLAB_TILES, CTRL_PAGE_BYTES, all_cores),
        ]
    split_ct = [int(LONG_TOPK_SPLIT_READS), CB_HALF_GO, CB_HALF_DONE]
    out_line_tiles = -(-geom["out_n"] // TILE)
    zero_units = _zero_units(shape, geom, out_line_tiles)

    common_ct = [
        geom["tensor_line_tiles"],
        geom["n"],
        geom["matrix_rows"],
        geom["matrix_tile_rows"],
        int(bool(descending)),
        group,
        geom["out_n"],
        lt["run_stride"],
    ]
    reader_ct = common_ct + [
        CB_X_TILES,
        CB_RUN_KEYS,
        CB_RUN_POS,
        CB_SCRATCH,
        lt["land_off"],
        lt["stage_off"],
        lt["tags_off"],
        lt["tickets_off"],
        lt["ret_off"],
        SEM_FREE,
        *split_ct,
        value_kind,
    ]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer_ct = common_ct + [
        NAN_FETCH_SLOTS,
        CB_NAN_FETCH,
        CB_SCRATCH,
        lt["land_off"],
        lt["tags_off"],
        lt["tickets_off"],
        lt["out_off"],
        lt["zero_off"],
        SEM_FREE,
        *split_ct,
        value_kind,
    ]
    writer_ct.extend(ttnn.TensorAccessorArgs(values).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(indices).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    compute_ct = [
        geom["n"],
        geom["tensor_line_tiles"],
        geom["line_tiles_padded"],
        geom["log2_line"],
        1,  # block_tile_rows (short regimes only)
        int(bool(descending)),
        CB_X_TILES,
        CB_X_TILES,  # cb_pos_base (short regimes only)
        CB_WORK_KEYS_A,  # work area (long_line_sort only; not allocated)
        CB_WORK_KEYS_B,
        CB_WORK_POS_A,
        CB_WORK_POS_B,
        CB_RUN_KEYS,  # cb_values_out / cb_indices_out (long_line_sort only)
        CB_RUN_POS,
        SLAB_TILES,
        geom["out_n"],
        1,  # is_topk
        1,  # is_long
        SLAB_TILES,  # long_line_sort's block sizes: unused here
        SLAB_TILES,
        SLAB_TILES,
        SLAB_TILES,
        CB_RUN_KEYS,
        CB_RUN_POS,
        CB_RUN_KEYS,  # long_line_sort's landing / sample / control CBs: unused here
        CB_RUN_POS,
        CB_RUN_KEYS,
        CB_RUN_POS,
        CB_RUN_KEYS,
        CB_RUN_POS,
        CB_RUN_KEYS,
        CB_RUN_KEYS,
        0,  # topk_select
        1,  # topk_select's chunk
        1,  # long_line_topk
        *dim_kind_compute_args(geom),
        *split_compute_args(False),
        value_kind,
        0,  # io16: the long paths' blocks are 32-bit (bfloat16 widened / narrowed by the dataflow RISCs)
    ]
    assert len(compute_ct) == _COMPUTE_ARGS

    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    for i, core in enumerate(logical):
        grp, rank = divmod(i, cpg)
        rounds = (lines - grp + num_groups - 1) // num_groups
        peers = noc_xy[grp * cpg : (grp + 1) * cpg]
        if dedc:
            # rank 0: the collector (no slice); rank w + 1: worker slice w; the writer's peers = the group's workers
            t0, t1 = (0, 0) if rank == 0 else (starts[rank - 1], starts[rank])
            wpeers = peers[1:]
            slabs = 0 if rank == 0 else lt["slabs"][rank - 1]
        else:
            t0, t1 = starts[rank], starts[rank + 1]
            wpeers = peers
            slabs = lt["slabs"][rank]
        reader_rt[core.x][core.y] = [x.buffer_address(), rank, rounds, grp, num_groups, t0, t1, peers[0]]
        z0, z1 = i * zero_units // num_cores, (i + 1) * zero_units // num_cores
        writer_rt[core.x][core.y] = [
            values.buffer_address(),
            indices.buffer_address(),
            x.buffer_address(),
            rank,
            rounds,
            grp,
            num_groups,
            z0,
            z1,
            t0,
            t1,
            *wpeers,
        ]
        pos2_end = 2 * min(TILE * t1, geom["n"])
        compute_rt[core.x][core.y] = [rounds, int(rank == 0), 2 * TILE * t0, pos2_end, slabs]

    defines = []
    if walk:
        defines.append(("TK_WALK", "1"))
    if dedc:
        defines += [("TK_COLLECTOR_CORE", "1"), ("TK_CO_OFF", str(lt["co_off"]))]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_long_topk_reader.cpp"),
        defines=defines,
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_long_topk_writer.cpp"),
        defines=defines,
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_sort_compute.cpp"),
        defines=defines,
        core_ranges=all_cores,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=True, dst_full_sync_en=False),
    )
    semaphores = [ttnn.SemaphoreDescriptor(id=SEM_FREE, core_ranges=all_cores, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=semaphores, cbs=cbs)
