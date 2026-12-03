# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_to_layout program descriptor: TILE <-> ROW_MAJOR.

Seven regimes, each its own program. Every TILE <-> ROW_MAJOR reorder of more than one tile
column runs on the Tensix (unpack, MOVA2D, pack-untilize / unpack-tilize, pack). A bf16 tensor is
moved through UInt16 CBs: the Tensix then carries its bytes as 16-bit integers, the only datapath on
which -0.0, subnormals and NaN payloads come out bit-identical (a Float16_b view turns -0.0 and
subnormals into +0 and NaN into +-inf, whatever the Src zero flag).

    staged_reorder   (R1): bf16, interleaved: live face-row prefixes -> cb_tile_window -> unpack +
                           pack-untilize -> cb_row_block tile pages -> one write per live row segment.

The one-tile-column bf16 regimes are a reader (NCRISC, NoC0) and a writer (BRISC, NoC1) only:

    face_direct      (R2): one tile column with W <= 16: faces 0/2 prefixes -> cb_left_faces
                           -> one write of 2*W bytes per row straight from its face row.
    same_bank_slot_writes (R7): R2 whose 2*W-byte row is shorter than its aligned page slot: the
                           writer copies each row into its slot of a per-bank image (pages p,
                           p+B, p+2B... of a bank are consecutive slots) and writes each bank's
                           run of slots in one write, alignment gaps included.

A bfloat8_b input is a value conversion on the same untilize pipeline as R1:

    packer_untilize  (R3): whole bfp8 tiles -> cb_tile_window -> unpack + pack-untilize to bf16
                           -> cb_row_block tile pages -> one write per live row segment. The
                           packer renders NaN datums as +-inf, so the reader marks them on
                           cb_nan_marks and the writer stores the host's NaN (0xFFFF) over them.
    sharded_in_place (R4): R3 with cb_tile_window backed on the resident shard (zero-copy); the
                           core assignment and the block are the caller's shard.

A ROW_MAJOR bfloat16 input lands its row segments in cb_row_stage as 32-row tile-rows; compute
tilizes them into cb_tile_block and the writer writes whole tiles:

    row_major_to_tile (R5): bfloat16 output. Both CBs are declared UInt16: the unpacker, MOVA2D and
                           packer then move the bf16 bytes as 16-bit integers, so every bf16 pattern
                           survives (a Float16_b view turns -0.0 and subnormals into +0 and NaN into
                           +-inf, whatever the Src zero flag).
    packer_tilize    (R6): bfloat8_b output: the reader zeroes the group tails past a row's end
                           (W % 16 != 0); the packer's rounding is bfp8_pack_precise_for.

Interleaved work unit: one tile of the flattened (tile_row, tile_col) space, split over the grid
in contiguous row-major tile ranges. Blocks are rectangles cut from a core's range (or its shard)
by the walks in kernels/g6_to_layout_block_walk.hpp. Every CB size and kernel arg derives from the
knobs below.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# Block and buffer-depth knobs (single source of truth).
ROW_DEPTH = 2  # blocks resident in cb_row_block / cb_left_faces / cb_tile_block
# R7: blocks whose face reads are on the wire (one trid each) while the reader builds its share of
# the oldest landed block, and the most it issues when the next block has still not landed after the
# build (equal: no adaptive read-ahead).
SLOT_READ_DEPTH = 1
SLOT_READ_DEPTH_MAX = 1
# R7 bank_stagger: each core starts every block's reads at the input bank of its own (x + y), not at the
# block's first tile.
SLOT_READ_STAGGER = False
# R7 cb_left_faces / cb_slot_image depths. Besides the blocks in flight, cb_left_faces holds the block
# the reader builds and the block k - 1 the writer still builds; the image ring holds k - 2 (still
# draining), k - 1 and k. Below that the two halves of consecutive blocks serialize.
SLOT_FACES_DEPTH = SLOT_READ_DEPTH_MAX + 2
SLOT_IMAGE_DEPTH = 3
# R7: eighths of each block's rows the reader moves into the slot image with RISC loads/stores (while
# the next block's reads are in flight); the writer moves the rest, with self-aimed NoC reads when
# WRITER_SLOT_NOC_COPIES (the two RISCs' loads/stores share one path into L1, so RISC copies on both
# do not add up), else RISC loads/stores. 0: the writer builds the whole image.
READER_SLOT_EIGHTHS = 5
WRITER_SLOT_NOC_COPIES = True
TILE_BLOCK_DEPTH = 2  # R1/R3 blocks in cb_tile_window, R5/R6 blocks in cb_row_stage (reader -> compute)
# cb_nan_marks holds one page per tile-row; the reader can run TILE_BLOCK_DEPTH + ROW_DEPTH blocks ahead
# of the writer.
NAN_MARKS_DEPTH = TILE_BLOCK_DEPTH + ROW_DEPTH
# Target blocks per core of the tile-range regimes (R2, R3, R5, R6, and R1's bank-run blocks); sets
# block_rows_tiles below its L1 cap so pipeline fill/drain stays near 1/17 of a core's run. Every
# production R3/R5/R6 cell has at most 16 whole tile-rows per core, so its block is one tile-row at any
# value >= 16.
PIPELINE_BLOCKS_PER_CORE = 16
# R1 (staged_reorder) block: a tile-row wider than the column cap is cut into the fewest equal column
# blocks (so no short leftover block), one tile-row tall. Cap R1_BLOCK_COLS (1024-B row segments), or
# R1_BLOCK_COLS_LARGE_CORE (512 B) on a core with at least R1_LARGE_CORE_TILES tiles. Full-row blocks
# written row by row (bank-run K = 1) are one tile-row tall; with bank runs (K > 1) they keep the
# PIPELINE_BLOCKS_PER_CORE height, at least K / 4 tile-rows (a K = 8 pair). R1 is bound by the board's
# mixed read + write DRAM rate: with per-row writes a small block keeps each core's reads and row writes
# finely interleaved and leaves no write-only tail (with 16 blocks per core the reads ended ~74 us
# before the writes on c304). Perf 2, same process, device kernel ns, op before ->
# after (stock):
#   c304 [1,1024,2048,128]  38x4 -> 1x4: 2,687,186 -> 2,505,710 (2,649,495)
#   c1978 [16,4096,2560]    2x80 -> 1x8: 1,605,507 -> 1,471,230 (1,595,271)
#   c1987 [16,1024,2560]    1x80 -> 1x16:  410,772 ->   368,402 (409,733)
#   c2031 [1,4096,2560]     1x80 -> 1x16:  104,669 ->    96,638 (105,881)
# Measured against: 2, 4, 8, ... tile-rows per block (monotone: fewer is faster), 1x40 / 1x20 columns
# (slower than 1x16 / 1x8), 256-B row segments (1x4 on c1978: back to 1,602,341; half-width blocks on
# c276/c295: +2.5% / +10%), the cap 8 on cores under 512 tiles (c2031 +3.7%, c1984 / c1995 +1.8%),
# the cap 16 on c1978 / c1981 (+1%), tile-window / row-block depths 1..4 (flat or slower), and a trid
# read-ahead of 1-2 blocks in the reader (flat to +2%).
R1_BLOCK_COLS = 16
R1_BLOCK_COLS_LARGE_CORE = 8
R1_LARGE_CORE_TILES = 512
# R1 with an interleaved DRAM output and full-row blocks of one-page rows: the untilize packs each
# tile-row in bank-run order (kernels/g6_to_layout_untilize_compute.cpp) and the writer sends each run of
# K consecutive slots of one bank (pages p, p + 8, ..., p + 8 (K - 1)) in one NoC write
# (kernels/g6_to_layout_bank_runs.hpp). K = BANK_RUN_SLOTS, halved while a run exceeds
# BANK_RUN_MAX_BYTES; K = 8 packs tile-rows in pairs. Perf 2, device kernel ns,
# same process: writes alone on c304 2,115,572 per row, 1,774,466 in 1 KB runs, 1,728,267 in 2 KB runs;
# whole op (stock) c304 (256-B rows) 2,684,835 -> 2,375,150 (2,640,786), c305 (128-B rows, K = 8)
# 1,563,849 -> 1,181,416 (1,673,011), c297 (64-B rows) 16,599 -> 10,527 (17,198). With reads in flight
# 1 KB runs beat 2 KB ones (c304 2,445,295 at K = 8; c300 156,603 at K = 4 vs 150,527 at K = 2), and
# runs of 10-20 KB lost on c1978 (+4.7 / +12.2%), so rows over 512 B keep per-row writes. With bank runs
# the PIPELINE_BLOCKS_PER_CORE height beat one-tile-row blocks (c304 2,374,976 vs 2,415,517; c305
# 1,185,639 vs 1,233,990; c300 150,361 vs 153,044), and a K = 8 pair beat one tile-row (c273 4,186 ->
# 3,530).
BANK_RUN_SLOTS = 8
BANK_RUN_MAX_BYTES = 1024
# R7's blocks per core. Its per-block fixed cost is two handshakes and one flush, while a smaller block
# smooths each core's DRAM write bursts against the reads and shortens fill/drain. Measured on cases
# 308 / 286 (us): 16 -> 1242 / 289, 64 -> 1144 / 275, 128 -> 1126 / 269, 256 -> 1132 / 273,
# 600 -> 1121 / 318 (286 then moves one tile per block).
SLOT_PIPELINE_BLOCKS_PER_CORE = 128
# Untilize regimes with every image shorter than one tile-row (H < 32): a row costs one write per block
# whatever the block's width, so narrower blocks cost the writer nothing and let the untilize of one
# block overlap the reads of the next. c294 [1,131072]: 20.7 us at the core's whole span, 18.8 at 8.
SHORT_IMAGE_BLOCK_COLS = 8
# ROW_MAJOR -> TILE with every image shorter than one tile-row: column cap of a block (None: the core's
# whole span, one block). A cap lets a core's first tiles go out while it tilizes the rest, but every
# extra block repays the handshakes: Refinement 5, c2022 [8,1,1536] (no NoC split) 3,864 -> 4,205 ns at
# a cap of 1, c1989 flat. Parked at None.
TO_TILE_SHORT_IMAGE_BLOCK_COLS = None
# Grid-wide bytes per cycle of row reads from L1 banks above which the reads congest and collapse
# (measured: 256-B rows on 110 cores gain from a ~30-cycle issue, 512-B rows lose 30% at that rate);
# an L1 source spaces each core's row reads to stay under it (kernels/g6_to_layout_row_issue.hpp).
L1_ROW_READ_GRID_BYTES_PER_CYCLE = 780
# Reader / writer NoCs swapped on part of the grid (a NoC split), so the grid's all-to-all row and tile
# traffic is spread over both NoCs instead of every read on NoC0 and every write on NoC1. Which cores swap
# is a split pattern over logical (x, y):
#   NOC_SPLIT_CHECKERBOARD ("xy"): x + y odd (Perf 1, us: c37 6.50 -> 4.77, c29 3.66 -> 3.23, c272 16.2 ->
#     10.0, c296 58.0 -> 38.3, c301 102 -> 90; c49 15.5 -> 17.4). The rule of the bfp8 regimes, of the
#     ROW_MAJOR -> TILE programs not named below, and the measured best there: an east-half swap / column
#     parity were slower on c38 (+24% / +109%), c30 (+32% / +9%), c296 (+12% / +6%), c272 (+18% / +6%),
#     c29 (+17% / +14%) (Refinement 5).
#   NOC_SPLIT_COLUMNS ("x"): x odd. staged_reorder with at most STAGED_COLUMN_SPLIT_MAX_CORE_TILES tiles on
#     a core. Refinement 5, device kernel ns, same process, x + y (or no split above 4 tiles) -> x:
#     c2040 3,931 -> 3,716; c2017 5,016 -> 4,291; c2006 2,747 -> 2,510; c2009 7,336 -> 6,696; c1998 7,386
#     -> 6,672; c273 3,204 -> 3,004; c292 2,690 -> 2,515; c2012 -2.7%; c271 / c287 / c2003 / c2023 /
#     c1990 / c1992 / c2038 / c2025 within +-1.5%.
#   A band (west, east): the `west` logical columns west of Blackhole's middle DRAM column (physical x =
#     9, between logical x = NOC_SPLIT_DRAM_X - 1 and NOC_SPLIT_DRAM_X) and the `east` columns east of it.
#     With every write on NoC1 the cores just west of that DRAM column reach it the long way round the
#     torus (and the east cores load the links into the west column): their kernels ran 1.4-1.5x the
#     median core. Refinement 5, same process, device kernel ns:
#       * NOC_SPLIT_BAND_TILE_WRITES, ROW_MAJOR -> TILE from DRAM with every image shorter than one
#         tile-row: one live row per tile-row, so the program is a burst of whole-tile DRAM writes.
#         x + y -> no split -> (2, 2): c2022 4,550 -> 3,919 -> 2,956; c1989 6,038 -> 6,276 -> 4,950;
#         c2024 1,688 -> 1,821 -> 1,477; c1991 2,484 -> 2,116. Other swapped sets on c2022 / c1989:
#         x >= 7 3,112 / 5,195, (1, 2) 3,133 / 5,075, (1, 1) 3,356 / 5,364, (2, 1) 3,104 / 5,059,
#         (3, 2) 3,181 / 5,365, (2, 3) 3,283 / 5,465, x >= 5 3,653 / 6,039.
#       * NOC_SPLIT_BAND_STAGED, staged_reorder above STAGED_COLUMN_SPLIT_MAX_CORE_TILES and below
#         R1_LARGE_CORE_TILES tiles on a core, with bank runs of at most STAGED_BAND_SPLIT_MAX_RUN_SLOTS slots
#         (rows over 256 B): no split -> (1, 2): c1987 369,086 -> 365,244; c2020 187,686 -> 183,418; c2031
#         96,135 -> 92,916; c2036 25,884 -> 24,548; c2028 25,961 -> 24,430; c276 40,153 -> 38,013; c274
#         21,197 -> 19,964 (Perf 2's no-split numbers are the before; same-session (2, 2) / (1, 1) / x >= 7
#         within 1-4% of it, column parity +1..2% on c2036 / c2028). c2031 is DRAM-bound throughout:
#         blocks finish at a flat ~120 per 10k cycles over the grid while the active cores fall from 110
#         to 16, so the per-core imbalance left is not what binds it.
#   No split (None): staged_reorder with at least R1_LARGE_CORE_TILES tiles on a core (its 512-B row
#     segments): (1, 2) measured c1981 736,694 -> 760,632 and 737,296 -> 753,941, c1978 1,473,088 ->
#     1,490,822; the face regimes (their DRAM-bound run writes measured 1497 vs 866 us on NoC0,
#     Refinement 3); the ROW_MAJOR -> TILE programs whose L1 row reads fit one NoC (L1_SINGLE_NOC_ROW_BYTES,
#     c49); staged_reorder with longer bank runs above STAGED_COLUMN_SPLIT_MAX_CORE_TILES (rows <= 256 B,
#     bound by row-sized DRAM traffic): c295 10,494 -> 12,889 / 12,398 / 11,778 (x + y / x / band (1, 2)),
#     c297 10,355 -> 11,651 / 10,854 / 10,427, c283 flat.
NOC_CHECKERBOARD = True  # False: no core swaps NoCs, whatever the regime
NOC_SPLIT_CHECKERBOARD = "xy"
NOC_SPLIT_COLUMNS = "x"
NOC_SPLIT_DRAM_X = 7
NOC_SPLIT_BAND_TILE_WRITES = (2, 2)
NOC_SPLIT_BAND_STAGED = (1, 2)
STAGED_COLUMN_SPLIT_MAX_CORE_TILES = 8
STAGED_BAND_SPLIT_MAX_RUN_SLOTS = 2


# The checkerboard swaps every other core, so the launch has to write a core range per core (about 0.8 us each, at
# every launch): a short program waits 64 to 90 us behind it in a replayed trace. NOC_BAND_TO_ROW / NOC_BAND_TO_TILE
# replace the parity of the TILE -> ROW_MAJOR (and bfp8) programs / of the ROW_MAJOR -> TILE programs by a band
# (west, east) of whole columns around the middle DRAM column: three core ranges. None keeps the parity.
NOC_BAND_TO_ROW = (2, 2)  # measured: 80 of 80 production cases still faster than stock, device time unchanged
NOC_BAND_TO_TILE = (2, 2)
# A ROW_MAJOR -> TILE program of at least this many bytes keeps the parity: its kernels run 1.5x slower on the band
# (Panoptic 30 and 38, 4 and 16 MiB), and a long program hides the launch of its ranges better than a short one.
NOC_BAND_TO_TILE_MIN_BYTES = 4 * 1024 * 1024
# row_major_to_tile (bf16 output) with H % 32 != 0 or W % 32 != 0: True leaves the output's tile padding
# unwritten (the writer stores only the live face rows of a short tile-row, Perf 5's to_tile_live_face_rows);
# False (default) writes stock's zero padding like packer_tilize (the reader zeroes the stage's padding and the
# writer stores whole tiles). ttnn.to_layout zero-fills it and ttnn's own tests read it back
# (untilize_with_unpadding of the padded shape), so the default matches stock; True is the faster, parked form.
TO_TILE_PADDING_UNWRITTEN = False
_PARITY_TO_ROW = "xy:row"
_PARITY_TO_TILE_SMALL = "xy:tile_small"
# Which cores of a big ROW_MAJOR -> TILE program swap: "parity" (x + y odd: one core range per core), "rows" (y odd: one
# range per row) or "rows2" ((y // 2) odd: one range per two rows).
NOC_BIG_TILE_PATTERN = "parity"


def _swapped_core(x, y, pattern):
    """1 when the core at logical (x, y) runs its reader on NoC1 and its writer on NoC0."""
    if pattern in (_PARITY_TO_ROW, _PARITY_TO_TILE_SMALL):
        band = NOC_BAND_TO_ROW if pattern == _PARITY_TO_ROW else NOC_BAND_TO_TILE
        if band is not None:
            west, east = band
            return int(NOC_SPLIT_DRAM_X - west <= x < NOC_SPLIT_DRAM_X + east)
        return (x + y) % 2
    if (
        pattern == NOC_SPLIT_CHECKERBOARD
    ):  # a big ROW_MAJOR -> TILE program (the name is the one the tests and records use)
        if NOC_BIG_TILE_PATTERN == "rows":
            return y % 2
        if NOC_BIG_TILE_PATTERN == "rows2":
            return (y // 2) % 2
        return (x + y) % 2
    if pattern == NOC_SPLIT_COLUMNS:
        return x % 2
    west, east = pattern
    return int(NOC_SPLIT_DRAM_X - west <= x < NOC_SPLIT_DRAM_X + east)


# Row reads of the ROW_MAJOR -> TILE regimes, decided per program (to_tile_reads), for an L1 source with
# row segment row_bytes on num_cores cores:
#   * num_cores * row_bytes <= L1_SINGLE_NOC_ROW_BYTES: one NoC carries the grid's row reads (a block of
#     32 row reads is issue-bound at ~1,700 cycles whatever the row size, so the grid asks for
#     ~num_cores * row_bytes / 53 B per cycle; NoC0 alone sustains ~600). Reads stay on NoC0 and writes
#     on NoC1 on every core (no checkerboard): mixing 2 KB tile writes into the read NoC only raises each
#     read's latency and starves some cores (c49: 17,019 -> 14,572 ns; stock 16,229).
#   * above it, the reads need both NoCs: the checkerboard, reads two blocks deep (transaction ids:
#     block k + 1 is issued before block k is waited), and fair-share pacing at
#     SPLIT_L1_ROW_READ_GRID_BYTES_PER_CYCLE grid-wide, scaled by each block's row bytes, with
#     SPLIT_L1_ROW_READ_BURST_ROWS of catch-up credit, so the cores the checkerboard starves catch up
#     while the rest are held back (c38 29,083 -> 23,644 ns, c30 8,659 -> 8,281, c21 4,151 -> 3,860).
#     The one-block reader with the checkerboard off measured slower there (c30 10.4 vs 8.7 us).
# A DRAM source keeps one block on the wire, checkerboarded and unpaced: two blocks deep measured
# +1.3..3.2% on the small DRAM cells and -1..-3% on the large ones, inside the noise.
L1_SINGLE_NOC_ROW_BYTES = 32768
SPLIT_L1_ROW_READ_GRID_BYTES_PER_CYCLE = 600
SPLIT_L1_ROW_READ_BURST_ROWS = 64
# row_major_to_tile from a DRAM source with H >= 32 gives each core whole tile-rows: a tile-row split
# between two cores costs each of its rows a second, shorter DRAM read (~1.55x the row reads on c277).
# A row cut into column bands only where whole rows would put more than ROW_SPLIT_IMBALANCE x the tile
# split's largest per-core tile count on one core. Perf 2, device kernel ns, same process (stock):
# c277 26,326 -> 23,543 (26,079), c301 89,503 -> 87,461 (97,622); [1,24,128,256] 12,526 -> 9,049.
# Kept on the tile split, each measured slower with whole rows: an L1 source (c45 5,137 -> 5,774,
# c38 +4%), H < 32 (one live row per tile-row: c1989 +15%, c2022 +20% with bands) and packer_tilize
# (its reader conditions every row on its RISC, so fewer cores cost more: [1,1,32,256] 5,375 -> 8,281).
# Whole rows on 86 cores and reads two blocks deep on top measured flat.
# staged_reorder with bank-run writes (K > 1, H >= 32) takes the same split when every core gets a
# tile-row: a tile-row shared by two cores leaves each a column span, written row by row instead of in
# bank runs. Device kernel ns, three sessions, op before -> after: c274 21,799 -> 21,270, 21,661 ->
# 21,003, 21,691 -> 21,143; c295 11,319 -> 10,564 (-7%); c276 -0.8..-1.1%; c279 / c300 flat; c280
# +0.15..+0.7% (2% more tiles on its busiest core). With fewer tile-rows than cores the split idles
# cores: c271 3,796 -> 4,158, c287 2,031 -> 2,158, so those keep the tile split.
ROW_SPLIT_IMBALANCE = 2
# Blocks in cb_row_stage (reader -> tilize): the stage the compute holds plus two in flight.
ROW_STAGE_DEPTH = 3
# Most tile-rows per block when reads are two blocks deep: one transaction id counts at most 255
# outstanding reads (32 rows per tile-row).
_PIPELINED_MAX_BLOCK_ROWS = 7

# Stage zones (kernels/g6_to_layout_zones.hpp) are compiled in only for a breakdown run: the op's device time
# of record comes from a profiler build, where each compiled-in zone costs ~51 cycles on its RISC.
STAGE_ZONES_ENV = "G6_TO_LAYOUT_STAGE_ZONES"


# Untilize writers' per-row writes of a full tile-row start at row (x + 3 y) % R1_WRITE_STAGGER of the
# core's logical (x, y) and wrap, so the grid's cores do not all start each tile-row on DRAM bank 0
# (kernels/g6_to_layout_staged_writer.cpp, define G6_WRITE_STAGGER; 0: rows in order, the define absent).
# Refinement 5, device kernel ns, same process, 0 -> 8 / 32: c2031 94,770 -> 94,755 / 94,558, c2036
# 25,167 -> 25,330 / 25,276 (null, like Perf 2's read-side row_bank_stagger). Parked at 0.
R1_WRITE_STAGGER = 0


def _kernel_defines():
    d = [("G6_STAGE_ZONES", "1")] if os.environ.get(STAGE_ZONES_ENV) == "1" else []
    if R1_WRITE_STAGGER:
        d.append(("G6_WRITE_STAGGER", str(R1_WRITE_STAGGER)))
    return d


# bfloat8_b NaN scan split (kernels/g6_to_layout_nan_split.hpp): eighths of a core's live tiles the unpack thread
# scans after its untilize (at most the core's last block). Perf 4, c29s, same process, device kernel ns, reader
# alone 3,573-3,596: 2 -> 3,544, 3 -> 3,466-3,539, 4 -> 3,823, 5 -> 3,726.
TRISC_SHARE_EIGHTHS = 3


def _core_block_tiles(plan, args, sharded):
    """Live tiles of each block of one core, in the kernels' walk order (block_walk.hpp)."""
    g = plan.geometry
    if sharded:
        _, rows, _, cols = args[:4]
        while rows > 0:
            r = min(plan.block_rows_tiles, rows)
            yield r * cols
            rows -= r
        return
    tile, end = args[0], args[0] + args[1]
    tc = g.tensor_cols_tiles
    full_row_blocks = plan.block_cols_tiles == tc
    while tile < end:
        row = tile // tc
        col = tile - row * tc
        span = min(tc - col, end - tile)
        if full_row_blocks and col == 0 and span == tc:
            rows = min(plan.block_rows_tiles, (end - tile) // tc)
            yield rows * tc
            tile += rows * tc
        else:
            cols = min(plan.block_cols_tiles, span)
            yield cols
            tile += cols


def first_trisc_tile(plan, args, sharded, share_eighths):
    """The core's first tile TRISC_0 scans; it takes the last
    round(T * share / 8) live tiles, at most those of the core's last block."""
    blocks = list(_core_block_tiles(plan, args, sharded))
    total = sum(blocks)
    if total == 0:
        return 0
    k = min((total * share_eighths + 4) // 8, blocks[-1])
    return total - k


# L1 per core the model leaves to the op (BB-05); an L1 output's pages on a core count inside it.
L1_BUDGET_BYTES = 1347776

TILE_HW = 32
FACE_HW = 16
DATUM_BYTES = 2  # bfloat16
TILE_BYTES = TILE_HW * TILE_HW * DATUM_BYTES
LEFT_SLOT_BYTES = TILE_BYTES // 2  # faces 0 and 2 of one tile
TILE_ROW_BYTES = TILE_HW * DATUM_BYTES  # bytes one tile column adds to an output row

STAGED_REORDER = "staged_reorder"
FACE_DIRECT = "face_direct"
PACKER_UNTILIZE = "packer_untilize"
SHARDED_IN_PLACE = "sharded_in_place"
ROW_MAJOR_TO_TILE = "row_major_to_tile"
PACKER_TILIZE = "packer_tilize"
SAME_BANK_SLOT_WRITES = "same_bank_slot_writes"
_FACE_REGIMES = (FACE_DIRECT, SAME_BANK_SLOT_WRITES)
# The bfloat8_b input regimes, which carry NaN marks from the reader to the writer.
_BFP8_UNTILIZE_REGIMES = (PACKER_UNTILIZE, SHARDED_IN_PLACE)
_UNTILIZE_REGIMES = (STAGED_REORDER,) + _BFP8_UNTILIZE_REGIMES
_TO_TILE_REGIMES = (ROW_MAJOR_TO_TILE, PACKER_TILIZE)
_COMPUTE_REGIMES = _UNTILIZE_REGIMES + _TO_TILE_REGIMES

CB_TILE_WINDOW = 0
CB_ROW_BLOCK = 1
CB_LEFT_FACES = 2
CB_NAN_MARKS = 3
CB_ROW_STAGE = 4
CB_TILE_BLOCK = 5
CB_SLOT_IMAGE = 6
# TRISC_0's NaN marks pages (one per live tile-row of the core's last block holding TRISC columns).
CB_NAN_MARKS_T = 7

# A cb_nan_marks page (one per tile-row, kernels/g6_to_layout_bfp8_nan_marks.hpp) is a 16-B header
# (NaN count, rows mask), a list of up to NAN_LIST_ENTRIES_PER_TILE uint16 stage offsets per tile column
# (the NaN datums the writer patches), and one NanMarks record per tile column (the list's overflow
# fallback): a 64-bit bitmap of the tile's 64 bfp8 groups plus one 16-bit datum mask per group.
NAN_MARKS_ROW_HEADER_BYTES = 16
NAN_LIST_ENTRIES_PER_TILE = 16
NAN_LIST_BYTES_PER_TILE = 2 * NAN_LIST_ENTRIES_PER_TILE
NAN_MARK_RECORD_BYTES = 8 + 2 * (4 * FACE_HW)
# cb_nan_marks pages are rounded up to this; it is never a NoC endpoint, so only RISC access alignment.
NAN_MARKS_PAGE_ALIGN = 16

# Transaction ids are 4 bits (0 means untagged); one id counts at most 255 outstanding reads.
_MAX_TRID = 15
_MAX_TRID_OUTSTANDING = 255
assert 0 <= READER_SLOT_EIGHTHS <= 8
assert 1 <= SLOT_READ_DEPTH <= SLOT_READ_DEPTH_MAX <= _MAX_TRID


def _div_up(a, b):
    return -(-a // b)


def _round_up(a, b):
    return _div_up(a, b) * b


@dataclass(frozen=True)
class Geometry:
    images: int
    height: int
    width: int
    image_rows_tiles: int
    tensor_cols_tiles: int

    @property
    def tensor_rows_tiles(self):
        return self.images * self.image_rows_tiles

    @property
    def tensor_tiles(self):
        return self.tensor_rows_tiles * self.tensor_cols_tiles

    @property
    def out_pages(self):
        return self.images * self.height


def tensor_geometry(shape):
    """Leading dims fold into N; each image is tile-padded on its own."""
    images = 1
    for d in shape[:-2]:
        images *= d
    height, width = shape[-2], shape[-1]
    return Geometry(images, height, width, _div_up(height, TILE_HW), _div_up(width, TILE_HW))


def out_slot_bytes(geometry, out_alignment):
    """Aligned page slot of one ROW_MAJOR output row."""
    return _round_up(geometry.width * DATUM_BYTES, out_alignment)


def select_regime(geometry, dtype, sharded, to_tile, out_dtype, out_alignment):
    if to_tile:
        return PACKER_TILIZE if out_dtype == ttnn.bfloat8_b else ROW_MAJOR_TO_TILE
    if sharded:
        return SHARDED_IN_PLACE
    if dtype == ttnn.bfloat8_b:
        return PACKER_UNTILIZE
    if geometry.tensor_cols_tiles == 1 and geometry.width <= FACE_HW:
        if geometry.width * DATUM_BYTES < out_slot_bytes(geometry, out_alignment):
            return SAME_BANK_SLOT_WRITES
        return FACE_DIRECT
    return STAGED_REORDER


def _tile_row_stage_rows(regime, geometry):
    # The untilize packer emits, and the tilize unpacker consumes, a whole tile-row of 32 rows.
    return TILE_HW if regime in _COMPUTE_REGIMES else min(TILE_HW, geometry.height)


def _block_bytes(regime, block_rows_tiles, block_cols_tiles, stage_rows):
    if regime in _FACE_REGIMES:
        return block_rows_tiles * LEFT_SLOT_BYTES
    return block_rows_tiles * stage_rows * block_cols_tiles * TILE_ROW_BYTES


def _nan_marks_page_bytes(block_cols_tiles):
    return _round_up(
        NAN_MARKS_ROW_HEADER_BYTES + block_cols_tiles * (NAN_LIST_BYTES_PER_TILE + NAN_MARK_RECORD_BYTES),
        NAN_MARKS_PAGE_ALIGN,
    )


def _slot_image_bytes(block_rows_tiles, stage_rows, slot_bytes):
    return block_rows_tiles * stage_rows * slot_bytes


def _max_block_tiles(regime, stage_rows, out_l1_share, in_tile_bytes, out_tile_bytes, slot_bytes):
    # The face regimes' reader tags a block's face reads (two per tile) with one trid, whose outstanding
    # count is capped.
    if regime == FACE_DIRECT:
        return min((L1_BUDGET_BYTES - out_l1_share) // (ROW_DEPTH * LEFT_SLOT_BYTES), _MAX_TRID_OUTSTANDING // 2)
    if regime == SAME_BANK_SLOT_WRITES:
        per_tile = SLOT_FACES_DEPTH * LEFT_SLOT_BYTES + SLOT_IMAGE_DEPTH * _slot_image_bytes(1, stage_rows, slot_bytes)
        return min((L1_BUDGET_BYTES - out_l1_share) // per_tile, _MAX_TRID_OUTSTANDING // 2)
    if regime in _TO_TILE_REGIMES:
        return (L1_BUDGET_BYTES - out_l1_share) // (ROW_STAGE_DEPTH * TILE_BYTES + ROW_DEPTH * out_tile_bytes)
    if regime == STAGED_REORDER:
        return (L1_BUDGET_BYTES - out_l1_share) // ((TILE_BLOCK_DEPTH + ROW_DEPTH) * TILE_BYTES)
    # A tile-row's marks page costs at most one record per tile plus its header and rounding, charged
    # per tile so the bound holds for any block width.
    marks_budget = L1_BUDGET_BYTES - out_l1_share
    # cb_nan_marks (NAN_MARKS_DEPTH blocks) plus the unpack thread's cb_nan_marks_t (one block).
    marks_per_tile = (NAN_MARKS_DEPTH + 1) * (
        NAN_LIST_BYTES_PER_TILE + NAN_MARK_RECORD_BYTES + NAN_MARKS_ROW_HEADER_BYTES + NAN_MARKS_PAGE_ALIGN
    )
    if regime == PACKER_UNTILIZE:
        return marks_budget // (TILE_BLOCK_DEPTH * in_tile_bytes + ROW_DEPTH * TILE_BYTES + marks_per_tile)
    assert regime == SHARDED_IN_PLACE, regime
    # The input tile window is the caller's resident shard, outside the op's budget.
    return marks_budget // (ROW_DEPTH * TILE_BYTES + marks_per_tile)


def bank_run_slots(regime, geometry, output_in_l1, slot_bytes):
    """Slots per bank-run write of R1's full-row blocks (1: per-row writes)."""
    if regime != STAGED_REORDER or output_in_l1:
        return 1
    # A stage row of a full-row block must be exactly one aligned page.
    if geometry.tensor_cols_tiles * TILE_ROW_BYTES != slot_bytes:
        return 1
    k = BANK_RUN_SLOTS
    while k > 1 and k * slot_bytes > BANK_RUN_MAX_BYTES:
        k //= 2
    assert k in (1, 2, 4, 8), k
    return k


def _r1_blocking(geometry, core_tiles_max, max_block_tiles, short_images, run_slots):
    """R1 (block_rows_tiles, block_cols_tiles): at most the column cap wide (see R1_BLOCK_COLS), a row
    wider than the cap cut into the fewest equal column blocks; full-row blocks one tile-row tall, or
    with bank runs PIPELINE_BLOCKS_PER_CORE-sized and at least a K = 8 pair."""
    cols = geometry.tensor_cols_tiles
    cap = R1_BLOCK_COLS_LARGE_CORE if core_tiles_max >= R1_LARGE_CORE_TILES else R1_BLOCK_COLS
    if cols > cap:
        cap = _div_up(cols, _div_up(cols, cap))
    if short_images:
        cap = min(cap, SHORT_IMAGE_BLOCK_COLS)
    block_cols = min(cols, core_tiles_max, max_block_tiles, cap)
    if block_cols < cols or run_slots == 1:
        return 1, block_cols
    core_full_rows_max = core_tiles_max // cols
    rows = max(_div_up(core_full_rows_max, PIPELINE_BLOCKS_PER_CORE), run_slots // 4)
    return max(1, min(rows, core_full_rows_max, max_block_tiles // cols)), block_cols


def _choose_blocking(geometry, core_tiles_max, max_block_tiles, blocks_per_core, max_block_cols=None):
    """(block_rows_tiles, block_cols_tiles): the whole row when it fits, else the core's column
    span; full-row blocks get tall enough for ~blocks_per_core blocks per core."""
    cols = geometry.tensor_cols_tiles
    block_cols_tiles = min(cols, core_tiles_max, max_block_tiles, max_block_cols or cols)
    if block_cols_tiles < cols:
        return 1, block_cols_tiles
    core_full_rows_max = core_tiles_max // cols
    rows = _div_up(core_full_rows_max, blocks_per_core)
    return max(1, min(rows, max_block_tiles // block_cols_tiles)), block_cols_tiles


@dataclass(frozen=True)
class ShardPlacement:
    """The input's shard placement, in tile units of the folded 2-D view (N * padded H, padded W)."""

    memory_layout: object
    grid: object  # ttnn.CoreRangeSet, exactly as the tensor's shard spec holds it
    shard_rows_tiles: int
    shard_cols_tiles: int
    row_major: bool

    @staticmethod
    def of(memory_config):
        spec = memory_config.shard_spec
        rows, cols = spec.shape
        assert rows % TILE_HW == 0 and cols % TILE_HW == 0, f"g6_to_layout: TILE shard shape {spec.shape}"
        return ShardPlacement(
            memory_config.memory_layout,
            spec.grid,
            rows // TILE_HW,
            cols // TILE_HW,
            spec.orientation == ttnn.ShardOrientation.ROW_MAJOR,
        )

    def core_rects(self, geometry):
        """[((x, y), (tile_row, rows, col, cols))]: every shard core and the live tile rectangle
        of its shard (rows or cols 0 for a shard wholly beyond the tensor). Mirrors the
        allocator's shard-to-core order: HEIGHT walks the grid's cores in orientation order; BLOCK
        puts shard (i, j) on core (x0 + j, y0 + i) (ROW_MAJOR) or (x0 + i, y0 + j) (COL_MAJOR)."""
        rects = []

        def live(begin, step, extent):
            return max(0, min(step, extent - begin))

        if self.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
            assert self.shard_cols_tiles == geometry.tensor_cols_tiles
            cores = ttnn.corerange_to_cores(self.grid, None, self.row_major)
            for k, core in enumerate(cores):
                tile_row = k * self.shard_rows_tiles
                rows = live(tile_row, self.shard_rows_tiles, geometry.tensor_rows_tiles)
                rects.append(((core.x, core.y), (tile_row, rows, 0, geometry.tensor_cols_tiles)))
            return rects

        assert self.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
        (box,) = self.grid.ranges()
        for core in ttnn.corerange_to_cores(self.grid, None, True):
            dx, dy = core.x - box.start.x, core.y - box.start.y
            i, j = (dy, dx) if self.row_major else (dx, dy)
            tile_row, col = i * self.shard_rows_tiles, j * self.shard_cols_tiles
            rows = live(tile_row, self.shard_rows_tiles, geometry.tensor_rows_tiles)
            cols = live(col, self.shard_cols_tiles, geometry.tensor_cols_tiles)
            if cols == 0:
                rows = 0
            rects.append(((core.x, core.y), (tile_row, rows, col, cols)))
        return rects


@dataclass
class Plan:
    regime: str
    geometry: Geometry
    grid: tuple
    num_cores: int  # cores with work
    all_cores: object
    # [((x, y), runtime args)]: (tile_begin, num_tiles) of the tile split, or for a shard
    # (tile_row, rows, col, cols) of its live rectangle.
    core_args: list
    block_rows_tiles: int
    block_cols_tiles: int
    tile_row_stage_rows: int
    in_tile_bytes: int
    out_tile_bytes: int
    out_slot_bytes: int  # aligned page slot of a ROW_MAJOR output row (None for a TILE output)
    cb_bytes: dict  # CB index -> total bytes the op allocates (a shard-backed CB allocates none)
    out_l1_share: int
    shard: ShardPlacement = None
    # R1 bank-run writes: slots of one bank per write of a full-row block (1: per-row writes).
    run_slots: int = 1

    @property
    def nan_marks_page_bytes(self):
        return _nan_marks_page_bytes(self.block_cols_tiles)

    @property
    def l1_bytes_per_core(self):
        return sum(self.cb_bytes.values()) + self.out_l1_share

    def report(self):
        if self.shard is None:
            cores = [
                {"core": core, "roles": self.roles, "tile_begin": begin, "num_tiles": count}
                for core, (begin, count) in self.core_args
            ]
            shard = None
        else:
            cores = [
                {"core": core, "roles": self.roles, "tile_row": r0, "rows": rows, "col": c0, "cols": cols}
                for core, (r0, rows, c0, cols) in self.core_args
            ]
            shard = {
                "memory_layout": self.shard.memory_layout,
                "grid": [((r.start.x, r.start.y), (r.end.x, r.end.y)) for r in self.shard.grid.ranges()],
                "shard_shape_tiles": (self.shard.shard_rows_tiles, self.shard.shard_cols_tiles),
                "orientation": "ROW_MAJOR" if self.shard.row_major else "COL_MAJOR",
            }
        return {
            "regime": self.regime,
            "num_cores": self.num_cores,
            "grid": self.grid,
            "shard": shard,
            "block_rows_tiles": self.block_rows_tiles,
            "block_cols_tiles": self.block_cols_tiles,
            "tile_row_stage_rows": self.tile_row_stage_rows,
            "slot_image_depth": SLOT_IMAGE_DEPTH if self.regime == SAME_BANK_SLOT_WRITES else None,
            "slot_faces_depth": SLOT_FACES_DEPTH if self.regime == SAME_BANK_SLOT_WRITES else None,
            "slot_read_depth": SLOT_READ_DEPTH if self.regime == SAME_BANK_SLOT_WRITES else None,
            "slot_read_depth_max": SLOT_READ_DEPTH_MAX if self.regime == SAME_BANK_SLOT_WRITES else None,
            "slot_read_stagger": SLOT_READ_STAGGER if self.regime == SAME_BANK_SLOT_WRITES else None,
            "reader_slot_eighths": READER_SLOT_EIGHTHS if self.regime == SAME_BANK_SLOT_WRITES else None,
            "writer_slot_noc_copies": WRITER_SLOT_NOC_COPIES if self.regime == SAME_BANK_SLOT_WRITES else None,
            "out_slot_bytes": self.out_slot_bytes,
            "run_slots": self.run_slots,
            "tile_block_depth": (
                TILE_BLOCK_DEPTH if self.regime in (STAGED_REORDER, PACKER_UNTILIZE) + _TO_TILE_REGIMES else None
            ),
            "nan_marks_depth": (
                self.cb_bytes[CB_NAN_MARKS] // self.nan_marks_page_bytes
                if self.regime in _BFP8_UNTILIZE_REGIMES
                else None
            ),
            "row_depth": ROW_DEPTH,
            "cb_bytes": dict(self.cb_bytes),
            "out_l1_share": self.out_l1_share,
            "l1_bytes_per_core": self.l1_bytes_per_core,
            "cores": cores,
        }

    @property
    def roles(self):
        return ("reader", "compute", "writer") if self.regime in _COMPUTE_REGIMES else ("reader", "writer")


def _tile_split(grid_x, grid_y, geometry):
    num_cores, all_cores, group_1, group_2, tiles_1, tiles_2 = ttnn.split_work_to_cores(
        ttnn.CoreCoord(grid_x, grid_y), geometry.tensor_tiles, row_wise=True
    )
    core_args = []
    tile = 0
    for group, count in ((group_1, tiles_1), (group_2, tiles_2)):
        if count == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            core_args.append(((core.x, core.y), (tile, count)))
            tile += count
    assert tile == geometry.tensor_tiles, f"g6_to_layout: split covered {tile} of {geometry.tensor_tiles} tiles"
    return num_cores, all_cores, core_args, max(tiles_1, tiles_2)


def _whole_row_split(grid_x, grid_y, geometry):
    """(num_cores, all_cores, core_args, core_tiles_max) of a split in whole tile-rows, each row cut
    into the fewest equal column bands that keep every core within ROW_SPLIT_IMBALANCE x the tile
    split's largest per-core count; each core takes a contiguous run of units (rows or bands)."""
    rows, cols, cores = geometry.tensor_rows_tiles, geometry.tensor_cols_tiles, grid_x * grid_y
    bound = ROW_SPLIT_IMBALANCE * _div_up(geometry.tensor_tiles, cores)
    band = 1
    for k in range(1, cols + 1):
        candidate = _div_up(cols, k)
        units = rows * _div_up(cols, candidate)
        if _div_up(units, min(units, cores)) * candidate <= bound:
            band = candidate
            break
    bands = _div_up(cols, band)
    units = rows * bands

    def unit_tile(u):
        g, b = divmod(u, bands)
        return g * cols + b * band

    num_cores = min(units, cores)
    per_core, extra = divmod(units, num_cores)
    core_args = []
    u = 0
    for k, core in enumerate(ttnn.grid_to_cores(num_cores, grid_x, grid_y, True)):
        take = per_core + (1 if k < extra else 0)
        begin = unit_tile(u)
        core_args.append(((core.x, core.y), (begin, unit_tile(u + take) - begin)))
        u += take
    assert u == units and unit_tile(u) == geometry.tensor_tiles
    all_cores = ttnn.num_cores_to_corerangeset(num_cores, ttnn.CoreCoord(grid_x, grid_y), True)
    return num_cores, all_cores, core_args, max(count for _, (_, count) in core_args)


def bfp8_pack_precise_for(plan):
    """The packer's bfp8 rounding for a bfloat8_b output, chosen to give stock ttnn.to_layout's bytes.

    Precise: each datum's 8-bit significand is rounded once (half up, saturating) to its group's shared
    exponent. Default: the significand is first rounded to 7 bits, then aligned and rounded again, and
    a significand that rounds up past the binade renormalizes the group. Measured against stock
    (BH, ROW_MAJOR bf16 -> TILE bfloat8_b): bit-identical with precise for every row 2..32 tiles wide
    (any H; c16 [1,1,1,256], Q3, [1,2,70,208], [1,1024,512]) and with default for a one-tile row. Stock
    also double-rounds a lone trailing tile of some rows of 33+ tiles (its own core split); not matched.
    """
    return plan.regime == PACKER_TILIZE and plan.geometry.tensor_cols_tiles > 1


def compute_plan(
    shape,
    grid,
    *,
    output_in_l1,
    input_in_l1=False,
    num_l1_banks,
    out_alignment,
    dtype=ttnn.bfloat16,
    in_tile_bytes=TILE_BYTES,
    shard=None,
    to_tile=False,
    out_dtype=ttnn.bfloat16,
    out_tile_bytes=TILE_BYTES,
):
    """Regime, core assignment and block extents of one call. The regime depends on the shape, the
    input dtype and layout, the output dtype and alignment and whether the input is sharded, never
    on the grid.
    A TILE output (to_tile) is split over the same flattened tile space as a TILE input."""
    geometry = tensor_geometry(shape)
    regime = select_regime(geometry, dtype, shard is not None, to_tile, out_dtype, out_alignment)
    slot_bytes = None if to_tile else out_slot_bytes(geometry, out_alignment)
    stage_rows = _tile_row_stage_rows(regime, geometry)
    grid_x, grid_y = grid

    out_l1_share = 0
    if output_in_l1:
        if to_tile:
            out_pages, out_aligned_page_bytes = geometry.tensor_tiles, _round_up(out_tile_bytes, out_alignment)
        else:
            out_pages, out_aligned_page_bytes = geometry.out_pages, slot_bytes
        banks_per_core = max(1, _div_up(num_l1_banks, grid_x * grid_y))
        out_l1_share = _div_up(out_pages, num_l1_banks) * out_aligned_page_bytes * banks_per_core

    max_block_tiles = _max_block_tiles(regime, stage_rows, out_l1_share, in_tile_bytes, out_tile_bytes, slot_bytes)
    if max_block_tiles < 1:
        raise RuntimeError(
            f"g6_to_layout: an L1 output of {out_l1_share} B per core leaves no room for one block "
            f"within the {L1_BUDGET_BYTES} B L1 budget"
        )

    run_slots = 1
    if shard is None:
        run_slots = bank_run_slots(regime, geometry, output_in_l1, slot_bytes)
        whole_rows = geometry.height >= TILE_HW and (
            (regime == ROW_MAJOR_TO_TILE and not input_in_l1)
            or (run_slots > 1 and geometry.tensor_rows_tiles >= grid_x * grid_y)
        )
        if whole_rows:
            num_cores, all_cores, core_args, core_tiles_max = _whole_row_split(grid_x, grid_y, geometry)
        else:
            num_cores, all_cores, core_args, core_tiles_max = _tile_split(grid_x, grid_y, geometry)
        blocks_per_core = SLOT_PIPELINE_BLOCKS_PER_CORE if regime == SAME_BANK_SLOT_WRITES else PIPELINE_BLOCKS_PER_CORE
        short_images = regime in _UNTILIZE_REGIMES and geometry.height < TILE_HW
        short_cap = SHORT_IMAGE_BLOCK_COLS if short_images else None
        if regime in _TO_TILE_REGIMES and geometry.height < TILE_HW:
            short_cap = TO_TILE_SHORT_IMAGE_BLOCK_COLS
        if regime == STAGED_REORDER:
            block_rows_tiles, block_cols_tiles = _r1_blocking(
                geometry, core_tiles_max, max_block_tiles, short_images, run_slots
            )
        else:
            block_rows_tiles, block_cols_tiles = _choose_blocking(
                geometry,
                core_tiles_max,
                max_block_tiles,
                blocks_per_core,
                short_cap,
            )
        blocks_per_core_max = None
        if regime in _TO_TILE_REGIMES and ROW_STAGE_DEPTH >= 3:
            # Pipelined reads may run on this plan (decided per program, see to_tile_reads).
            block_rows_tiles = min(block_rows_tiles, _PIPELINED_MAX_BLOCK_ROWS)
    else:
        # The shard is the block: one pass over its live tile-rows unless L1 caps the block.
        all_cores = shard.grid
        core_args = shard.core_rects(geometry)
        num_cores = sum(1 for _, (_, rows, _, _) in core_args if rows > 0)
        block_cols_tiles = shard.shard_cols_tiles
        block_rows_tiles = min(shard.shard_rows_tiles, max_block_tiles // block_cols_tiles)
        if block_rows_tiles < 1:
            raise RuntimeError(
                f"g6_to_layout: one tile-row of a {block_cols_tiles}-tile shard does not fit the "
                f"{L1_BUDGET_BYTES} B L1 budget beside an L1 output of {out_l1_share} B per core"
            )
        blocks_per_core_max = _div_up(shard.shard_rows_tiles, block_rows_tiles)

    block_bytes = _block_bytes(regime, block_rows_tiles, block_cols_tiles, stage_rows)
    if regime == FACE_DIRECT:
        cb_bytes = {CB_LEFT_FACES: ROW_DEPTH * block_bytes}
    elif regime == SAME_BANK_SLOT_WRITES:
        cb_bytes = {
            CB_LEFT_FACES: SLOT_FACES_DEPTH * block_bytes,
            CB_SLOT_IMAGE: SLOT_IMAGE_DEPTH * _slot_image_bytes(block_rows_tiles, stage_rows, slot_bytes),
        }
    elif regime == STAGED_REORDER:
        cb_bytes = {
            CB_TILE_WINDOW: TILE_BLOCK_DEPTH * block_rows_tiles * block_cols_tiles * TILE_BYTES,
            CB_ROW_BLOCK: ROW_DEPTH * block_bytes,
        }
    elif regime in _TO_TILE_REGIMES:
        block_tiles = block_rows_tiles * block_cols_tiles
        cb_bytes = {
            CB_ROW_STAGE: ROW_STAGE_DEPTH * block_tiles * TILE_BYTES,
            CB_TILE_BLOCK: ROW_DEPTH * block_tiles * out_tile_bytes,
        }
    elif regime == PACKER_UNTILIZE:
        block_tiles = block_rows_tiles * block_cols_tiles
        cb_bytes = {
            CB_TILE_WINDOW: TILE_BLOCK_DEPTH * block_tiles * in_tile_bytes,
            CB_ROW_BLOCK: ROW_DEPTH * block_bytes,
            CB_NAN_MARKS: NAN_MARKS_DEPTH * block_rows_tiles * _nan_marks_page_bytes(block_cols_tiles),
            CB_NAN_MARKS_T: block_rows_tiles * _nan_marks_page_bytes(block_cols_tiles),
        }
    else:
        # A second row-block or marks page only helps when the shard takes more than one block.
        block_tiles = block_rows_tiles * block_cols_tiles
        cb_bytes = {
            CB_ROW_BLOCK: min(ROW_DEPTH, blocks_per_core_max) * block_bytes,
            CB_NAN_MARKS: min(NAN_MARKS_DEPTH, blocks_per_core_max)
            * block_rows_tiles
            * _nan_marks_page_bytes(block_cols_tiles),
            CB_NAN_MARKS_T: block_rows_tiles * _nan_marks_page_bytes(block_cols_tiles),
        }

    return Plan(
        regime=regime,
        geometry=geometry,
        grid=(grid_x, grid_y),
        num_cores=num_cores,
        all_cores=all_cores,
        core_args=core_args,
        block_rows_tiles=block_rows_tiles,
        block_cols_tiles=block_cols_tiles,
        tile_row_stage_rows=stage_rows,
        in_tile_bytes=in_tile_bytes,
        out_tile_bytes=out_tile_bytes,
        out_slot_bytes=slot_bytes,
        cb_bytes=cb_bytes,
        out_l1_share=out_l1_share,
        shard=shard,
        run_slots=run_slots,
    )


def _cb(index, total_bytes, page_bytes, core_ranges, data_format=ttnn.bfloat16):
    return ttnn.CBDescriptor(
        total_size=total_bytes,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=data_format, page_size=page_bytes)],
    )


@dataclass(frozen=True)
class ToTileReads:
    """How a ROW_MAJOR -> TILE program reads its rows (see L1_SINGLE_NOC_ROW_BYTES)."""

    checkerboard: bool
    blocks_in_flight: int
    gap: int  # ReadPacer gap of a full row (0: unpaced)
    burst: int  # ReadPacer credit, in rows
    pace_by_bytes: bool


def to_tile_reads(plan, input_in_l1):
    if not input_in_l1:
        return ToTileReads(True, 1, 0, TILE_HW, False)
    row_bytes = min(plan.geometry.width * DATUM_BYTES, plan.block_cols_tiles * TILE_ROW_BYTES)
    if plan.num_cores * row_bytes <= L1_SINGLE_NOC_ROW_BYTES:
        gap = _div_up(row_bytes * plan.num_cores, L1_ROW_READ_GRID_BYTES_PER_CYCLE)
        return ToTileReads(False, 1, gap, TILE_HW, False)
    gap = _div_up(row_bytes * plan.num_cores, SPLIT_L1_ROW_READ_GRID_BYTES_PER_CYCLE)
    return ToTileReads(True, 2, gap, SPLIT_L1_ROW_READ_BURST_ROWS, True)


def noc_split(plan, to_tile_checkerboard=True, input_in_l1=False):
    """The NoC split pattern of a plan's program, None when no core swaps NoCs (see NOC_CHECKERBOARD)."""
    if not NOC_CHECKERBOARD or plan.regime in _FACE_REGIMES:
        return None
    if plan.regime == STAGED_REORDER:
        core_tiles_max = max(count for _, (_, count) in plan.core_args)
        if core_tiles_max <= STAGED_COLUMN_SPLIT_MAX_CORE_TILES:
            return NOC_SPLIT_COLUMNS
        if core_tiles_max >= R1_LARGE_CORE_TILES or plan.run_slots > STAGED_BAND_SPLIT_MAX_RUN_SLOTS:
            return None
        return NOC_SPLIT_BAND_STAGED
    if plan.regime in _TO_TILE_REGIMES:
        if not input_in_l1 and plan.geometry.height < TILE_HW:
            return NOC_SPLIT_BAND_TILE_WRITES
        if not to_tile_checkerboard:
            return None
        big = plan.geometry.tensor_tiles * plan.in_tile_bytes >= NOC_BAND_TO_TILE_MIN_BYTES
        return NOC_SPLIT_CHECKERBOARD if big else _PARITY_TO_TILE_SMALL
    return _PARITY_TO_ROW


def _column_strips(cores):
    """A CoreRangeSet of logical cores as one range per contiguous run of a column."""
    ranges = []
    for x in sorted({x for x, _ in cores}):
        ys = sorted(y for cx, y in cores if cx == x)
        start = prev = ys[0]
        for y in ys[1:] + [None]:
            if y is not None and y == prev + 1:
                prev = y
                continue
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(x, start), ttnn.CoreCoord(x, prev)))
            if y is not None:
                start = prev = y
    return ttnn.CoreRangeSet(ranges)


class G6ToLayoutProgram:
    """Program descriptor of one plan, built once. A later call with the same cache key only
    rebinds the two buffer addresses (common runtime arg 0 of the reader and of the writer) and,
    for a sharded input, the shard the tile window is backed on."""

    def __init__(self, plan, input_tensor, output_tensor):
        g = plan.geometry
        all_cores = plan.all_cores
        geometry_ct_args = [
            g.tensor_cols_tiles,
            g.image_rows_tiles,
            g.height,
            g.width,
            plan.block_rows_tiles,
            plan.block_cols_tiles,
            plan.tile_row_stage_rows,
        ]
        block_bytes = _block_bytes(plan.regime, plan.block_rows_tiles, plan.block_cols_tiles, plan.tile_row_stage_rows)
        to_tile_checkerboard = True
        input_in_l1 = input_tensor.memory_config().buffer_type == ttnn.BufferType.L1
        sharded = plan.regime == SHARDED_IN_PLACE
        self._sharded = sharded
        compute_ct_args = None
        compute_source = None

        if plan.regime in _FACE_REGIMES:
            cbs = [_cb(CB_LEFT_FACES, plan.cb_bytes[CB_LEFT_FACES], block_bytes, all_cores)]
            slot_writes = plan.regime == SAME_BANK_SLOT_WRITES
            if slot_writes:
                image_bytes = plan.cb_bytes[CB_SLOT_IMAGE]
                cbs.append(_cb(CB_SLOT_IMAGE, image_bytes, image_bytes // SLOT_IMAGE_DEPTH, all_cores))
            reader_source, writer_source = "g6_to_layout_face_reader.cpp", "g6_to_layout_face_writer.cpp"
            slot_ct_args = [CB_LEFT_FACES, int(slot_writes), CB_SLOT_IMAGE]
            read_knobs = (
                (SLOT_READ_DEPTH, SLOT_READ_DEPTH_MAX, SLOT_FACES_DEPTH, int(SLOT_READ_STAGGER))
                if slot_writes
                else (1, 1, ROW_DEPTH, 0)
            )
            reader_ct_args = geometry_ct_args + slot_ct_args + [READER_SLOT_EIGHTHS, plan.out_slot_bytes, *read_knobs]
            # The reader lays out the image by the output's bank interleaving, so it gets the output's
            # accessor args after its own.
            reader_out_ct_args = ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
            writer_ct_args = (
                geometry_ct_args
                + slot_ct_args
                + [
                    SLOT_IMAGE_DEPTH,
                    plan.out_slot_bytes,
                    READER_SLOT_EIGHTHS,
                    int(WRITER_SLOT_NOC_COPIES),
                ]
            )
        elif plan.regime in _TO_TILE_REGIMES:
            bfp8_out = plan.regime == PACKER_TILIZE
            # A bf16 output is a byte copy: as UInt16 the Tensix moves the bf16 bytes as integers, the
            # only datapath on which -0.0, subnormals and NaN payloads come out bit-identical.
            stage_format = ttnn.bfloat16 if bfp8_out else ttnn.uint16
            out_format = output_tensor.dtype if bfp8_out else ttnn.uint16
            cbs = [
                _cb(CB_ROW_STAGE, plan.cb_bytes[CB_ROW_STAGE], TILE_BYTES, all_cores, stage_format),
                _cb(CB_TILE_BLOCK, plan.cb_bytes[CB_TILE_BLOCK], plan.out_tile_bytes, all_cores, out_format),
            ]
            reader_source, writer_source = "g6_to_layout_row_reader.cpp", "g6_to_layout_tile_writer.cpp"
            reads = to_tile_reads(plan, input_in_l1)
            to_tile_checkerboard = reads.checkerboard
            assert reads.blocks_in_flight in (1, 2), reads.blocks_in_flight
            assert reads.blocks_in_flight == 1 or ROW_STAGE_DEPTH >= 3, ROW_STAGE_DEPTH
            assert reads.blocks_in_flight == 1 or plan.block_rows_tiles * TILE_HW <= _MAX_TRID_OUTSTANDING
            # Whether the reader zeroes the stage's tile padding (and the writer stores whole tiles).
            ragged = g.width % TILE_HW != 0 or g.height % TILE_HW != 0
            zero_padding = bfp8_out or (ragged and not TO_TILE_PADDING_UNWRITTEN)
            reader_ct_args = geometry_ct_args + [
                CB_ROW_STAGE,
                int(zero_padding),
                reads.gap,
                reads.blocks_in_flight,
                reads.burst,
                int(reads.pace_by_bytes),
            ]
            writer_ct_args = geometry_ct_args + [CB_TILE_BLOCK, int(zero_padding)]
            compute_source = "g6_to_layout_tilize_compute.cpp"
            compute_ct_args = geometry_ct_args + [CB_ROW_STAGE, CB_TILE_BLOCK]
        else:
            bfp8_in = plan.regime in _BFP8_UNTILIZE_REGIMES
            # A bf16 input is a byte copy: as UInt16 the Tensix moves its bytes as integers.
            row_format = ttnn.bfloat16 if bfp8_in else ttnn.uint16
            row_block = _cb(CB_ROW_BLOCK, plan.cb_bytes[CB_ROW_BLOCK], TILE_BYTES, all_cores, row_format)
            if sharded:
                cbs = [self._shard_window(input_tensor), row_block]
            else:
                window_format = input_tensor.dtype if bfp8_in else ttnn.uint16
                window = _cb(
                    CB_TILE_WINDOW, plan.cb_bytes[CB_TILE_WINDOW], plan.in_tile_bytes, all_cores, window_format
                )
                cbs = [window, row_block]
            if bfp8_in:
                cbs.append(_cb(CB_NAN_MARKS, plan.cb_bytes[CB_NAN_MARKS], plan.nan_marks_page_bytes, all_cores))
                cbs.append(_cb(CB_NAN_MARKS_T, plan.cb_bytes[CB_NAN_MARKS_T], plan.nan_marks_page_bytes, all_cores))
            reader_source, writer_source = "g6_to_layout_tile_reader.cpp", "g6_to_layout_staged_writer.cpp"
            reader_ct_args = geometry_ct_args + [CB_TILE_WINDOW, int(sharded), int(bfp8_in), CB_NAN_MARKS]
            writer_ct_args = geometry_ct_args + [CB_ROW_BLOCK, int(sharded), int(bfp8_in), CB_NAN_MARKS, plan.run_slots]
            compute_source = "g6_to_layout_untilize_compute.cpp"
            compute_ct_args = geometry_ct_args + [
                CB_TILE_WINDOW,
                CB_ROW_BLOCK,
                int(sharded),
                plan.run_slots,
                int(bfp8_in),
                CB_NAN_MARKS_T,
            ]
        reader_ct_args += ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
        bfp8_marks = plan.regime in _BFP8_UNTILIZE_REGIMES
        if plan.regime in _UNTILIZE_REGIMES:
            reader_ct_args += [CB_NAN_MARKS_T]
        if plan.regime in _FACE_REGIMES:
            reader_ct_args += reader_out_ct_args
        writer_ct_args += ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()

        # A bfloat8_b core's first TRISC-scanned tile follows its block args.
        share = TRISC_SHARE_EIGHTHS
        core_args = [
            (xy, list(args) + ([first_trisc_tile(plan, args, sharded, share)] if bfp8_marks else []))
            for xy, args in plan.core_args
        ]
        core_rt_args = ttnn.RuntimeArgs()
        for (x, y), args in core_args:
            core_rt_args[x][y] = list(args)

        # (core ranges, runtime args, reader config, writer config) per NoC assignment.
        noc_groups = [(all_cores, core_rt_args, ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())]
        split = noc_split(plan, to_tile_checkerboard, input_in_l1)
        if split is not None:
            noc_groups = []
            for parity, reader_noc, writer_noc in (
                (0, ttnn.NOC.NOC_0, ttnn.NOC.NOC_1),
                (1, ttnn.NOC.NOC_1, ttnn.NOC.NOC_0),
            ):
                group = [(xy, args) for xy, args in core_args if _swapped_core(*xy, split) == parity]
                if not group:
                    continue
                group_rt_args = ttnn.RuntimeArgs()
                for (x, y), args in group:
                    group_rt_args[x][y] = list(args)
                ranges = _column_strips([xy for xy, _ in group])
                noc_groups.append(
                    (
                        ranges,
                        group_rt_args,
                        ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_1, reader_noc),
                        ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_0, writer_noc),
                    )
                )
        defines = _kernel_defines()
        self._readers, self._writers = [], []
        for ranges, group_rt_args, reader_config, writer_config in noc_groups:
            self._readers.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / reader_source),
                    core_ranges=ranges,
                    compile_time_args=reader_ct_args,
                    runtime_args=group_rt_args,
                    common_runtime_args=[input_tensor.buffer_address()],
                    defines=defines,
                    config=reader_config,
                )
            )
            self._writers.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / writer_source),
                    core_ranges=ranges,
                    compile_time_args=writer_ct_args,
                    runtime_args=group_rt_args,
                    common_runtime_args=[output_tensor.buffer_address()],
                    defines=defines,
                    config=writer_config,
                )
            )
        self._kernels = self._readers + self._writers
        if compute_ct_args is not None:
            # Fixed by the op's signature (no compute_kernel_config): a 16-bit DEST holds a bf16
            # value exactly, and the untilize / tilize does no arithmetic for fidelity to act on.
            self._kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / compute_source),
                    core_ranges=all_cores,
                    compile_time_args=compute_ct_args,
                    runtime_args=core_rt_args,
                    defines=defines,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4,
                        fp32_dest_acc_en=False,
                        dst_full_sync_en=False,
                        math_approx_mode=False,
                        bfp8_pack_precise=bfp8_pack_precise_for(plan),
                    ),
                )
            )
        self._descriptor = ttnn.ProgramDescriptor(kernels=self._kernels, semaphores=[], cbs=cbs)

    @staticmethod
    def _shard_window(input_tensor):
        return ttnn.cb_descriptor_from_sharded_tensor(CB_TILE_WINDOW, input_tensor)

    def descriptor_for(self, input_tensor, output_tensor):
        for reader in self._readers:
            reader.common_runtime_args = [input_tensor.buffer_address()]
        for writer in self._writers:
            writer.common_runtime_args = [output_tensor.buffer_address()]
        self._descriptor.kernels = self._kernels
        if self._sharded:
            cbs = list(self._descriptor.cbs)
            cbs[0] = self._shard_window(input_tensor)
            self._descriptor.cbs = cbs
        return self._descriptor
