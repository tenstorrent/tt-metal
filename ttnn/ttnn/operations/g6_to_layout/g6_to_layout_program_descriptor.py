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
    packer_tilize    (R6): bfloat8_b output: the reader conditions the rows for the bfp8 packer
                           before the push.

Interleaved work unit: one tile of the flattened (tile_row, tile_col) space, split over the grid
in contiguous row-major tile ranges: an even tile split, or for row_major_to_tile a split on tile-row
boundaries where that is cheaper (_work_split). Blocks are rectangles cut from a core's range (or its
shard) by the walks in kernels/g6_to_layout_block_walk.hpp. Every CB size and kernel arg derives from
the knobs below.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# Stage zones (kernels/g6_to_layout_zones.hpp) are compiled in only for breakdown runs: in the
# profiler build that times the op, each zone execution costs ~51 cycles of a data-movement RISC.
STAGE_ZONES = os.environ.get("G6_TO_LAYOUT_STAGE_ZONES", "0") == "1"
KERNEL_DEFINES = [("G6_STAGE_ZONES", "1")] if STAGE_ZONES else []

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
# Target blocks per core; sets block_rows_tiles below its L1 cap so pipeline fill/drain stays near
# 1/17 of a core's run. Measured against {1 (the L1-cap block), 4, 64}: 5-6% faster than the L1-cap
# block on cases 304 and 1978, 6% faster than 64 on 1978, and within run-to-run spread on 308 (whose
# time is set by DRAM write transactions, not by the block). The zone build spends 4 profiler markers
# per block, so 16 + 2 ragged blocks also stay well inside the 250-marker buffer of a RISC.
PIPELINE_BLOCKS_PER_CORE = 16
# R7's blocks per core. Its per-block fixed cost is two handshakes and one flush, while a smaller block
# smooths each core's DRAM write bursts against the reads and shortens fill/drain. Measured on cases
# 308 / 286 (us): 16 -> 1242 / 289, 64 -> 1144 / 275, 128 -> 1126 / 269, 256 -> 1132 / 273,
# 600 -> 1121 / 318 (286 then moves one tile per block).
SLOT_PIPELINE_BLOCKS_PER_CORE = 128
# Untilize regimes with every image shorter than one tile-row (H < 32): a row costs one write per block
# whatever the block's width, so narrower blocks cost the writer nothing and let the untilize of one
# block overlap the reads of the next. c294 [1,131072]: 20.7 us at the core's whole span, 18.8 at 8.
SHORT_IMAGE_BLOCK_COLS = 8
# Grid-wide bytes per cycle of row reads from L1 banks above which the reads congest and collapse; an
# L1 source spaces each core's row reads to stay under it (kernels/g6_to_layout_row_issue.hpp). Under
# the NoC checkerboard half the row reads ride NoC1, and rows up to L1_ROW_READ_UNPACED_MAX_BYTES no
# longer collapse unpaced: pacing them only throttled the reader (Perf 2, us, paced -> unpaced: c49
# 16.65 -> 14.20, c38 29.0 -> 25.6, c30 8.70 -> 7.65, c21 4.12 -> 3.36). 1-KB rows at 37 tiles per core
# still lose 18% unpaced, so longer rows keep the pacing.
L1_ROW_READ_GRID_BYTES_PER_CYCLE = 780
L1_ROW_READ_UNPACED_MAX_BYTES = 512
# Reader / writer NoCs swapped on every other core (checkerboard on logical x + y), so the grid's
# all-to-all row and tile traffic is spread over both NoCs instead of every write on NoC1 (Perf 1, us:
# c37 6.50 -> 4.77, c29 3.66 -> 3.23, c272 16.2 -> 10.0, c296 58.0 -> 38.3, c301 102 -> 90, c2006 3.45
# -> 3.13, c2040 4.79 -> 4.45; c49 15.5 -> 17.4). Carved out where measured slower:
#   staged_reorder with more than STAGED_CHECKERBOARD_MAX_CORE_TILES tiles on a core: its DRAM-bound
#     bf16 reads/writes run best on reader NoC0 / writer NoC1 (c1998 at 6 tiles per core 7.54 -> 7.82,
#     c295 11.7 -> 12.4, c283 362 -> 412, c304 2691 -> 2789, c2036 26.4 -> 27.3; c2017 at 4: flat);
#   the face regimes: their DRAM-bound run writes measured 1497 vs 866 us on NoC0 (Refinement 3).
# Column or row parity instead of x + y measured slower on the L1 RM->TILE cells (c38 28.9 -> 36.6).
# The ROW_MAJOR -> TILE regimes writing a DRAM output with images shorter than a tile-row take column
# parity instead (_swap_parity): the grid is 11 wide, so x + y parity equals the parity of a core's
# index in the split, and with 4-tile cores the even cores then write banks 0-3 only on NoC1 and the
# odd cores banks 4-7 only on NoC0 (Perf 2, us: c2022 4.97 -> 3.52, c1989 6.29 -> 5.69, c1991 2.79 ->
# 2.57; tall DRAM cells lose with it, c296 +6.8%).
NOC_CHECKERBOARD = True
STAGED_CHECKERBOARD_MAX_CORE_TILES = 4
# Row-aligned work split (Perf 2, perf_experiments/row_aligned_split). The even tile split cuts a
# tile-row at almost every core boundary, and every tile-row a core touches costs it one row
# transaction per live row plus a whole nominal block (handshake and tilize), however few of the
# row's tiles it owns. Regimes that may take the row-aligned split instead: row_major_to_tile only.
# Measured and left on the tile split: staged_reorder (c271 +25%, c295 +3.6%, the rest flat),
# packer_tilize (its reader's per-byte bfp8 conditioning follows the busiest core's bytes: +34% and
# +40% on two R >= G cells), packer_untilize (-4 to -6% on finite inputs, but +35% / +49% on inputs
# with 1% NaN datums, whose patch path follows the busiest core's bytes).
ROW_ALIGNED_SPLIT_REGIMES = ("row_major_to_tile",)
# Busiest-core cost of a split in tiles: its tiles + ROW_TRANSACTION_TILES per row transaction (one
# live row of one tile-row it touches).
ROW_TRANSACTION_TILES = 0.25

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
# R5/R6 bank-run stage (row reader scratch, never pushed): one nominal block, DRAM interleaved input only.
CB_RUN_STAGE = 7

# A cb_nan_marks page (one per tile-row, kernels/g6_to_layout_bfp8_nan_marks.hpp) is a 16-B header
# (summary word) and one NanMarks record per tile column: a 64-bit bitmap of the tile's 64 bfp8 groups
# plus one 16-bit datum mask per group.
NAN_MARKS_ROW_HEADER_BYTES = 16
NAN_MARK_RECORD_BYTES = 8 + 2 * (4 * FACE_HW)
# cb_nan_marks pages are rounded up to this; it is never a NoC endpoint, so only RISC access alignment.
NAN_MARKS_PAGE_ALIGN = 16

# Largest one-packet NoC transfer (Blackhole NOC_MAX_BURST_SIZE).
NOC_MAX_PACKET_BYTES = 16384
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
    return _round_up(NAN_MARKS_ROW_HEADER_BYTES + block_cols_tiles * NAN_MARK_RECORD_BYTES, NAN_MARKS_PAGE_ALIGN)


def _slot_image_bytes(block_rows_tiles, stage_rows, slot_bytes):
    return block_rows_tiles * stage_rows * slot_bytes


def _max_block_tiles(regime, stage_rows, out_l1_share, in_tile_bytes, out_tile_bytes, slot_bytes, input_dram_banks=0):
    # The face regimes' reader tags a block's face reads (two per tile) with one trid, whose outstanding
    # count is capped.
    if regime == FACE_DIRECT:
        return min((L1_BUDGET_BYTES - out_l1_share) // (ROW_DEPTH * LEFT_SLOT_BYTES), _MAX_TRID_OUTSTANDING // 2)
    if regime == SAME_BANK_SLOT_WRITES:
        per_tile = SLOT_FACES_DEPTH * LEFT_SLOT_BYTES + SLOT_IMAGE_DEPTH * _slot_image_bytes(1, stage_rows, slot_bytes)
        return min((L1_BUDGET_BYTES - out_l1_share) // per_tile, _MAX_TRID_OUTSTANDING // 2)
    if regime in _TO_TILE_REGIMES:
        # A DRAM interleaved input may also take the bank-run stage (one nominal block).
        run_stage = TILE_BYTES if input_dram_banks else 0
        return (L1_BUDGET_BYTES - out_l1_share) // (
            TILE_BLOCK_DEPTH * TILE_BYTES + run_stage + ROW_DEPTH * out_tile_bytes
        )
    if regime == STAGED_REORDER:
        return (L1_BUDGET_BYTES - out_l1_share) // ((TILE_BLOCK_DEPTH + ROW_DEPTH) * TILE_BYTES)
    # A tile-row's marks page costs at most one record per tile plus its header and rounding, charged
    # per tile so the bound holds for any block width.
    marks_budget = L1_BUDGET_BYTES - out_l1_share
    marks_per_tile = NAN_MARKS_DEPTH * (NAN_MARK_RECORD_BYTES + NAN_MARKS_ROW_HEADER_BYTES + NAN_MARKS_PAGE_ALIGN)
    if regime == PACKER_UNTILIZE:
        return marks_budget // (TILE_BLOCK_DEPTH * in_tile_bytes + ROW_DEPTH * TILE_BYTES + marks_per_tile)
    assert regime == SHARDED_IN_PLACE, regime
    # The input tile window is the caller's resident shard, outside the op's budget.
    return marks_budget // (ROW_DEPTH * TILE_BYTES + marks_per_tile)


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
    # R5/R6: tile-rows of full-width blocks are read as DRAM bank runs (cb_run_stage allocated).
    bank_runs: bool = False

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
            "tile_block_depth": (
                TILE_BLOCK_DEPTH if self.regime in (STAGED_REORDER, PACKER_UNTILIZE) + _TO_TILE_REGIMES else None
            ),
            "nan_marks_depth": (
                self.cb_bytes[CB_NAN_MARKS] // self.nan_marks_page_bytes
                if self.regime in _BFP8_UNTILIZE_REGIMES
                else None
            ),
            "row_depth": ROW_DEPTH,
            "bank_runs": self.bank_runs,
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


def _row_aligned_split(grid_x, grid_y, geometry):
    """_tile_split's result with every core's range on tile-row boundaries: R >= G tile-rows ->
    whole tile-rows per core (larger shares last); R < G -> each tile-row
    cut into min(C, G // R) near-equal column pieces, one piece per core."""
    rows, cols = geometry.tensor_rows_tiles, geometry.tensor_cols_tiles
    cores = grid_x * grid_y
    ranges = []
    if rows >= cores:
        per, extra = divmod(rows, cores)
        g = 0
        # The extra tile-rows go to the last cores, the bottom grid rows, whose NoC traffic finishes
        # first (core spans are graded by grid row): c30 7.99 -> 7.30 us, c38 26.5 -> 25.1, c277 23.6
        # -> 23.0 against the larger shares first.
        for k in range(cores):
            n = per + (1 if k >= cores - extra else 0)
            ranges.append((g * cols, n * cols))
            g += n
    else:
        pieces = min(cols, cores // rows)
        per, extra = divmod(cols, pieces)
        for g in range(rows):
            c = 0
            for k in range(pieces):
                n = per + (1 if k < extra else 0)
                ranges.append((g * cols + c, n))
                c += n
    num_cores = len(ranges)
    all_cores = ttnn.num_cores_to_corerangeset(num_cores, ttnn.CoreCoord(grid_x, grid_y), True)
    core_args = [((k % grid_x, k // grid_x), r) for k, r in enumerate(ranges)]
    return num_cores, all_cores, core_args, max(n for _, n in ranges)


def _tile_row_segments(geometry, core_args):
    """Tile-row segments of a split: the tile-rows each core touches, summed over the cores."""
    cols = geometry.tensor_cols_tiles
    return sum((b + n - 1) // cols - b // cols + 1 for _, (b, n) in core_args)


def _busiest_core_cost(geometry, core_args):
    cols = geometry.tensor_cols_tiles

    def row_transactions(b, n):
        return sum(
            min(TILE_HW, geometry.height - (g % geometry.image_rows_tiles) * TILE_HW)
            for g in range(b // cols, (b + n - 1) // cols + 1)
        )

    return max(n + ROW_TRANSACTION_TILES * row_transactions(b, n) for _, (b, n) in core_args)


def _work_split(grid_x, grid_y, geometry, regime, source_in_dram):
    """The interleaved split: the even tile split, or the row-aligned one for ROW_ALIGNED_SPLIT_REGIMES
    when (1) the source is DRAM, every core gets a tile-row (R >= G), tile-rows hold 32 rows (H >= 32)
    and the tile split cuts at least G / 2 tile-rows: the time then follows the grid's DRAM row-read
    count, 32 more reads per cut tile-row (c277 -10%, c301 -3%, at up to 1.6x the busiest core's
    bytes); or (2) its busiest core costs no more than the tile split's (_busiest_core_cost)."""
    tile = _tile_split(grid_x, grid_y, geometry)
    if regime not in ROW_ALIGNED_SPLIT_REGIMES:
        return tile
    aligned = _row_aligned_split(grid_x, grid_y, geometry)
    cores = grid_x * grid_y
    cut_rows = _tile_row_segments(geometry, tile[2]) - _tile_row_segments(geometry, aligned[2])
    if source_in_dram and geometry.tensor_rows_tiles >= cores and geometry.height >= TILE_HW and 2 * cut_rows >= cores:
        return aligned
    if _busiest_core_cost(geometry, aligned[2]) <= _busiest_core_cost(geometry, tile[2]):
        return aligned
    return tile


def compute_plan(
    shape,
    grid,
    *,
    output_in_l1,
    num_l1_banks,
    out_alignment,
    dtype=ttnn.bfloat16,
    in_tile_bytes=TILE_BYTES,
    shard=None,
    to_tile=False,
    out_dtype=ttnn.bfloat16,
    out_tile_bytes=TILE_BYTES,
    source_in_dram=True,
    input_dram_banks=0,
):
    """Regime, core assignment and block extents of one call. The regime depends on the shape, the
    input dtype and layout, the output dtype and alignment and whether the input is sharded, never
    on the grid.
    A TILE output (to_tile) is split over the same flattened tile space as a TILE input.
    source_in_dram: the input's buffer type (the interleaved split of row_major_to_tile depends on it).
    input_dram_banks: the DRAM bank count when the input is DRAM interleaved, else 0 (R5/R6 bank runs)."""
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

    if regime not in _TO_TILE_REGIMES:
        input_dram_banks = 0
    max_block_tiles = _max_block_tiles(
        regime, stage_rows, out_l1_share, in_tile_bytes, out_tile_bytes, slot_bytes, input_dram_banks
    )
    if max_block_tiles < 1:
        raise RuntimeError(
            f"g6_to_layout: an L1 output of {out_l1_share} B per core leaves no room for one block "
            f"within the {L1_BUDGET_BYTES} B L1 budget"
        )

    if shard is None:
        num_cores, all_cores, core_args, core_tiles_max = _work_split(grid_x, grid_y, geometry, regime, source_in_dram)
        blocks_per_core = SLOT_PIPELINE_BLOCKS_PER_CORE if regime == SAME_BANK_SLOT_WRITES else PIPELINE_BLOCKS_PER_CORE
        short_images = regime in _UNTILIZE_REGIMES and geometry.height < TILE_HW
        block_rows_tiles, block_cols_tiles = _choose_blocking(
            geometry,
            core_tiles_max,
            max_block_tiles,
            blocks_per_core,
            SHORT_IMAGE_BLOCK_COLS if short_images else None,
        )
        blocks_per_core_max = None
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
            CB_ROW_STAGE: TILE_BLOCK_DEPTH * block_tiles * TILE_BYTES,
            CB_TILE_BLOCK: ROW_DEPTH * block_tiles * out_tile_bytes,
        }
        # A bank run is a bank's rows of one tile-row; it pays only when a bank holds two of them. The
        # reader puts each row back in order with one-packet self-aimed reads.
        bank_runs = (
            input_dram_banks > 0
            and block_cols_tiles == geometry.tensor_cols_tiles
            and min(TILE_HW, geometry.height) > input_dram_banks
            and block_cols_tiles * TILE_ROW_BYTES <= NOC_MAX_PACKET_BYTES
        )
        if bank_runs:
            cb_bytes[CB_RUN_STAGE] = block_tiles * TILE_BYTES
    elif regime == PACKER_UNTILIZE:
        block_tiles = block_rows_tiles * block_cols_tiles
        cb_bytes = {
            CB_TILE_WINDOW: TILE_BLOCK_DEPTH * block_tiles * in_tile_bytes,
            CB_ROW_BLOCK: ROW_DEPTH * block_bytes,
            CB_NAN_MARKS: NAN_MARKS_DEPTH * block_rows_tiles * _nan_marks_page_bytes(block_cols_tiles),
        }
    else:
        # A second row-block or marks page only helps when the shard takes more than one block.
        block_tiles = block_rows_tiles * block_cols_tiles
        cb_bytes = {
            CB_ROW_BLOCK: min(ROW_DEPTH, blocks_per_core_max) * block_bytes,
            CB_NAN_MARKS: min(NAN_MARKS_DEPTH, blocks_per_core_max)
            * block_rows_tiles
            * _nan_marks_page_bytes(block_cols_tiles),
        }

    bank_runs = regime in _TO_TILE_REGIMES and CB_RUN_STAGE in cb_bytes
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
        bank_runs=bank_runs,
    )


def _cb(index, total_bytes, page_bytes, core_ranges, data_format=ttnn.bfloat16):
    return ttnn.CBDescriptor(
        total_size=total_bytes,
        core_ranges=core_ranges,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=data_format, page_size=page_bytes)],
    )


def _checkerboard_nocs(plan):
    """Whether every other core swaps its reader and writer NoCs (see NOC_CHECKERBOARD)."""
    if plan.regime in _FACE_REGIMES:
        return False
    if plan.regime == STAGED_REORDER:
        return max(count for _, (_, count) in plan.core_args) <= STAGED_CHECKERBOARD_MAX_CORE_TILES
    return True


def _swap_parity(plan, xy, dram_out):
    """1 for a core whose reader rides NoC1 and writer NoC0 under the checkerboard."""
    x, y = xy
    if plan.regime in _TO_TILE_REGIMES and dram_out and plan.geometry.height < TILE_HW:
        return x % 2
    return (x + y) % 2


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
            row_read_gap = 0
            if input_tensor.memory_config().buffer_type == ttnn.BufferType.L1:
                row_bytes = min(g.width * DATUM_BYTES, plan.block_cols_tiles * TILE_ROW_BYTES)
                checkerboard = NOC_CHECKERBOARD and _checkerboard_nocs(plan)
                if not (checkerboard and row_bytes <= L1_ROW_READ_UNPACED_MAX_BYTES):
                    row_read_gap = _div_up(row_bytes * plan.num_cores, L1_ROW_READ_GRID_BYTES_PER_CYCLE)
            reader_ct_args = geometry_ct_args + [
                CB_ROW_STAGE,
                int(bfp8_out),
                row_read_gap,
                CB_RUN_STAGE,
                int(plan.bank_runs),
            ]
            writer_ct_args = geometry_ct_args + [CB_TILE_BLOCK]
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
            reader_source, writer_source = "g6_to_layout_tile_reader.cpp", "g6_to_layout_staged_writer.cpp"
            reader_ct_args = geometry_ct_args + [CB_TILE_WINDOW, int(sharded), int(bfp8_in), CB_NAN_MARKS]
            writer_ct_args = geometry_ct_args + [CB_ROW_BLOCK, int(sharded), int(bfp8_in), CB_NAN_MARKS]
            compute_source = "g6_to_layout_untilize_compute.cpp"
            compute_ct_args = geometry_ct_args + [CB_TILE_WINDOW, CB_ROW_BLOCK, int(sharded)]
        reader_ct_args += ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
        if plan.regime in _FACE_REGIMES:
            reader_ct_args += reader_out_ct_args
        writer_ct_args += ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()

        core_rt_args = ttnn.RuntimeArgs()
        for (x, y), args in plan.core_args:
            core_rt_args[x][y] = list(args)

        # (core ranges, runtime args, reader config, writer config) per NoC assignment.
        noc_groups = [(all_cores, core_rt_args, ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())]
        if NOC_CHECKERBOARD and _checkerboard_nocs(plan):
            dram_out = output_tensor.memory_config().buffer_type == ttnn.BufferType.DRAM
            noc_groups = []
            for parity, reader_noc, writer_noc in (
                (0, ttnn.NOC.NOC_0, ttnn.NOC.NOC_1),
                (1, ttnn.NOC.NOC_1, ttnn.NOC.NOC_0),
            ):
                group = [(xy, args) for xy, args in plan.core_args if _swap_parity(plan, xy, dram_out) == parity]
                if not group:
                    continue
                group_rt_args = ttnn.RuntimeArgs()
                for (x, y), args in group:
                    group_rt_args[x][y] = list(args)
                ranges = ttnn.CoreRangeSet(
                    [ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for (x, y), _ in group]
                )
                noc_groups.append(
                    (
                        ranges,
                        group_rt_args,
                        ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_1, reader_noc),
                        ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_0, writer_noc),
                    )
                )
        self._readers, self._writers = [], []
        for ranges, group_rt_args, reader_config, writer_config in noc_groups:
            self._readers.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / reader_source),
                    core_ranges=ranges,
                    compile_time_args=reader_ct_args,
                    runtime_args=group_rt_args,
                    common_runtime_args=[input_tensor.buffer_address()],
                    defines=KERNEL_DEFINES,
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
                    defines=KERNEL_DEFINES,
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
                    defines=KERNEL_DEFINES,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4,
                        fp32_dest_acc_en=False,
                        dst_full_sync_en=False,
                        math_approx_mode=False,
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
