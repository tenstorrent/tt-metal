# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_unary program descriptor: reader (NCRISC) -> compute (SFPU f_op) -> writer (BRISC), one program per call.

Blocking Model (op_design.md, binding):
- The three tile axes (image, tile_row, tile_col) are contiguous in interleaved page order and treated identically by
  f, so they fold into one linear `tile` axis.
- Core assignment: flat contiguous ranges of the folded tile index over the FULL compute grid
  (ttnn.split_work_to_cores(grid, tensor_tiles, row_wise=True)); start_tile = prefix sum in row-wise core order.
- Per-core block: block_tiles = max(1, min(units_per_core_group_1, MAX_BLOCK_TILES)) — the whole per-core assignment
  at every target shape, capped by the overlap lamp.
- Read release: release_tiles = max(1, min(READ_RELEASE_TILES, block_tiles)) tiles per push (per-tile push via
  NoC transaction ids, all of a block's reads in flight first).
- Buffer depth: cb_depth = min(BUFFER_DEPTH, max(1, ceil(units_per_core_group_1 / block_tiles))); both streaming CBs
  hold cb_depth * block_tiles pages.
- Issue order (R3, bank_stagger): inside each block, each core rotates its tile order by (core index mod block_tiles);
  reader and writer walk the same order. Compiled in only where block_tiles > 1.
- Work unit (R7 half_tile_units, Perf 1 sub-tile units, Perf 2 on non_aligned cells too, empty units dropped): a tile,
  or on every compute-heavy cell HALF a tile
  (faces 0-1 / 2-3, a contiguous half page), or a QUARTER (one face) where quarters lower the busiest core's load below
  halves; every count above is then in units (one unit = one CB page, its data at the page front, compute in
  VectorMode::R / None).
Every knob is defined once here (MAX_BLOCK_TILES, BUFFER_DEPTH, READ_RELEASE_TILES, EMPTY_FACES_FROM_ZERO_PAGE,
BANK_STAGGER, the R6 / R7 / Perf 1 knobs below) and every count/size is derived from it; all shape-dependent values are runtime
args so a repeated call hits the program cache.

Regimes (one program, one loop nest): `full_tile_stream` (tile_aligned: whole-page reads and writes) and, from R2,
`edge_tile_stream` (non_aligned: CT arg has_edge_tiles = 1). The latter adds per-core position counters (host-computed
start_row / start_col, advanced on device without division), face-granular reads of edge tiles (only the faces that
hold logical data) and the writer's zero fill of every padding element of each edge tile: from R3, empty faces are
written to DRAM straight from a persistent zero page (cb_zero_faces) at the head of each block, and only row / column
tails inside logical faces are zeroed in place before the logical faces' writes. Interior tiles stay on the whole-tile
path.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE_DIM = 32  # tile edge (32x32 tiles, validate() row 5); the op file imports it from here

# --- Blocking knobs (single source of truth) -------------------------------------------------------------------
# Cap on tiles per block (overlap lamp: the reader pushes a block after one barrier, so compute's first tile waits
# for the whole block; catalog `double_buffer` measured read throughput flat past 4-8 tiles per batch).
MAX_BLOCK_TILES = 8
# Max blocks in flight per streaming CB (reader fills block k+1 while compute drains block k).
BUFFER_DEPTH = 2
# Tiles the reader releases to compute per push (overlap lamp "per-tile push via read transaction ids"): all reads of
# a block are issued first; each release group carries its own NoC transaction id and is pushed as soon as it lands.
# >= block_tiles reproduces the one-barrier-per-block reader; 1 starts compute on the first landed tile.
READ_RELEASE_TILES = 1
# edge_tile_stream writer (R3): True writes each edge tile's EMPTY faces (padding only) to DRAM straight from a
# persistent zero page, issued at the head of each block before the writer waits on compute (they depend on no input),
# and writes only the logical faces from the computed page; only row / column tails inside logical faces are zeroed in
# place. False is R2's writer: every padding element zeroed in place by NoC loopback, then one whole-page write.
EMPTY_FACES_FROM_ZERO_PAGE = True
# bank_stagger (catalog `bank_stagger`, R3): each core rotates its issue order inside every block by
# (core index mod block_tiles), so cores whose blocks start on the same DRAM bank send their first transfers to
# different banks. Reader and both writer passes walk the same order (aten_unary::for_each_block_tile). Compiled in only
# where a rotation exists (block_tiles > 1); False = natural page order everywhere (rotation is a compile-time 0).
BANK_STAGGER = True
# --- R6 knobs -----------------------------------------------------------------------------------------------------
# Dataflow-order levers for COMPUTE-HEAVY cells (READ_LEAD_TILES, HEAVY_CORES_BOTTOM_WEST): they make compute start
# early on the cores that have the most of it. A cell counts as compute-heavy unless its op is DM-bound at every shape:
# the exact family (a few SFPU instructions per tile, Phase 0-R3) or an op whose SFPU pass the tile scope below has
# shrunk (a sfpu_tile_scope other than RC). On DM-bound cells the levers only reorder or delay the DRAM
# stream: measured +8-10% (lead) on neg bf16 (1,16,128,64) / square bf16 (1,128,3072), and +10% (heavy cores moved) on
# the write-bound rsqrt (1,128,16,1) column. On compute-heavy cells: exp f32 (1,16,128,128) -15%, exp bf16 -8%.
DM_BOUND_OPS = frozenset({"neg", "abs", "relu", "square"})
# Read lead: the reader issues the first READ_LEAD_TILES tiles of its range (rounded up to whole release groups) ALONE,
# releases them to compute as soon as they land, and only then issues the rest of its first block, so every core's
# first tile is queued at the DRAM banks ahead of any core's later ones. 0 = off (all of a block's reads at once).
READ_LEAD_TILES = 1
# Heavy cores bottom-west: the cores of the larger work-split group (ceil(T / cores) tiles) are the ones nearest the
# grid's bottom-left corner (ranked by rows from the bottom + columns from the west; ties in row-wise order) instead of
# the first in row-wise order. Measured on this p150b grid: the bottom rows' NoC0 reads land first (exp f32: the top
# rows' three tiles all landed at ~3 us of a 6.8 us op, the bottom rows' at ~1.4 us) and the west columns' NoC1 writes
# drain first (x = 14-15 finish ~1.5 us after their compute). exp f32: row-wise first 6.8 us, bottom rows 6.2 us,
# bottom-west 5.8 us. False = split_work_to_cores' order (heavy cores first in row-wise order).
HEAVY_CORES_BOTTOM_WEST = True
# Heavy cores west (Perf 2, the static form of perf_experiments/write_balance): on the exact family (DM_BOUND_OPS) the
# larger work-split group takes the west-most columns (cores column-major from the west, by logical x: no per-board
# table), the smaller group the east ones. write_balance measured the writer's NoC1 DRAM writes completing 2-3x slower on
# the east (and middle-to-south) cores than on the west ones, for the same tiles (writes-only ablation: 2.3 -> 8.3 us
# across square f32 (1,128,16,128); the same gradient on chips 0 and 1, correlation 0.96), while reads show no gradient.
# Measured (3 interleaved reps, chip 0) vs split_work_to_cores' row-wise order: neg int32 (2,3,64,512) -5.9%, abs bf16
# (2,3,64,512) -6.3% (82 cores with 2 tiles, 28 with 1); relu / square f32 / square bf16 / neg bf16 / square f32
# (1,128,16,128) -0.4..-1.8%, square int32 +2.0% (flat); whole-op vs the op before Perf 2 (4 reps): neg int32 -5.6%,
# abs bf16 +0.7%. Carve-out, measured regression: the scoped DM-bound cells of the
# other ops (sfpu_tile_scope shrank their SFPU pass) keep row-wise order: rsqrt f32 (1,128,16,1) +3.8%, silu bf16
# (1,1,3072) +11.5%. write_balance's calibrated weighted split (-10% on neg int32 / abs bf16, -4% on the square
# column-row cell) is not graduated: it needs per-device calibration launches and a host readback inside the op call.
DM_HEAVY_CORES_WEST = True
# Grid synchronization lamp (op_design Perf lamps): the fewest cores with the full grid's busiest-core load,
# ceil(T / ceil(T / grid cores)). Measured worse on every compute-heavy cell (cos f32 (1,1024,128) +18%, rsqrt column
# +7%; more cores share the late tail), flat on exp, so it stays off.
GRID_SYNC_CORES = False
# sfpu_tile_scope: True runs the op's SFPU pass only on the faces that hold logical data in EVERY tile, when the
# tensor's edge geometry is uniform (one tile-row per image with <= 16 valid rows -> faces 0-1; one tile-column with
# <= 16 valid columns -> faces 0, 2; both -> face 0); the other faces are padding the writer never writes from the
# computed page. False = RC. Since Perf 1 every op except the exact family (DM_BOUND_OPS, whose kernel_lib structs ignore
# the scope) has a scoped compute element (aten_unary_compute.cpp), so the scope applies to all of them (R6 / R7 had it
# for rsqrt and silu only).
SFPU_TILE_SCOPE = True
# Column-tail staging (edge_tile_stream writer with EMPTY_FACES_FROM_ZERO_PAGE): on a shape whose last tile-column holds
# at most COLUMN_TAIL_STAGING_MAX_COLS valid columns, each column-edge tile's logical faces (face 0 and, with > 16 valid
# rows, face 2) are built in a per-slot staging face whose padding columns stay zero for the whole launch: the writer
# copies the valid columns (load + store per element) and writes the face from there, instead of storing
# (16 - columns) zeros per face row in place. The staging faces cost one loopback zero per launch; measured on the
# NoC-bound 540-tile corner shapes (9,5,70,96+c) f32: c = 1 -9%, c = 2 -3%, c = 3 +4%, c = 4 +5% (2c accesses vs
# 16 - c stores per face row no longer outweigh the zero); on the rsqrt (1,128,16,1) column (c = 1) -6.5%, bf16 -20%.
COLUMN_TAIL_STAGING = True
COLUMN_TAIL_STAGING_MAX_COLS = 2
# --- R7 / Perf 1 knobs ----------------------------------------------------------------------------------------------
# Sub-tile work units (R7 half_tile_units for silu; Perf 1 for every compute-heavy op): the work unit is HALF a tile
# (faces 0-1 or 2-3, a contiguous half page; compute VectorMode::R) or a QUARTER (one face; VectorMode::None) instead of
# a tile, each at the front of its own CB page. Same bytes, 2x / 4x the NoC transactions. Measured (Perf 1,
# perf_experiments/fractional_units): halves win on every compute-heavy cell (-8.5..-22%), even where they do not lower
# the busiest core's load (192 tiles on 110 cores: 2 tiles either way, erf -9%, sigmoid -13%), by finer DM / compute
# pipelining (a smaller first read and last write); quarters win where they lower the busiest core's load below halves
# (ceil(4T / cores) < 2 ceil(2T / cores): 192 tiles, sigmoid -19%, gelu_tanh f32 -22%) and lose where they do not (exp
# f32 256 tiles +4..+12%, silu 384 tiles +12..+22%: 4x the DRAM transactions starve compute).
# Carve-outs (_unit_shift): tile_aligned only (the edge-tile machinery reads / zero-fills per tile); TILE_UNIT_OPS keep
# tiles; QUARTER_UNIT_EXCLUDED_OPS stop at halves. False = tile units everywhere.
SUB_TILE_UNITS = True
# The exact family: a few SFPU instructions per tile, DM-bound at every shape; sub-tile units only add NoC transactions
# there. Measured (Perf 1, sub-tile vs tile units, 2 interleaved reps): neg bf16 (1,16,128,64) +14.3%, abs bf16
# (2,3,64,512) +15.6%, relu bf16 (64,4096) +13.0%, square bf16 (1,128,1024) +7.0%, neg bf16 (1,128,3072) +6.6%, square
# int32 (1,128,1024) +6.5%, square f32 (1,128,1024) +3.4%, neg int32 (2,3,64,512) -2.0% (flat): one rule for the family.
TILE_UNIT_OPS = DM_BOUND_OPS
# reciprocal (an SFPLOADMACRO pipeline, the lightest compute-heavy op): quarters measured slower than halves at 128 tiles
# (2670 vs 2340 ns) and +5.9% vs tiles at 192 tiles: 4x the DRAM transactions outweigh its SFPU saving.
QUARTER_UNIT_EXCLUDED_OPS = frozenset({"reciprocal"})
# Read window (compute-heavy cells, like the read lead): the reader keeps at most READ_WINDOW_TILES tiles (whole release
# groups) in flight per core after the lead, releasing the oldest before issuing the next. Measured on silu
# (1,128,3072) bf16 (half units): with every remaining read issued at once, the grid-wide burst landed each core's SECOND
# unit at 2.5 us, 1.7 us after its first, and compute idled ~0.9 us on it; compute consumes a unit every ~0.7 us, so a
# narrow window keeps it fed while the banks serve every core's next unit first. 0 = unlimited (pre-R7 reader).
READ_WINDOW_TILES = 2
# Empty faces on the reader's NoC (with EMPTY_FACES_FROM_ZERO_PAGE): True moves the zero page and the empty-face DRAM
# writes of every edge tile from the writer to the reader, which issues them on ITS NoC right after each block's reads.
# Measured slower on every target-like shape (rsqrt column +13%, square (1,128,16,128) f32 +5% / bf16 +37%, one-row
# images +21%; catalog `noc_placement`: writes on the read NoC), faster only on a NoC1-bound 540-tile corner shape
# (-7%): parked off.
EMPTY_FACES_BY_READER = False

# --- Perf 2 knobs -----------------------------------------------------------------------------------------------
# Row scope (perf_experiments/row_scope): on a top-faces geometry (one tile-row per image with r <= 16 valid rows, the
# decode shapes (..., 1, W): VectorMode R / None) every unit's logical rows are face rows 0..r-1 of the faces it visits,
# so the SFPU runs only the iterations covering them. One SFPU iteration is 4 DEST face rows x 8 columns of one parity,
# walked [rows 0-3 even, rows 0-3 odd, rows 4-7 even, ...] (measured, row_scope test_iteration_map), so
# SFPU_ROWS_PER_ITERATION_PAIR face rows per 2 iterations: RI = 2 ceil(r / 4). Rows past r are padding the writer never
# writes from the computed page. Measured on decode cells (bit-identical): silu bf16 (1,1,3072) -21%, gelu_tanh bf16 -21%,
# erf bf16 -21%, gelu bf16 -33%, rsqrt bf16 (1,1,2048) -17%, exp f32 (1,1,4096) -14%, silu (1,7,3072) -14%; sin f32 and
# the exact family flat. Tiles, halves and quarters alike (a sub-tile unit of such a geometry is a top face / top half).
# False = 8 iterations (the whole face) always.
SFPU_ROW_SCOPE = True
SFPU_ITERATIONS_PER_FACE = 8
SFPU_ROWS_PER_ITERATION_PAIR = 4
# Units under row scope (_unit_shift's carve-out): where row scope cuts a face to <= this many iterations, each tile's
# compute is a fraction of a face pass and sub-tile units only add NoC transactions, so the unit is a tile. Measured
# (Perf 2, quarters + row scope vs tiles + row scope, 3 interleaved reps, 128-tile decode rows): r = 1 (RI 2) tiles
# exp f32 -12.0%, silu bf16 -21.7%, gelu bf16 -16.5%, sin f32 -13.9%; r = 5 (RI 4) silu -13.5%, exp -11.2%. r = 9 (RI 6)
# is mixed (silu -3.5%, exp -5.2%, gelu +5.6%) and r = 13 / 16 (RI 8) favour quarters (+0.7..+7.6% for tiles), so units
# stay there.
ROW_SCOPED_TILE_UNITS_MAX_ITERATIONS = 4

# --- Circular buffers ------------------------------------------------------------------------------------------
CB_INPUT_TILES = 0  # x tiles: reader -> compute
CB_OUTPUT_TILES = 16  # y tiles: compute -> writer
CB_ZERO_FACES = 17  # persistent zero page: zeroed once and read by the writer only (edge_tile_stream, R3)
CB_TAIL_STAGING = 18  # column-tail staging faces: 2 per block slot, writer only (narrow column edges, R6)
FACES_PER_TILE = 4  # 2x2 faces of 16x16 (validate() row 5)
FACE_DIM = TILE_DIM // 2
# llk VectorMode (tt_llk llk_defs.h): the faces an SFPU pass visits.
VECTOR_MODE_FACE0, VECTOR_MODE_R, VECTOR_MODE_C, VECTOR_MODE_RC = 0, 1, 2, 4
MAX_EMPTY_FACES = FACES_PER_TILE - 1  # face 0 always holds logical data; kernels: aten_unary::MAX_EMPTY_FACES

# unpack_to_dest_mode is one entry per CB id; sized for the largest CB count across architectures.
MAX_CIRCULAR_BUFFERS = 64


def op_define(op: str) -> str:
    """One compute variant per op: ATEN_UNARY_OP_<NAME> selects the SFPU element in the compute kernel at compile time.
    Derived from the op name (no second op list to keep in sync with SUPPORTED); an op without a branch in the compute
    kernel fails its build with the kernel's #error."""
    return f"ATEN_UNARY_OP_{op.upper()}"


def _div_up(a: int, b: int) -> int:
    return -(-a // b)


def _tile_geometry(x: ttnn.Tensor):
    """Alignment-aware geometry of the folded tile axis (rank < 2 defaults H = 1, W = 1).

    Returns (tensor_tiles, tensor_row_tiles, tensor_col_tiles, last_row_valid, last_col_valid); last_*_valid in
    [1, TILE_DIM] are the valid rows / columns of the last tile-row / tile-column of each image (TILE_DIM when aligned).
    """
    shape = list(x.shape)
    H = shape[-2] if len(shape) >= 2 else 1
    W = shape[-1] if len(shape) >= 1 else 1
    num_images = 1
    for d in shape[:-2]:
        num_images *= d
    tensor_row_tiles = _div_up(H, TILE_DIM) if H > 0 else 0
    tensor_col_tiles = _div_up(W, TILE_DIM) if W > 0 else 0
    tensor_tiles = num_images * tensor_row_tiles * tensor_col_tiles
    last_row_valid = H - TILE_DIM * (tensor_row_tiles - 1) if H > 0 else TILE_DIM
    last_col_valid = W - TILE_DIM * (tensor_col_tiles - 1) if W > 0 else TILE_DIM
    return tensor_tiles, tensor_row_tiles, tensor_col_tiles, last_row_valid, last_col_valid


def _sfpu_vector_mode(tensor_row_tiles: int, tensor_col_tiles: int, last_row_valid: int, last_col_valid: int) -> int:
    """sfpu_tile_scope: the faces holding logical data in every tile (a tile-row / tile-column count of 1 makes every
    tile's rows / columns valid equal last_*_valid). RC unless SFPU_TILE_SCOPE and the geometry is uniform."""
    top_faces_only = SFPU_TILE_SCOPE and tensor_row_tiles == 1 and last_row_valid <= FACE_DIM
    left_faces_only = SFPU_TILE_SCOPE and tensor_col_tiles == 1 and last_col_valid <= FACE_DIM
    if top_faces_only and left_faces_only:
        return VECTOR_MODE_FACE0
    if top_faces_only:
        return VECTOR_MODE_R
    if left_faces_only:
        return VECTOR_MODE_C
    return VECTOR_MODE_RC


def _sfpu_row_iterations(sfpu_vector_mode: int, tensor_row_tiles: int, last_row_valid: int) -> int:
    """Row scope: SFPU iterations per visited face. Every unit's logical rows are face rows 0..r-1 of the faces it visits
    exactly when the scope is top faces (R / None) and the images are one tile-row of r = last_row_valid <= 16 rows."""
    if not SFPU_ROW_SCOPE or tensor_row_tiles != 1 or last_row_valid > FACE_DIM:
        return SFPU_ITERATIONS_PER_FACE
    if sfpu_vector_mode not in (VECTOR_MODE_R, VECTOR_MODE_FACE0):
        return SFPU_ITERATIONS_PER_FACE
    return 2 * _div_up(last_row_valid, SFPU_ROWS_PER_ITERATION_PAIR)


def _work_split(device, tensor_tiles: int, heavy_cores_bottom_west: bool, heavy_cores_west: bool = False):
    """[(core, core_tiles, start_tile)] in row-wise core order, the participating CoreRangeSet, and the group-1 load
    (the busiest core's). heavy_cores_bottom_west gives the group-1 loads to the cores nearest the bottom-left (R6);
    heavy_cores_west to the west-most columns (Perf 2, DM_HEAVY_CORES_WEST);
    page ranges stay contiguous in the core order used."""
    if tensor_tiles == 0:
        # Zero-volume tensor: still one dispatch, on one core that loops zero times.
        core = ttnn.CoreCoord(0, 0)
        return [(core, 0, 0)], ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]), 0

    grid = device.compute_with_storage_grid_size()
    grid_cores = grid.x * grid.y
    # Grid synchronization lamp: the fewest cores with the full grid's busiest-core load.
    cores_used = _div_up(tensor_tiles, _div_up(tensor_tiles, grid_cores)) if GRID_SYNC_CORES else grid_cores
    (
        _num_cores,
        all_cores,
        core_group_1,
        _core_group_2,
        units_per_core_group_1,
        units_per_core_group_2,
    ) = ttnn.split_work_to_cores(ttnn.num_cores_to_corerangeset(cores_used, grid, True), tensor_tiles, row_wise=True)

    cores = ttnn.corerange_to_cores(all_cores, None, True)
    if heavy_cores_bottom_west:
        # stable sort: ties keep row-wise order
        cores = sorted(cores, key=lambda core: (grid.y - 1 - core.y) + core.x)
    elif heavy_cores_west:
        cores = sorted(cores, key=lambda core: core.x)  # stable: column-major from the west
    heavy_cores = len(ttnn.corerange_to_cores(core_group_1, None, True))
    loads = [units_per_core_group_1] * heavy_cores + [units_per_core_group_2] * (len(cores) - heavy_cores)

    assignment = []
    start_tile = 0
    for core, core_tiles in zip(cores, loads):
        assignment.append((core, core_tiles, start_tile))
        start_tile += core_tiles
    assert start_tile == tensor_tiles, f"work split covers {start_tile} of {tensor_tiles} tiles"
    return assignment, all_cores, units_per_core_group_1


# --- Edge sub-tile units (Perf 2, perf_experiments/edge_subtile_units) ---------------------------------------------
# On a non_aligned (edge_tile_stream) cell the unit axis is image x tile_row x tile_col x sub with every EMPTY unit (no
# logical data: the bottom half of a tile with <= 16 valid rows, the right quarters of a tile with <= 16 valid columns)
# dropped: it is never read, computed or written as a unit; its faces are among the tile's zero spans, written from the
# zero page by the core that owns the tile's sub 0 (which always holds data). Every tile of a (row class, column class)
# has the same units, so the axis has a closed form (UnitAxis; aten_unary::EdgeUnitCursor walks it on device).


def _unit_extent(unit_shift: int, sub: int, rows: int, cols: int):
    """(valid rows, valid columns) of unit `sub` of a tile with `rows` x `cols` valid (aten_unary::EdgeUnitCursor)."""
    unit_rows = TILE_DIM if unit_shift == 0 else FACE_DIM
    unit_cols = FACE_DIM if unit_shift == 2 else TILE_DIM
    row0 = FACE_DIM * (sub if unit_shift == 1 else (sub >> 1 if unit_shift == 2 else 0))
    col0 = FACE_DIM * (sub & 1) if unit_shift == 2 else 0
    return min(max(rows - row0, 0), unit_rows), min(max(cols - col0, 0), unit_cols)


def _tile_subs(unit_shift: int, rows: int, cols: int):
    """The units of a tile that hold logical data, in order (the empty ones are dropped from the unit axis)."""
    subs = []
    for sub in range(1 << unit_shift):
        r, c = _unit_extent(unit_shift, sub, rows, cols)
        if r > 0 and c > 0:
            subs.append(sub)
    return subs


class UnitAxis:
    """The folded unit axis of an edge_tile_stream tensor: image x tile_row x tile_col x sub, empty units dropped.
    Closed form (no per-unit host loop): every tile of a (row class, column class) has the same units."""

    def __init__(self, unit_shift, tensor_tiles, row_tiles, col_tiles, last_row_valid, last_col_valid):
        self.shift, self.Ht, self.Wt = unit_shift, row_tiles, col_tiles
        self.Rl, self.Cl = last_row_valid, last_col_valid
        self.subs = {
            (r, c): _tile_subs(unit_shift, r, c) for r in {TILE_DIM, last_row_valid} for c in {TILE_DIM, last_col_valid}
        }
        self.images = tensor_tiles // (row_tiles * col_tiles) if tensor_tiles else 0
        self.units_full_row = self._row_units(TILE_DIM)
        self.units_per_image = (row_tiles - 1) * self.units_full_row + self._row_units(last_row_valid)
        self.units = self.images * self.units_per_image

    def _row_units(self, rows):
        return (self.Wt - 1) * len(self.subs[(rows, TILE_DIM)]) + len(self.subs[(rows, self.Cl)])

    def locate(self, unit):
        """(tile page, sub, tile_row, tile_col) of the unit-axis index `unit`."""
        image, rem = divmod(unit, self.units_per_image)
        full_rows_units = (self.Ht - 1) * self.units_full_row
        if rem < full_rows_units:
            row, rem = divmod(rem, self.units_full_row)
            rows = TILE_DIM
        else:
            row, rem, rows = self.Ht - 1, rem - full_rows_units, self.Rl
        per_full_col = len(self.subs[(rows, TILE_DIM)])
        if rem < (self.Wt - 1) * per_full_col:
            col, k = divmod(rem, per_full_col)
            cols = TILE_DIM
        else:
            col, k, cols = self.Wt - 1, rem - (self.Wt - 1) * per_full_col, self.Cl
        tile = (image * self.Ht + row) * self.Wt + col
        return tile, self.subs[(rows, cols)][k], row, col


def _unit_shift(device, op: str, geometry) -> int:
    """Sub-tile work units (SUB_TILE_UNITS): log2(units per tile) -- 1 (halves), or 2 (quarters) where quarters lower the
    busiest core's load below halves on the full grid (ceil(4T / C) < 2 ceil(2T / C); GRID_SYNC_CORES keeps the full
    grid's busiest-core load by construction), on tile_aligned and non_aligned cells alike (Perf 2: edge sub-tile units,
    empty units dropped). 0 (tiles) only in the carve-outs:
    - TILE_UNIT_OPS (the exact family: measured regression, Perf 1 / Perf 2);
    - a non_aligned geometry on which the unit axis IS the tile axis (every tile's data in one unit: one tile-row of
      <= 16 rows for halves, plus one tile-column of <= 16 columns for quarters). There sfpu_tile_scope already narrows
      each tile's SFPU pass, and units only add handshakes: measured +3.8% (quarters, rsqrt (1,128,16,1) f32) and
      +2.1% (halves, silu (1,1,3072) bf16);
    - a row-scoped geometry whose faces run <= ROW_SCOPED_TILE_UNITS_MAX_ITERATIONS SFPU iterations (decode rows of
      r <= 8 valid rows): measured regression of quarters vs tiles, 11-22% (see the knob);
    - non_aligned with EMPTY_FACES_FROM_ZERO_PAGE off (inexpressible: R2's in-place writer zeroes and writes whole
      tiles)."""
    tensor_tiles, row_tiles, col_tiles, last_row_valid, last_col_valid = geometry
    has_edge_tiles = last_row_valid < TILE_DIM or last_col_valid < TILE_DIM
    if not SUB_TILE_UNITS or op in TILE_UNIT_OPS or tensor_tiles == 0:
        return 0
    if has_edge_tiles and not EMPTY_FACES_FROM_ZERO_PAGE:
        return 0
    grid = device.compute_with_storage_grid_size()
    grid_cores = grid.x * grid.y
    quarters_lower_load = _div_up(4 * tensor_tiles, grid_cores) < 2 * _div_up(2 * tensor_tiles, grid_cores)
    shift = 2 if quarters_lower_load and op not in QUARTER_UNIT_EXCLUDED_OPS else 1
    if has_edge_tiles and UnitAxis(shift, *geometry).units == tensor_tiles:
        return 0
    row_iterations = _sfpu_row_iterations(VECTOR_MODE_R, row_tiles, last_row_valid)  # a top-faces unit's iterations
    if has_edge_tiles and row_iterations <= ROW_SCOPED_TILE_UNITS_MAX_ITERATIONS:
        return 0
    return shift


def _compute_config(dtype) -> ttnn.ComputeConfigDescriptor:
    """Fixed compute config: float32 math (fp32 DEST), HiFi4, exact SFPU (no approx mode)."""
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    if dtype in (ttnn.float32, ttnn.int32):
        # 32-bit inputs go straight to DEST (no TF32 truncation through srcA).
        modes = [ttnn.UnpackToDestMode.Default] * MAX_CIRCULAR_BUFFERS
        modes[CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes
    return config


def create_program_descriptor(x: ttnn.Tensor, output: ttnn.Tensor, op: str) -> ttnn.ProgramDescriptor:
    device = x.device()

    # ========== Geometry of the folded tile axis ==========
    tensor_tiles, tensor_row_tiles, tensor_col_tiles, last_row_valid, last_col_valid = _tile_geometry(x)
    # edge_tile_stream iff some tile has padding (alignment == "non_aligned"); tile_aligned compiles the whole-page path.
    has_edge_tiles = int(last_row_valid < TILE_DIM or last_col_valid < TILE_DIM)
    assert tensor_tiles == x.buffer_num_pages(), f"geometry {tensor_tiles} tiles != {x.buffer_num_pages()} pages"
    assert output.buffer_num_pages() == tensor_tiles

    input_page_bytes = x.buffer_page_size()
    assert output.buffer_page_size() == input_page_bytes, "y has x's dtype: the reader's empty-face writes use x's page"
    output_page_bytes = output.buffer_page_size()
    output_elem_bytes = output_page_bytes // (TILE_DIM * TILE_DIM)  # 2 (bf16) / 4 (f32, int32): the zero fill's store

    # ========== SFPU scope + the dataflow-order levers' gate (R6) ==========
    sfpu_vector_mode = _sfpu_vector_mode(tensor_row_tiles, tensor_col_tiles, last_row_valid, last_col_valid)
    sfpu_pass_shrunk = op not in DM_BOUND_OPS and sfpu_vector_mode != VECTOR_MODE_RC
    compute_heavy = op not in DM_BOUND_OPS and not sfpu_pass_shrunk

    # ========== Work unit (R7 / Perf 1 / Perf 2): tiles, or half / quarter tiles on compute-heavy cells ==========
    geometry = (tensor_tiles, tensor_row_tiles, tensor_col_tiles, last_row_valid, last_col_valid)
    unit_shift = _unit_shift(device, op, geometry)
    # edge_tile_stream: the unit axis (empty units dropped); tile_aligned: tiles << unit_shift.
    unit_axis = UnitAxis(unit_shift, *geometry) if has_edge_tiles else None
    tensor_units = unit_axis.units if has_edge_tiles else tensor_tiles << unit_shift
    left_faces_only = SFPU_TILE_SCOPE and tensor_col_tiles == 1 and last_col_valid <= FACE_DIM
    if unit_shift == 1:
        # each unit's half page sits in faces 0-1 of its CB page; on a uniform <= 16-column geometry only its face 0
        # holds data
        sfpu_vector_mode = VECTOR_MODE_FACE0 if has_edge_tiles and left_faces_only else VECTOR_MODE_R
    elif unit_shift == 2:
        sfpu_vector_mode = VECTOR_MODE_FACE0  # each unit's face sits in face 0 of its CB page

    # ========== Row scope (Perf 2): SFPU iterations per visited face ==========
    sfpu_row_iterations = _sfpu_row_iterations(sfpu_vector_mode, tensor_row_tiles, last_row_valid)

    # ========== Work distribution + blocking knobs ==========
    # Every count from here on is in work units (= tiles unless half_tile_units); one unit = one CB page.
    assignment, all_cores, units_per_core_group_1 = _work_split(
        device,
        tensor_units,
        heavy_cores_bottom_west=HEAVY_CORES_BOTTOM_WEST and compute_heavy,
        heavy_cores_west=DM_HEAVY_CORES_WEST and op in DM_BOUND_OPS,
    )
    block_tiles = max(1, min(units_per_core_group_1, MAX_BLOCK_TILES))
    cb_depth = min(BUFFER_DEPTH, max(1, _div_up(units_per_core_group_1, block_tiles)))
    cb_pages = cb_depth * block_tiles
    release_tiles = max(1, min(READ_RELEASE_TILES, block_tiles))
    # Read lead in whole release groups, inside the first block (>= block_tiles is the same as off); compute-heavy only.
    lead_tiles = min(_div_up(READ_LEAD_TILES, release_tiles) * release_tiles, block_tiles) if compute_heavy else 0
    # Read window in release groups (compute-heavy only; 0 = unlimited).
    window_groups = _div_up(READ_WINDOW_TILES, release_tiles) if compute_heavy and READ_WINDOW_TILES else 0
    # One tile per block has no order to rotate: keep the natural walk (no per-block rotation setup) there.
    bank_stagger = int(BANK_STAGGER and block_tiles > 1)

    # ========== Circular buffers ==========
    cb_input_tiles = ttnn.CBDescriptor(
        total_size=cb_pages * input_page_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_INPUT_TILES, data_format=x.dtype, page_size=input_page_bytes)
        ],
    )
    cb_output_tiles = ttnn.CBDescriptor(
        total_size=cb_pages * output_page_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_OUTPUT_TILES, data_format=output.dtype, page_size=output_page_bytes)
        ],
    )
    cbs = [cb_input_tiles, cb_output_tiles]
    empty_faces_from_zero_page = int(has_edge_tiles and EMPTY_FACES_FROM_ZERO_PAGE)
    if empty_faces_from_zero_page:
        # One page of MAX_EMPTY_FACES faces: the longest run of empty faces any edge tile has (faces 1..3).
        zero_page_bytes = MAX_EMPTY_FACES * (output_page_bytes // FACES_PER_TILE)
        cbs.append(
            ttnn.CBDescriptor(
                total_size=zero_page_bytes,
                core_ranges=all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_ZERO_FACES, data_format=output.dtype, page_size=zero_page_bytes
                    )
                ],
            )
        )
    empty_faces_by_reader = int(empty_faces_from_zero_page and EMPTY_FACES_BY_READER)
    stage_column_tails = int(
        empty_faces_from_zero_page and COLUMN_TAIL_STAGING and last_col_valid <= COLUMN_TAIL_STAGING_MAX_COLS
    )
    if stage_column_tails:
        # One page: faces 0 and 2 of every block slot (slot s's staging face for face 2*r at (2*s + r) * face bytes).
        tail_staging_bytes = block_tiles * 2 * (output_page_bytes // FACES_PER_TILE)
        cbs.append(
            ttnn.CBDescriptor(
                total_size=tail_staging_bytes,
                core_ranges=all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_TAIL_STAGING, data_format=output.dtype, page_size=tail_staging_bytes
                    )
                ],
            )
        )

    # row_tail_zero_page (writer, and the reader under EMPTY_FACES_BY_READER): every whole padding row of an edge tile
    # (empty faces + the row tails of logical faces) goes to DRAM from the zero page; the unit's writer stores only the
    # column tails of its valid rows in place. Geometry CT flags, compiled in only where the launch has them (as
    # has_edge_tiles / stage_column_tails): a row tail exists iff the last tile-row's valid rows are not a multiple of
    # FACE_DIM; an IN-PLACE column tail iff the last tile-column's valid columns are not and those tiles are not staged.
    has_row_tails = int(bool(has_edge_tiles) and last_row_valid % FACE_DIM != 0)
    in_place_column_tails = int(bool(has_edge_tiles) and last_col_valid % FACE_DIM != 0 and not stage_column_tails)

    # ========== Runtime args (all shape-dependent values) ==========
    reader_rt_args = ttnn.RuntimeArgs()
    writer_rt_args = ttnn.RuntimeArgs()
    compute_rt_args = ttnn.RuntimeArgs()
    for core_index, (core, core_tiles, start_tile) in enumerate(assignment):
        rotation = core_index % block_tiles if bank_stagger else 0
        # Edge cursor (aten_unary_edge_tiles.hpp): the core's first tile's (tile_row, tile_col) + the image geometry.
        # (half_tile_units is tile_aligned only, so the cursor is unused there; start_tile counts units.)
        start_sub = 0
        if tensor_tiles == 0:
            start_col = start_row = 0
        elif has_edge_tiles:
            # edge_tile_stream: start_tile becomes the first unit's tile page, start_sub its unit in the tile
            start_tile, start_sub, start_row, start_col = unit_axis.locate(start_tile) if core_tiles else (0, 0, 0, 0)
        else:
            first_tile = start_tile >> unit_shift
            start_col = first_tile % tensor_col_tiles
            start_row = (first_tile // tensor_col_tiles) % tensor_row_tiles
        edge_cursor_args = [
            start_row,
            start_col,
            tensor_row_tiles,
            tensor_col_tiles,
            last_row_valid,
            last_col_valid,
        ]
        reader_rt_args[core.x][core.y] = (
            [
                x.buffer_address(),
                start_tile,
                core_tiles,
                block_tiles,
                release_tiles,
            ]
            + edge_cursor_args
            + [rotation, lead_tiles, output.buffer_address(), window_groups, start_sub]
        )
        writer_rt_args[core.x][core.y] = (
            [
                output.buffer_address(),
                start_tile,
                core_tiles,
                block_tiles,
            ]
            + edge_cursor_args
            + [rotation, start_sub]
        )
        compute_rt_args[core.x][core.y] = [core_tiles]

    # ========== Kernels ==========
    reader_ct_args = [
        CB_INPUT_TILES,
        has_edge_tiles,
        bank_stagger,
        empty_faces_by_reader,
        CB_ZERO_FACES,
        unit_shift,
        has_row_tails,
        stage_column_tails,
    ]
    reader_ct_args.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader_ct_args.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())  # empty faces (always declared)
    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_unary_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct_args,
        runtime_args=reader_rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    writer_ct_args = [
        CB_OUTPUT_TILES,
        has_edge_tiles,
        output_elem_bytes,
        CB_ZERO_FACES,
        empty_faces_from_zero_page,
        bank_stagger,
        stage_column_tails,
        CB_TAIL_STAGING,
        empty_faces_by_reader,
        unit_shift,
        has_row_tails,
        in_place_column_tails,
    ]
    writer_ct_args.extend(ttnn.TensorAccessorArgs(output).get_compile_time_args())
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_unary_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct_args,
        runtime_args=writer_rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    compute_kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_unary_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_INPUT_TILES, CB_OUTPUT_TILES, sfpu_vector_mode, sfpu_row_iterations],
        defines=[(op_define(op), "1")],
        runtime_args=compute_rt_args,
        config=_compute_config(x.dtype),
    )

    return ttnn.ProgramDescriptor(
        kernels=[reader_kernel, writer_kernel, compute_kernel],
        semaphores=[],
        cbs=cbs,
    )
