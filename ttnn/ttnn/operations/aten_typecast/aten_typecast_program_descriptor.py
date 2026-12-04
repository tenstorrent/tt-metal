# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_typecast — ProgramDescriptor (regime ``stream_convert``).

reader (NCRISC / NoC0) -> cb_input_tiles -> compute (unpack -> recipe in DEST -> pack) -> cb_output_tiles
-> writer (BRISC / NoC1). Every axis is independent, so the work is contiguous ranges of the flattened tile axis over
the fewest cores that reach the full-grid makespan, one kernel binary per RISC over the whole core set.

Blocking knobs (op_design.md -> Blocking Model). Each is defined exactly once here; every dependent quantity (core
count, block extent, CB page counts, read depth, loop trip counts, walk offsets) is derived from them:
  MIN_TILES_PER_CORE   lower bound on a core's assignment (grid-synchronization lamp)
  MIN_BLOCKS_PER_CORE  pipeline depth: a core's assignment is cut into at least this many blocks (as far as its tile
                       count allows) so read, convert and write of different blocks overlap inside the core
  BLOCK_TILES_CAP      cap on block_tiles (further capped by the DEST group, DEST_GROUP_TILES)
  BUFFER_DEPTH_BLOCKS  CB depth in blocks; every block the CB holds may be in flight on the reader's trid ring
  BANK_STAGGER         rotate each core's page walk so concurrent requests spread over the DRAM banks
  BANK_AFFINITY        run each range on a core of the (row-major) core set near its banks' DRAM column
                       (from BANK_AFFINITY_MIN_TILES tiles per core)
  RANGE_ORDER          cut the ranges from the pages ordered by bank group (one DRAM column's banks by default), so
                       a core reads and writes the banks of one DRAM column only (DRAM input, from
                       BANK_AFFINITY_MIN_TILES tiles per core)
  AFFINITY_ROWS        BANK_AFFINITY's cost model for grouped ranges (route length vs column distance)

Pipeline (Refinement 3): the reader keeps read_depth blocks in flight, one NoC transaction id per block, and pushes
each block as its id retires (all of a core's reads go up front when the CB holds its whole assignment); compute is
one chain call per core synchronized per block (one block = one DEST group); the writer drains per block.

Work split (Refinement 5): a core's range is a run of the pages ordered by bank group. With the group = all banks that
is a contiguous run of pages, which touches every DRAM bank once it is longer than the bank count, so on a large tensor
every core reads from and writes to both DRAM columns and half of its NoC routes cross the chip. With the group = one
DRAM column's banks (RANGE_ORDER) a core's reads and writes stay on one DRAM column, and BANK_AFFINITY runs it next to
that column. Every order is the same two-segment page walk (kernels/aten_typecast_page_walk.hpp) from core_segments().
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# ---- blocking knobs (single sources) ----------------------------------------------------------------------------
MIN_TILES_PER_CORE = 1
MIN_BLOCKS_PER_CORE = 4
BLOCK_TILES_CAP = 4
BUFFER_DEPTH_BLOCKS = 4
BANK_STAGGER = True
BANK_AFFINITY = True
# Affinity applies from this many tiles per core. At one tile per core consecutive cores already rotate over the banks
# (page k -> bank k % banks) and the permutation measured +6% at (3, 50, 200); from two tiles per core it wins
# (1.25x at (1, 128, 1024) bfloat16 -> float32).
BANK_AFFINITY_MIN_TILES = 2
# Page order the ranges are cut from (core_segments, range_group): "page" (contiguous pages), "dram_column" (a range
# cycles over the banks of one DRAM column) or "bank" (one bank per range). A grouped order applies to DRAM input from
# BANK_AFFINITY_MIN_TILES tiles per core (range_group). "dram_column" at (1, 1, 2048, 2048) vs "page": -16% bfloat16 ->
# float32 and -8 to -9% on every equal-page pair (no NoC1 write route crosses the chip between the DRAM columns any
# more), even on the read-heavy pairs; "bank" ties it on write-heavy pairs but is +4 to +17% on the others (a bank's
# whole read stream turns into one or two columns). Perf 2 (write_stream) moved the gate down from "more than a DRAM
# column's banks per core" to 2 tiles per core: a contiguous range of 2..4 pages DOES straddle the two DRAM columns
# whenever its pages cross bank 3 -> 4 or 7 -> 0 (half the ranges at 3 tiles per core), and those pages are written
# across the whole chip on NoC1; (64, 4096) float32 -> float32 (3 tiles per core) -11.5..-13.6%, bfloat16 -> float32
# -15.5%, every other cell flat.
RANGE_ORDER = "dram_column"
# Affinity cost model for grouped ranges: route length of both streams (rows and columns, weighted by bytes) when
# on; the eastward column distance only (Refinement 3's model, always used for contiguous ranges) when off. Off: the
# column-only model packs each bank's ranges into whole columns (disjoint per bank), while the route-length model
# packs them into row bands whose wrapped column routes overlap other banks' (measured 1.33-1.57x slower at
# (1, 1, 2048, 2048) with bank-major ranges).
AFFINITY_ROWS = False

# Perf measurement only (never set in production): "+"-joined payload stages to stub while every CB / barrier
# handshake stays — "reads" / "writes" (the NoC transfers), "sfpu" (the recipe's SFPU elements: unpack + pack only),
# "compute" (the whole chain, CKL_ELTWISE_CHAIN_SKIP_COMPUTE). Outputs are wrong by design. Peel stages cumulatively
# (they overlap). Set from the perf tournament driver (ATEN_TYPECAST_ABLATE=reads+writes ...).
ABLATE = ""
_ABLATE_DEFINES = {
    "reads": "ATEN_TYPECAST_ABLATE_READS",
    "writes": "ATEN_TYPECAST_ABLATE_WRITES",
    "sfpu": "ATEN_TYPECAST_ABLATE_SFPU",
    "compute": "CKL_ELTWISE_CHAIN_SKIP_COMPUTE",
}

# ---- mechanism caps (hardware facts, not tunables) --------------------------------------------------------------
# One block is one DEST group of the compute chain (per-block CB sync with BlockTailSync::FullBlock), so a block must
# fit DEST: fp32 DEST (fp32_dest_acc_en=True) in half-sync (dst_full_sync_en=False) holds DEST_AUTO_LIMIT = 4 tiles.
DEST_GROUP_TILES = 4
# The reader tags block k with NoC transaction id (k % read_depth) + 1; ids are 1..NOC_MAX_TRANSACTION_ID (0 = untagged).
MAX_READ_DEPTH = 15

# ---- circular buffer slots --------------------------------------------------------------------------------------
CB_INPUT_TILES = 0  # holder(src) tiles read from x
CB_OUTPUT_TILES = 1  # holder(dst) tiles packed for out
NUM_CIRCULAR_BUFFERS = 64  # length of the per-CB unpack_to_dest_mode vector

# ---- convert_block recipes ----------------------------------------------------------------------------------------
# The ids are defined only here. The compute kernel gets every id as a named compile-time arg
# ("recipe_<name>", see _recipe_named_ct_args) plus the selected id as positional CT arg 2, and switches on the names.
# So a new recipe is a new entry here plus one `if constexpr` branch in the kernel, and the numbers cannot drift.
RECIPE_COPY = 0  # identity in DEST; unpack / pack formats do any (exact) widening
RECIPE_RNE_BF16 = 1  # f32 -> bf16, round to nearest, ties to even, in DEST (the Float16_b pack is then exact)
RECIPE_TRUNC = 2  # f32 / bf16 -> int32, toward zero, on the fp32 DEST value
RECIPE_I2F = 3  # int32 -> f32, round to nearest even
RECIPE_I2F_RNE_BF16 = 4  # int32 -> f32 -> bf16, torch's two roundings (never one direct Int32 -> Float16_b rounding)
RECIPE_WRAP16 = 5  # int32 -> int16: (v << 16) >>arith 16, two's-complement narrowing in DEST
RECIPE_WRAP8 = 6  # int32 -> int8: (v << 24) >>arith 24
RECIPE_WRAPU8 = 7  # int32 -> uint8: v & 0xFF
RECIPE_TRUNC_WRAP16 = 8  # f32 / bf16 -> int16: trunc, then wrap16
RECIPE_TRUNC_WRAP8 = 9  # f32 / bf16 -> int8: trunc, then wrap8
RECIPE_TRUNC_WRAPU8 = 10  # f32 / bf16 -> uint8: trunc, then wrapu8
RECIPE_NONZERO_F = 11  # f32 / bf16 -> bool: (bits & 0x7FFFFFFF) != 0 -> 1.0 / 0.0 (NaN -> 1, -0.0 -> 0)
RECIPE_NONZERO_I = 12  # int32 -> bool: v != 0 -> 1.0 / 0.0
RECIPE_E4M3 = 13  # f32 / bf16 -> float8_e4m3fn: the float8 grid, RNE, integer-only, held as fp32 (exact Float16_b pack)
RECIPE_I2F_E4M3 = 14  # int32 -> float8_e4m3fn: i2f (RNE) then e4m3, as torch converts the integer to float first
_RECIPE_IDS = {
    "copy": RECIPE_COPY,
    "rne_bf16": RECIPE_RNE_BF16,
    "trunc": RECIPE_TRUNC,
    "i2f": RECIPE_I2F,
    "i2f_rne_bf16": RECIPE_I2F_RNE_BF16,
    "wrap16": RECIPE_WRAP16,
    "wrap8": RECIPE_WRAP8,
    "wrapu8": RECIPE_WRAPU8,
    "trunc_wrap16": RECIPE_TRUNC_WRAP16,
    "trunc_wrap8": RECIPE_TRUNC_WRAP8,
    "trunc_wrapu8": RECIPE_TRUNC_WRAPU8,
    "nonzero_f": RECIPE_NONZERO_F,
    "nonzero_i": RECIPE_NONZERO_I,
    "e4m3": RECIPE_E4M3,
    "i2f_e4m3": RECIPE_I2F_E4M3,
}
assert len(set(_RECIPE_IDS.values())) == len(_RECIPE_IDS), "aten_typecast: recipe ids must be distinct"

# ---- the one (src, dst) -> recipe table (op_design.md -> "convert_block recipes") ------------------------------------
# Every value of an integer dtype, as its INT32 holder carries it (int64 is held within int32's range). src only selects
# a cheaper recipe when its range fits dst (int8 -> int16 is a copy); it never changes a result.
_INT_RANGE = {
    "int64": (-(2**31), 2**31 - 1),
    "int32": (-(2**31), 2**31 - 1),
    "int16": (-(2**15), 2**15 - 1),
    "int8": (-(2**7), 2**7 - 1),
    "uint8": (0, 2**8 - 1),
}
# Narrowing to dst (None: dst holds every int32 value, so no wrap).
_WRAP = {"int64": None, "int32": None, "int16": "wrap16", "int8": "wrap8", "uint8": "wrapu8"}
# Float values in the FLOAT32 / BFLOAT16 holders. float8_e4m3fn's values are bfloat16 values (its holder is
# BFLOAT16), so as a src it takes bfloat16's recipes.
_FLOATS = ("float32", "bfloat16", "float8_e4m3fn")


def _recipe_name(src: str, dst: str) -> str:
    if src in _FLOATS:
        if dst == "float32":
            return "copy"  # f32 -> f32, or the exact bf16 -> f32 widening
        if dst == "bfloat16":
            return "rne_bf16" if src == "float32" else "copy"
        if dst == "float8_e4m3fn":
            return "copy" if src == "float8_e4m3fn" else "e4m3"
        if dst == "bool":
            return "nonzero_f"
        wrap = _WRAP[dst]
        return "trunc" if wrap is None else f"trunc_{wrap}"
    if src == "bool":  # 0.0 / 1.0 in BFLOAT16: every float and bool dst keeps it; integers truncate it
        return "copy" if dst in ("float32", "bfloat16", "float8_e4m3fn", "bool") else "trunc"
    # integer src (INT32 holder)
    if dst == "float32":
        return "i2f"
    if dst == "bfloat16":
        return "i2f_rne_bf16"
    if dst == "float8_e4m3fn":
        return "i2f_e4m3"
    if dst == "bool":
        return "nonzero_i"
    (src_lo, src_hi), (dst_lo, dst_hi) = _INT_RANGE[src], _INT_RANGE[dst]
    return "copy" if dst_lo <= src_lo and src_hi <= dst_hi else _WRAP[dst]


# All 81 pairs of the nine dtypes (Phase 0 + Refinements 1, 2 and 4).
_RECIPE_DTYPES = ("float32", "bfloat16", "float8_e4m3fn", "bool", "int64", "int32", "int16", "int8", "uint8")
_RECIPE = {(s, d): _RECIPE_IDS[_recipe_name(s, d)] for s in _RECIPE_DTYPES for d in _RECIPE_DTYPES}


def select_recipe(src: str, dst: str) -> int:
    try:
        return _RECIPE[(src, dst)]
    except KeyError:
        raise NotImplementedError(f"aten_typecast: no convert_block recipe for {src} -> {dst}") from None


def _recipe_named_ct_args() -> list:
    """Every recipe id as a named compile-time arg, so the compute kernel's switch never restates a number."""
    return [(f"recipe_{name}", rid) for name, rid in _RECIPE_IDS.items()]


def _div_up(a: int, b: int) -> int:
    return -(-a // b)


def plan_work(num_tiles: int, grid_cores: int) -> dict:
    """The Work Distribution table of op_design.md, derived from the knobs."""
    tiles_per_core = max(MIN_TILES_PER_CORE, _div_up(num_tiles, grid_cores))
    num_cores = max(1, _div_up(num_tiles, tiles_per_core))
    block_cap = max(1, min(BLOCK_TILES_CAP, DEST_GROUP_TILES))
    num_blocks_per_core = _div_up(tiles_per_core, min(block_cap, _div_up(tiles_per_core, MIN_BLOCKS_PER_CORE)))
    block_tiles = _div_up(tiles_per_core, num_blocks_per_core)  # balanced: blocks differ by at most one tile
    cb_depth_blocks = min(BUFFER_DEPTH_BLOCKS, num_blocks_per_core)
    # Blocks in flight on the reader's trid ring: the whole assignment when the CB holds it; otherwise one block fewer
    # than the CB, so compute keeps a block of lag (the new block lands in the slot compute freed a block earlier).
    whole = num_blocks_per_core <= cb_depth_blocks
    read_depth = min(MAX_READ_DEPTH, cb_depth_blocks if whole else max(1, cb_depth_blocks - 1))
    return {
        "tiles_per_core": tiles_per_core,
        "num_cores": num_cores,
        "num_blocks_per_core": num_blocks_per_core,
        "block_tiles": block_tiles,
        "cb_depth_blocks": cb_depth_blocks,
        "read_depth": read_depth,
    }


@functools.lru_cache(maxsize=256)
def affinity_cores(
    range_banks: tuple,
    grid_x: int,
    grid_y: int,
    read_anchors: tuple,
    write_anchors: tuple,
    read_bytes: int,
    write_bytes: int,
    affinity: bool,
    rows: bool,
) -> tuple:
    """The logical core (x, y) that runs range k, for k = 0 .. len(range_banks) - 1.

    range_banks[k][b] is the number of range k's pages on DRAM bank b (core_segments).

    The core SET is always the first num_cores cores in row-major order (ttnn.num_cores_to_corerangeset(..., True)):
    the program's footprint sets its dispatch cost, which bounds the per-call time in a replayed trace (measured: a
    column-shaped set of the same 64 cores costs +1.7 us per traced call at (1, 128, 1024)). BANK_AFFINITY only permutes
    which range runs on which core of that set.

    Read data travels from bank b's NoC0 port to the core on NoC0 (east along the port's row, then south down the
    core's column) and write data from the core to bank b's NoC1 port on NoC1 (north up the core's column, then west
    along the port's row), so both streams are shortest for a core just east of the bank's DRAM column and just south
    of its ports. read_anchors[b] / write_anchors[b] are the logical (x, y) of the worker the device names nearest to
    bank b's NoC0 / NoC1 port (get_optimal_dram_bank_to_logical_worker_assignment). A core's cost for bank b is:
      - rows off (Refinement 3): the eastward column distance from the read anchor, wrapped over the grid width;
      - rows on (Refinement 5): the route length of each stream, eastward column distance plus southward row distance
        from that stream's anchor (wrapped), weighted by the stream's bytes per page (read_bytes / write_bytes).
    A range's cost is that summed over its pages' banks. Ranges are placed greedily, strongest preference first, each on
    the cheapest free core of the set, so a range whose pages sit on few banks runs next to their ports instead of
    sending its traffic across the chip. affinity off: range k on the k-th core. (The knobs are arguments, not read
    here, so the cache key covers them.)
    """
    num_cores = len(range_banks)
    all_cores = [(x, y) for y in range(grid_y) for x in range(grid_x)][:num_cores]
    if not affinity or len(read_anchors) <= 1:
        return tuple(all_cores)

    def bank_cost(x, y, b):
        (rx, ry), (wx, wy) = read_anchors[b], write_anchors[b]
        if not rows:
            return (x - rx) % grid_x
        read_hops = (x - rx) % grid_x + (y - ry) % grid_y
        write_hops = (x - wx) % grid_x + (y - wy) % grid_y
        return read_bytes * read_hops + write_bytes * write_hops

    nb = len(read_anchors)
    core_bank_cost = {c: [bank_cost(c[0], c[1], b) for b in range(nb)] for c in all_cores}
    range_cost = [
        {c: sum(n * w for n, w in zip(pages_per_bank, costs)) for c, costs in core_bank_cost.items()}
        for pages_per_bank in range_banks
    ]
    order = sorted(
        range(num_cores), key=lambda k: min(range_cost[k].values()) - max(range_cost[k].values())
    )  # stable: ties by k
    free = set(all_cores)
    placed = [None] * num_cores
    for k in order:
        core = min(free, key=lambda c: (range_cost[k][c], c[1], c[0]))
        free.remove(core)
        placed[k] = core
    return tuple(placed)


def walk_offset(core_index: int, tiles_per_core: int, core_tiles: int, num_banks: int) -> int:
    """Where core `core_index` starts walking its page range (bank stagger; 0 when BANK_STAGGER is off).

    Core k's range starts at page k * tiles_per_core, whose bank (page % num_banks) only takes the multiples of
    g = gcd(tiles_per_core, num_banks); offsetting the walk by (k // (num_banks / g)) % g fills the other residues, so
    the grid's first (and every later) request is spread evenly over the banks instead of piling onto a few.
    """
    if not BANK_STAGGER or num_banks <= 1:
        return 0
    g = math.gcd(tiles_per_core, num_banks)
    return ((core_index // (num_banks // g)) % g) % core_tiles


@functools.lru_cache(maxsize=256)
def core_segments(num_tiles: int, tiles_per_core: int, num_cores: int, num_banks: int, group: int) -> tuple:
    """Each range's page walk and its pages per DRAM bank, (walk, pages_per_bank) for k = 0 .. num_cores - 1. The walk
    words are the kernels' PageWalk runtime args (kernels/aten_typecast_page_walk.hpp):
    (seg0_page, seg0_count, seg0_run_pos, seg1_page, seg1_count, seg1_run_pos); its group and skip = nb - group are
    the kernels' compile-time args (walk_ct_args).

    Page p of an interleaved buffer sits on bank p % nb. The pages are ordered by bank group (`group` consecutive banks,
    group | nb): group 0's pages ascending (p % nb in [0, group)), then group 1's, ...; range k is positions
    [k * tiles_per_core, ...) of that order. group = nb is plain contiguous pages (Refinement 3's split), group = 1 is
    bank-major (one bank per range), and in between a range cycles over its group's banks only. A range spans at most
    two groups (the caller keeps tiles_per_core <= every group's page count). A range inside one group starts
    walk_offset() pages in and wraps (bank stagger over the group's banks); a range crossing into the next group is
    walked in order. (The group is an argument, not read here, so the cache key covers it.)
    """
    nb = num_banks
    assert nb % group == 0, f"aten_typecast: bank group {group} does not divide {nb} banks"
    base, rem = divmod(num_tiles, nb)
    num_groups = nb // group
    count = [sum(base + (1 if b < rem else 0) for b in range(g * group, (g + 1) * group)) for g in range(num_groups)]
    first = [sum(count[:g]) for g in range(num_groups)]

    def page(g, j):  # the j-th page of group g
        return (j // group) * nb + g * group + j % group

    def banks(g, j, n):  # pages per bank of the group's positions [j, j + n)
        return {g * group + o: n // group + (1 if (o - j) % group < n % group else 0) for o in range(group)}

    out = []
    for k in range(num_cores):
        q0 = k * tiles_per_core
        n = min(tiles_per_core, num_tiles - q0)
        g = max(i for i in range(num_groups) if first[i] <= q0)
        j = q0 - first[g]
        c0 = min(n, count[g] - j)
        c1 = n - c0
        if c1 == 0:
            off = walk_offset(k, tiles_per_core, n, group)
            segs = ((page(g, j + off), n - off, (j + off) % group), (page(g, j), off, j % group))
            per_bank = banks(g, j, n)
        else:
            assert g + 1 < num_groups and c1 <= count[g + 1], "aten_typecast: a range spans more than two bank groups"
            segs = ((page(g, j), c0, j % group), (page(g + 1, 0), c1, 0))
            per_bank = {**banks(g, j, c0), **banks(g + 1, 0, c1)}
        walk = (*segs[0], *segs[1])
        out.append((walk, tuple(per_bank.get(b, 0) for b in range(nb))))
    return tuple(out)


def walk_ct_args(num_banks: int, group: int) -> list:
    """The PageWalk's core-uniform compile-time args (reader and writer): its bank group and the pages it skips."""
    return [("walk_group", group), ("walk_skip", num_banks - group)]


def range_group(order: str, anchor_xs: tuple, num_tiles: int, tiles_per_core: int, dram_input: bool) -> int:
    """The bank group of RANGE_ORDER for this call (see core_segments); nb (contiguous pages) when it does not apply.

    "dram_column" groups the banks the device places in one DRAM column: consecutive banks with the same nearest worker
    column (anchor_xs, from get_optimal_dram_bank_to_logical_worker_assignment), when every column holds the same
    number of consecutive banks. A group applies only to DRAM input (page p on bank p % nb) and every range must fit two
    groups (see below).

    One carve-out, measured (Perf 2): below BANK_AFFINITY_MIN_TILES tiles per core (one tile per core) the grouped
    order only reshuffles which core reads which page — affinity is off there, so no range is moved next to its
    column — and it measured +6.2% at (3, 50, 200) int32 -> bfloat16, +3.4% bfloat16 -> float8_e4m3fn and +3.9% at
    (1, 1, 32, 3200) bfloat16 -> float32 (median over 6 DRAM placements, every grouped run slower than every contiguous
    one at (3, 50, 200) int32 -> bfloat16; perf_experiments/_coordinator/test_offset_ab.py), so those cells keep
    contiguous pages.
    """
    nb = len(anchor_xs)
    if order == "page" or not dram_input or tiles_per_core < BANK_AFFINITY_MIN_TILES:
        return nb
    if order == "bank":
        group = 1
    elif order == "dram_column":
        group = next((i for i in range(1, nb) if anchor_xs[i] != anchor_xs[0]), nb)
        if nb % group or any(anchor_xs[b] != anchor_xs[b - b % group] for b in range(nb)):
            return nb
    else:
        raise ValueError(f"aten_typecast: unknown RANGE_ORDER {order!r}")
    # A range may span at most two groups: every group must hold at least a range's worth of pages.
    base, rem = divmod(num_tiles, nb)
    if tiles_per_core > group * base:
        return nb
    return group


def create_program_descriptor(x: ttnn.Tensor, out: ttnn.Tensor, recipe: int) -> ttnn.ProgramDescriptor:
    # ---- tensor metadata (input and output queried separately: page sizes differ for f32 <-> bf16) ----
    in_page = x.buffer_page_size()
    out_page = out.buffer_page_size()
    num_tiles = x.buffer_num_pages()
    assert (
        out.buffer_num_pages() == num_tiles
    ), f"aten_typecast: output page count {out.buffer_num_pages()} != input page count {num_tiles}"

    # ---- work distribution: contiguous tile ranges, row-major core order ----
    device = x.device()
    grid = device.compute_with_storage_grid_size()
    plan = plan_work(num_tiles, grid.x * grid.y)
    tiles_per_core = plan["tiles_per_core"]
    num_cores = plan["num_cores"]
    block_tiles = plan["block_tiles"]
    cb_depth_blocks = plan["cb_depth_blocks"]
    read_depth = plan["read_depth"]

    # One worker named nearest to each DRAM bank (the bank count is its length); sets the stagger and the affinity.
    anchors = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)  # nearest the read ports
    num_dram_banks = len(anchors)
    group = range_group(
        RANGE_ORDER,
        tuple(a.x for a in anchors),
        num_tiles,
        tiles_per_core,
        x.memory_config().buffer_type == ttnn.BufferType.DRAM,
    )
    segments = core_segments(num_tiles, tiles_per_core, num_cores, num_dram_banks, group)
    rows = AFFINITY_ROWS and group < num_dram_banks
    # The write ports' anchors only feed the route-length model; the device caches one NoC's anchors at a time, so
    # they are queried only when that model is on.
    write_anchors = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1) if rows else anchors
    placed = affinity_cores(
        tuple(pages_per_bank for _, pages_per_bank in segments),
        grid.x,
        grid.y,
        tuple((a.x, a.y) for a in anchors),
        tuple((a.x, a.y) for a in write_anchors),
        in_page,
        out_page,
        BANK_AFFINITY and tiles_per_core >= BANK_AFFINITY_MIN_TILES,
        rows,
    )
    cores = [ttnn.CoreCoord(x, y) for x, y in placed]
    core_set = ttnn.num_cores_to_corerangeset(num_cores, grid, True)  # the same row-major cores, permuted above
    assert core_set.num_cores() == num_cores

    # ---- circular buffers: cb_depth_blocks blocks of block_tiles pages each ----
    cb_pages = cb_depth_blocks * block_tiles
    cb_input_tiles = ttnn.CBDescriptor(
        total_size=cb_pages * in_page,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_INPUT_TILES, data_format=x.dtype, page_size=in_page)
        ],
    )
    cb_output_tiles = ttnn.CBDescriptor(
        total_size=cb_pages * out_page,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_OUTPUT_TILES, data_format=out.dtype, page_size=out_page)
        ],
    )

    # ---- per-core runtime args ----
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    compute_rt = ttnn.RuntimeArgs()
    x_addr = x.buffer_address()
    out_addr = out.buffer_address()
    for core, (walk, _) in zip(cores, segments):
        core_tiles = walk[1] + walk[4]  # seg0_count + seg1_count
        num_blocks_this_core = _div_up(core_tiles, block_tiles)
        reader_rt[core.x][core.y] = [x_addr, num_blocks_this_core, block_tiles, cb_depth_blocks, read_depth, *walk]
        writer_rt[core.x][core.y] = [out_addr, num_blocks_this_core, block_tiles, *walk]
        compute_rt[core.x][core.y] = [num_blocks_this_core, block_tiles]

    # ---- kernels: one descriptor per RISC over the whole core set; CT args are core-uniform ----
    reader_ct = [CB_INPUT_TILES, in_page]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_typecast_reader.cpp"),
        core_ranges=core_set,
        compile_time_args=reader_ct,
        named_compile_time_args=walk_ct_args(num_dram_banks, group),
        runtime_args=reader_rt,
        config=ttnn.ReaderConfigDescriptor(),
    )

    writer_ct = [CB_OUTPUT_TILES, out_page]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_typecast_writer.cpp"),
        core_ranges=core_set,
        compile_time_args=writer_ct,
        named_compile_time_args=walk_ct_args(num_dram_banks, group),
        runtime_args=writer_rt,
        config=ttnn.WriterConfigDescriptor(),
    )

    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    if x.dtype in (ttnn.float32, ttnn.int32):
        # Without unpack-to-DEST a Float32 / Int32 CB unpacks through srcA (TF32) and loses mantissa bits.
        modes = [ttnn.UnpackToDestMode.Default] * NUM_CIRCULAR_BUFFERS
        modes[CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute_config.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "aten_typecast_compute.cpp"),
        core_ranges=core_set,
        compile_time_args=[CB_INPUT_TILES, CB_OUTPUT_TILES, recipe],
        named_compile_time_args=_recipe_named_ct_args(),
        runtime_args=compute_rt,
        config=compute_config,
    )

    # Perf-only payload ablation (ABLATE, empty in production): stub payloads, keep every CB / barrier handshake.
    ablate = set(filter(None, ABLATE.split("+")))
    assert ablate <= set(_ABLATE_DEFINES), f"aten_typecast: unknown ABLATE stage(s) {ablate - set(_ABLATE_DEFINES)}"
    for kernel, stages in ((reader, ("reads",)), (writer, ("writes",)), (compute, ("sfpu", "compute"))):
        defines = [(_ABLATE_DEFINES[stage], "1") for stage in stages if stage in ablate]
        if defines:
            kernel.defines = defines

    return ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],
        semaphores=[],
        cbs=[cb_input_tiles, cb_output_tiles],
    )
