# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Plan and ProgramDescriptor of gen_to_memory_config (op_design.md, Blocking Model).

Every page has one mover, chosen to own one side of it:
  pull_shard / pull_bank  the core holding the page's target slot reads it into place (reader kernel);
  push_shard / push_bank  the core holding the page's resident source writes it out (writer kernel);
  bounce                  neither side is any core's L1 (DRAM -> DRAM): grid workers read a block into
                          cb_bounce_pages and write it out (reader + writer kernels).
A plan depends only on placements, shapes and the device, so plan_of() and the op share it.
"""

from __future__ import annotations

import bisect
import math
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
PULL_KERNEL = KERNEL_DIR / "gen_to_memory_config_reader.cpp"
PUSH_KERNEL = KERNEL_DIR / "gen_to_memory_config_writer.cpp"

# Block knobs. Every CT/RT value, loop trip count and the CB capacity derive from these.
# Bounce blocks per core, all in flight at once: the reader fills later blocks while the writer drains earlier ones.
# A staged (coalesced, reordered) block lands in one burst, so its writer needs finer blocks to start early and keep
# up; a per-page block streams in and gains nothing from more, smaller blocks.
BOUNCE_DEPTH = 2
BOUNCE_STAGED_DEPTH = 6
# Data-movement RISCs sharing one owner's block: 0 = the plan decides (two when an L1-shard -> L1-shard NoC plan puts
# runs on NoC1), 1 or 2 = forced (two movers without a NoC plan split the owner's pages in halves).
MOVERS_PER_OWNER = 0
# The NoC plan of an L1-shard -> L1-shard pull covers at most this many runs per owner (noc mask words) and in total
# (the greedy planner's host cost); past either, every run goes on NoC0.
NOC_PLAN_MAX_RUNS = 256
NOC_PLAN_MAX_TOTAL_RUNS = 1024
# Pages per run of a planned L1-shard -> L1-shard pull at most, when the target has more owners than the source
# (fan-out; 0 = a run ends only at a remote shard column edge). Each source then feeds several owners, and its egress
# per NoC binds; shorter runs let the plan spread a source's bytes over both NoCs evenly. Measured: 8 -> 40 cores
# (Qwen 2163, 2067) 5-6% faster with 1; 40 -> 8 / 40 -> 10 (Qwen 2073, 2070) 3-11% slower, so fan-in keeps whole runs.
NOC_PLAN_FANOUT_RUN_PAGES = 1
# Push into DRAM interleaved: two movers, each owner's rows rotated over the DRAM banks, the BRISC/NoC1 mover taking
# this many sixteenths of the owner's pages (NoC1 writes to DRAM measured faster than NoC0). Owners on at least
# PUSH_SPLIT_MIN_ROWS core rows use PUSH_SPLIT_MANY_ROWS; owners on one row (all NoC0 writes funnel along it) use
# PUSH_SPLIT_ONE_ROW when an owner holds at least PUSH_SPLIT_ONE_ROW_MIN_BYTES. The rest keep one mover: measured
# slower with two on two-row owners (Qwen 2061 / 2062, +5%) and on one row of 30 KiB shards (Qwen 2069, +11%).
PUSH_SPLIT_MANY_ROWS = 10
PUSH_SPLIT_ONE_ROW = 13
PUSH_SPLIT_MIN_ROWS = 3
PUSH_SPLIT_ONE_ROW_MIN_BYTES = 32768
# pull_bank: reads in flight per mover, retired by transaction id (0 = the whole stripe at once).
PULL_WINDOW_TRIDS = 4
# Pages per bounce NoC write: 0 = the whole run contiguous in the target (a sharded DRAM target holds a
# shard row back to back in one bank), 1 = one write per page, N = runs capped at N pages.
BOUNCE_WRITE_RUN_PAGES = 0
# Bounce assignment for a sharded DRAM target: True = contiguous ranges of the target's storage order (each
# mover writes one bank, in runs as long as its share of a shard row), False = contiguous page-id ranges.
BOUNCE_TARGET_ORDER = False
# Page-order bounce into a sharded target: rotate each mover's walk so mover i starts on target shard i mod the
# shard count (bank_stagger); False = every mover starts at its first page.
BOUNCE_BANK_STAGGER = False
# Bounce reads: True = one NoC read per run of pages contiguous in the source; False = one read per page.
BOUNCE_READ_COALESCE = True
# A strided source (interleaved: one run per bank) coalesces only for pages under this size, landing in cb_bounce_stage
# and reordered to page order in L1. Per-page DRAM reads of 1088 B (bf8b) and 2048 B (bf16) pages already beat the
# extra L1 pass; 576 B (bf4b) pages do not. 0 = strided sources always read per page.
BOUNCE_STAGE_BELOW_PAGE_BYTES = 1024
# Pages of cb_bounce_stage, the reorder unit of a coalesced interleaved source: 0 = one bounce block.
BOUNCE_STAGE_PAGES = 0
# Bounce cores whose reader runs on NoC1 and writer on NoC0 (the default is reads on NoC0, writes on NoC1), by
# logical grid position: "none", "all", "odd_rows", "odd_cols", "checker", "bottom_half", "right_half".
BOUNCE_NOC_SWAP = "none"
# Bounce work split of a staged (bf4b) bounce: 0 = static, each core a contiguous page range of equal size; N =
# dynamic, the page range cut into N-page blocks that the movers claim one by one from a shared counter (the block is
# the claim unit), so cores on fast NoC paths move more of them. Static splits leave the writers of far cores binding
# the call (Refinement 3). Measured on Qwen 2179, 141.3 us static: 16 pages (two per DRAM bank) 122-127, 12 125,
# 20 133, 24 136, 8 139 us; 16 pages with per-page reads 146 us, so staging stays. Per-page (bf16 / bf8b) bounces
# measured within noise either way (DRAM width-sharded targets) and keep the static split.
BOUNCE_CLAIM_PAGES = 16
# Ring depth (blocks) of a dynamic bounce, i.e. the units a core holds claimed at once; 0 = the static depth.
# Measured with 16-page units on 2179: 3 -> 121.9, 4 -> 122.5, 5 -> 124.3, 6 -> 126.7 us.
BOUNCE_CLAIM_DEPTH = 3
# Kernel defines of both movers; perf ablation only (G6_ABLATE_READ / G6_ABLATE_WRITE stub the transfers and keep
# their address walk, G6_ABLATE_WALK skips an owner's walk, G6_ABLATE_REORDER the L1 reorder of a staged read).
ABLATE_DEFINES = ()
# Compile the G6_* stage zones into the kernels (define G6_ZONES). Off by default: under the device profiler each
# recorded zone costs about 51 cycles, about 80 ns per owner kernel, which the measured kernel span would include.
STAGE_ZONES = False
# Bank walks (pull_bank / push_bank): True = the host hands each core its L1 bank id (from the allocator's bank map),
# checked on the device against the firmware table with one load; False = every core scans the table for its bank.
BANK_HINT = True
# Planned L1-shard -> L1-shard pulls of at most this many runs per owner: the host hands each run's source core and
# offset as RT args (two words per run), so the walk skips the sharded accessor's address math; 0 = always the accessor.
# Refinement 4 measured it within noise while whole tiles moved (egress-bound). Once only valid face rows move
# (VALID_FACE_ROWS), the walk counts: Perf 2, 11x10 / 12x10, Qwen 2172 842 -> 794 / 831 -> 784 ns, 2073 881 -> 810 /
# 871 -> 821. Cutting fan-in runs in halves on top measured slower (2172 1032 / 1024 without the addresses).
RUN_ADDRESS_MAX_RUNS = 32
# Pull into an L1-sharded target from an L1 interleaved source (Refinement 5, decode-size Qwen 2064 / 2127 / 2161):
# movers per owner when MOVERS_PER_OWNER is 0. The pull is per-transaction bound (h = 1 costs what h = 16 does), so
# two RISCs, one per NoC, halve the serial issue. Measured with one mover 976 / 1004 / 1009 ns, two 891 / 766 / 685.
# DRAM sources keep one mover: NoC1 DRAM reads measured up to 68% slower (Qwen 2092 / 2099, 31-row tiles). A push by
# every L1 bank core instead (push_bank into the sharded target) measured 1728 / 1391 / 1158 ns: full-grid launch.
PULL_L1_BANK_MOVERS = 2
# Same pull: the host hands each page's source bank core and offset as RT args (two words per page, at most
# RUN_ADDRESS_MAX_RUNS pages per mover), so the walk skips the interleaved accessor's divide by the bank count.
PULL_L1_BANK_ADDRESSES = True
# Push from L1 shards into L1 interleaved, owners on at least PUSH_BANK_PLAN_MIN_ROWS core rows: True = a NoC per page
# from the link-load plan (noc_choice over the allocator's bank map), both RISCs walking the owner's pages and writing
# those of their NoC; False = BRISC/NoC1 alone. Measured: owners on 4 rows (Qwen 2162 / 2065) 16% / 10% faster;
# owners on one row (Qwen 2063 / 2165) 15% / 11% slower, so they keep one mover.
PUSH_BANK_NOC_PLAN = True
PUSH_BANK_PLAN_MIN_ROWS = 3
# Regime choice knobs (Refinement 4). An L1-sharded source into L1 interleaved: True = the bank cores pull their
# stripes (pull_bank over the sharded source), False = the source owners push (push_shard).
SHARDED_TO_BANK_PULL = False
# An L1-sharded source into an L1-sharded target with at least this many target owners per source owner: the source
# owners push their runs (push_shard, two movers) instead of the target owners pulling; 0 = always pull.
FANOUT_PUSH_RATIO = 0
L1_OP_BUDGET_BYTES = 1347776  # per-core L1 the model leaves the op (BB-05)
# Tensors whose logical H (shape[-2]) is below the tile height hold valid data only in the top face rows of every tile:
# True = the owner and bank walks move only those face rows (VALID_SEGMENT_ALIGN-padded byte segments, same offsets on
# both sides) instead of whole pages; the target's padding rows keep stale contents. False = whole pages.
VALID_FACE_ROWS = True
VALID_SEGMENT_ALIGN = 64
MAX_VALID_SEGMENTS = 4
# Valid segments: True = one span from the first valid byte to the last (one transfer per page); False = each segment.
VALID_SEGMENT_SPAN = True
# Valid segments of a run through the stateful one-packet path (coordinate and length set once per run).
VALID_SEGMENT_STATE = True

CB_BOUNCE_PAGES = 0
CB_BOUNCE_STAGE = 1
CB_BOUNCE_IDS = 2  # dynamic bounce: one claimed unit id per block slot
BOUNCE_ID_BYTES = 16  # one L1-aligned word per id
CLAIM_SEMAPHORE = 0  # g6::claim_semaphore
WALK_SHARD, WALK_BANK, WALK_BOUNCE = 0, 1, 2  # gen_to_memory_config_common.hpp
NO_BANK = 0xFFFFFFFF  # g6::NO_BANK

_WALK = {
    "pull_shard": WALK_SHARD,
    "push_shard": WALK_SHARD,
    "pull_bank": WALK_BANK,
    "push_bank": WALK_BANK,
    "bounce": WALK_BOUNCE,
}

_BOUNCE_ORDER = {"page": 0, "target_storage": 1}  # g6::BOUNCE_PAGE_ORDER, g6::BOUNCE_STORAGE_ORDER

_NOC_SWAP = {
    "none": lambda x, y, grid: False,
    "all": lambda x, y, grid: True,
    "odd_rows": lambda x, y, grid: y % 2 == 1,
    "odd_cols": lambda x, y, grid: x % 2 == 1,
    "checker": lambda x, y, grid: (x + y) % 2 == 1,
    "bottom_half": lambda x, y, grid: y >= grid.y // 2,
    "right_half": lambda x, y, grid: x >= grid.x // 2,
}

_bank_cover_by_device = {}
_bank_cores_by_device = {}


def tile_grid(tensor):
    """(tensor_rows_tiles, tensor_cols_tiles, tile_h, tile_w) of the flattened padded tile grid."""
    tile_h, tile_w = tensor.tile.tile_shape
    padded = list(tensor.padded_shape)
    rows_tiles = math.prod(padded[:-2]) * math.ceil(padded[-2] / tile_h)
    cols_tiles = math.ceil(padded[-1] / tile_w)
    return rows_tiles, cols_tiles, tile_h, tile_w


def shard_grid(memory_config, rows_tiles, cols_tiles, tile_h, tile_w):
    """(shard_h_tiles, shard_w_tiles, n_shard_rows, n_shard_cols) of a sharded placement."""
    shard_h, shard_w = memory_config.shard_spec.shape
    shard_h_tiles, shard_w_tiles = shard_h // tile_h, shard_w // tile_w
    return (
        shard_h_tiles,
        shard_w_tiles,
        math.ceil(rows_tiles / shard_h_tiles),
        math.ceil(cols_tiles / shard_w_tiles),
    )


def grid_cores_row_wise(core_range_set):
    """Cores of a CoreRangeSet, range by range in the order written, row-wise inside each range."""
    cores = []
    for core_range in core_range_set.ranges():
        for y in range(core_range.start.y, core_range.end.y + 1):
            for x in range(core_range.start.x, core_range.end.x + 1):
                cores.append((x, y))
    return cores


def owner_cores(memory_config, n_shard_rows, n_shard_cols):
    """Core holding shard k, at index k, exactly as the buffer places the shards.

    1D (height / width): the grid linearized row-wise, range by range, first num_shards cores.
    2D (block): the grid trimmed to the shard grid from its start, row-wise
    (BufferDistributionSpec::compute_core_list).
    """
    grid = memory_config.shard_spec.grid
    if memory_config.memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED:
        start = grid.ranges()[0].start
        return [(start.x + c, start.y + r) for r in range(n_shard_rows) for c in range(n_shard_cols)]
    return grid_cores_row_wise(grid)[: n_shard_rows * n_shard_cols]


def storage_slot_of(memory_config, rows_tiles, cols_tiles, tile_h, tile_w):
    """Map the i-th page of a sharded placement's storage order to its storage slot.

    Storage order is shard by shard (row-major over the shard grid), each shard's pages row-major, skipping the
    slots of a ragged edge shard that lie past the tensor; slot = shard_id * shard_volume + slot in the shard.
    This is the order g6::for_each_storage_page walks.
    """
    shard_h, shard_w, n_rows, n_cols = shard_grid(memory_config, rows_tiles, cols_tiles, tile_h, tile_w)
    valid_cols = []
    first_page = [0]
    for shard in range(n_rows * n_cols):
        row, col = divmod(shard, n_cols)
        rows = min(shard_h, rows_tiles - row * shard_h)
        cols = min(shard_w, cols_tiles - col * shard_w)
        valid_cols.append(cols)
        first_page.append(first_page[-1] + rows * cols)

    def slot_of(index):
        shard = bisect.bisect_right(first_page, index) - 1
        row, col = divmod(index - first_page[shard], valid_cols[shard])
        return shard * shard_h * shard_w + row * shard_w + col

    return slot_of


def target_shard_of(memory_config, rows_tiles, cols_tiles, tile_h, tile_w):
    """Shard id of a page of a sharded placement; the returned function carries the shard count as .count."""
    shard_h, shard_w, n_rows, n_cols = shard_grid(memory_config, rows_tiles, cols_tiles, tile_h, tile_w)

    def shard_of(page):
        row, col = divmod(page, cols_tiles)
        return (row // shard_h) * n_cols + col // shard_w

    shard_of.count = n_rows * n_cols
    return shard_of


def owner_rects(owned_config, rows_tiles, cols_tiles, tile_h, tile_w):
    """Per shard k of the owned side, its valid rectangle: (rows, cols, page id of its first slot).

    Shards are numbered row-major over the shard grid, as owner_cores() places them; an edge shard is cut at the
    tensor edge (ragged), so its padding slots are never walked.
    """
    shard_h, shard_w, n_rows, n_cols = shard_grid(owned_config, rows_tiles, cols_tiles, tile_h, tile_w)
    rects = []
    for k in range(n_rows * n_cols):
        sr, sc = divmod(k, n_cols)
        rects.append(
            (
                min(shard_h, rows_tiles - sr * shard_h),
                min(shard_w, cols_tiles - sc * shard_w),
                sr * shard_h * cols_tiles + sc * shard_w,
            )
        )
    return rects


def owner_share_args(rect, mover, movers):
    """g6::owner_walk runtime args [cols, first_page, r0, c0, count]: the mover's contiguous share of the rectangle's
    row-major positions (mover 0 first)."""
    rows, cols, first_page = rect
    n = rows * cols
    per_mover = -(-n // movers)
    begin = min(n, mover * per_mover)
    end = min(n, begin + per_mover)
    r0, c0 = divmod(begin, cols)
    return [cols, first_page, r0, c0, end - begin]


def owner_split_args(rect, mover, sixteenths):
    """g6::owner_walk runtime args [cols, first_page, r0, c0, count] of a two-mover owner whose mover 0 takes
    `sixteenths` / 16 of the rectangle's positions (rounded) and mover 1 the rest."""
    rows, cols, first_page = rect
    n = rows * cols
    split = (n * sixteenths + 8) // 16
    begin, end = (0, split) if mover == 0 else (split, n)
    r0, c0 = divmod(begin, cols)
    return [cols, first_page, r0, c0, end - begin]


def push_dram_split(in_config, owners, rows_tiles, cols_tiles, tile_h, tile_w, page_size):
    """Sixteenths of each owner's pages the BRISC/NoC1 mover writes when a push into DRAM interleaved runs on two
    movers, or None for one mover (owners on two rows, or on one row with small shards: measured slower with two)."""
    shard_h, shard_w, _, _ = shard_grid(in_config, rows_tiles, cols_tiles, tile_h, tile_w)
    owner_rows = len({y for _, y in owners})
    if owner_rows >= PUSH_SPLIT_MIN_ROWS:
        return PUSH_SPLIT_MANY_ROWS
    if owner_rows == 1 and shard_h * shard_w * page_size >= PUSH_SPLIT_ONE_ROW_MIN_BYTES:
        return PUSH_SPLIT_ONE_ROW
    return None


def shard_runs(owned_config, remote_config, remote_owners, rows_tiles, cols_tiles, tile_h, tile_w, cap=0):
    """Per owned shard, the runs g6::owner_walk moves with a sharded remote side, in its order:
    [(remote core, pages, slot of the run's first page in the remote shard)].
    A run stays in one row of the owned rectangle and ends at the next remote shard column edge, or after `cap` pages
    (0 = no cap; the kernel's rule)."""
    _, r_sw, _, r_cols = shard_grid(remote_config, rows_tiles, cols_tiles, tile_h, tile_w)
    r_sh = shard_grid(remote_config, rows_tiles, cols_tiles, tile_h, tile_w)[0]
    runs = []
    for rows, cols, first_page in owner_rects(owned_config, rows_tiles, cols_tiles, tile_h, tile_w):
        row0, col0 = divmod(first_page, cols_tiles)
        mine = []
        for i in range(rows):
            col, end = col0, col0 + cols
            while col < end:
                n = min(end - col, r_sw - col % r_sw)
                if cap:
                    n = min(n, cap)
                row = row0 + i
                slot = (row % r_sh) * r_sw + col % r_sw
                mine.append((remote_owners[(row // r_sh) * r_cols + col // r_sw], n, slot))
                col += n
        runs.append(mine)
    return runs


def _noc_links(src, dst, noc, grid):
    """Links a transfer from core src to core dst crosses on a NoC, in logical worker coordinates: NoC0 routes +x then
    +y, NoC1 -y then -x, both wrapping. Logical order is the physical order of the worker rows and columns, and the
    wrap passes only through rows and columns that hold no endpoint, so links are shared as on the chip."""
    (x, y), (tx, ty) = src, dst
    links = [("inject", noc, src)]
    if noc == 0:
        while x != tx:
            links.append(("east", x, y))
            x = (x + 1) % grid.x
        while y != ty:
            links.append(("south", x, y))
            y = (y + 1) % grid.y
    else:
        while y != ty:
            links.append(("north", x, y))
            y = (y - 1) % grid.y
        while x != tx:
            links.append(("west", x, y))
            x = (x - 1) % grid.x
    links.append(("eject", noc, dst))
    return links


def noc_choice(transfers, grid):
    """NoC (0 or 1) per transfer (src core, dst core, bytes): greedy single flips while they lower (busiest link load,
    sum of squared link loads), starting from every transfer on NoC0."""
    paths = [[_noc_links(s, d, noc, grid) for noc in (0, 1)] for s, d, _ in transfers]
    load = {}
    for (_, _, size), path in zip(transfers, paths):
        for link in path[0]:
            load[link] = load.get(link, 0) + size

    def score():
        return (max(load.values()), sum(v * v for v in load.values()))

    nocs = [0] * len(transfers)
    best = score()
    for _ in range(20):
        changed = False
        for i, ((_, _, size), path) in enumerate(zip(transfers, paths)):
            old, new = path[nocs[i]], path[1 - nocs[i]]
            for link in old:
                load[link] -= size
            for link in new:
                load[link] = load.get(link, 0) + size
            trial = score()
            if trial < best:
                best, changed = trial, True
                nocs[i] ^= 1
            else:
                for link in new:
                    load[link] -= size
                for link in old:
                    load[link] += size
        if not changed:
            break
    return nocs


def noc_plan_masks(
    owned_config, remote_config, owners, remote_owners, rows_tiles, cols_tiles, tile_h, tile_w, page_size, grid, run_cap
):
    """Per owner of an L1-shard -> L1-shard pull, the noc mask words of g6::owner_walk (bit i = run i on NoC1), or None
    when the plan keeps every run on NoC0 or is past its caps. Changes only which RISC/NoC reads a run."""
    runs = shard_runs(owned_config, remote_config, remote_owners, rows_tiles, cols_tiles, tile_h, tile_w, run_cap)
    if max(len(r) for r in runs) > NOC_PLAN_MAX_RUNS or sum(len(r) for r in runs) > NOC_PLAN_MAX_TOTAL_RUNS:
        return None
    transfers = [(remote, owners[k], pages * page_size) for k, mine in enumerate(runs) for remote, pages, _ in mine]
    nocs = noc_choice(transfers, grid)
    if not any(nocs):
        return None
    words = -(-NOC_PLAN_MAX_RUNS // 32)
    masks = []
    at = 0
    for mine in runs:
        mask = [0] * words
        for i in range(len(mine)):
            if nocs[at + i]:
                mask[i // 32] |= 1 << (i % 32)
        at += len(mine)
        masks.append(mask)
    return masks, runs


def bank_push_masks(in_config, owners, bank_cores, rows_tiles, cols_tiles, tile_h, tile_w, page_size, grid):
    """Per owner of a push into L1 interleaved, the noc mask words of g6::owner_walk (bit i = the i-th page of its
    walk on NoC1), or None when the plan keeps every page on one NoC or is past its caps. Page p lands in L1 bank
    p mod (bank count), on the core bank_cores lists for it."""
    rects = owner_rects(in_config, rows_tiles, cols_tiles, tile_h, tile_w)
    if max(r * c for r, c, _ in rects) > NOC_PLAN_MAX_RUNS or sum(r * c for r, c, _ in rects) > NOC_PLAN_MAX_TOTAL_RUNS:
        return None
    pages = [[first + i * cols_tiles + j for i in range(rows) for j in range(cols)] for rows, cols, first in rects]
    transfers = [(owners[k], bank_cores[p % len(bank_cores)], page_size) for k, mine in enumerate(pages) for p in mine]
    nocs = noc_choice(transfers, grid)
    if all(nocs) or not any(nocs):
        return None
    words = -(-NOC_PLAN_MAX_RUNS // 32)
    masks = []
    at = 0
    for mine in pages:
        mask = [0] * words
        for i in range(len(mine)):
            if nocs[at + i]:
                mask[i // 32] |= 1 << (i % 32)
        at += len(mine)
        masks.append(mask)
    return masks


def run_address_args(runs, page_size, device):
    """g6::owner_walk run-address RT args of one owner: per run, the remote core's NoC xy packed (x << 16 | y) and
    the byte offset of the run in the remote shard, so the kernel builds the run's address without the accessor."""
    args = []
    for (x, y), _, slot in runs:
        noc = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
        args += [(noc.x << 16) | noc.y, slot * page_size]
    return args


def bank_page_address_args(share, cols_tiles, num_banks, page_size, device):
    """g6::owner_walk page-address RT args of one mover's share [cols, first_page, r0, c0, count] of an L1 interleaved
    source: per page in walk order, its bank core's NoC xy packed (x << 16 | y) and its byte offset in the bank
    (page p sits in bank p mod num_banks at (p div num_banks) * page_size), as the run-address args of a run."""
    cols, first_page, r, c, count = share
    core_of = {bank: core for core, bank in bank_core_map(device, num_banks).items()}
    runs = []
    for _ in range(count):
        bank, row = divmod(first_page + r * cols_tiles + c, num_banks)[::-1]
        runs.append((core_of[bank], 1, row))
        c += 1
        if c == cols:
            r, c = r + 1, 0
    return run_address_args(runs, page_size, device)


def source_strided(in_config, rows_tiles, cols_tiles, tile_h, tile_w):
    """True when the source accessor's contiguous_page_stride() can exceed 1: pages round-robin over banks
    (interleaved), or a sharded source whose shard is one page wide."""
    if not in_config.is_sharded():
        return True
    _, shard_w_tiles, _, _ = shard_grid(in_config, rows_tiles, cols_tiles, tile_h, tile_w)
    return shard_w_tiles == 1


def bank_cores_cover_grid(device):
    """True when every L1 bank sits on a compute core of the launch grid, one bank per core."""
    device_id = device.id()
    if device_id not in _bank_cover_by_device:
        grid = device.compute_with_storage_grid_size()
        info = ttnn._ttnn.reports.get_device_info(device)
        _bank_cover_by_device[device_id] = (info.l1_num_banks == grid.x * grid.y, info.l1_num_banks)
    return _bank_cover_by_device[device_id]


def bank_core_map(device, num_banks):
    """{logical (x, y): L1 bank id} of the device, from the allocator's own map (cached per device).

    ttnn.reports.get_buffer_pages lists the pages of every L1 buffer with the logical core the allocator places each
    on; page p of an interleaved buffer lives in bank p mod num_banks. A scratch L1 interleaved tensor of num_banks
    pages is allocated (no device program runs) to read the map off its pages, then released. The firmware's
    l1_bank_to_noc_xy table is generated from the same map, and the kernel checks its hint against that table.
    """
    device_id = device.id()
    if device_id not in _bank_cores_by_device:
        scratch = ttnn.allocate_tensor_on_device(
            ttnn.Shape([32, 32 * num_banks]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG
        )
        address = scratch.buffer_address()
        cores = {}
        for page in ttnn._ttnn.reports.get_buffer_pages(device):
            if page.address == address and page.buffer_type == ttnn.BufferType.L1:
                cores[(page.core_x, page.core_y)] = page.page_index
        scratch.deallocate()
        assert len(cores) == num_banks, f"bank map: {len(cores)} of {num_banks} banks found"
        _bank_cores_by_device[device_id] = cores
    return _bank_cores_by_device[device_id]


def core_rects(cores):
    """Rectangles (sx, sy, ex, ey) covering exactly the given cores: maximal x-runs per row, stacked when equal."""
    runs = {}
    for y in sorted({y for _, y in cores}):
        xs = sorted(x for x, cy in cores if cy == y)
        start = xs[0]
        for prev, x in zip(xs, xs[1:] + [None]):
            if x != prev + 1:
                runs.setdefault((start, prev), []).append(y)
                start = x
    rects = []
    for (sx, ex), ys in sorted(runs.items()):
        top = ys[0]
        for prev, y in zip(ys, ys[1:] + [None]):
            if y != prev + 1:
                rects.append((sx, top, ex, prev))
                top = y
    return rects


_FACE_FORMAT = {  # dtype -> (bytes per face row, exponent section bytes); bfp exponents: 16 per face, faces in order
    ttnn.bfloat16: (32, 0),
    ttnn.bfloat8_b: (16, 64),
    ttnn.bfloat4_b: (8, 64),
    ttnn.uint32: (64, 0),
    ttnn.int32: (64, 0),
}


def valid_segments(input_tensor, page_size):
    """[(offset, bytes)] of the page segments that hold logical rows when every tile is partial (shape[-2] < tile
    height), padded to VALID_SEGMENT_ALIGN and merged; [] = move whole pages (knob off, full tiles, or no saving)."""
    if not VALID_FACE_ROWS or tuple(input_tensor.tile.tile_shape) != (32, 32):
        return []
    fmt = _FACE_FORMAT.get(input_tensor.dtype)
    h = int(input_tensor.shape[-2]) if len(input_tensor.shape) >= 2 else 32
    if fmt is None or h >= 32:
        return []
    row_bytes, exp_bytes = fmt
    face = 16 * row_bytes
    top, bottom = min(h, 16), max(0, h - 16)
    raw = []
    if exp_bytes:
        raw.append((0, 64 if bottom else 32))  # exponents: faces 0, 1 (and 2, 3 when rows reach them)
    raw += [(exp_bytes, top * row_bytes), (exp_bytes + face, top * row_bytes)]
    if bottom:
        raw += [(exp_bytes + 2 * face, bottom * row_bytes), (exp_bytes + 3 * face, bottom * row_bytes)]
    a = VALID_SEGMENT_ALIGN
    spans = sorted((off // a * a, min(page_size, -(-(off + n) // a) * a)) for off, n in raw)
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    if VALID_SEGMENT_SPAN:
        merged = [[merged[0][0], merged[-1][1]]]
    if merged == [[0, page_size]] or len(merged) > MAX_VALID_SEGMENTS:
        return []
    return [(start, end - start) for start, end in merged]


def build_plan(input_tensor, memory_config):
    """The plan of one call: regime, movers, per-core work and block sizes. No allocation."""
    device = input_tensor.device()
    in_config = input_tensor.memory_config()
    rows_tiles, cols_tiles, tile_h, tile_w = tile_grid(input_tensor)
    num_pages = rows_tiles * cols_tiles
    page_size = input_tensor.buffer_aligned_page_size()
    grid = device.compute_with_storage_grid_size()
    cover, l1_num_banks = bank_cores_cover_grid(device)

    src_l1 = in_config.buffer_type == ttnn.BufferType.L1
    dst_l1 = memory_config.buffer_type == ttnn.BufferType.L1
    src_sh = in_config.is_sharded()
    dst_sh = memory_config.is_sharded()

    src_owners = []
    if src_l1 and src_sh:
        _, _, rows, cols = shard_grid(in_config, rows_tiles, cols_tiles, tile_h, tile_w)
        src_owners = owner_cores(in_config, rows, cols)
    dst_owners = []
    dst_share_pages = 0
    if dst_l1 and dst_sh:
        shard_h_tiles, shard_w_tiles, rows, cols = shard_grid(memory_config, rows_tiles, cols_tiles, tile_h, tile_w)
        dst_owners = owner_cores(memory_config, rows, cols)
        dst_share_pages = shard_h_tiles * shard_w_tiles
    elif dst_l1:
        dst_share_pages = math.ceil(num_pages / l1_num_banks)

    # Selection function of op_design.md (Regimes). An L1-sharded target always pulls: its owners read runs contiguous
    # on both sides over a planned NoC each, where pushes from more owners funnel into the few target cores' links.
    if dst_l1 and dst_sh:
        fanout = FANOUT_PUSH_RATIO and src_owners and len(dst_owners) >= FANOUT_PUSH_RATIO * len(src_owners)
        regime = "push_shard" if fanout else "pull_shard"
    elif dst_l1:
        regime = "push_shard" if src_owners and not SHARDED_TO_BANK_PULL else "pull_bank"
    elif src_l1:
        regime = "push_shard" if src_owners else "push_bank"
    else:
        regime = "bounce"
    fallback = regime in ("pull_bank", "push_bank") and not cover
    if fallback:
        regime = "bounce"

    target_order = regime == "bounce" and BOUNCE_TARGET_ORDER and dst_sh and not dst_l1
    bounce_order = "target_storage" if target_order else "page"

    full_grid = [(x, y) for y in range(grid.y) for x in range(grid.x)]
    roles = {}
    movers_per_owner = (MOVERS_PER_OWNER or 1) if regime != "bounce" else 1
    owned_shard_w_tiles = 0
    remote_shard_w_tiles = 0
    noc_mask = None
    plan_runs = None
    run_address_at = 0
    run_cap = 0
    if regime == "pull_shard" and src_sh:
        remote_shard_w_tiles = shard_grid(in_config, rows_tiles, cols_tiles, tile_h, tile_w)[1]
        if src_l1 and MOVERS_PER_OWNER != 1:
            run_cap = NOC_PLAN_FANOUT_RUN_PAGES if len(dst_owners) > len(src_owners) else 0
            planned = noc_plan_masks(
                memory_config,
                in_config,
                dst_owners,
                src_owners,
                rows_tiles,
                cols_tiles,
                tile_h,
                tile_w,
                page_size,
                grid,
                run_cap,
            )
            if planned is None:
                run_cap = 0
            else:
                noc_mask, plan_runs = planned
                movers_per_owner = 2
                if RUN_ADDRESS_MAX_RUNS and max(len(r) for r in plan_runs) <= RUN_ADDRESS_MAX_RUNS:
                    run_address_at = 5 + len(noc_mask[0])
    bank_page_addresses = False
    if regime == "pull_shard" and src_l1 and not src_sh:
        if MOVERS_PER_OWNER == 0:
            movers_per_owner = PULL_L1_BANK_MOVERS
        per_mover = -(-dst_share_pages // movers_per_owner)
        bank_page_addresses = (
            PULL_L1_BANK_ADDRESSES and cover and RUN_ADDRESS_MAX_RUNS and per_mover <= RUN_ADDRESS_MAX_RUNS
        )
        if bank_page_addresses:
            run_address_at = 5
    if regime == "push_shard" and dst_sh and dst_l1:
        remote_shard_w_tiles = shard_grid(memory_config, rows_tiles, cols_tiles, tile_h, tile_w)[1]
        if MOVERS_PER_OWNER == 0:
            movers_per_owner = 2
    if regime == "pull_bank" and MOVERS_PER_OWNER == 0 and num_pages > l1_num_banks:
        # Both RISCs read a contiguous half of the core's stripe; with at most one page per bank the second would
        # idle (measured: Qwen 2089, 96 pages on 110 banks, one mover 4.9% faster).
        movers_per_owner = 2
    if (
        regime == "push_shard"
        and dst_l1
        and not dst_sh
        and PUSH_BANK_NOC_PLAN
        and MOVERS_PER_OWNER != 1
        and len({y for _, y in src_owners}) >= PUSH_BANK_PLAN_MIN_ROWS
    ):
        bank_of = bank_core_map(device, l1_num_banks)
        bank_cores = [None] * l1_num_banks
        for core, bank in bank_of.items():
            bank_cores[bank] = core
        noc_mask = bank_push_masks(
            in_config, src_owners, bank_cores, rows_tiles, cols_tiles, tile_h, tile_w, page_size, grid
        )
        if noc_mask is not None:
            movers_per_owner = 2
    push_split = None
    if regime == "push_shard" and not dst_l1 and not dst_sh and MOVERS_PER_OWNER != 1:
        push_split = push_dram_split(in_config, src_owners, rows_tiles, cols_tiles, tile_h, tile_w, page_size)
        if push_split is not None:
            movers_per_owner = 2
    core_args = [{} for _ in range(movers_per_owner)]  # per mover index: {core: runtime args}
    bounce_units = 0
    counter_core = None
    bounce_depth = 0
    bounce_block_pages = 0
    bounce_stage_pages = 0
    owners = []
    if regime in ("pull_shard", "push_shard"):
        owners = dst_owners if regime == "pull_shard" else src_owners
        owned_config = memory_config if regime == "pull_shard" else in_config
        movers = list(owners)
        # Only the owners launch: a core that starts its kernel before every owner would open the kernel span early.
        kernel_cores = core_rects(owners)
        direction = regime.split("_")[0]
        owned_shard_w_tiles = shard_grid(owned_config, rows_tiles, cols_tiles, tile_h, tile_w)[1]
        rects = owner_rects(owned_config, rows_tiles, cols_tiles, tile_h, tile_w)
        for k, core in enumerate(owners):
            roles[core] = f"{direction}_owner {k}"
            for mover in range(movers_per_owner):
                if noc_mask is not None:
                    # Planned: every mover walks the whole rectangle and moves the runs of its own NoC.
                    args = owner_share_args(rects[k], 0, 1) + noc_mask[k]
                    if run_address_at:
                        args += run_address_args(plan_runs[k], page_size, device)
                elif push_split is not None:
                    args = owner_split_args(rects[k], mover, push_split) + [k]
                else:
                    args = owner_share_args(rects[k], mover, movers_per_owner)
                    if bank_page_addresses:
                        args += bank_page_address_args(args, cols_tiles, l1_num_banks, page_size, device)
                core_args[mover][core] = args
    elif regime in ("pull_bank", "push_bank"):
        movers = full_grid
        kernel_cores = [(0, 0, grid.x - 1, grid.y - 1)]
        roles = {core: "bank_walker" for core in full_grid}
        # RT arg 0: the core's L1 bank id, or NO_BANK for the device scan (BANK_HINT off, or a core without a bank).
        bank_of = bank_core_map(device, l1_num_banks) if BANK_HINT else {}
        for mover in range(movers_per_owner):
            core_args[mover] = {core: [bank_of.get(core, NO_BANK)] for core in full_grid}
    else:
        movers = full_grid
        kernel_cores = [(0, 0, grid.x - 1, grid.y - 1)]
        if target_order:
            first_of = storage_slot_of(memory_config, rows_tiles, cols_tiles, tile_h, tile_w)
        else:
            first_of = lambda page: page  # noqa: E731
        shard_of_page = None
        if dst_sh and not target_order and BOUNCE_BANK_STAGGER:
            shard_of_page = target_shard_of(memory_config, rows_tiles, cols_tiles, tile_h, tile_w)
        _, _, group_1, group_2, pages_1, pages_2 = ttnn.split_work_to_cores(grid, num_pages, row_wise=True)
        cores = [core for group in (group_1, group_2) for core in grid_cores_row_wise(group)]
        shares = [pages_1] * group_1.num_cores() + [pages_2] * group_2.num_cores()
        if target_order:
            # Consecutive storage ranges go to cores spread over the grid, so no one NoC row feeds a shard's bank.
            n_shards = target_shard_of(memory_config, rows_tiles, cols_tiles, tile_h, tile_w).count
            cores = [cores[i] for i in sorted(range(len(cores)), key=lambda i: (i % n_shards, i // n_shards))]
        start = 0
        for mover, (core, core_pages) in enumerate(zip(cores, shares)):
            rotation = 0
            if shard_of_page is not None:
                lane = mover % shard_of_page.count
                on_lane = (k for k in range(core_pages) if shard_of_page(start + k) % shard_of_page.count == lane)
                rotation = next(on_lane, 0)
            core_args[0][core] = [first_of(start), core_pages, rotation]
            roles[core] = f"bounce [{start}, {start + core_pages})"
            start += core_pages
        assert start == num_pages, f"bounce split covers {start} of {num_pages} pages"
        for core in full_grid:
            if core not in core_args[0]:
                core_args[0][core] = [0, 0, 0]
                roles[core] = "idle"
        core_pages_max = pages_1
        # A coalesced read of a strided source (interleaved, or a sharded one a single page wide) needs the stage;
        # BB-05 covers the ring and the stage together.
        staged = (
            BOUNCE_READ_COALESCE
            and page_size < BOUNCE_STAGE_BELOW_PAGE_BYTES
            and source_strided(in_config, rows_tiles, cols_tiles, tile_h, tile_w)
        )
        dynamic = BOUNCE_CLAIM_PAGES > 0 and staged and not target_order
        bounce_depth = BOUNCE_STAGED_DEPTH if staged else BOUNCE_DEPTH
        if dynamic and BOUNCE_CLAIM_DEPTH:
            bounce_depth = BOUNCE_CLAIM_DEPTH
        block_slots, reserved = bounce_depth, 0
        if staged and BOUNCE_STAGE_PAGES == 0:
            block_slots += 1
        elif staged:
            reserved = BOUNCE_STAGE_PAGES * page_size
        if dynamic:
            reserved += bounce_depth * BOUNCE_ID_BYTES
            wanted = BOUNCE_CLAIM_PAGES
        else:
            wanted = math.ceil(core_pages_max / bounce_depth)
        bounce_block_pages = max(1, min(wanted, (L1_OP_BUDGET_BYTES - reserved) // (block_slots * page_size)))
        if dynamic:
            bounce_units = math.ceil(num_pages / bounce_block_pages)
            counter_core = (grid.x // 2, grid.y // 2)
            for core in full_grid:
                roles[core] = "bounce claimer"
        if staged:
            bounce_stage_pages = (
                bounce_block_pages if BOUNCE_STAGE_PAGES == 0 else min(BOUNCE_STAGE_PAGES, bounce_block_pages)
            )

    cb_pages = bounce_depth * bounce_block_pages
    segments = valid_segments(input_tensor, page_size) if regime != "bounce" else []
    swapped = _NOC_SWAP[BOUNCE_NOC_SWAP]
    noc_swap_cores = [core for core in full_grid if swapped(*core, grid)] if regime == "bounce" else []
    return {
        "regime": regime,
        "valid_segments": segments,
        "fallback_from_bank": fallback,
        "walk": _WALK[regime],
        "movers": movers,
        "owner_cores": owners,
        "kernel_cores": kernel_cores,
        "roles": roles,
        "core_args": core_args,
        "num_pages": num_pages,
        "tensor_rows_tiles": rows_tiles,
        "tensor_cols_tiles": cols_tiles,
        "page_size": page_size,
        "movers_per_owner": movers_per_owner,
        "owned_shard_w_tiles": owned_shard_w_tiles,
        "remote_shard_w_tiles": remote_shard_w_tiles,
        "noc_plan": noc_mask is not None,
        "run_address_at": run_address_at,
        "run_cap_pages": run_cap,
        "owner_rotate": push_split is not None,
        "push_split_sixteenths": push_split,
        "bounce_depth": bounce_depth,
        "bounce_block_pages": bounce_block_pages,
        "bounce_write_run_pages": BOUNCE_WRITE_RUN_PAGES,
        "bounce_order": bounce_order,
        "bounce_read_coalesce": regime == "bounce" and BOUNCE_READ_COALESCE,
        "bounce_stage_pages": bounce_stage_pages,
        "bounce_noc_swap": BOUNCE_NOC_SWAP if regime == "bounce" else "none",
        "noc_swap_cores": noc_swap_cores,
        "cb_bounce_pages": cb_pages,
        "bounce_units": bounce_units,
        "counter_core": counter_core,
        "l1_op_bytes": (dst_share_pages + cb_pages + bounce_stage_pages) * page_size
        + (bounce_depth * BOUNCE_ID_BYTES if bounce_units else 0),
    }


def _mover_configs(regime, movers_per_owner, noc_swapped=False):
    """(processor/NoC config, kernel source, mover_index) per kernel; mover 0 takes the default placement.

    bounce is one mover split into a reader and a writer, so both halves are mover 0 of 1; noc_swapped puts its
    reads on NoC1 and its writes on NoC0, each half keeping its RISC.
    """
    pull = ttnn.ReaderConfigDescriptor()
    pull_second = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
    push = ttnn.WriterConfigDescriptor()
    push_second = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
    if regime == "bounce" and noc_swapped:
        read = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
        write = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
        return [(read, PULL_KERNEL, 0), (write, PUSH_KERNEL, 0)]
    if regime == "bounce":
        return [(pull, PULL_KERNEL, 0), (push, PUSH_KERNEL, 0)]
    if regime.startswith("pull"):
        return [(pull, PULL_KERNEL, 0), (pull_second, PULL_KERNEL, 1)][:movers_per_owner]
    return [(push, PUSH_KERNEL, 0), (push_second, PUSH_KERNEL, 1)][:movers_per_owner]


def create_program_descriptor(plan, input_tensor, output_tensor, program_hash):
    """One ProgramDescriptor for the plan; base addresses are common RT args patched per call."""
    assert output_tensor.buffer_aligned_page_size() == plan["page_size"], "input and output page sizes differ"
    assert list(output_tensor.padded_shape) == list(input_tensor.padded_shape), "input and output tile grids differ"

    core_ranges = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(sx, sy), ttnn.CoreCoord(ex, ey)) for sx, sy, ex, ey in plan["kernel_cores"]]
    )
    accessor_args = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()) + list(
        ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
    )
    common_args = [input_tensor.buffer_address(), output_tensor.buffer_address()]
    counter_noc = (0, 0)
    if plan["bounce_units"]:
        counter = input_tensor.device().worker_core_from_logical_core(ttnn.CoreCoord(*plan["counter_core"]))
        counter_noc = (counter.x, counter.y)

    # Kernel groups: (cores, NoC-swapped). A bounce NoC swap splits the grid into a default and a swapped group.
    all_cores = [
        (x, y) for sx, sy, ex, ey in plan["kernel_cores"] for y in range(sy, ey + 1) for x in range(sx, ex + 1)
    ]
    swapped = set(plan["noc_swap_cores"])
    groups = [
        (group, flag)
        for group, flag in (
            ([c for c in all_cores if c not in swapped], False),
            ([c for c in all_cores if c in swapped], True),
        )
        if group
    ]

    kernels = []
    for group, noc_swapped in groups:
        group_ranges = (
            core_ranges
            if len(group) == len(all_cores)
            else ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in group])
        )
        for config, source, mover_index in _mover_configs(plan["regime"], plan["movers_per_owner"], noc_swapped):
            ct_args = [
                plan["walk"],
                plan["page_size"],
                plan["num_pages"],
                plan["movers_per_owner"],
                mover_index,
                CB_BOUNCE_PAGES,
                plan["bounce_block_pages"],
                plan["bounce_write_run_pages"],
                _BOUNCE_ORDER[plan["bounce_order"]],
                int(plan["bounce_read_coalesce"]),
                plan["bounce_stage_pages"],
                CB_BOUNCE_STAGE,
                plan["tensor_cols_tiles"],
                plan["owned_shard_w_tiles"],
                plan["remote_shard_w_tiles"],
                int(plan["noc_plan"]),
                int(plan["owner_rotate"]),
                PULL_WINDOW_TRIDS if plan["regime"] == "pull_bank" else 0,
                plan["bounce_units"],
                counter_noc[0],
                counter_noc[1],
                CB_BOUNCE_IDS,
                plan["run_address_at"],
                plan["run_cap_pages"],
                len(plan["valid_segments"]),
            ]
            for i in range(MAX_VALID_SEGMENTS):
                ct_args += list(plan["valid_segments"][i]) if i < len(plan["valid_segments"]) else [0, 0]
            ct_args += [int(VALID_SEGMENT_STATE)] + accessor_args
            runtime_args = ttnn.RuntimeArgs()
            mover_args = plan["core_args"][mover_index]
            for x, y in group:
                if (x, y) in mover_args:
                    runtime_args[x][y] = mover_args[(x, y)]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(source),
                    core_ranges=group_ranges,
                    compile_time_args=ct_args,
                    runtime_args=runtime_args,
                    common_runtime_args=common_args,
                    config=config,
                    defines=[(define, "1") for define in ABLATE_DEFINES] + ([("G6_ZONES", "1")] if STAGE_ZONES else []),
                )
            )

    cbs = []
    if plan["regime"] == "bounce":
        cbs.append(
            ttnn.CBDescriptor(
                total_size=plan["cb_bounce_pages"] * plan["page_size"],
                core_ranges=core_ranges,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_BOUNCE_PAGES,
                        data_format=input_tensor.dtype,
                        page_size=plan["page_size"],
                    )
                ],
            )
        )

    if plan["bounce_stage_pages"]:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=plan["bounce_stage_pages"] * plan["page_size"],
                core_ranges=core_ranges,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_BOUNCE_STAGE,
                        data_format=input_tensor.dtype,
                        page_size=plan["page_size"],
                    )
                ],
            )
        )

    semaphores = []
    if plan["bounce_units"]:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=plan["bounce_depth"] * BOUNCE_ID_BYTES,
                core_ranges=core_ranges,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_BOUNCE_IDS, data_format=ttnn.uint32, page_size=BOUNCE_ID_BYTES
                    )
                ],
            )
        )
        # The claim counter: every launch starts it at 0 (program semaphores are written before the kernels start).
        semaphores.append(ttnn.SemaphoreDescriptor(id=CLAIM_SEMAPHORE, core_ranges=core_ranges, initial_value=0))

    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
    descriptor.custom_program_hash = program_hash
    return descriptor


def patch_addresses(descriptor, src_address, dst_address):
    """Point a cached descriptor at this call's buffers (common RT args 0 and 1 of every dataflow kernel).

    A kernel with no common RT args (the general path's dtype-conversion compute kernel) holds no address.
    """
    for kernel in descriptor.kernels:
        if len(kernel.common_runtime_args) < 2:
            continue
        kernel.common_runtime_args[0] = src_address
        kernel.common_runtime_args[1] = dst_address


# ---------------------------------------------------------------------------
# General path (Refinement 7): every call the tile-grid regimes above do not take.
# ---------------------------------------------------------------------------
# A flat range of items, item = (logical row, output page of that row), split over the grid; each core reads its
# items' source pages (or page segments) into cb_general_read and writes them out (kernels/gen_to_memory_config_general*).
# Both sides are addressed through TensorAccessor page ids, so every placement the accessor knows is covered:
# interleaved, legacy 2D sharded in either orientation, ND sharded; any rank; ROW_MAJOR or TILE; any dtype. A dtype
# conversion (TILE) adds a compute kernel that copies cb_general_read (input format) into cb_general_write (target
# format).

GENERAL_READER = KERNEL_DIR / "gen_to_memory_config_general_reader.cpp"
GENERAL_WRITER = KERNEL_DIR / "gen_to_memory_config_general_writer.cpp"
GENERAL_COMPUTE = KERNEL_DIR / "gen_to_memory_config_general_compute.cpp"

# Block knobs of the general path; every CB size and trip count derives from these.
GENERAL_BLOCK_PAGES = 8  # pages per NoC barrier / CB handshake
GENERAL_CB_BLOCKS = 2  # blocks in flight per CB (reads of block b + 1 overlap the writes of block b)
GENERAL_CB_BUDGET_BYTES = 64 * 1024  # op CB bytes per core: blocks shrink (to 1 page) and big pages split to fit
# it. Kept small: the CB region sits below every L1 tensor already resident on the core (an L1 output can be large).
GENERAL_MAX_ROW_RANK = 8  # g6g::MAX_ROW_RANK
GENERAL_CONVERT_FP32_DEST = False  # dtype conversion through a float32 DEST (rounds) instead of 16-bit (truncates)
# Work split when a side is in L1 and its page ids are the items (Refinement 8): each L1 bank core takes the
# items whose page sits in its own bank (item stride = bank count), and the owner of a legacy 2D L1 shard (ROW_MAJOR
# orientation, TILE) takes its shard's pages, so that side's transfers are core-local. The sides tried, in order:
# "target" (the writes stay on the core), "source" (the reads do); () = contiguous item ranges over the grid.
# Applied to dtype conversions only. Measured ([1024, 1024], 1-2 page blocks): "target" takes a
# DRAM -> L1 conversion from up to 1.24x stock (remote writes of a wider output page) to 0.41-0.97x; "source" makes
# L1 -> DRAM 2-12 % slower than the contiguous split (the DRAM writes, which bind, then cycle half the banks per core).
GENERAL_BANK_LOCAL_SIDES = ("target",)
# Block knobs of a dtype conversion (the read -> unpack/pack -> write pipeline; a pure move keeps GENERAL_BLOCK_PAGES /
# GENERAL_CB_BLOCKS for both halves). A core's walk is short (~pages / cores), so its reader blocks are sized to it:
# from a DRAM source ceil(walk / GENERAL_CONVERT_BLOCKS_PER_WALK) pages per NoC barrier (amortizing the DRAM read
# latency without serializing the three stages), at most GENERAL_CONVERT_BLOCK_PAGES; from an L1 source (no read
# latency to amortize) GENERAL_CONVERT_L1_SOURCE_BLOCK_PAGES. Up to GENERAL_CONVERT_CB_BLOCKS blocks in flight (at
# least 2) within GENERAL_CB_BUDGET_BYTES. Measured ([1024, 1024], 4 pairs x 3 placements): 10-page walks from DRAM
# 2-page blocks beat 8 by 3-15 %; 32-page walks 8 beat 2 by 19-47 %; from L1 into DRAM 1-2 pages beat 8 by 3-30 %.
GENERAL_CONVERT_BLOCKS_PER_WALK = 4
GENERAL_CONVERT_BLOCK_PAGES = 8
GENERAL_CONVERT_L1_SOURCE_BLOCK_PAGES = 1
GENERAL_CONVERT_CB_BLOCKS = 4
# The writer's pages per flush / CB handshake in a conversion: None = the reader's block (default); N = N pages (the
# compute packs page by page, so a 1-page writer starts each write as its page lands). Measured neutral to 20 % slower
# at 1 (sharded targets), so it stays at None.
GENERAL_CONVERT_WRITE_PAGES = None
# With core-local reads (an L1 interleaved source, the target elsewhere): True = the writer takes NoC0 and the reader
# NoC1 (the reads never leave the core); False = the default reader NoC0 / writer NoC1. Measured (L1 -> DRAM, every
# pair, 1024 tiles): NoC0 DRAM writes are 1.3-1.9x slower than NoC1, so the knob stays at False.
GENERAL_LOCAL_READS_WRITER_NOC0 = False

CB_GENERAL_READ = 0
CB_GENERAL_WRITE = 1  # dtype conversion only; otherwise the writer drains CB_GENERAL_READ
CB_GENERAL_SCRATCH = 2  # differing ROW_MAJOR page widths only

_ELEMENT_BYTES = {
    ttnn.bfloat16: 2,
    ttnn.float32: 4,
    ttnn.uint32: 4,
    ttnn.int32: 4,
    ttnn.uint16: 2,
    ttnn.uint8: 1,
}
if hasattr(ttnn, "fp8_e4m3"):
    _ELEMENT_BYTES[ttnn.fp8_e4m3] = 1


def element_bytes(dtype):
    if dtype in _ELEMENT_BYTES:
        return _ELEMENT_BYTES[dtype]
    raise ValueError(f"gen_to_memory_config: no ROW_MAJOR element size for {dtype}")


def _round_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def _row_geometry(tensor):
    """(logical row dims, padded row dims, logical W units, padded W units, page units) of one side."""
    shape, padded = list(tensor.shape), list(tensor.padded_shape)
    if tensor.layout == ttnn.TILE_LAYOUT:
        tile_h, tile_w = tensor.tile.tile_shape
        shape = [1] * (2 - len(shape)) + shape
        padded = [1] * (2 - len(padded)) + padded
        logical_rows = shape[:-2] + [math.ceil(shape[-2] / tile_h)]
        padded_rows = padded[:-2] + [math.ceil(padded[-2] / tile_h)]
        return logical_rows, padded_rows, math.ceil(shape[-1] / tile_w), math.ceil(padded[-1] / tile_w), 1
    shape = [1] * (1 - len(shape)) + shape
    padded = [1] * (1 - len(padded)) + padded
    page_units = tensor.buffer_page_size() // element_bytes(tensor.dtype)
    return shape[:-1], padded[:-1], shape[-1], padded[-1], page_units


def _row_dims(logical, in_padded, out_padded):
    """Equal-rank row dims, outer dims merged while they are unpadded on both sides, at most GENERAL_MAX_ROW_RANK."""
    rank = max(len(logical), len(in_padded), len(out_padded), 1)
    logical = [1] * (rank - len(logical)) + list(logical)
    in_padded = [1] * (rank - len(in_padded)) + list(in_padded)
    out_padded = [1] * (rank - len(out_padded)) + list(out_padded)
    for dims in (in_padded, out_padded):
        if any(p < l for p, l in zip(dims, logical)):
            raise ValueError(f"gen_to_memory_config: padded row dims {dims} smaller than the logical {logical}")
    while len(logical) > GENERAL_MAX_ROW_RANK:
        if logical[0] == in_padded[0] == out_padded[0] and logical[1] == in_padded[1] == out_padded[1]:
            merged = logical[0] * logical[1]
            logical, in_padded, out_padded = [merged] + logical[2:], [merged] + in_padded[2:], [merged] + out_padded[2:]
        else:
            raise ValueError(f"gen_to_memory_config: more than {GENERAL_MAX_ROW_RANK} padded row dims")
    return logical, in_padded, out_padded


def build_general_plan(input_tensor, output_tensor):
    """Plan of the general path for this input / output pair (both allocated: page sizes come from the buffers)."""
    if input_tensor.layout != output_tensor.layout:
        raise ValueError("gen_to_memory_config: input and output layouts differ")
    convert = input_tensor.dtype != output_tensor.dtype
    tile = input_tensor.layout == ttnn.TILE_LAYOUT
    if convert and not tile:
        raise ValueError("gen_to_memory_config: a dtype conversion needs TILE layout")
    in_logical, in_padded, w_units, in_w_padded, in_page_units = _row_geometry(input_tensor)
    out_logical, out_padded, out_w_units, out_w_padded, out_page_units = _row_geometry(output_tensor)
    if out_w_units != w_units or math.prod(in_logical) != math.prod(out_logical):
        raise ValueError("gen_to_memory_config: input and output logical shapes differ")
    logical, in_padded, out_padded = _row_dims(in_logical, in_padded, out_padded)

    in_page_bytes = input_tensor.buffer_page_size()
    out_page_bytes = output_tensor.buffer_page_size()
    unit_bytes = 0 if tile else element_bytes(input_tensor.dtype)
    if not tile and in_page_units != out_page_units and (in_page_bytes % unit_bytes or out_page_bytes % unit_bytes):
        raise ValueError("gen_to_memory_config: ROW_MAJOR page sizes are not whole elements")
    if not convert and in_page_units == out_page_units and in_page_bytes != out_page_bytes:
        raise ValueError(f"gen_to_memory_config: page sizes {in_page_bytes} and {out_page_bytes} differ")

    align = max(ttnn.get_dram_alignment(), ttnn.get_l1_alignment())
    # A ROW_MAJOR output page larger than one slot of the budget (GENERAL_CB_BLOCKS slots + the scratch) moves in
    # pieces of piece_units elements, each a multiple of align bytes so every piece's target offset stays aligned.
    piece_units, pieces_per_page = out_page_units, 1
    if not tile:
        max_piece_bytes = GENERAL_CB_BUDGET_BYTES // (GENERAL_CB_BLOCKS + 1) - align
        if out_page_bytes > max_piece_bytes:
            quantum = align // math.gcd(align, unit_bytes)  # elements per aligned step
            piece_units = max(quantum, max_piece_bytes // unit_bytes // quantum * quantum)
            pieces_per_page = math.ceil(out_page_units / piece_units)
    segmented = in_page_units != out_page_units or pieces_per_page > 1
    piece_bytes = piece_units * unit_bytes
    read_slot = _round_up(piece_bytes if segmented else in_page_bytes, align)
    write_slot = _round_up(piece_bytes if segmented else out_page_bytes, align)
    scratch_bytes = _round_up(align + min(in_page_bytes, piece_bytes), align) if segmented else 0

    items_per_row = math.ceil(w_units / out_page_units) * pieces_per_page
    out_pages_per_row = math.ceil(out_w_padded / out_page_units)
    total = math.prod(logical) * items_per_row
    device = input_tensor.device()
    in_pages_per_row = math.ceil(in_w_padded / in_page_units)

    def items_are_pages(tensor, padded, pages_per_row):
        # Item i is page i of the tensor (its rows unpadded, one item per whole page).
        return padded == logical and not segmented and items_per_row == pages_per_row

    def local_walks(tensor, padded, pages_per_row):
        """{core: (first, count, run length, run stride)} keeping the tensor's transfers on its own cores, or None."""
        config = tensor.memory_config()
        if config.buffer_type != ttnn.BufferType.L1 or not items_are_pages(tensor, padded, pages_per_row):
            return None
        if config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
            # Page i sits in L1 bank i mod num_banks: each bank core walks its own pages (runs of 1, bank count apart).
            covers, num_banks = bank_cores_cover_grid(device)
            if not covers:
                return None
            return {
                core: (bank, (total - bank + num_banks - 1) // num_banks, 1, num_banks)
                for core, bank in bank_core_map(device, num_banks).items()
                if bank < total
            }
        if (
            tensor.layout == ttnn.TILE_LAYOUT
            and config.shard_spec is not None
            and config.shard_spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
            and config.memory_layout
            in (
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            )
        ):
            # A legacy 2D shard: its owner walks the shard's valid rectangle (runs of its width, one tile row apart).
            rows_tiles, cols_tiles, tile_h, tile_w = tile_grid(tensor)
            if rows_tiles * cols_tiles != total:
                return None
            _, _, n_rows, n_cols = shard_grid(config, rows_tiles, cols_tiles, tile_h, tile_w)
            owners = owner_cores(config, n_rows, n_cols)
            rects = owner_rects(config, rows_tiles, cols_tiles, tile_h, tile_w)
            return {
                core: (first, rows * cols, cols, cols_tiles)
                for core, (rows, cols, first) in zip(owners, rects)
                if rows > 0 and cols > 0
            }
        return None

    local_side, core_items = None, None  # core -> (first item, item count, run length, run stride)
    if convert:
        sides = {
            "target": (output_tensor, out_padded, out_pages_per_row),
            "source": (input_tensor, in_padded, in_pages_per_row),
        }
        for side in GENERAL_BANK_LOCAL_SIDES:
            core_items = local_walks(*sides[side])
            if core_items:
                local_side = side
                break
    if not core_items:
        core_items = {}
        grid = device.compute_with_storage_grid_size()
        grid_cores = [(x, y) for y in range(grid.y) for x in range(grid.x)]
        num_cores = max(1, min(total, len(grid_cores)))
        base, extra = divmod(total, num_cores)
        start = 0
        for i, core in enumerate(grid_cores[:num_cores]):
            n = base + (1 if i < extra else 0)
            core_items[core] = (start, n, max(n, 1), max(n, 1))
            start += n

    slot_bytes = read_slot + (write_slot if convert else 0)
    budget = GENERAL_CB_BUDGET_BYTES - scratch_bytes
    if convert:
        walk = max(walk_items[1] for walk_items in core_items.values())
        if input_tensor.memory_config().buffer_type == ttnn.BufferType.L1:
            block_cap = GENERAL_CONVERT_L1_SOURCE_BLOCK_PAGES
        else:
            block_cap = min(GENERAL_CONVERT_BLOCK_PAGES, max(1, math.ceil(walk / GENERAL_CONVERT_BLOCKS_PER_WALK)))
        cb_blocks = max(2, min(GENERAL_CONVERT_CB_BLOCKS, budget // (block_cap * slot_bytes)))
    else:
        block_cap, cb_blocks = GENERAL_BLOCK_PAGES, GENERAL_CB_BLOCKS
    block_pages = max(1, min(block_cap, budget // (cb_blocks * slot_bytes)))
    write_block_pages = block_pages
    if convert and GENERAL_CONVERT_WRITE_PAGES is not None:
        write_block_pages = min(GENERAL_CONVERT_WRITE_PAGES, block_pages)

    rows_identity = lambda padded: int(padded == logical)  # noqa: E731
    pad = GENERAL_MAX_ROW_RANK - len(logical)
    return {
        "regime": "general",
        "convert": convert,
        "segmented": segmented,
        "ct_args": [
            in_page_units,
            out_page_units,
            w_units,
            items_per_row,
            in_pages_per_row,
            out_pages_per_row,
            unit_bytes,
            in_page_bytes,
            out_page_bytes,
            block_pages,
            CB_GENERAL_READ,
            CB_GENERAL_WRITE if convert else CB_GENERAL_READ,
            CB_GENERAL_SCRATCH,
            align,
            len(logical),
            rows_identity(in_padded),
            rows_identity(out_padded),
            piece_units,
            pieces_per_page,
            write_block_pages,
        ]
        + [1] * pad
        + list(logical)
        + [1] * pad
        + list(in_padded)
        + [1] * pad
        + list(out_padded),
        "read_cb_bytes": cb_blocks * block_pages * read_slot,
        "read_slot": read_slot,
        "write_cb_bytes": cb_blocks * block_pages * write_slot if convert else 0,
        "write_slot": write_slot,
        "scratch_bytes": scratch_bytes,
        "block_pages": block_pages,
        "num_items": total,
        "core_items": core_items,
        "local_side": local_side,
        "kernel_cores": core_rects(list(core_items)),
        "l1_op_bytes": cb_blocks * block_pages * (read_slot + (write_slot if convert else 0)) + scratch_bytes,
    }


def create_general_program_descriptor(plan, input_tensor, output_tensor, program_hash):
    """One ProgramDescriptor of the general path; base addresses are common RT args 0 and 1 (patch_addresses)."""
    core_ranges = ttnn.CoreRangeSet(
        [ttnn.CoreRange(ttnn.CoreCoord(sx, sy), ttnn.CoreCoord(ex, ey)) for sx, sy, ex, ey in plan["kernel_cores"]]
    )
    ct_args = (
        list(plan["ct_args"])
        + list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    )
    common_args = [
        input_tensor.buffer_address(),
        output_tensor.buffer_address(),
        input_tensor.buffer_aligned_page_size(),
        output_tensor.buffer_aligned_page_size(),
    ]
    runtime_args = ttnn.RuntimeArgs()
    for (x, y), walk in plan["core_items"].items():
        runtime_args[x][y] = list(walk)
    reader_config, writer_config = ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()
    if plan["local_side"] == "source" and GENERAL_LOCAL_READS_WRITER_NOC0:
        reader_config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
        )
        writer_config = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
        )

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(GENERAL_READER),
            core_ranges=core_ranges,
            compile_time_args=ct_args,
            runtime_args=runtime_args,
            common_runtime_args=common_args,
            config=reader_config,
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(GENERAL_WRITER),
            core_ranges=core_ranges,
            compile_time_args=ct_args,
            runtime_args=runtime_args,
            common_runtime_args=common_args,
            config=writer_config,
        ),
    ]

    # A pure move leaves the CB format unread; a conversion's CBs carry the two dtypes the compute kernel unpacks
    # and packs.
    read_format = input_tensor.dtype if plan["convert"] else ttnn.uint32
    cbs = [
        ttnn.CBDescriptor(
            total_size=plan["read_cb_bytes"],
            core_ranges=core_ranges,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=CB_GENERAL_READ, data_format=read_format, page_size=plan["read_slot"]
                )
            ],
        )
    ]
    if plan["segmented"]:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=plan["scratch_bytes"],
                core_ranges=core_ranges,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_GENERAL_SCRATCH, data_format=ttnn.uint32, page_size=plan["scratch_bytes"]
                    )
                ],
            )
        )
    if plan["convert"]:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=plan["write_cb_bytes"],
                core_ranges=core_ranges,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=CB_GENERAL_WRITE, data_format=output_tensor.dtype, page_size=plan["write_slot"]
                    )
                ],
            )
        )
        # GENERAL_CONVERT_FP32_DEST False: the source unpacks to 16-bit source registers, so float32 -> bfloat16
        # truncates the mantissa exactly as ttnn.to_memory_config does (measured: native truncates, a float32 DEST
        # with unpack-to-DEST rounds to nearest even, one ulp off on ~half the values).
        compute_config = ttnn.ComputeConfigDescriptor(fp32_dest_acc_en=GENERAL_CONVERT_FP32_DEST)
        if GENERAL_CONVERT_FP32_DEST and input_tensor.dtype == ttnn.float32:
            modes = [ttnn.UnpackToDestMode.Default] * 64
            modes[CB_GENERAL_READ] = ttnn.UnpackToDestMode.UnpackToDestFp32
            compute_config.unpack_to_dest_mode = modes
        compute_runtime_args = ttnn.RuntimeArgs()
        for (x, y), (start, count, _, _) in plan["core_items"].items():
            compute_runtime_args[x][y] = [start, count]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(GENERAL_COMPUTE),
                core_ranges=core_ranges,
                compile_time_args=[CB_GENERAL_READ, CB_GENERAL_WRITE],
                runtime_args=compute_runtime_args,
                config=compute_config,
            )
        )

    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    descriptor.custom_program_hash = program_hash
    return descriptor
