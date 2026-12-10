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
MOVERS_PER_OWNER = 1  # data-movement RISCs sharing one owner's block (1 or 2)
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
# Kernel defines of both movers; perf ablation only (G6_ABLATE_READ / G6_ABLATE_WRITE stub the transfers and keep
# their address walk, G6_ABLATE_WALK skips an owner's walk, G6_ABLATE_REORDER the L1 reorder of a staged read).
ABLATE_DEFINES = ()
# Compile the G6_* stage zones into the kernels (define G6_ZONES). Off by default: under the device profiler each
# recorded zone costs about 51 cycles, about 80 ns per owner kernel, which the measured kernel span would include.
STAGE_ZONES = False
L1_OP_BUDGET_BYTES = 1347776  # per-core L1 the model leaves the op (BB-05)

# reshard_l1_route experiment knobs (defaults = the op at d1d0cd922ec).
# Which owner side moves an L1-shard -> L1-shard page: "auto" = more owners moves, ties pull (op_design L4);
# "pull" = the target owners whenever the target is L1 sharded; "push" = the source owners whenever the source is;
# "fewer" = the side with fewer owner cores moves, ties pull.
SHARD_DIRECTION = "auto"
PUSH_NOC = 1  # NoC of the push mover (BRISC); 1 = WriterConfigDescriptor default
PULL_NOC = 0  # NoC of the pull mover (NCRISC); 0 = ReaderConfigDescriptor default
# Owner walks: 0 = one transfer per page (shard_pages iterator); 1 = one transfer per run of pages contiguous in both
# the owned shard row and the remote side (num_contiguous_pages), one address computation per run.
SHARD_RUNS = 0
# MOVERS_PER_OWNER == 2: 0 = second mover on the other RISC and the other NoC (DM_DEDICATED_NOC);
# 1 = second mover on the other RISC and the SAME NoC, both kernels in DM_DYNAMIC_NOC.
SECOND_SAME_NOC = 0
# L1-shard <-> L1-shard owner walks with SHARD_RUNS: 1 = the host picks a NoC per run (link-load model below) and both
# RISCs of the owner walk its runs, NCRISC issuing the NoC0 runs and BRISC the NoC1 runs (DM_DEDICATED_NOC).
NOC_PLAN = 0
NOC_PLAN_MAX_RUNS = 256  # runs per owner the plan covers (8 mask words); more -> no plan

CB_BOUNCE_PAGES = 0
CB_BOUNCE_STAGE = 1
WALK_SHARD, WALK_BANK, WALK_BOUNCE = 0, 1, 2  # gen_to_memory_config_common.hpp
NO_SHARD = 0xFFFFFFFF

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


def _bounding_box(cores):
    xs = [x for x, _ in cores]
    ys = [y for _, y in cores]
    return (min(xs), min(ys), max(xs), max(ys))


def _shard_runs(owned_cfg, remote_cfg, remote_owners, owners, rows_tiles, cols_tiles, tile_h, tile_w, owned_is_dst):
    """Per owner, the runs for_each_shard_run visits, in its order: [(remote core, pages)]. A run stays in one row of
    the owned shard and in one remote shard (remote shards wider than one page are contiguous along a row)."""
    o_sh, o_sw, _, o_cols = shard_grid(owned_cfg, rows_tiles, cols_tiles, tile_h, tile_w)
    r_sh, r_sw, _, r_cols = shard_grid(remote_cfg, rows_tiles, cols_tiles, tile_h, tile_w)
    runs = []
    for k in range(len(owners)):
        sr, sc = divmod(k, o_cols)
        rows = min(o_sh, rows_tiles - sr * o_sh)
        cols = min(o_sw, cols_tiles - sc * o_sw)
        mine = []
        for i in range(rows):
            row = sr * o_sh + i
            col = sc * o_sw
            end = col + cols
            while col < end:
                if r_sw == 1 and cols_tiles != 1:
                    n = 1
                else:
                    n = min(end, (col // r_sw + 1) * r_sw) - col
                remote_shard = (row // r_sh) * r_cols + col // r_sw
                mine.append((remote_owners[remote_shard], n))
                col += n
        runs.append(mine)
    return runs


def _noc_path(src, dst, noc, grid):
    """Links a transfer crosses, in logical coordinates (worker order is the physical order; the torus wraps through
    non-worker rows/columns that hold no endpoint, so link sharing is the same). NoC0: +x then +y; NoC1: -y then -x."""
    (x, y), (tx, ty) = src, dst
    links = [("INJ", noc, src)]
    if noc == 0:
        while x != tx:
            links.append(("E", x, y))
            x = (x + 1) % grid.x
        while y != ty:
            links.append(("S", x, y))
            y = (y + 1) % grid.y
    else:
        while y != ty:
            links.append(("N", x, y))
            y = (y - 1) % grid.y
        while x != tx:
            links.append(("W", x, y))
            x = (x - 1) % grid.x
    links.append(("EJ", noc, dst))
    return links


def noc_plan(transfers, grid):
    """NoC (0/1) per transfer (src core, dst core, bytes) that greedily lowers (busiest link, sum of squared loads)."""
    paths = [[_noc_path(s, d, n, grid) for n in (0, 1)] for s, d, _ in transfers]
    load = {}
    nocs = [0] * len(transfers)
    for (s, d, b), p in zip(transfers, paths):
        for link in p[0]:
            load[link] = load.get(link, 0) + b

    def score():
        values = load.values()
        return (max(values), sum(v * v for v in values))

    best = score()
    for _ in range(20):
        changed = False
        for i, ((s, d, b), p) in enumerate(zip(transfers, paths)):
            old, new = p[nocs[i]], p[1 - nocs[i]]
            for link in old:
                load[link] -= b
            for link in new:
                load[link] = load.get(link, 0) + b
            trial = score()
            if trial < best:
                best = trial
                nocs[i] ^= 1
                changed = True
            else:
                for link in new:
                    load[link] -= b
                for link in old:
                    load[link] += b
        if not changed:
            break
    return nocs, best[0]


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

    # Selection function of op_design.md (Regimes): the side with more owner cores moves, ties pull.
    if dst_l1 and dst_sh:
        if SHARD_DIRECTION == "pull" or not src_owners:
            regime = "pull_shard"
        elif SHARD_DIRECTION == "push":
            regime = "push_shard"
        elif SHARD_DIRECTION == "fewer":
            regime = "push_shard" if len(src_owners) < len(dst_owners) else "pull_shard"
        else:
            regime = "push_shard" if (src_owners and len(src_owners) > len(dst_owners)) else "pull_shard"
    elif dst_l1:
        regime = "push_shard" if src_owners else "pull_bank"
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
    core_args = {}
    bounce_depth = 0
    bounce_block_pages = 0
    bounce_stage_pages = 0
    owners = []
    owned_shard_w_tiles = 0
    noc_planned = False
    if regime in ("pull_shard", "push_shard"):
        owners = dst_owners if regime == "pull_shard" else src_owners
        movers = list(owners)
        kernel_cores = _bounding_box(owners)
        shard_of = {core: k for k, core in enumerate(owners)}
        sx, sy, ex, ey = kernel_cores
        direction = regime.split("_")[0]
        owned_config = memory_config if regime == "pull_shard" else in_config
        o_sh, o_sw, _, o_cols = shard_grid(owned_config, rows_tiles, cols_tiles, tile_h, tile_w)
        owned_shard_w_tiles = o_sw
        for y in range(sy, ey + 1):
            for x in range(sx, ex + 1):
                k = shard_of.get((x, y))
                if k is None:
                    core_args[(x, y)] = [NO_SHARD, 0, 0, 0]
                else:
                    # Run walk: first page id of the shard, its valid tile rows and columns (ragged edge shards).
                    sr, sc = divmod(k, o_cols)
                    core_args[(x, y)] = [
                        k,
                        sr * o_sh * cols_tiles + sc * o_sw,
                        min(o_sh, rows_tiles - sr * o_sh),
                        min(o_sw, cols_tiles - sc * o_sw),
                    ]
                roles[(x, y)] = "idle" if k is None else f"{direction}_owner {k}"
        # NoC plan: both sides L1 sharded (every endpoint a worker core), runs coalesced.
        noc_planned = bool(NOC_PLAN and SHARD_RUNS and src_owners and dst_owners)
        if noc_planned:
            remote_cfg, remote_owners = (
                (in_config, src_owners) if regime == "pull_shard" else (memory_config, dst_owners)
            )
            runs = _shard_runs(
                owned_config,
                remote_cfg,
                remote_owners,
                owners,
                rows_tiles,
                cols_tiles,
                tile_h,
                tile_w,
                regime == "pull_shard",
            )
            if max(len(r) for r in runs) > NOC_PLAN_MAX_RUNS:
                noc_planned = False
        if noc_planned:
            flat = []
            for k, mine in enumerate(runs):
                for remote, n in mine:
                    src, dst = (remote, owners[k]) if regime == "pull_shard" else (owners[k], remote)
                    flat.append((src, dst, n * page_size))
            nocs, busiest = noc_plan(flat, grid)
            if not any(nocs) and regime == "pull_shard" and PULL_NOC == 0:
                noc_planned = False  # every run on NoC0: one mover, no second kernel
        if noc_planned:
            words = (NOC_PLAN_MAX_RUNS + 31) // 32
            at = 0
            for k, mine in enumerate(runs):
                mask = [0] * words
                for i in range(len(mine)):
                    if nocs[at + i]:
                        mask[i // 32] |= 1 << (i % 32)
                at += len(mine)
                core_args[owners[k]] = core_args[owners[k]] + mask
            for core, args in core_args.items():
                if len(args) == 4:
                    core_args[core] = args + [0] * words
    elif regime in ("pull_bank", "push_bank"):
        movers = full_grid
        kernel_cores = (0, 0, grid.x - 1, grid.y - 1)
        roles = {core: "bank_walker" for core in full_grid}
    else:
        movers = full_grid
        kernel_cores = (0, 0, grid.x - 1, grid.y - 1)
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
            core_args[core] = [first_of(start), core_pages, rotation]
            roles[core] = f"bounce [{start}, {start + core_pages})"
            start += core_pages
        assert start == num_pages, f"bounce split covers {start} of {num_pages} pages"
        for core in full_grid:
            if core not in core_args:
                core_args[core] = [0, 0, 0]
                roles[core] = "idle"
        core_pages_max = pages_1
        # A coalesced read of a strided source (interleaved, or a sharded one a single page wide) needs the stage;
        # BB-05 covers the ring and the stage together.
        staged = (
            BOUNCE_READ_COALESCE
            and page_size < BOUNCE_STAGE_BELOW_PAGE_BYTES
            and source_strided(in_config, rows_tiles, cols_tiles, tile_h, tile_w)
        )
        bounce_depth = BOUNCE_STAGED_DEPTH if staged else BOUNCE_DEPTH
        block_slots, reserved = bounce_depth, 0
        if staged and BOUNCE_STAGE_PAGES == 0:
            block_slots += 1
        elif staged:
            reserved = BOUNCE_STAGE_PAGES * page_size
        bounce_block_pages = max(
            1,
            min(
                math.ceil(core_pages_max / bounce_depth),
                (L1_OP_BUDGET_BYTES - reserved) // (block_slots * page_size),
            ),
        )
        if staged:
            bounce_stage_pages = (
                bounce_block_pages if BOUNCE_STAGE_PAGES == 0 else min(BOUNCE_STAGE_PAGES, bounce_block_pages)
            )

    cb_pages = bounce_depth * bounce_block_pages
    swapped = _NOC_SWAP[BOUNCE_NOC_SWAP]
    noc_swap_cores = [core for core in full_grid if swapped(*core, grid)] if regime == "bounce" else []
    return {
        "regime": regime,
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
        "movers_per_owner": (2 if noc_planned else MOVERS_PER_OWNER) if regime != "bounce" else 1,
        "bounce_depth": bounce_depth,
        "bounce_block_pages": bounce_block_pages,
        "bounce_write_run_pages": BOUNCE_WRITE_RUN_PAGES,
        "bounce_order": bounce_order,
        "bounce_read_coalesce": regime == "bounce" and BOUNCE_READ_COALESCE,
        "bounce_stage_pages": bounce_stage_pages,
        "bounce_noc_swap": BOUNCE_NOC_SWAP if regime == "bounce" else "none",
        "noc_swap_cores": noc_swap_cores,
        "cb_bounce_pages": cb_pages,
        "l1_op_bytes": (dst_share_pages + cb_pages + bounce_stage_pages) * page_size,
        "shard_runs": SHARD_RUNS if regime in ("pull_shard", "push_shard") else 0,
        "noc_plan": int(regime in ("pull_shard", "push_shard") and noc_planned),
        "owned_shard_w_tiles": owned_shard_w_tiles,
    }


def _mover_configs(regime, movers_per_owner, noc_swapped=False):
    """(processor/NoC config, kernel source, mover_index) per kernel; mover 0 takes the default placement.

    bounce is one mover split into a reader and a writer, so both halves are mover 0 of 1; noc_swapped puts its
    reads on NoC1 and its writes on NoC0, each half keeping its RISC.
    """
    nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
    mode = (
        ttnn.NOC_MODE.DM_DYNAMIC_NOC if (movers_per_owner == 2 and SECOND_SAME_NOC) else ttnn.NOC_MODE.DM_DEDICATED_NOC
    )
    second_pull_noc = PULL_NOC if SECOND_SAME_NOC else 1 - PULL_NOC
    second_push_noc = PUSH_NOC if SECOND_SAME_NOC else 1 - PUSH_NOC
    R0, R1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
    if PULL_NOC == 0 and mode == ttnn.NOC_MODE.DM_DEDICATED_NOC:
        pull = ttnn.ReaderConfigDescriptor()
    else:
        pull = ttnn.DataMovementConfigDescriptor(processor=R1, noc=nocs[PULL_NOC], noc_mode=mode)
    pull_second = ttnn.DataMovementConfigDescriptor(processor=R0, noc=nocs[second_pull_noc], noc_mode=mode)
    if PUSH_NOC == 1 and mode == ttnn.NOC_MODE.DM_DEDICATED_NOC:
        push = ttnn.WriterConfigDescriptor()
    else:
        push = ttnn.DataMovementConfigDescriptor(processor=R0, noc=nocs[PUSH_NOC], noc_mode=mode)
    push_second = ttnn.DataMovementConfigDescriptor(processor=R1, noc=nocs[second_push_noc], noc_mode=mode)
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

    sx, sy, ex, ey = plan["kernel_cores"]
    core_ranges = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(sx, sy), ttnn.CoreCoord(ex, ey))])
    accessor_args = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()) + list(
        ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
    )
    common_args = [input_tensor.buffer_address(), output_tensor.buffer_address()]

    # Kernel groups: (cores, NoC-swapped). A bounce NoC swap splits the grid into a default and a swapped group.
    all_cores = [(x, y) for y in range(sy, ey + 1) for x in range(sx, ex + 1)]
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
                plan["shard_runs"],
                plan["owned_shard_w_tiles"],
                plan["tensor_cols_tiles"],
                plan["noc_plan"],
            ] + accessor_args
            runtime_args = ttnn.RuntimeArgs()
            for x, y in group:
                if (x, y) in plan["core_args"]:
                    runtime_args[x][y] = plan["core_args"][(x, y)]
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

    descriptor = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    descriptor.custom_program_hash = program_hash
    return descriptor


def patch_addresses(descriptor, src_address, dst_address):
    """Point a cached descriptor at this call's buffers (common RT args 0 and 1 of every kernel)."""
    for kernel in descriptor.kernels:
        kernel.common_runtime_args[0] = src_address
        kernel.common_runtime_args[1] = dst_address
