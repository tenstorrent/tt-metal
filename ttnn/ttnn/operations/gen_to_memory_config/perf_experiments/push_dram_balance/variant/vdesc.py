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

# ---- push_dram_balance experiment knobs (push_shard regime only; defaults = the op's current behaviour) ----
PUSH_EXP = 0  # 1 = experimental push walk (kernel define PUSH_EXP), per-mover RT args below
PUSH_ORDER = 0  # 0 row-major slots, 1 each shard row rotated by rot, 2 whole shard (valid pages) rotated by rot
PUSH_ROT = "none"  # "none" | "k" (owner index) | "bank" (owner k's first write on DRAM bank k % banks) | "spread"
PUSH_SELECT = 0  # 0 contiguous ranges of the walk per mover, 1 DRAM-bank mask per mover
PUSH_SPLIT16 = 8  # 2 movers, select 0: sixteenths of the walk mover 0 takes
PUSH_MASKS = "parity"  # select 1: "parity" (mover 0 even banks) | "half" (mover 0 banks < banks / 2)
PUSH_NOC_MAP = "none"  # push cores whose movers use the opposite NoC (keys of _NOC_SWAP)
PUSH_DRAM_BANKS = 8
PUSH_SPLIT_SLOPE16 = (
    0  # 2 movers, select 0: mover 0 share = SPLIT16 + SLOPE16 * (0.5 - u), u = mean of x, y over the grid
)
# The recommended rule as one switch (overrides the knobs above for push_shard into DRAM interleaved):
#   owners on >= 4 core rows                      -> 2 movers, rows rotated (bank), NoC1 mover 10/16 of each shard
#   owners on 1 core row and >= 64 KiB per owner  -> 2 movers, rows rotated (bank), NoC1 mover 13/16
#   otherwise                                     -> the op's current push (1 mover, shard_pages walk)
PUSH_AUTO = 0
PUSH_AUTO_MIN_ROWS = 4
PUSH_AUTO_ONE_ROW_MIN_BYTES = 65536


def push_auto_split16(in_config, memory_config, owners, rows_tiles, cols_tiles, tile_h, tile_w, page_size):
    """NoC1 mover share (sixteenths) of the recommended rule, or None for the op's current push."""
    if memory_config.buffer_type != ttnn.BufferType.DRAM or memory_config.is_sharded():
        return None
    owner_rows = len({y for _, y in owners})
    shard_h, shard_w, _, _ = shard_grid(in_config, rows_tiles, cols_tiles, tile_h, tile_w)
    if owner_rows >= PUSH_AUTO_MIN_ROWS:
        return 10
    if owner_rows == 1 and shard_h * shard_w * page_size >= PUSH_AUTO_ONE_ROW_MIN_BYTES:
        return 13
    return None


def push_knob_key():
    return (
        PUSH_EXP,
        PUSH_ORDER,
        PUSH_ROT,
        PUSH_SELECT,
        PUSH_SPLIT16,
        PUSH_MASKS,
        PUSH_NOC_MAP,
        PUSH_DRAM_BANKS,
        PUSH_SPLIT_SLOPE16,
        PUSH_AUTO,
        PUSH_AUTO_MIN_ROWS,
        PUSH_AUTO_ONE_ROW_MIN_BYTES,
    )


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
    if regime in ("pull_shard", "push_shard"):
        owners = dst_owners if regime == "pull_shard" else src_owners
        movers = list(owners)
        kernel_cores = _bounding_box(owners)
        shard_of = {core: k for k, core in enumerate(owners)}
        sx, sy, ex, ey = kernel_cores
        direction = regime.split("_")[0]
        for y in range(sy, ey + 1):
            for x in range(sx, ex + 1):
                k = shard_of.get((x, y))
                core_args[(x, y)] = [NO_SHARD if k is None else k]
                roles[(x, y)] = "idle" if k is None else f"{direction}_owner {k}"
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
    push_exp = None
    movers_per_owner = MOVERS_PER_OWNER if regime != "bounce" else 1
    if regime == "push_shard" and PUSH_AUTO:
        split16 = push_auto_split16(in_config, memory_config, owners, rows_tiles, cols_tiles, tile_h, tile_w, page_size)
        if split16 is not None:
            movers_per_owner = 2
            push_exp = _push_exp_args(
                in_config,
                owners,
                rows_tiles,
                cols_tiles,
                tile_h,
                tile_w,
                grid,
                movers=2,
                split16=split16,
                order=1,
                rot_rule="bank",
                select=0,
                slope16=0,
            )
    elif regime == "push_shard" and PUSH_EXP:
        push_exp = _push_exp_args(in_config, owners, rows_tiles, cols_tiles, tile_h, tile_w, grid)
        swap = _NOC_SWAP[PUSH_NOC_MAP]
        noc_swap_cores = [core for core in full_grid if swap(*core, grid)]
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
        "movers_per_owner": movers_per_owner,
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
        "push_exp": push_exp,
    }


def _push_exp_args(
    in_config,
    owners,
    rows_tiles,
    cols_tiles,
    tile_h,
    tile_w,
    grid,
    movers=None,
    split16=None,
    order=None,
    rot_rule=None,
    select=None,
    slope16=None,
):
    """CT extras and per-mover RT args [shard, rot, begin, end, mask] of the experimental push walk."""
    shard_h, shard_w, n_rows, n_cols = shard_grid(in_config, rows_tiles, cols_tiles, tile_h, tile_w)
    movers = MOVERS_PER_OWNER if movers is None else movers
    split16 = PUSH_SPLIT16 if split16 is None else split16
    order = PUSH_ORDER if order is None else order
    rot_rule = PUSH_ROT if rot_rule is None else rot_rule
    select = PUSH_SELECT if select is None else select
    slope16 = PUSH_SPLIT_SLOPE16 if slope16 is None else slope16
    banks = PUSH_DRAM_BANKS
    all_banks = (1 << banks) - 1
    if PUSH_MASKS == "parity":
        masks = [sum(1 << b for b in range(banks) if b % 2 == 0), sum(1 << b for b in range(banks) if b % 2 == 1)]
    elif PUSH_MASKS == "half":
        masks = [(1 << (banks // 2)) - 1, all_banks ^ ((1 << (banks // 2)) - 1)]
    else:
        raise ValueError(PUSH_MASKS)
    per_mover = [dict() for _ in range(movers)]
    n_owners = len(owners)
    for k, core in enumerate(owners):
        sr, sc = divmod(k, n_cols)
        rv = min(shard_h, rows_tiles - sr * shard_h)
        cv = min(shard_w, cols_tiles - sc * shard_w)
        n = rv * cv
        page0 = sr * shard_h * cols_tiles + sc * shard_w
        if rot_rule == "none":
            rot = 0
        elif rot_rule == "k":
            rot = k
        elif rot_rule == "bank":
            rot = (k - page0) % banks
        elif rot_rule == "spread":
            rot = (k * n) // n_owners
        else:
            raise ValueError(rot_rule)
        for m in range(movers):
            if select == 0:
                u = (core[0] / max(1, grid.x - 1) + core[1] / max(1, grid.y - 1)) / 2
                share16 = min(16.0, max(0.0, split16 + slope16 * (0.5 - u)))
                split = n if movers == 1 else int(n * share16 / 16 + 0.5)
                begin, end = (0, split) if m == 0 else (split, n)
                mask = all_banks
            else:
                begin, end = 0, n
                mask = all_banks if movers == 1 else masks[m]
            per_mover[m][core] = [k, rot, begin, end, mask]
    ct = [shard_h, shard_w, rows_tiles, cols_tiles, n_cols, order, select]
    return {"ct": ct, "rt": per_mover}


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
    if noc_swapped:
        push = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0)
        push_second = ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
        )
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
            ] + accessor_args
            exp = plan.get("push_exp")
            if exp is not None:
                ct_args = ct_args + exp["ct"]
            runtime_args = ttnn.RuntimeArgs()
            for x, y in group:
                if exp is not None:
                    runtime_args[x][y] = exp["rt"][mover_index].get((x, y), [NO_SHARD, 0, 0, 0, 0])
                elif (x, y) in plan["core_args"]:
                    runtime_args[x][y] = plan["core_args"][(x, y)]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(source),
                    core_ranges=group_ranges,
                    compile_time_args=ct_args,
                    runtime_args=runtime_args,
                    common_runtime_args=common_args,
                    config=config,
                    defines=[(define, "1") for define in ABLATE_DEFINES]
                    + ([("G6_ZONES", "1")] if STAGE_ZONES else [])
                    + ([("PUSH_EXP", "1")] if exp is not None else []),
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
