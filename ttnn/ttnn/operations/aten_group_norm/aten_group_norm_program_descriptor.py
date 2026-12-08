# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_group_norm program descriptor (the adopted gen_group_norm engine's): CBs, kernels, arguments, the multicast channel and the gather semaphore.

Everything here is derived from the `plan` object (gen_group_norm._build_plan): no block extent, buffer depth
or core assignment is restated. Buffer addresses are common runtime arguments, patched per call
(patch_buffer_addresses) so that a cached description is never rebuilt.
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# CB indices (one allocation order on every participating core: the multicast and the gather rely on it).
CB_INPUT_TILES = 0  # resident input block, column-major from the core's stagger column
CB_CENTRED_TILES = 1  # the same pages after centring (alias of CB_INPUT_TILES)
CB_OUTPUT_TILES = 2  # normalised tiles on their way out
CB_PIVOT_SRC_TILES = 3  # root: first tile rows of the sample
CB_AFFINE_ROWS = 4  # root: weight rows then bias rows, row 0 of each tile
CB_SCALER = 5  # SUM scaler of the column reductions
CB_GROUP_SPREAD = 6  # root: pivot matrix, stats matrix
CB_HANDOFF_OUT = 7  # compute -> writer: pivot / moments / scale+shift
CB_BCAST_IN = 8  # writer -> compute: pivot / scale+shift
CB_GATHER = 9  # root: one row per core of the group, per stat and channel column
CB_WORK_A = 10  # compute-internal
CB_WORK_B = 11  # compute-internal
CB_TAIL_MASK = 12  # 0/1 rows of the sample's last tile row (allocated only when H*W % 32 != 0)
# ROW_MAJOR legs of the shard-resident regime (allocated only on those legs; math stays on tiles):
CB_INPUT_STICKS = 13  # ROW_MAJOR input rows, 32 rows x block width per tile row: the tilize source
CB_NORMALIZED_TILES = 14  # normalised tiles in the tile block, on their way to the untilize
CB_OUTPUT_STICKS = 15  # ROW_MAJOR output rows: the untilize target
CB_INPUT_SHARD = 16  # shard width not a multiple of 32: the input shard as the reader's copy source
CB_OUTPUT_SHARD = 17  # shard width not a multiple of 32: the output shard as the writer's copy target
# Packed solve (allocated only when the plan packs the solve rows): row selectors, held by the root.
CB_ROW_PACK = 18  # tile r: element (r, 0) = 1 (row 0 of a row tile -> row r of a solve tile)
CB_ROW_UNPACK = 19  # tile r: element (0, r) = 1 (row r of a solve tile -> row 0 of a row tile)
# Load throttle (allocated only when the plan throttles the load): compute -> reader, one credit per finished chunk.
CB_LOAD_CREDIT = 20
LOAD_CREDIT_PAGE_BYTES = 32  # a credit carries no data: the smallest NoC-aligned page
# Spread exchange (allocated only when the plan cuts a group period into channel chunks): the root's partial
# group sums on their way to the roots of the period's other chunks, and the rows that arrive from them.
CB_SPREAD_OUT = 21  # compute -> writer: one group-space row tile per run (pivot; sum(d), sum(d*d))
CB_SPREAD_IN = 22  # writer -> compute: row p of a run's tile = the partial of the period's chunk p
# Compact statistics (allocated only when the plan takes them): what crosses a kernel or a core is packed.
CB_PACKED_IN = 23  # root, writer -> compute: [e][s], column j on row j % rows of tile j / rows (the writer's staging)
CB_PACKED_OUT = 24  # root, compute -> writer: [scale][shift] in the same packing (alias of CB_PACKED_IN)
CB_PACKED_LANDING = 25  # every core: where a multicast payload lands before the writer unpacks it
CB_SHIFT_ROWS = 26  # writer -> compute: the shift rows, one row tile per column (alias of CB_WORK_B)
# Exact pivot (float32 input; the plan's `exact_pivot`): ids that are unpacked straight to an fp32 DEST.
CB_PIVOT_REP = (
    27  # root, reader -> compute: one value of each group on every row of its lanes (alias of CB_HANDOFF_OUT)
)
CB_PIVOT_FULL = 28  # the pivot tiles of cb_bcast_in, the pivot on every row (alias of CB_BCAST_IN)
CB_PIVOT_SRC_EXACT = 29  # root: the pivot rows of a TILE input once more (alias of CB_PIVOT_SRC_TILES)
PIVOT_FLAG_BYTES = 64  # the pivot regime word behind the pivot tiles of a payload, as one NoC-aligned run
# Exact statistics (the plan's `exact_stats`): ids unpacked straight to an fp32 DEST, no pages of their own.
CB_WORK_A_FP32 = 30  # the second-moment rows on their way to the SFPU column sum; root: statistics read losslessly
CB_WORK_B_FP32 = 31  # root: statistics read losslessly (alias of CB_WORK_B)
CB_SCALE_SHIFT_FP32 = 32  # the scale / shift rows of cb_bcast_in, broadcast into DEST without SrcB (alias)
# mean / rstd (aten_group_norm Refinement 2; allocated only when the program writes them).
CB_STATS_ROWS = 33  # root, compute -> reader: [mean x block width][rstd x block width] row tiles (alias of a work ring)
CB_STATS_STAGE = 34  # root's reader: row images of its windows, then the owners' landing tiles (contributor rows)
CB_PIVOT_STATS_FP32 = 35  # root: the pivot rows of cb_bcast_in read losslessly into DEST for mean = pivot + e (alias)

NUM_CB_SLOTS = 64  # length of the per-CB unpack-to-dest table (every CB slot of a core)

SEM_GATHER = 0  # arrivals at the group root
SEM_SPREAD = 1  # spread exchange: partial rows arrived at a root from the roots of its group period
SEM_STATS = 2  # mean / rstd: contributor rows arrived at the owner of a window (cumulative over blocks)
SEM_MCAST_BASE = 3  # the multicast channel allocates its semaphores from here

MCAST_PREFIX = "mcast"

# Structure constants of the scheme (not block knobs): defined once here, handed to the kernels as named
# compile-time arguments, and used by the CB inventory below.
NUM_STATS = 2  # sum(d) and sum(d*d): the two halves of one rendezvous payload
SPREAD_MATRICES = 2  # pivot matrix, stats matrix (groups that do not straddle tiles)
SCALER_DTYPE = ttnn.bfloat16  # reduce-scaler convention
TILE_ROWS = 32  # rows of a tile: the most channel columns one solve tile holds
SPREAD_ROUND_RUNS = 1 + NUM_STATS  # runs a root exchanges per block: the pivot round, then the statistics round
STATS_STAGE_MIN_BYTES = 64  # cb_stats_stage of a program whose roots own no group: one NoC-aligned page


def spread_exchange_tiles_of(spread_peers):
    """Tiles per run of cb_spread_in: one row per chunk root of the group period (0: no exchange)."""
    return -(-spread_peers // TILE_ROWS)


def solve_packing(block_width_tiles, solve_packed, compact_stats=False):
    """How the root's solve lays out its per-column rows: (solve_tiles, solve_rows_per_tile, row_select_tiles).

    Packed (the plan's `solve_packed`): the rows of up to TILE_ROWS channel columns share one
    tile, so the SFPU solve runs on ceil(block_width / TILE_ROWS) tiles per statistic, and `row_select_tiles`
    selector tiles (per selector CB) pack and unpack them. Otherwise one row tile per column and no selector.
    Compact statistics (the plan's `compact_stats`): the same packing, done by the writer's row copies, so no
    selector. Single source for the CB inventory and for the kernels' named compile-time arguments.
    """
    if solve_packed or compact_stats:
        rows = min(block_width_tiles, TILE_ROWS)
        return -(-block_width_tiles // rows), rows, 0 if compact_stats else rows
    return block_width_tiles, 1, 0


def affine_stage_tiles_of(block_width_tiles, compact_stats):
    """Pages behind the packed weight / bias tiles of cb_affine_rows that the reader stages the sticks in
    (compact statistics; a stick is one tile row)."""
    return -(-NUM_STATS * block_width_tiles // TILE_ROWS) if compact_stats else 0


def handoff_tiles_of(block_width_tiles, slots_nominal, group_cols=0):
    """Nominal page count of the rendezvous CBs and the work rings (every push and pop of cb_handoff_out /
    cb_bcast_in is this count). It holds a payload of the root, [stat 0 x block width][stat 1 x block width], and
    the moment rows of a block, one pair per slot. A slot is a tile column of the block, so the two are the same
    size, except in the banked split, where the slots are the row ranges of the core's one tile column.
    Compact statistics (`group_cols` > 0, the group periods of a block): one statistic's rows at a time, or the
    block's group-space moment tiles."""
    if group_cols:
        return max(block_width_tiles, NUM_STATS * group_cols)
    return NUM_STATS * max(block_width_tiles, slots_nominal)


def gather_cols_of(block_width_tiles, group_cols=0):
    """Tiles per gather tile row and statistic: one per channel column, or (compact statistics) per group period."""
    return group_cols or block_width_tiles


# What a CB of the inventory is backed on: an allocation of its own, or (regime shard_resident) the core's
# resident shard of the input / output tensor, zero-copy.
BACKING_OWN = None
BACKING_INPUT_SHARD = "input_shard"
BACKING_OUTPUT_SHARD = "output_shard"


def cb_inventory(
    *,
    nominal_block_tiles,
    output_window_tiles,
    pivot_rows_tiles,
    block_width_tiles,
    gather_tiles_per_col,
    spread_tiles,
    tail_mask_tiles,
    solve_packed,
    slots_nominal=None,
    in_dtype,
    out_dtype,
    affine_dtype,
    stat_dtype,
    shard_resident=False,
    input_row_major=False,
    output_row_major=False,
    inplace=False,
    sticks_padded=False,
    shard_stick_bytes=0,
    shard_blocks=1,
    stage_tiles=None,
    load_credit_pages=0,
    spread_peers=0,
    group_cols=0,
    exact_pivot=False,
    pivot_grid=False,
    bcast_payloads=1,
    exact_stats=False,
    exact_normalize=False,
    stats_stage_bytes=0,
    stats_ring=None,
):
    """The one CB inventory: a list of (num_pages, page dtype, [CB indices], backing, page bytes) in allocation
    order. `page bytes` is None for a tile page of `page dtype`.

    Both the L1 regime predicate (plan["l1_bytes_per_core"], via cb_inventory_bytes) and the CBDescriptors of
    the program are derived from this list, so the bound that is checked is the footprint that is allocated.
    Every CB is allocated on every participating core (address identity for the multicast and the gather).

    Regime shard_resident: the block is the core's input shard and the result is produced in its output shard
    (CB ids on those shards, no allocation of their own; the shards are L1 this op occupies, so they stay in
    the byte count). Math is on tiles; where the tile block lives depends on the layouts:

    - TILE in, TILE out: the input shard carries cb_input_tiles and the root's cb_pivot_src_tiles; the output
      shard is the tile block (cb_centred_tiles, cb_output_tiles: normalize transforms it in place).
    - ROW_MAJOR in: the input shard carries cb_input_sticks (tile-size pages: 32 rows of the block width per
      tile row) and the tilize packs into the tile block, which then also carries cb_input_tiles and
      cb_pivot_src_tiles.
    - ROW_MAJOR out: the tile block cannot be the output shard (an untilize is not done in place), so it is one
      block of its own (cb_centred_tiles, cb_normalized_tiles) and the untilize packs into cb_output_sticks on
      the output shard.
    - inplace: the output shard IS the input shard (one descriptor, the input and the output ids).
    - shard_blocks > 1 (a shard of several whole samples): a shard-backed CB is that many blocks long and its
      ids walk it block by block; a block of its own stays one block (a ring). A padded tail is masked in place
      at the base of the centred block, which must then be a ring: cb_centred_tiles gets a block of its own
      and normalize packs into the output shard.
    - sticks_padded (shard width not a multiple of 32, ROW_MAJOR in and out): the tilize / untilize walk rows
      of whole tiles, so the sticks are staged in one zero-padded block of their own (cb_input_sticks and
      cb_output_sticks, disjoint lifetimes); the shards carry cb_input_shard / cb_output_shard, the address
      the reader copies from and the writer copies to inside this core's L1. The staging block is `stage_tiles`
      long (the plan's stage_rows_tiles: the whole block, or a window of tile rows the tilize and the untilize
      work through). A shard of several blocks has the next block staged while the last one is stored, so the
      two ids then get a staging block each.

    Compact statistics (`group_cols` > 0): the rendezvous CBs and the work rings hold one statistic's rows, the
    gather one group-space row per core, and the shift rows arrive on the pages of cb_work_b, where they are
    expanded in place.

    Exact pivot (`exact_pivot`): no page of its own. cb_pivot_rep is an id on the pages of cb_handoff_out (the
    reader fills them before the root's first hand-over of a block, which overwrites them tile by tile),
    cb_pivot_full an id on the pages of cb_bcast_in (the pivot payload, read without the FPU) and
    cb_pivot_src_exact an id on the pivot rows of a TILE input (a tilized ROW_MAJOR one has cb_input_tiles).
    Grid pivot (`pivot_grid`, bfloat16 input): cb_pivot_rep only, the same id on the same pages; it holds the
    rounding constants of the block's groups (row 0 of a tile per channel column) instead of the values.
    Exact statistics (`exact_stats`): no page of its own either. cb_work_a_fp32 / cb_work_b_fp32 are ids on the
    pages of the work rings and cb_scale_shift_fp32 one on cb_bcast_in, all three unpacked straight to DEST (the
    statistics are read through them without SrcA / SrcB); cb_gather itself is unpacked straight to DEST.

    mean / rstd (`stats_ring` set: the program writes them): cb_stats_rows is an id on the pages of that work ring
    (no bytes), cb_pivot_stats_fp32 one on cb_bcast_in (unpacked straight to DEST), and cb_stats_stage one page of
    `stats_stage_bytes` (the row images and the landing tiles of _stats_roles).

    Streamed two pass (the plan's `two_pass`): `nominal_block_tiles` is the input ring (a whole number of
    sub-blocks, pushed and popped a sub-block at a time), `slots_nominal` the slots of one moment hand-over (a
    sub-block's), and cb_bcast_in holds `bcast_payloads` = 2 payloads: the pivot stays for pass 2 and the scale /
    shift payload lands behind it.
    """
    compact_stats = group_cols > 0
    pivot_src_ids = [CB_PIVOT_SRC_TILES] + ([CB_PIVOT_SRC_EXACT] if exact_pivot else [])
    handoff_tiles = handoff_tiles_of(block_width_tiles, slots_nominal or block_width_tiles, group_cols)
    gather_tiles = NUM_STATS * gather_tiles_per_col * gather_cols_of(block_width_tiles, group_cols)
    solve_tiles, _, row_select_tiles = solve_packing(block_width_tiles, solve_packed, compact_stats)
    affine_tiles = NUM_STATS * solve_tiles + affine_stage_tiles_of(block_width_tiles, compact_stats)
    tiles = nominal_block_tiles
    if shard_resident:
        assert not sticks_padded or (input_row_major and output_row_major)
        assert not inplace or (input_row_major and output_row_major)
        home = []  # ids on the tile block besides cb_centred_tiles
        on_input, on_output = [], []
        if input_row_major:
            home += [CB_INPUT_TILES, CB_PIVOT_SRC_TILES]
            on_input.append(CB_INPUT_SHARD if sticks_padded else CB_INPUT_STICKS)
        else:
            on_input += [CB_INPUT_TILES] + pivot_src_ids
        home.append(CB_CENTRED_TILES)
        if output_row_major:
            home.append(CB_NORMALIZED_TILES)
            on_output.append(CB_OUTPUT_SHARD if sticks_padded else CB_OUTPUT_STICKS)
        else:
            home.append(CB_OUTPUT_TILES)
        centred_ring = shard_blocks > 1 and tail_mask_tiles > 0 and not output_row_major
        assert not centred_ring or not input_row_major
        # A ROW_MAJOR shard as a CB: tile-size pages when its rows are whole tiles wide, else its own sticks.
        shard_tiles = shard_blocks * tiles
        shard_rows = shard_tiles // block_width_tiles * 32
        in_pages, in_page_bytes = (shard_rows, shard_stick_bytes) if sticks_padded else (shard_tiles, None)
        out_pages, out_page_bytes = in_pages, in_page_bytes
        block = []
        if inplace:
            block.append((in_pages, in_dtype, on_input + on_output, BACKING_INPUT_SHARD, in_page_bytes))
        else:
            block.append((in_pages, in_dtype, on_input, BACKING_INPUT_SHARD, in_page_bytes))
        if output_row_major:
            block.append((tiles, out_dtype, home, BACKING_OWN, None))
            if not inplace:
                block.append((out_pages, out_dtype, on_output, BACKING_OUTPUT_SHARD, out_page_bytes))
        elif centred_ring:
            block.append((tiles, out_dtype, [CB_CENTRED_TILES], BACKING_OWN, None))
            block.append((shard_tiles, out_dtype, [CB_OUTPUT_TILES], BACKING_OUTPUT_SHARD, None))
        else:
            block.append((shard_tiles, out_dtype, home, BACKING_OUTPUT_SHARD, None))
        if sticks_padded:
            stage_tiles = tiles if stage_tiles is None else stage_tiles
            if shard_blocks > 1:
                block.append((stage_tiles, in_dtype, [CB_INPUT_STICKS], BACKING_OWN, None))
                block.append((stage_tiles, out_dtype, [CB_OUTPUT_STICKS], BACKING_OWN, None))
            else:
                block.append((stage_tiles, in_dtype, [CB_INPUT_STICKS, CB_OUTPUT_STICKS], BACKING_OWN, None))
    else:
        block = [
            # one allocation, two ids (alias)
            (tiles, in_dtype, [CB_INPUT_TILES, CB_CENTRED_TILES], BACKING_OWN, None),
            (output_window_tiles, out_dtype, [CB_OUTPUT_TILES], BACKING_OWN, None),
            (pivot_rows_tiles * block_width_tiles, in_dtype, pivot_src_ids, BACKING_OWN, None),
        ]
    inventory = block + [
        (affine_tiles, affine_dtype, [CB_AFFINE_ROWS], BACKING_OWN, None),  # weight rows, bias rows
        (1, SCALER_DTYPE, [CB_SCALER], BACKING_OWN, None),
        (spread_tiles, stat_dtype, [CB_GROUP_SPREAD], BACKING_OWN, None),
        (
            handoff_tiles,
            stat_dtype,
            [CB_HANDOFF_OUT] + ([CB_PIVOT_REP] if exact_pivot or pivot_grid else []),
            BACKING_OWN,
            None,
        ),
        (
            bcast_payloads * handoff_tiles,
            stat_dtype,
            [CB_BCAST_IN]
            + ([CB_PIVOT_FULL] if exact_pivot else [])
            + ([CB_SCALE_SHIFT_FP32] if exact_normalize else [])
            + ([CB_PIVOT_STATS_FP32] if stats_ring else []),
            BACKING_OWN,
            None,
        ),
        (gather_tiles, stat_dtype, [CB_GATHER], BACKING_OWN, None),
        (
            handoff_tiles,
            stat_dtype,
            [CB_WORK_A]
            + ([CB_WORK_A_FP32] if exact_stats else [])
            + ([CB_STATS_ROWS] if stats_ring == "work_a" else []),
            BACKING_OWN,
            None,
        ),
        (
            handoff_tiles,
            stat_dtype,
            [CB_WORK_B]
            + ([CB_SHIFT_ROWS] if compact_stats else [])
            + ([CB_WORK_B_FP32] if exact_stats else [])
            + ([CB_STATS_ROWS] if stats_ring == "work_b" else []),
            BACKING_OWN,
            None,
        ),
    ]
    if stats_ring:
        inventory.append((1, out_dtype, [CB_STATS_STAGE], BACKING_OWN, max(stats_stage_bytes, STATS_STAGE_MIN_BYTES)))
    if compact_stats:
        packed_tiles = NUM_STATS * solve_tiles
        inventory.append((packed_tiles, stat_dtype, [CB_PACKED_IN, CB_PACKED_OUT], BACKING_OWN, None))
        inventory.append((packed_tiles, stat_dtype, [CB_PACKED_LANDING], BACKING_OWN, None))
    if tail_mask_tiles:
        inventory.append((tail_mask_tiles, in_dtype, [CB_TAIL_MASK], BACKING_OWN, None))
    if row_select_tiles:
        inventory.append((row_select_tiles, stat_dtype, [CB_ROW_PACK], BACKING_OWN, None))
        inventory.append((row_select_tiles, stat_dtype, [CB_ROW_UNPACK], BACKING_OWN, None))
    if load_credit_pages:
        # One page per chunk of a block: the compute kernel never waits for space to hand a credit over.
        inventory.append((load_credit_pages, SCALER_DTYPE, [CB_LOAD_CREDIT], BACKING_OWN, LOAD_CREDIT_PAGE_BYTES))
    if spread_peers:
        # Both rounds of a block go through each ring once, so every round starts at the same address on every root.
        inventory.append((SPREAD_ROUND_RUNS, stat_dtype, [CB_SPREAD_OUT], BACKING_OWN, None))
        spread_in_tiles = SPREAD_ROUND_RUNS * spread_exchange_tiles_of(spread_peers)
        inventory.append((spread_in_tiles, stat_dtype, [CB_SPREAD_IN], BACKING_OWN, None))
    return inventory


def _page_bytes(dtype, page_bytes):
    return ttnn.tile_size(dtype) if page_bytes is None else page_bytes


def cb_inventory_bytes(inventory):
    """Per-core L1 bytes of a CB inventory (the closed form of l1_ledger.md), resident shards included."""
    return sum(pages * _page_bytes(dtype, page_bytes) for pages, dtype, _, _, page_bytes in inventory)


# Common runtime argument slots (buffer addresses, patched per call).
READER_COMMON = ("input", "weight", "bias", "mean", "rstd")
WRITER_COMMON = ("output",)


def _float_bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _stat_bits(value, stat_dtype):
    """One element of the stat format: fp32 bits, or bfloat16 bits rounded to nearest."""
    bits = _float_bits(value)
    if stat_dtype == ttnn.float32:
        return bits
    return ((bits + 0x8000) >> 16) & 0xFFFF


def _core_range_set(cores):
    """CoreRangeSet of a list of (x, y), runs of one grid row merged."""
    ranges = []
    for x, y in sorted(cores, key=lambda c: (c[1], c[0])):
        if ranges and ranges[-1][2] == y and ranges[-1][1] + 1 == x:
            ranges[-1][1] = x
        else:
            ranges.append([x, x, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(x1, y)) for x0, x1, y in ranges])


def _cb(core_ranges, num_pages, page_size, formats):
    return ttnn.CBDescriptor(
        total_size=num_pages * page_size,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
            for index, dtype in formats
        ],
    )


def _shard_cb(tensor, pages, dtype, indices, core_ranges, page_size):
    """CB ids on a tensor's resident shard (zero-copy): one descriptor on the shard buffer, one format per id."""
    cb = ttnn.cb_descriptor_from_sharded_tensor(indices[0], tensor, 0, 0, core_ranges)
    if cb.total_size != pages * page_size:
        raise ValueError(
            f"gen_group_norm: the shard holds {cb.total_size} bytes in pages of {tensor.buffer_page_size()}, "
            f"the plan expects {pages} pages of {page_size}"
        )
    cb.format_descriptors = [
        ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size) for index in indices
    ]
    return cb


def _build_cbs(inventory, core_ranges, input_tensor, output_tensor):
    """The CBDescriptors of an inventory. Shard-backed ones hold this call's buffers: rebuilt per call."""
    shard_of = {BACKING_INPUT_SHARD: input_tensor, BACKING_OUTPUT_SHARD: output_tensor}
    cbs = []
    for pages, dtype, indices, backing, page_bytes in inventory:
        page_size = _page_bytes(dtype, page_bytes)
        if backing is BACKING_OWN:
            cbs.append(_cb(core_ranges, pages, page_size, [(index, dtype) for index in indices]))
        else:
            cbs.append(_shard_cb(shard_of[backing], pages, dtype, indices, core_ranges, page_size))
    return cbs


def _mcast_order(groups, group_size):
    """(core order, sender index): the order in which the multicast's consecutive groups are the plan's combine
    groups, and the place of each group's root (its first core) in that order, the same in every group."""
    wanted = sorted(tuple(sorted(g["cores"])) for g in groups)
    cores = [core for g in groups for core in g["cores"]]
    for order, key in (
        (ttnn.McastCoreOrder.RowMajor, lambda c: (c[1], c[0])),
        (ttnn.McastCoreOrder.ColumnMajor, lambda c: (c[0], c[1])),
    ):
        ordered = sorted(cores, key=key)
        if sorted(tuple(sorted(ordered[i : i + group_size])) for i in range(0, len(ordered), group_size)) != wanted:
            continue
        sender_indices = {sorted(g["cores"], key=key).index(tuple(g["root"])) for g in groups}
        if len(sender_indices) == 1:
            return order, sender_indices.pop()
    raise ValueError(f"gen_group_norm: the combine groups are not consecutive runs of the core grid: {groups}")


def create_program_descriptor(input_tensor, output_tensor, weight, bias, *, plan, epsilon, cfg, stats_outputs=None):
    """`stats_outputs`: (mean, rstd), the (N, G) TILE tensors the roots write (plan["write_stats"]), or None."""
    device = input_tensor.device()
    assert (stats_outputs is not None) == plan["write_stats"]
    mean_tensor, rstd_tensor = stats_outputs if stats_outputs is not None else (None, None)
    wb = plan["block_width_tiles"]
    kt = plan["gather_tiles_per_col"]
    stat_dtype = plan["stat_dtype"]
    affine_dtype = plan["affine_dtype"]
    in_dtype = input_tensor.dtype
    out_dtype = output_tensor.dtype
    # A float32 input is centred in DEST: FPU operands carry a 10-bit mantissa, too short for x - pivot when the
    # mean of a group is large against its spread.
    centre_in_dest = in_dtype == ttnn.float32
    group_cols = plan["group_cols"] if plan["compact_stats"] else 0
    handoff_tiles = handoff_tiles_of(wb, plan["handoff_slots"], group_cols)
    gather_cols = gather_cols_of(wb, group_cols)
    gather_tiles = NUM_STATS * kt * gather_cols
    solve_tiles, solve_rows_per_tile, row_select_tiles = solve_packing(wb, plan["solve_packed"], plan["compact_stats"])

    all_cores = [c["core"] for c in plan["cores"]]
    participating = _core_range_set(all_cores)

    # ---------------- circular buffers ----------------
    # The inventory the plan's L1 predicate was evaluated on (single source: cb_inventory).
    shard_resident = plan["shard_resident"]
    input_row_major = plan["input_row_major"]
    output_row_major = plan["output_row_major"]
    assert input_row_major or input_tensor.buffer_page_size() == ttnn.tile_size(in_dtype)
    assert output_row_major or output_tensor.buffer_page_size() == ttnn.tile_size(out_dtype)
    cbs = _build_cbs(plan["cb_inventory"], participating, input_tensor, output_tensor)

    # ---------------- arguments shared by the three kernels ----------------
    group_elems = plan["channels_per_group"]
    # Exact statistics without the grid pivot centre on 0 (the pivot spread is scaled by 0: d = x, exact).
    pivot_scale = 0.0 if plan["zero_pivot"] else 1.0 / (plan["pivot_positions"] * group_elems)
    stats_scale = 1.0 / (plan["positions"] * group_elems)
    # Exact spread: the stats matrix is 0 / 1 (an FPU operand), and the constant is applied in fp32 on the SFPU.
    stats_matrix_scale = 1.0 if plan["exact_spread"] else stats_scale
    shared_named = [
        ("cb_input_tiles", CB_INPUT_TILES),
        ("cb_centred_tiles", CB_CENTRED_TILES),
        ("cb_output_tiles", CB_OUTPUT_TILES),
        ("cb_pivot_src_tiles", CB_PIVOT_SRC_TILES),
        ("cb_affine_rows", CB_AFFINE_ROWS),
        ("cb_scaler", CB_SCALER),
        ("cb_group_spread", CB_GROUP_SPREAD),
        ("cb_handoff_out", CB_HANDOFF_OUT),
        ("cb_bcast_in", CB_BCAST_IN),
        ("cb_gather", CB_GATHER),
        ("cb_work_a", CB_WORK_A),
        ("cb_work_b", CB_WORK_B),
        ("cb_tail_mask", CB_TAIL_MASK),
        ("cb_input_sticks", CB_INPUT_STICKS),
        ("cb_normalized_tiles", CB_NORMALIZED_TILES),
        ("cb_output_sticks", CB_OUTPUT_STICKS),
        ("cb_input_shard", CB_INPUT_SHARD),
        ("cb_output_shard", CB_OUTPUT_SHARD),
        ("cb_row_pack", CB_ROW_PACK),
        ("cb_row_unpack", CB_ROW_UNPACK),
        ("cb_load_credit", CB_LOAD_CREDIT),
        ("cb_spread_out", CB_SPREAD_OUT),
        ("cb_spread_in", CB_SPREAD_IN),
        ("cb_packed_in", CB_PACKED_IN),
        ("cb_packed_out", CB_PACKED_OUT),
        ("cb_packed_landing", CB_PACKED_LANDING),
        ("cb_shift_rows", CB_SHIFT_ROWS),
        ("cb_pivot_rep", CB_PIVOT_REP),
        ("cb_pivot_full", CB_PIVOT_FULL),
        ("cb_pivot_src_exact", CB_PIVOT_SRC_EXACT),
        ("exact_pivot", int(plan["exact_pivot"])),
        ("pivot_regime_dynamic", int(plan["pivot_regime_dynamic"])),
        ("pivot_flag_bytes", PIVOT_FLAG_BYTES),
        ("pivot_tight_bits", plan["pivot_tight_bits"]),
        ("pivot_grid", int(plan["pivot_grid"])),
        ("pivot_grid_samples", plan["pivot_grid_samples"]),
        ("pivot_grid_tight_bits", plan["pivot_grid_tight_bits"]),
        ("pivot_grid_margin_bits", plan["pivot_grid_margin_bits"]),
        ("pivot_grid_tight_margin_bits", plan["pivot_grid_tight_margin_bits"]),
        ("compact_stats", int(plan["compact_stats"])),
        ("group_cols", plan["group_cols"]),
        ("gather_cols", gather_cols),
        ("affine_stage_tiles", affine_stage_tiles_of(wb, plan["compact_stats"])),
        ("spread_peers", plan["spread_peers"]),
        ("spread_in_tiles_per_run", spread_exchange_tiles_of(plan["spread_peers"])),
        ("sem_spread", SEM_SPREAD),
        ("solve_tiles", solve_tiles),
        ("solve_rows_per_tile", solve_rows_per_tile),
        ("row_select_tiles", row_select_tiles),
        ("block_width_tiles", wb),
        ("num_stats", NUM_STATS),
        ("handoff_tiles", handoff_tiles),
        ("gather_tiles", gather_tiles),
        ("spread_matrices", plan["spread_tiles"]),
        ("tensor_cols_tiles", plan["tensor_cols_tiles"]),
        ("pivot_rows_tiles", plan["pivot_rows_tiles"]),
        ("load_batch_tiles", plan["load_batch_tiles"]),
        ("stream_cols", plan["stream_cols"]),
        ("store_batch_tiles", plan["store_batch_tiles"]),
        ("output_window_tiles", plan["output_window_tiles"]),
        ("mcast_send_tiles", plan["mcast_send_tiles"]),
        ("cores_per_sample", plan["cores_per_sample"]),
        ("gather_rows", plan["gather_rows"]),
        ("row_slots", int(plan["row_slots"])),
        ("slots_nominal", plan["slots_nominal"]),
        ("two_pass", int(plan["two_pass"])),
        ("sub_block_tiles", plan["sub_block_tiles"]),
        ("solo_group", int(plan["solo_group"])),
        ("gather_tiles_per_col", kt),
        ("group_lanes", plan["group_lanes"]),
        ("group_tiles", plan["group_tiles"]),
        ("has_weight", int(weight is not None)),
        ("has_bias", int(bias is not None)),
        ("group_straddling", int(plan["group_straddling"])),
        ("group_period_tiles", plan["group_period_tiles"]),
        ("spread_channels", plan["spread_channels"]),
        ("channels_per_group", group_elems),
        ("tail_valid_rows", plan["tail_valid_rows"]),
        ("pivot_tail_rows", plan["pivot_tail_rows"]),
        ("in_elem_bytes", 4 if in_dtype == ttnn.float32 else 2),
        ("pivot_scale_bits", _float_bits(pivot_scale)),
        ("stats_scale_bits", _float_bits(stats_scale)),
        ("stat_elem_bytes", 4 if stat_dtype == ttnn.float32 else 2),
        ("affine_elem_bytes", 4 if affine_dtype == ttnn.float32 else 2),
        ("pivot_spread_bits", _stat_bits(pivot_scale, stat_dtype)),
        ("stats_spread_bits", _stat_bits(stats_matrix_scale, stat_dtype)),
        ("exact_stats", int(plan["exact_stats"])),
        ("exact_spread", int(plan["exact_spread"])),
        ("exact_normalize", int(plan["exact_normalize"])),
        ("cb_work_a_fp32", CB_WORK_A_FP32),
        ("cb_work_b_fp32", CB_WORK_B_FP32),
        ("cb_scale_shift_fp32", CB_SCALE_SHIFT_FP32),
        # aten_group_norm Refinement 2: weight / bias as (C,) TILE tensors; mean / rstd written by the roots.
        ("affine_tiled", int(plan["affine_tiled"])),
        ("write_stats", int(plan["write_stats"])),
        ("cb_stats_rows", CB_STATS_ROWS),
        ("cb_stats_stage", CB_STATS_STAGE),
        ("cb_pivot_stats_fp32", CB_PIVOT_STATS_FP32),
        ("stats_on_work_b", int(plan["stats_ring"] == "work_b")),
        ("stats_windows", plan["stats_windows"]),
        ("stats_landing_blocks", plan["stats_landing_blocks"]),
        ("stats_row_bytes", plan["stats_row_bytes"]),
        ("num_samples", plan["num_samples"]),
        ("num_groups", plan["num_groups"]),
        ("sem_stats", SEM_STATS),
        ("epsilon_bits", _float_bits(epsilon)),
        ("rsqrt_approx", int(cfg["math_approx_mode"])),
        ("centre_in_dest", int(centre_in_dest)),
        ("sem_gather", SEM_GATHER),
        ("shard_resident", int(shard_resident)),
        ("input_row_major", int(input_row_major)),
        ("output_row_major", int(output_row_major)),
        ("sticks_padded", int(plan["sticks_padded"])),
        ("shard_stick_bytes", plan["shard_stick_bytes"]),
        ("shard_blocks", plan["shard_blocks"]),
        ("stage_rows_tiles", plan["stage_rows_tiles"]),
    ]

    # A resident shard is consumed and produced in place: its kernels get no accessor for it (an empty slot).
    reader_ct = []
    for tensor in (None if shard_resident else input_tensor, weight, bias, mean_tensor, rstd_tensor):
        accessor = ttnn.TensorAccessorArgs(tensor) if tensor is not None else ttnn.TensorAccessorArgs()
        reader_ct.extend(accessor.get_compile_time_args())
    writer_accessor = ttnn.TensorAccessorArgs() if shard_resident else ttnn.TensorAccessorArgs(output_tensor)
    writer_ct = list(writer_accessor.get_compile_time_args())

    # cb_input_tiles of a float32 input is unpacked straight to DEST (its one consumer is the centring CopyTile).
    unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * NUM_CB_SLOTS
    if centre_in_dest:
        unpack_to_dest_mode[CB_INPUT_TILES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        # A float32 ROW_MAJOR input is tilized without loss (Fp32Mode::Lossless needs this on its source).
        unpack_to_dest_mode[CB_INPUT_STICKS] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if plan["exact_pivot"]:
        # The exact pivot never passes the FPU's operand registers: its source rows, the per-group values and the
        # pivot tiles are read by a CopyTile into DEST, through ids of their own (the plain pivot of the same
        # program reads the same pages through the FPU).
        for cb in (CB_PIVOT_SRC_EXACT, CB_PIVOT_REP, CB_PIVOT_FULL):
            unpack_to_dest_mode[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if plan["exact_stats"]:
        # Float32 statistics reach DEST only through these ids (CopyTile, the SFPU reduces, the row broadcasts of
        # normalize); cb_gather's one consumer is the SFPU reduce over the cores.
        for cb in (CB_GATHER, CB_WORK_A_FP32, CB_WORK_B_FP32):
            unpack_to_dest_mode[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if plan["exact_normalize"]:
        unpack_to_dest_mode[CB_SCALE_SHIFT_FP32] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if plan["write_stats"]:
        # mean = pivot + e: the pivot rows reach DEST without the FPU's operand register (a float32 pivot has 24 bits).
        unpack_to_dest_mode[CB_PIVOT_STATS_FP32] = ttnn.UnpackToDestMode.UnpackToDestFp32
    compute_config = ttnn.ComputeConfigDescriptor(
        math_fidelity=cfg["math_fidelity"],
        math_approx_mode=cfg["math_approx_mode"],
        fp32_dest_acc_en=cfg["fp32_dest_acc_en"],
        dst_full_sync_en=cfg["dst_full_sync_en"],
    )
    compute_config.unpack_to_dest_mode = unpack_to_dest_mode

    # ---------------- kernels: root and worker variants on disjoint core ranges ----------------
    kernels = []
    writer_kernels = []
    reader_indices, writer_indices = [], []
    for is_root in (1, 0):
        members = [c for c in plan["cores"] if (c["index_in_group"] == 0) == bool(is_root)]
        if not members:
            continue
        core_ranges = _core_range_set([c["core"] for c in members])
        named = shared_named + [("is_root", is_root)]

        reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c in members:
            x, y = c["core"]
            root = device.worker_core_from_logical_core(ttnn.CoreCoord(*c["root"]))
            reader_args = [
                c["num_blocks"],
                c["first_tile_row"],
                c["block_rows_tiles"],
                c["block_col_start"],
                c["masks_tail"],
                c["affine_stick_start"],
                c["stagger_col"],
                c["load_ahead_chunks"],
                c["num_slots"],
                c["last_slot_rows"],
            ]
            if is_root and plan["write_stats"]:
                # mean / rstd (_stats_roles): the first sample, the groups this root owns, its row in the landing of
                # the window it contributes to and that window's owner, and the contributors to its own last window.
                owner = device.worker_core_from_logical_core(ttnn.CoreCoord(*c["stats_owner"]))
                reader_args += [
                    c["stats_sample"],
                    c["stats_g_lo"],
                    c["stats_g_hi"],
                    c["stats_rank"],
                    owner.x,
                    owner.y,
                    c["stats_contributors"],
                ]
            reader_rt[x][y] = reader_args
            compute_rt[x][y] = [
                c["num_blocks"],
                c["block_rows_tiles"],
                c["masks_tail"],
                c["stagger_col"],
                c["moment_chunk_cols"],
                c["load_ahead_chunks"],
                c["num_slots"],
                c["last_slot_rows"],
            ]
            writer_args = [
                c["num_blocks"],
                c["first_tile_row"],
                c["block_rows_tiles"],
                c["block_col_start"],
                c["index_in_group"],
                root.x,
                root.y,
                c["stagger_col"],
                c["moment_chunk_cols"],
                c["num_slots"],
                c["last_slot_rows"],
            ]
            if is_root and plan["spread_peers"]:
                # Spread exchange: this root's row in a run's tile, then the roots of its group period in row order.
                writer_args.append(c["spread_peer_index"])
                for peer in c["spread_peer_roots"]:
                    noc_core = device.worker_core_from_logical_core(ttnn.CoreCoord(*peer))
                    writer_args += [noc_core.x, noc_core.y]
            writer_rt[x][y] = writer_args

        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_group_norm_reader.cpp"),
            core_ranges=core_ranges,
            compile_time_args=reader_ct,
            named_compile_time_args=named,
            runtime_args=reader_rt,
            common_runtime_args=[0] * len(READER_COMMON),
            config=ttnn.ReaderConfigDescriptor(),
        )
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_group_norm_writer.cpp"),
            core_ranges=core_ranges,
            compile_time_args=writer_ct,
            named_compile_time_args=named,
            runtime_args=writer_rt,
            common_runtime_args=[0] * len(WRITER_COMMON),
            config=ttnn.WriterConfigDescriptor(),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "aten_group_norm_compute.cpp"),
            core_ranges=core_ranges,
            compile_time_args=[],
            named_compile_time_args=named,
            runtime_args=compute_rt,
            config=compute_config,
        )
        reader_indices.append(len(kernels))
        kernels.append(reader)
        writer_indices.append(len(kernels))
        kernels.append(writer)
        writer_kernels.append(writer)
        kernels.append(compute)

    descriptor = ttnn.ProgramDescriptor(
        kernels=[],
        semaphores=[
            ttnn.SemaphoreDescriptor(id=SEM_GATHER, core_ranges=participating, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_SPREAD, core_ranges=participating, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_STATS, core_ranges=participating, initial_value=0),
        ],
        cbs=cbs,
    )

    # One multicast channel: consecutive groups of cores_per_sample cores in the order that makes them the
    # plan's combine groups (row-major runs for the row split; the shard grid's own direction for shards, a
    # grid column per channel chunk for ROW_MAJOR block shards). The root of each group is its fixed sender,
    # wherever the plan placed it in the run. The writer kernels carry it (the multicast NoC is the writer's).
    mcast_order, mcast_sender_index = _mcast_order(plan["groups"], plan["cores_per_sample"])
    mcast = ttnn.Mcast(
        device,
        ttnn.McastConfig(noc=ttnn.NOC.NOC_1),
        participating,
        plan["cores_per_sample"],
        ttnn.McastFixedSenderConfig(sender_index=mcast_sender_index),
        mcast_order,
    )
    mcast.attach(descriptor, MCAST_PREFIX, writer_kernels, SEM_MCAST_BASE)
    descriptor.kernels = kernels

    return {
        "descriptor": descriptor,
        "reader_indices": reader_indices,
        "writer_indices": writer_indices,
        "cb_inventory": plan["cb_inventory"],
        "participating": participating,
        "shard_resident": shard_resident,
        "l1_bytes_per_core": plan["l1_bytes_per_core"],
    }


def patch_buffer_addresses(cached, input_tensor, output_tensor, weight, bias, stats_outputs=None):
    """Write this call's buffer addresses into the cached description (BB-07)."""
    mean_tensor, rstd_tensor = stats_outputs if stats_outputs is not None else (None, None)
    descriptor = cached["descriptor"]
    shard_resident = cached["shard_resident"]
    if shard_resident:
        # The shard-backed CBs point at this call's input and output buffers.
        descriptor.cbs = _build_cbs(cached["cb_inventory"], cached["participating"], input_tensor, output_tensor)
    reader_common = [
        0 if shard_resident else input_tensor.buffer_address(),
        weight.buffer_address() if weight is not None else 0,
        bias.buffer_address() if bias is not None else 0,
        mean_tensor.buffer_address() if mean_tensor is not None else 0,
        rstd_tensor.buffer_address() if rstd_tensor is not None else 0,
    ]
    writer_common = [0 if shard_resident else output_tensor.buffer_address()]
    for index in cached["reader_indices"]:
        descriptor.kernels[index].common_runtime_args = reader_common
    for index in cached["writer_indices"]:
        descriptor.kernels[index].common_runtime_args = writer_common
    return descriptor
