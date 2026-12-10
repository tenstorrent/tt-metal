# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts for matmul: the blocking of a call, the regime it runs in, and its program.

The output is cut into **units**: `sub_block_m x sub_block_n` output tiles of one image with the whole of K.
A unit is held in one NEO's DEST while K streams through in `k_block_tiles` chunks, then packed once.

Co-tuning: the unit shape and the thread plan are chosen together by `choose_blocking`, which minimises the
data-movement cost of a call (`movement_cost`): the op is bound by data movement, at LoFi as at HiFi4, by the
larger of the tiles the whole call moves through DRAM and the tiles its busiest reader hart streams. Clusters are
engaged before NEOs (a tie goes to the smaller C), and units coarsen toward the DEST cap while every hart they would
leave idle costs less than the re-reads they save.

Regimes (`SPLIT_NAMES`: the ways the op can split a call; `blocking` picks one and returns its name as "split"):
  per_neo            output units over clusters x NEOs, each NEO reading its own a and b strips (whole rounds of C
                     units, the last round padded).
  shared             a round's C units cover a rectangle of units, whose union a and b strips its readers fetch once
                     into rings every NEO of the cluster reads.
  mcast              each cluster owns a block of the output, walked in the shared regime's rounds; a strip shared
                     by a group of clusters is read by one of them a chunk and multicast to the rest.
  per_neo+k_split    the per-NEO regime's rounds with K cut over S clusters a round; the S - 1 senders' partial
                     units are gathered into the owner's L1 and added there.
  shared+k_split     the shared regime's rounds with K cut the same way.
  resident           one NEO a cluster, cluster i owning the units of shard i: a sharded operand or result is its
                     ring in place, never read or stored.
  lean               the latency regime: the multicast regime's two strip readers with no strip shared, one NEO a
                     cluster, a unit's whole K in one chunk, a result whose shards are the clusters' blocks filled
                     in place.
  mcast+stationary   the multicast regime's blocks, rounds and streamed strip, with one operand's block strip (a's
                     (Mt / GM) x Kt, or b's Kt x (Nt / GN)) read and multicast across its group once, as K-chunks
                     laid back to back in a ring that holds them all, and indexed by the NEOs on every round of the
                     block.

Dealing (thread plan (R, C, W), STRIDED rings):
  units -> clusters  whole rounds of C units per cluster (`split_rounds`), so only the op's last round can be
                     short; a NEO without a unit in that round recomputes the round's first unit (padding).
  units -> NEOs      unit `first_unit + round*C + t` of a cluster belongs to NEO t.
  readers            hart p feeds NEOs p, p+R, ... one ring entry each in strict rotation.
  writers            hart w drains NEOs w, w+W, ... one ring entry each in strict rotation.

Single source of truth: every knob below is a named constant or a derived function, and the kernels receive the
derived values as compile-time / runtime arguments; no kernel holds a literal for any of them.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from .matmul_mcast import attach_absent_mcast, attach_mcast

KERNEL_DIR = Path(__file__).parent / "kernels"
E = ttnn.experimental


def dfb_spec_from_sharded_tensor(unique_id, tensor, *, borrowed_from=None, page_as_tile=False, num_entries=0):
    """A DataflowBufferSpec over the resident shard of a sharded L1 tensor (zero copy where `borrowed_from` names the
    tensor's parameter). One entry a page of the shard: a tile for a TILE tensor, a stick for a row-major one, or,
    with `page_as_tile`, the row-major shard read as tiles (one partial-tile entry where it holds no whole number of
    tiles). `num_entries` 0: every page of the shard."""
    if not tensor.is_sharded():
        raise ValueError(f"DFB {unique_id!r}: the tensor must be sharded")
    if borrowed_from is not None and tensor.memory_config().buffer_type != ttnn.BufferType.L1:
        raise ValueError(f"DFB {unique_id!r} borrows from {borrowed_from!r}, which is not in L1")
    tile = tensor.tile
    tile_h, tile_w = tile.tile_shape
    shard_h, shard_w = tensor.memory_config().shard_spec.shape
    page_bytes = tensor.buffer_aligned_page_size()
    if tensor.layout == ttnn.TILE_LAYOUT:
        pages = (shard_h // tile_h) * (shard_w // tile_w)
    else:
        pages = shard_h  # a stick of the shard's width a page
    shard_bytes = pages * page_bytes
    tile_format = None
    if tensor.layout == ttnn.TILE_LAYOUT or not page_as_tile:
        entry_size, entries = page_bytes, pages
        if tensor.layout == ttnn.TILE_LAYOUT:
            tile_format = tile
    else:
        tile_bytes = tile.get_tile_size(tensor.dtype)
        if shard_bytes % tile_bytes == 0:
            entry_size, entries = tile_bytes, shard_bytes // tile_bytes
        else:
            entry_size, entries = shard_bytes, 1
        tile_format = tile
    entries = num_entries or entries
    if entries <= 0:
        raise ValueError(f"DFB {unique_id!r}: the shard ({shard_bytes} B) is smaller than one entry ({entry_size} B)")
    if borrowed_from is not None and entry_size * entries > shard_bytes:
        raise ValueError(f"DFB {unique_id!r} ({entry_size} B x {entries}) does not fit the shard of {borrowed_from!r}")
    return E.DataflowBufferSpec(
        unique_id=unique_id,
        entry_size=entry_size,
        num_entries=entries,
        data_format_metadata=tensor.dtype,
        tile_format_metadata=tile_format,
        borrowed_from=borrowed_from,
    )


# --- the cluster of the target (Quasar); Python has no query for these ---
FREE_DM_HARTS = 6  # of 8 DM cores: DM0 serves the ring interrupts, DM1 the remapper
NEOS = 4  # compute engines (one compute thread each) per cluster
RING_CAP_BYTES = 1_048_560  # one DataflowBuffer, compute side (1 MiB - 16 B)
MAX_TXN_BATCH = 255  # entries of one implicit-sync txn-id batch, over all producers of a side (a uint8 descriptor)

# --- the blocking model's knobs ---
THREAD_PLAN = (4, 4, 2)  # (R readers, C NEOs, W writers): the widest plan the chooser may engage per cluster
# Reader harts it takes to saturate one DRAM channel: a hart streams a tile in about this many times the time the
# part's DRAM delivers one.
HARTS_PER_DRAM_CHANNEL = 8
# The weights of `movement_cost` below are in its unit, one tile through DRAM. They rank the candidates of a call
# against each other; they are not times.
PRODUCT_TILES = 2  # a matmul_tiles on one NEO (two tile unpacks; the same at LoFi as at HiFi4)
SHARED_RING_TILES = 28  # a shared-regime call's fixed cost of its two ALL rings (the remapper's 1:m pairs)
READER_HART_TILES = 32  # each reader hart of the shared regime beyond the first (its launch, rings and exit)
# The multicast regime:
# - one multicast K-chunk's handshake (the members' "slot free" acks, the multicast, the flag) is serial with the
#   strip's stream and waits for every NEO of each member to free the slot;
MCAST_CHUNK_TILES = 20  # per chunk ...
MCAST_CHUNK_NEO_TILES = 20  # ... and per NEO beyond the first
# - half of a NEO's products show beside the streams (`movement_cost`);
# - the regime's fixed cost against the per-NEO and shared regimes' (its two explicit-sync strip readers, the
#   channels), set so that the small products those regimes run faster stay with them.
MCAST_FIXED_TILES = 200
# The lean regime (the latency regime): the multicast regime's readers with no strip shared. A product whose every
# cluster reads a handful of tiles is bound by the serial start of its reader harts, not by its streams: a freshly
# launched hart pays for each instruction it runs once (a tile read costs several times more to issue the first time
# than the second), and the per-NEO and shared regimes' reader (`matmul_reader.cpp`) carries every operand path. The
# multicast regime's strip readers (`matmul_reader_mcast.cpp`) are one lean kernel per operand, each on its own hart,
# so a's and b's reads are issued side by side. Without a shared strip there is no multicast channel
# (`attach_absent_mcast`), so none of MCAST_FIXED_TILES is paid (LEAN_FIXED_TILES instead), and one NEO (C = 1)
# takes the cluster's unit, as in the per-NEO regime. Each K-chunk ends in an explicit-sync barrier (a DRAM round
# trip), so a lean unit takes its whole K in one chunk.
# The regime holds while each strip reader streams at most LEAN_MAX_STRIP_TILES tiles: beyond it the per-NEO regime's
# implicit-sync stream is faster, and at C = 2 or 4 (strips shared by the round's NEOs through ALL rings) more so. And
# the lean pick still answers to the call's streams: it wins where its `movement_cost` is within LEAN_START_TILES of
# the other regimes' pick, the start of their reader that it saves.
# Only under a 16-bit DEST with a result the packer writes in its own format (`lean_applies`): under a 32-bit DEST the
# same lean picks are slower, and a float32 result the writer widens from a 16-bit DEST costs per tile on the writer
# hart, which the lean picks' fewer clusters concentrate.
# A lean pick whose clusters' blocks are the result's own shards fills them in place (as the resident regime does: the
# out ring is the shard, the writer retires it and stores nothing).
LEAN_MAX_STRIP_TILES = 4
LEAN_RESIDENT_OUT = True
LEAN_FIXED_TILES = 0
LEAN_START_TILES = 64
LEAN_PLAN = (2, 1, 1)  # the multicast regime's two strip readers, one NEO, one writer (`mcast_plan_ladder`'s C = 1)
# The K split across clusters: the gather's fixed cost (the owner's wait for its last sender, the explicit-sync
# partial rings, the activation's and the pack's tail after it) ...
SPLIT_FIXED_TILES = 120
# ... and each partial tile gathered into an owner cluster, (S - 1) * C * unit tiles: they arrive in one L1 behind each
# sender hart's barrier, and the owner's NEOs add them before anything is stored (the add itself does not show).
SPLIT_GATHER_TILES = 6
# Which split, once a K split is the pick. The constants above decide a K split against the other regimes; among the
# K-split candidates the chooser then re-ranks with three weights fitted to long-K products of few units: a gathered
# tile costs less than the deciding weight (the senders' writes land in parallel) ...
SPLIT_RERANK_GATHER_TILES = 3
# ... a cluster's reader stream and the call's DRAM traffic overlap imperfectly, so the smaller of the two adds this
# share of itself to the larger ...
SPLIT_RERANK_CONTENTION = 0.75
# ... and each reader hart of the shared regime beyond the first costs this much, not READER_HART_TILES (the slice's
# few chunks give an extra hart little to overlap).
SPLIT_RERANK_READER_HART_TILES = 48
# The gather's fixed cost a K split is decided with where a partial tile is in the operands' own format
# (`split_partials_native`: bfloat16 operands under a 16-bit DEST, float32 operands under a 32-bit one), in place of
# SPLIT_FIXED_TILES: the gather is cheaper there. Where a partial tile is not the operands' (bfloat16 operands under a
# 32-bit DEST, whose float32 partials are twice an operand tile; float32 operands under a 16-bit DEST; block-format
# pages) SPLIT_FIXED_TILES stands.
SPLIT_NATIVE_FIXED_TILES = 60
# A stationary strip in the multicast regime (split "mcast+stationary"): which operand's block strip may stay in L1
# for the block's rounds, read and multicast once ("a": a's (Mt / GM) x Kt tiles; "b": b's Kt x (Nt / GN)). A
# candidate only where the strip would otherwise be re-read (a: more than one round along N, block_n_groups > 1; b:
# block_m_groups > 1), where the whole strip fits one ring (RING_CAP_BYTES) and, with the other operand's streamed
# ring and the out ring, the L1 budget, and on the unstaged path. () turns it off.
STATIONARY = ("a", "b")
# The compute kernel waits for a stationary strip's chunks cumulatively (its first round:
# `wait_front((k + 1) * chunk)`), and TT_OP_WAIT_TILES carries the count in a 10-bit field
# (tt_llk_quasar/common/inc/ckernel_ops.h): at most this many tiles a strip.
STATIONARY_MAX_TILES = 1023
# A stationary a strip may span this many rings, split at a K-chunk (`stationary_split`), where one ring cannot hold
# it (RING_CAP_BYTES), each part fits one ring and STATIONARY_MAX_TILES, and its chain runs two flights (a shared
# strip of >= TWO_FLIGHT_MIN_CHUNKS chunks: the strip reader's two-ring path is its two-flight loop). The compute
# kernel re-aims the matmul unpack at the other ring at every switch (its descriptor holds a ring's base). Llama's
# prefill product (1024 x 2048 x 8192) needs it: on the transposed 4 x 8 layout a's 8 x 64 strip is 1 MiB, 16 B over
# one ring.
STATIONARY_RINGS = 2
IN_BUFFER_DEPTH = 2  # K-chunks per NEO in each input ring: chunk k+1 lands while chunk k is multiplied
# K-chunks a streamed strip's ring holds on a multicast-regime call that shares a strip, set after the choice (which
# weighs IN_BUFFER_DEPTH) wherever that many fit one ring and, with the other rings, the L1 budget. A shared strip's
# chain launches chunk c + 1 (its acks, or its injector's DRAM reads) while chunk c is in flight, so it needs a slot
# beside the one the NEOs are on and the one c lands in: two flights on a ring of 2 are slower than one. (A ring of
# four 256 KB chunks would be 16 B over RING_CAP_BYTES.)
STREAM_DEPTH = 3
# The fewest chunks a cluster's shared strip walks for it to get a second multicast channel (two chunks in flight).
# With two, chunk 1 is not read ahead (every group reads its chunk 0 at once), so a second flight has nothing to
# overlap and only costs.
TWO_FLIGHT_MIN_CHUNKS = 3
# A multicast-regime call with a stationary a and a streamed, shared b walks each block's last round as two rounds of
# half-width units (`tail_split_applies`, define TAIL_SPLIT), so half of that round's products, multicast and stores
# follow the call's last DRAM read. Not where b's group (GM) exceeds this: there b's chain binds, and the split's
# num_k_blocks more chunks cost more than the tail saves.
TAIL_SPLIT_MAX_GROUP = 4
# The fewest K-chunks a unit's slice is cut into on the tilized row path (STAGE_TILIZE), where every chunk after the
# first spills the unit's sum (pack + reload: the tilize needs DEST). 1: the whole slice in one chunk where it fits,
# the next chunk's rows still landing in the ring's second slot (IN_BUFFER_DEPTH) while the unit is multiplied.
TILIZE_MIN_CHUNKS = 1
OUT_BUFFER_DEPTH = 2  # units per NEO in the output ring: unit u+1 packed while unit u is drained
# A unit's products as one matmul_block_k per K-chunk instead of one matmul_tiles per output tile and K tile, where it
# applies (`block_matmul_applies`) and wins (`block_matmul_wins`). A block unpacks the reused operand's tile once per
# reuse row: sm * sn - min(sm, sn) fewer tile unpacks per K tile than matmul_tiles, over the unit's K slice. It wins
# where it saves enough unpacks to cover the block call's own cost, and only on bfloat16 operands: float32 operands
# are slower through it at any unit.
BLOCK_MATMUL = True  # the policy: False keeps matmul_tiles everywhere
BLOCK_MATMUL_MIN_SAVED_UNPACKS = 16  # tile unpacks a block must save over a unit's K slice
BLOCK_MATMUL_DTYPES = (ttnn.bfloat16,)  # operand formats whose block unpack wins
# The resident regime (shards consumed in place): a tile a reader hart reads from another core's L1 shard costs about
# this many DRAM tiles of its stream (the shard cores serve every cluster that reads them). It weighs only the
# resident regime's comparison against the pick without it; the other regimes still weigh every tile 1 among
# themselves, so no pick of theirs moves.
SHARD_READ_TILES = 3
# A float32 operand rounded to nearest bfloat16 by its reader hart under a 16-bit DEST (`rounds_to_nearest`): what one
# rounded tile costs in a reader hart's stream, in the same DRAM-tile units. The rounding is bound by the hart's
# instruction count and costs far more than streaming the tile; any weight that dwarfs the stream ranks the per-NEO
# regime's units by rounded tiles per hart, which is the order wanted.
ROUND_READ_TILES = 18
# The activations under which the readers round float32 operands under a 16-bit DEST (otherwise the unpacker's
# truncation stands): those that grow exponentially, whose error gain |x f'(x) / f(x)| grows with |x| at the large
# outputs that set the result's spread. The truncation's small magnitude bias stays well inside the accuracy of every
# other activation (gain <= 2), while sinh at |x| ~ 24 amplifies it into a visible error. Rounding is costly (above),
# so it is paid only where it is needed.
ROUNDED_ACTIVATIONS = ("exp", "sinh", "cosh")
# The cost model's DRAM term counts bytes, in tiles of this size (a bfloat16 tile, which HARTS_PER_DRAM_CHANNEL is
# set for), while a reader hart's stream stays counted in tiles (a hart's cost per tile is its transaction's,
# whatever the page). A block-format tile crosses DRAM in its own page: an mxfp8 one in 1,056 B and an mxfp4 one in
# 544 B, about a half and a quarter of the term, which makes finer units and more clusters pay. A page is weighed at
# most 1, so the float32 picks (a 4 KiB page) are those of the regime constants, which are in bfloat16 tiles. False
# counts every tile as one.
DRAM_BYTES_WEIGHTED = True
DRAM_TILE_BYTES = 2048


def operand_page_bytes(t):
    """Bytes of one tile of a tensor as a ring holds it: its page in tile layout, a tile of its dtype when it is
    row-major (the reader gathers a row-major operand's tiles from its rows)."""
    return t.buffer_page_size() if t.layout == ttnn.TILE_LAYOUT else ttnn.tile_size(t.dtype)


def row_major_gather(t):
    """What the reader needs to gather a row-major operand's stored tile: its logical rows per
    stored matrix and columns, the tile rows and columns of one stored matrix (the tile grid its page ids are
    counted in, as for a tile-layout tensor) and its element bytes. Each stored row is one page (interleaved or
    height-sharded: `EXCLUSIONS` keeps a row whole). All zero for a tile-layout operand."""
    if t.layout == ttnn.TILE_LAYOUT:
        return {"rm": 0, "rows": 0, "cols": 0, "ht": 0, "wt": 0, "elem_bytes": 0}
    shape = [int(d) for d in t.shape]
    rows, cols = (shape[-2] if len(shape) >= 2 else 1), shape[-1]
    return {
        "rm": 1,
        "rows": rows,
        "cols": cols,
        "ht": _tiles(rows),
        "wt": _tiles(cols),
        "elem_bytes": ttnn.tile_size(t.dtype) // (32 * 32),
    }


def dram_weights(tensors):
    """What one tile of each tensor (a, b, out) weighs in the cost model's DRAM term: 0 for one that is not in DRAM,
    else its page over DRAM_TILE_BYTES, at most 1 (`DRAM_BYTES_WEIGHTED`), else 1."""
    return tuple(
        (min(1.0, operand_page_bytes(t) / DRAM_TILE_BYTES) if DRAM_BYTES_WEIGHTED else 1)
        * (t.memory_config().buffer_type == ttnn.BufferType.DRAM)
        for t in tensors
    )


L1_RESERVE_BYTES = 0  # L1 held back from the budget a predicate may spend
BLOCK_BATCH = 1  # images per unit: DEST holds one sub-block, so images enter as more units. The unit map of
# the reader / writer (image = unit / (m_blocks * n_blocks)) assumes 1; `blocking` refuses anything else.


def validate_thread_plan(threads, shared=False):
    """A plan's legality. The output ring is STRIDED, so W | C always; the input rings are STRIDED in the per-NEO
    regime (R | C) and STRIDED -> ALL in the shared regime (`shared`), where every NEO sees every entry and any
    R <= 6 - W may feed them."""
    r, c, w = threads
    if not (1 <= c <= NEOS and r >= 1 and w >= 1 and r + w <= FREE_DM_HARTS and (shared or c % r == 0) and c % w == 0):
        raise ValueError(
            f"thread plan (R, C, W) = {threads}: need C <= {NEOS}, R + W <= {FREE_DM_HARTS}, W | C"
            + ("" if shared else ", R | C")
        )


def dest_tiles(fp32_dest_acc_en):
    """Half-sync DEST capacity in tiles: 8 with a 16-bit DEST, 4 with a 32-bit one."""
    return 4 if fp32_dest_acc_en else 8


def _divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def plan_ladder(widest=THREAD_PLAN):
    """The per-NEO regime's plans the chooser may engage: C = 1, 2, 4, ... up to the widest plan's C, each with as
    many readers and writers as the widest plan allows (R and W divide C). (1, 1, 1), (2, 2, 2), (4, 4, 2) for
    THREAD_PLAN."""
    R, C, W = widest
    return [(min(R, c), c, min(W, c)) for c in _divisors(C)]


def shared_plan_ladder(widest=THREAD_PLAN):
    """The shared regime's plans: every C of `plan_ladder` with R = 1, 2, 4, ... up to the widest plan's readers (an
    ALL ring takes any number of producers, each reading whole union K-chunks in rotation) and W | C writers."""
    R, C, W = widest
    return [(r, c, min(W, c)) for c in _divisors(C) for r in _divisors(R)]


def round_shapes(C):
    """The rectangles (rm, rn) of rm x rn units a round of C units covers in the shared regime: (1, 4), (2, 2),
    (4, 1) for C = 4."""
    return [(rm, C // rm) for rm in _divisors(C)]


def mcast_plan_ladder(widest=THREAD_PLAN):
    """The multicast regime's plans: two strip readers (one kernel of one thread per operand: a multicast channel
    serves one thread), every C of `plan_ladder`, W | C writers within the free DM harts."""
    _, C, W = widest
    return [(2, c, min(W, c, FREE_DM_HARTS - 2)) for c in _divisors(C)]


def cluster_grids(num_clusters, grid_x):
    """The cluster layouts (GM, GN, share_a, share_b) the multicast regime may deal blocks over: the first GM * GN
    clusters row-wise, cluster i owning the block (i % GM, i // GM). The clusters that share a's rows (one M block)
    and those that share b's columns (one N block) must each be a rectangle of the grid, which a multicast reaches: GM
    = grid_x (columns share a, rows share b), GN = 1 (b shared by all) or GM = 1 (a shared by all), on a rectangle of
    clusters. Each operand's strips are multicast across their group (share_*) or read by every member itself: a strip
    of a few tiles costs less to re-read than one multicast handshake."""
    rect_counts = [n for n in range(1, num_clusters + 1) if n <= grid_x or n % grid_x == 0]
    grids = {(grid_x, g) for g in range(1, num_clusters // grid_x + 1)} if grid_x <= num_clusters else set()
    grids |= {(n, 1) for n in rect_counts} | {(1, n) for n in rect_counts}
    grids = sorted(
        (GM, GN, sa, sb) for GM, GN in grids for sa in {False, GN > 1} for sb in {False, GM > 1} if GM * GN > 1
    )
    # The transposed layouts (`transposed_layout`), after the others so that a tie keeps them: GM = g grid rows of M
    # blocks, GN = grid_x columns of N blocks (cluster (x, y) owns block (y, x), `split_blocks`); a's rows are shared
    # by a grid row, b's columns by a grid column. A squarer block where Mt is short: on the 8 x 4 grid Llama's
    # prefill product (Mt = 32) gets 8 x 32-tile blocks on 4 x 8 instead of 4 x 64 on 8 x 4, so each cluster receives
    # 5 MB by multicast instead of 8.5 MB, b's from a group of 4 instead of 8.
    grids += [
        (g, grid_x, sa, sb)
        for g in range(2, num_clusters // grid_x + 1)
        if g != grid_x
        for sa in (False, True)
        for sb in (False, True)
    ]
    return grids


def transposed_layout(GM, GN, grid_x):
    """Whether a layout of `cluster_grids` is a transposed one: its N blocks along a whole grid row (GN = grid_x)
    and 1 < GM != grid_x rows of M blocks. No other layout of `cluster_grids` has that form."""
    return GN == grid_x and 1 < GM != grid_x


def stationary_split(strip_tiles, page_bytes, num_k_blocks):
    """The rings of a stationary strip of `strip_tiles` tiles in `num_k_blocks` K-chunks: 0 where one ring holds it
    (RING_CAP_BYTES, and STATIONARY_MAX_TILES for the compute's cumulative wait), else the K-chunks of its first ring
    where STATIONARY_RINGS = 2 rings split at the middle K-chunk each hold their part, else None."""
    if strip_tiles <= STATIONARY_MAX_TILES and strip_tiles * page_bytes <= RING_CAP_BYTES:
        return 0
    if STATIONARY_RINGS < 2 or num_k_blocks < 2:
        return None
    lo, chunk = num_k_blocks // 2, strip_tiles // num_k_blocks
    parts = (lo * chunk, (num_k_blocks - lo) * chunk)
    return lo if all(p <= STATIONARY_MAX_TILES and p * page_bytes <= RING_CAP_BYTES for p in parts) else None


def layout_of(mcast):
    """A pinned `mcast` knob as a layout: (GM, GN) shares every strip a group has, (GM, GN, share_a, share_b) says."""
    GM, GN = mcast[:2]
    return tuple(mcast) if len(mcast) == 4 else (GM, GN, GN > 1, GM > 1)


def implicit_sync_fits(num_entries, producers, counters_per_producer):
    """Whether tt-metal's implicit-sync descriptor accepts a ring side (dataflow_buffer.cpp,
    `dfb_txn_descriptor_violation` / `compute_optimal_txn_id_count`): some count n of txn ids, the smallest of
    2..4 or else 1, divides the ring into equal batches over the producers and their counters, and a batch, counted
    over ALL the side's producers, fits the descriptor's uint8 (`num_entries / n <= 255`)."""
    for n in (2, 3, 4, 1):
        if num_entries % (n * producers * counters_per_producer) == 0 and num_entries // n <= MAX_TXN_BATCH:
            return True
    return False


def lean_layouts(Mt, Nt, Kt, batch, num_clusters, blocks, grids):
    """The lean regime's candidates: ((sm, sn), LEAN_PLAN, (1, 1), (layout, Kt, None), 1) for every unit of `blocks`
    and unshared layout of `grids` (no strip multicast) that deals each cluster whole units and leaves each of its
    two strip readers at most LEAN_MAX_STRIP_TILES tiles over the cluster's units (a's sm x Kt, b's Kt x sn a unit,
    one K-chunk each)."""
    if batch != 1:
        return []
    lean = []
    for sm, sn in blocks:
        for layout in grids:
            GM, GN, share_a, share_b = layout
            if share_a or share_b or GM * GN > num_clusters or Mt % (GM * sm) or Nt % (GN * sn):
                continue
            units = (Mt // (GM * sm)) * (Nt // (GN * sn))  # a cluster's
            if units * Kt * max(sm, sn) <= LEAN_MAX_STRIP_TILES:
                lean.append(((sm, sn), LEAN_PLAN, (1, 1), (layout, Kt, None), 1))  # no stationary strip
    return lean


def lean_applies(out, fp32_dest_acc_en):
    """Whether a call may take the lean regime: a 16-bit DEST and a result not widened by the writer."""
    return not fp32_dest_acc_en and not widens(out, fp32_dest_acc_en)


def is_lean(choice, Mt, Nt, Kt, batch):
    """Whether a choice of `choose_blocking` is one of the lean regime's (`lean_layouts`)."""
    (sm, sn), plan, rect, r3, _ = choice
    if r3 is None or plan != LEAN_PLAN or rect != (1, 1) or r3[1] != Kt or batch != 1 or r3[2]:
        return False
    GM, GN, share_a, share_b = r3[0]
    return (
        not share_a
        and not share_b
        and Mt % (GM * sm) == 0
        and Nt % (GN * sn) == 0
        and (Mt // (GM * sm)) * (Nt // (GN * sn)) * Kt * max(sm, sn) <= LEAN_MAX_STRIP_TILES
    )


# The splits the op can run, by regime name (the module's docstring says what each is).
SPLIT_NAMES = (
    "per_neo",
    "shared",
    "mcast",
    "per_neo+k_split",
    "shared+k_split",
    "resident",
    "lean",
    "mcast+stationary",
)


def split_name(choice, Mt, Nt, Kt, batch, lean_ok):
    """The split a choice of `choose_blocking` is, by regime name: the multicast regime's blocks are "lean" where
    the call may take it (`lean_applies`) and the choice is lean (`is_lean`), "mcast+stationary" with a stationary
    block strip, else "mcast"; a K split S > 1 is layered on "per_neo" (per-NEO strips) or "shared" (a round's shared
    strips); else "shared" or "per_neo". ("resident" is decided outside `choose_blocking`.)"""
    _, _, rect, r3, S = choice
    if r3 is not None:
        if r3[2]:
            return "mcast+stationary"
        return "lean" if lean_ok and is_lean(choice, Mt, Nt, Kt, batch) else "mcast"
    if S > 1:
        return "shared+k_split" if rect else "per_neo+k_split"
    return "shared" if rect else "per_neo"


def movement_cost(
    Mt,
    Nt,
    Kt,
    batch,
    sm,
    sn,
    plan,
    num_clusters,
    saturating_harts,
    dram=(True, True, True),
    rect=None,
    k_block=None,
    clusters=None,
    k_split=1,
    weights=(1, 1),
    depth=IN_BUFFER_DEPTH,
    gather_tiles=SPLIT_GATHER_TILES,
    contention=0,
    reader_hart_tiles=READER_HART_TILES,
    split_fixed=None,
    lean=False,
    stationary=None,
):
    """Data-movement cost of a call, in tiles: the larger of the tiles moved through DRAM by the whole call and the
    tiles the busiest reader (or writer) hart streams, scaled by the harts that saturate DRAM. `dram` says which of
    a, b, out live in DRAM.

    The per-NEO regime (`rect` None): every NEO reads its own strips; padded units (a NEO recomputing a real unit in
    the op's last round) count. The shared regime (`rect` = (rm, rn)): a round of C = rm * rn units reads its union
    strips once, as K-chunks of `k_block` tiles of K that the R readers take in rotation, so the busiest reader
    streams ceil(chunks / R) union chunks. It adds the matmul_tiles of its busiest NEO (`PRODUCT_TILES` each): fed by
    several harts, a NEO's own work shows, at LoFi as at HiFi4; and the fixed cost of its ALL rings and of every
    reader hart beyond the first. The shared regime wins only by that margin over the per-NEO one.

    The multicast regime (`clusters` = (GM, GN, share_a, share_b), with `rect`): cluster i owns one block of
    (Mt / GM) x (Nt / GN) tiles, its rounds the shared regime's, and one strip reader per operand; a shared strip's
    union chunk crosses DRAM once per group of clusters that share it (GN clusters share a's, GM share b's), read by
    one member in rotation and multicast to the rest, a private one once per cluster. A strip reader streams the
    chunks it reads; the chunks of a shared strip add their handshakes (`MCAST_CHUNK_TILES`,
    `MCAST_CHUNK_NEO_TILES`), half of a NEO's products show, and the call pays `MCAST_FIXED_TILES`.

    A K split (`k_split` = S > 1, on the per-NEO or the shared regime): every round's K is cut over S clusters, one
    round each, so a cluster's harts and NEOs stream Kt / S of it (`k_block` is then a chunk of that slice), while
    every tile still crosses DRAM once. The owner of a round receives the other S - 1 partial units of each of its C
    NEOs (`SPLIT_GATHER_TILES` per tile) and adds them, after the gather's fixed cost (`SPLIT_FIXED_TILES`).

    `weights` (a's, b's): what one tile of each operand costs in a reader hart's stream, in DRAM tiles (1, 1 for
    every pick among these regimes; the resident regime's comparison weighs a tile read from another core's L1
    shard `SHARD_READ_TILES`). `dram` (a's, b's, out's): what one tile weighs in the DRAM term (`dram_weights`).
    `depth`: the K-chunks a multicast-regime input ring holds, which bound how many members of a group inject a
    shared strip at once.

    `gather_tiles`, `contention`, `reader_hart_tiles` (the per-NEO and shared regimes, with or without a K split):
    the gathered tile's cost, the share of the smaller of the DRAM term and the busiest hart's stream added to the
    larger, a shared-regime reader hart's fixed cost; their defaults are the constants every regime is decided with,
    and the K split's re-rank passes the SPLIT_RERANK_* weights. `split_fixed`: the gather's fixed cost (None:
    SPLIT_FIXED_TILES; SPLIT_NATIVE_FIXED_TILES where the partials are in the operands' own format). `lean`: a
    multicast-regime choice that is lean (`lean_layouts`), which has no multicast channel and pays LEAN_FIXED_TILES
    instead of MCAST_FIXED_TILES."""
    R, C, W = plan
    Ks = Kt // k_split  # the K tiles one cluster streams per unit
    split_fixed = SPLIT_FIXED_TILES if split_fixed is None else split_fixed
    combine = (split_fixed + gather_tiles * (k_split - 1) * C * sm * sn) if k_split > 1 else 0
    fixed = 0
    if clusters is not None:
        GM, GN, share_a, share_b = clusters
        rm, rn = rect
        a_rows, b_cols = rm * sm, rn * sn
        bmg, bng = Mt // (GM * a_rows), Nt // (GN * b_cols)  # a cluster's block, in rounds along M and N
        rounds = bmg * bng  # every cluster's
        chunks = rounds * (Kt // k_block)
        group_a, group_b = (GN if share_a else 1), (GM if share_b else 1)
        # A stationary strip is read once a block (its Kt / k_block chunks span the block's rows of a, bmg * a_rows,
        # or columns of b, bng * b_cols), never re-read on the block's other rounds; its ring holds every chunk, so no
        # injector waits for a slot and no NEO frees one.
        # Per operand: (group, tiles of a chunk, chunks a cluster walks, members injecting at once, handshake).
        handshake = MCAST_CHUNK_TILES + MCAST_CHUNK_NEO_TILES * (C - 1)
        streams = []
        for op, group, extent, share, block_extent in (
            ("a", group_a, a_rows, share_a, bmg * a_rows),
            ("b", group_b, b_cols, share_b, bng * b_cols),
        ):
            if stationary == op:
                streams.append((group, block_extent, Kt // k_block, Kt // k_block, MCAST_CHUNK_TILES, share))
            else:
                streams.append((group, extent, chunks, depth, handshake, share))
        dram_tiles = (
            sum(
                GM * GN // group * extent * n * k_block * d for (group, extent, n, _, _, _), d in zip(streams, dram[:2])
            )
            + Mt * Nt * dram[2]
        )
        # The busiest strip reader streams the chunks it reads itself (a shared strip's member c % group reads chunk
        # c), but a member injects only into a free slot of the ring, which holds `depth` chunks: at most that many
        # members' reads are in flight (with an mxfp8 pair the byte-weighted DRAM term does not hide a group's
        # spread). Half of a NEO's products show beside the streams; a shared strip's chunks wait for their handshakes
        # one after another, each for every NEO of the members (a stationary strip's for none), the two strip readers
        # side by side.
        hart = max(
            saturating_harts * -(-n // min(group, at_once)) * k_block * extent * w
            for (group, extent, n, at_once, _, _), w in zip(streams, weights)
        )
        per_writer = rounds * (C // W) * sm * sn
        per_neo = rounds * sm * sn * Kt
        handshakes = max([n * h for (_, _, n, _, h, share) in streams if share] or [0])
        return (
            max(dram_tiles, hart, saturating_harts * per_writer)
            + PRODUCT_TILES * per_neo // 2
            + handshakes
            + SHARED_RING_TILES
            + (LEAN_FIXED_TILES if lean else MCAST_FIXED_TILES)
        )
    if rect is None:
        units = batch * (Mt // sm) * (Nt // sn)
        total_rounds = -(-units // C)
        rounds = -(-total_rounds * k_split // num_clusters)  # rounds (or round slices) of the busiest cluster
        a_tiles, b_tiles, out_tiles = Kt * sm, Kt * sn, sm * sn  # per unit
        dram_tiles = total_rounds * C * (a_tiles * dram[0] + b_tiles * dram[1] + out_tiles * dram[2])
        per_reader = rounds * (C // R) * Ks * (sm * weights[0] + sn * weights[1])
    else:
        rm, rn = rect
        total_rounds = batch * (Mt // (rm * sm)) * (Nt // (rn * sn))
        rounds = -(-total_rounds * k_split // num_clusters)
        a_rows, b_cols = rm * sm, rn * sn  # the union strips of a round
        dram_tiles = total_rounds * (Kt * (a_rows * dram[0] + b_cols * dram[1]) + C * sm * sn * dram[2])
        chunks = rounds * (Ks // k_block)
        per_reader = -(-chunks // R) * k_block * (a_rows * weights[0] + b_cols * weights[1])
        per_neo = rounds * sm * sn * Ks  # matmul_tiles of a NEO
        fixed = PRODUCT_TILES * per_neo + SHARED_RING_TILES + reader_hart_tiles * (R - 1)
    per_writer = rounds * (C // W) * sm * sn
    stream = saturating_harts * max(per_reader, per_writer)
    return max(dram_tiles, stream) + contention * min(dram_tiles, stream) + fixed + combine


def choose_blocking(
    Mt,
    Nt,
    Kt,
    batch,
    num_clusters,
    dest_limit,
    saturating_harts,
    dram=(True, True, True),
    sub_block=None,
    threads=None,
    max_sub_block_m=None,
    shared=None,
    k_block_of=None,
    mcast=None,
    grid_x=None,
    k_blocks_r3=None,
    k_split=None,
    splittable=False,
    weights=(1, 1),
    with_cost=False,
    depth=IN_BUFFER_DEPTH,
    k_block_tiles=None,
    rerank_split=False,
    split_fixed=None,
    lean_ok=False,
    family=None,
    stationary_fits=None,
    stationary=None,
):
    """((sub_block_m, sub_block_n), plan, rect, r3, S) of least `movement_cost` (`with_cost`: and that cost and the
    choice it is of, which differ from the pick only where the K split's re-rank moved it); `rect` is None for the
    per-NEO regime or the round's rectangle (rm, rn) for the shared and multicast regimes (union strips shared by the
    round's C NEOs); `r3` is None, or (layout, k_block, stationary operand or None) for the multicast regime (blocks
    dealt over a cluster layout of `cluster_grids`, strips multicast across it); S is the K split (1: none). Ties go
    to the smaller C (engage clusters before NEOs), then the per-NEO regime (no shared ring), then no multicast, then
    no K split, then the coarser unit, then the squarer one, then the wider.

    K-split candidates (`splittable`: a matrix product whose rings the readers fill with implicit sync, a not
    transposed a) layer a K split S on a per-NEO or shared candidate: S >= 2 divides Kt, leaves >= 2 K tiles a slice
    (Kt >= 2 S), and every round fits a cluster per slice (rounds * S <= num_clusters); the shared regime also needs
    its readers to divide a slice's chunks. Free of knobs (or with `mcast` = False) they are ranked with the others;
    `k_split` = 1 excludes them, an S >= 2 keeps only that split (on the per-NEO / shared candidates the other knobs
    leave). A pinned `k_block_tiles` keeps only the splits whose slice of Kt / S tiles it divides. `rerank_split`: a
    K-split pick free of a split pin may be re-ranked among the K-split candidates (below). `weights`: a reader
    hart's cost of a tile of a and of b (`movement_cost`; ROUND_READ_TILES for an operand its reader rounds).

    Multicast candidates need `k_blocks_r3(sm, sn, rect)` (the K-chunks its rings fit) and one image (`batch` = 1);
    `mcast` = False excludes them, True keeps only them, a (GM, GN) or (GM, GN, share_a, share_b) pins the layout
    (`layout_of`). Free of knobs they are ranked with the others; a pinned `threads` or `shared` alone keeps the
    regimes it pinned.

    Test knobs: `sub_block` / `threads` pin one of unit and plan and the other is chosen for it; a pinned `threads`
    alone keeps the per-NEO regime (the plan's STRIDED path). `shared` = False keeps the per-NEO regime, True keeps
    the shared one, an (rm, rn) pins its rectangle. `max_sub_block_m` caps the unit's rows (a matrix-vector product's
    units span one output row block). `k_block_of(sm, sn, plan, rect)` gives the shared regime's K-chunk; None
    excludes that regime (a ring the reader fills itself, explicit sync, is not built for it). Free of knobs, the
    shared regime takes only plans whose readers divide a round's chunks: a reader without a chunk leaves the other
    readers' txn-id batch unfinished (the batch is counted over all producers), so nothing is credited until the
    kernel-exit flush, which is slow.

    `lean_ok` (`lean_applies`): the call may take the lean regime (`lean_layouts`).

    `family`: a split name of `split_name`; only the candidates of that split are ranked, by the same costs (None:
    all of them, the op's own pick). No candidate of it raises ValueError."""
    blocks = (
        [sub_block]
        if sub_block
        else [
            (sm, sn)
            for sm in _divisors(Mt)
            for sn in _divisors(Nt)
            if sm * sn <= dest_limit and (max_sub_block_m is None or sm <= max_sub_block_m)
        ]
    )
    forced_r3 = mcast is not None and mcast is not False
    r1 = (shared is None or shared is False) and not forced_r3
    r2 = (
        shared is not False
        and k_block_of is not None
        and not (shared is None and threads is not None)
        and not forced_r3
    )
    r3 = (
        k_blocks_r3 is not None
        and batch == 1
        and mcast is not False
        and shared is not False
        and (forced_r3 or (threads is None and shared is None))
        and not (k_split or 1) > 1
    )
    grids = ([layout_of(mcast)] if isinstance(mcast, tuple) else cluster_grids(num_clusters, grid_x)) if r3 else []
    r4 = (
        splittable
        and k_split != 1
        and not forced_r3
        and ((k_split or 1) > 1 or (threads is None and shared is None and sub_block is None))
    )
    candidates = []
    for sm, sn in blocks:
        if r3:
            for p in [threads] if threads else mcast_plan_ladder():
                for rect in [shared] if isinstance(shared, tuple) else round_shapes(p[1]):
                    if rect[0] * rect[1] != p[1]:
                        continue
                    for layout in grids:
                        GM, GN = layout[:2]
                        if GM * GN > num_clusters or Mt % (GM * rect[0] * sm) or Nt % (GN * rect[1] * sn):
                            continue
                        # `r3` is (layout, k_block, stationary operand or None); a stationary candidate where
                        # `stationary_fits` says its strip fits (`stationary`: None both kinds, False none,
                        # "a" / "b" only that one, for a test).
                        for kb in k_blocks_r3(sm, sn, rect):
                            if stationary in (None, False):
                                candidates.append(((sm, sn), p, rect, (layout, kb, None), 1))
                            for op in (
                                STATIONARY if stationary is None else [stationary] if stationary in ("a", "b") else []
                            ):
                                if stationary_fits and stationary_fits(op, sm, sn, rect, layout, kb):
                                    candidates.append(((sm, sn), p, rect, (layout, kb, op), 1))
        base = []
        if r1:
            base += [((sm, sn), p, None, None) for p in ([threads] if threads else plan_ladder())]
        if r2:
            for p in [threads] if threads else shared_plan_ladder():
                rects = [shared] if isinstance(shared, tuple) else round_shapes(p[1])
                base += [
                    ((sm, sn), p, rect, None)
                    for rect in rects
                    if rect[0] * rect[1] == p[1]
                    and Mt % (rect[0] * sm) == 0
                    and Nt % (rect[1] * sn) == 0
                    and (threads or (Kt // k_block_of(sm, sn, p, rect)) % p[0] == 0)
                ]
        if not (k_split or 1) > 1:
            candidates += [(*c, 1) for c in base]
        if r4:
            for c in base:
                _, p, rect, _ = c
                C = p[1]
                rounds = (
                    batch * (Mt // (rect[0] * sm)) * (Nt // (rect[1] * sn))
                    if rect
                    else -(-(batch * (Mt // sm) * (Nt // sn)) // C)
                )
                for S in [k_split] if k_split else _divisors(Kt):
                    if (
                        S < 2
                        or Kt % S
                        or Kt < 2 * S
                        or rounds * S > num_clusters
                        or (k_block_tiles and (Kt // S) % k_block_tiles)
                        or (rect and not threads and (Kt // S // k_block_of(sm, sn, p, rect, S)) % p[0])
                    ):
                        continue
                    candidates.append((*c, S))
    # The lean regime. Free of knobs that pin a regime or a K-chunk, a call that has a lean layout
    # (LEAN_MAX_STRIP_TILES) runs on the best one where its cost is within LEAN_START_TILES of the other candidates'.
    # Its resident result is shard i on cluster i row-wise: the transposed dealing is not one of its layouts.
    lean = (
        lean_layouts(
            Mt, Nt, Kt, batch, num_clusters, blocks, [l for l in grids if not transposed_layout(l[0], l[1], grid_x)]
        )
        if lean_ok and r3 and not forced_r3 and threads is None and shared is None and not k_split and not k_block_tiles
        else []
    )
    if family is not None:
        # A named split: keep the candidates of that split only (the lean list is the lean regime's).
        lean = lean if family == "lean" else []
        candidates = (
            [] if family == "lean" else [c for c in candidates if split_name(c, Mt, Nt, Kt, batch, lean_ok) == family]
        )
        if not candidates and not lean:
            why = {
                "shared": "shared needs implicit-sync operand rings (a matrix product, K a multiple of 32, "
                "tile-layout operands, none rounded) and a round of C units whose rectangle divides "
                "the unit grid",
                "mcast": "mcast needs implicit-sync operand rings, one image (batch 1, b not broadcast) and a "
                "cluster layout that divides the output into whole blocks",
                "lean": "lean needs a 16-bit DEST, a result the packer writes in its own format, implicit-sync "
                "operand rings, one image, and an unshared mcast layout whose strip readers stream at "
                f"most LEAN_MAX_STRIP_TILES ({LEAN_MAX_STRIP_TILES}) tiles each over their cluster's "
                "units",
            }.get(
                family,
                "k_split needs a splittable call (a matrix product on implicit-sync rings with a "
                "read as stored, or both operands tilized) and a split S >= 2 of Kt with "
                "Kt >= 2 S and rounds * S <= clusters"
                if "k_split" in family
                else "per_neo takes every call",
            )
            raise ValueError(
                f"split {family} cannot take the call ((Mt, Kt, Nt) = {(Mt, Kt, Nt)}, batch {batch}, "
                f"{num_clusters} clusters): {why}"
            )
    if not candidates and not lean:
        raise ValueError(
            f"no blocking for (Mt, Nt) = {(Mt, Nt)} with sub_block={sub_block}, threads={threads}, "
            f"shared={shared}, mcast={mcast}, k_split={k_split}"
        )

    def rank(choice):
        (sm, sn), plan, rect, r3, S = choice
        if r3:
            clusters, kb, stat = r3
            cost = movement_cost(
                Mt,
                Nt,
                Kt,
                batch,
                sm,
                sn,
                plan,
                num_clusters,
                saturating_harts,
                dram,
                rect,
                kb,
                clusters,
                depth=depth,
                lean=bool(lean) and is_lean(choice, Mt, Nt, Kt, batch),
                stationary=stat,
            )
        else:
            kb = k_block_of(sm, sn, plan, rect, S) if rect else None
            cost = movement_cost(
                Mt,
                Nt,
                Kt,
                batch,
                sm,
                sn,
                plan,
                num_clusters,
                saturating_harts,
                dram,
                rect,
                kb,
                k_split=S,
                weights=weights,
                split_fixed=split_fixed,
            )
        # Among stationary candidates of one cost, the layout that shares more strips (fewer DRAM tiles: on Llama's
        # prefill product the busiest hart's stream, b's, ties a shared and a private stationary a).
        stat = bool(r3 and r3[2])
        return (
            cost,
            plan[1],
            rect is not None,
            r3 is not None,
            S,
            stat,
            -sum(r3[0][2:]) if stat else 0,
            -sm * sn,
            abs(sm - sn),
            -sn,
            -(r3[1] if r3 else 0),
        )

    if lean:
        quick = min(lean, key=rank)
        if not candidates or rank(quick)[0] <= rank(min(candidates, key=rank))[0] + LEAN_START_TILES:
            return (quick, rank(quick)[0], quick) if with_cost else quick
    best = min(candidates, key=rank)
    if best[4] > 1 and k_split is None and rerank_split and all(w in (0, 1) for w in dram):
        # A K split won against the other regimes on the constants above; which split, plan and unit it runs is
        # re-ranked among the K-split candidates with the SPLIT_RERANK_* weights. The cost returned stays the deciding
        # one. Only where every DRAM tile weighs a whole tile (bfloat16, float32, row-major; `dram_weights`) and the
        # caller says a gathered partial tile is no larger than an operand's (`rerank_split`): the calls the weights
        # were fitted on. Outside them (block-format pages; bfloat16 operands under a 32-bit DEST, whose float32
        # partials are twice an operand tile) the re-ranked pick is not reliably the faster one.
        def rerank(choice):
            (sm, sn), plan, rect, _, S = choice
            kb = k_block_of(sm, sn, plan, rect, S) if rect else None
            cost = movement_cost(
                Mt,
                Nt,
                Kt,
                batch,
                sm,
                sn,
                plan,
                num_clusters,
                saturating_harts,
                dram,
                rect,
                kb,
                k_split=S,
                weights=weights,
                gather_tiles=SPLIT_RERANK_GATHER_TILES,
                contention=SPLIT_RERANK_CONTENTION,
                reader_hart_tiles=SPLIT_RERANK_READER_HART_TILES,
                split_fixed=split_fixed,
            )
            return (cost,) + rank(choice)[1:]

        deciding = best
        best = min((c for c in candidates if c[4] > 1), key=rerank)
        return (best, rank(deciding)[0], deciding) if with_cost else best
    return (best, rank(best)[0], best) if with_cost else best


def resident_shard(t, grid):
    """(how, count, shard tile rows, shard tile columns) of a tensor whose shards a cluster can consume (or, for the
    result, produce) in place (the resident regime), else None: tile layout, height- or width-sharded in L1 in row-major
    orientation over the first `count` cores of the device grid row-wise (the cores the units are dealt to), every
    shard whole (no ragged last shard) and whole tiles. `grid` is the device's compute grid (a CoreCoord)."""
    config = t.memory_config()
    if not config.is_sharded() or config.buffer_type != ttnn.BufferType.L1 or t.layout != ttnn.TILE_LAYOUT:
        return None
    how = {ttnn.TensorMemoryLayout.HEIGHT_SHARDED: "height", ttnn.TensorMemoryLayout.WIDTH_SHARDED: "width"}.get(
        config.memory_layout
    )
    spec = config.shard_spec
    if how is None or spec is None or spec.orientation != ttnn.ShardOrientation.ROW_MAJOR:
        return None
    padded = [int(d) for d in t.padded_shape]
    rows, cols = math.prod(padded[:-1]), padded[-1]
    sh, sw = int(spec.shape[0]), int(spec.shape[1])
    count = spec.grid.num_cores()
    if (
        sh % 32
        or sw % 32
        or (how == "height" and (sw != cols or rows != count * sh))
        or (how == "width" and (sh != rows or cols != count * sw))
    ):
        return None
    first = ttnn.corerange_to_cores(ttnn.num_cores_to_corerangeset(count, grid, row_wise=True), None, True)
    if [(c.x, c.y) for c in ttnn.corerange_to_cores(spec.grid, None, True)] != [(c.x, c.y) for c in first]:
        return None
    return how, count, sh // 32, sw // 32


def resident_layouts(a, b, out, g, grid, *, staged, untilize_out, widened=False, rounded=False):
    """The resident regime's cluster layouts: {(GM, GN): {"a", "b", "out"} resident there}. A height-sharded a (M cut
    over GM shards) or result, or a width-sharded b (N cut over GN shards) or result, deals cluster i the block of its
    shard i (the result's tiles of a's shard rows, all N; of b's shard columns, all M), so that shard is local. A
    matrix product of one image (b one matrix: a's images fold into M); a and b as stored (no transpose), K a multiple
    of 32 (an operand's padding is zeroed in the ring, never in the caller's tensor); a tile-layout result the packer
    writes in its own format (not `widened`: the writer widens a 16-bit DEST's float32 result); operands the NEO reads
    as stored (not `rounded`: the reader rounds a float32 operand under a 16-bit DEST in its ring). A width-sharded a
    / height-sharded b cut K, which a unit needs whole: they stay on the accessor path."""
    if g["form"] != "matrix" or g["batch"] != 1 or g["b_image_tiles"] != 0:
        return {}
    layouts = {}
    readable = g["k_tail"] == 0 and not staged and not rounded
    for name, t, cut in (("a", a, "height"), ("b", b, "width"), ("out", out, None)):
        if name == "a" and not readable or name == "b" and (not readable or g["transpose_b"]):
            continue
        if name == "out" and (untilize_out or widened):
            continue
        shard = resident_shard(t, grid)
        if shard is None or (cut and shard[0] != cut):
            continue
        how, count = shard[:2]
        layouts.setdefault((count, 1) if how == "height" else (1, count), set()).add(name)
    return layouts


def resident_order(names, shard_mt, shard_nt, sm, sn):
    """Whether one NEO packs a resident result's block in the shard's page order: its units run M-fastest, so a unit
    must span the shard's row (sn = shard_nt), or the shard is one tile row of 1 x sn units."""
    return "out" not in names or sn == shard_nt or (shard_mt == 1 and sm == 1)


def resident_cost(Mt, Nt, Kt, GM, GN, sm, sn, resident, saturating_harts, dram=(True, True, True), weights=(1, 1)):
    """The resident regime's `movement_cost` on plan (1, 1, 1): GM * GN clusters, each the units of its block; a
    resident operand is not streamed by the reader (an operand that is not, `weights` as in `movement_cost`), a
    resident result not stored by the writer."""
    units = (Mt // GM // sm) * (Nt // GN // sn)  # per cluster
    per_reader = units * Kt * (sm * weights[0] * ("a" not in resident) + sn * weights[1] * ("b" not in resident))
    per_writer = 0 if "out" in resident else units * sm * sn
    dram_tiles = (
        GM
        * GN
        * units
        * (Kt * (sm * dram[0] * ("a" not in resident) + sn * dram[1] * ("b" not in resident)) + sm * sn * dram[2])
    )
    return max(dram_tiles, saturating_harts * max(per_reader, per_writer))


def choose_k_block(
    Kt,
    a_rows,
    b_cols,
    slices,
    tile_bytes,
    out_ring_bytes,
    budget,
    producers=None,
    min_chunks=None,
    implicit=True,
    staged_bytes_per_k=0,
    depth=IN_BUFFER_DEPTH,
):
    """The coarsest K-chunk that fits the ring cap, the L1 budget and the implicit-sync batch, and still gives every
    unit >= `min_chunks` chunks (default `depth`: overlap inside a unit). A divisor of Kt: every chunk is
    whole.

    A chunk is `a_rows x k` tiles of a (in0) and `k x b_cols` of b (in1); each input ring holds `depth` chunks
    per slice (IN_BUFFER_DEPTH unless a test pins `in_buffer_depth`). The per-NEO regime: a slice per NEO (`slices` =
    C, a chunk per NEO: a_rows = sm, b_cols = sn), R readers each serving C / R NEOs' counters. The shared regime: a
    slice per reader (`slices` = `producers` = R, a union chunk: a_rows = rm * sm, b_cols = rn * sn), one counter
    each; it asks for >= depth chunks per reader, so each reader's region of the ring double-buffers its own stream
    (with one chunk per reader the NEOs wait on every reader's whole chunk at once). `implicit`: the input rings are
    filled with implicit sync (an explicit-sync ring has no txn-id batch to fit). `staged_bytes_per_k`: the bytes per
    K tile of the compute kernel's own ring of transposed a tiles (`transpose_a`: one chunk per NEO), which shares
    the budget and has the ring cap of its own; `out_ring_bytes` then also holds the spilled partial sums."""
    producers = producers or slices
    counters = slices // producers
    k_block_fit = min(
        RING_CAP_BYTES // (depth * slices * max(a_rows, b_cols) * tile_bytes),
        (budget - out_ring_bytes) // (depth * slices * (a_rows + b_cols) * tile_bytes + staged_bytes_per_k),
    )
    if staged_bytes_per_k:
        k_block_fit = min(k_block_fit, RING_CAP_BYTES // staged_bytes_per_k)
    limit = max(1, min(k_block_fit, Kt // (min_chunks or depth)))
    fits = [
        d
        for d in _divisors(Kt)
        if d <= limit
        and (
            not implicit
            or all(implicit_sync_fits(depth * slices * extent * d, producers, counters) for extent in (a_rows, b_cols))
        )
    ]
    return max(fits or [1])


def split_rounds(num_units, grid, C):
    """(core set, {core: units}, {core: first unit}, {core: rounds}): whole rounds of C units dealt row-wise.

    `grid` is a CoreCoord (the whole grid) or a CoreRangeSet (a narrowed one)."""
    num_rounds = -(-num_units // C)
    _, all_cores, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(grid, num_rounds, row_wise=True)
    counts, starts, rounds, start = {}, {}, {}, 0
    for group, per_core in ((group_1, per_core_1), (group_2, per_core_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            counts[core], starts[core], rounds[core] = min(per_core * C, num_units - start), start, per_core
            start += counts[core]
    return all_cores, counts, starts, rounds


def _tiles(extent):
    return -(-int(extent) // 32)


def geometry(a, b, transpose_a=False, transpose_b=False):
    """The call as the unit machinery sees it: an output of `batch` images of `Mt x Nt` tiles, each tile a sum
    over `Kt` reduction steps. Tile counts come from the padded shapes, so a rank-2 or rank-3 operand and an
    extent that is not a multiple of 32 need nothing else here (the reader zeroes the last K tile's padding: `k_tail`).

    `transpose_a`: a is stored `[..., K, M]`, so M is its last dimension and K the one before it; every
    count below is of the product's M and K, and the reader maps a tile (m, k) of the product's operand to a's stored
    tile (k, m) (`a_mt` stays the M tiles of one matrix of a).

    - matrix: a step is a K tile. b holding one matrix for every image of a (broadcast_b) is one tall product:
      the images fold into M, which is exact at tile granularity because a's and the result's tiles are
      image-major. Otherwise b holds one matrix per image (`b_image_tiles`).
    `transpose_b`: b is stored `[..., N, K]`; N is then its dim -2, and the reader maps the product's tile
    (k, n) of b to the stored tile (n, k), which the matmul unpacker transposes (in1 is SrcA).

    A vector a (`[K]`: vector_matrix, and the dot product) is the caller's business (`operand_roles`): a vector a with
    a matrix b is the matrix-vector product b^T a, and the dot product is a matrix-vector product with a as the 1 x K
    matrix it is stored as (a rank-1 tile tensor is one tile row, padded `[32, K]`).

    - matrix_vector (b = [K]): the result `[..., H, M]` -> `[..., M]` has a's dim -3 (H) as its tile rows and M as
      its tile columns. Output tile (row block hb, column tile mt) = sum over h < min(H, 32) and K tiles kt of
      V_h[kt] x A[hb*32 + h, mt, kt]^T, where V_h is the vector's K tile placed in row h (built by the reader) and
      A's tile is transposed by the matmul unpacker (in1 = SrcA). So a step is a pair (h, kt): Kt = rows * a_kt,
      and every tile of a is read and multiplied exactly once."""
    a_shape, b_shape = tuple(a.padded_shape), tuple(b.padded_shape)
    a_logical = tuple(int(d) for d in a.shape)
    m_dim, k_dim = (-1, -2) if transpose_a else (-2, -1)
    a_mt, a_kt = _tiles(a_shape[m_dim]), _tiles(a_shape[k_dim])
    k_tail = a_logical[k_dim] % 32
    base = {"a_mt": a_mt, "a_kt": a_kt, "k_tail": k_tail}
    if len(tuple(b.shape)) == 1:
        height = a_logical[-3] if len(a_logical) >= 3 else 1
        rows = min(height, 32)
        images = math.prod(a_logical[:-3])
        return {
            **base,
            "form": "matrix_vector",
            "Mt": _tiles(height),
            "Kt": rows * a_kt,
            "Nt": a_mt,
            "transpose_b": False,
            "batch": images,
            "b_image_tiles": 0,
            "mv_height": height,
            "mv_rows": rows,
        }
    Nt = _tiles(b_shape[-2] if transpose_b else b_shape[-1])
    batch_a = math.prod(int(d) for d in a_shape[:-2])
    batch_b = math.prod(int(d) for d in b_shape[:-2])
    Mt = a_mt
    if batch_b == 1:
        # b holds one matrix: a's images fold into one tall product (one image, a trivial image map).
        Mt, batch, image_dims = Mt * batch_a, 1, []
    else:
        image_dims = image_map(a_shape[:-2], b_shape[:-2])
        batch = math.prod(extent for extent, _, _ in image_dims)
    return {
        **base,
        "form": "matrix",
        "Mt": Mt,
        "Kt": a_kt,
        "Nt": Nt,
        "batch": batch,
        "transpose_b": bool(transpose_b),
        "b_image_tiles": 0 if batch_b == 1 else a_kt * Nt,
        "image_dims": image_dims,
        "mv_height": 0,
        "mv_rows": 0,
    }


MAX_IMAGE_DIMS = 4  # batch dimensions of a rank-6 product: the reader's broadcast index map has this many slots


def image_map(a_batch, b_batch):
    """The broadcast index map of a product's images: [(extent, a's stride, b's stride)], innermost dimension first,
    such that result image I, written in the mixed radix of the extents (digit j = I / (product of the extents before
    j) % extent j), is the product of a's matrix sum_j digit_j * a_stride_j and b's matrix sum_j digit_j * b_stride_j.
    An operand's stride is 0 along a dimension it broadcasts (extent 1 there).

    torch's broadcast of the batch dimensions, aligned at the right. Dimensions of extent 1 in the result are dropped,
    and neighbours that each operand either holds or broadcasts alike merge into one (their strides chain), so a
    batch of pairs is one dimension (I, I), one a for a batch of b one dimension (0, I), and a two-sided broadcast a
    few."""
    n = max(len(a_batch), len(b_batch))
    a = (1,) * (n - len(a_batch)) + tuple(int(d) for d in a_batch)
    b = (1,) * (n - len(b_batch)) + tuple(int(d) for d in b_batch)
    dims, a_stride, b_stride = [], 1, 1
    for da, db in zip(reversed(a), reversed(b)):
        extent = max(da, db)
        if extent != 1:
            sa, sb = (a_stride if da != 1 else 0), (b_stride if db != 1 else 0)
            if dims and (dims[-1][1] != 0) == (sa != 0) and (dims[-1][2] != 0) == (sb != 0):
                dims[-1] = (dims[-1][0] * extent, dims[-1][1], dims[-1][2])
            else:
                dims.append((extent, sa, sb))
        a_stride, b_stride = a_stride * da, b_stride * db
    if len(dims) > MAX_IMAGE_DIMS:
        raise ValueError(f"matmul: {len(dims)} broadcast dimensions exceed the reader's {MAX_IMAGE_DIMS}")
    return dims


def image_map_args(g):
    """The reader's compile-time arguments of the image map: `image_dims` dimensions, slot j's extent and strides
    (slots past the map: extent 1, strides 0). A folded or matrix-vector product's image is its own index."""
    dims = list(g.get("image_dims") or [])
    args = {"image_dims": len(dims)}
    for j in range(MAX_IMAGE_DIMS):
        extent, sa, sb = dims[j] if j < len(dims) else (1, 0, 0)
        args.update({f"image_ext{j}": extent, f"image_a{j}": sa, f"image_b{j}": sb})
    return args


def work_grid(device, max_clusters=None):
    """The grid the units are dealt over: the device's, or its first `max_clusters` cores row-wise (test knob)."""
    grid = device.compute_with_storage_grid_size()
    if max_clusters is None or max_clusters >= grid.x * grid.y:
        return grid, grid.x * grid.y
    return ttnn.num_cores_to_corerangeset(max_clusters, grid, row_wise=True), max_clusters


# How the compute kernel stages a matmul operand through DEST into a ring of its own before multiplying it
# (`stage_modes`): not at all, transposed (in0 only: transpose_a on a matrix product), converted (copied as is), or
# tilized (a row-major operand's ring holds its rows, one entry a tile row of the NEO's chunk, and the NEO tilizes
# each entry with the kernel library's `tilize`).
STAGE_NONE, STAGE_TRANSPOSE, STAGE_CONVERT, STAGE_TILIZE = 0, 1, 2, 3
# A row-major operand of a matrix product, read as stored, is read a row at a time (one transfer a row of the NEO's
# chunk) and tilized on the NEO (STAGE_TILIZE), instead of gathered a face row (16 elements) a transfer into tiles by
# the reader (still the path of a transposed or vector row-major operand). False keeps the gather everywhere (a
# host-only test knob, `row_major_tilize`, pins it per call).
ROW_MAJOR_TILIZE = True


def tilizes(t, transposed, form, row_major_tilize=None):
    """Whether a row-major operand's ring holds its rows for the NEO to tilize (STAGE_TILIZE): a matrix product's
    operand read as stored. `t` is the tensor that fills the ring (`operand_roles`)."""
    on = ROW_MAJOR_TILIZE if row_major_tilize is None else row_major_tilize
    return bool(on) and t.layout != ttnn.TILE_LAYOUT and form == "matrix" and not transposed


def stage_modes(in0, in1, transpose_a, form, transpose_b=False, row_major_tilize=None):
    """(in0's, in1's) STAGE_* for the tensors that fill the matmul's two rings (`operand_roles`; a matrix-vector
    product's in0 is the vector, its in1 a).

    - in0 is transposed on a matrix product with transpose_a: the matmul unpacker transposes SrcA (in1) only.
    - An MXFP4 ring feeds the matmul as the 2x-packed source format, which its partner must share (Quasar's matmul
      takes both sources 2x or neither: llk_math_matmul_api.h) and which no transpose stage produces. So an MXFP4
      operand whose matmul partner is not MXFP4 (another dtype, or a staged ring) is converted: copied through DEST,
      where it unpacks expanded to bfloat16 (exact), into a bfloat16 ring. tt-metal refuses these calls (an MXFP4
      operand beside another dtype, or transposed); here they cost one stage."""
    stage0 = STAGE_TRANSPOSE if transpose_a and form == "matrix" else STAGE_NONE
    fp4_0 = stage0 == STAGE_NONE and in0.dtype == ttnn.mxfp4
    fp4_1 = in1.dtype == ttnn.mxfp4
    if fp4_0 and not fp4_1:
        stage0 = STAGE_CONVERT
    stage1 = STAGE_CONVERT if fp4_1 and not fp4_0 else STAGE_NONE
    # A row-major operand (never MX: a block format exists in tile layout only) read as stored is tilized on the NEO.
    if stage0 == STAGE_NONE and tilizes(in0, transpose_a, form, row_major_tilize):
        stage0 = STAGE_TILIZE
    if stage1 == STAGE_NONE and tilizes(in1, transpose_b, form, row_major_tilize):
        stage1 = STAGE_TILIZE
    return stage0, stage1


def staged_dtype(a, fp32_dest_acc_en):
    """The format of a compute kernel's staging ring (`stage_modes`) for tiles of `a`: a's own where a tile packed from
    DEST holds it exactly (a transpose or a copy moves values, it computes none), else bfloat16, which holds every
    MX format's values exactly. A float32 a under a 16-bit DEST is a bfloat16 there (DEST holds nothing wider, and the
    simulator packs no float32 from it)."""
    if a.dtype == ttnn.bfloat16 or (a.dtype == ttnn.float32 and fp32_dest_acc_en):
        return a.dtype
    return ttnn.bfloat16


def rounds_to_nearest(t, fp32_dest_acc_en, activation=None, round_operands=None):
    """Whether the reader rounds an operand's tiles to nearest bfloat16 in its ring before the NEO unpacks them: a
    float32 operand under a 16-bit DEST, when the call applies one of ROUNDED_ACTIVATIONS (`round_operands`, a
    host-only test knob: True whenever the operand is such, False never). tt-metal's JIT gives a Float32 ring the
    unpack source format Float16_b there, and that conversion truncates (a small magnitude bias on standard-normal
    products). Metal 2.0's UnpackMode has no rounding source under a 16-bit DEST, so the reader rounds each tile in
    L1 (ties away from zero), keeping it float32: the truncation then keeps the rounded value. The ring is filled with
    explicit sync in the per-NEO regime, as for K padding (no other regime takes such a call)."""
    if t.dtype != ttnn.float32 or fp32_dest_acc_en or round_operands is False:
        return False
    return bool(round_operands) or activation in ROUNDED_ACTIVATIONS


def split_partials_native(a, b, fp32_dest_acc_en):
    """Whether a K split's partial tiles (DEST's width, `partial_dtype`) are in the operands' own format, page for
    page: bfloat16 operands under a 16-bit DEST, float32 under a 32-bit one (SPLIT_NATIVE_FIXED_TILES). Block-format
    pages, and operands narrower or wider than DEST, are not."""
    return ttnn.tile_size(partial_dtype(fp32_dest_acc_en)) == operand_page_bytes(a) == operand_page_bytes(b)


def partial_dtype(fp32_dest_acc_en):
    """The format of the partial sums a NEO spills between K-chunks (`transpose_a`): DEST's own width, so the
    round trip through L1 loses nothing."""
    return ttnn.float32 if fp32_dest_acc_en else ttnn.bfloat16


# The rings the compute kernel reads. Every one feeds the FPU (the matmul, a K split's partials' add) or `copy_tile`
# through SrcA (the spilled partial sums), so each is unpacked to the source registers.
COMPUTE_READ_RINGS = ("in0_tiles", "in0_hi", "in1_tiles", "a_staged", "b_staged", "partial_sums", "partials_in")


def compute_unpack_modes(dfbs, fp32_dest_acc_en):
    """The compute kernel's unpack mode per float32 ring it reads, under a 32-bit DEST: UnpackToSrc (a float32 ring
    there needs an explicit choice, and every reader of these rings is an FPU op). None otherwise."""
    if not fp32_dest_acc_en:
        return {}
    return {
        d.unique_id: E.UnpackMode.UnpackToSrc
        for d in dfbs
        if d.unique_id in COMPUTE_READ_RINGS and d.data_format_metadata == ttnn.float32
    }


# A float32 result under a 16-bit DEST (`widens`): every value DEST holds is a bfloat16, so the compute kernel packs it
# into a bfloat16 out ring (exact) and the writer widens each entry to float32 (bf16 -> fp32 is the 16 bits shifted
# up: exact) in a scratchpad of WIDEN_SLOTS entries per writer thread, storing one slot while it widens into the other.
# The packer is never asked to write float32 from a 16-bit DEST, which the simulator does not implement
# ("tensix_pack_op: in_data_format=5 tile_format=0"), and the DEST the caller asked for is the one used.
WIDEN_SLOTS = 2


def widens(out, fp32_dest_acc_en):
    """Whether the writer widens the out ring's bfloat16 entries into the float32 result (see WIDEN_SLOTS)."""
    return out.dtype == ttnn.float32 and not fp32_dest_acc_en


def out_ring_dtype(out, fp32_dest_acc_en):
    """The out ring's format: the result's, or bfloat16 where the writer widens it (`widens`)."""
    return ttnn.bfloat16 if widens(out, fp32_dest_acc_en) else out.dtype


def out_tile_size(out, fp32_dest_acc_en):
    """Bytes of one result tile in the out ring: the result's page in tile layout (a bfloat16 tile where the writer
    widens it); a row-major result (untilize_out, row-major operands) is packed untilized from tiles of the ring's
    dtype."""
    if out.layout == ttnn.TILE_LAYOUT and not widens(out, fp32_dest_acc_en):
        return out.buffer_page_size()
    return ttnn.tile_size(out_ring_dtype(out, fp32_dest_acc_en))


def widen_scratch_bytes(out, fp32_dest_acc_en, writer_threads, sub_block_n):
    """Bytes of the writer's widening scratchpad on a cluster: WIDEN_SLOTS float32 out entries per writer thread (an
    entry is one tile, or a unit's tile row of sub_block_n tiles with untilize_out); 0 where nothing is widened."""
    if not widens(out, fp32_dest_acc_en):
        return 0
    entry_tiles = sub_block_n if out.layout == ttnn.ROW_MAJOR_LAYOUT else 1
    return WIDEN_SLOTS * writer_threads * entry_tiles * ttnn.tile_size(out.dtype)


def row_major_geometry(out):
    """The row-major result as the writer stores it (untilize_out, row-major operands): the logical rows of one result
    matrix and its columns, the elements and aligned bytes of one page (a width- or block-shard's page is the shard's
    width, a height-shard's and an interleaved tensor's the whole row), the pages of a row, and the rows of a shard (0
    where consecutive rows are not consecutive pages of one core: interleaved)."""
    shape = [int(d) for d in out.shape]
    out_rows = shape[-2] if len(shape) >= 2 else 1
    out_cols = shape[-1] if len(shape) >= 1 else 1
    config = out.memory_config()
    sharded = config.is_sharded()
    splits_rows = sharded and config.memory_layout in (
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    )
    page_cols = int(config.shard_spec.shape[1]) if splits_rows else out_cols
    return {
        "out_rows": out_rows,
        "out_cols": out_cols,
        "mt_per_matrix": _tiles(out_rows),
        "page_cols": page_cols,
        "pages_per_row": -(-out_cols // page_cols),
        "page_bytes": out.buffer_page_size(),
        "elem_bytes": ttnn.tile_size(out.dtype) // (32 * 32),
        "shard_rows": int(config.shard_spec.shape[0]) if sharded else 0,
    }


def blocking(
    a,
    b,
    out,
    fp32_dest_acc_en,
    *,
    transpose_a=False,
    transpose_b=False,
    activation=None,
    threads=None,
    sub_block=None,
    k_block_tiles=None,
    max_clusters=None,
    shared=None,
    mcast=None,
    k_split=None,
    local=None,
    round_operands=None,
    in_buffer_depth=None,
    row_major_tilize=None,
    split=None,
    stationary=None,
):
    """Every derived knob of a call, from the named constants and device queries. `transpose_a` / `transpose_b` are
    the call's, with a and b in the roles `operand_roles` gives them, `activation` the one it applies
    (`rounds_to_nearest`); the other keyword arguments are host-only test knobs; each overrides exactly one derived
    value (`shared`, `mcast`, `k_split`: see `choose_blocking`; `local`: the resident regime, shards consumed in
    place, False never, True whenever a layout exists, None as the cost model ranks it against the other regimes'
    pick; `in_buffer_depth`: K-chunks a slice of an input ring holds, IN_BUFFER_DEPTH unless pinned;
    `row_major_tilize`: a row-major operand tilized on the NEO, ROW_MAJOR_TILIZE unless pinned).

    `split`: a regime (a name of `SPLIT_NAMES`) that the call must run, chosen among that regime's candidates by the
    same costs; a regime that cannot take the call raises ValueError. None: the op picks. The returned "split" names
    what runs."""
    if split is not None and split not in SPLIT_NAMES:
        raise ValueError(f"the op has no split {split!r} (it has {SPLIT_NAMES})")
    if split == "resident":
        local = True
    depth = in_buffer_depth or IN_BUFFER_DEPTH
    if depth < 1:
        raise ValueError(f"in_buffer_depth {depth} must be >= 1")
    g = geometry(a, b, transpose_a, transpose_b)
    Mt, Kt, Nt, batch = g["Mt"], g["Kt"], g["Nt"], g["batch"]
    # matrix_vector: a unit's in1 tiles (rows of a) depend on its output row block, so a unit spans one row block.
    max_sub_block_m = 1 if g["form"] == "matrix_vector" else None
    if BLOCK_BATCH != 1:
        raise ValueError(f"BLOCK_BATCH = {BLOCK_BATCH}: a unit holds one image")
    device = a.device()
    grid, num_clusters = work_grid(device, max_clusters)
    dram_grid = device.dram_grid_size()
    saturating_harts = HARTS_PER_DRAM_CHANNEL * dram_grid.x * dram_grid.y
    in_dram = dram_weights((a, b, out))
    if sub_block and (
        Mt % sub_block[0]
        or Nt % sub_block[1]
        or sub_block[0] * sub_block[1] > dest_tiles(fp32_dest_acc_en)
        or (max_sub_block_m and sub_block[0] > max_sub_block_m)
    ):
        raise ValueError(f"sub_block {sub_block} must divide (Mt, Nt) = {(Mt, Nt)} and fit DEST")
    if threads:
        validate_thread_plan(threads, shared=bool(shared) or bool(mcast))
    tile_bytes = max(operand_page_bytes(a), operand_page_bytes(b))
    out_tile_bytes = out_tile_size(out, fp32_dest_acc_en)
    # The widening scratchpad at its largest (every plan's W <= C <= NEOS, an entry <= DEST's tiles).
    budget = (
        ttnn.get_max_worker_l1_unreserved_size()
        - L1_RESERVE_BYTES
        - widen_scratch_bytes(out, fp32_dest_acc_en, NEOS, dest_tiles(fp32_dest_acc_en))
    )
    # transpose_a, a matrix product: the matmul's in0 (SrcB) cannot be transposed by the unpacker, so each NEO
    # transposes its rows of every a chunk into a ring of its own first (stage_transposed_a), and spills its partial
    # sums between K-chunks, which the transposes need DEST for. (A matrix-vector product reads a as in1, SrcA,
    # which the matmul unpacker transposes, or, with a transposed a, takes as stored.)
    # The same staging converts an MXFP4 operand whose matmul partner is not MXFP4 (`stage_modes`; in0 / in1 are a / b
    # of a matrix product, the vector / a of a matrix-vector one).
    in0_t, in1_t = (a, b) if g["form"] == "matrix" else (b, a)
    stage_in0, stage_in1 = stage_modes(in0_t, in1_t, transpose_a, g["form"], transpose_b, row_major_tilize)
    staged = stage_in0 != STAGE_NONE or stage_in1 != STAGE_NONE
    staged_tile_bytes = ttnn.tile_size(staged_dtype(in0_t, fp32_dest_acc_en)) if stage_in0 else 0
    staged_b_tile_bytes = ttnn.tile_size(staged_dtype(in1_t, fp32_dest_acc_en)) if stage_in1 else 0
    partial_tile_bytes = ttnn.tile_size(partial_dtype(fp32_dest_acc_en)) if staged else 0
    # The shared regime reads the union strips with implicit sync only: a ring the reader fills itself (K padding
    # zeroed, a vector's row tiles built, a float32 operand rounded under a 16-bit DEST) stays in the per-NEO regime.
    round_weights = tuple(
        ROUND_READ_TILES if rounds_to_nearest(t, fp32_dest_acc_en, activation, round_operands) else 1 for t in (a, b)
    )
    rounded = round_weights != (1, 1)
    # A row-major operand's tiles are gathered from its rows by the reader (explicit sync, the per-NEO regime).
    row_major = a.layout != ttnn.TILE_LAYOUT or b.layout != ttnn.TILE_LAYOUT
    implicit = g["form"] == "matrix" and g["k_tail"] == 0 and not rounded and not row_major
    # A K split across clusters is built on the implicit-sync readers of the per-NEO and shared regimes, for a matrix
    # product whose a is read as stored (the transposed-a path spills its own partial sums), and on the tilized
    # row-major path (both operands' rows tilized on the NEO, which keeps the sum in DEST at the last chunk), whose
    # reader streams K rows of b a unit on one hart.
    tilized = STAGE_TILIZE in (stage_in0, stage_in1)
    splittable = (implicit and not staged) or (stage_in0 == STAGE_TILIZE and stage_in1 == STAGE_TILIZE)
    split_tile_bytes = ttnn.tile_size(partial_dtype(fp32_dest_acc_en))
    # A K split's gather weighs SPLIT_NATIVE_FIXED_TILES where a partial tile is in both operands' own format.
    split_fixed = SPLIT_NATIVE_FIXED_TILES if split_partials_native(a, b, fp32_dest_acc_en) else SPLIT_FIXED_TILES

    def k_block_of(sm, sn, plan, rect, S=1):
        """The K-chunk of a call at a unit, plan, round rectangle (the shared regime: rect = (rm, rn); per-NEO:
        None) and K split S (a chunk of a slice of Kt / S tiles; its two partial rings, S units a NEO, share the
        budget)."""
        R, C, _ = plan
        out_ring_bytes = (
            OUT_BUFFER_DEPTH * sm * sn * C * out_tile_bytes
            + sm * sn * C * partial_tile_bytes
            + (S * sm * sn * C * split_tile_bytes if S > 1 else 0)
        )
        staging = C * (sm * staged_tile_bytes + sn * staged_b_tile_bytes)
        if rect is None:
            return choose_k_block(
                Kt // S,
                sm,
                sn,
                C,
                tile_bytes,
                out_ring_bytes,
                budget,
                producers=R,
                min_chunks=TILIZE_MIN_CHUNKS if tilized else None,
                implicit=implicit,
                staged_bytes_per_k=staging,
                depth=depth,
            )
        # The shared regime: >= depth chunks per reader (each reader's region double-buffers), where that still
        # deals whole rounds of chunks to the R readers; else >= one chunk per reader.
        for min_chunks in (depth * R, max(depth, R)):
            kb = choose_k_block(
                Kt // S,
                rect[0] * sm,
                rect[1] * sn,
                R,
                tile_bytes,
                out_ring_bytes,
                budget,
                min_chunks=min_chunks,
                staged_bytes_per_k=staging,
                depth=depth,
            )
            if (Kt // S // kb) % R == 0:
                break
        return kb

    def k_blocks_r3(sm, sn, rect):
        """The multicast regime's K-chunks at a unit and round rectangle: every divisor of Kt up to the coarsest one
        its two rings fit (one producer each, explicit sync: no txn-id batch), still >= IN_BUFFER_DEPTH chunks a
        round. A finer chunk engages more injectors of a group; a coarser one pays fewer handshakes: the cost model
        weighs them."""
        C = rect[0] * rect[1]
        out_ring_bytes = (OUT_BUFFER_DEPTH * out_tile_bytes + partial_tile_bytes) * sm * sn * C
        if k_block_tiles:
            return [k_block_tiles]
        top = choose_k_block(
            Kt,
            rect[0] * sm,
            rect[1] * sn,
            1,
            tile_bytes,
            out_ring_bytes,
            budget,
            implicit=False,
            staged_bytes_per_k=C * (sm * staged_tile_bytes + sn * staged_b_tile_bytes),
            depth=depth,
        )
        return [d for d in _divisors(Kt) if d <= top]

    def stationary_fits(op, sm, sn, rect, layout, kb):
        """Whether operand `op`'s block strip ("a": (Mt / GM) x Kt tiles, "b": Kt x (Nt / GN)) may stay in L1 for
        the block's rounds of this multicast candidate (a stationary strip): the unstaged path, a strip the block
        would otherwise re-read (more than one round along the other axis), the whole strip in one ring (the ring cap
        and STATIONARY_MAX_TILES) or, for a's strip with a two-flight chain (shared by a group of >= 2, at least
        TWO_FLIGHT_MIN_CHUNKS chunks), in two (`stationary_split`), and the strip, the other operand's streamed ring
        (`depth` chunks) and the out ring within the L1 budget."""
        if staged or not implicit:
            return False
        GM, GN = layout[:2]
        a_rows, b_cols = rect[0] * sm, rect[1] * sn
        bmg, bng = Mt // (GM * a_rows), Nt // (GN * b_cols)
        if (bng if op == "a" else bmg) < 2:
            return False
        page_a, page_b = operand_page_bytes(a), operand_page_bytes(b)
        strip_tiles = (bmg * a_rows if op == "a" else bng * b_cols) * Kt
        strip = strip_tiles * (page_a if op == "a" else page_b)
        other = depth * kb * (b_cols * page_b if op == "a" else a_rows * page_a)
        out_ring_bytes = (OUT_BUFFER_DEPTH * out_tile_bytes + partial_tile_bytes) * sm * sn * rect[0] * rect[1]
        rings = stationary_split(strip_tiles, page_a if op == "a" else page_b, Kt // kb)
        if rings is None or (rings and not (op == "a" and layout[2] and GN >= 2 and Kt // kb >= TWO_FLIGHT_MIN_CHUNKS)):
            return False
        return other <= RING_CAP_BYTES and strip + other + out_ring_bytes <= budget

    if shared and not implicit:
        raise ValueError(
            "shared strips need a matrix product with K a multiple of 32 (implicit-sync rings), "
            "and no float32 operand under a 16-bit DEST"
        )
    if mcast and not implicit:
        raise ValueError(
            "multicast strips need a matrix product with K a multiple of 32, and no float32 operand "
            "under a 16-bit DEST"
        )
    if (k_split or 1) > 1 and not splittable:
        raise ValueError(
            "a K split needs a matrix product with K a multiple of 32, a not transposed a, and no "
            "float32 operand under a 16-bit DEST"
        )
    # The resident regime: the layouts whose shards the clusters consume / produce in place, each on plan (1, 1, 1)
    # with its best unit.
    # a pin of another regime (a test knob, or a named split other than "resident")
    pinned = any(knob is not None for knob in (threads, shared, mcast, k_split)) or split not in (None, "resident")
    resident = None
    # A reader's tile of an operand sharded in another core's L1 (SHARD_READ_TILES): the resident regime's comparison
    # only.
    # A rounded tile (ROUND_READ_TILES) as well, whatever it is read from.
    shard_weights = tuple(
        (SHARD_READ_TILES if t.memory_config().is_sharded() else 1) * w for t, w in zip((a, b), round_weights)
    )
    if local is not False and not (local is None and pinned):
        layouts = resident_layouts(
            a,
            b,
            out,
            g,
            device.compute_with_storage_grid_size(),
            staged=staged,
            untilize_out=out.layout == ttnn.ROW_MAJOR_LAYOUT,
            widened=widens(out, fp32_dest_acc_en),
            rounded=rounded,
        )
        options = []
        for (GM, GN), names in layouts.items():
            if GM * GN > num_clusters or Mt % GM or Nt % GN:
                continue
            shard_mt, shard_nt = Mt // GM, Nt // GN
            for sm_, sn_ in (
                [sub_block] if sub_block else [(m, n) for m in _divisors(shard_mt) for n in _divisors(shard_nt)]
            ):
                if (
                    shard_mt % sm_
                    or shard_nt % sn_
                    or sm_ * sn_ > dest_tiles(fp32_dest_acc_en)
                    or not resident_order(names, shard_mt, shard_nt, sm_, sn_)
                ):
                    continue
                # One NEO a cluster: a resident ring is the whole shard, which a STRIDED ring would deal over several
                # NEOs. (A resident result alone on C > 1 NEOs, 1 x 1 units in page order, did not finish on the
                # simulator, and it could not win where it applies: it saves less than the wider plan costs.)
                cost = resident_cost(Mt, Nt, Kt, GM, GN, sm_, sn_, names, saturating_harts, in_dram, shard_weights)
                options.append(
                    ((cost, -sm_ * sn_, abs(sm_ - sn_), -sn_), (GM, GN), frozenset(names), (sm_, sn_), (1, 1, 1))
                )
        if options:
            resident = min(options, key=lambda o: o[0])
        elif local:
            raise ValueError(
                ("split resident cannot take the call: " if split == "resident" else "local=True: ")
                + "no operand or result shard can be consumed in place (it needs a matrix product of "
                "one image whose a is height-sharded, b width-sharded or result height- or width-sharded "
                "in L1, row-major orientation, whole tile shards over the first cores row-wise)"
            )
    residents = frozenset()
    if local and resident:
        _, (GM, GN), residents, (sm, sn), plan = resident
        rect, r3, S = None, None, 1
    else:

        def choose(dram, mcast):
            return choose_blocking(
                Mt,
                Nt,
                Kt,
                batch // BLOCK_BATCH,
                num_clusters,
                dest_tiles(fp32_dest_acc_en),
                saturating_harts,
                dram,
                sub_block=sub_block,
                threads=threads,
                max_sub_block_m=max_sub_block_m,
                shared=shared,
                k_block_of=k_block_of if implicit else None,
                mcast=mcast,
                grid_x=device.compute_with_storage_grid_size().x,
                k_blocks_r3=k_blocks_r3 if implicit else None,
                k_split=k_split,
                splittable=splittable,
                weights=round_weights,
                with_cost=True,
                depth=depth,
                k_block_tiles=k_block_tiles,
                rerank_split=split_tile_bytes <= min(operand_page_bytes(a), operand_page_bytes(b)),
                split_fixed=split_fixed,
                lean_ok=lean_applies(out, fp32_dest_acc_en),
                family=split,
                stationary_fits=stationary_fits if STATIONARY else None,
                stationary=stationary,
            )

        # Whether the multicast regime runs is decided with every DRAM tile counted as one, the units its constants
        # are in (a margin against the per-NEO and shared regimes' tile counts), and its layout and K-chunk with it; a
        # pick outside it is then re-ranked among the other regimes with the tiles weighed by their bytes
        # (`dram_weights`). The MX shapes the multicast regime takes are fastest in it, which a byte-weighted ranking
        # would move away; outside it the byte-weighted ranking picks better.
        tiles = tuple(float(w > 0) for w in in_dram)
        ((sm, sn), plan, rect, r3, S), cost, deciding = choose(tiles, mcast)
        if r3 is None and tiles != in_dram:
            ((sm, sn), plan, rect, r3, S), cost, deciding = choose(in_dram, False)
        if resident:
            # The resident regime only where it moves less than the pick, both weighed with the shard reads' cost: the
            # pick that decided the regime (a K-split pick re-ranked after it is weighed as the one that won).
            (dsm, dsn), dplan, drect, dr3, dS = deciding
            if dr3:
                cost = movement_cost(
                    Mt,
                    Nt,
                    Kt,
                    batch,
                    dsm,
                    dsn,
                    dplan,
                    num_clusters,
                    saturating_harts,
                    in_dram,
                    drect,
                    dr3[1],
                    dr3[0],
                    weights=shard_weights,
                    depth=depth,
                    stationary=dr3[2],
                    lean=lean_applies(out, fp32_dest_acc_en) and is_lean(deciding, Mt, Nt, Kt, batch // BLOCK_BATCH),
                )
            else:
                cost = movement_cost(
                    Mt,
                    Nt,
                    Kt,
                    batch,
                    dsm,
                    dsn,
                    dplan,
                    num_clusters,
                    saturating_harts,
                    in_dram,
                    drect,
                    k_block_of(dsm, dsn, dplan, drect, dS) if drect else None,
                    k_split=dS,
                    weights=shard_weights,
                    split_fixed=split_fixed,
                )
        if resident and resident[0][0] < cost:
            _, (GM, GN), residents, (sm, sn), plan = resident
            rect, r3, S = None, None, 1
    num_units = (batch // BLOCK_BATCH) * (Mt // sm) * (Nt // sn)
    validate_thread_plan(plan, shared=rect is not None)
    kb = k_block_tiles or (r3[1] if r3 else k_block_of(sm, sn, plan, rect, S))
    if (Kt // S) % kb:
        raise ValueError(f"k_block_tiles {kb} must divide a K slice of Kt / {S} = {Kt // S} tiles")
    rm, rn = rect or (1, 1)
    # Rounds are dealt in blocks of block_m_groups x block_n_groups: the multicast or resident regime's cluster
    # blocks, else one block per image.
    clusters = r3[0] if r3 else None
    # A multicast-regime call that shares a strip streams it on STREAM_DEPTH chunks where they fit (two flights).
    if clusters is not None and (clusters[2] or clusters[3]) and in_buffer_depth is None and not staged:
        stream_bytes = {"a": rm * sm * kb * operand_page_bytes(a), "b": kb * rn * sn * operand_page_bytes(b)}
        strip_bytes = {
            "a": Mt // clusters[0] * Kt * operand_page_bytes(a),
            "b": Kt * (Nt // clusters[1]) * operand_page_bytes(b),
        }
        rings = {op: strip_bytes[op] if r3[2] == op else STREAM_DEPTH * stream_bytes[op] for op in ("a", "b")}
        out_ring_bytes = OUT_BUFFER_DEPTH * out_tile_bytes * sm * sn * rm * rn
        if (
            all(rings[op] <= RING_CAP_BYTES for op in ("a", "b") if r3[2] != op)
            and sum(rings.values()) + out_ring_bytes <= budget
        ):
            depth = STREAM_DEPTH
    # A lean pick whose clusters' blocks are the result's shards fills them in place (a resident result: the out
    # ring is the shard, the writer retires it and stores nothing).
    if (
        LEAN_RESIDENT_OUT
        and not residents
        and local is not False
        and lean_applies(out, fp32_dest_acc_en)
        and is_lean(((sm, sn), plan, rect, r3, S), Mt, Nt, Kt, batch // BLOCK_BATCH)
    ):
        GM, GN = clusters[:2]
        names = resident_layouts(
            a,
            b,
            out,
            g,
            device.compute_with_storage_grid_size(),
            staged=staged,
            untilize_out=out.layout == ttnn.ROW_MAJOR_LAYOUT,
            widened=widens(out, fp32_dest_acc_en),
            rounded=rounded,
        ).get((GM, GN), set())
        if "out" in names and resident_order({"out"}, Mt // GM, Nt // GN, sm, sn):
            residents = frozenset({"out"})
    if not residents:
        GM, GN = clusters[:2] if clusters else (1, 1)
    ran = (
        "resident"
        if residents and r3 is None
        else split_name(
            ((sm, sn), plan, rect, r3, S), Mt, Nt, Kt, batch // BLOCK_BATCH, lean_applies(out, fp32_dest_acc_en)
        )
    )
    return {
        **g,
        # The split that runs, by regime name (`split_name`; "resident" where the clusters consume or fill shards in
        # place).
        "split": ran,
        "sub_block_m": sm,
        "sub_block_n": sn,
        "k_block_tiles": kb,
        "num_k_blocks": Kt // S // kb,
        "in_buffer_depth": depth,
        # Each round's K is cut over k_split clusters (slice s reads K tiles [s, s + 1) * Kt / k_split); 1: no split.
        "k_split": S,
        "num_units": num_units,
        "threads": plan,
        "grid": grid,
        # transpose_a on a matrix product: each NEO transposes its a chunks into its own ring first; an MXFP4 operand
        # beside another format is converted into one (`stage_modes`).
        "transpose_a": bool(transpose_a),
        "staged": staged,
        "stage_in0": stage_in0,
        "stage_in1": stage_in1,
        # The shared and multicast regimes: a round of C units covers rm x rn units and its NEOs share the union
        # strips; per-NEO: 1 x 1.
        "shared": rect is not None,
        "round_m": rm,
        "round_n": rn,
        # The multicast regime: (GM, GN, share_a, share_b), blocks over a GM x GN cluster grid, shared strips
        # multicast across it.
        "mcast": clusters,
        # The operand ("a" / "b") whose block strip stays in L1 for the block's rounds (a stationary strip), or None.
        "stationary": r3[2] if r3 else None,
        # A stationary a strip's K-chunks in its first ring where it spans two (`stationary_split`; 0: one).
        "stationary_split": (stationary_split(Mt // clusters[0] * Kt, operand_page_bytes(a), Kt // S // kb) or 0)
        if r3 and r3[2] == "a"
        else 0,
        # The operands ("a", "b") and the result ("out") whose shards the clusters consume / fill in place; the
        # cluster layout (GM, GN) of their shards, cluster i owning block i (its shard's units).
        "resident": residents,
        "resident_grid": (GM, GN) if residents else None,
        "block_m_groups": Mt // (GM * rm * sm),
        "block_n_groups": Nt // (GN * rn * sn),
    }


def unit_origin(k, unit):
    """(image, first output tile row, first output tile column) of a unit (tests): units are numbered in groups of
    round_m x round_n (the shared regime's rounds; single units in the per-NEO regime), the groups in blocks of
    block_m_groups x block_n_groups (the multicast regime: a cluster's block; otherwise an image), both M-fastest, the
    blocks M-fastest, then N, then the image, and unit t of a group sits at row t % round_m, column t // round_m of
    it. The reader and the writer use the same map."""
    rm, rn, sm, sn = k["round_m"], k["round_n"], k["sub_block_m"], k["sub_block_n"]
    bmg, bng = k["block_m_groups"], k["block_n_groups"]
    group, t = divmod(unit, rm * rn)
    block, local = divmod(group, bmg * bng)
    bm_count, bn_count = k["Mt"] // (rm * sm * bmg), k["Nt"] // (rn * sn * bng)
    gm = (block % bm_count) * bmg + local % bmg
    gn = ((block // bm_count) % bn_count) * bng + local // bmg
    image = block // (bm_count * bn_count)
    return image, (gm * rm + t % rm) * sm, (gn * rn + t // rm) * sn


def _full_grid(grid):
    """The device grid (a CoreCoord) of a work grid that may be narrowed to its first cores row-wise."""
    if isinstance(grid, ttnn.CoreCoord):
        return grid
    cores = ttnn.corerange_to_cores(grid)
    return ttnn.CoreCoord(max(c.x for c in cores) + 1, max(c.y for c in cores) + 1)


def split_blocks(k):
    """The multicast and resident regimes' dealing: (core set, {core: units}, {core: first unit}, {core: rounds}):
    the first GM * GN clusters of the work grid row-wise, cluster i owning block i (every block whole:
    block_m_groups x block_n_groups rounds). In the resident regime cluster i is the core of shard i of every
    resident tensor (`resident_shard`)."""
    GM, GN = (k["mcast"] or k["resident_grid"])[:2]
    C = k["threads"][1]
    full = _full_grid(k["grid"])
    core_set = ttnn.num_cores_to_corerangeset(GM * GN, full, row_wise=True)
    rounds = k["block_m_groups"] * k["block_n_groups"]
    cores = ttnn.corerange_to_cores(core_set, None, True)
    counts = {core: rounds * C for core in cores}
    if k["mcast"] and transposed_layout(GM, GN, full.x):
        # A transposed layout's GM x GN clusters are the first GM grid rows, cluster (x, y) owning block
        # x * GM + y (M block y, N block x: blocks are numbered M-fastest, `unit_origin`).
        starts = {core: (core.x * GM + core.y) * rounds * C for core in cores}
    else:
        starts = {core: i * rounds * C for i, core in enumerate(cores)}
    return core_set, counts, starts, {core: rounds for core in cores}


def split_slices(k):
    """A K split's dealing: (core set, {core: units}, {core: first unit}, {core: rounds}, {core: slice},
    {core: owner}).
    Round g (C units from unit g * C) goes to the S consecutive clusters g * S ... g * S + S - 1 of the work grid
    row-wise, one round each; cluster g * S + s reads K slice s, and slice 0 owns the round: it adds the others'
    partial sums and stores the result."""
    S, C = k["k_split"], k["threads"][1]
    units = k["num_units"]
    rounds = -(-units // C)
    core_set = ttnn.num_cores_to_corerangeset(rounds * S, _full_grid(k["grid"]), row_wise=True)
    cores = ttnn.corerange_to_cores(core_set, None, True)
    counts, starts, slices, owners = {}, {}, {}, {}
    for i, core in enumerate(cores):
        g, s = divmod(i, S)
        counts[core], starts[core], slices[core], owners[core] = min(C, units - g * C), g * C, s, cores[g * S]
    return core_set, counts, starts, {core: 1 for core in cores}, slices, owners


def deal(k):
    """The dealing of a call's units to clusters: the multicast or resident regime's blocks, a K split's slices,
    else whole rounds (`split_rounds`)."""
    if k["mcast"] or k["resident"]:
        return split_blocks(k)
    if k["k_split"] > 1:
        return split_slices(k)[:4]
    return split_rounds(k["num_units"], k["grid"], k["threads"][1])


def operand_roles(a, b, transpose_a=False, transpose_b=False):
    """(a, b, transpose_a, transpose_b, swapped): the operands in the roles the program gives them.

    - a vector a with a matrix b (vector_matrix): `a @ B` is `B^T @ a`, the matrix-vector product of the matrix b and
      the vector a. b is stored `[..., K, N]`, which is `B^T` stored transposed, so the program's first operand is b
      with `transpose_a = not transpose_b`, and its second the vector a (`swapped`: the program's tensor "a" is the
      caller's b). The result `[..., H, N]` of b `[..., H, K, N]` is the matrix-vector product's `[..., H, M]`.
    - the dot product (two vectors): the matrix-vector product of a, the 1 x K matrix it is stored as, and b.
    A transpose of a vector is nothing (torch's `.mT` of a rank-1 tensor is the tensor)."""
    a_vector, b_vector = len(tuple(a.shape)) == 1, len(tuple(b.shape)) == 1
    if a_vector and not b_vector:
        return b, a, not transpose_b, False, True
    return a, b, bool(transpose_a) and not a_vector, bool(transpose_b) and not b_vector, False


# The activations the compute kernel applies to the finished sum, by the name tt-metal's `activation=` takes:
# name -> (code, parameters). The code is the kernel's `activation` compile-time argument (its ACT_* constants mirror
# this table); the parameters (at most three float32 values, tt-metal's for the name: unary_op_utils.cpp) go as their
# raw bits in `act_p0..act_p2`.
_SELU_SCALE, _SELU_ALPHA = 1.0507009873554804934193349852946, 1.6732632423543772848170429916717
ACTIVATIONS = {
    None: (0, ()),
    "relu": (1, ()),
    "gelu": (2, ()),
    "silu": (3, ()),
    "relu6": (4, (6.0,)),
    "tanh": (5, ()),
    "sigmoid": (6, ()),
    "hardsigmoid": (7, ()),
    "hardtanh": (8, (-1.0, 1.0)),
    "selu": (9, (_SELU_SCALE, _SELU_ALPHA)),
    "softplus": (10, (1.0, 1.0, 20.0)),  # beta, 1 / beta, threshold
    "gelu_approx": (11, ()),
    "sigmoid_approx": (12, ()),
    "exp": (13, ()),
    "sin": (14, ()),
    "cos": (15, ()),
    "cosh": (16, ()),
    "sinh": (17, ()),
    "abs": (18, ()),
    "sign": (19, ()),
    "square": (20, ()),
    "xielu": (21, (0.8, 0.8)),  # alpha_p, alpha_n
    "alt_complex_rotate90": (22, ()),
    "hardmish": (23, ()),
    "mish": (24, ()),
    "mish_approx": (25, ()),
    "gelu_tanh": (26, ()),  # the compute kernel's own (calculate_matmul_gelu_tanh): tt-metal's does not build here
}
ACTIVATION_CODES = {name: code for name, (code, _) in ACTIVATIONS.items()}


def _float_bits(value):
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def activation_args(activation):
    """The compute kernel's compile-time arguments for one activation: its code and three parameter words."""
    code, params = ACTIVATIONS[activation]
    words = [_float_bits(v) for v in params] + [0] * (3 - len(params))
    return {"activation": code, "act_p0": words[0], "act_p1": words[1], "act_p2": words[2]}


def block_matmul_applies(k):
    """Whether a call's unit products may run as matmul_block: both input rings contiguous to the NEO (one NEO a
    cluster, or the shared and multicast regimes' ALL rings; the Quasar block unpack adds its indices to the ring
    cursor without the ring's stride), and a read as stored (the transposed-a path multiplies from its own STRIDED
    staging ring)."""
    return (k["threads"][1] == 1 or k["shared"]) and not k["staged"]


def block_matmul_wins(k, a, b):
    """Whether the default puts a call's unit products on matmul_block (BLOCK_MATMUL): where it applies, both
    operands are of a format it wins on, and the unit reuses enough tiles over its K slice."""
    sm, sn = k["sub_block_m"], k["sub_block_n"]
    saved = (sm * sn - min(sm, sn)) * (k["Kt"] // k["k_split"])
    return (
        BLOCK_MATMUL
        and block_matmul_applies(k)
        and a.dtype in BLOCK_MATMUL_DTYPES
        and b.dtype in BLOCK_MATMUL_DTYPES
        and saved >= BLOCK_MATMUL_MIN_SAVED_UNPACKS
    )


def tail_split_built(k, block_matmul, activation, out, fp32_dest_acc_en):
    """Whether a call can run each block's last round as two rounds of half-width units (sm x sn/2): the streamed b
    strip reader walks that round as 2 * num_k_blocks half chunks, the compute kernel multiplies and packs half
    units, the writer stores them. Built for the multicast regime with a stationary a and a streamed b shared on its
    two-flight loop (a second channel, a ring of STREAM_DEPTH chunks: the reader's loop that carries it), on the
    block matmul, with an even sn, no activation, no K split, a tile-layout result stored as packed."""
    if k["split"] != "mcast+stationary" or k["stationary"] != "a" or k["k_split"] != 1 or k["resident"]:
        return False
    if not block_matmul or activation is not None or k["sub_block_n"] % 2:
        return False
    if out.layout == ttnn.ROW_MAJOR_LAYOUT or widens(out, fp32_dest_acc_en):
        return False
    GM, _, _, share_b = k["mcast"]
    chunks = k["block_m_groups"] * k["block_n_groups"] * k["num_k_blocks"]  # the streamed b strip's, a cluster
    return bool(share_b and GM >= 2 and chunks >= TWO_FLIGHT_MIN_CHUNKS and k["in_buffer_depth"] >= STREAM_DEPTH)


def tail_split_applies(k, block_matmul, activation, out, fp32_dest_acc_en):
    """Whether the op runs the half-width last round (`tail_split_built`): everywhere it is built but where b's
    multicast group (GM) exceeds TAIL_SPLIT_MAX_GROUP, where b's chain binds and the split's num_k_blocks more
    chunks make the call slower."""
    if not tail_split_built(k, block_matmul, activation, out, fp32_dest_acc_en):
        return False
    if k["mcast"][0] > TAIL_SPLIT_MAX_GROUP:
        return False  # b's chain binds on a larger group
    return True


def create_program_artifacts(
    a,
    b,
    out,
    compute_config,
    *,
    transpose_a=False,
    transpose_b=False,
    activation=None,
    threads=None,
    sub_block=None,
    k_block_tiles=None,
    max_clusters=None,
    tag_threads=False,
    shared=None,
    mcast=None,
    k_split=None,
    local=None,
    round_operands=None,
    in_buffer_depth=None,
    block_matmul=None,
    row_major_tilize=None,
    stationary=None,
    tail_split=None,
    split=None,
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) for `out = op_a(a) @ op_b(b)`, op_x(x) = x transposed over its
    last two dimensions when `transpose_x`. The tensor indices map the program's tensors onto the list
    `[a, b, out]` the caller passes to `ttnn.generic_op` (a vector a swaps the roles: `operand_roles`).

    `compute_config` carries the resolved `math_fidelity` and `fp32_dest_acc_en`; `activation` is the name of the
    one activation the call applies (None, or a key of ACTIVATION_CODES). The other keyword arguments are
    host-only test knobs (never arguments of the public op): `threads`, `sub_block`, `k_block_tiles`,
    `max_clusters`, `shared`, `mcast`, `k_split`, `local` pin a regime or a block shape, `split` names the regime to
    run (a name of SPLIT_NAMES; `blocking`), `in_buffer_depth` the input rings' depth in K-chunks, `block_matmul` the
    compute kernel's matmul call (True: matmul_block where `block_matmul_applies`, False: matmul_tiles; None:
    `block_matmul_wins`); `round_operands` forces (True) or forbids (False) the readers' rounding of float32 operands
    under a 16-bit DEST (`rounds_to_nearest`); `tag_threads` makes odd NEOs issue every matmul twice, so a test can
    see which NEO computed which unit; `tail_split` forces (True, where it is built) or forbids (False) the
    half-width last round (None: `tail_split_applies`)."""
    fp32_dest_acc_en = bool(compute_config.fp32_dest_acc_en)
    a, b, transpose_a, transpose_b, swapped = operand_roles(a, b, transpose_a, transpose_b)
    k = blocking(
        a,
        b,
        out,
        fp32_dest_acc_en,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        activation=activation,
        threads=threads,
        sub_block=sub_block,
        k_block_tiles=k_block_tiles,
        max_clusters=max_clusters,
        shared=shared,
        mcast=mcast,
        k_split=k_split,
        local=local,
        round_operands=round_operands,
        in_buffer_depth=in_buffer_depth,
        row_major_tilize=row_major_tilize,
        split=split,
        stationary=stationary,
    )
    R, C, W = k["threads"]
    sm, sn, kb = k["sub_block_m"], k["sub_block_n"], k["k_block_tiles"]
    rm, rn, is_shared = k["round_m"], k["round_n"], k["shared"]
    if block_matmul and not block_matmul_applies(k):
        raise ValueError(
            "block_matmul needs contiguous input rings (one NEO a cluster, or shared strips) and a read " "as stored"
        )
    use_block_matmul = block_matmul_wins(k, a, b) if block_matmul is None else bool(block_matmul)
    if tail_split and not tail_split_built(k, use_block_matmul, activation, out, fp32_dest_acc_en):
        raise ValueError(
            "tail_split needs the multicast regime with a stationary a and a streamed b on its two-flight "
            "loop, the block matmul, an even sub_block_n, no activation and a result stored as packed"
        )
    use_tail = (
        tail_split_applies(k, use_block_matmul, activation, out, fp32_dest_acc_en)
        if tail_split is None
        else bool(tail_split)
    )
    S = k["k_split"]
    split = S > 1
    if split:
        core_set, counts, starts, rounds, slices, owners = split_slices(k)
    else:
        core_set, counts, starts, rounds = deal(k)
        slices, owners = {core: 0 for core in counts}, None
    # The multicast regime: one strip reader kernel per operand, one thread each (a multicast channel serves one
    # thread), so each input ring has a single producer; shared: R reader threads, one region each; per-NEO: a slice
    # per NEO.
    is_mcast = k["mcast"] is not None

    # A STRIDED ring is sliced into one sub-ring per NEO: capacities are counted per NEO and multiplied by C. The
    # shared regime's input rings are STRIDED -> ALL: one contiguous region per reader (num_entries / R each), every
    # NEO sees all.
    def ring(name, tensor, entries_per_slice, slices=C, entry_tiles=1):
        return E.DataflowBufferSpec(
            unique_id=name,
            entry_size=entry_tiles * operand_page_bytes(tensor),
            num_entries=entries_per_slice * slices,
            data_format_metadata=tensor.dtype,
        )

    # matrix_vector: in0 holds the vector's row tiles (b's format), in1 a's tiles (geometry()).
    vector = k["form"] == "matrix_vector"
    in0_source, in1_source = (b, a) if vector else (a, b)
    # A K-chunk of a (rows x kb tiles) and of b (kb x cols): one NEO's unit in the per-NEO regime, the round's union
    # strips in the shared one.
    a_rows, b_cols, in_slices = rm * sm, rn * sn, (1 if is_mcast else R if is_shared else C)
    # A resident operand's ring is its tensor's L1 shard on this cluster (zero copy: no read at all), which the
    # reader credits once and the NEO indexes for every unit of the cluster's block.
    resident = k["resident"]

    def in_ring(name, source, param, entries, entry_tiles=1):
        if param in resident:
            return dfb_spec_from_sharded_tensor(name, source, borrowed_from=param)
        return ring(name, source, entries, in_slices, entry_tiles)

    # STAGE_TILIZE: the ring holds the operand's rows, one entry a tile row of the NEO's chunk (a's
    # 32 rows x kb tiles, b's 32 rows x sn tiles), contiguous as the tilize unpack reads it whatever the dealing; the
    # same bytes as the chunk's tiles.
    tilize0, tilize1 = k["stage_in0"] == STAGE_TILIZE, k["stage_in1"] == STAGE_TILIZE
    # A stationary strip's ring holds the block's whole strip, num_k_blocks chunks of
    # (block_m_groups * a_rows) x kb tiles of a (or kb x (block_n_groups * b_cols) of b) back to back, each laid out
    # as a streamed chunk is; the strip reader fills it once and the NEOs pop it after the block's last round.
    stat = k["stationary"]
    strip_tiles = {
        "a": k["block_m_groups"] * a_rows * k["Kt"] if stat == "a" else 0,
        "b": k["block_n_groups"] * b_cols * k["Kt"] if stat == "b" else 0,
    }
    # A stationary a strip over two rings (`stationary_split`): K-chunks [0, lo) in in0_tiles, the rest in in0_hi.
    lo = k["stationary_split"]
    lo_tiles = lo * strip_tiles["a"] // k["num_k_blocks"]
    dfbs = [
        in_ring(
            "in0_tiles",
            in0_source,
            "a",
            lo_tiles or strip_tiles["a"] or k["in_buffer_depth"] * a_rows * (1 if tilize0 else kb),
            kb if tilize0 else 1,
        ),
        *([in_ring("in0_hi", in0_source, "a", strip_tiles["a"] - lo_tiles)] if lo else []),
        in_ring(
            "in1_tiles",
            in1_source,
            "b",
            strip_tiles["b"] or k["in_buffer_depth"] * kb * (1 if tilize1 else b_cols),
            b_cols if tilize1 else 1,
        ),
    ]
    # The out ring: tiles of the result, or (a row-major result) one entry per tile row of a unit,
    # sn tiles wide, which the packer fills untilized. The same bytes either way.
    # A float32 result under a 16-bit DEST: a bfloat16 out ring the writer widens (`widens`).
    untilize_out = out.layout == ttnn.ROW_MAJOR_LAYOUT
    widen = widens(out, fp32_dest_acc_en)
    out_format = out_ring_dtype(out, fp32_dest_acc_en)
    if untilize_out:
        dfbs.append(
            E.DataflowBufferSpec(
                unique_id="out_tiles",
                entry_size=sn * out_tile_size(out, fp32_dest_acc_en),
                num_entries=OUT_BUFFER_DEPTH * sm * C,
                data_format_metadata=out_format,
            )
        )
    elif "out" in resident:
        # A resident result: its own shard, into which the NEO packs its block in page order; nothing is stored.
        dfbs.append(dfb_spec_from_sharded_tensor("out_tiles", out, borrowed_from="out"))
    elif widen:
        dfbs.append(
            E.DataflowBufferSpec(
                unique_id="out_tiles",
                entry_size=out_tile_size(out, fp32_dest_acc_en),
                num_entries=OUT_BUFFER_DEPTH * sm * sn * C,
                data_format_metadata=out_format,
            )
        )
    else:
        dfbs.append(ring("out_tiles", out, OUT_BUFFER_DEPTH * sm * sn))
    # Staged operands (`blocking`, "staged": transpose_a on a matrix product, an MXFP4 operand converted): the compute
    # kernel's own rings, one slice per NEO. A NEO packs its sm x kb staged tiles of a / kb x sn of b of a chunk and
    # then multiplies them, so one chunk is the whole slice; it spills the unit's partial sums between K-chunks (only
    # when there are several).
    staged = k["staged"]
    spills = staged and k["num_k_blocks"] > 1
    own_rings = []
    if k["stage_in0"]:
        own_rings.append(("a_staged", staged_dtype(in0_source, fp32_dest_acc_en), sm * kb))
    if k["stage_in1"]:
        own_rings.append(("b_staged", staged_dtype(in1_source, fp32_dest_acc_en), kb * sn))
    if spills:
        own_rings.append(("partial_sums", partial_dtype(fp32_dest_acc_en), sm * sn))
    dfbs += [
        E.DataflowBufferSpec(
            unique_id=name, entry_size=ttnn.tile_size(dtype), num_entries=entries * C, data_format_metadata=dtype
        )
        for name, dtype, entries in own_rings
    ]
    # A K split: a sender NEO packs its partial unit into `partial_out` (DEST's width: lossless), which its writer
    # sends into the owner's `partials_in`, S - 1 units a NEO, each sender's at the slot of its slice. Every cluster
    # has both rings at the same addresses (one program), so a sender writes the slots its own ring has; the owner's
    # writer posts them to its NEOs once the semaphore `split_arrived` counts every sender's NEOs.
    split_rings = [("partial_out", sm * sn), ("partials_in", (S - 1) * sm * sn)] if split else []
    dfbs += [
        E.DataflowBufferSpec(
            unique_id=name,
            entry_size=ttnn.tile_size(partial_dtype(fp32_dest_acc_en)),
            num_entries=entries * C,
            data_format_metadata=partial_dtype(fp32_dest_acc_en),
        )
        for name, entries in split_rings
    ]
    tensor_parameters = [E.TensorParameter(unique_id=n, spec=t.spec) for n, t in (("a", a), ("b", b), ("out", out))]

    plan = {"reader_threads": R, "compute_threads": C, "writer_threads": W}
    blocks = {
        "sub_block_m": sm,
        "sub_block_n": sn,
        "k_block_tiles": kb,
        "num_k_blocks": k["num_k_blocks"],
        # The shared regime: a round covers round_m x round_n units whose NEOs share its strips (1 x 1 and 0:
        # per-NEO).
        "round_m": rm,
        "round_n": rn,
        "shared": int(is_shared),
    }
    # Rounds dealt in blocks of block_m_groups x block_n_groups (the multicast regime: a cluster's block; otherwise
    # an image).
    block_map = {"block_m_groups": k["block_m_groups"], "block_n_groups": k["block_n_groups"]}
    # Unit -> tile coordinates (M-blocks fastest, then N-blocks, then the image), shared by reader and writer.
    unit_map = {
        "m_blocks": k["Mt"] // sm,
        "n_blocks": k["Nt"] // sn,
        "Mt": k["Mt"],
        "Kt": k["Kt"],
        "Nt": k["Nt"],
        # b holds one matrix for every image of a (broadcast_b, folded into M) or one per image.
        "b_image_tiles": k["b_image_tiles"],
    }
    # Where the readers find a's tiles: as stored ([..., M, K]) or transposed ([..., K, M]), a_mt M tiles per matrix
    # of a (the product's M folds a's images when b holds one matrix).
    # Where they find b's: as stored ([..., K, N]) or transposed ([..., N, K]: the matmul unpacker transposes the
    # tile).
    a_map = {"transpose_a": int(k["transpose_a"]), "a_mt": k["a_mt"], "transpose_b": int(k["transpose_b"])}
    # Rings the reader fills itself (explicit sync): in0 when it builds the vector's row tiles (H > 1), both when
    # the last K tile's padding must be zeroed before the matmul sees it (padding adds nothing to a sum), and each
    # whose float32 tiles it rounds to nearest under a 16-bit DEST (`rounds_to_nearest`).
    masks_k = k["k_tail"] != 0
    round_in0, round_in1 = (
        rounds_to_nearest(t, fp32_dest_acc_en, activation, round_operands) for t in (in0_source, in1_source)
    )
    # A row-major operand's tiles are gathered from its rows: both rings, as the two share a layout.
    gathers = a.layout != ttnn.TILE_LAYOUT
    explicit_rings = [
        name
        for name, explicit in (
            ("in0_tiles", (vector and k["mv_rows"] > 1) or masks_k or round_in0 or gathers),
            ("in1_tiles", masks_k or round_in1 or gathers),
        )
        if explicit
    ]
    # A resident ring is credited by the reader itself (reserve / push over the whole shard): explicit sync.
    credited_rings = [name for name, param in (("in0_tiles", "a"), ("in1_tiles", "b")) if param in resident]
    # The tiles of each resident shard (0: the ring is streamed), and the tiles of a row of b's shard (in1's row).
    resident_tiles = {
        f"{name}_resident": (dfbs[i].num_entries if param in resident else 0)
        for i, (name, param) in enumerate((("in0", "a"), ("in1", "b"), ("out", "out")))
    }
    residency = {**resident_tiles, "in1_row_tiles": k["Nt"] // k["resident_grid"][1] if resident else 0}
    operand_layout = {
        "in0_explicit": int("in0_tiles" in explicit_rings),
        "in1_explicit": int("in1_tiles" in explicit_rings),
        "k_tail": k["k_tail"],
        "a_kt": k["a_kt"],
        "a_mt": k["a_mt"],
        "mv_rows": k["mv_rows"],
        "mv_height": k["mv_height"],
        # Bits per element and header bytes of the tiles the reader edits (0, 0: it edits none).
        **{
            f"{ring}_{field}": value
            for ring, source in (("in0", in0_source), ("in1", in1_source))
            for field, value in zip(
                ("elem_bits", "header_bytes"), _element_layout(source) if f"{ring}_tiles" in explicit_rings else (0, 0)
            )
        },
        # Whether the reader rounds the ring's float32 tiles to nearest bfloat16 (`rounds_to_nearest`).
        "in0_round": int(round_in0),
        "in1_round": int(round_in1),
        # STAGE_TILIZE: the ring takes the operand's rows, a tile row of the chunk an entry (the NEO tilizes it).
        "in0_tilize": int(tilize0),
        "in1_tilize": int(tilize1),
        # A row-major operand's stored tiles, gathered from its rows (`row_major_gather`).
        **{
            f"{ring}_{field}": value
            for ring, source in (("in0", in0_source), ("in1", in1_source))
            for field, value in row_major_gather(source).items()
        },
    }
    dm_schema = E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units", "first_unit"])
    # A K split: the first K tile of the cluster's slice (only on the split's path: SPLIT_K).
    reader_schema = E.KernelSpec.RuntimeArgSchema(
        runtime_arg_names=["num_units", "first_unit", *(["k_begin"] if split else [])]
    )
    split_ct = {"k_split": S}

    if is_mcast:
        # The multicast regime: one strip reader per operand (matmul_reader_mcast.cpp), each the single producer of
        # its ring, which it fills with explicit sync (a multicast lands without the DM0 handler's credit).
        readers = [
            E.KernelSpec(
                unique_id=f"reader_{name}",
                source=str(KERNEL_DIR / "matmul_reader_mcast.cpp"),
                hw_config=_dm_config(
                    E.create_reader_datamovement_config, [ring_name, *(["in0_hi"] if lo and name == "a" else [])]
                ),
                num_threads=1,
                dfb_bindings=[
                    E.producer_of(ring_name, "strip"),
                    *([E.producer_of("in0_hi", "strip_hi")] if lo and name == "a" else []),
                ],
                tensor_bindings=[E.TensorBinding(tensor_parameter_name=name, accessor_name="src")],
                compile_time_args={
                    **plan,
                    **blocks,
                    **unit_map,
                    **block_map,
                    **a_map,
                    "operand": operand,
                    # a stationary strip: read and multicast once, for every round
                    "stationary": int(stat == name),
                },
                runtime_arg_schema=dm_schema,
                # The kernel's channel: names of one multicast are unique in a program, so each reader has its own.
                compiler_options=E.KernelSpec.CompilerOptions(
                    defines={
                        "STRIP": _strip_channel(name),
                        **({"STRIP_HI": str(lo)} if lo and name == "a" else {}),
                        **({"TAIL_SPLIT": "1"} if use_tail and name == "b" else {}),
                    }
                ),
            )
            for operand, (name, ring_name) in enumerate((("a", "in0_tiles"), ("b", "in1_tiles")))
        ]
    else:
        readers = [
            E.KernelSpec(
                unique_id="reader",
                source=str(KERNEL_DIR / "matmul_reader.cpp"),
                hw_config=_dm_config(E.create_reader_datamovement_config, explicit_rings + credited_rings),
                num_threads=R,
                dfb_bindings=[E.producer_of("in0_tiles", "in0_tiles"), E.producer_of("in1_tiles", "in1_tiles")],
                tensor_bindings=[
                    E.TensorBinding(tensor_parameter_name="a", accessor_name="a"),
                    E.TensorBinding(tensor_parameter_name="b", accessor_name="b"),
                ],
                compile_time_args={
                    **plan,
                    **blocks,
                    **unit_map,
                    **block_map,
                    **operand_layout,
                    **a_map,
                    **residency,
                    **image_map_args(k),
                },
                runtime_arg_schema=reader_schema,
                # B_FIRST: in1 streams from DRAM and in0 is read from L1, so a chunk's in1 reads go out first; in0
                # first, the DRAM waits at the call's start while every reader issues its first chunk's in0 tiles.
                compiler_options=E.KernelSpec.CompilerOptions(
                    defines={
                        **({"SPLIT_K": "1"} if split else {}),
                        **(
                            {"B_FIRST": "1"}
                            if dram_weights((in1_source,))[0] and not dram_weights((in0_source,))[0]
                            else {}
                        ),
                    }
                ),
            )
        ]
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "matmul_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(
            fpu_math_fidelity=compute_config.math_fidelity,
            enable_32_bit_dest=fp32_dest_acc_en,
            unpack_modes=compute_unpack_modes(dfbs, fp32_dest_acc_en),
        ),
        num_threads=C,
        dfb_bindings=[
            (E.all_consumer_of if is_shared else E.consumer_of)("in0_tiles", "in0_tiles"),
            *([E.all_consumer_of("in0_hi", "in0_hi")] if lo else []),
            (E.all_consumer_of if is_shared else E.consumer_of)("in1_tiles", "in1_tiles"),
            E.producer_of("out_tiles", "out_tiles"),
            # The kernel's own rings (staged operands, spilled sums): the same ring on both sides, one slice per NEO.
            *[bind(name, name) for name, _, _ in own_rings for bind in (E.producer_of, E.consumer_of)],
            # A K split: a sender's partial out, an owner's partials in.
            *(
                [E.producer_of("partial_out", "partial_out"), E.consumer_of("partials_in", "partials_in")]
                if split
                else []
            ),
        ],
        compile_time_args={
            **plan,
            **blocks,
            **split_ct,
            **residency,
            "Kt": k["Kt"],
            # the tiles of a stationary strip in in0 / in1 (0: streamed)
            "in0_stationary": strip_tiles["a"],
            "in1_stationary": strip_tiles["b"],
            "block_m_groups": k["block_m_groups"],
            "dest_limit": dest_tiles(fp32_dest_acc_en),
            "tag_threads": int(bool(tag_threads)),
            # matrix_vector: a's tiles are in1 (SrcA), transposed by the matmul unpacker, unless a is
            # stored transposed, when its tile is already the one the product needs; a matrix
            # product: b's stored tile (n, k) when b is transposed.
            "transpose_in1": int(not k["transpose_a"] if vector else k["transpose_b"]),
            # STAGE_*: how each operand is staged before the matmul (STAGED).
            "stage_in0": k["stage_in0"],
            "stage_in1": k["stage_in1"],
            **activation_args(activation),
        },
        # A K split: `owner` is 1 on the cluster that adds a round's partial sums and stores the result.
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["num_rounds", *(["owner"] if split else [])]
        ),
        # The rings exist only on the staged / K-split paths, so the kernel names them under these defines;
        # BLOCK_MATMUL selects matmul_block and leaves the per-tile kernel unchanged without it.
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={
                **({"STAGED": "1"} if staged else {}),
                **({"STAGED_A": "1"} if k["stage_in0"] else {}),
                **({"STAGED_B": "1"} if k["stage_in1"] else {}),
                **({"SPILL_PARTIAL_SUMS": "1"} if spills else {}),
                **({"SPLIT_K": "1"} if split else {}),
                **({"UNTILIZE_OUT": "1"} if untilize_out else {}),
                **({"BLOCK_MATMUL": "1"} if use_block_matmul else {}),
                **({"IN0_HI": str(lo)} if lo else {}),
                **({"TAIL_SPLIT": "1"} if use_tail else {}),
            }
        ),
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "matmul_writer.cpp"),
        # The writer keeps every ring's credits itself (explicit sync). A K split's partial rings: its entries cross
        # to another cluster's L1, and the owner's are filled by other clusters' writes. The out ring: a row-major
        # result's entry is stored by many row transfers, a resident result's ring is retired over the whole shard
        # (wait / pop), a widened result's entry is copied into the scratchpad and stored from there, and the tile
        # stores pop on `sent`.
        hw_config=_dm_config(E.create_writer_datamovement_config, [name for name, _ in split_rings] + ["out_tiles"]),
        num_threads=W,
        dfb_bindings=[
            E.consumer_of("out_tiles", "out_tiles"),
            *(
                [E.consumer_of("partial_out", "partial_out"), E.producer_of("partials_in", "partials_in")]
                if split
                else []
            ),
        ],
        semaphore_bindings=(
            [E.SemaphoreBinding(semaphore_spec_name="split_arrived", accessor_name="split_arrived")] if split else []
        ),
        scratchpad_bindings=(
            [E.ScratchpadBinding(scratchpad_spec_name="widened", accessor_name="widened")] if widen else []
        ),
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="out")],
        compile_time_args={
            **plan,
            "sub_block_m": sm,
            "sub_block_n": sn,
            "round_m": rm,
            "round_n": rn,
            **unit_map,
            "widen_slots": WIDEN_SLOTS,
            **block_map,
            **split_ct,
            "out_resident": residency["out_resident"],
            **(row_major_geometry(out) if untilize_out else {}),
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["num_units", "first_unit", *(["owner", "owner_x", "owner_y", "slice"] if split else [])]
        ),
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={
                **({"SPLIT_K": "1"} if split else {}),
                **({"UNTILIZE_OUT": "1"} if untilize_out else {}),
                **({"WIDEN_OUT": "1"} if widen else {}),
                **({"TAIL_SPLIT": "1"} if use_tail else {}),
                # OUT_POSTED: a result interleaved in DRAM is stored posted on VC 1, each hart's last round acked as the
                # fence (matmul_writer.cpp); an L1 result's banks are cores the last round need not reach.
                **(
                    {"OUT_POSTED": "1"}
                    if (
                        out.memory_config().buffer_type == ttnn.BufferType.DRAM and not out.memory_config().is_sharded()
                    )
                    else {}
                ),
            }
        ),
    )
    kernels = [*readers, compute, writer]
    spec = E.ProgramSpec(
        name="matmul",
        kernels=kernels,
        dataflow_buffers=dfbs,
        semaphores=[E.SemaphoreSpec(unique_id="split_arrived", target_nodes=core_set)] if split else [],
        scratchpads=(
            [E.ScratchpadSpec(unique_id="widened", size_per_node=widen_scratch_bytes(out, fp32_dest_acc_en, W, sn))]
            if widen
            else []
        ),
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=[kn.unique_id for kn in kernels], target_nodes=core_set)],
    )
    dm_args = {"num_units": counts, "first_unit": starts}
    reader_args = {
        **dm_args,
        **({"k_begin": {core: s * (k["Kt"] // S) for core, s in slices.items()}} if split else {}),
    }
    compute_args = {"num_rounds": rounds}
    writer_args = dict(dm_args)
    if split:
        device = a.device()
        where = {core: device.worker_core_from_logical_core(owner) for core, owner in owners.items()}
        compute_args["owner"] = {core: int(s == 0) for core, s in slices.items()}
        writer_args.update(
            {
                "owner": compute_args["owner"],
                "slice": slices,
                "owner_x": {core: w.x for core, w in where.items()},
                "owner_y": {core: w.y for core, w in where.items()},
            }
        )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            *[
                E.KernelRunArgs(kernel=r.unique_id, runtime_arg_values=dm_args if is_mcast else reader_args)
                for r in readers
            ],
            E.KernelRunArgs(kernel="compute", runtime_arg_values=compute_args),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=writer_args),
        ]
    )
    if is_mcast:
        _attach_strip_channels(spec, run_args, a.device(), core_set, k["mcast"])
    return spec, run_args, {"a": int(swapped), "b": int(not swapped), "out": 2}


def create_zero_fill_artifacts(out, max_clusters=None):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of the program that makes a result of zeros (an operand with a
    dimension of 0 where the result still has elements, i.e. K = 0): the result's tile pages dealt over the work
    grid row-wise, each cluster zeroing one tile of its scratchpad with the iDMA and storing it to every page of its
    range through the result's accessor (any placement). One writer thread per cluster: the op is a pure store,
    bound by data movement. The tensor indices map onto `[out]`."""
    padded = tuple(int(d) for d in out.padded_shape)
    if out.layout == ttnn.TILE_LAYOUT:
        num_pages = math.prod(padded) // (32 * 32)
    else:  # a row-major result (row-major operands): its rows' pages
        num_pages = math.prod(padded[:-1]) * row_major_geometry(out)["pages_per_row"]
    grid, _ = work_grid(out.device(), max_clusters)
    _, core_set, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(grid, num_pages, row_wise=True)
    counts, starts, start = {}, {}, 0
    for group, per_core in ((group_1, per_core_1), (group_2, per_core_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            counts[core], starts[core] = per_core, start
            start += per_core
    writer = E.KernelSpec(
        unique_id="zero_fill",
        source=str(KERNEL_DIR / "matmul_zero_fill.cpp"),
        hw_config=E.create_writer_datamovement_config(),
        num_threads=1,
        scratchpad_bindings=[E.ScratchpadBinding(scratchpad_spec_name="zero_tile", accessor_name="zero_tile")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="out")],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_pages", "first_page"]),
    )
    spec = E.ProgramSpec(
        name="matmul_zeros",
        kernels=[writer],
        scratchpads=[E.ScratchpadSpec(unique_id="zero_tile", size_per_node=out.buffer_page_size())],
        tensor_parameters=[E.TensorParameter(unique_id="out", spec=out.spec)],
        work_units=[E.WorkUnitSpec(name="main", kernels=["zero_fill"], target_nodes=core_set)],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="zero_fill", runtime_arg_values={"num_pages": counts, "first_page": starts})
        ]
    )
    return spec, run_args, {"out": 0}


def _strip_channel(operand_name):
    return f"strip_{operand_name}"


def strip_groups(clusters, grid_x=None):
    """The multicast regime's two channels over the first GM * GN clusters row-wise (cluster i owns block
    (i % GM, i // GM)):
    {reader: (receiver order, group size) or None}. a's rows are shared by the GN clusters of one M block (a grid
    column when GM is the grid's width, every cluster when GM = 1), b's columns by the GM clusters of one N block (a
    run of GM clusters of a grid row, or every cluster). On a transposed layout (`transposed_layout`; cluster
    (x, y) owns block (y, x)) a's rows are shared by a grid row and b's columns by a grid column. A strip read by every
    cluster itself gets no channel."""
    GM, GN, share_a, share_b = clusters
    order = ttnn.McastCoreOrder
    if grid_x is not None and transposed_layout(GM, GN, grid_x):
        return {
            "reader_a": (order.RowMajor, GN) if share_a else None,
            "reader_b": (order.ColumnMajor, GM) if share_b else None,
        }
    return {
        "reader_a": (order.RowMajor if GM == 1 else order.ColumnMajor, GN) if share_a else None,
        "reader_b": (order.RowMajor, GM) if share_b else None,
    }


def _attach_strip_channels(spec, run_args, device, core_set, clusters):
    """Each strip reader's multicast channel (`strip`): rotating senders over its group, so chunk c of a strip is
    injected by member c % group (the reads from DRAM spread over every cluster of the group). Every chunk waits for
    the members' "slot free" acks (the handshake): a ring that never reuses a slot gains nothing from skipping it
    with one chunk, and the counter signal that would skip it for more chunks rides on a multicast atomic the
    simulator does not model. A strip of at least TWO_FLIGHT_MIN_CHUNKS chunks a cluster gets a second channel,
    `<strip>_odd`, for its odd chunks (two chunks in flight); every other reader gets that channel absent, and runs
    the one-flight loop."""
    config = ttnn.McastConfig()
    senders = ttnn.McastRotatingSenderConfig()
    for reader, group in strip_groups(clusters, device.compute_with_storage_grid_size().x).items():
        prefix = _strip_channel(reader[len("reader_") :])
        odd = prefix + "_odd"  # the kernel's STRIP_ODD
        if group is None:
            attach_absent_mcast(spec, prefix, [reader])
            attach_absent_mcast(spec, odd, [reader])
            continue
        order, size = group
        channel = ttnn.Mcast(device, config, core_set, size, senders, order)
        attach_mcast(channel, spec, run_args, prefix, [reader], config.noc)
        # Odd chunks on a second channel, so two chunks of the strip are in flight at once.
        if size >= 2 and strip_chunks(spec, reader) >= TWO_FLIGHT_MIN_CHUNKS:
            odd_channel = ttnn.Mcast(device, config, core_set, size, senders, order)
            attach_mcast(odd_channel, spec, run_args, odd, [reader], config.noc)
        else:
            attach_absent_mcast(spec, odd, [reader])


def strip_chunks(spec, reader):
    """Chunks one cluster's strip reader walks: num_k_blocks for each round of its block (one round: stationary)."""
    ct = next(k for k in spec.kernels if k.unique_id == reader).compile_time_args
    rounds = 1 if ct["stationary"] else ct["block_m_groups"] * ct["block_n_groups"]
    return rounds * ct["num_k_blocks"]


def _dm_config(make, explicit_rings):
    """A data-movement hardware config with `explicit_rings` opted out of implicit sync (the kernel keeps their
    credits itself: reserve / push)."""
    hw = make()
    if explicit_rings:
        hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(disable_dfb_implicit_sync_for=explicit_rings)
    return hw


# Bits per stored element of each MX block format (Quasar's eight): a tile is its 32 shared
# scales (one byte per 32 consecutive elements in face order, padded to the L1 alignment) followed by the elements,
# packed LSB first (tt_metal/impl/data_format/mx_tile_pack.hpp). An element of all-zero bits is zero whatever its
# block's scale, so the reader zeroes K padding in place as for bfloat16 / float32, by bits instead of bytes.
MX_ELEMENT_BITS = {
    ttnn.mxfp8_e4m3: 8,
    ttnn.mxfp8_e5m2: 8,
    ttnn.mxfp6_e2m3: 8,
    ttnn.mxfp6_e3m2: 8,
    ttnn.mxint8: 8,
    ttnn.mxfp4: 4,
    ttnn.mxint4: 4,
    ttnn.mxint2: 2,
}


def _element_layout(tensor):
    """(bits per element, bytes before the first element) of a tile-layout tensor whose tile the reader edits in L1
    (four 16 x 16 faces, rows contiguous): (16, 0) for bfloat16, (32, 0) for float32, and for an MX format its
    element width and the scale header (the page less the elements: 32 bytes for a 32 x 32 tile)."""
    page = operand_page_bytes(tensor)
    if tensor.dtype in (ttnn.bfloat16, ttnn.float32):
        bits = page * 8 // (32 * 32)
    elif tensor.dtype in MX_ELEMENT_BITS:
        bits = MX_ELEMENT_BITS[tensor.dtype]
    else:
        raise ValueError(f"matmul: the reader cannot edit a {tensor.dtype} tile (K padding, a vector operand)")
    header = page - 32 * 32 * bits // 8
    if header < 0 or (tensor.dtype not in MX_ELEMENT_BITS and header != 0):
        raise ValueError(f"matmul: a {tensor.dtype} page of {page} bytes is not a 32 x 32 tile the reader can edit")
    return bits, header


def unit_owners(a, b, out, fp32_dest_acc_en, **knobs):
    """{unit: NEO} for a call (tests): which NEO of its cluster computes each real unit."""
    k = blocking(a, b, out, fp32_dest_acc_en, **knobs)
    C = k["threads"][1]
    _, counts, starts, _ = deal(k)
    return k, {starts[c] + i: i % C for c in counts for i in range(counts[c])}
