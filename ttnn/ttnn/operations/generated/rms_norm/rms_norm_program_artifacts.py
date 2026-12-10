# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts for rms_norm: the regimes `rows-resident`, `rows-streamed`, `sharded-width`,
`sharded-block` and `width-split-combine`.

Work unit: a tile-row (Wt tiles: 32 rows of the input, the whole reduced axis). Rows are independent, so they
are spread over the grid: whole rounds of C units go to the clusters (`split_rows`), and inside a cluster NEO t
owns local units t, t+C, ... (rms_norm_rows.hpp, shared by the three kernels). A unit is ROWS_PER_UNIT
tile-rows.

Thread plan: THREAD_PLAN[bound] = (R readers, C NEOs, W writers) per cluster plus one weight-reader thread, chosen per
call by `select_plan()` from where the call's bytes are (DRAM: data-movement-bound; L1: compute-bound) and the row
width, and clamped to the work there is (clusters are filled first, then NEOs).

Rings: STRIDED rings count their capacity per NEO and allocate `entries_per_neo * C`; the two
ALL rings (gamma, reduce scaler) are produced by the single weight-reader thread and seen whole by every NEO,
so their capacity is absolute.

`sharded-width` (a width-sharded L1 input): the shard is the per-core block. `x_tiles` and `out_tiles` are
borrowed from the input's and the output's shards (zero copy, no NoC traffic for the activation). Every core of
the shard grid (the combine group, G cores) packs a partial Σx² tile per tile-row of its column slice; the
`combine` kernel writes it into the group's first core (the combiner), whose compute reduces the G partials
along the row and computes rinv, which the combiner's `combine` kernel writes back into every core's `gather` ring
(the last entry of the row's slot; the mechanism is parameterized by the group and the slice width, not by the
shard).

`sharded-block` (a block-sharded L1 input) is the same regime ("sharded") with one combine group per
row block of the shard grid: the cores holding the same tile-rows, in slice order (`shard_groups`). Width sharding is
its one-row-block case.

`width-split-combine` (regime "split": an interleaved input of few wide tile-rows): the same kernels'
sharded path, one combine group of G cores per tile-row, each core's column slice a logical shard read and written
through the tensors' accessors into allocated x / out rings (`select_split_blocking`).
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path

import ttnn

from .rms_norm_mcast import attach_mcast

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


# ---- knobs: each defined once, everything else derives from them ----
# The thread plan (R readers, C NEOs, W writers) per cluster, by the bound of the call (`plan_bound`):
#   "compute"  the input and the output in L1: the NEOs bind, so every NEO, two readers and two writers.
#   "dram"     the input or the output in DRAM (2 channels): the bytes bind, and every reader or writer hart
#              past the first makes the stream slower. One hart each; two NEOs halve the per-row statistic overhead
#              (reduce, rsqrt) where it is not small beside the row's bytes, see DRAM_FILL_RATIO.
THREAD_PLAN = {"compute": (2, 4, 2), "dram": (1, 2, 1)}
THREAD_PLAN_ENV = "TTNN_QSR_RMS_NORM_THREADS"  # "R,C,W": an override for experiments, every bound (clamped to the work)
# "dram": C halves while Wt >= DRAM_FILL_RATIO * n * 2 / C (n: tile-rows per cluster). C NEOs fed by one reader in
# strict rotation hold C rows of Wt tiles back before the first write (a fill that grows with C * Wt), and save
# (C - 1) / C of the n per-row statistic passes: two NEOs pay while Wt < 3 n.
DRAM_FILL_RATIO = 3
WEIGHT_READER_THREADS = 1  # producer of the ALL rings: an ALL ring takes one producer thread
# The residual path's read plan: harts of a reader kernel of the residual's own (`res_reader`, the reader source with
# RMS_NORM_RES_READER), issuing beside the x reader instead of between its reads. 0: the x reader reads both (each x
# page, then its residual page). Clamped by `res_reader_threads` to the free harts and to a divisor of C. In DRAM it
# pays while the reads' issue binds (part of the grid engaged) and not once the grid fills the 2 channels:
# RES_READER_DRAM_MAX_FILL.
RES_READER_THREADS = 1
RES_READER_DRAM_MAX_FILL = 0.75  # DRAM: the residual's own reader only while at most this share of the grid is engaged
ROWS_PER_UNIT = 1  # tile-rows per NEO per round (the unit dealt)
X_ROWS_IN_FLIGHT = 1  # resident regime: rows per NEO in x_tiles (2 would prefetch the next row)
# X_ROWS_IN_FLIGHT at 2 paid on one DRAM shape under a one-NEO plan and cost on the others tried: on the DRAM path the
# prefetch competes with the other clusters' writes for the 2 channels; from L1 the NEOs bind. Left at 1.
X_STREAM_DEPTH_BLOCKS = 2  # streamed regime: blocks of k per NEO in x_tiles (double buffer)
# A resident row is popped after its last x * gamma block instead of after the * rinv pass, so the reader lands the next
# row under that pass (`x_early_release`). Gated to a weight, one NEO per cluster and more than one row: with two NEOs
# the one reader in rotation waits on the other NEO, and with one row a NEO there is nothing to land.
X_EARLY_RELEASE = True
# The x + residual ring depth: rows-resident with a residual, x_tiles and res_tiles only stream into the add_residual
# block (xsum holds the row), so their depth is free of k: `res_stream_tiles()` entries per NEO in each,
# RES_STREAM_DEPTH_WINDOWS DEST windows of the add (below; 0 keeps X_STREAM_DEPTH_BLOCKS blocks of k). A shallow stream
# also keeps the reads of the next row from queueing ahead of this row's writes in DRAM.
# RES_ADD_DEST_BLOCK_TILES: tiles per DEST window in the add_residual block (rows-resident and split; one acquire /
# commit / release and one wait / pop / reserve / push per window, as NORM_DEST_BLOCK_TILES for the normalize passes); 1
# is the per-tile form. Each stream ring then holds RES_STREAM_DEPTH_WINDOWS windows per NEO (`res_stream_tiles`).
RES_ADD_DEST_BLOCK_TILES = 4
RES_STREAM_DEPTH_WINDOWS = 2
XGAMMA_DEPTH_BLOCKS = 1  # x*gamma held whole between two sequential helpers
OUT_DEPTH_BLOCKS = 2  # blocks of k per NEO in out_tiles (compute <-> writer double buffer)
STAT_TILES = 1  # sq_acc / row_sumsq / rinv: one tile per row per NEO
# The overlap cap on the normalize block k: with a whole row as one block the writer waits for the row's whole x*gamma
# block before its first tile. With the DEST window below (fewer per-tile handshakes make a block cheaper) a block of 8
# tiles is the fastest on wide rows; Wt <= 8 is not affected.
NORM_BLOCK_TILES_MAX = 8
# Tiles per DEST window (one acquire / commit / release, one reserve / push) in the normalize passes (x * gamma,
# * rinv, + beta), rows path only (`norm_dest_block`); 1 is the per-tile form. A window keeps the packer overlapped with
# the next window's math and saves per-tile DEST handshakes; on the combine regimes' cross-ring program it does not
# pay. With the passes' set-up issued ahead of their waits (normalize_passes) a window of four is the fastest on the
# rows path. On the sharded self-rings program (no writer to stream to: a slice's tiles are packed into the borrowed
# shard) the two multiply passes take the same window where the tiles are bfloat16 (`self_rings_dest_block`); float32
# tiles, whose pack outlasts the handshake a window saves, keep one tile a window.
NORM_DEST_BLOCK_TILES = 4
RING_MAX_BYTES = 1_048_560  # the largest ring extent on the Quasar cluster (no run-time query)
# sharded-width: the combine's lookahead, in tile-rows whose partial Σx² is in flight ahead of the row being
# normalized (the compute squares row r + D while the combine of row r is under way). One gather semaphore per
# in-flight row (a row's partials are counted apart from the next row's); 16 semaphores per core.
COMBINE_ROWS_IN_FLIGHT = 2
COMBINE_ROWS_IN_FLIGHT_MAX = 4  # the kernel declares this many gather semaphores at most
SHARDED_THREADS = (1, 1, 1)  # (R, C, W) of sharded-width
COMBINE_THREADS = 1
# A tile-layout weight: True reads only row 0 of faces 0 and 1 of each tile page (the row broadcast reads nothing else),
# widened to the weight's buffer alignment: 1/16 of the bytes, in two reads a tile. False reads whole pages. Interleaved
# inputs only: a width-sharded core reads a slice of a few tiles on a one-row critical path, where whole pages were the
# faster. The row read pays most under the DRAM plan, where the gamma bytes compete with the activation's for the 2
# channels.
GAMMA_TILE_ROW_READ = True
# A row-major weight (the models'): the faces each 32-gamma stick is landed in, 2 (faces 0 and 1, the only faces the
# Quasar row broadcast reads: source face `face % faces_per_row`, llk_unpack_binary_broadcast_operands.h) or 4 (every
# face). The row-major twin of GAMMA_TILE_ROW_READ: half the gamma reads. This is the sharded regimes' value; the rows
# path has ROWS_GAMMA_STICK_LANDINGS and the split path SPLIT_GAMMA_STICK_LANDINGS. On the self-rings program the
# weight's path (its reads and their barrier) is one of the two chains that end the call, so the fewer reads count
# there.
GAMMA_STICK_LANDINGS = 2
# The rows path (resident / streamed) lands a stick in faces 0 and 1 only, as the split path does (the copy form, Wt >=
# 8 in DRAM, lands 2 already).
ROWS_GAMMA_STICK_LANDINGS = 2
# width-split-combine: the weight levers on a core's gamma slice. A row-major weight lands in 2 faces. A tile weight is
# read by rows (GAMMA_TILE_ROW_READ) from SPLIT_GAMMA_ROW_READ_MIN_TILES tiles a core on: on a narrower slice whole
# pages were the faster.
SPLIT_GAMMA_STICK_LANDINGS = 2
SPLIT_GAMMA_ROW_READ_MIN_TILES = 8
# A row-major weight: the stick read once (to face 0 row 0 of its tile) and its other landings made by local L1 -> L1
# copies of one half, in faces 0 and 1 only (GAMMA_STICK_COPY_LANDINGS: the faces the row broadcast reads), instead of
# one DRAM read per landing. On a DRAM-bound call (`plan_bound`, where the gamma reads queue with the activation's) and
# a core that holds at least GAMMA_STICK_COPIES_MIN_TILES gamma tiles (its row, or its slice), every regime. On a narrow
# slice the read barrier before the copies costs more than the reads it saves, and from L1 (compute-bound, no DRAM
# traffic to queue behind) the parallel reads are cheaper than a barrier and copies. A copy is a NoC transaction too, so
# only the two faces that are read are filled.
GAMMA_STICK_COPIES = True
GAMMA_STICK_COPIES_MIN_TILES = 8
GAMMA_STICK_COPY_LANDINGS = 2
# `gamma-multicast`: on the rows path (resident / streamed) with more than one engaged cluster, one cluster (the first)
# fetches gamma and multicasts the finished Wt tiles into every other engaged cluster's gamma ring (a kernel-lib
# channel: ttnn.Mcast on the host, MCAST_ARRAY_ARGS(gamma) in the weight reader); the others read no weight: gamma's
# DRAM page reads per call fall from clusters x Wt to Wt. Correct, and off: it loses to every cluster reading its own sticks,
# because a tile holds 32x the bytes of the gamma it carries (only row 0 of faces 0 and 1 is read), and those bytes land
# in every cluster's L1 beside the activation's. A row-major gamma ring of 1 x 32 tiles (the sticks as they are) would
# make the block small; the compute's broadcast does not take such tiles today.
GAMMA_MULTICAST = False
GAMMA_MCAST_PREFIX = "gamma"  # the channel's name, MCAST_ARRAY_ARGS(gamma) in rms_norm_weight_reader.cpp
GAMMA_MCAST_NOC = ttnn.NOC.NOC_0  # the weight reader's NoC (a reader data-movement config)
# sharded-width: the combiner sums the G gathered partials pairwise in DEST (G/2 FPU adds, then one in-tile reduce) from
# this group size on, else it reduces them as one 1 x G block (G reduce steps, no extra ring hop). The pairwise sum is
# the faster from about G = 6.
PAIRWISE_GATHER_MIN_GROUP = 6
# sharded-width: the combiner sends rinv to the group by NoC multicast, one write per rectangle of the shard grid
# (and one to itself), instead of one unicast write per core. The semaphore increments stay unicast.
RINV_MULTICAST = True
# The rinv count by multicast too (with RINV_MULTICAST): the combiner sets its own rinv semaphore to row + 1 and writes
# it to the group, one semaphore multicast per rectangle, instead of G unicast increments.
RINV_SEM_MULTICAST = True
# The ordered broadcast (with RINV_SEM_MULTICAST): the count's multicast follows the data's on the same NoC and virtual
# channel, so no write barrier between them; the combiner's own rectangle is a loopback multicast.
RINV_ORDERED = True
# The gather's twin of RINV_ORDERED: a core's partial is flushed (departed), not acknowledged, before its increment of
# the combiner's gather semaphore, which follows it on the same NoC and virtual channel.
GATHER_ORDERED = True
# 1/W rides the reduce scaler (the Σx² reduce yields the mean) when W is a power of two, where 1/W is exact in every
# float format, so the product is the one the SFPU multiply gave; the rinv chain then has no fill and multiply. Every
# regime (the chain is shared); on the sharded / split paths it is on the combiner's critical path.
FOLD_INV_WIDTH = True
# sharded / split: the combiner runs a row's first x * gamma block before the row's statistic, while the other cores'
# partials are still arriving (every other core runs it inside the round trip already).
COMBINER_XGAMMA_FIRST = False
# sharded / split: every core reduces its slice's Σx² in-tile before sending it, so a partial is a column and only its
# faces 0 and 2 (half the bytes) cross the NoC into the combiner's L1, where G of them converge; the combiner sums the
# columns pairwise (whatever G) and has no reduce of its own. The reduce scaler is then made on every core. It pays on
# every sharded input and on a wide split slice, and costs on a split slice of 4 tiles a core: hence on every sharded
# input, and on split from SPLIT_PARTIAL_REDUCED_MIN_TILES tiles a core.
PARTIAL_REDUCED = True
SPLIT_PARTIAL_REDUCED_MIN_TILES = 8
# The normalize stage's passes fused through DEST (`norm_fusion`), on the 16-bit DEST only (on the 32-bit DEST a
# DEST-reuse operand reaches the source register as Float16_b and the simulator stops HiFi3/HiFi4 there).
#   rows path (FUSED_ROWS)    one chain per block: x * gamma (FPU, gamma row-broadcast) -> * rinv (FPU DEST reuse; rinv
#                             is a full tile, its column broadcast by the rinv chain's first copy) -> + beta (FPU DEST
#                             reuse; beta expanded once per NEO into beta_full, its row broadcast) -> one pack. No
#                             xgamma and no xnorm ring round trip. Without a weight: x * rinv (column broadcast) + beta.
#   combine regimes (FUSED_BETA, a bias)  x * gamma stays ahead of rinv (the stall shadow) and + beta rides the * rinv
#                             chain by DEST reuse: no xnorm round trip. beta_full is expanded in the combine's shadow.
# False is the three-pass form (byte-identical kernels).
NORM_FUSED = False
FUSED_NONE, FUSED_ROWS, FUSED_BETA = 0, 1, 2
# The normalize passes' intermediate rings (xgamma, xnorm) consumed a DEST window (NORM_DEST_BLOCK_TILES) at a time
# instead of the whole block upfront: the next pass starts on the previous pass's first window, so a pass boundary does
# not drain the NEO's unpack -> math -> pack chain.
NORM_STREAM_STAGES = False
# The row statistic (x 1/W, + eps, rsqrt) runs as the reduce's post_reduce_op on the sum in DEST, and the reduce packs
# rinv (the combiner: rinv_out) itself: no row_sumsq round trip and no second chain per row. Not with the fused rows
# stage, whose rinv is a full tile, nor with column partials (their sum is an FPU-add chain, no reduce).
RINV_IN_REDUCE = True
# The column-partial combiner's twin of RINV_IN_REDUCE. The G gathered column partials are summed pairwise into one DEST
# tile (the chain's accumulating BinaryFpu add, G/2 steps), the statistic (x 1/W, + eps, rsqrt) runs on that tile in the
# same DEST window, and it is packed once, straight into rinv_out: no row_sumsq pack, handshake, pack_init and unpack,
# and no second chain per row on the combine's critical path. Only where the partials are columns (`partial_reduced`):
# every sharded input, split from SPLIT_PARTIAL_REDUCED_MIN_TILES tiles a core.
GATHER_RINV_FUSED = True
# The order of the normalize stage's two multiplies, for a result in an MX format packed from the 16-bit DEST. True:
# (x * rinv) * gamma, tt-metal's order: both products round to bfloat16 in DEST where tt-metal's do, so the packer
# puts the result on the same side of a rounding boundary of the format's grid, where a step of bfloat16 becomes a
# step of the format (an mxfp8_e5m2 value: (x * gamma) * rinv gave -4.5, a tie the packer rounds to -4, where the
# reference's is -5). Every other call keeps (x * gamma) * rinv, whose first block runs ahead of the row's rinv on the
# combine regimes (the stall shadow): a bfloat16 or float32 result is one step of bfloat16 either way, and on the
# 32-bit DEST the products are float32. Same rings either way (xgamma holds the first product). The fused stages
# (NORM_FUSED) and COMBINER_XGAMMA_FIRST keep the gamma-first order (`rinv_first`). False: gamma first everywhere.
NORM_RINV_FIRST = True
# The rows path's compute self-loop rings share one ring, so the compute is bound to fewer rings (each one a DFB the
# unpack and pack threads' firmware walks at start-up and tears down at exit). A row's entries are one run of the ring,
# pushed in the order they are made and popped by the row's end, and the ring holds exactly one run per NEO, so every
# run starts at the ring's base and an indexed window never straddles its end (the unpacker's tile index does not wrap).
#   ROWS_RINV_IN_XGAMMA  rinv is the first entry of the row's run of xgamma: (1 + Wt) entries a NEO, rinv, then the
#                        row's Wt x * gamma tiles, each block read at its offset after one cumulative wait (which is
#                        rinv's wait too) and the run popped whole after the row's last block: one wait a row and one
#                        pop a block fewer. (Wt - k) tiles a NEO more than the two rings held (none where k = Wt): made
#                        only where the grown ring fits the ring cap and the L1 budget (a wide row keeps the two rings).
ROWS_RINV_IN_XGAMMA = True


def partial_reduced(regime: str, Wt: int, masked: bool = False) -> bool:
    """Whether the cores of a combine group send column partials (PARTIAL_REDUCED), by regime and slice width. Always
    when W is not a multiple of 32 (`masked`): the last slice's core masks its last tile in that in-tile reduce."""
    if regime in COMBINE_REGIMES and masked:
        return True
    if not PARTIAL_REDUCED or regime not in COMBINE_REGIMES:
        return False
    return regime == "sharded" or Wt >= SPLIT_PARTIAL_REDUCED_MIN_TILES


def rinv_first(x, config: "ComputeConfig", fused: int, combiner_xgamma_first: bool) -> bool:
    """Whether the normalize stage multiplies by rinv before gamma (NORM_RINV_FIRST): an MX result on the 16-bit DEST,
    on the three-pass stage."""
    return (
        NORM_RINV_FIRST
        and x.dtype in ttnn.MX_DTYPES
        and not dest_32_bit(x, config)
        and fused == FUSED_NONE
        and not combiner_xgamma_first
    )


def norm_fusion(blocking, x, config) -> int:
    """The normalize stage's fused form (NORM_FUSED): FUSED_ROWS on the rows path with a weight or a bias, FUSED_BETA
    on the combine regimes with a bias, FUSED_NONE otherwise and on the 32-bit DEST. The rings it needs must also fit
    (`fused_fits`, checked by the caller)."""
    if not NORM_FUSED or dest_32_bit(x, config):
        return FUSED_NONE
    if blocking.regime in COMBINE_REGIMES:
        return FUSED_BETA if blocking.beta else FUSED_NONE
    return FUSED_ROWS if (blocking.gamma or blocking.beta) else FUSED_NONE


def rinv_in_reduce(blocking, fused: int, reduced: bool) -> bool:
    """Whether the row statistic is folded into the reduce (RINV_IN_REDUCE): not with the fused rows stage (its rinv
    is the sum's column 0 broadcast, a full tile) nor with column partials (`reduced`: no reduce to fold into)."""
    return RINV_IN_REDUCE and fused != FUSED_ROWS and not reduced


def gather_rinv_fused(fused: int, reduced: bool) -> bool:
    """Whether the combiner sums the column partials and computes the statistic in one DEST window (GATHER_RINV_FUSED):
    only with column partials (`reduced`), the combine regimes' form of RINV_IN_REDUCE."""
    return GATHER_RINV_FUSED and reduced and fused != FUSED_ROWS


# Where every writer hart drains one NEO (W == C) and writes through the accessor (the rows regimes and
# width-split-combine), the writer keeps out_tiles' credits itself (`writer_explicit`): each tile written as soon as it
# is packed, the oldest of OUT_DEPTH_BLOCKS blocks released once the next block is issued and its own writes have left.
# This is faster than the implicit-sync writer (one tagged write per entry, credits acked by DM0's interrupt); waiting
# for a whole block before its first write, releasing after the next block's first write, and a ring of 3 blocks were
# each slower than this form. A borrowed shard has no writes; a writer hart that drains several NEOs in rotation (W < C,
# the (1, 2, 1) DRAM plan) keeps the implicit form: the explicit form is built for one NEO a hart.
WRITER_EXPLICIT = True


def writer_explicit(blocking) -> bool:
    """Whether the writer drains out_tiles by explicit sync (WRITER_EXPLICIT): an accessor writer, one hart per NEO."""
    return (
        WRITER_EXPLICIT
        and blocking.regime in ("resident", "streamed", "split")
        and blocking.writer_threads == blocking.compute_threads
    )


# On an input in L1 the reader keeps x_tiles' credits itself and reads a row in batches of READ_BATCH_TILES tiles
# (`reader_explicit`): one reserve, the batch's reads in flight together under the hart's own transaction id, one
# barrier, one push. An L1 page comes back in a few cycles, so a barrier a batch costs nothing, and no credit goes
# through DM0's interrupt, tile by tile (the implicit form: one tagged read per entry). Where x_tiles holds the NEO's
# row whole (rows-resident without a residual: a batch never straddles the ring's end) and each reader hart feeds one
# NEO. Not a DRAM input: there a read's latency is long and the barrier would hold the next batch's issue back. The
# whole row in one batch was the fastest at every width tried (up to 32 tiles), so the batch is the row up to
# READ_BATCH_TILES.
READER_EXPLICIT = True
READ_BATCH_TILES = 32


def reader_explicit(blocking, x) -> bool:
    """Whether the reader reads x by explicit sync, a batch of READ_BATCH_TILES at a time (READER_EXPLICIT)."""
    return (
        READER_EXPLICIT
        and blocking.regime == "resident"
        and not blocking.residual
        and x.memory_config().buffer_type != ttnn.BufferType.DRAM
        and blocking.reader_threads == blocking.compute_threads
    )


def norm_dest_block(regime: str) -> int:
    """Tiles per DEST window of the normalize passes (NORM_DEST_BLOCK_TILES): the rows path; the combine regimes'
    cross-ring programs keep one tile per window (their few-tile slices measured slower with a pair, streaming to a
    writer). The sharded self-rings program has its own rule: `self_rings_dest_block`."""
    return 1 if regime in COMBINE_REGIMES else NORM_DEST_BLOCK_TILES


def self_rings_dest_block(x) -> int:
    """Tiles per DEST window of the two multiply passes on the sharded self-rings program. NORM_DEST_BLOCK_TILES where
    the compute's tiles are bfloat16: one acquire / commit / release for a slice of up to that many tiles, with no
    writer waiting for the first of them. One tile a window where they are float32: a wider window is slower there."""
    return 1 if compute_dtype(x) == ttnn.float32 else NORM_DEST_BLOCK_TILES


def self_rings_dry_statistic(blocking) -> bool:
    """Whether the combiner of the sharded self-rings program runs its first row's statistic once dry, inside its idle
    window ahead of the wait for the group's partials, so that the pass behind that wait runs code its three threads
    have run before (the results are bit-identical). Not with a lookahead (rows_in_flight > 1): the combiner squares
    its next row inside that window, and the dry run is slower there."""
    return blocking.rows_in_flight == 1


def x_early_release(blocking) -> bool:
    """Whether a resident row leaves x_tiles after its last x * gamma block (X_EARLY_RELEASE): only with one NEO per
    cluster that runs more than one row, so that there is a next row and the reader serves no other NEO it would wait
    on in its rotation (the kernel also asks for a weight)."""
    rounds = max(blocking.counts.values(), default=0) > blocking.compute_threads * ROWS_PER_UNIT
    return X_EARLY_RELEASE and blocking.regime == "resident" and blocking.compute_threads == 1 and rounds


# A core's column partial is reduced along the row straight from DEST, in the DEST window its squares accumulate in, and
# packed once to sq_acc: no sq_total hop and no reduce helper (the kernel's head has the mechanism). With column
# partials (`partial_reduced`), on a call of one format and a W of whole tiles.


def sq_in_dest(x, weight, residual, reduced: bool, masked: bool) -> bool:
    """Whether the column partial is reduced in DEST: with column partials, minus two carve-outs.
    Single format only: the DEST -> source moves write under the ALU source formats compute_kernel_hw_startup latched
    (SrcA the input's, SrcB the weight's), and the simulator has no move between two formats ("tensix_movd2b:
    read_fmt=4 write_fmt=5", a float32 input beside a bfloat16 weight). The mixed calls are the ones kernel_fidelity
    caps: a weight or a residual of another format than the compute dtype.
    Not with a masked last tile (W % 32 != 0), which is slower: the masking core's second partial tile keeps the helper
    path, that core delivers last, and the others pad their xgamma ring."""
    mixed = gamma_dtype(x, weight) != compute_dtype(x) or (
        residual is not None and compute_dtype(residual) != compute_dtype(x)
    )
    return reduced and not mixed and not masked


def combine_no_scaler(regime: str, x, weight, residual, reduced: bool, masked: bool, fused: int) -> bool:
    """Whether a combine regime makes no reduce scaler tile, because no core reads one: every core reduces its column
    partial in DEST against a scaler face the SFPU stores there (`sq_in_dest`), and the combiner sums the gathered
    partials and runs the statistic in one DEST window (`gather_rinv_fused`). The weight reader's RISC-V fill of the
    tile (a NoC zero pass, 64 stores, a cache flush of 32 lines) ran ahead of gamma's landing on every core, so the
    weight's path ended close behind the combine round trip and hid whatever the round trip gave up. The calls that
    keep the reduce helper (two formats, W % 32 != 0, full-tile partials, the unfused statistic) keep the tile."""
    return (
        regime in COMBINE_REGIMES
        and sq_in_dest(x, weight, residual, reduced, masked)
        and gather_rinv_fused(fused, reduced)
    )


# The combine regimes' statistic in ROW form (`stat_rows`). Every core turns its column partial (32 row sums down column
# 0) into two face rows of 16 values, one after the other, and the combine kernel writes them with ONE NoC write into
# ONE gather tile shared by the group (core c: face-rows 2c and 2c + 1, eight cores a face). The combiner unpacks that
# tile once, sums its even and its odd face-rows down the columns with two MVMULs a face, runs the statistic's tail on
# the four SFPU vectors that hold the row's 32 sums and brings rinv back to column form (the kernel's head has the
# mechanism). A slot of the gather ring is then that tile and the rinv tile. Where the combine call reads no scaler tile
# (`combine_no_scaler`: the in-DEST partial and the fused combiner window) and the group fits one tile's 32 pairs of
# face-rows.
STAT_ROWS = True
STAT_ROWS_MAX_GROUP = 32


def stat_rows(no_scaler: bool, G: int) -> bool:
    """Whether the combine's statistic travels and is computed in row form (STAT_ROWS)."""
    return STAT_ROWS and no_scaler and 1 <= G <= STAT_ROWS_MAX_GROUP


# The rows path's row statistic in ONE DEST window (`rows_stat_in_dest`): the row's squares accumulate in DEST tile 0,
# are reduced along the row straight from DEST into DEST tile 1 against a scaler face the SFPU stores in DEST tile 2,
# the rinv tail runs on DEST tile 1 and one pack goes to rinv (the kernel's head has the mechanism). No sq_acc ring, no
# reduce helper, and no scaler tile: the weight reader makes none, so gamma lands first.
ROWS_STAT_IN_DEST = True
# The accumulated squares rounded to bfloat16 by one SFPU pass before the move out of the 32-bit DEST (a bfloat16 or
# MX input: the move takes the top 16 bits where the helper path's pack rounded). On: the result's bits are the helper
# path's, for the price of that pass (without it the result's error is a little larger).
STAT_ROUND = True
# The statistic's tail in row form (`tail_rows`), 2 SFPU vectors and the moves around them, where the tail is the rsqrt
# body.
TAIL_ROWS = True


def rows_stat_in_dest(x, weight, residual, regime: str, masked: bool, fused: int) -> bool:
    """Whether the rows path computes a row's statistic in one DEST window (no sq_acc ring, no scaler tile).
    Not beside a weight of another format than the compute dtype: the DEST -> source moves write under the ALU source
    formats compute_kernel_hw_startup latched (SrcA the input's, SrcB the weight's), and the simulator has no move
    between two formats (re-validated on the rows path: "tensix_movd2b: read_fmt=5 write_fmt=4", a float32 weight
    beside a bfloat16 input; "read_fmt=4 write_fmt=5", a bfloat16 weight beside a float32 input). A residual of
    another dtype is no carve-out here (unlike sq_in_dest): the window reads xsum, which is in the compute dtype.
    Not with a masked last tile (W % 32 != 0: square_last's second partial needs the mask tile and the reduce of a
    1 x 2 block), nor a streamed row with a residual (its sum is recomputed a block at a time, the add's own DEST
    window between the blocks' squares: one partial per block), nor the fused rows stage (a full-tile rinv)."""
    mixed = gamma_dtype(x, weight) != compute_dtype(x)
    return (
        ROWS_STAT_IN_DEST
        and regime in ("resident", "streamed")
        and not mixed
        and not masked
        and not (residual is not None and regime == "streamed")
        and fused != FUSED_ROWS
    )


def stat_round(x, config) -> bool:
    """Whether the in-DEST statistic rounds its squares before the move (STAT_ROUND): a bfloat16 or MX input on the
    32-bit DEST. On the 16-bit DEST and for a float32 input the move is lossless."""
    return STAT_ROUND and dest_32_bit(x, config) and compute_dtype(x) != ttnn.float32


def tail_rows(x, config) -> bool:
    """Whether the statistic's tail runs in row form (the kernel's head has the mechanism): where a vector of the tail
    is the library's rsqrt body, the 32-bit DEST without approximation. Where
    it is the LUT the kernel walks the 8 vectors of the even columns instead, with no moves. Every site of the tail,
    every format: the same bits either way."""
    return TAIL_ROWS and dest_32_bit(x, config) and not config.math_approx_mode


def inv_width_folded(width: int) -> bool:
    """Whether 1/W goes into the reduce scaler (FOLD_INV_WIDTH, W a power of two) rather than the rinv chain."""
    return FOLD_INV_WIDTH and width > 0 and width & (width - 1) == 0


# On a combine regime a core releases its shard (x_tiles; with a residual res_tiles and xsum) and its gamma slice right
# after its last x * gamma, ahead of the wait for the last row's rinv, instead of at the kernel's end (`early_pop`). The
# pops are instructions of the unpack thread's stream and the producers of those rings (the reader, the weight reader)
# leave only once they are acknowledged: issued at the end they ran, and those two kernels retired, behind the last *
# rinv pass, on the call's exit; issued ahead of the rinv wait they run inside the combine's round trip. That holds
# while the slice's x * gamma ends before rinv arrives, which a wide slice's does not: there the pops stand between the
# last x * gamma and the * rinv pass, hence not on a slice wider than EARLY_POP_MAX_SLICE_TILES. On the rows path
# nothing waits after the last x * gamma, and the same pops are slower there: the rows path keeps them at the kernel's
# end.
EARLY_POP_MAX_SLICE_TILES = 4


def early_pop(regime: str, Wt: int, has_gamma: bool) -> bool:
    """Whether a core's input rings are released ahead of the last row's rinv wait (EARLY_POP_MAX_SLICE_TILES): a
    combine regime, a weight (without one the * rinv pass itself reads x) and a slice of at most that many tiles."""
    return regime in COMBINE_REGIMES and has_gamma and Wt <= EARLY_POP_MAX_SLICE_TILES


# sharded / split compute: the gamma ring is waited after the lookahead's Σx² passes (the first partials go out while
# the weight reader's DRAM fetch is still in flight) instead of before them.
COMBINE_GAMMA_WAIT_LATE = True
# width-split-combine: an interleaved input of few tile-rows (the models' one-tile-row calls) is cut into column slices,
# one per core: G cores share each tile-row (one combine group per row, groups = tile-rows), and the slice is a logical
# shard read and written through the tensors' accessors. The partial Σx² of the slices is combined with the
# sharded-width mechanism (rms_norm_combine.cpp). G is the largest divisor of Wt not above min(cores // tile-rows,
# WIDTH_SPLIT_MAX_GROUP, Wt // WIDTH_SPLIT_MIN_SLICE_TILES); a row narrower than WIDTH_SPLIT_MIN_ROW_TILES, or a G below
# WIDTH_SPLIT_MIN_GROUP, keeps the rows path.
# Past 16 cores the combine (G semaphore increments, G/2 adds on the combiner) costs more than the slice saves. The
# combine's round trip has a fixed cost that a narrow row does not win back: the split starts at 16 tiles a row.
# WIDTH_SPLIT_MIN_GROUP is the smallest G worth a combine, by the call's bound (`plan_bound`, as THREAD_PLAN). In DRAM,
# many tile-rows already fill the 2 channels on the rows path, and splitting moves no fewer bytes: G 2 loses there and G
# 4 wins. From L1 the NEOs bind and G 2 wins.
WIDTH_SPLIT_MAX_GROUP = 16
WIDTH_SPLIT_MIN_GROUP = {"compute": 2, "dram": 4}
# Wide slices: a slice wider than WIDTH_SPLIT_WIDE_SLICE_TILES at the base cap costs far more than its tiles, more than
# the wider combine adds, so G may then grow to WIDTH_SPLIT_WIDE_MAX_GROUP. In DRAM only while the slice at the base cap
# is within WIDTH_SPLIT_WIDE_MAX_SLICE_BYTES: past it the bytes bind on the 2 channels, so more cores move them no
# faster and the wider combine costs. At 8 tiles a core the wider group loses, hence "wider than 8".
WIDTH_SPLIT_WIDE_SLICE_TILES = 8
WIDTH_SPLIT_WIDE_MAX_GROUP = 32
WIDTH_SPLIT_WIDE_MAX_SLICE_BYTES = {"compute": None, "dram": 32 * 1024}
# The smallest G worth a combine when the rows path would run `streamed` (x read twice: a float32 row of 256 tiles is 16
# B over the ring cap even at C 1). The split reads x once, so in DRAM G 2 then wins where it loses beside a resident
# row.
WIDTH_SPLIT_STREAMED_MIN_GROUP = 2
WIDTH_SPLIT_MIN_SLICE_TILES = 1
WIDTH_SPLIT_MIN_ROW_TILES = 16
SPLIT_THREADS = SHARDED_THREADS  # (R, C, W) per core of a group: one slice of one row is one unit
# The Quasar cluster: its NEOs and its free data-movement harts; Python has no query for them.
NEOS = 4
FREE_DM_HARTS = 6
TILE = 32

# Test overrides (module-private): pin a regime or a normalize block on a small shape.
_FORCE_REGIME = None  # None, "resident", "streamed" or "split"
_FORCE_NORM_BLOCK_TILES = None  # None or an upper bound on k
_FORCE_THREAD_PLAN = None  # None or (R, C, W): a plan taken as given, every bound
COMBINE_REGIMES = ("sharded", "split")  # the regimes whose row statistic is combined across a group of cores

# Ring names (the kernels' dfb:: names).
X_TILES = "x_tiles"
GAMMA_TILES = "gamma_tiles"
REDUCE_SCALER = "reduce_scaler"
SQ_ACC = "sq_acc"
ROW_SUMSQ = "row_sumsq"
RINV = "rinv"
XGAMMA = "xgamma"
OUT_TILES = "out_tiles"
GATHER = "gather"  # sharded-width: a row's slot: the G partial Σx² tiles (+ a zero pad), read on the
# combiner, then the row's rinv tile, read on every core
SQ_TOTAL = "sq_total"  # sharded-width: the row's Σx² over every slice (combiner), before the reduce
RINV_OUT = "rinv_out"  # sharded-width: the combiner's rinv, before the combine kernel sends it
# A residual: the reader streams the residual's pages beside x's (interleaved) or credits its borrowed shard (sharded),
# and compute's `add_residual` block packs x + residual into `xsum`, which the Σx² and x·γ passes then read in x_tiles'
# place. Resident: xsum holds the row (x_tiles and res_tiles only stream into the add); streamed: the sum is recomputed
# per pass, a block of k at a time; sharded: xsum holds the shard's sums.
RES_TILES = "res_tiles"
XSUM = "xsum"
# A bias: beta_tiles is gamma_tiles' twin, built by the weight reader on the same paths (the bias's own layout and
# dtype) into a second ALL ring; compute's `add_beta` block adds it, row-broadcast, after rinv_scale_block, which then
# packs into xnorm (a compute self-loop ring of a block) instead of out_tiles.
BETA_TILES = "beta_tiles"
BETA_FULL = "beta_full"  # fused: beta's row broadcast down every row, once per NEO (DEST reuse)
XNORM = "xnorm"
XNORM_DEPTH_BLOCKS = 1  # x * gamma * rinv held whole between rinv_scale_block and add_beta (as XGAMMA)
# W not a multiple of 32: compute's `square_last` zeroes the padding of a row's last tile (x ⊙ mask, the column mask
# row-broadcast) into `xmask`, a compute self-loop ring of one tile, before squaring it.
XMASK = "xmask"
ALL_RINGS = (GAMMA_TILES, REDUCE_SCALER)
COMPUTE_OWN_RINGS = (SQ_ACC, ROW_SUMSQ, RINV, XGAMMA, XMASK)
SHARDED_COMPUTE_OWN_RINGS = (SQ_TOTAL, ROW_SUMSQ, XGAMMA, XMASK)
COMBINE_RINGS = (SQ_ACC, GATHER, RINV_OUT)  # every one explicit sync in the combine kernel
SEM_RINV = "rinv_arrived"
# The self-rings program: on the borrowed-shard regime no ring has a data-movement endpoint. The compute keeps x_tiles
# and out_tiles (the shards) and ONE scratch ring as self-loops; the weight reader and the combine kernel bind no ring,
# address the scratch ring by its L1 address (published by the compute in the `ring_base` semaphore word) and hand over
# through semaphore words. Scratch layout, in tiles: gamma [0, Wt), per in-flight row slot s its partial, its gather
# tile and its rinv tile at Wt + 3 s, the row's x * gamma run at Wt + 3 D.
SELF_RINGS = True
SCRATCH = "scratch_tiles"
SEM_PARTIAL_READY = "partial_ready"  # compute -> combine kernel: partials packed and landed in L1 (a count)
SEM_RINV_READY = "rinv_ready"  # the combiner's compute -> its combine kernel: rinv tiles landed (a count)
SEM_WEIGHTS_READY = "weights_ready"  # weight reader -> compute: gamma landed
SEM_RING_BASE = "ring_base"  # compute -> the combine kernel: the scratch ring's L1 address
# The same address for the weight reader, in a word of its own: a semaphore two kernels of ONE node bind is given the
# data-movement cores' cached pool (SemScope::DM_LOCAL_CACHED, a one-core program), which the compute cannot reach; a
# word one kernel binds lives in L1 on every program.
SEM_RING_BASE_W = "ring_base_w"


def self_rings_form(
    regime: str,
    C: int,
    has_gamma: bool,
    has_beta: bool,
    has_res: bool,
    masked: bool,
    fused: int,
    rows_stat: bool,
    rinv_first_: bool,
    gamma_mcast: bool,
) -> bool:
    """Whether a call takes the self-rings structure: the borrowed-shard regime in the row-form statistic's one
    format, with or without a weight, no bias, no residual (the forms built so far)."""
    return (
        SELF_RINGS
        and regime == "sharded"
        and C == 1
        and not has_beta
        and not has_res
        and not masked
        and fused == 0
        and rows_stat
        and not COMBINER_XGAMMA_FIRST
        and not gamma_mcast
        and RINV_MULTICAST
        and RINV_SEM_MULTICAST
        and RINV_ORDERED
        and GATHER_ORDERED
    )


# The rows self-rings program: the rows program of an L1 call with no ring between a data-movement kernel and the
# compute. The compute keeps ONE scratch ring as a self-loop; a reader, a weight reader and a writer
# (rms_norm_rows_self.cpp, a kernel a job) bind no ring: they land the row and gamma in the scratch ring by address,
# fetch the packed result from it by address, and hand over through semaphore words. Scratch layout, in tiles (S = Wt
# with a weight, 0 without; `slots` row slots of x and of the result): gamma [0, S), x [S, S + slots Wt), rinv, the x *
# gamma run (S tiles), the result (slots Wt tiles). Two row slots are faster than one where a cluster holds several
# rows.
ROWS_SELF_RINGS = True
RS_ROW_SLOTS = 2  # row slots of x and of the result where a cluster holds several rows (1 where it holds one)
SEM_X_READY = "x_ready"  # reader -> compute: rows of x landed (a count)
SEM_X_FREE = "x_free"  # compute (pack thread) -> reader: rows handed over whole (a slot of x is free)
SEM_OUT_READY = "out_ready"  # compute (pack thread) -> writer: result tiles packed and in L1 (a count)
SEM_OUT_DONE = "out_done"  # writer -> compute: rows whose writes have left the core (a result slot is free)
SEM_RING_BASE_X = "ring_base_x"  # the scratch ring's L1 address for the reader; SEM_RING_BASE_W for the weight reader
SEM_RING_BASE_O = "ring_base_o"  # ... and for the writer: a word a kernel (SEM_RING_BASE_W's note)


def rows_self_rings_layout(Wt: int, has_gamma: bool, rows_max: int) -> tuple:
    """(entries of the scratch ring, row slots) of the rows self-rings program."""
    slots = min(RS_ROW_SLOTS, max(rows_max, 1))
    return (2 * Wt if has_gamma else 0) + 2 * slots * Wt + 1, slots


def rows_self_rings_form(
    regime: str,
    plan: tuple,
    has_beta: bool,
    has_res: bool,
    masked: bool,
    fused: int,
    stat_in_dest: bool,
    gamma_mcast: bool,
    x,
    out,
) -> bool:
    """Whether a call takes the rows self-rings structure: a resident row on one NEO a cluster, the input and the
    result interleaved in L1 and in the compute's format (the scratch ring holds one format), the statistic in DEST,
    no bias, no residual (the forms built so far)."""
    return (
        ROWS_SELF_RINGS
        and regime == "resident"
        and tuple(plan) == (1, 1, 1)
        and not has_beta
        and not has_res
        and not masked
        and fused == FUSED_NONE
        and stat_in_dest
        and not gamma_mcast
        and x.memory_config().buffer_type != ttnn.BufferType.DRAM
        and out.memory_config().buffer_type != ttnn.BufferType.DRAM
        and x.dtype == compute_dtype(x)
        and out.dtype == x.dtype
    )


SEM_RINV_COUNT = "rinv_count"  # the combiner's local source word of the count multicast


def pairwise_gather(G: int, reduced: bool = False) -> bool:
    """Whether the combiner sums the gathered partials pairwise: always for column partials (`reduced`), else from
    PAIRWISE_GATHER_MIN_GROUP."""
    return reduced or G >= PAIRWISE_GATHER_MIN_GROUP


def gather_tiles(G: int, reduced: bool = False) -> int:
    """Gather tiles per row: the G partials, and, when the combiner sums them pairwise (x[i] + x[i + half],
    DEST-accumulated: half the FPU steps of a G-tile reduce) and G is odd, one zero pad tile."""
    return G + G % 2 if pairwise_gather(G, reduced) else G


def gather_slot_entries(G: int, reduced: bool = False) -> int:
    """Entries of a row's slot of the gather ring: its gathered tiles, then its rinv tile (the combine kernel's two
    rings to the compute are one, which the compute's unpack and pack threads walk at start-up and drain at exit
    once, and the combine kernel sets up once)."""
    return gather_tiles(G, reduced) + STAT_TILES


def sem_partials(slot: int) -> str:
    """The gather semaphore of in-flight row slot `slot` (row r uses slot r % COMBINE_ROWS_IN_FLIGHT)."""
    return f"partials_arrived_{slot}"


def tensor_indices(residual, inplace: bool = False, weight=True, bias=None) -> dict:
    """generic_op's tensor order: the output last (it is the tensor the call returns). In place there is no "out"
    tensor: the result is written over the input's shards, so the input is last. A call without a residual (or
    without a weight, or without a bias) has no tensor in that place."""
    names = ("weight", "bias", "residual", "x") if inplace else ("x", "weight", "bias", "residual", "out")
    absent = {"residual": residual is None, "weight": weight is None, "bias": bias is None}
    return {name: i for i, name in enumerate(n for n in names if not absent.get(n, False))}


@dataclass(frozen=True)
class ComputeConfig:
    math_fidelity: object
    math_approx_mode: bool
    fp32_dest_acc_en: bool


def dest_32_bit(x, config: ComputeConfig) -> bool:
    """The DEST width the compute kernel is built with: the config's, except that a float32 input always gets the
    32-bit DEST. Its out_tiles (and every ring between two compute phases) are Float32, and the simulator has no pack
    of a 16-bit DEST into a Float32 tile ("UnimplementedFunctionality: tensix_pack_op: in_data_format=5
    tile_format=0"). `fp32_dest_acc_en=False` is accepted for a float32 input, whose result is then held to the 16-bit
    accumulator's accuracy, which the 32-bit DEST meets; the fidelity and approximation mode are still the caller's."""
    return config.fp32_dest_acc_en or x.dtype == ttnn.float32


_FIDELITY_ORDER = (ttnn.MathFidelity.LoFi, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi3, ttnn.MathFidelity.HiFi4)


def kernel_fidelity(x, weight, config: ComputeConfig, residual=None):
    """The fidelity the compute kernel is built with: the caller's, except HiFi2 at most when the weight's
    format is not the compute dtype on the 32-bit DEST: a float32 weight beside a bfloat16 or MX
    input, or a bfloat16 weight beside a float32 input. gamma_tiles is in the weight's format (`gamma_dtype`), so its
    source register is Float16_b where the others are Tf32 or the other way round, and on Quasar the ALU source
    formats are latched by whichever init programs them first (compute_kernel_hw_startup; a row reduce re-arms the
    next binary init: llk_math_reduce_api.h), not per multiply. Phases 2 and 3 read SrcB's low mantissa bits, and the
    simulator stops a phase whose latched SrcB format has none ("check_fidelity_phase: fidelity_phase=2
    src_b_fmt=5"); HiFi2 issues phase 0 and phase 1 (SrcA's low bits) only, and SrcA is a compute-dtype ring in every
    multiply (x, xgamma, sq_acc, the gathered partials, and the reduce scaler of a swapped row reduce). A
    single-format call (the weight's dtype is the compute dtype) keeps the caller's fidelity. A residual of another
    format than the compute dtype (float32 beside a bfloat16 or MX input, bfloat16 beside a float32
    one) is the same case: res_tiles is in the residual's own dtype and is SrcB of the add, the first binary init."""
    mixed = gamma_dtype(x, weight) != compute_dtype(x) or (
        residual is not None and compute_dtype(residual) != compute_dtype(x)
    )  # an MX residual unpacks as bfloat16
    if mixed and dest_32_bit(x, config) and _FIDELITY_ORDER.index(config.math_fidelity) > 1:
        return ttnn.MathFidelity.HiFi2
    return config.math_fidelity


def resolve_compute_config(config) -> ComputeConfig:
    """The compute config the kernels are built from: a ttnn.ComputeConfigDescriptor or tt-metal's device compute
    kernel config; the three fields are read as attributes and every other field is ignored."""
    return ComputeConfig(
        math_fidelity=config.math_fidelity,
        math_approx_mode=bool(config.math_approx_mode),
        fp32_dest_acc_en=bool(config.fp32_dest_acc_en),
    )


def validate_thread_plan(threads):
    r, c, w = threads
    if not (
        c >= 1
        and NEOS % c == 0
        and r >= 1
        and w >= 1
        and r + w + WEIGHT_READER_THREADS <= FREE_DM_HARTS
        and c % r == 0
        and c % w == 0
    ):
        raise ValueError(
            f"thread plan (R, C, W) = {threads}: need C | {NEOS}, R + W + {WEIGHT_READER_THREADS} <= "
            f"{FREE_DM_HARTS}, R | C, W | C"
        )


def thread_plan(bound: str) -> tuple:
    """THREAD_PLAN[bound], or a forced plan: the test hook `_FORCE_THREAD_PLAN`, else the
    `TTNN_QSR_RMS_NORM_THREADS="R,C,W"` override (one process per configuration). A forced plan is taken as given
    (clamped to the work only); the bound's own plan is also shaped by `select_plan`."""
    text = os.environ.get(THREAD_PLAN_ENV)
    if _FORCE_THREAD_PLAN is not None:
        plan = tuple(_FORCE_THREAD_PLAN)
    elif text:
        plan = tuple(int(n) for n in text.split(","))
    else:
        plan = THREAD_PLAN[bound]
    validate_thread_plan(plan)
    return plan


def forced_thread_plan() -> bool:
    return _FORCE_THREAD_PLAN is not None or bool(os.environ.get(THREAD_PLAN_ENV))


def res_stream_tiles() -> int:
    """Entries per NEO of x_tiles and res_tiles in rows-resident with a residual: RES_STREAM_DEPTH_WINDOWS windows of
    the add, or 0 for X_STREAM_DEPTH_BLOCKS blocks of k."""
    return RES_STREAM_DEPTH_WINDOWS * max(1, RES_ADD_DEST_BLOCK_TILES)


def res_add_dest_block(regime: str, residual: bool) -> int:
    """add_residual's DEST window (RES_ADD_DEST_BLOCK_TILES): rows-resident with a residual, where the stream rings
    hold whole windows (`res_stream_tiles`), and split, where the slice is waited whole; 1 elsewhere (rows-streamed and
    a borrowed shard keep the per-tile form)."""
    if not residual or regime in ("sharded", "streamed") or (regime == "resident" and not res_stream_tiles()):
        return 1
    return max(1, RES_ADD_DEST_BLOCK_TILES)


def res_reader_threads(blocking, x, out) -> int:
    """Harts of the residual's own reader (RES_READER_THREADS), or 0 when the x reader reads the residual: no
    residual, a borrowed shard (no reads), a DRAM call engaging more than RES_READER_DRAM_MAX_FILL of the grid, or no
    hart free beside the plan's readers, writers, the weight reader and (split) the combine kernel. A STRIDED ring:
    the count divides C."""
    if not blocking.residual or blocking.regime == "sharded":
        return 0
    if plan_bound(x, out) == "dram":
        grid = x.device().compute_with_storage_grid_size()
        if len(blocking.counts) > RES_READER_DRAM_MAX_FILL * grid.x * grid.y:
            return 0
    used = (
        blocking.reader_threads
        + blocking.writer_threads
        + WEIGHT_READER_THREADS
        + (COMBINE_THREADS if blocking.regime in COMBINE_REGIMES else 0)
    )
    n = min(RES_READER_THREADS, blocking.compute_threads, FREE_DM_HARTS - used)
    while n > 0 and blocking.compute_threads % n:
        n -= 1
    return max(n, 0)


def plan_bound(x, out) -> str:
    """What binds an interleaved call: "dram" when the input or the result is in DRAM, else "compute"."""
    in_dram = any(t.memory_config().buffer_type == ttnn.BufferType.DRAM for t in (x, out))
    return "dram" if in_dram else "compute"


def select_plan(x, out, Wt: int, num_units: int, num_cores: int, *, threads=None) -> tuple:
    """The one host decision of the thread plan (R, C, W) for an interleaved call: THREAD_PLAN by the call's bound
    (or a forced plan), C clamped to the work there is (clusters are filled first, then NEOs), and on the DRAM path
    C halved while the fill of C rows outweighs the per-row overhead they split (DRAM_FILL_RATIO)."""
    forced = threads is not None or forced_thread_plan()
    bound = plan_bound(x, out)
    R, C, W = threads if threads is not None else thread_plan(bound)
    validate_thread_plan((R, C, W))
    units_per_cluster = -(-num_units // num_cores)
    C = min(C, next_pow2(units_per_cluster))
    if bound == "dram" and not forced:
        while C > 1 and Wt * C >= DRAM_FILL_RATIO * units_per_cluster * 2:
            C //= 2
    return min(R, C), C, min(W, C)


# ---------------------------------------------------------------------------
# Rings and the footprint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pages:
    x: int  # input / output page (the input's tile: an MX tile is smaller than a bfloat16 one)
    i: int  # an intermediate tile: the compute dtype (single-format rule)
    g: int  # a gamma tile: the weight's dtype
    b: int = 0  # a beta tile: the bias's dtype; 0 without a bias
    w_partial: int = 0  # W % 32, the valid columns of a row's last tile; 0 when W is aligned. Non-zero,
    #                     the rings hold the masked last tile's own Σx² partial and the column mask
    r: int = 0  # a residual page: the residual's own dtype; 0 without one (res_tiles then unused)


def compute_dtype(x):
    """The dtype of every ring the FPU reads besides x_tiles, and of every ring between two compute phases (the
    single-format rule): the input's own, except that an MX input computes in bfloat16. The unpacker
    expands an MX tile to Float16_b in the source registers (tt_metal/jit_build/data_format.cpp, MX formats
    unpack-expand to Float16_b) and the packer converts DEST to MX at out_tiles only, so
    the ALU sees one format either way."""
    return ttnn.bfloat16 if x.dtype in ttnn.MX_DTYPES else x.dtype


def gamma_dtype(x, weight=None):
    """The format of gamma_tiles: the weight's own. The weight reader copies its pages (a tile, or a
    32-gamma stick landed in row 0 of a face) without converting them, so a float32 weight beside a bfloat16 or MX
    input lands as float32 and a bfloat16 weight beside a float32 input as bfloat16. The unpacker converts on the way
    into the source register (the JIT's unpack dst format of the ring: Float16_b for a bfloat16 ring, Float16_b or,
    with the 32-bit DEST, Tf32 for a float32 ring), and the binary multiply's init programs the ALU from the formats of
    its own two operands (llk_math_eltwise_binary_init on Quasar), so x * gamma needs no format of its own. Without
    a weight, the compute dtype."""
    return weight.dtype if weight is not None else compute_dtype(x)


def pages_of(x, weight=None, bias=None, residual=None) -> Pages:
    tile = ttnn.tile_size(compute_dtype(x))
    return Pages(
        x=x.buffer_page_size(),
        i=tile,
        g=ttnn.tile_size(gamma_dtype(x, weight)),
        b=ttnn.tile_size(bias.dtype) if bias is not None else 0,
        w_partial=width_partial(x),
        r=residual.buffer_page_size() if residual is not None else 0,
    )


def logical_width(x) -> int:
    """W, the logical last dimension. A rank-0 input is a row of one element: W = 1, held in column 0 of one padded
    tile."""
    return int((list(x.shape) or [1])[-1])


def width_partial(x) -> int:
    """W % 32: the valid columns of a row's last tile, 0 when W is a multiple of 32. Non-zero,
    that tile's padding is masked out of Σx²: squared alone, its padding zeroed by a 0/1 column mask."""
    return logical_width(x) % TILE


def ring_dtype(name: str, x, weight=None, bias=None, residual=None):
    """x_tiles, res_tiles and out_tiles carry the tensors' own pages (res_tiles the residual's own dtype, which may
    be another than the input's: read unconverted, as gamma); gamma_tiles the weight's (`gamma_dtype`),
    beta_tiles the bias's (copied unconverted, as gamma); every other ring is in the compute dtype (xsum and xnorm
    too: the add packs x + residual in it, as every other compute phase does)."""
    if name == GAMMA_TILES:
        return gamma_dtype(x, weight)
    if name == BETA_TILES:
        return bias.dtype
    if name == RES_TILES and residual is not None:
        return residual.dtype
    return x.dtype if name in (X_TILES, RES_TILES, OUT_TILES) else compute_dtype(x)


def sq_partials(regime: str, Wt: int, k: int, residual: bool, masked: bool = False) -> int:
    """Partial Σx² tiles per row in sq_acc: one, except a streamed row with a residual, whose sum is recomputed a
    block of k at a time, so its squares are accumulated per block (one partial each) and reduced as a 1 x n block.
    `masked` (W not a multiple of 32): the row's last tile is one more partial of its own, reduced with
    its padding columns zeroed by the column mask (sharded / split: on the last slice's core, in sq_total)."""
    full = Wt - 1 if masked else Wt
    if residual and regime == "streamed":
        return -(-full // k) + int(masked)
    return 2 if masked and full > 0 else 1


def ring_entries(
    regime: str,
    C: int,
    Wt: int,
    k: int,
    G: int = 1,
    D: int = 1,
    residual: bool = False,
    rows: int = 1,
    gamma: bool = True,
    beta: bool = False,
    masked: bool = False,
    fused: int = FUSED_NONE,
) -> dict:
    """Allocated entries of every ring the op allocates: per NEO x C for STRIDED
    and self-loop rings, absolute for the ALL rings. In `sharded` the x and out rings (and res_tiles) are borrowed
    from the tensors' shards (not allocated here); in `split` they are allocated, x_tiles (and res_tiles) holding
    the core's slice whole. `Wt` is the shard's (slice's) width, `rows` its tile-rows, G the combine group, D the
    lookahead. With a residual, `xsum` holds what x_tiles would have held: the shard (sharded), the
    row (resident) or a double-buffered block (streamed); x_tiles and res_tiles then only stream into the add.
    Without a weight (`gamma` False) there is no gamma_tiles and no xgamma: x * rinv reads x. With a
    bias (`beta`) beta_tiles holds the core's Wt beta tiles (absolute: an ALL ring, as gamma_tiles) and
    xnorm a block of k per NEO between rinv_scale_block and add_beta. `masked` (W not a multiple of 32):
    reduce_scaler holds the column mask after the scaler, and sq_acc (interleaved) or sq_total (sharded, split) holds the row's
    `sq_partials` tiles. `fused` (`norm_fusion`): FUSED_ROWS drops xgamma; with a bias either fused form
    drops xnorm and holds beta_full, the NEO's Wt expanded beta tiles (per NEO x C)."""
    entries = _ring_entries(regime, C, Wt, k, G, D, rows, masked)
    if masked:
        entries[REDUCE_SCALER] = 2
        entries[XMASK] = STAT_TILES * C
        stat = SQ_TOTAL if regime in COMBINE_REGIMES else SQ_ACC
        entries[stat] = STAT_TILES * sq_partials(regime, Wt, k, residual, masked) * C
    if not gamma:
        del entries[GAMMA_TILES], entries[XGAMMA]
    if beta:
        entries[BETA_TILES] = Wt
        if fused:
            entries[BETA_FULL] = Wt * C
        else:
            entries[XNORM] = XNORM_DEPTH_BLOCKS * k * C
    if fused == FUSED_ROWS and gamma:
        del entries[XGAMMA]
    if residual:
        stream = X_STREAM_DEPTH_BLOCKS * k * C
        if regime in COMBINE_REGIMES:
            entries[XSUM] = rows * Wt * C
            if regime == "split":
                entries[RES_TILES] = rows * Wt * C
        else:
            entries[XSUM] = entries[X_TILES]
            if regime == "resident" and res_stream_tiles():
                stream = res_stream_tiles() * C
            entries[X_TILES] = entries[RES_TILES] = stream
            entries[SQ_ACC] = STAT_TILES * sq_partials(regime, Wt, k, residual, masked) * C
    return entries


def _ring_entries(regime: str, C: int, Wt: int, k: int, G: int, D: int, rows: int = 1, masked: bool = False) -> dict:
    if regime in COMBINE_REGIMES:
        entries = {
            GAMMA_TILES: Wt,
            REDUCE_SCALER: 1,
            SQ_ACC: STAT_TILES * D * C,
            GATHER: D * gather_slot_entries(G, partial_reduced(regime, Wt, masked)) * C,
            SQ_TOTAL: STAT_TILES * C,
            ROW_SUMSQ: STAT_TILES * C,
            RINV_OUT: STAT_TILES * C,
            XGAMMA: XGAMMA_DEPTH_BLOCKS * k * C,
        }
        if regime == "split":
            # The slice comes from an interleaved tensor: x_tiles holds it whole (the sharded compute addresses
            # it as a shard), out_tiles streams it to the writer.
            entries[X_TILES] = rows * Wt * C
            entries[OUT_TILES] = OUT_DEPTH_BLOCKS * k * C
        return entries
    x_per_neo = Wt * X_ROWS_IN_FLIGHT if regime == "resident" else X_STREAM_DEPTH_BLOCKS * k
    return {
        X_TILES: x_per_neo * C,
        GAMMA_TILES: Wt,
        REDUCE_SCALER: 1,
        SQ_ACC: STAT_TILES * C,
        ROW_SUMSQ: STAT_TILES * C,
        RINV: STAT_TILES * C,
        XGAMMA: XGAMMA_DEPTH_BLOCKS * k * C,
        OUT_TILES: OUT_DEPTH_BLOCKS * k * C,
    }


def ring_page_bytes(p: Pages) -> dict:
    return {
        X_TILES: p.x,
        GAMMA_TILES: p.g,
        REDUCE_SCALER: p.i,
        SQ_ACC: p.i,
        ROW_SUMSQ: p.i,
        RINV: p.i,
        XGAMMA: p.i,
        OUT_TILES: p.x,
        GATHER: p.i,
        RINV_OUT: p.i,
        SQ_TOTAL: p.i,
        RES_TILES: p.r or p.x,
        XSUM: p.i,
        BETA_TILES: p.b,
        XNORM: p.i,
        XMASK: p.i,
        BETA_FULL: p.i,
    }


def fits(
    regime: str,
    C: int,
    Wt: int,
    k: int,
    p: Pages,
    budget: int,
    G: int = 1,
    D: int = 1,
    residual: bool = False,
    rows: int = 1,
    gamma: bool = True,
    beta: bool = False,
    fused: int = FUSED_NONE,
) -> bool:
    """Every ring within the ring cap, and the cluster footprint within the L1 budget."""
    entries = ring_entries(regime, C, Wt, k, G, D, residual, rows, gamma, beta, p.w_partial != 0, fused)
    page = ring_page_bytes(p)
    if any(entries[name] * page[name] > RING_MAX_BYTES for name in entries):
        return False
    return sum(entries[name] * page[name] for name in entries) <= budget


def l1_budget(x, weight, bias, out, residual) -> int:
    """The bytes a cluster's rings may take: the unreserved L1 less the call's L1 tensors' share (`l1_tensor_bytes`)."""
    grid = x.device().compute_with_storage_grid_size()
    return ttnn.get_max_worker_l1_unreserved_size() - l1_tensor_bytes((x, weight, bias, out, residual), grid.x * grid.y)


def l1_tensor_bytes(tensors, num_cores: int) -> int:
    """Per-core bytes of the call's L1 tensors (they share the ring region): an interleaved tensor's pages spread
    over the banks, counted as if over the cores; a sharded tensor's whole shard."""
    total, seen = 0, []
    for t in tensors:
        if t is None or any(t is s for s in seen):
            continue  # in place the output is the input: one buffer, counted once
        seen.append(t)
        config = t.memory_config()
        if config.buffer_type != ttnn.BufferType.L1:
            continue
        if config.is_sharded():
            shard_h, shard_w = config.shard_spec.shape
            total += (shard_h // TILE) * (shard_w // TILE) * t.buffer_aligned_page_size()
        else:
            total += -(-t.buffer_num_pages() // num_cores) * t.buffer_aligned_page_size()
    return total


class Placed:
    """The result of an interleaved call before it is allocated: the input's pages (same shape, dtype and layout, so
    the same page count and size) in the buffer `memory_config` names (the result may go to the other interleaved
    buffer). Everything but the placement is the input's."""

    def __init__(self, x, memory_config):
        self._x, self._config = x, memory_config

    def memory_config(self):
        return self._config

    def __getattr__(self, name):
        return getattr(self._x, name)


def gamma_fits(x, weight=None, residual=None, bias=None, out=None) -> bool:
    """The gamma ALL ring holds the weight a core reads whole (Wt tiles of the core: the whole row on the rows path,
    the core's column slice on the sharded and split paths): a wider one is refused (a `gamma-streamed` regime is not
    built). A float32 weight's tiles are twice a bfloat16 one's, so the rows path holds half the width; the regime
    selection already counts the gamma ring in its fit, so this asks it. Without a weight there is no gamma ring:
    only the selection's own fit is asked. A bias's beta ring is held the same way.
    `out` is where the result goes (the input itself, or a `Placed` in the other buffer): its L1 bytes
    and its DRAM-ness enter the budget and the bound exactly as the allocated result's will."""
    try:
        blocking = select_blocking(x, weight, x if out is None else out, residual=residual, bias=bias)
    except NotImplementedError:
        return False
    p = pages_of(x, weight, bias)
    return (weight is None or blocking.Wt * p.g <= RING_MAX_BYTES) and (
        bias is None or blocking.Wt * p.b <= RING_MAX_BYTES
    )


# ---------------------------------------------------------------------------
# Work distribution and the selection function
# ---------------------------------------------------------------------------


def next_pow2(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


def split_rows(num_rows, grid_size, C):
    """(core set, {core: tile-rows}, {core: first tile-row}), dealing whole rounds of C units to the clusters, so
    that only the last round of the last cluster can be short."""
    num_units = -(-num_rows // ROWS_PER_UNIT)
    num_rounds = -(-num_units // C)
    _, all_cores, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(
        grid_size, num_rounds, row_wise=True
    )
    counts, starts, start = {}, {}, 0
    for group, per_core in ((group_1, per_core_1), (group_2, per_core_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            counts[core], starts[core] = min(per_core * C * ROWS_PER_UNIT, num_rows - start), start
            start += counts[core]
    return all_cores, counts, starts


@dataclass(frozen=True)
class Blocking:
    reader_threads: int
    compute_threads: int
    writer_threads: int
    regime: str  # "resident", "streamed", "sharded" (width or block) or "split"
    norm_block_tiles: int
    Wt: int  # tiles of a row this core holds: the whole row, or (sharded) its column slice
    num_rows: int
    core_set: object
    counts: dict
    starts: dict
    groups: tuple = ()  # sharded / split: the combine groups, each its cores in slice order (core 0 combines)
    rows_in_flight: int = 1  # sharded / split: the combine's lookahead D
    residual: bool = False  # x + residual is normalized (the add_residual block, rings res_tiles and xsum)
    row_tiles: int = 0  # split: tiles of a whole row of the tensor (the page pitch of a slice's rows)
    gamma: bool = True  # a weight scales the result (rings gamma_tiles and xgamma); False: weight=None
    beta: bool = False  # a bias is added after the scaling (rings beta_tiles and xnorm)
    gamma_mcast: bool | None = None  # a pinned split's word on gamma-multicast; None: the knob GAMMA_MULTICAST

    @property
    def group(self) -> tuple:
        """The first combine group (the only one of a sharded input)."""
        return self.groups[0] if self.groups else ()


def norm_block_tiles(
    regime: str,
    C: int,
    Wt: int,
    p: Pages,
    budget: int,
    G: int = 1,
    D: int = 1,
    residual: bool = False,
    rows: int = 1,
    gamma: bool = True,
    beta: bool = False,
) -> int:
    """k: the coarsest normalize block that fits every ring cap and the budget and NORM_BLOCK_TILES_MAX, then the
    largest divisor of Wt not above it. A divisor keeps every block the same width, so an indexed block window (x*gamma's xgamma block, a
    streamed x block) never straddles the end of its ring.
    """
    k_max = 1
    for k in range(Wt, 0, -1):
        if fits(regime, C, Wt, k, p, budget, G, D, residual, rows, gamma, beta):
            k_max = k
            break
    k_max = min(k_max, NORM_BLOCK_TILES_MAX)
    if _FORCE_NORM_BLOCK_TILES is not None:
        k_max = max(1, min(k_max, _FORCE_NORM_BLOCK_TILES))
    return max(d for d in range(1, k_max + 1) if Wt % d == 0)


# The ways the op can split a call, by name, with the regime this module builds for each and whether gamma goes by
# multicast (gamma-multicast is built and off: only a pinned split turns it on).
#   rows-resident        tile-rows over clusters, then the C NEOs of a cluster; a NEO's row read once and held for
#                        its sum of squares and its normalize; the whole weight read by every engaged cluster
#   rows-streamed        as rows-resident, but a row too wide to hold is read twice, for its sum of squares and to
#                        normalize it, a block of k tiles at a time
#   width-split-combine  an interleaved input of few wide tile-rows: G cores per tile-row each read its column slice
#                        through the accessors, and the partial sums are combined across the group
#   sharded-width        a width-sharded L1 input: each core normalizes its own shard in place, the partial sums of
#                        the shard grid's cores combined across it
#   sharded-block        a block-sharded L1 input: sharded-width with one combine group per row block of cores
#   ...+gamma-multicast  the rows split with the weight read by one cluster and its tiles multicast into every other
#                        engaged cluster
SPLIT_REGIMES = {
    "rows-resident": ("resident", False),
    "rows-streamed": ("streamed", False),
    "width-split-combine": ("split", False),
    "sharded-width": ("sharded", False),
    "sharded-block": ("sharded", False),
    "rows-resident+gamma-multicast": ("resident", True),
    "rows-streamed+gamma-multicast": ("streamed", True),
}
_ROWS_SPLIT = {"resident": "rows-resident", "streamed": "rows-streamed", "split": "width-split-combine"}

# None: the op picks the split. A split's name here makes every call build that split instead (a test switch, as
# `_FORCE_REGIME`); a split that cannot take the call raises ValueError.
PINNED_SPLIT = None


def split_name(blocking: Blocking, x) -> str:
    """The split a blocking is, by name (a key of SPLIT_REGIMES)."""
    if blocking.regime == "sharded":
        return "sharded-block" if is_block_sharded(x) else "sharded-width"
    name = _ROWS_SPLIT[blocking.regime]
    return name + "+gamma-multicast" if gamma_multicast(blocking) else name


def select_blocking(x, weight, out, *, residual=None, bias=None, threads=None, split=None) -> Blocking:
    """The thread plan, the regime and the block knobs for one call. `split` (else PINNED_SPLIT) names a split to
    build instead of the op's pick: a split that cannot take the call raises ValueError with the predicate that
    failed. Neither set: the op's own pick."""
    split = PINNED_SPLIT if split is None else split
    if split is not None:
        return _pinned_blocking(split, x, weight, out, residual=residual, bias=bias, threads=threads)
    if is_sharded(x):
        return select_sharded_blocking(x, weight, out, residual=residual, bias=bias)
    return _select_interleaved(x, weight, out, residual=residual, bias=bias, threads=threads, forced=_FORCE_REGIME)


def _pinned_blocking(split, x, weight, out, *, residual, bias, threads) -> Blocking:
    """The blocking of a pinned split: the same selection, its regime forced (the switch the regime-pinned tests use,
    `_FORCE_REGIME`), or ValueError where the split cannot take the call."""
    if split not in SPLIT_REGIMES:
        raise ValueError(f"rms_norm has no split {split!r} (splits: {sorted(SPLIT_REGIMES)})")
    regime, mcast = SPLIT_REGIMES[split]
    try:
        if regime == "sharded":
            layout = "block" if split == "sharded-block" else "width"
            if not (is_block_sharded(x) if layout == "block" else is_width_sharded(x)):
                raise ValueError(
                    f"{split} takes a {layout}-sharded input; this one is " f"{x.memory_config().memory_layout}"
                )
            blocking = select_sharded_blocking(x, weight, out, residual=residual, bias=bias)
        else:
            if is_sharded(x):
                raise ValueError(
                    f"{split} takes an interleaved input; this one is {x.memory_config().memory_layout} "
                    "(a sharded input runs sharded-width or sharded-block)"
                )
            blocking = _select_interleaved(x, weight, out, residual=residual, bias=bias, threads=threads, forced=regime)
    except NotImplementedError as exc:
        raise ValueError(f"{split} cannot take the call: {exc}") from exc
    if regime == "split" or regime == "sharded":
        return blocking
    from dataclasses import replace

    blocking = replace(blocking, gamma_mcast=mcast)
    if mcast and not gamma_multicast(blocking):
        raise ValueError(
            f"{split} needs a weight and more than one engaged cluster: weight "
            f"{'given' if blocking.gamma else 'None'}, {blocking.core_set.num_cores()} cluster(s)"
        )
    return blocking


def _select_interleaved(x, weight, out, *, residual, bias, threads, forced) -> Blocking:
    """An interleaved call: width-split-combine where it pays, else the rows path (`forced`: a regime pinned)."""
    res, gam, bet = residual is not None, weight is not None, bias is not None
    Wt = x.padded_shape[-1] // TILE
    num_rows = x.buffer_num_pages() // Wt
    p = pages_of(x, weight, bias, residual)
    grid = x.device().compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    num_units = -(-num_rows // ROWS_PER_UNIT)
    budget = l1_budget(x, weight, bias, out, residual)
    if forced in (None, "split") and threads is None:
        split = select_split_blocking(x, out, Wt, num_rows, p, grid, budget, res, gam, bet)
        if split is not None:
            return split
        if forced == "split":
            raise NotImplementedError(
                f"rms_norm: {num_rows} tile-rows of {Wt} tiles cannot be split across cores (width-split-combine "
                f"needs Wt >= {WIDTH_SPLIT_MIN_ROW_TILES}, a group G dividing Wt with tile-rows x G <= {num_cores} "
                f"cores and G at least the smallest group worth a combine on this bound, and the slice to fit)"
            )
    R, C, W = select_plan(x, out, Wt, num_units, num_cores, threads=threads)

    if forced is not None:
        regime = forced
    elif fits("resident", C, Wt, 1, p, budget, residual=res, gamma=gam, beta=bet):
        regime = "resident"
    else:
        regime = "streamed"
    if not fits(regime, C, Wt, 1, p, budget, residual=res, gamma=gam, beta=bet):
        raise NotImplementedError(f"rms_norm: a row of {Wt} tiles does not fit a cluster's L1 in the {regime} regime")
    k = norm_block_tiles(regime, C, Wt, p, budget, residual=res, gamma=gam, beta=bet)

    core_set, counts, starts = split_rows(num_rows, grid, C)
    return Blocking(R, C, W, regime, k, Wt, num_rows, core_set, counts, starts, residual=res, gamma=gam, beta=bet)


def split_group(num_rows: int, Wt: int, num_cores: int, page_bytes: int = 0, bound: str = "compute") -> int:
    """width-split-combine: G, the cores that share one tile-row, or 1 for the rows path. One group per tile-row
    (`num_rows * G <= num_cores`: a grid the tile-rows alone would leave under-filled), every slice the same whole
    number of tiles (G divides Wt). A slice wider than WIDTH_SPLIT_WIDE_SLICE_TILES at WIDTH_SPLIT_MAX_GROUP lets G
    grow to WIDTH_SPLIT_WIDE_MAX_GROUP (in DRAM only while that slice's bytes, `page_bytes` a tile, are within
    WIDTH_SPLIT_WIDE_MAX_SLICE_BYTES)."""
    if Wt < WIDTH_SPLIT_MIN_ROW_TILES or num_rows < 1:
        return 1

    def largest_divisor(max_group):
        cap = min(num_cores // num_rows, max_group, Wt // WIDTH_SPLIT_MIN_SLICE_TILES)
        return max([d for d in range(1, cap + 1) if Wt % d == 0] or [1])

    G = largest_divisor(WIDTH_SPLIT_MAX_GROUP)
    max_bytes = WIDTH_SPLIT_WIDE_MAX_SLICE_BYTES[bound]
    if Wt // G > WIDTH_SPLIT_WIDE_SLICE_TILES and (max_bytes is None or Wt // G * page_bytes <= max_bytes):
        G = max(G, largest_divisor(WIDTH_SPLIT_WIDE_MAX_GROUP))
    return G


def rows_streamed(x, out, Wt: int, num_rows: int, p: Pages, budget: int, res: bool, gam: bool, bet: bool) -> bool:
    """Whether the rows path would run `streamed` (its resident row does not fit at the plan's C): the regime choice
    of `select_blocking` for an unforced call."""
    grid = x.device().compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    _, C, _ = select_plan(x, out, Wt, -(-num_rows // ROWS_PER_UNIT), num_cores)
    return not fits("resident", C, Wt, 1, p, budget, residual=res, gamma=gam, beta=bet)


def select_split_blocking(
    x, out, Wt: int, num_rows: int, p: Pages, grid, budget: int, res: bool, gam: bool = True, bet: bool = False
):
    """width-split-combine on an interleaved input, or None when the rows path is kept: tile-row g goes to group g,
    G consecutive cores (row-major over the grid), core i of the group taking columns [i * Wt/G, (i+1) * Wt/G).
    The smallest G worth it is WIDTH_SPLIT_MIN_GROUP by the bound, or WIDTH_SPLIT_STREAMED_MIN_GROUP where the rows
    path would read x twice (`rows_streamed`)."""
    bound = plan_bound(x, out)
    G = split_group(num_rows, Wt, grid.x * grid.y, p.x, bound)
    min_group = max(2, WIDTH_SPLIT_MIN_GROUP[bound])
    if (
        G < min_group
        and G >= max(2, WIDTH_SPLIT_STREAMED_MIN_GROUP)
        and rows_streamed(x, out, Wt, num_rows, p, budget, res, gam, bet)
    ):
        min_group = max(2, WIDTH_SPLIT_STREAMED_MIN_GROUP)
    if G < min_group:
        return None
    R, C, W = SPLIT_THREADS
    Ws, rows = Wt // G, 1
    D = max(1, min(COMBINE_ROWS_IN_FLIGHT, rows))
    if not fits("split", C, Ws, 1, p, budget, G, D, res, rows, gam, bet):
        return None
    k = norm_block_tiles("split", C, Ws, p, budget, G, D, res, rows, gam, bet)
    core_set = ttnn.num_cores_to_corerangeset(num_rows * G, grid, True)
    cores = ttnn.corerange_to_cores(core_set, None, True)
    groups = tuple(tuple(cores[g * G : (g + 1) * G]) for g in range(num_rows))
    counts = {c: rows for c in cores}
    starts = {c: g * rows for g, group in enumerate(groups) for c in group}
    return Blocking(
        R, C, W, "split", k, Ws, rows, core_set, counts, starts, groups, D, res, row_tiles=Wt, gamma=gam, beta=bet
    )


# ---------------------------------------------------------------------------
# sharded-width / sharded-block: geometry and selection
# ---------------------------------------------------------------------------


def is_width_sharded(x) -> bool:
    return x.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED


def is_block_sharded(x) -> bool:
    return x.memory_config().memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED


def is_sharded(x) -> bool:
    """The input the sharded regime runs on: width- or block-sharded (a width shard is a block shard of one row
    block)."""
    return is_width_sharded(x) or is_block_sharded(x)


def shard_cores(x) -> list:
    """The cores of a sharded tensor in shard order (the shard spec's orientation): shard s is row block
    s // slices, column slice s % slices (`shard_groups`)."""
    spec = x.memory_config().shard_spec
    return ttnn.corerange_to_cores(spec.grid, None, spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)


def shard_tiles(x) -> tuple:
    """(tile-rows, tile-columns) of one shard."""
    shard_h, shard_w = x.memory_config().shard_spec.shape
    return shard_h // TILE, shard_w // TILE


def shard_slices(x) -> int:
    """Column slices of a row: the width of the input in shards (1 row block of every core for width sharding)."""
    return (x.padded_shape[-1] // TILE) // shard_tiles(x)[1]


def shard_groups(x) -> tuple:
    """The combine groups of a sharded input: one per row block (the cores that hold the same tile-rows), each its
    cores in column-slice order, so core 0 of a group holds slice 0 and combines. Width sharding is one group (the
    shard grid); block sharding (ROW_MAJOR) one per row of cores, (COL_MAJOR) one per column of cores."""
    cores, n = shard_cores(x), shard_slices(x)
    return tuple(tuple(cores[g * n : (g + 1) * n]) for g in range(len(cores) // n))


def sharded_refusal(x):
    """Why a sharded input cannot run here, or None. Shard geometry is read from the input's shard spec (never from a
    program config, which only repeats it). The shards tile the padded tensor exactly: whole tiles, every row block
    the same tile-rows and every slice the same tiles (a last shard of padding is not built)."""
    rows, slice_w = shard_tiles(x)
    Wt = x.padded_shape[-1] // TILE
    num_rows = x.buffer_num_pages() // Wt
    cores = shard_cores(x)
    slices = Wt // slice_w if slice_w else 0
    if (
        slice_w == 0
        or rows == 0
        or slices * slice_w != Wt
        or len(cores) % slices
        or (len(cores) // slices) * rows != num_rows
    ):
        return (
            f"rms_norm: a shard of {rows} x {slice_w} tiles on {len(cores)} cores does not tile the input's "
            f"{num_rows} x {Wt} tiles evenly (uneven shards are not built)"
        )
    return None


def select_sharded_blocking(x, weight, out, *, residual=None, bias=None) -> Blocking:
    """sharded-width / sharded-block: the shard is the block; one combine group per row block, the G cores that
    share its tile-rows, in slice order."""
    R, C, W = SHARDED_THREADS
    rows, Wt = shard_tiles(x)
    groups = shard_groups(x)
    G, D = len(groups[0]), max(1, min(COMBINE_ROWS_IN_FLIGHT, rows))
    res, gam, bet = residual is not None, weight is not None, bias is not None
    p = pages_of(x, weight, bias, residual)
    budget = l1_budget(x, weight, bias, out, residual)
    if not fits("sharded", C, Wt, 1, p, budget, G, D, res, rows, gam, bet):
        raise NotImplementedError(f"rms_norm: a shard of {rows} x {Wt} tiles does not fit a cluster's L1")
    k = norm_block_tiles("sharded", C, Wt, p, budget, G, D, res, rows, gam, bet)
    core_set = x.memory_config().shard_spec.grid
    cores = [c for group in groups for c in group]
    counts = {core: rows for core in cores}
    starts = {core: 0 for core in cores}
    return Blocking(R, C, W, "sharded", k, Wt, rows, core_set, counts, starts, groups, D, res, gamma=gam, beta=bet)


RECT_FIELDS = ("rect_x0", "rect_y0", "rect_x1", "rect_y1", "rect_dests")


def _ranges_of(cores) -> list:
    """Logical (x0, y0, x1, y1) rectangles covering exactly a set of cores (a split group, a block-sharded row block):
    each grid row's runs of consecutive columns, stacked onto the rectangle above that spans the same columns."""
    rects = []
    for y in sorted({c.y for c in cores}):
        xs = sorted(c.x for c in cores if c.y == y)
        runs, lo = [], xs[0]
        for a, b in zip(xs, xs[1:] + [None]):
            if b != a + 1:
                runs.append((lo, a))
                lo = b
        for x0, x1 in runs:  # stack a run onto the rectangle ending on the row above with its columns
            above = next((i for i, r in enumerate(rects) if r[3] == y - 1 and (r[0], r[2]) == (x0, x1)), None)
            if above is None:
                rects.append((x0, y, x1, y))
            else:
                rects[above] = (x0, rects[above][1], x1, y)
    return rects


def combine_send_word(group_index: int, combiner_noc, is_combiner: int) -> int:
    """What the combine kernel's first send reads, packed into one runtime argument (each runtime argument is a load
    on the hart, and the kernel's first statements are on the call's critical chain): the core's index in its group,
    the NoC coordinates of the group's combiner and whether this core is it, a byte each."""
    if not (0 <= group_index < 256 and 0 <= combiner_noc.x < 256 and 0 <= combiner_noc.y < 256):
        raise NotImplementedError("rms_norm: a combine group's index and coordinates are a byte each in send_word")
    return group_index | combiner_noc.x << 8 | combiner_noc.y << 16 | int(bool(is_combiner)) << 24


def rect_word(rect) -> int:
    """A multicast rectangle as ONE runtime argument of the self-rings combine kernel (each runtime argument is a
    load on the hart): the NoC coordinates x0, y0, x1, y1 six bits each, the destination count above them."""
    x0, y0, x1, y1, n = rect
    if not (all(0 <= v < 64 for v in (x0, y0, x1, y1)) and 0 <= n < 256):
        raise NotImplementedError("rms_norm: a multicast rectangle's coordinates and count do not fit rect_word")
    return x0 | y0 << 6 | x1 << 12 | y1 << 18 | n << 24


def multicast_rects(device, blocking: Blocking) -> list:
    """Each combine group as NoC rectangles for the rinv multicast: (x0, y0, x1, y1, destinations) per core range,
    the groups one after the other, each padded to the same count with empty ranges (no destinations), so group g's
    are entries [g * n, (g + 1) * n). A width-sharded input's one group is its shard grid's ranges; a block-sharded
    input's groups are its row blocks. A multicast does not
    write its sender, so the combiner's own range counts one destination less (the combiner writes itself apart)."""
    if blocking.regime == "sharded" and len(blocking.groups) == 1:
        per_group = [[(r.start.x, r.start.y, r.end.x, r.end.y) for r in blocking.core_set.ranges()]]
    else:
        per_group = [_ranges_of(group) for group in blocking.groups]
    n = max(len(r) for r in per_group)
    rects = []
    for group, ranges in zip(blocking.groups, per_group):
        combiner = group[0]
        for x0, y0, x1, y1 in ranges:
            a = device.worker_core_from_logical_core(ttnn.CoreCoord(x0, y0))
            b = device.worker_core_from_logical_core(ttnn.CoreCoord(x1, y1))
            cores = (x1 - x0 + 1) * (y1 - y0 + 1)
            inside = x0 <= combiner.x <= x1 and y0 <= combiner.y <= y1
            rects.append((min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y), cores - int(inside)))
        rects += [(0, 0, 0, 0, 0)] * (n - len(ranges))
    return rects, n


# ---------------------------------------------------------------------------
# The program
# ---------------------------------------------------------------------------


def gamma_row_read_bytes(weight, whole_pages: bool) -> int:
    """Bytes the weight reader fetches at the head of faces 0 and 1 of a tile-layout weight's page: row 0 of a face
    (16 values), widened to the weight buffer's alignment; the whole page when GAMMA_TILE_ROW_READ is off, when the
    caller asks for whole pages (a sharded input, a narrow split slice), when the widened window would not stay
    inside a face, or for a row-major weight (unused there)."""
    page = weight.buffer_page_size()
    if weight.layout != ttnn.TILE_LAYOUT or not GAMMA_TILE_ROW_READ or whole_pages:
        return page
    in_dram = weight.memory_config().buffer_type == ttnn.BufferType.DRAM
    align = ttnn.get_dram_alignment() if in_dram else ttnn.get_l1_alignment()
    face_row = 16 * ttnn.tile_size(weight.dtype) // (TILE * TILE)  # 16 values of the weight's dtype
    window = -(-face_row // align) * align
    return window if window <= page // 4 else page


def gamma_whole_pages(regime: str, Wt: int) -> bool:
    """A tile weight read as whole pages rather than row 0 of faces 0 and 1: a sharded core, a narrow split slice."""
    return regime == "sharded" or (regime == "split" and Wt < SPLIT_GAMMA_ROW_READ_MIN_TILES)


def stick_copies(bound: str, Wt: int) -> bool:
    """Whether a core holding Wt gamma tiles reads each stick once and lands it by local copies (GAMMA_STICK_COPIES),
    on a call of `bound` (`plan_bound`)."""
    return GAMMA_STICK_COPIES and bound == "dram" and Wt >= GAMMA_STICK_COPIES_MIN_TILES


def stick_landings(bound: str, regime: str, Wt: int) -> int:
    """The faces each 32-gamma stick is landed in (row 0 of faces 0 and 1, or of every face)."""
    if stick_copies(bound, Wt):
        return GAMMA_STICK_COPY_LANDINGS
    if regime == "split":
        return SPLIT_GAMMA_STICK_LANDINGS
    return ROWS_GAMMA_STICK_LANDINGS if regime in ("resident", "streamed") else GAMMA_STICK_LANDINGS


def gamma_page_reads(blocking: Blocking, x, weight, out) -> int:
    """The weight's page reads per call, over every engaged core (what the weight reader issues): a row-major weight's
    stick is read once per landing, or once with the copy form; a tile weight's page once (whole) or twice (row 0 of
    faces 0 and 1); a multicast leaves one reading core."""
    if weight is None:
        return 0
    Wt = blocking.Wt
    if weight.layout == ttnn.TILE_LAYOUT:
        whole = gamma_row_read_bytes(weight, gamma_whole_pages(blocking.regime, Wt)) >= weight.buffer_page_size()
        per_tile = 1 if whole else 2
    else:
        bound = plan_bound(x, out)
        per_tile = 1 if stick_copies(bound, Wt) else stick_landings(bound, blocking.regime, Wt)
    readers = 1 if gamma_multicast(blocking) else len(blocking.counts)
    return readers * Wt * per_tile


def gamma_multicast(blocking: Blocking) -> bool:
    """Whether the weight reader's gamma goes by multicast (GAMMA_MULTICAST): a weight, the rows path, and more than
    one engaged cluster to send it to. A pinned split says whether it wants it (`Blocking.gamma_mcast`)."""
    wanted = GAMMA_MULTICAST if blocking.gamma_mcast is None else blocking.gamma_mcast
    return wanted and blocking.gamma and blocking.regime not in COMBINE_REGIMES and blocking.core_set.num_cores() > 1


def fp32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _dm_config(make, explicit_rings=()):
    # Implicit sync is a ring's default on a data-movement kernel; a kernel that keeps a ring's credits itself
    # opts that ring out.
    hw = make()
    if explicit_rings:
        hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
            disable_dfb_implicit_sync_for=list(explicit_rings)
        )
    return hw


# The read window. On a rows-program call (rows-resident, rows-streamed) whose x is in DRAM and that engages more than
# READ_WINDOW_CLUSTERS = K clusters, the cluster holding row-block i issues its first round's reads only once the
# cluster K places before it has issued its own (one semaphore increment per reader hart, the reader's
# RMS_NORM_READ_WINDOW path), so at most K clusters' reads are outstanding at the start. K is the smallest power of two
# whose clusters' reader harts together fill the DRAM read rate. Signalling at the landing of the reads rather than at
# their issue, a smaller or a larger K, and gating every round instead of the first were each slower. A call on K
# clusters or fewer has no semaphore and no define (the wiring alone, nothing gated, costs). An L1 input reads no DRAM,
# which is what the window rations: it is never gated.
READ_WINDOW_CLUSTERS = 16
READ_WINDOW_ROUNDS = 1  # rounds of a cluster that are gated: the first (its fill is a first-round cost)


def read_window(blocking, x) -> int:
    """K when the reader runs the read window on this blocking (READ_WINDOW_CLUSTERS), else 0."""
    on = (
        blocking.regime in ("resident", "streamed")
        and x.memory_config().buffer_type == ttnn.BufferType.DRAM
        and len(blocking.counts) > READ_WINDOW_CLUSTERS
    )
    return READ_WINDOW_CLUSTERS if on else 0


def read_window_args(device, cores, counts, C, K, gated_rounds):
    """Per-core reader arguments of the window: cores in row order; cluster i waits for cluster i - K and signals
    cluster i + K, for the first min(gated_rounds, own rounds, the other's rounds) rounds."""
    n = len(cores)
    rounds = [rms_rounds(counts[c], C) for c in cores]
    noc = [device.worker_core_from_logical_core(c) for c in cores]
    waits, signals, nx, ny = {}, {}, {}, {}
    for i, c in enumerate(cores):
        waits[c] = min(gated_rounds, rounds[i], rounds[i - K]) if i >= K else 0
        signals[c] = min(gated_rounds, rounds[i], rounds[i + K]) if i + K < n else 0
        target = noc[i + K] if i + K < n else noc[i]
        nx[c], ny[c] = target.x, target.y
    return {"rw_waits": waits, "rw_signals": signals, "rw_next_x": nx, "rw_next_y": ny}


def rms_rounds(rows: int, C: int) -> int:
    """Rounds a cluster's NEOs run (kernels/rms_norm_rows.hpp, rounds)."""
    units = -(-rows // ROWS_PER_UNIT)
    return -(-units // C)


def takes_self_rings(x, weight, out, blocking, residual=None, bias=None, config=None) -> bool:
    """Whether the call runs the self-rings program: the program builder's own decision, from the predicates it asks
    in the order it asks them (test_rms_norm_self_rings.py holds the two together)."""
    regime = blocking.regime
    if regime != "sharded":
        return False
    C, Wt, k = blocking.compute_threads, blocking.Wt, blocking.norm_block_tiles
    G, D = len(blocking.group), blocking.rows_in_flight
    has_gamma, has_beta, has_res = weight is not None, bias is not None, residual is not None
    p = pages_of(x, weight, bias, residual)
    masked = p.w_partial != 0
    reduced = partial_reduced(regime, Wt, masked)
    budget = l1_budget(x, weight, bias, out, residual)
    fused = norm_fusion(blocking, x, config)
    if fused and not fits(regime, C, Wt, k, p, budget, G, D, has_res, blocking.num_rows, has_gamma, has_beta, fused):
        fused = FUSED_NONE
    entries = ring_entries(regime, C, Wt, k, G, D, has_res, blocking.num_rows, has_gamma, has_beta, masked, fused)
    no_scaler = REDUCE_SCALER in entries and combine_no_scaler(regime, x, weight, residual, reduced, masked, fused)
    rows_stat = stat_rows(no_scaler, G)
    sr_bytes = ((2 * Wt if has_gamma else 0) + 3 * D) * ring_page_bytes(p)[SQ_ACC]
    return (
        self_rings_form(
            regime, C, has_gamma, has_beta, has_res, masked, fused, rows_stat, False, bool(gamma_multicast(blocking))
        )
        and sr_bytes <= RING_MAX_BYTES
        and sr_bytes <= budget
    )


def _self_rings_program(
    x,
    weight,
    out,
    blocking,
    epsilon,
    defines,
    compute_hw,
    compute_ct_args,
    compute_schema,
    page,
    borrowed,
    tensor_parameters,
    landing_args,
    gamma_args,
    scaler_bits,
    p,
    gathered,
    reduced,
    inplace,
    residual,
    bias,
    config,
):
    """The self-rings program: the borrowed-shard program with no ring between a data-movement kernel and the
    compute."""
    Wt, D, G = blocking.Wt, blocking.rows_in_flight, len(blocking.group)
    has_gamma = weight is not None
    names = (SQ_ACC, GATHER) + ((GAMMA_TILES, XGAMMA) if has_gamma else ())
    dtypes = {ring_dtype(n, x, weight, bias, residual) for n in names}
    if len(dtypes) != 1 or len({page[n] for n in names}) != 1:
        raise NotImplementedError("rms_norm self_rings: the scratch ring holds one format")
    tile_bytes, dtype = page[SQ_ACC], dtypes.pop()
    slots_at = Wt if has_gamma else 0  # gamma's tiles ahead of the row slots; the x * gamma run behind them
    entries = 2 * slots_at + 3 * D
    if entries * tile_bytes > RING_MAX_BYTES:
        raise NotImplementedError("rms_norm self_rings: the scratch ring is over the ring cap")
    dfbs = [
        E.DataflowBufferSpec(unique_id=SCRATCH, entry_size=tile_bytes, num_entries=entries, data_format_metadata=dtype)
    ]
    dfbs += [dfb_spec_from_sharded_tensor(ring, t, borrowed_from=name) for ring, name, t in borrowed]
    rings = [ring for ring, _, _ in borrowed] + [SCRATCH]
    # No word for rinv's arrival: its count rides its tile.
    sem_names = (
        [sem_partials(s) for s in range(D)]
        + [SEM_PARTIAL_READY, SEM_RINV_READY, SEM_RING_BASE]
        + ([SEM_WEIGHTS_READY, SEM_RING_BASE_W] if has_gamma else [])
    )  # the weight reader's words
    sem_id = {n: i for i, n in enumerate(sem_names)}  # ids in the order of the ProgramSpec's list
    semaphores = [E.SemaphoreSpec(unique_id=name, target_nodes=blocking.core_set) for name in sem_names]
    bind = lambda ns: [E.KernelSpec.SemaphoreBinding(semaphore_spec_name=n, accessor_name=n) for n in ns]  # noqa: E731
    sr_defines = {**defines, "RMS_NORM_SELF_RINGS": "1"}
    if os.environ.get("RMS_NORM_SR_ZONES"):  # the structure's profiler zones (SR_ZONE in its kernels): free when off
        sr_defines["RMS_NORM_SR_ZONES"] = "1"
    options = E.KernelSpec.CompilerOptions(defines=sr_defines)
    float_rings = [n for n, f in ((X_TILES, x.dtype), (OUT_TILES, out.dtype), (SCRATCH, dtype)) if f == ttnn.float32]
    unpack_modes = {n: E.UnpackMode.UnpackToSrc for n in float_rings} if dest_32_bit(x, config) else {}
    sem_args = {
        "sr_sem_partials": sem_id[sem_partials(0)],
        "sr_sem_partial_ready": sem_id[SEM_PARTIAL_READY],
        "sr_sem_rinv_ready": sem_id[SEM_RINV_READY],
        "sr_sem_base": sem_id[SEM_RING_BASE],
        "sr_sem_weights": sem_id.get(SEM_WEIGHTS_READY, 0),
        "sr_sem_base_w": sem_id.get(SEM_RING_BASE_W, 0),
    }
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "rms_norm_compute.cpp"),
        hw_config=compute_hw(unpack_modes),
        num_threads=1,
        compiler_options=options,
        dfb_bindings=[b for n in rings for b in (E.producer_of(n, n), E.consumer_of(n, n))],
        # early_pop: the cross-ring program's (this one credits no shard and has no gamma ring to release)
        compile_time_args={
            **compute_ct_args,
            "early_pop": 0,
            "sr_entries": entries,
            **sem_args,
            "norm_dest_block": self_rings_dest_block(x),  # a slice's tiles in one DEST window
            "sr_dry_stat": int(self_rings_dry_statistic(blocking)),  # the first statistic once dry
            "sr_slots_at": slots_at,
            "sr_tile_bytes": tile_bytes,
        },  # where a slot's rinv tile ends
        runtime_arg_schema=compute_schema,
    )
    weight_reader = (
        E.KernelSpec(
            unique_id="weight_reader",
            source=str(KERNEL_DIR / "rms_norm_weight_reader.cpp"),
            hw_config=_dm_config(E.create_reader_datamovement_config),
            num_threads=WEIGHT_READER_THREADS,
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="weight", accessor_name="weight")],
            semaphore_bindings=bind([SEM_RING_BASE_W, SEM_WEIGHTS_READY]),
            compiler_options=options,
            compile_time_args={
                **landing_args,
                **gamma_args,
                "scaler_bits": scaler_bits,
                "width_partial": p.w_partial,
                "tile_bytes": tile_bytes,
                "sr_sem_base": sem_id[SEM_RING_BASE_W],
            },
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["gamma_tile_start", "makes_scaler"]),
        )
        if has_gamma
        else None
    )  # no weight: nothing to land, no kernel
    rects, rects_per_group = multicast_rects(x.device(), blocking)
    all_group_cores = [c for group in blocking.groups for c in group]
    combine = E.KernelSpec(
        unique_id="combine",
        source=str(KERNEL_DIR / "rms_norm_combine_self.cpp"),
        hw_config=_dm_config(E.create_writer_datamovement_config),
        num_threads=COMBINE_THREADS,
        compiler_options=options,
        semaphore_bindings=bind([n for n in sem_names if n not in (SEM_WEIGHTS_READY, SEM_RING_BASE_W)]),
        compile_time_args={
            "group_cores": G,
            "groups": len(blocking.groups),
            "rows_in_flight": D,
            "mcast_rects": rects_per_group,
            "slots_at": slots_at,
            "tile_bytes": tile_bytes,
            "sr_sem_base": sem_id[SEM_RING_BASE],
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["group_id", "send_word"],
            common_runtime_arg_names=["num_rows"],
            common_runtime_array_args=[E.KernelSpec.RuntimeArgSchema.ArrayArgDecl(name="rect_word", size=len(rects))],
        ),
    )
    kernels = ([weight_reader] if has_gamma else []) + [compute, combine]
    counts = blocking.counts
    cores = list(counts)
    combiners = {group[0] for group in blocking.groups}
    is_combiner = {c: int(c in combiners) for c in cores}
    slice_index = {c: i for group in blocking.groups for i, c in enumerate(group)}
    group_id = {c: g for g, group in enumerate(blocking.groups) for c in group}
    last_slice = {c: int(i == len(group) - 1) for group in blocking.groups for i, c in enumerate(group)}
    device = x.device()
    combiner_noc = {c: device.worker_core_from_logical_core(group[0]) for group in blocking.groups for c in group}
    spec = E.ProgramSpec(
        name="rms_norm_sharded_self",
        kernels=kernels,
        dataflow_buffers=dfbs,
        semaphores=semaphores,
        tensor_parameters=tensor_parameters,
        work_units=[
            E.WorkUnitSpec(name="main", kernels=[kern.unique_id for kern in kernels], target_nodes=blocking.core_set)
        ],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(
                kernel="compute",
                runtime_arg_values={"num_rows": counts, "is_combiner": is_combiner, "last_slice": last_slice},
                common_runtime_arg_values={
                    "inv_width_bits": fp32_bits(1.0 / logical_width(x)),
                    "eps_bits": fp32_bits(epsilon),
                },
            ),
            *(
                [
                    E.KernelRunArgs(
                        kernel="weight_reader",
                        runtime_arg_values={
                            "gamma_tile_start": {c: i * Wt for c, i in slice_index.items()},
                            "makes_scaler": is_combiner,
                        },
                    )
                ]
                if has_gamma
                else []
            ),
            E.KernelRunArgs(
                kernel="combine",
                runtime_arg_values={
                    "group_id": group_id,
                    "send_word": {c: combine_send_word(slice_index[c], combiner_noc[c], is_combiner[c]) for c in cores},
                },
                common_runtime_arg_values={"num_rows": blocking.num_rows},
                common_runtime_array_arg_values={"rect_word": [rect_word(r) for r in rects]},
            ),
        ]
    )
    return spec, run_args, tensor_indices(residual, inplace, weight, bias)


def _rows_self_rings_program(
    x,
    weight,
    out,
    blocking,
    epsilon,
    defines,
    compute_hw,
    compute_ct_args,
    compute_schema,
    page,
    tensor_parameters,
    landing_args,
    gamma_args,
    residual,
    bias,
    config,
):
    """The rows self-rings program: the rows program with no ring between a data-movement kernel and the compute."""
    Wt = blocking.Wt
    has_gamma = weight is not None
    counts, starts = blocking.counts, blocking.starts
    entries, slots = rows_self_rings_layout(Wt, has_gamma, max(counts.values()))
    tile_bytes, dtype = page[X_TILES], compute_dtype(x)
    S = Wt if has_gamma else 0
    x_at, out_at = S, 2 * S + slots * Wt + 1
    # The base words first, the landing kernels' ahead of the writer's (the compute sets those back itself); ids in the
    # order of the ProgramSpec's list.
    bases = [SEM_RING_BASE_X] + ([SEM_RING_BASE_W] if has_gamma else []) + [SEM_RING_BASE_O]
    sem_names = (
        bases + [SEM_X_READY, SEM_X_FREE, SEM_OUT_READY, SEM_OUT_DONE] + ([SEM_WEIGHTS_READY] if has_gamma else [])
    )
    sem_id = {n: i for i, n in enumerate(sem_names)}
    semaphores = [E.SemaphoreSpec(unique_id=name, target_nodes=blocking.core_set) for name in sem_names]
    dfbs = [
        E.DataflowBufferSpec(unique_id=SCRATCH, entry_size=tile_bytes, num_entries=entries, data_format_metadata=dtype)
    ]
    unpack_modes = {SCRATCH: E.UnpackMode.UnpackToSrc} if dtype == ttnn.float32 and dest_32_bit(x, config) else {}
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "rms_norm_compute.cpp"),
        hw_config=compute_hw(unpack_modes),
        num_threads=1,
        compiler_options=E.KernelSpec.CompilerOptions(defines={**defines, "RMS_NORM_ROWS_SELF_RINGS": "1"}),
        dfb_bindings=[E.producer_of(SCRATCH, SCRATCH), E.consumer_of(SCRATCH, SCRATCH)],
        compile_time_args={
            **compute_ct_args,
            "rs_entries": entries,
            "rs_x_slots": slots,
            "rs_out_slots": slots,
            "rs_sem_base": sem_id[bases[0]],
            "rs_bases": len(bases),
            "rs_sem_x_ready": sem_id[SEM_X_READY],
            "rs_sem_x_free": sem_id[SEM_X_FREE],
            "rs_sem_weights": sem_id.get(SEM_WEIGHTS_READY, 0),
            "rs_sem_out_ready": sem_id[SEM_OUT_READY],
            "rs_sem_out_done": sem_id[SEM_OUT_DONE],
        },
        runtime_arg_schema=compute_schema,
    )

    def mover(unique_id, job, make_hw, tensor, base, words, args):
        # One job a kernel, each on its own hart and on its role's NoC.
        return E.KernelSpec(
            unique_id=unique_id,
            source=str(KERNEL_DIR / "rms_norm_rows_self.cpp"),
            hw_config=_dm_config(make_hw),
            num_threads=1,
            compiler_options=E.KernelSpec.CompilerOptions(defines={**defines, f"RS_JOB_{job}": "1"}),
            tensor_bindings=[E.TensorBinding(tensor_parameter_name=tensor, accessor_name=tensor)],
            semaphore_bindings=[
                E.KernelSpec.SemaphoreBinding(semaphore_spec_name=base, accessor_name=SEM_RING_BASE),
                *[E.KernelSpec.SemaphoreBinding(semaphore_spec_name=n, accessor_name=n) for n in words],
            ],
            compile_time_args={
                "Wt": Wt,
                "tile_bytes": tile_bytes,
                "x_slots": slots,
                "out_slots": slots,
                "x_at": x_at,
                "out_at": out_at,
                "rs_sem_base": sem_id[base],
                **args,
            },
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_rows", "row_start"]),
        )

    reader = mover(
        "reader", "X", E.create_reader_datamovement_config, "x", SEM_RING_BASE_X, [SEM_X_READY, SEM_X_FREE], {}
    )
    weight_reader = (
        mover(
            "weight_reader",
            "W",
            E.create_reader_datamovement_config,
            "weight",
            SEM_RING_BASE_W,
            [SEM_WEIGHTS_READY],
            {**landing_args, **gamma_args},
        )
        if has_gamma
        else None
    )
    writer = mover(
        "writer", "OUT", E.create_writer_datamovement_config, "out", SEM_RING_BASE_O, [SEM_OUT_READY, SEM_OUT_DONE], {}
    )
    movers = [reader] + ([weight_reader] if has_gamma else []) + [writer]
    kernels = movers[:-1] + [compute, writer]
    spec = E.ProgramSpec(
        name="rms_norm_rows_self",
        kernels=kernels,
        dataflow_buffers=dfbs,
        semaphores=semaphores,
        tensor_parameters=tensor_parameters,
        work_units=[
            E.WorkUnitSpec(name="main", kernels=[kern.unique_id for kern in kernels], target_nodes=blocking.core_set)
        ],
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(
                kernel="compute",
                runtime_arg_values={"num_rows": counts},
                common_runtime_arg_values={
                    "inv_width_bits": fp32_bits(1.0 / logical_width(x)),
                    "eps_bits": fp32_bits(epsilon),
                },
            ),
            *[
                E.KernelRunArgs(kernel=m.unique_id, runtime_arg_values={"num_rows": counts, "row_start": starts})
                for m in movers
            ],
        ]
    )
    return spec, run_args, tensor_indices(residual, False, weight, bias)


def takes_rows_self_rings(x, weight, out, blocking, residual=None, bias=None, config=None) -> bool:
    """Whether the call runs the rows self-rings program: the program builder's own decision, from the predicates it
    asks in the order it asks them (test_rms_norm_rows_self_rings.py holds the two together)."""
    regime = blocking.regime
    if regime != "resident":
        return False
    C, Wt, k = blocking.compute_threads, blocking.Wt, blocking.norm_block_tiles
    has_gamma, has_beta, has_res = weight is not None, bias is not None, residual is not None
    p = pages_of(x, weight, bias, residual)
    masked = p.w_partial != 0
    reduced = partial_reduced(regime, Wt, masked)
    budget = l1_budget(x, weight, bias, out, residual)
    fused = norm_fusion(blocking, x, config)
    if fused and not fits(regime, C, Wt, k, p, budget, 1, 1, has_res, blocking.num_rows, has_gamma, has_beta, fused):
        fused = FUSED_NONE
    entries = ring_entries(regime, C, Wt, k, 1, 1, has_res, blocking.num_rows, has_gamma, has_beta, masked, fused)
    no_row_sumsq = ROW_SUMSQ in entries and (
        gather_rinv_fused(fused, reduced) or rinv_in_reduce(blocking, fused, reduced)
    )
    stat_in_dest = (
        rows_stat_in_dest(x, weight, residual, regime, masked, fused)
        and no_row_sumsq
        and rinv_in_reduce(blocking, fused, reduced)
    )
    plan = (blocking.reader_threads, C, blocking.writer_threads)
    rs_bytes = rows_self_rings_layout(Wt, has_gamma, max(blocking.counts.values()))[0] * ring_page_bytes(p)[X_TILES]
    return (
        rows_self_rings_form(
            regime, plan, has_beta, has_res, masked, fused, stat_in_dest, bool(gamma_multicast(blocking)), x, out
        )
        and rs_bytes <= RING_MAX_BYTES
        and rs_bytes <= budget
    )


def create_program_artifacts(
    x, weight, out, *, epsilon: float, config: ComputeConfig, blocking: Blocking | None = None, residual=None, bias=None
):
    if blocking is None:
        blocking = select_blocking(x, weight, out, residual=residual, bias=bias)
    if blocking.residual != (residual is not None):
        raise ValueError("rms_norm: the blocking was selected for another residual than the call's")
    has_gamma = weight is not None  # weight=None is no scaling (no gamma, no xgamma ring)
    if blocking.gamma != has_gamma:
        raise ValueError("rms_norm: the blocking was selected for another weight than the call's")
    has_beta = bias is not None  # a bias is added after the scaling (beta, xnorm rings)
    if blocking.beta != has_beta:
        raise ValueError("rms_norm: the blocking was selected for another bias than the call's")
    R, C, W = blocking.reader_threads, blocking.compute_threads, blocking.writer_threads
    Wt, k, regime = blocking.Wt, blocking.norm_block_tiles, blocking.regime
    sharded = regime in COMBINE_REGIMES  # a column slice per core and the cross-core combine (the kernels' path)
    p = pages_of(x, weight, bias, residual)
    masked = p.w_partial != 0  # W % 32 != 0: the row's last tile is masked out of Σx²
    reduced = partial_reduced(regime, Wt, masked)  # column partials
    borrowed = regime == "sharded"  # x / out (/ residual) rings are the tensors' own shards (zero copy)
    # In place: the output is the input. out_tiles is borrowed from the input's own shard, so the result is packed over
    # x; there is no second tensor. Safe per tile: compute packs out tile i (row-major in the shard, the same order and
    # page as x_tiles) only after its last read of x tile i (the row's Σx² pass and the block's first multiply, x *
    # gamma or x * rinv, ran before it), and every later read is of a later tile (the lookahead's Σx² of row r + D, the
    # first multiply of block b + 1).
    inplace = out is x
    if inplace and not borrowed:
        raise ValueError("rms_norm: an in-place result is written over a sharded input's shards only")
    split = regime == "split"  # the slice is read and written through the tensors' accessors
    has_res = residual is not None
    G, D = len(blocking.group), blocking.rows_in_flight
    # The fused normalize stage, where its rings fit (beta_full may be wider than the rings it drops).
    fused = norm_fusion(blocking, x, config)
    if fused and not fits(
        regime,
        C,
        Wt,
        k,
        p,
        l1_budget(x, weight, bias, out, residual),
        G,
        D,
        has_res,
        blocking.num_rows,
        has_gamma,
        has_beta,
        fused,
    ):
        fused = FUSED_NONE
    entries = ring_entries(regime, C, Wt, k, G, D, has_res, blocking.num_rows, has_gamma, has_beta, masked, fused)
    page = ring_page_bytes(p)
    # Fewer rings bound to the compute: each one the unpack and pack threads' firmware walks at start-up and drains at
    # exit, so an unused ring costs every call. `merged_away`: the rings no longer allocated, whose bindings are dropped
    # below.
    merged_away = set()
    no_row_sumsq = ROW_SUMSQ in entries and (
        gather_rinv_fused(fused, reduced) or rinv_in_reduce(blocking, fused, reduced)
    )
    # The statistic's one DEST window (rows_stat_in_dest) packs rinv itself: no sq_acc and no scaler tile. It stands
    # where the reduce's post-op form stood (rinv_in_reduce: rinv in column 0, packed by the statistic, no row_sumsq):
    # with that knob off the rows path keeps the helper and its rinv chain.
    stat_in_dest = (
        rows_stat_in_dest(x, weight, residual, regime, masked, fused)
        and no_row_sumsq
        and rinv_in_reduce(blocking, fused, reduced)
    )
    if stat_in_dest:
        merged_away.update((SQ_ACC, REDUCE_SCALER))
    # A combine regime whose statistic reads no scaler tile makes none (combine_no_scaler).
    no_scaler = REDUCE_SCALER in entries and combine_no_scaler(regime, x, weight, residual, reduced, masked, fused)
    if no_scaler:
        merged_away.add(REDUCE_SCALER)
    # The row-form statistic (stat_rows): a row's partials are one gather tile; the slot is that tile and the rinv tile.
    rows_stat = stat_rows(no_scaler, G)
    if rows_stat:
        entries[GATHER] = D * (1 + STAT_TILES) * C
    gathered = 1 if rows_stat else gather_tiles(max(G, 1), reduced)
    if no_row_sumsq:
        merged_away.add(ROW_SUMSQ)
    # sq_total's runs and xgamma's never overlap with column partials and no combiner x * gamma ahead of the statistic;
    # the ring holds the row's xgamma run and its sq_total run side by side (the kernel's sqxg_align): Wt + the row's
    # sq_total tiles, (Wt - k) tiles more than the two rings held (none where k = Wt, as on the models' decode shards).
    # The regimes' fit does not count that growth, so the merge is made only where the grown ring still fits the ring
    # cap and the L1 budget (a feasibility carve-out: a wide slice keeps the two rings).
    sq_in_xgamma = (
        sharded
        and reduced
        and C == 1
        and XGAMMA in entries
        and SQ_TOTAL in entries
        and not (has_gamma and COMBINER_XGAMMA_FIRST)
        and ring_dtype(XGAMMA, x, weight, bias, residual) == ring_dtype(SQ_TOTAL, x, weight, bias, residual)
        and page[XGAMMA] == page[SQ_TOTAL]
    )
    sqxg_cap = Wt + entries[SQ_TOTAL] if sq_in_xgamma else 0
    if sq_in_xgamma:
        grown = (max(entries[XGAMMA], sqxg_cap) - entries[XGAMMA] - entries[SQ_TOTAL]) * page[XGAMMA]
        sq_in_xgamma = max(entries[XGAMMA], sqxg_cap) * page[XGAMMA] <= RING_MAX_BYTES and sum(
            entries[n] * page[n] for n in entries
        ) + grown <= l1_budget(x, weight, bias, out, residual)
        sqxg_cap = sqxg_cap if sq_in_xgamma else 0
    if sq_in_xgamma:
        entries[XGAMMA] = max(entries[XGAMMA], sqxg_cap)
        merged_away.add(SQ_TOTAL)
    rinv_in_sq_acc = sharded and C == 1 and RINV_OUT in entries
    if rinv_in_sq_acc:
        entries[SQ_ACC] += entries[RINV_OUT]
        merged_away.add(RINV_OUT)
    # One format and one page for the scaler and gamma (the weight's dtype is the compute dtype).
    scaler_in_gamma = (
        has_gamma
        and not stat_in_dest
        and not no_scaler
        and ring_dtype(GAMMA_TILES, x, weight, bias, residual) == ring_dtype(REDUCE_SCALER, x, weight, bias, residual)
        and page[GAMMA_TILES] == page[REDUCE_SCALER]
    )
    if scaler_in_gamma:
        entries[GAMMA_TILES] += entries[REDUCE_SCALER]
        merged_away.add(REDUCE_SCALER)
    # The rows path's merged ring: see ROWS_RINV_IN_XGAMMA. The regimes' fit does not count the merged ring's growth
    # ((Wt - k) tiles a NEO), so the merge is made only where it fits (a feasibility carve-out, as sq_in_xgamma's).
    rinv_in_xgamma = (
        ROWS_RINV_IN_XGAMMA and not sharded and XGAMMA in entries and RINV in entries and not NORM_STREAM_STAGES
    )
    if rinv_in_xgamma:
        run = (STAT_TILES + Wt) * C
        grown = (run - entries[XGAMMA] - entries[RINV]) * page[XGAMMA]
        rinv_in_xgamma = run * page[XGAMMA] <= RING_MAX_BYTES and sum(
            entries[n] * page[n] for n in entries
        ) + grown <= l1_budget(x, weight, bias, out, residual)
    if rinv_in_xgamma:
        entries[XGAMMA] = (STAT_TILES + Wt) * C
        merged_away.add(RINV)
    for name in merged_away:
        del entries[name]
    # Single-format rule: every ring the FPU reads is in the compute dtype under both DEST widths (the input's; bfloat16
    # for an MX input, whose x_tiles unpack to bfloat16 and whose out_tiles pack to MX).
    dfbs = [
        E.DataflowBufferSpec(
            unique_id=name,
            entry_size=page[name],
            num_entries=entries[name],
            data_format_metadata=ring_dtype(name, x, weight, bias, residual),
        )
        for name in entries
    ]
    if borrowed:
        # Zero copy: x_tiles and out_tiles are the core's resident shards (entry format and depth from them).
        borrowed = [(X_TILES, "x", x), (OUT_TILES, "x" if inplace else "out", out)] + (
            [(RES_TILES, "residual", residual)] if has_res else []
        )
        dfbs += [dfb_spec_from_sharded_tensor(ring, t, borrowed_from=name) for ring, name, t in borrowed]
    # A tile-layout weight's pages are the gamma tiles themselves (read whole into the ring); a row-major weight's
    # pages are 32-gamma sticks, assembled into tiles by the weight reader.
    gamma_tiled = has_gamma and weight.layout == ttnn.TILE_LAYOUT
    beta_tiled = has_beta and bias.layout == ttnn.TILE_LAYOUT
    for tiled, tensor, ring in ((gamma_tiled, weight, GAMMA_TILES), (beta_tiled, bias, BETA_TILES)):
        if tiled and tensor.buffer_page_size() != page[ring]:
            raise NotImplementedError(
                f"rms_norm: a tile-layout {ring} page of {tensor.buffer_page_size()} B is not a ring entry of "
                f"{page[ring]} B"
            )
    named_tensors = (
        (("x", x),)
        + ((("weight", weight),) if has_gamma else ())
        + ((("bias", bias),) if has_beta else ())
        + ((("out", out),) if not inplace else ())
        + ((("residual", residual),) if has_res else ())
    )
    tensor_parameters = [E.TensorParameter(unique_id=n, spec=t.spec) for n, t in named_tensors]
    plan = {"reader_threads": R, "compute_threads": C, "writer_threads": W, "Wt": Wt, "rows_per_unit": ROWS_PER_UNIT}
    if split:
        plan["row_pitch"] = blocking.row_tiles  # a slice's row r starts at page r * row_pitch + col_start
    dm_arg_names = ["num_rows", "row_start", "col_start"] if split else ["num_rows", "row_start"]
    # sharded: the kernels' sharded paths (and the combine rings, semaphores and accessors they name) are
    # compiled in by one define; the shard is never addressed through a TensorAccessor.
    # residual: the add_residual block and the res_tiles / xsum rings, by one define in the reader and compute.
    # split: the same kernels' sharded path, with the slice read and written through the accessors (one more define
    # in the reader and the writer).
    defines = {"RMS_NORM_SHARDED": "1", "RMS_NORM_ROWS_IN_FLIGHT": str(D)} if sharded else {}
    if split:
        defines["RMS_NORM_SLICE_INTERLEAVED"] = "1"
    if has_res:
        defines["RMS_NORM_RESIDUAL"] = "1"
    if not has_gamma:
        defines["RMS_NORM_NO_GAMMA"] = "1"
    if has_beta:
        defines["RMS_NORM_BETA"] = "1"
    if masked:
        defines["RMS_NORM_W_PARTIAL"] = "1"  # the xmask ring and square_last's mask
    if fused:
        defines["RMS_NORM_FUSED"] = str(fused)  # the fused normalize stage and its rings
    if rinv_in_reduce(blocking, fused, reduced):
        defines["RMS_NORM_RINV_IN_REDUCE"] = "1"  # the statistic in the reduce's post-op
    if gather_rinv_fused(fused, reduced):
        defines["RMS_NORM_GATHER_RINV_FUSED"] = "1"  # the column partials' sum and the statistic in one window
    if sq_in_dest(x, weight, residual, reduced, masked):
        defines["RMS_NORM_SQ_IN_DEST"] = "1"  # the column partial reduced straight from DEST
    if stat_in_dest:
        defines["RMS_NORM_ROWS_STAT_IN_DEST"] = "1"  # the row statistic in one DEST window
        if stat_round(x, config):
            defines["RMS_NORM_STAT_ROUND"] = "1"  # the squares rounded to bfloat16 before the move
    for on, name in (
        (no_row_sumsq, "RMS_NORM_NO_ROW_SUMSQ"),
        (sq_in_xgamma, "RMS_NORM_SQ_IN_XGAMMA"),
        (rinv_in_sq_acc, "RMS_NORM_RINV_IN_SQ_ACC"),
        (scaler_in_gamma, "RMS_NORM_SCALER_IN_GAMMA"),
    ):
        if on:
            defines[name] = "1"  # a ring merged into another, or not made
    if rinv_in_xgamma:
        defines["RMS_NORM_RINV_IN_XGAMMA"] = "1"  # rinv at the head of the row's xgamma run
    if tail_rows(x, config):
        defines["RMS_NORM_TAIL_ROWS"] = "1"  # the statistic's tail in row form
    if no_scaler:
        defines["RMS_NORM_NO_SCALER"] = "1"  # no reduce scaler tile on this combine call
    if rows_stat:
        defines["RMS_NORM_STAT_ROWS"] = "1"  # the statistic in row form, one gather tile a row
    gamma_mcast = gamma_multicast(blocking)
    # The define is the weight reader's alone: one compiled form of the other kernels whether gamma is sent or read.
    weight_options = (
        E.KernelSpec.CompilerOptions(defines={**defines, "RMS_NORM_GAMMA_MCAST": "1"}) if gamma_mcast else None
    )
    options = E.KernelSpec.CompilerOptions(defines=defines)
    Rr = res_reader_threads(blocking, x, out)  # the residual's own reader, or 0 (the x reader reads it)
    reads_res = has_res and not Rr
    x_rings = (X_TILES, RES_TILES) if reads_res else (X_TILES,)
    reader_options = E.KernelSpec.CompilerOptions(defines={**defines, "RMS_NORM_RES_SEPARATE": "1"}) if Rr else options

    rw_k = read_window(blocking, x)  # the read window, or 0
    rw_sem_names = [f"rw_go_{h}" for h in range(R)] if rw_k else []
    if rw_k:
        if R not in (1, 2, 4):
            raise NotImplementedError(f"rms_norm: the read window takes 1, 2 or 4 reader harts, not {R}")
        reader_options = E.KernelSpec.CompilerOptions(
            defines={
                **defines,
                **({"RMS_NORM_RES_SEPARATE": "1"} if Rr else {}),
                "RMS_NORM_READ_WINDOW": "1",
                "RMS_NORM_READ_WINDOW_HARTS": str(R),
            }
        )
    explicit_reads = reader_explicit(blocking, x)  # an L1 row read in batches, the credits the reader's own
    if explicit_reads:
        reader_options = E.KernelSpec.CompilerOptions(defines={**defines, "RMS_NORM_READER_EXPLICIT": "1"})
    reader = E.KernelSpec(
        unique_id="reader",
        source=str(KERNEL_DIR / "rms_norm_reader.cpp"),
        # sharded: no reads; the reader credits the borrowed shard itself (explicit sync). reader_explicit: explicit
        # sync too, a batch of tiles at a time.
        hw_config=_dm_config(E.create_reader_datamovement_config, x_rings if borrowed or explicit_reads else ()),
        num_threads=R,
        compiler_options=reader_options,
        dfb_bindings=[E.producer_of(name, name) for name in x_rings],
        tensor_bindings=[]
        if borrowed
        else [
            E.TensorBinding(tensor_parameter_name=name, accessor_name=name)
            for name in (("x", "residual") if reads_res else ("x",))
        ],
        compile_time_args={
            **plan,
            "passes": 2 if regime == "streamed" else 1,
            **({"read_batch_tiles": READ_BATCH_TILES} if explicit_reads else {}),
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=dm_arg_names + (["rw_waits", "rw_signals", "rw_next_x", "rw_next_y"] if rw_k else [])
        ),
        **(
            {
                "semaphore_bindings": [
                    E.KernelSpec.SemaphoreBinding(semaphore_spec_name=name, accessor_name=name) for name in rw_sem_names
                ]
            }
            if rw_k
            else {}
        ),
    )
    res_reader = (
        E.KernelSpec(
            unique_id="res_reader",
            source=str(KERNEL_DIR / "rms_norm_reader.cpp"),
            hw_config=_dm_config(E.create_reader_datamovement_config),
            num_threads=Rr,
            compiler_options=E.KernelSpec.CompilerOptions(defines={**defines, "RMS_NORM_RES_READER": "1"}),
            dfb_bindings=[E.producer_of(RES_TILES, RES_TILES)],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="residual", accessor_name="residual")],
            compile_time_args={**plan, "reader_threads": Rr, "passes": 2 if regime == "streamed" else 1},
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=dm_arg_names),
        )
        if Rr
        else None
    )
    # Without a weight the weight reader makes the reduce scaler only: no gamma ring, no weight tensor, none of the
    # gamma compile-time arguments. A bias is landed as gamma is, on the same paths (its own layout, page and read
    # window), into beta_tiles.
    weight_rings = tuple(n for n in (ALL_RINGS if has_gamma else (REDUCE_SCALER,)) if n not in merged_away) + (
        (BETA_TILES,) if has_beta else ()
    )
    scaler_bits = fp32_bits(1.0 / logical_width(x) if inv_width_folded(logical_width(x)) else 1.0)
    whole = gamma_whole_pages(regime, Wt)
    landing_args = (
        {
            "Wt": Wt,
            "stick_landings": stick_landings(plan_bound(x, out), regime, Wt),
            "stick_copies": int(stick_copies(plan_bound(x, out), Wt)),
        }
        if has_gamma or has_beta
        else {}
    )
    gamma_args = (
        {
            "gamma_tiled": int(gamma_tiled),
            "page_bytes": weight.buffer_page_size(),
            "row_read_bytes": gamma_row_read_bytes(weight, whole),
        }
        if has_gamma
        else {}
    )
    beta_args = (
        {
            "beta_tiled": int(beta_tiled),
            "beta_page_bytes": bias.buffer_page_size(),
            "beta_row_read_bytes": gamma_row_read_bytes(bias, whole),
        }
        if has_beta
        else {}
    )
    weight_reader = E.KernelSpec(
        unique_id="weight_reader",
        source=str(KERNEL_DIR / "rms_norm_weight_reader.cpp"),
        hw_config=_dm_config(E.create_reader_datamovement_config, weight_rings),
        num_threads=WEIGHT_READER_THREADS,
        dfb_bindings=[
            E.producer_of(name, name) for name in (REDUCE_SCALER, GAMMA_TILES, BETA_TILES) if name in weight_rings
        ],
        tensor_bindings=[
            E.TensorBinding(tensor_parameter_name=name, accessor_name=name)
            for name, present in (("weight", has_gamma), ("bias", has_beta))
            if present
        ],
        compiler_options=weight_options or options,
        compile_time_args={
            **landing_args,
            **gamma_args,
            **beta_args,
            "scaler_bits": scaler_bits,
            "width_partial": p.w_partial,
        },
        # sharded: this core's gamma slice, and the reduce scaler on the combiner only (interleaved: constants).
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["gamma_tile_start", "makes_scaler"] if sharded else []
        ),
    )
    # The weight reader's rings (gamma with the scaler, the scaler alone, beta) are shared by the C NEOs of a cluster,
    # hence the ALL pattern. With one NEO there is nothing to share, and a plain consumer keeps the ring off the
    # remapper: an ALL ring with a compute endpoint is a remapper pair DM1 programs, and its producer (the weight
    # reader) spins at start-up until DM1, which DM0 kicks last, has done so
    # (tt_metal/impl/dataflow_buffer/dataflow_buffer.cpp, use_remapper; dataflow_buffer_init.h, REMAPPER_WAIT_DM1).
    weight_consumer = E.consumer_of if C == 1 else E.all_consumer_of
    if sharded:
        compute_rings = [
            E.consumer_of(X_TILES, X_TILES),
            weight_consumer(GAMMA_TILES, GAMMA_TILES),
            weight_consumer(REDUCE_SCALER, REDUCE_SCALER),
            E.producer_of(SQ_ACC, SQ_ACC),
            E.consumer_of(GATHER, GATHER),
            *[
                b
                for name in SHARDED_COMPUTE_OWN_RINGS
                if name in entries
                for b in (E.producer_of(name, name), E.consumer_of(name, name))
            ],
            E.producer_of(RINV_OUT, RINV_OUT),
            E.producer_of(OUT_TILES, OUT_TILES),
        ]
    else:
        compute_rings = [
            E.consumer_of(X_TILES, X_TILES),
            weight_consumer(GAMMA_TILES, GAMMA_TILES),
            weight_consumer(REDUCE_SCALER, REDUCE_SCALER),
            *[
                b
                for name in COMPUTE_OWN_RINGS
                if name in entries
                for b in (E.producer_of(name, name), E.consumer_of(name, name))
            ],
            E.producer_of(OUT_TILES, OUT_TILES),
        ]
    compute_rings = [b for b in compute_rings if b.dfb_spec_name not in merged_away]
    if has_res:
        compute_rings += [E.consumer_of(RES_TILES, RES_TILES), E.producer_of(XSUM, XSUM), E.consumer_of(XSUM, XSUM)]
    if not has_gamma:
        compute_rings = [b for b in compute_rings if b.dfb_spec_name != GAMMA_TILES]
    if has_beta:
        compute_rings += [weight_consumer(BETA_TILES, BETA_TILES)]
        compute_rings += [
            b
            for name in (XNORM, BETA_FULL)
            if name in entries
            for b in (E.producer_of(name, name), E.consumer_of(name, name))
        ]
    # A float32 ring a 32-bit-DEST compute kernel consumes needs its unpack target stated (Metal 2.0 validation): every
    # one feeds the FPU (or a CopyTile through SrcA), so UnpackToSrc, the default path.
    unpack_modes = (
        {
            b.dfb_spec_name: E.UnpackMode.UnpackToSrc
            for b in compute_rings
            if b.endpoint_type == E.KernelSpec.DFBBinding.EndpointType.CONSUMER
            and ring_dtype(b.dfb_spec_name, x, weight, bias, residual) == ttnn.float32
        }
        if dest_32_bit(x, config)
        else {}
    )
    compute_hw = lambda modes: E.ComputeHardwareConfig(  # noqa: E731
        fpu_math_fidelity=kernel_fidelity(x, weight, config, residual),  # set explicitly: ttsim aborts on an unset one
        sfpu_precision_mode=E.Precision.Approximate if config.math_approx_mode else E.Precision.Precise,
        enable_32_bit_dest=dest_32_bit(x, config),
        unpack_modes=modes,
    )
    compute_ct_args = {
        "compute_threads": C,
        "Wt": Wt,
        "rows_per_unit": ROWS_PER_UNIT,
        "norm_block_tiles": k,
        "streamed": int(regime == "streamed"),
        "gather_tiles": gathered,
        "rows_in_flight": D,
        "pairwise_gather": int(pairwise_gather(max(G, 1), reduced)),
        "norm_dest_block": norm_dest_block(regime),
        "add_dest_block": res_add_dest_block(regime, has_res),
        "x_early_release": int(x_early_release(blocking)),
        "early_pop": int(early_pop(regime, Wt, has_gamma)),
        "norm_stream": int(NORM_STREAM_STAGES),
        "gamma_wait_late": int(sharded and COMBINE_GAMMA_WAIT_LATE),
        "inv_width_in_scaler": int(inv_width_folded(logical_width(x))),
        "combiner_xgamma_first": int(sharded and has_gamma and COMBINER_XGAMMA_FIRST),
        "rinv_first": int(rinv_first(x, config, fused, sharded and has_gamma and COMBINER_XGAMMA_FIRST)),
        "partial_reduced": int(reduced),
        "sq_partials": sq_partials(regime, Wt, k, has_res, masked),
        "width_partial": p.w_partial,
        **({"sqxg_cap": sqxg_cap} if sq_in_xgamma else {}),
        **({"stat_rows_group": G} if rows_stat else {}),
    }
    compute_schema = E.KernelSpec.RuntimeArgSchema(
        runtime_arg_names=["num_rows", "is_combiner", "last_slice"] if sharded else ["num_rows"],
        common_runtime_arg_names=["inv_width_bits", "eps_bits"],
    )
    # The scratch ring holds the whole row's first-multiply run (Wt tiles, where xgamma held a block of k): the form is
    # taken only where the ring fits the ring cap and the L1 budget (a feasibility carve-out, as sq_in_xgamma's).
    sr_bytes = ((2 * Wt if has_gamma else 0) + 3 * D) * page[SQ_ACC]
    self_rings = self_rings_form(
        regime,
        C,
        has_gamma,
        has_beta,
        has_res,
        masked,
        fused,
        rows_stat,
        rinv_first(x, config, fused, sharded and has_gamma and COMBINER_XGAMMA_FIRST),
        bool(gamma_mcast),
    ) and (sr_bytes <= RING_MAX_BYTES and sr_bytes <= l1_budget(x, weight, bias, out, residual))
    if self_rings:
        return _self_rings_program(
            x,
            weight,
            out,
            blocking,
            epsilon,
            defines,
            compute_hw,
            compute_ct_args,
            compute_schema,
            page,
            borrowed,
            tensor_parameters,
            landing_args,
            gamma_args,
            scaler_bits,
            p,
            gathered,
            reduced,
            inplace,
            residual,
            bias,
            config,
        )
    rs_bytes = rows_self_rings_layout(Wt, has_gamma, max(blocking.counts.values()))[0] * page[X_TILES]
    if (
        rows_self_rings_form(
            regime, (R, C, W), has_beta, has_res, masked, fused, stat_in_dest, bool(gamma_mcast), x, out
        )
        and rs_bytes <= RING_MAX_BYTES
        and rs_bytes <= l1_budget(x, weight, bias, out, residual)
    ):
        return _rows_self_rings_program(
            x,
            weight,
            out,
            blocking,
            epsilon,
            defines,
            compute_hw,
            compute_ct_args,
            compute_schema,
            page,
            tensor_parameters,
            landing_args,
            gamma_args,
            residual,
            bias,
            config,
        )
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "rms_norm_compute.cpp"),
        hw_config=compute_hw(unpack_modes),
        num_threads=C,
        compiler_options=options,
        dfb_bindings=compute_rings,
        compile_time_args=compute_ct_args,
        runtime_arg_schema=compute_schema,
    )
    # The writer keeps out_tiles' credits itself where each hart drains one NEO (`writer_explicit`).
    explicit_writes = writer_explicit(blocking)
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "rms_norm_writer.cpp"),
        # sharded: no writes; the writer retires the borrowed shard itself (explicit sync). writer_explicit: explicit
        # sync too, a block of k at a time.
        hw_config=_dm_config(E.create_writer_datamovement_config, (OUT_TILES,) if borrowed or explicit_writes else ()),
        num_threads=W,
        compiler_options=(
            E.KernelSpec.CompilerOptions(defines={**defines, "RMS_NORM_WRITER_EXPLICIT": "1"})
            if explicit_writes
            else options
        ),
        dfb_bindings=[E.consumer_of(OUT_TILES, OUT_TILES)],
        tensor_bindings=[] if borrowed else [E.TensorBinding(tensor_parameter_name="out", accessor_name="out")],
        compile_time_args={
            **plan,
            **({"norm_block_tiles": k, "out_depth_blocks": OUT_DEPTH_BLOCKS} if explicit_writes else {}),
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=dm_arg_names),
    )
    # Without a weight, a bias and a scaler tile the weight reader has no ring: it is not built.
    kernels = [reader] + ([weight_reader] if weight_rings else []) + [compute, writer] + ([res_reader] if Rr else [])
    semaphores = []
    rects, rects_per_group = multicast_rects(x.device(), blocking) if sharded else ([], 0)
    all_group_cores = [c for group in blocking.groups for c in group]
    if sharded:
        semaphore_names = [sem_partials(s) for s in range(D)] + [SEM_RINV, SEM_RINV_COUNT]
        semaphores = [E.SemaphoreSpec(unique_id=name, target_nodes=blocking.core_set) for name in semaphore_names]
        kernels.append(
            E.KernelSpec(
                unique_id="combine",
                source=str(KERNEL_DIR / "rms_norm_combine.cpp"),
                hw_config=_dm_config(
                    E.create_writer_datamovement_config, tuple(n for n in COMBINE_RINGS if n not in merged_away)
                ),
                num_threads=COMBINE_THREADS,
                compiler_options=options,
                dfb_bindings=[
                    b
                    for b in (
                        E.consumer_of(SQ_ACC, SQ_ACC),
                        E.producer_of(GATHER, GATHER),
                        E.consumer_of(RINV_OUT, RINV_OUT),
                    )
                    if b.dfb_spec_name not in merged_away
                ],
                semaphore_bindings=[
                    E.KernelSpec.SemaphoreBinding(semaphore_spec_name=name, accessor_name=name)
                    for name in semaphore_names
                ],
                compile_time_args={
                    "group_cores": G,
                    "groups": len(blocking.groups),
                    "gather_tiles": gathered,
                    "rows_in_flight": D,
                    "rinv_multicast": int(RINV_MULTICAST),
                    "mcast_rects": rects_per_group,
                    "rinv_sem_multicast": int(RINV_MULTICAST and RINV_SEM_MULTICAST),
                    "rinv_ordered": int(RINV_MULTICAST and RINV_SEM_MULTICAST and RINV_ORDERED),
                    "gather_ordered": int(GATHER_ORDERED),
                    "partial_reduced": int(reduced),
                },
                runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
                    # send_word (combine_send_word): what the first send reads, in one word of the core's own arguments.
                    runtime_arg_names=["group_id", "send_word"],
                    common_runtime_arg_names=["num_rows"],
                    common_runtime_array_args=[
                        *[
                            E.KernelSpec.RuntimeArgSchema.ArrayArgDecl(name=n, size=len(all_group_cores))
                            for n in ("group_noc_x", "group_noc_y")
                        ],
                        *[E.KernelSpec.RuntimeArgSchema.ArrayArgDecl(name=n, size=len(rects)) for n in RECT_FIELDS],
                    ],
                ),
            )
        )
    if rw_k:
        semaphores = semaphores + [
            E.SemaphoreSpec(unique_id=name, target_nodes=blocking.core_set) for name in rw_sem_names
        ]
    spec = E.ProgramSpec(
        name={"sharded": "rms_norm_sharded", "split": "rms_norm_split"}.get(regime, "rms_norm"),
        kernels=kernels,
        dataflow_buffers=dfbs,
        semaphores=semaphores,
        tensor_parameters=tensor_parameters,
        work_units=[
            E.WorkUnitSpec(name="main", kernels=[kern.unique_id for kern in kernels], target_nodes=blocking.core_set)
        ],
    )
    counts, starts = blocking.counts, blocking.starts
    cores = list(counts)
    combiners = {group[0] for group in blocking.groups}
    is_combiner = {c: int(c in combiners) for c in cores}
    # sharded / split: the weight reader reads this core's column slice of gamma; the reduce scaler only on the
    # combiner. A core's slice is its index in its group.
    slice_index = {c: i for group in blocking.groups for i, c in enumerate(group)}
    group_id = {c: g for g, group in enumerate(blocking.groups) for c in group}
    # The core of a row's last column slice holds the row's last tile (masked when W % 32 != 0).
    last_slice = {c: int(i == len(group) - 1) for group in blocking.groups for i, c in enumerate(group)}
    makes_scaler = {c: 1 for c in cores} if reduced else is_combiner  # where a reduce runs
    weight_args = {"gamma_tile_start": {c: i * Wt for c, i in slice_index.items()}, "makes_scaler": makes_scaler}
    dm_args = {"num_rows": counts, "row_start": starts}
    if split:
        dm_args["col_start"] = {c: i * Wt for c, i in slice_index.items()}
    kernel_run_args = [
        E.KernelRunArgs(
            kernel="reader",
            runtime_arg_values={
                **dm_args,
                **(read_window_args(x.device(), cores, counts, C, rw_k, READ_WINDOW_ROUNDS) if rw_k else {}),
            },
        ),
        E.KernelRunArgs(
            kernel="compute",
            runtime_arg_values={
                "num_rows": counts,
                **({"is_combiner": is_combiner, "last_slice": last_slice} if sharded else {}),
            },
            common_runtime_arg_values={
                "inv_width_bits": fp32_bits(1.0 / logical_width(x)),  # the logical W: padding is not counted
                "eps_bits": fp32_bits(epsilon),  # the caller's value as a float32
            },
        ),
        E.KernelRunArgs(kernel="writer", runtime_arg_values=dm_args),
    ] + ([E.KernelRunArgs(kernel="res_reader", runtime_arg_values=dm_args)] if Rr else [])
    if sharded:
        if weight_rings:  # not built without a weight, a bias and a scaler tile
            kernel_run_args.append(E.KernelRunArgs(kernel="weight_reader", runtime_arg_values=weight_args))
        device = x.device()
        noc = [device.worker_core_from_logical_core(c) for c in all_group_cores]
        combiner_noc = {c: device.worker_core_from_logical_core(group[0]) for group in blocking.groups for c in group}
        kernel_run_args.append(
            E.KernelRunArgs(
                kernel="combine",
                runtime_arg_values={
                    "group_id": group_id,
                    "send_word": {c: combine_send_word(slice_index[c], combiner_noc[c], is_combiner[c]) for c in cores},
                },
                common_runtime_arg_values={"num_rows": blocking.num_rows},
                common_runtime_array_arg_values={
                    "group_noc_x": [n.x for n in noc],
                    "group_noc_y": [n.y for n in noc],
                    **{field: [r[i] for r in rects] for i, field in enumerate(RECT_FIELDS)},
                },
            )
        )
    run_args = E.ProgramRunArgs(kernel_run_args=kernel_run_args)
    if gamma_mcast:
        # One receiver group (every engaged cluster), its first core the fixed sender; the channel adds its
        # semaphores and arguments to the weight reader.
        cores = blocking.core_set
        channel = ttnn.Mcast(
            x.device(),
            ttnn.McastConfig(noc=GAMMA_MCAST_NOC),
            cores,
            cores.num_cores(),
            ttnn.McastFixedSenderConfig(sender_index=0),
        )
        attach_mcast(channel, spec, run_args, GAMMA_MCAST_PREFIX, ["weight_reader"], GAMMA_MCAST_NOC)
    return spec, run_args, tensor_indices(residual, inplace, weight, bias)
