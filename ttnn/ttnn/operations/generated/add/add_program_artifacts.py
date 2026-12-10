# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts for add: the host side of the program (regimes, work split, thread plan, rings).

The regimes, chosen per call by select_regime() from the broadcast axis and the tensors' placement:

- `interleaved_stream` (broadcast "none"), below.
- `sharded_in_place` (broadcast "none", a group of the tensors sharded alike): see _sharded_artifacts().
- `broadcast_resident_operand` (broadcast "over_h", "over_w", "over_hw", "over_leading"): see _broadcast_artifacts().
- `number_operand` (broadcast "number", b a Python number): interleaved_stream's split with b a constant tile the
  reader fills itself (no NoC read of b), or sharded_in_place where a and out are sharded alike: see
  number_tile_word().
- `row_major_tilize` (one operand row-major beside a tile one; two row-major operands, or one beside a
  number): tile-row units, the row-major operands' rows gathered per unit, tilized on the
  NEO (or added as pseudo-tiles, direct mode), then interleaved_stream's add chain: see _tilize_artifacts().
- `valid_rows` (two tensors of one shape whose pages hold at most 16 valid rows): only those rows move, see the
  section of that name.

Regime `interleaved_stream`: the output's tile pages form one flat axis `out_tiles` (a, b and out have one
shape in this regime, so page p of each is the same tile). Contiguous page ranges go to the clusters of the core
set (split_work_to_cores, row-wise), or with every tensor in L1 the pages of each cluster's own L1 bank
(bank_affine_split, page stride NB); inside a cluster the three STRIDED rings deal the range round-robin
over the thread plan (R readers, C NEOs, W writers):

    reader hart r   reads    cluster-local tiles r, r+R, ...   (one tagged read per entry: of a in kernel
                                                                reader_a and of b in kernel reader_b, R
                                                                harts each; or both in kernel reader)
    NEO t           adds     cluster-local tiles t, t+C, ...   (compute_kernel_lib::add, one call per block)
    writer hart w   writes   cluster-local tiles w, w+W, ...   (one tagged write per entry)

Every knob is defined once below and every dependent quantity is derived from it:

    THREAD_PLAN, L1_THREAD_PLAN, MIN_TILES_PER_NEO, DRAM_SHARE_TILE_BYTES
                         (R, C, W) per cluster, chosen per call by thread_plan_for() (dram_bound(): DRAM binds
                         only where enough clusters share it); the kernels take R, C, W as CT args.
    HEAVY_ACTIVATIONS, HEAVY_CHAIN_THREAD_PLAN
                         a fused activation whose vector-unit work binds one NEO (GELU): C = 4 where THREAD_PLAN
                         would apply, lowered to a tile per NEO (thread_plan_for(), sharded_thread_plan()).
    NARROW_LAST_GELU     a GELU ending the sum's list of a result narrower than float32: the 16-bit GELU.
    SPLIT_READERS        one reader kernel per operand ring (R harts each) where the plan has the harts.
    VALID_ROWS, VR_*     regime valid_rows: pages that hold h <= 16 valid rows move only those rows.
    BANK_AFFINE_L1       every tensor in L1: the cluster of L1 bank k takes pages k, k + NB, ... (page_stride, CT).
    IN_PLACE_ONE_BLOCK   sharded_in_place, all rings borrowed: one handshake per NEO share (S / C tiles).
    VALID_FACES, VALID_FACE_ROWS
                         sharded_in_place where every page holds h <= 16 valid rows: the NEO adds two faces of
                         r rows a page, r the power of two >= h (in_place_valid_faces()).
    IN_PLACE_BATCH_STREAM, BATCH_STREAM_MAX_TILES
                         sharded_in_place, the tensors outside the shard group streamed in one explicit-sync
                         batch where they move few tiles per cluster (and then the shard grid carries the work).
    B_MCAST              broadcast_resident_operand, a ROW b shared by groups of clusters: multicast the slice
                         (mcast_groups()); off, it was slower on every shape tried.
    RING_DEPTH_PER_NEO   ring entries per NEO (the overlap of NoC transfers with the add).
    SYNC_TILES           tiles per wait/pop/reserve/push and per DEST group of the helper (CT arg).
    STREAM_GROUPS, SFPU_STREAM_GROUPS, NARROW_DRAM_GROUPS
                         `interleaved_stream`: the quantum / DEST group per call (stream_sync_tiles()) where the
                         NEOs bind it (the L1 plan; narrow MX pages on a DRAM-bound plan), SYNC_TILES elsewhere.
    STRIDED_SPLIT        `interleaved_stream` off the bank-affine split: cluster k of N takes pages k, k + N, ...
                         (strided_split()) where DRAM binds the call (strided_pays()).
    MAX_BLOCK_TILES      cap on the tiles of one helper invocation (None: the NEO's whole share).
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

from .add_mcast import attach_mcast
from .axes import AXES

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


# --- Thread plan and blocking knobs ---------------------------------------------------------------------------
# The kernels are written for any legal plan; the plan is chosen by thread_plan_for() from these constants.
# THREAD_PLAN: a call bound by data movement (one FPU add per tile over DRAM tensors) gains nothing from more
# threads, so DRAM stays at one reader, one NEO and one writer a cluster.
# L1_THREAD_PLAN: with every tensor in L1 the transfers are short and more threads pay, once each cluster has at
# least MIN_TILES_PER_NEO tiles per NEO of the plan; below that the fixed cost of starting the extra NEOs
# outweighs them. A plan of two NEOs between the two had no steady advantage (the L1 bank pattern of the shape
# decides at those sizes), so there is none.
THREAD_PLAN = (1, 1, 1)
L1_THREAD_PLAN = (2, 4, 2)
MIN_TILES_PER_NEO = 3
# The same threshold on the shard grid (regime sharded_in_place) where the add runs on the vector unit (a float32
# operand or result, vector_add_group()): a NEO's add of a float32 tile costs several times the FPU add's, so a
# single tile already repays the start of another NEO.
SFPU_MIN_TILES_PER_NEO = 1
RING_DEPTH_PER_NEO = 2
SYNC_TILES = 1
MAX_BLOCK_TILES = None
# Regimes `interleaved_stream`, `number_operand` and `broadcast_resident_operand`: the result's write groups in flight
# per writer hart (kernels/add_writer.cpp, BoundedDrain; a group is the NEOs' handshake quantum on the stream, one
# tile on the broadcast walk). 0: implicit sync, which acks a ring entry once its write has left L1 and bounds nothing
# beyond that, so a long call into DRAM keeps an unbounded number of writes waiting at the DRAM NIUs (Qwen's vision
# residual, [1,1,12288,1024], and its bias over [6,2048,3072] are such calls). Q > 0 (at most 8, the
# user transaction ids): explicit sync, a group popped once its writes have left L1 and group k - Q landed before
# group k is issued. writer_inflight() takes it where it pays: one tile a group with several NEOs a hart (C / W > 1)
# is slower drained than under implicit sync.
WRITE_INFLIGHT = 8


def writer_inflight(threads, group, write_inflight=None):
    """The writer's write groups in flight (WRITE_INFLIGHT) for plan `threads` and a drain group of `group` tiles,
    or 0 (implicit sync) where a writer hart serves several NEOs one tile at a time (C / W > 1, group 1): each entry
    would wait for its write to leave L1 before the next NEO's is awaited, which the interrupt handler's ack does not
    make it do, and the plan rule gives such plans only to calls DRAM does not bind (L1_THREAD_PLAN: operands in L1, or
    few clusters; HEAVY_CHAIN_THREAD_PLAN: a GELU binds the NEOs), whose writes do not queue at DRAM. An int
    `write_inflight` overrides the rule (tests, measurements)."""
    if write_inflight is not None:
        if not 0 <= write_inflight <= 8:
            raise ValueError(f"add: write_inflight must be in 0 .. 8 (the user transaction ids), got {write_inflight}")
        return write_inflight
    _, c, w = threads
    return WRITE_INFLIGHT if c == w or group > 1 else 0


# Regimes `interleaved_stream` and `number_operand`: the readers fill cb_a_tiles / cb_b_tiles with explicit sync
# (kernels/add_reader.cpp, the stream branch): a hart reads groups of the NEOs' handshake quantum on user
# transaction ids and posts each group as soon as its reads have landed, polling, so it never waits on one NEO while
# another's group is in. READ_TRIDS user ids (0 .. 7) are dealt to the reader harts, each hart `read_window` groups in
# flight at most. The readers' ids overlap the writer's bounded drain (WRITE_INFLIGHT, user ids 0 .. 7): the ids above
# them are the implicit-ring pool (DFB_TXN_ID_BASE .. HW_TXN_ID_MAX), not the user range, which the NoC sanitizer
# enforces. Eight user ids are all there are, and the writer keeps its eight.
READ_TRIDS = 8


def stream_read_args(threads, sync_tiles, ring_entries, split_readers, number):
    """The stream readers' compile-time args: `read_group` (the NEOs' handshake quantum), `read_window` (groups in
    flight a hart: every group its NEOs' ring counters hold, at most its ids), `read_trids` (ids a hart: READ_TRIDS
    shared by the reader harts, a and b each R of them with split readers and a tensor b), `read_trid_a` /
    `read_trid_b` (the first id of each reader kernel) and `read_trid_step` (ids between harts r and r + 1)."""
    R, C, _ = threads
    harts = R * (2 if split_readers and not number else 1)
    groups = ring_entries // C // sync_tiles * (C // R)
    trids = max(1, min(groups, READ_TRIDS // harts))
    return {
        "read_group": int(sync_tiles),
        "read_window": int(min(groups, READ_TRIDS, trids)),
        "read_trids": int(trids),
        "read_trid_a": 0,
        "read_trid_b": int(R * trids if split_readers and not number else 0),
        "read_trid_step": int(trids),
    }


# Regime `broadcast_resident_operand`: the walk's FULL operands (a, and b where both are FULL and b is not held) fill
# their rings with explicit sync, polled, as the stream's readers do (walk_stream_reader in
# kernels/add_walk_dm.hpp): groups of the handshake quantum on user transaction ids in the walk's page order, each
# posted as soon as its id has flushed, issued only into the counter's free space. WALK_POLL False: implicit sync
# (one tagged read per entry, the DM0 interrupt handler posting it).
WALK_POLL = True
# The walk's window where one FULL operand is read beside a held row, a column or a scalar (walk_window()): a
# cluster reads one DRAM page per result page it writes, so both DRAM directions bind together, and the reads and
# the writes in flight together set the rate. The polled ring and cb_out_tiles hold WALK_DEPTH_PER_NEO entries a
# NEO; a polled hart keeps WALK_LONG_WINDOW groups in flight (at most its ids) where its cluster's share is at least
# WALK_LONG_TILES tiles, the steady state that window feeds, and WALK_SHORT_WINDOW groups on a shorter share, where
# reads in flight beyond it delay the landings the NEO waits for first (b's tile, a's first tiles) more than they
# add rate. Two FULL operands (the reads alone bind): ring_depth_per_neo, every group the counters hold in flight.
WALK_DEPTH_PER_NEO = 8
WALK_SHORT_WINDOW = 4
WALK_LONG_WINDOW = 8
WALK_LONG_TILES = 128
# measurements only: the polled ring's and cb_out_tiles' entries per NEO, and the window, over the rule
WALK_READ_DEPTH_PER_NEO = None
WALK_OUT_DEPTH_PER_NEO = None
WALK_READ_WINDOW_CAP = None


def walk_polled(a_role, b_kind, split_readers):
    """(poll_a, poll_b): which FULL rings the walk's readers fill with explicit sync. Split readers: each FULL
    operand's own reader. One reader of both rings: both or neither (two FULL operands), because the polled
    reads keep the command buffer's state, which an implicit read of the other ring would overwrite."""
    if not WALK_POLL:
        return False, False
    if split_readers:
        return a_role == ROLE_FULL, b_kind == ROLE_FULL
    both = a_role == ROLE_FULL and b_kind == ROLE_FULL
    return both, both


def walk_window(a_role, b_kind, polled, ring_depth_per_neo, core_tiles):
    """(entries per NEO of a polled FULL ring, of cb_out_tiles, the most groups a polled hart keeps in flight or
    None) for the walk's window rule (WALK_DEPTH_PER_NEO): one FULL operand read and polled, `core_tiles` on the
    busiest cluster. A ring_depth_per_neo other than RING_DEPTH_PER_NEO (tests, measurements) is kept."""
    read = out = ring_depth_per_neo
    window = None
    if polled and (a_role == ROLE_FULL) + (b_kind == ROLE_FULL) == 1 and ring_depth_per_neo == RING_DEPTH_PER_NEO:
        read = out = WALK_DEPTH_PER_NEO
        window = WALK_LONG_WINDOW if core_tiles >= WALK_LONG_TILES else WALK_SHORT_WINDOW
    return (
        WALK_READ_DEPTH_PER_NEO or read,
        WALK_OUT_DEPTH_PER_NEO or out,
        WALK_READ_WINDOW_CAP or (None if WALK_READ_DEPTH_PER_NEO else window),
    )


def walk_read_args(threads, sync, ring_entries, split_readers, poll_a, poll_b, window=None):
    """The polled walk readers' compile-time args, as stream_read_args(): `read_group` (the handshake quantum),
    `read_trids` (user ids a hart: READ_TRIDS dealt over the polling harts), `read_window` (groups in flight a
    hart: every group its counters hold, at most its ids and `window`), `read_free0` (groups issued from the
    start without a look at the free space: the rings start empty), `read_trid_a` / `read_trid_b` /
    `read_trid_step`."""
    if not (poll_a or poll_b):
        return {}
    R, C, _ = threads
    harts = R * ((int(poll_a) + int(poll_b)) if split_readers else 1)
    groups = ring_entries // C // sync * (C // R)
    trids = max(1, min(groups, READ_TRIDS // harts))
    window = min(groups, trids, window or groups)
    return {
        "read_group": int(sync),
        "read_window": int(window),
        "read_trids": int(trids),
        "read_free0": int(window),
        "read_trid_a": 0,
        "read_trid_b": int(R * trids if split_readers and poll_a and poll_b else 0),
        "read_trid_step": int(trids),
    }


def derive_args(counts, starts, page_stride=1):
    """The stream DM kernels' derive_* compile-time args (stream_reader_prologue): derive_start = 1 where every
    engaged cluster has the same tile count (derive_tiles) and its first page is its row-major index in the rectangle
    of the engaged clusters (corner derive_x0, derive_y0, derive_gw wide; the rectangle is exactly the engaged set)
    times derive_step: that count on a contiguous split (page stride 1), 1 on the strided split (cluster k
    of N takes pages k, k + N, ...). The readers then take their tiles from their logical coordinates instead of two
    uncached runtime-arg loads before their first read, and so does the writer before its first write
    (writer_derive). derive_start = 0 otherwise: the runtime args num_tiles /
    start_id are read. (A count as a compile-time arg builds the readers once per count.)"""
    off = {"derive_start": 0, "derive_tiles": 0, "derive_step": 0, "derive_x0": 0, "derive_y0": 0, "derive_gw": 1}
    cores = list(counts)
    if not cores or len(set(counts.values())) != 1:
        return off
    per = next(iter(counts.values()))
    step = per if page_stride == 1 else 1
    x0, y0 = min(c.x for c in cores), min(c.y for c in cores)
    gw, gh = max(c.x for c in cores) - x0 + 1, max(c.y for c in cores) - y0 + 1
    if len(cores) != gw * gh or len({(c.x, c.y) for c in cores}) != len(cores):
        return off
    if any(starts[c] != ((c.y - y0) * gw + (c.x - x0)) * step for c in cores):
        return off
    return {
        "derive_start": 1,
        "derive_tiles": int(per),
        "derive_step": int(step),
        "derive_x0": int(x0),
        "derive_y0": int(y0),
        "derive_gw": int(gw),
    }


# Regime `broadcast_resident_operand`: ring capacity of the resident row slice of the smaller operand, in
# slices (1: the next block's slice is read once the current one is popped; 2: it is read while the current
# block is added).
B_RESIDENT_SLICES = 2
# Regime `broadcast_resident_operand`, a COL operand beside a ROW one (over_hw, each operand the smaller in one dim):
# the tile is built in DEST on the vector unit (fill, row broadcast, column broadcast per tile), which binds the op
# where THREAD_PLAN would apply, so more NEOs pay once each cluster has MIN_TILES_PER_NEO tiles per NEO of it.
DEST_EXPAND_THREAD_PLAN = (1, 4, 1)
# One reader kernel for both operands (False), or one per operand ring (True: kernels reader_a and reader_b, R
# threads each), so a reader hart issues one read per tile, not two: the reader's per-entry cost (counter wait,
# address, issue) bound the op. Default for both regimes, wherever the plan leaves the harts for it
# (split_readers_for); the builder's split_readers keyword overrides it.
SPLIT_READERS = True

# Regime `interleaved_stream` with a, b and out all interleaved in L1: page p of each lives in L1 bank p % NB of
# one bank -> cluster map (every interleaved buffer starts at bank 0), so the cluster that owns bank k takes the
# pages k, k + NB, k + 2 NB, ... (page stride NB) and every read and write stays in its own L1: no transfer
# crosses the mesh. The contiguous split (stride 1) sends each cluster's pages to all NB banks, all-to-all over
# the one NoC, which bound the float32 calls in L1. Taken where every bank's cluster is in the call's core set, each
# cluster holds one bank, and the busiest cluster has at least as many tiles as the L1 plan needs
# (MIN_TILES_PER_NEO per NEO of L1_THREAD_PLAN); else the contiguous split, which is no slower on so few tiles.
BANK_AFFINE_L1 = True
# Regime `interleaved_stream` / `number_operand` where the bank-affine split does not apply (operands or result in
# DRAM): the k-th of the N engaged clusters takes pages k, k + N, k + 2 N, ... (strided_split(), page stride N on
# the kernels' page_stride path) instead of a contiguous range, where DRAM traffic binds the call (strided_pays():
# dram_bound() on the engaged clusters); the contiguous split elsewhere (a stream on few clusters at the L1 plan is
# slower strided).
STRIDED_SPLIT = True

# Regime `sharded_in_place`: the plan on the shard grid. A borrowed ring needs no reader or writer hart (one
# credit-only thread), so R and W only serve a tensor outside the shard group, streamed through its accessor.
# C is lowered to a divisor of the shard's tiles (a borrowed STRIDED ring deals its entries evenly over C NEOs),
# and to 1 below MIN_TILES_PER_NEO tiles per NEO, as on the L1 plan.
SHARDED_THREAD_PLAN = (2, 4, 2)
# In place only where the busiest thread of the shard grid (a NEO's S / C tiles, or a streaming hart's S / R or
# S / W) has at most this many times the tiles per cluster of the whole grid (an even spread): a shard grid of
# few clusters holding many tiles is faster spread over the grid through the accessors.
IN_PLACE_MAX_LOAD_RATIO = 4
# Every tensor borrowed (a, b and out each in its own shard, or a number b: no NoC transfer at all), the add on the
# FPU (no float32 tensor: its add, or a float32 result's, runs on the vector unit) and no activation: in place
# whatever the load ratio. Such a zero-copy group beats the stream over the grid at every load, because the stream
# reads the same shards from the same few L1 banks through the NoC. False: the ratio alone. Not taken where the add
# runs on the vector unit at one NEO (see IN_PLACE_ZERO_COPY_SFPU).
IN_PLACE_ZERO_COPY = True
# IN_PLACE_ZERO_COPY for a zero-copy group whose add runs on the vector unit (vector_add_group(), no activation),
# where its in-place plan has more than one NEO (SFPU_MIN_TILES_PER_NEO; a shard of a prime number of tiles keeps C =
# 1 and the ratio: one NEO adding a whole shard on the vector unit is slower than the stream). False: the ratio alone
# for these.
IN_PLACE_ZERO_COPY_SFPU = True
# a, b and out interleaved in L1 (b may be a number), one tile grid, one L1 bank per cluster: bank k's pages
# k, k + NB, ... lie back to back at the buffer's address on bank k's cluster, which is how a shard lies. So each
# ring is borrowed from its tensor's bank (a DataflowBufferSpec with `borrowed_from`, M = ceil(pages / NB) entries,
# the bank's whole allocation) and the call runs the sharded_in_place kernels unchanged on the banks' clusters: no NoC
# transfer instead of the bank-affine stream's local NoC reads and writes (interleaved_group()). A bank with fewer
# pages adds its last, unused slot too (its own allocation in every tensor; the value is never read). Taken where it
# gives the vector unit no fewer NEOs than the stream (in_place_interleaved_pays()). False: interleaved_stream and
# number_operand for these calls.
IN_PLACE_L1_INTERLEAVED = True
# One block per shard: with a, b and out all borrowed (every ring credited in full before the add starts), the
# handshake quantum is the NEO's whole share, S / C tiles (one wait, one pop, one reserve, one push per ring per
# NEO; the chain still clamps its DEST group to the DEST). A shard group with a streamed tensor keeps SYNC_TILES
# (its streamed ring overlaps the transfers with the add). False: SYNC_TILES everywhere.
IN_PLACE_ONE_BLOCK = True
# One credit-only reader kernel (one thread) for both borrowed operand rings, instead of reader_a and reader_b.
# Off: the one hart posts the 2 C credits in series, which is slower than two reader kernels.
IN_PLACE_ONE_READER = False
# Threads of each credit-only kernel (a borrowed ring's DM end), a divisor of C: each of N threads posts C / N of the
# ring's NEO counters (add_shard::credit_produced / retire_consumed), so the C posts of a ring run N at a time
# instead of in series. Lowered until the DM kernels fit the free harts (sharded_kernel_threads()). Taken where
# IN_PLACE_FULL_DEST is (in_place_credit_threads(): a NEO share of more than a half-DEST group); on a share of one
# DEST group the second thread's start costs more than the posts it saves.
IN_PLACE_CREDIT_THREADS = 2
# DEST single-buffered (full sync) on the in-place path: a DEST group holds twice the tiles (8 with the 32-bit DEST),
# so a NEO's share takes half the DEST sections, each section's fixed cost (the math / pack hand-over and the
# chain's per-group init) paid half as often, at the price of the packer no longer draining one half while math
# fills the other. It can only pay where the handshake quantum is larger than a half-DEST group
# (in_place_full_dest()): every ring is credited in full before the add (IN_PLACE_ONE_BLOCK), so the overlap that
# half sync buys is only the packer's, and a share of one half-DEST group or less gains nothing.
# Off: with the lean add (add_lean_stream.hpp: the unpack thread's ring wait does not spin the RISC) a DEST
# section's fixed cost is small, so the packer draining one half while math fills the other is worth more than half
# the sections.
IN_PLACE_FULL_DEST = False
# Where each of a, b, out is sharded its own way (every shard config is shared by one tensor), the grid the call
# runs in place on: True: the usable config of least tie_cost() (the busiest thread's tiles, at least
# MIN_TILES_PER_NEO, then the fewest clusters); False: out's, else a's. Aligning the work with a grid saves that
# tensor's NoC transfers, but a grid of few clusters serialises the tiles on them, so the load decides.
SHARD_TIE_BY_LOAD = True
# Regime `sharded_in_place`, the tensors outside the shard group (streamed through their accessors): one
# explicit-sync thread per tensor moves its whole shard in one batch (every transfer issued at once, tagged with the
# user transaction id 0, one barrier, one credit per NEO counter) through a fresh ring of S entries, instead of R / W
# implicit-sync harts moving it one ring entry at a time (a DM0 interrupt per entry batch, DM0's implicit-sync flush
# at kernel exit). The compute kernel then takes its whole share in one handshake, as with every ring borrowed
# (IN_PLACE_ONE_BLOCK). Taken where the streamed tiles per cluster, S x the streamed tensors, are at most
# BATCH_STREAM_MAX_TILES: a batch serialises the cluster's read, add and write phases, which costs more than the
# per-entry overhead it saves once a cluster moves many tiles. Where it is taken, the shard grid carries the work
# (in_place_pays()): at most that many tiles cross the NoC per cluster. False: the per-entry stream, and
# in_place_pays() by IN_PLACE_MAX_LOAD_RATIO alone.
IN_PLACE_BATCH_STREAM = True
BATCH_STREAM_MAX_TILES = 8
# Regime `sharded_in_place` beside an operand read from DRAM (a tensor a or b outside the shard group, in DRAM): the
# in-place regime streams it per entry or, batched, in a read phase before the add, while interleaved_stream overlaps
# its reads with the adds and the writes and posts each group as soon as it lands (explicit-sync readers), which is
# faster. False: select_regime() does not take sharded_in_place for such a call (dram_streamed()), which goes to the
# stream split (interleaved_stream / number_operand). A call whose batch only copies from L1 stays in place.
IN_PLACE_DRAM_STREAMS = False


def dram_streamed(group, tensors):
    """Whether sharded_in_place would stream an operand of `tensors` (a, b, out) from DRAM: a tensor a or b that is
    neither borrowed by `group` nor a number, in a DRAM buffer."""
    return any(
        name not in group.borrowed and not is_number(t) and t.memory_config().buffer_type == ttnn.BufferType.DRAM
        for name, t in zip(("a", "b"), tensors[:2])
    )


# Layered on `broadcast_resident_operand` with a ROW b: where every engaged cluster's range lies inside one block and
# the clusters that share a block's b slice form equal groups of two or more, the first cluster of each group reads
# the slice from DRAM once and multicasts it into the same ring slots of the others (ttnn.Mcast + MCAST_ARRAY_ARGS,
# receiver handshake), instead of every cluster reading it (mcast_groups()). The kernel reader_b becomes one
# explicit-sync thread. Off: it was slower on every shape tried.
B_MCAST = False
# Regime `broadcast_resident_operand`, two FULL operands (over_leading), one of them broadcast over a leading-dim
# group: hold that operand's tile-row segment resident across the images that share it (resident_group(),
# add_broadcast::RESIDENT_IMAGES), so it crosses its tier about once per cluster instead of once per result tile.
# Taken where every cluster has at least RESIDENT_MIN_TILES tiles (with one tile per cluster nothing is shared
# inside a cluster).
RESIDENT_IMAGES = True
RESIDENT_MIN_TILES = 2
# Regime `broadcast_resident_operand` with an activation list on the operand bound to "b" (a ROW slice, a SCALAR tile,
# a COL tile per tile-row, or a segment held across images) and operands not added on the vector unit: run the
# list once per resident slice, in a pre-pass of the compute kernel into a ring of its own (cb_b_act), instead of on
# every use of the slice in the add (kernel define ADD_B_ACT_ROWS). True: so; False: the list on every
# use, on b's DEST slot. float32 operands keep the per-use form: their rings unpack to DEST, and a ring the compute
# kernel owns cannot be reloaded with UnpackToDest on this part.
B_ACT_ONCE = True
# ... a COL b has one tile per tile-row of a block: the pre-pass activates at most B_ACT_COL_ROWS of them at a time
# (cb_b_act's capacity per NEO), the add then consumes that many rows.
B_ACT_COL_ROWS = 8
# ... and where its operands are read from DRAM and the grid would give each cluster fewer than RESIDENT_MIN_TILES
# tiles, engage only as many clusters as give each that many, so the shared tiles are read once per cluster instead
# of once per result tile (a DRAM read of a tile several clusters want at once is the cost). In L1 the full spread
# stays faster.
RESIDENT_CONCENTRATE_DRAM = True
# Regime `row_major_tilize` (one operand row-major beside a tile one): the unit is a chunk of
# one tile-row, TILIZE_CHUNK_TILES tiles wide (None: the widest divisor of the row's Wt tiles whose rings fit
# RING_BYTES_CAP, the whole row where it fits). The row-major ring holds TILIZE_ROWS_PER_NEO units per NEO (2: the next
# unit's rows are gathered while this one is tilized and added); a NEO tilizes TILIZE_BLOCK_UNITS units, then adds them
# in one chain. Narrower units, a block of two units and one or three row entries per NEO were each tried and are no
# faster.
TILIZE_CHUNK_TILES = None
TILIZE_ROWS_PER_NEO = 2
TILIZE_BLOCK_UNITS = 1
# ... the row-major operand's reader issues one NoC read per row piece (32 per unit), so its threads can bind the call
# where the tile reader's do not: TILIZE_ROWS_THREADS threads for it (None: the plan's R, like the tile reader; a
# divisor of C, with the tile reader and the writer on the free harts left).
TILIZE_ROWS_THREADS = None
# ... the auto plan's C at most TILIZE_MAX_COMPUTE_THREADS (not with a heavy activation chain, which binds the NEOs):
# the row gather binds the cluster, and two NEOs are faster than four on every shape tried.
TILIZE_MAX_COMPUTE_THREADS = 2
# A row-major result (both operands row-major, or one beside a number) is untilized on the NEO
# into cb_out_rows, one entry per unit; the ring holds TILIZE_OUT_ROWS_PER_NEO entries per NEO (2: the writer scatters
# one unit's rows while the NEO untilizes the next). The rings of a call fit the cluster's L1 together:
# get_max_worker_l1_unreserved_size() less TILIZE_L1_RESERVE_BYTES (a call has up to six rings, each up to a unit wide).
TILIZE_OUT_ROWS_PER_NEO = 2
TILIZE_L1_RESERVE_BYTES = 256 * 1024
# Direct mode's handshake quantum (add_tilize.hpp, piece_quantum): a unit's pseudo-tiles move between a
# DM hart and its NEO TILIZE_PUSH_TILES at a time (the largest power-of-two divisor of cw not above it), each piece
# posted / retired as soon as its rows are moved, so gather, add and scatter overlap inside a unit. None: the whole
# unit at once. Only where a DM kernel has a thread per NEO (elsewhere the whole unit), and only with bank-run
# units or a tensor in DRAM (tilize_push_for): tile-row units in L1 are slower with it.
TILIZE_PUSH_TILES = 2
# Bank runs. In direct mode with no broadcast and every tensor interleaved in one buffer with row pages
# that need no alignment padding, a unit is 32 consecutive pages of one bank (TILIZE_BANK_RUNS; add_tilize.hpp,
# bank_span): they lie back to back there, so each operand's unit is one read and the result's one write (C = 1; at
# C > 1 one per pseudo-tile), where a tile-row unit is 32 row reads. In L1 the clusters take their own banks' units.
TILIZE_BANK_RUNS = True

# The Quasar cluster as this program assumes it; Python has no query for these.
NEOS = 4  # compute engines per cluster
FREE_DM_HARTS = 6  # of 8 DM cores: DM0 serves the ring interrupts, DM1 is the remapper
RING_BYTES_CAP = 1_048_560  # one DataflowBuffer ring, compute side (1 MiB - 16 B)
TILE_HW = 32


def reader_kernels(split_readers):
    """The reader kernels of the program: one reading both operands, or one per operand ring (split_readers)."""
    return ("reader_a", "reader_b") if split_readers else ("reader",)


def stream_lean_bindings(threads, split_readers, number, write_inflight):
    """Whether interleaved_stream declares its operand rings the other way round and drains cb_out_tiles
    with the lean writer. Every ring a DM kernel is bound to as its producer costs that hart's firmware a producer's
    set-up before the kernel starts (its tile counters reset and sized, two fences, the producer signal published),
    and the DM start-ups stand on the stream's critical path. Declared the other way round (the
    compute kernel the producer of cb_a_tiles / cb_b_tiles, each reader their consumer: the data still flows reader
    -> NEO), the NEO's pack firmware does that set-up at the NEO's start, well before the DM kernels start; each
    reader waits for the NEO's producer signal before its first post (add_stream_dm.hpp, ADD_REV_RING) and the unpack
    thread enables its own ops on the rings (add_compute.cpp, ADD_REV_A / ADD_REV_B). The writer reads cb_out_tiles'
    counter from the firmware's interface without a DataflowBuffer object (add_writer.cpp, ADD_LEAN_OUT).

    Taken with split readers, a tensor b, one ring counter a writer hart (C == W) and the bounded drain (Q > 0,
    writer_inflight(): always so at C == W unless a test asks for write_inflight=0). Not where C != W: the lean
    writer takes one counter a hart and Q > 0 (inexpressible otherwise as written), and the reversed rings alone are
    slower there."""
    _, C, W = threads
    return bool(split_readers and not number and C == W and write_inflight > 0)


def split_readers_for(threads, split_readers=None):
    """split_readers as asked, else SPLIT_READERS where the plan leaves a free hart for every thread of a second
    reader kernel (2R + W <= 6), else one reader kernel."""
    if split_readers is not None:
        return split_readers
    r, _, w = threads
    return SPLIT_READERS and 2 * r + w <= FREE_DM_HARTS


def validate_thread_plan(threads, split_readers=False):
    """C in {1, 2, 4}, R | C and W | C (STRIDED rings), and every DM thread on a free hart: R per reader kernel
    (two of them with split_readers) plus W."""
    r, c, w = threads
    harts = r * len(reader_kernels(split_readers)) + w
    if not (c in (1, 2, 4) and r >= 1 and w >= 1 and harts <= FREE_DM_HARTS and c % r == 0 and c % w == 0):
        raise ValueError(
            f"add: thread plan (R, C, W) = {threads}, split_readers={split_readers}: need C in (1, 2, 4), "
            f"{harts} DM threads <= {FREE_DM_HARTS}, R | C, W | C"
        )


REGIMES = {
    "none": "interleaved_stream",
    **{w: "broadcast_resident_operand" for w in ("over_h", "over_w", "over_hw", "over_leading")},
    "number": "number_operand",
}


# --- Regime `number_operand` (broadcast "number") ------------------------------------------------------------------
#
# b is a Python number. The host rounds it to the format its operand is computed in (its float32 value beside float32
# operands, else the bfloat16 value nearest to that, ties to even) and hands its bits to the
# kernels as a common runtime arg (b_bits: a runtime value, so every number shares one compiled program). Kernel
# reader_b (one thread, ADD_B_NUMBER) builds one tile per NEO in cb_b_tiles itself: zeroed by the NoC, the number
# at element [0][0], explicit sync (the ring is listed in its disable_dfb_implicit_sync_for). The NEO holds it for
# its one block (WaitPolicy::Upfront / PopPolicy::AtEnd) and adds it with BroadcastDim::Scalar (float32: the vector
# unit's scalar spread, as for float32 operands). b crosses no NoC at all; a and out move as on interleaved_stream,
# or in place where a and out are sharded alike (sharded_in_place with a number b).
#
# One block per NEO: the scalar ring holds one entry per NEO and every NEO consumes exactly one, so every NEO of a
# cluster must have at least one tile (the plan falls back to THREAD_PLAN where a cluster has fewer tiles than C)
# and its block is its whole share (max_block_tiles does not apply).
NUMBER_ENTRIES_PER_NEO = 1


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# Beside an MX result, the padding of an edge tile must hold 0 after the add: an MX block is 32
# values in face order (two 16-wide face rows) with one shared scale, and `0 + number` in the padding of a block
# that also holds real values sets that scale above them. Edge mode (ADD_NUMBER_EDGE, kernels/add_number_edge.hpp):
# reader_b writes NUMBER_EDGE_ENTRIES_PER_NEO tiles per NEO (the number, a row tile and a column tile of the number
# in the valid columns / rows) and the compute kernel adds the number to an edge tile through them (Row / Col
# broadcast, the corner in DEST), to the interior tiles by the Scalar broadcast. Taken
# only where it changes a result: an MX result, W % 32 != 0 or H % 32 odd (an even H remainder pairs whole padding
# rows into blocks of their own). Every other number call keeps the one-tile ring and the one-chain block.
NUMBER_EDGE_ENTRIES_PER_NEO = 3  # kernels/add_number_edge.hpp: SCALAR_TILE, ROW_TILE, COL_TILE


def number_edge(out):
    """(valid columns of the last tile column, valid rows of an image's last tile-row) of the edges an MX result
    beside a number treats (TILE_HW for an edge left as it is), or None where no edge is treated."""
    if out.dtype not in ttnn.MX_DTYPES:
        return None
    shape = tuple(out.shape)
    wr = shape[-1] % TILE_HW
    hr = (shape[-2] if len(shape) >= 2 else 1) % TILE_HW
    edge = (wr or TILE_HW, hr if hr % 2 else TILE_HW)
    return None if edge == (TILE_HW, TILE_HW) else edge


def number_edge_args(out, a, edge):
    """The common runtime args of edge mode, beside the per-core walk args (pg_base, and the common pg_span /
    pg_span_step / pg_col_step of the regime's tile order: add_number_edge.hpp, Walk)."""
    shape = tuple(out.shape)
    return {
        "edge_wr": edge[0],
        "edge_hr": edge[1],
        "edge_Wt": tile_view(shape)[1],
        "edge_Ht": math.ceil((shape[-2] if len(shape) >= 2 else 1) / TILE_HW),
        "b_elem_bytes": 4 if kernel_tile_format(a).dtype == ttnn.float32 else 2,
        "edge_b_tiles": NUMBER_EDGE_ENTRIES_PER_NEO,
    }


def number_entries_per_neo(edge):
    return NUMBER_EDGE_ENTRIES_PER_NEO if edge else NUMBER_ENTRIES_PER_NEO


def number_tile_word(number, dtype):
    """The 32-bit word at the start of the number's tile, element [0][0]: the float32 bits beside a
    float32 tensor; else the nearest bfloat16 (via float32, ties to even) in the low half, element [0][1] zero."""
    import torch

    value = torch.tensor([float(number)], dtype=torch.float64).to(torch.float32)
    if dtype == ttnn.float32:
        return int(value.view(torch.int32).item()) & 0xFFFFFFFF
    return int(value.to(torch.bfloat16).view(torch.int16).item()) & 0xFFFF


class _KernelTiles:
    """The entry format of a ring whose tiles the program writes or packs itself, apart from any tensor: a tile page
    of `dtype`. _program_spec() reads `.dtype` and `.buffer_page_size()` from it as from a tensor."""

    def __init__(self, dtype):
        self.dtype = dtype

    def buffer_page_size(self):
        return ttnn.tile_size(self.dtype)


def kernel_tile_format(t):
    """The format of a ring of values the program computes or writes itself beside operand `t` (the number tile of
    regime number_operand; cb_b_act, b's activated slice): `t`'s own, but bfloat16 beside MX operands.
    The unpacker decodes an MX page to bfloat16 and the add is the bfloat16 one, so a number beside MX operands is a
    bfloat16 value (the word number_tile_word() writes), and an activated operand packed back to MX would be
    rounded once more before the sum."""
    return _KernelTiles(ttnn.bfloat16) if t.dtype in ttnn.MX_DTYPES else t


def _shape_of(x):
    return () if is_number(x) else tuple(x.shape)


# --- Regime `valid_rows` -------------------------------------------------------------------------------------------
#
# Where every tile page of a, b and the result holds only h <= 16 valid rows (H <= 16: each page is the last tile-row
# of its image), a page's data are rows 0 .. h-1 of face 0 and of face 1: two pieces of h*16 elements, 1/16 of the
# page at h = 2. Only those move. The readers gather the pieces of P = tile bytes / (2 * piece) pages of one DRAM (or
# L1) bank into one ring entry, a pseudo-tile, which the NEO adds with the stream path's chain unchanged (the add is
# elementwise: a, b and the result share the map); the writer scatters each sum pseudo-tile back to its pages' valid
# rows and never writes their padding (the padding of a tile-layout result is not part of the result; an MX result,
# whose padding shares a block scale with real values, is outside the regime). kernels/add_valid_rows.hpp has the walk.
#
#     split   the B * J pseudo-tiles (J of each of the B banks) in contiguous ranges per cluster (split_tiles); NEO t
#             of C takes the cluster's pseudo-tiles t, t+C, ... (STRIDED rings)
#     plan    VR_THREAD_PLAN (2, 2, 2): one DM hart per NEO on each of reader_a, reader_b and the writer (R = C = W,
#             3C <= 6 harts), C lowered while a cluster has fewer pseudo-tiles; DEST groups of stream_sync_tiles()
#     rings   explicit sync on all three (the DM kernels list them in disable_dfb_implicit_sync_for); a hart keeps
#             VR_INFLIGHT pseudo-tiles in flight, each on its user trid (j % 8), posted / retired in order
#
# Taken where valid_rows_h() holds, with any activation lists (the stream's compute chain, on pseudo-tiles), instead
# of interleaved_stream, and after the in-place regimes: they move nothing, so they are faster where they apply.
VALID_ROWS = True
FACE_HW = 16
VR_THREAD_PLAN = (2, 2, 2)
VR_DEPTH_PER_NEO = 8  # ring entries (pseudo-tiles) per NEO
# pseudo-tiles a DM hart has in flight (user trids 0 .. 7). Fewer queue fewer small reads ahead of the writer's at the
# cluster's NoC interface, but one alone is slower still. A reader holding Q unposted slots must leave its NEO a
# DEST group to pop, and a writer holding Q unretired ones a group to pack into: the ring holds Q + the group (with
# Q = 8, 8 entries and groups of 4 the call hangs).
VR_INFLIGHT = 4
# one-packet with-state transfers, the command buffer set once per bank run (add_valid_rows.hpp); False: one accessor
# transfer per piece, which is slower.
VR_FAST = True
VR_BANK_RUNS = True  # a pseudo-tile is P pages of one bank (B = the result's banks), else P consecutive pages


def _vr_dtypes():
    return (ttnn.bfloat16, ttnn.float32)


def valid_rows_h(a, b, out):
    """The valid rows h of every tile page where regime valid_rows can take the call (a, b and the result tile-layout,
    interleaved, of one shape and one dtype of bfloat16 / float32, H <= 16), else None."""
    if is_number(b):
        return None
    ts = (a, b, out)
    if any(t.layout != ttnn.TILE_LAYOUT for t in ts):
        return None
    if any(t.dtype not in _vr_dtypes() for t in ts) or len({t.dtype for t in ts}) != 1:
        return None
    if any(t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for t in ts):
        return None
    shape = tuple(out.shape)
    if tuple(a.shape) != shape or tuple(b.shape) != shape:
        return None
    H = shape[-2] if len(shape) >= 2 else 1
    if H > FACE_HW:
        return None
    if any(t.buffer_num_pages() != tile_pages(shape) for t in ts):
        return None
    return H


def vr_geometry(t, h):
    """(P source pages per pseudo-tile, piece bytes, face-1 offset bytes) of a tile tensor with h valid rows a page."""
    tile_bytes = ttnn.tile_size(t.dtype)
    elem = tile_bytes // (TILE_HW * TILE_HW)
    pb = h * FACE_HW * elem
    return tile_bytes // (2 * pb), pb, FACE_HW * FACE_HW * elem


# --- Valid faces on `sharded_in_place` -----------------------------------------------------------------------------
#
# Where every tile page of a, b and the result holds only h <= 16 valid rows (H <= 16: each page is the last tile-row
# of its image), rows 16-31 of every page (faces 2 and 3) and rows h.. of faces 0 and 1 are padding. On the in-place
# path (sharded_in_place: borrowed, batched or streamed rings alike, every entry a full page) the NEO then unpacks,
# adds and packs F = 2 faces of r rows a page only, r the power of two at least h (16 without VALID_FACE_ROWS): the
# three tile rings take the tile ttnn.Tile([r, 32]) (two faces of r rows) on entries that stay full pages, and the
# compute kernel adds with add_lean_stream.hpp's add_faces (ADD_VALID_FACES = F, ADD_FACE_ROWS = r), whose unpacker and
# packer step a full page's face (16 rows) between the two faces. The result's padding is not written (it is not part
# of the result; valid_rows does the same). A DEST group holds 64 / (F * max(r, 8)) times the
# full tiles (dest_half_tiles(vf)), and DEST is single-buffered where the NEO's share fits one full-DEST group.
#
# Taken where in_place_valid_faces() holds: bfloat16 a, b and result of one tile grid (no broadcast, b no number), the
# FPU add with at most the packer's RELU on the sum (add_compute.cpp's add_plain path). Not taken: float32 (the
# vector-unit add in DEST), a number b (its scalar-broadcast unpack indexes L1 in whole tiles), a vector-unit
# activation, an MX tensor (its page is not face-major values).
VALID_FACES = True
VALID_FACE_ROWS = True  # faces of the call's valid rows (r = the power of two >= H); False: faces of 16 rows
_TILE_RINGS = ("cb_a_tiles", "cb_b_tiles", "cb_out_tiles")


def in_place_valid_faces(a, b, out, activations=None):
    """(F, r) where the in-place add may add F = 2 faces of r rows of every tile page and nothing else (see above),
    else None."""
    if is_number(b):
        return None
    ts = (a, b, out)
    if any(t.layout != ttnn.TILE_LAYOUT or t.dtype != ttnn.bfloat16 for t in ts):
        return None
    if len({tile_view(t.shape) for t in ts}) != 1 or tuple(a.shape) != tuple(b.shape):
        return None
    if vector_unit_lists(activations or NO_ACTIVATIONS):
        return None
    shape = tuple(out.shape)
    H = shape[-2] if len(shape) >= 2 else 1
    if H > FACE_HW:
        return None
    r = FACE_HW
    if VALID_FACE_ROWS:
        r = 1
        while r < H:
            r *= 2
    return 2, r


def valid_faces_defines(vf):
    """The compute kernel's defines of in_place_valid_faces()'s (F, r) (None: none)."""
    return {} if vf is None else {"ADD_VALID_FACES": str(vf[0]), "ADD_FACE_ROWS": str(vf[1])}


def valid_faces_tile(vf):
    """The tile of the three tile rings under (F, r): F = 2 faces of r rows (None: the full tile)."""
    return None if vf is None else ttnn.Tile([vf[1] * vf[0] // 2, TILE_HW])


def select_regime(broadcast, tensors=None, core_set=None, shard_lead=None, batch_stream=None, activations=None):
    """The regime of a call from its broadcast (axes.tag_broadcast), and, given the call's
    (a, b, out) and core set, from their placement: `sharded_in_place` where shard_group() finds tensors sharded
    alike and in_place_pays() says the shard grid carries the work; `row_major_tilize` wherever an operand is
    row-major (row_major_operands(): one beside a tile one, of one shape only; two row-major operands, or one beside a
    number, with any broadcast); `valid_rows` where no in-place regime takes a call of two tensors whose
    pages hold h <= 16 valid rows (valid_rows_h(), any activation). sharded_in_place is not taken where it would
    stream an operand from DRAM (IN_PLACE_DRAM_STREAMS, dram_streamed()). `activations` (the call's three
    lists; None: none) feeds fpu_add_only()."""
    fpu_only = tensors is not None and fpu_add_only(tensors, activations)
    add_only = not any(activation_names(x) for x in (activations or ()))
    if tensors is not None and row_major_operands(*tensors[:2]):
        if broadcast != "none" and rows_operand(*tensors[:2]) is not None:
            raise NotImplementedError(f"add: a row-major operand beside a tile one with broadcast={broadcast!r}")
        group = row_major_shard_group(*tensors)  # row-major shards of whole tiles: borrowed in place
        if group is not None and in_place_pays(
            group, core_set, batch_stream=batch_stream, fpu_only=fpu_only, add_only=add_only
        ):
            return "sharded_in_place"
        return "row_major_tilize"
    try:
        regime = REGIMES[broadcast]
    except KeyError:
        raise NotImplementedError(f"add: no regime is built for broadcast={broadcast!r}") from None
    if regime in ("interleaved_stream", "number_operand") and tensors is not None:
        group = shard_group(*tensors, lead=shard_lead)
        dram = group is not None and not IN_PLACE_DRAM_STREAMS and dram_streamed(group, tensors)
        if (
            group is not None
            and not dram
            and in_place_pays(group, core_set, batch_stream=batch_stream, fpu_only=fpu_only, add_only=add_only)
        ):
            return "sharded_in_place"
        group = interleaved_group(*tensors, core_set) if group is None and shard_lead is None else None
        if group is not None and in_place_interleaved_pays(group, activations):
            return "sharded_in_place"  # the L1 banks borrowed as shards
        if regime == "interleaved_stream" and VALID_ROWS and valid_rows_h(*tensors) is not None:
            return "valid_rows"  # only the valid rows of each page move
    return regime


def fpu_add_only(tensors, activations=None):
    """Whether a call of (a, b, out) is one FPU add per tile and nothing else (IN_PLACE_ZERO_COPY): no activation in
    any of its three lists, and no float32 tensor (float32 operands are added on the vector unit, and so is a float32
    result of narrower operands, wide_sum())."""
    if any(activation_names(x) for x in (activations or ())):
        return False
    return not any(t.dtype == ttnn.float32 for t in tensors if not is_number(t))


def _in_l1(t):
    return t.memory_config().buffer_type == ttnn.BufferType.L1


# DRAM binds a stream only where the clusters that share it leave each one less DRAM time per tile than one NEO takes
# to add a tile. A cluster's DRAM time per result tile grows with the clusters engaged (they share the part's two
# channels); at the one-NEO plan THREAD_PLAN a tile costs a NEO a DEST section and its unpacks. So DRAM binds where
# (engaged clusters) x (operand bytes read from DRAM per result tile) reaches DRAM_SHARE_TILE_BYTES, about what the
# part's DRAM reads while one NEO adds a tile; under it the NEO and the DM threads bind and the L1 plan pays.
# Where the one-NEO plan groups its DEST sections (NARROW_DRAM_GROUPS: narrow MX pages), a tile costs that NEO about
# 1/g of a section, so the threshold is DRAM_SHARE_TILE_BYTES / g.
DRAM_SHARE_TILE_BYTES = 36 * 1024


def one_neo_group(page_bytes, activations=None):
    """The DEST group of the one-NEO plan (THREAD_PLAN) on a DRAM stream of operand pages of `page_bytes`
    (stream_sync_tiles() at C = 1, before the share's two-group condition): NARROW_DRAM_GROUPS, else SYNC_TILES."""
    if vector_unit_lists(activations):
        return SYNC_TILES
    return next((g for limit, g in NARROW_DRAM_GROUPS if page_bytes <= limit), SYNC_TILES)


def dram_bound(tensors, clusters=None, activations=None):
    """Whether DRAM traffic binds a call whose last tensor is the result and the others its operands (a number
    operand is no tensor), on `clusters` engaged clusters (None: as many as the part has, so DRAM binds every operand
    read from it): operands read from DRAM where `clusters` times their page bytes reach DRAM_SHARE_TILE_BYTES over
    the one-NEO plan's DEST group (one_neo_group()), or, with the operands in L1, a result written to DRAM in pages as
    large as an operand's.
    A result in a narrower format than its operands (an MX type, or bfloat16 from float32 operands) leaves the NEOs
    as the bound once the operands are in L1, and the L1 plan pays. Operands in DRAM bind the call
    on the DRAM reads whatever the result's format."""
    *operands, out = tensors
    in_dram = [t for t in operands if not _in_l1(t)]
    if in_dram:
        group = one_neo_group(min(t.buffer_page_size() for t in in_dram), activations)
        read = sum(t.buffer_page_size() for t in in_dram)
        return clusters is None or clusters * read * group >= DRAM_SHARE_TILE_BYTES
    return not _in_l1(out) and out.buffer_page_size() >= min(t.buffer_page_size() for t in operands)


# Fused activations whose vector-unit work per tile binds a NEO even under a DRAM stream: a GELU tile (in either form,
# NARROW_LAST_GELU) takes a NEO several times the DRAM time per tile of the stream on one cluster, so one NEO makes
# the call compute-bound and C = 4 hides it under the stream. RELU, SILU, TANH, SIGMOID and SQUARE fit under the
# stream on one NEO.
HEAVY_ACTIVATIONS = ("gelu",)
# The plan of a call with a heavy chain where THREAD_PLAN would apply (DRAM traffic binds it, or too few tiles per
# cluster for L1_THREAD_PLAN), with C lowered to the busiest cluster's tiles (a NEO without a tile adds nothing): one
# GELU tile per NEO already repays a NEO's start. More reader or writer threads, deeper rings and larger DEST groups
# do not help it.
HEAVY_CHAIN_THREAD_PLAN = (1, 4, 1)


def heavy_chain(activations):
    """Whether one of the three activation lists of a call (None: no activations) holds a HEAVY_ACTIVATIONS entry."""
    return any(n in HEAVY_ACTIVATIONS for x in (activations or ()) for n in activation_names(x))


def _lower_plan(threads, tiles):
    """`threads` with C halved until each NEO has a tile (C <= tiles), R and W to divisors of it."""
    r, c, w = threads
    while c > 1 and tiles < c:
        c //= 2
    return math.gcd(r, c), c, math.gcd(w, c)


def thread_plan_for(tensors, core_tiles, activations=None, clusters=None):
    """(R, C, W) for one call of (operands..., result) on `clusters` engaged clusters: L1_THREAD_PLAN where DRAM
    traffic does not bind it (dram_bound(): the operands in L1, the result in L1 or in a narrower format than theirs;
    or operands in DRAM shared by so few clusters that the NEO binds) and the busiest cluster has at least
    MIN_TILES_PER_NEO tiles for each NEO of it; else HEAVY_CHAIN_THREAD_PLAN (C at most core_tiles) where
    `activations` hold a heavy one (heavy_chain()); THREAD_PLAN otherwise."""
    if not dram_bound(tensors, clusters, activations) and core_tiles >= MIN_TILES_PER_NEO * L1_THREAD_PLAN[1]:
        return L1_THREAD_PLAN
    if heavy_chain(activations):
        return _lower_plan(HEAVY_CHAIN_THREAD_PLAN, core_tiles)
    return THREAD_PLAN


# Regime `interleaved_stream` (a tensor b, no vector-unit activation list): the handshake quantum / DEST group chosen
# per call by stream_sync_tiles() instead of SYNC_TILES. Each DEST section has a fixed cost on a NEO, so a group of
# several tiles pays it once per group, where the NEOs bind the call:
# - on the L1 plan (C > 1, nothing read from DRAM): the largest group of STREAM_GROUPS that leaves the NEO's share at
#   least two groups (one filling while the other is added); the vector-unit add of float32 only at 4.
# - on a DRAM-bound plan (C = 1) the DRAM reads bind, and a group's deeper ring (2 groups) is a cost, not a gain,
#   except where the operands' pages are so narrow that one NEO's time a tile exceeds the cluster's DRAM time
#   a tile: NARROW_DRAM_GROUPS (operand page bytes at most, group), MX types of 4 and 2 bits.
# The DEST width does not enter: the FPU add's DEST group is 4 tiles at the 32-bit DEST, 8 at the 16-bit one, and
# a group of 4 runs alike at both.
STREAM_GROUPS = (4, 2)
SFPU_STREAM_GROUPS = (4,)
NARROW_DRAM_GROUPS = ((288, 4), (544, 2))


def vector_unit_lists(activations):
    """Whether the activation lists of a call put vector-unit work in the add chain (one RELU on the sum is the
    packer's clamp, no such work): DEST groups are then left at SYNC_TILES."""
    on_sum, on_a, on_b = (activation_names(x) for x in (activations or ((), (), ())))
    return bool(on_a or on_b or on_sum not in ((), ("relu",)))


def stream_sync_tiles(a, threads, core_tiles, activations=None, out_dtype=None):
    """The handshake quantum of an `interleaved_stream` call (operands of a's dtype, plan `threads`, `core_tiles` on
    the busiest cluster): see STREAM_GROUPS. SYNC_TILES where an activation list puts vector-unit work in the chain."""
    if vector_unit_lists(activations):
        return SYNC_TILES
    C = threads[1]
    share = math.ceil(core_tiles / C)
    if C == 1:
        page = a.buffer_page_size()
        groups = [g for limit, g in NARROW_DRAM_GROUPS if page <= limit]
    else:
        groups = SFPU_STREAM_GROUPS if uses_sfpu_add(a.dtype) or wide_sum(a.dtype, out_dtype) else STREAM_GROUPS
    return next((g for g in groups if share >= 2 * g), SYNC_TILES)


# Regime `row_major_tilize`: the add chain's DEST group per call. A NEO tilizes a whole block of units
# before it adds it, so the add's groups are what overlaps its packing with the writer: the best group leaves about
# TILIZE_GROUPS_PER_BLOCK groups in a block. The FPU add takes the largest of TILIZE_STREAM_GROUPS that does, the
# vector-unit add (float32 operands, a float32 result from bfloat16 ones) 2 only; on a DRAM-bound plan (C = 1) none.
TILIZE_STREAM_GROUPS = (8, 4, 2)
TILIZE_SFPU_STREAM_GROUPS = (2,)
TILIZE_GROUPS_PER_BLOCK = 4


def tilize_sync_tiles(a, threads, block_tiles, activations=None, out_dtype=None):
    """The handshake quantum / DEST group of a `row_major_tilize` call (operands of a's dtype, plan `threads`, a
    NEO's block of `block_tiles` tiles): see TILIZE_STREAM_GROUPS."""
    if vector_unit_lists(activations) or threads[1] == 1:
        return SYNC_TILES
    sfpu = uses_sfpu_add(a.dtype) or wide_sum(a.dtype, out_dtype)
    groups = TILIZE_SFPU_STREAM_GROUPS if sfpu else TILIZE_STREAM_GROUPS
    return next((g for g in groups if block_tiles >= TILIZE_GROUPS_PER_BLOCK * g), SYNC_TILES)


def _round_up(x, m):
    return -(-x // m) * m


def entries_per_neo(ring_depth_per_neo=RING_DEPTH_PER_NEO, sync_tiles=SYNC_TILES):
    """Ring entries per NEO: at least two handshake quanta, so a PerBlockSize wait can always be met, and a
    whole number of them, so a group of sync_tiles entries never straddles the ring's wrap point (the
    helper indexes the tiles of a group linearly from the ring's front)."""
    return max(_round_up(ring_depth_per_neo, sync_tiles), 2 * sync_tiles)


def core_set_for(device, sub_core_grids=None, sub_device_id=None):
    """The clusters the program may run on.

    `sub_core_grids` if given; otherwise the device's compute grid (queried). For `sub_device_id`, the
    worker cores of the default sub-device manager's sub-device are the whole grid; Python has no query for
    the cores of a loaded sub-device manager, so a caller who loads one should pass `sub_core_grids`.
    """
    if sub_core_grids is not None:
        return sub_core_grids
    g = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])


def first_cores(core_set, n):
    """The first n clusters of core_set, row-major (a narrower core set for a call that engages fewer)."""
    start = ttnn.corerange_to_cores(core_set, None, True)[0]
    return ttnn.num_cores_to_corerangeset_in_subcoregrids(start, n, core_set, True)


def tile_pages(shape):
    """Tile pages of a TILE-layout tensor: every image (leading..., H, W) is tile-padded on its own."""
    shape = tuple(shape)
    h = shape[-2] if len(shape) >= 2 else 1
    w = shape[-1]
    return math.prod(shape[:-2]) * math.ceil(h / TILE_HW) * math.ceil(w / TILE_HW)


def split_tiles(core_set, num_tiles):
    """(engaged core set, {core: tiles}, {core: first page}) over the clusters that get work, row-major."""
    _, all_cores, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(
        core_set, num_tiles, row_wise=True
    )
    counts, starts, start = {}, {}, 0
    for group, per_core in ((group_1, per_core_1), (group_2, per_core_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            counts[core], starts[core] = per_core, start
            start += per_core
    assert start == num_tiles, f"add: split dealt {start} of {num_tiles} tiles"
    return all_cores, counts, starts


_BANK_CORES = {}


def l1_bank_cores(tensor):
    """[logical core of L1 bank k for k < NB] of the tensor's device, read once per device from the allocator's page
    placement of `tensor` (interleaved in L1, with at least NB pages: its page k < NB lives in bank k; ttnn's
    reports binding), or None where a cluster holds more than one L1 bank or the tensor has fewer pages."""
    device = tensor.device()
    key = device.id()
    if _BANK_CORES.get(key) is None:
        from ttnn._ttnn import reports

        info = reports.get_device_info(device)
        if info.num_banks_per_storage_core != 1:
            return None
        nb, address = info.l1_num_banks, tensor.buffer_address()
        cores = {
            p.page_index: (p.core_x, p.core_y)
            for p in reports.get_buffer_pages(device)
            if p.address == address and p.buffer_type == ttnn.BufferType.L1 and p.page_index < nb
        }
        if len(cores) < nb:
            return None
        _BANK_CORES[key] = [ttnn.CoreCoord(*cores[k]) for k in range(nb)]
    return _BANK_CORES[key]


def strided_pays(tensors, core_set, num_tiles, activations=None):
    """Whether an `interleaved_stream` / `number_operand` call off the bank-affine split takes the strided split
    (STRIDED_SPLIT): where DRAM traffic binds it on the clusters it engages (dram_bound(), the plan rule's own
    predicate). There the part's DRAM serves the clusters' requests in the order they arrive, and every cluster's
    j-th page is in the j-th round of them, so a cluster's first tiles land early and are added and written while the
    DRAM still serves the others; on a contiguous split two banks serve a cluster's pages at the same depth of their
    queues, so the last clusters' tiles all land at the end. Where the NEOs and DM threads bind (the L1 plan, few
    clusters), the contiguous split."""
    if not STRIDED_SPLIT:
        return False
    engaged, _, _ = split_tiles(core_set, num_tiles)
    return dram_bound(tensors, engaged.num_cores(), activations)


def strided_split(core_set, num_tiles):
    """(engaged core set, {core: tiles}, {core: first page}, page stride) of the strided split of `interleaved_stream`
    (STRIDED_SPLIT): the N clusters split_work_to_cores engages, the k-th of them (row-major) taking pages k, k + N,
    k + 2 N, ..., so the clusters' transfers at any moment fall on neighbouring pages instead of N ranges apart."""
    engaged, _, _ = split_tiles(core_set, num_tiles)
    cores = ttnn.corerange_to_cores(engaged, None, True)
    n = len(cores)
    counts = {core: (num_tiles - k + n - 1) // n for k, core in enumerate(cores)}
    starts = {core: k for k, core in enumerate(cores)}
    assert sum(counts.values()) == num_tiles
    return engaged, counts, starts, n


def bank_affine_split(tensors, core_set, num_tiles, min_tiles):
    """(engaged core set, {core: tiles}, {core: first page}, page stride) of the bank-affine split of
    `interleaved_stream`, or None where it does not apply (BANK_AFFINE_L1): every tensor interleaved in L1, one
    L1 bank per cluster, every bank's cluster in `core_set`, and at least `min_tiles` tiles on the busiest
    cluster. The cluster of bank k takes pages k + i * NB."""
    for t in tensors:
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.L1 or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return None
    from ttnn._ttnn import reports

    # the busiest cluster's load first, from the bank count: no page query for a call too small to pay
    if math.ceil(num_tiles / reports.get_device_info(tensors[0].device()).l1_num_banks) < min_tiles:
        return None
    cores = l1_bank_cores(tensors[0])
    if cores is None:
        return None
    nb = len(cores)
    allowed = {(c.x, c.y) for c in ttnn.corerange_to_cores(core_set, None, True)}
    if not {(c.x, c.y) for c in cores} <= allowed or len({(c.x, c.y) for c in cores}) != nb:
        return None
    counts, starts = {}, {}
    for k, core in enumerate(cores[: min(nb, num_tiles)]):
        counts[core], starts[core] = (num_tiles - k + nb - 1) // nb, k
    assert sum(counts.values()) == num_tiles
    # merged into rectangles (one range for the whole grid), as split_work_to_cores gives them
    engaged = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in counts]).merge(ttnn.CoreRangeSet([]))
    return engaged, counts, starts, nb


def block_tiles_for(core_tiles, compute_threads, sync_tiles=SYNC_TILES, max_block_tiles=MAX_BLOCK_TILES):
    """The block extent along `out_tiles`: the NEO's whole share, ceil(core_tiles / C), capped by
    max_block_tiles. A whole number of handshake groups, so only a NEO's last group can be short: a short
    group inside the share would shift every later group off the ring's group alignment (entries_per_neo)."""
    share = _round_up(max(1, math.ceil(core_tiles / compute_threads)), sync_tiles)
    if max_block_tiles is None:
        return share
    return min(share, max(sync_tiles, max_block_tiles // sync_tiles * sync_tiles))


# Operand dtypes whose add runs on the vector unit in the 32-bit DEST, both input rings unpacked straight to DEST
# (UnpackToDest keeps all 32 bits; the FPU source registers keep 19, and a float32 sum must be exact). Every other
# dtype keeps the FPU add with the default unpack (UnpackToDest of a bfloat16 page into a 32-bit DEST is not
# supported: ttsim aborts on it). Rings, split, dealing and blocks are the same in both: the compute kernel's
# ADD_SFPU switch changes the one add element.
SFPU_DTYPES = (ttnn.float32,)


def uses_sfpu_add(dtype):
    """Whether operands of `dtype` are added on the vector unit (ADD_SFPU)."""
    return dtype in SFPU_DTYPES


# A float32 result from narrower operands (bfloat16, an MX type) must be the exact float32 sum. The FPU add of two
# bfloat16 values into the 32-bit DEST is not exact: it aligns the smaller operand and drops its low bits. So the
# sum is formed in DEST on the vector unit, as the fused-activation path forms it: a's tile into D0 and b's into D1 by
# the default unpack (a bfloat16 value, or an MX one decoded to bfloat16, is exact in srcA and in the 32-bit DEST), then
# D0 += D1 (AddBinary, or the broadcast adds of its role), exact in float32, packed to the float32 ring. The compute
# kernel's ADD_WIDE_SUM switch; the rings, split, dealing and blocks are those of the call's regime. The DEST is 32-bit
# whatever the caller's fp32_dest_acc_en (dest_config_for()): a 16-bit DEST would round the sum to bfloat16.
def wide_sum(operand_dtype, out_dtype):
    """Whether a call adds in DEST on the vector unit because its result is wider than its operands (ADD_WIDE_SUM)."""
    return out_dtype == ttnn.float32 and not uses_sfpu_add(operand_dtype)


def compute_hw_config(compute_config, unpack_to_dest=(), full_dest=False):
    """The compute kernel's hardware config from the resolved ComputeConfigDescriptor. fpu_math_fidelity is
    always set explicitly (ttsim aborts when it is left unset). `unpack_to_dest`: the rings
    the compute kernel unpacks straight to DEST (float32 operands). `full_dest`: DEST single-buffered (full
    sync), so one DEST group holds twice the tiles and the packer drains it before the next group's math
    (IN_PLACE_FULL_DEST)."""
    kwargs = {}
    if full_dest:
        kwargs["double_buffer_dest"] = False
    if unpack_to_dest:
        kwargs["unpack_modes"] = {ring: E.UnpackMode.UnpackToDest for ring in unpack_to_dest}
    return E.ComputeHardwareConfig(
        fpu_math_fidelity=compute_config.math_fidelity,
        sfpu_precision_mode=E.Precision.Approximate if compute_config.math_approx_mode else E.Precision.Precise,
        enable_32_bit_dest=bool(compute_config.fp32_dest_acc_en),
        **kwargs,
    )


# Fused activations: the three activation lists (on the sum, on the
# caller's a, on the caller's b), each a tuple of names in order, reach the compute kernel as three defines of
# activation ids (ADD_ACTS_SUM / ADD_ACTS_A / ADD_ACTS_B, "4,6" for tanh then square; add_activations.hpp). One RELU on
# the sum is the packer's clamp (PackRelu::Zero, no extra pass); any other list on the sum is one vector-unit chain
# element per activation between the add and the pack. A list on an operand moves the add into DEST on the vector
# unit, the activations on that operand's DEST slot before the add (RELUs alone: the fused add_relu::ReluAdd). Over
# every regime of placement and broadcast; only the compute kernel's elements change. A list on a number b is applied
# to the number on the host (activate_number()).
NARROW_GELU = "gelu16"
ACTIVATION_IDS = {"relu": 1, "silu": 2, "gelu": 3, "tanh": 4, "sigmoid": 5, "square": 6, NARROW_GELU: 7}
NO_ACTIVATIONS = ((), (), ())
# A GELU that ends the sum's list of a result narrower than float32 (bfloat16, an MX type) runs the library's 16-bit
# GELU (id "gelu16": gelu_tile<approx, false>, the piecewise CDF polynomial within 1 bfloat16 ulp of GELU, rounded to
# bfloat16 in DEST) instead of the 32-bit one (gelu_tile<approx, true>: an odd/even degree-16 rational erf and a
# Newton reciprocal per element, within 1 float32 ulp), which the pack would round to the same 16 bits. True: so;
# False: the 32-bit GELU everywhere.
NARROW_LAST_GELU = True


def activation_names(entry):
    """One activation list as a tuple of names: a bool stands for one RELU (True) or none (False)."""
    if isinstance(entry, bool):
        return ("relu",) if entry else ()
    return tuple(entry or ())


def activation_defines(activations, out=None, swapped=False):
    """The compute kernel's defines of `activations` = (on the sum, on the caller's a, on the caller's b), each a
    list of names (or a bool: one RELU), for the result tensor `out`. `swapped`: the broadcast regime bound the
    caller's b to tensor parameter "a" (and a to "b"); the lists follow their operands. A GELU that ends the sum's
    list of a result narrower than float32 is the 16-bit GELU (NARROW_LAST_GELU; `out=None`: never)."""
    on_sum, on_a, on_b = (activation_names(x) for x in activations)
    if swapped:
        on_a, on_b = on_b, on_a
    if NARROW_LAST_GELU and out is not None and on_sum[-1:] == ("gelu",) and out.dtype != ttnn.float32:
        on_sum = (*on_sum[:-1], NARROW_GELU)
    names = (("ADD_ACTS_SUM", on_sum), ("ADD_ACTS_A", on_a), ("ADD_ACTS_B", on_b))
    return {name: ",".join(str(ACTIVATION_IDS[n]) for n in acts) for name, acts in names if acts}


def relu_number(number):
    """RELU of a number operand, applied once on the host (NaN stays NaN; the sign of a zero is free)."""
    return 0.0 if number < 0 else number


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)  # x < 0 or NaN: no overflow
    return e / (1.0 + e)


# The six activations on one float64 value (regime number_operand): a number operand's list is applied
# once, on the host, to the number itself, the way a broadcast operand's list is applied once per
# resident slice.
NUMBER_ACTIVATIONS = {
    "relu": relu_number,
    "silu": lambda x: x * _sigmoid(x),
    "gelu": lambda x: 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))),
    "tanh": math.tanh,
    "sigmoid": _sigmoid,
    "square": lambda x: x * x,
}


def activate_number(number, names, dtype):
    """A number operand b with its activation list `names` applied in order: the number as the op
    computes with it (its float32 value; beside a non-float32 tensor the bfloat16 nearest to that), then each
    activation in float64. number_tile_word() rounds the result to the operands' format like any number."""
    import torch

    value = torch.tensor([float(number)], dtype=torch.float64).to(torch.float32)
    if dtype != ttnn.float32:
        value = value.to(torch.bfloat16)
    x = float(value.item())
    for name in names:
        x = NUMBER_ACTIVATIONS[name](x)
    return x


def dest_config_for(a, compute_config, out=None):
    """The compute config the program runs with: the caller's, but with a 32-bit DEST for MX operands.
    The unpacker decodes an MX page to bfloat16 values, and the sum of two of them, or of one and a bfloat16 number,
    can have more significant bits than a 16-bit DEST holds: a value of a one-element block keeps all its
    bits while its partner sits at its own block's scale. A 16-bit DEST rounds such a sum to bfloat16 before the
    packer rounds it to the MX format, and that double rounding moves a visible share of the elements off the sum
    rounded once. The 32-bit DEST holds the sum, so the packer rounds it once. Every other dtype keeps the
    caller's DEST. A float32 result from
    narrower operands (`out`, wide_sum()) also keeps a 32-bit DEST: its sum is exact only there."""
    wide = out is not None and wide_sum(a.dtype, out.dtype)
    if compute_config.fp32_dest_acc_en or (a.dtype not in ttnn.MX_DTYPES and not wide):
        return compute_config
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=compute_config.math_fidelity,
        fp32_dest_acc_en=True,
        math_approx_mode=compute_config.math_approx_mode,
    )


def create_program_artifacts(
    a,
    b,
    out,
    compute_config,
    *,
    core_set,
    activations=NO_ACTIVATIONS,
    regime=None,
    threads=None,
    ring_depth_per_neo=RING_DEPTH_PER_NEO,
    sync_tiles=None,
    max_block_tiles=MAX_BLOCK_TILES,
    chunk_tiles=None,
    b_resident_slices=B_RESIDENT_SLICES,
    split_readers=None,
    bank_affine=BANK_AFFINE_L1,
    b_mcast=B_MCAST,
    shard_lead=None,
    batch_stream=None,
    resident_images=RESIDENT_IMAGES,
    b_act_once=B_ACT_ONCE,
    credit_threads=None,
    full_dest=None,
    valid_faces=None,
    strided=None,
    tilize_block_units=TILIZE_BLOCK_UNITS,
    tilize_rows_per_neo=TILIZE_ROWS_PER_NEO,
    tilize_rows_threads=TILIZE_ROWS_THREADS,
    tilize_out_rows_per_neo=TILIZE_OUT_ROWS_PER_NEO,
    tilize_push_tiles=TILIZE_PUSH_TILES,
    tilize_bank_runs=TILIZE_BANK_RUNS,
    vr_inflight=VR_INFLIGHT,
    vr_fast=VR_FAST,
    vr_bank_runs=VR_BANK_RUNS,
    write_inflight=None,
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of one add call.

    `regime=None`: select_regime() of the operands' broadcast. The keyword knobs default to the host constants
    above (`threads=None`: thread_plan_for(); `chunk_tiles=None`: row_chunk_for(); `sync_tiles=None`:
    SYNC_TILES, on interleaved_stream stream_sync_tiles(), on the in-place path in_place_sync_tiles(), on
    row_major_tilize tilize_sync_tiles(); `strided=None`:
    STRIDED_SPLIT); tests and measurements
    turn them here. max_block_tiles and bank_affine are `interleaved_stream`'s, chunk_tiles and b_resident_slices
    are `broadcast_resident_operand`'s, and so are resident_images (RESIDENT_IMAGES) and b_act_once (B_ACT_ONCE).
    On `row_major_tilize` chunk_tiles is the unit's width (TILIZE_CHUNK_TILES), with tilize_block_units,
    tilize_rows_per_neo, tilize_rows_threads, tilize_out_rows_per_neo, tilize_push_tiles and tilize_bank_runs
    (TILIZE_BLOCK_UNITS, TILIZE_ROWS_PER_NEO, TILIZE_ROWS_THREADS, TILIZE_OUT_ROWS_PER_NEO, TILIZE_PUSH_TILES,
    TILIZE_BANK_RUNS). On `valid_rows` ring_depth_per_neo defaults to VR_DEPTH_PER_NEO, with vr_inflight, vr_fast and
    vr_bank_runs (VR_INFLIGHT, VR_FAST, VR_BANK_RUNS). write_inflight (None: writer_inflight()) is the writer's on
    `interleaved_stream`, `number_operand` and `broadcast_resident_operand`.
    """
    compute_config = dest_config_for(a, compute_config, out)
    b_acts = activation_names(activations[2])
    if is_number(b) and b_acts:  # a number b's list: applied once, to the number
        b, activations = activate_number(b, b_acts, a.dtype), (activations[0], activations[1], ())
    if sync_tiles is not None and sync_tiles < 1:
        raise ValueError(f"add: sync_tiles must be >= 1, got {sync_tiles}")
    if regime is None:
        regime = select_regime(
            broadcast_of(a.shape, _shape_of(b)), (a, b, out), core_set, shard_lead, batch_stream, activations
        )
    if regime == "sharded_in_place":
        return _sharded_artifacts(
            a,
            b,
            out,
            compute_config,
            core_set=core_set,
            shard_lead=shard_lead,
            activations=activations,
            threads=threads,
            ring_depth_per_neo=ring_depth_per_neo,
            sync_tiles=sync_tiles,
            batch_stream=batch_stream,
            credit_threads=credit_threads,
            full_dest=full_dest,
            valid_faces=valid_faces,
        )
    if regime == "valid_rows":
        return _valid_rows_artifacts(
            a,
            b,
            out,
            compute_config,
            core_set=core_set,
            activations=activations,
            threads=threads,
            ring_depth_per_neo=VR_DEPTH_PER_NEO if ring_depth_per_neo == RING_DEPTH_PER_NEO else ring_depth_per_neo,
            sync_tiles=sync_tiles,
            inflight=vr_inflight,
            fast=vr_fast,
            bank_runs=vr_bank_runs,
        )
    if regime == "row_major_tilize":
        return _tilize_artifacts(
            a,
            b,
            out,
            compute_config,
            core_set=core_set,
            activations=activations,
            threads=threads,
            ring_depth_per_neo=ring_depth_per_neo,
            sync_tiles=sync_tiles,
            chunk_tiles=TILIZE_CHUNK_TILES if chunk_tiles is None else chunk_tiles,
            block_units=tilize_block_units,
            rows_per_neo=tilize_rows_per_neo,
            rows_threads=tilize_rows_threads,
            out_rows_per_neo=tilize_out_rows_per_neo,
            push_tiles=tilize_push_tiles,
            bank_runs=tilize_bank_runs,
        )
    if regime == "broadcast_resident_operand":
        return _broadcast_artifacts(
            a,
            b,
            out,
            compute_config,
            core_set=core_set,
            activations=activations,
            threads=threads,
            ring_depth_per_neo=ring_depth_per_neo,
            sync_tiles=SYNC_TILES if sync_tiles is None else sync_tiles,
            chunk_tiles=chunk_tiles,
            b_resident_slices=b_resident_slices,
            split_readers=split_readers,
            b_mcast=b_mcast,
            resident_images=resident_images,
            b_act_once=b_act_once,
            write_inflight=write_inflight,
        )
    assert regime in ("interleaved_stream", "number_operand"), regime
    number = is_number(b)
    assert number == (regime == "number_operand"), f"add: regime {regime} with b={b!r}"
    tensors = (a, out) if number else (a, b, out)

    num_tiles = out.buffer_num_pages()
    assert num_tiles == tile_pages(
        out.shape
    ), f"add: output has {num_tiles} pages, the tile grid of {list(out.shape)} has {tile_pages(out.shape)}"
    for t in tensors:
        assert t.buffer_num_pages() == num_tiles, "add: interleaved_stream needs one page grid for a, b and out"

    # bank-affine where the L1 plan's load is reached (BANK_AFFINE_L1), else contiguous ranges
    affine = (
        bank_affine_split(tensors, core_set, num_tiles, MIN_TILES_PER_NEO * L1_THREAD_PLAN[1]) if bank_affine else None
    )
    if affine is not None:
        engaged, counts, starts, page_stride = affine
    elif strided if strided is not None else strided_pays(tensors, core_set, num_tiles, activations):
        engaged, counts, starts, page_stride = strided_split(core_set, num_tiles)
    else:
        (engaged, counts, starts), page_stride = split_tiles(core_set, num_tiles), 1
    if threads is None:
        threads = thread_plan_for(tensors, max(counts.values()), activations, clusters=len(counts))
        if number and min(counts.values()) < threads[1]:  # every NEO consumes its one number tile
            threads = THREAD_PLAN
    if sync_tiles is None:
        sync_tiles = (
            SYNC_TILES if number else stream_sync_tiles(a, threads, max(counts.values()), activations, out.dtype)
        )
    kernel_threads = None
    if number:
        # reader_b fills the number tiles itself, one thread; reader_a streams a with R
        assert min(counts.values()) >= threads[1], f"add: a number b needs a tile on every NEO, plan {threads}"
        split_readers, kernel_threads, max_block_tiles = True, {"reader_b": 1}, None
        r, c, w = threads
        if not (c in (1, 2, 4) and c % r == 0 and c % w == 0 and r + 1 + w <= FREE_DM_HARTS):
            raise ValueError(f"add: thread plan {threads} with a number b")
    else:
        split_readers = split_readers_for(threads, split_readers)
        validate_thread_plan(threads, split_readers)
    R, C, W = threads
    write_inflight = writer_inflight(threads, sync_tiles, write_inflight)

    ring_entries = entries_per_neo(ring_depth_per_neo, sync_tiles) * C
    edge = number_edge(out) if number else None
    b_ring = (
        ("cb_b_tiles", kernel_tile_format(a), number_entries_per_neo(edge) * C)
        if number
        else ("cb_b_tiles", b, ring_entries)
    )
    blocks = {core: block_tiles_for(n, C, sync_tiles, max_block_tiles) for core, n in counts.items()}
    dm_args = {"num_tiles": counts, "start_id": starts}
    common = {"b_bits": number_tile_word(b, a.dtype)} if number else {}
    compute_args = {"num_tiles": counts, "block_tiles": blocks}
    defines = {"ADD_B_NUMBER": "1"} if number else None
    if edge:
        # the stream split's tile order: cluster-local tile i is page start_id + i * page_stride
        common.update(number_edge_args(out, a, edge), pg_span=0xFFFFFFFF, pg_span_step=0, pg_col_step=int(page_stride))
        compute_args["pg_base"] = starts
        defines["ADD_NUMBER_EDGE"] = "1"
    lean = stream_lean_bindings(threads, split_readers, number, write_inflight)
    compute_defines = activation_defines(activations, out)
    if lean:
        compute_defines = {**(compute_defines or {}), "ADD_REV_A": "1", "ADD_REV_B": "1"}
    spec = _program_spec(
        rings=[("cb_a_tiles", a, ring_entries), b_ring, ("cb_out_tiles", out, ring_entries)],
        tensors=(a, None if number else b, out),
        threads=threads,
        compute_config=compute_config,
        compute_ct={"sync_tiles": int(sync_tiles)},
        dm_rt_names=["num_tiles", "start_id"],
        compute_rt_names=list(compute_args),
        common_rt_names=list(common),
        defines=defines,
        compute_defines=compute_defines,
        engaged=engaged,
        split_readers=split_readers,
        reversed_rings=("cb_a_tiles", "cb_b_tiles") if lean else (),
        kernel_defines=(
            {"reader_a": {"ADD_REV_RING": "1"}, "reader_b": {"ADD_REV_RING": "1"}, "writer": {"ADD_LEAN_OUT": "1"}}
            if lean
            else None
        ),
        # the writer drains groups of the NEOs' handshake quantum with write_inflight > 0, single entries under
        # implicit sync (its writes step to the next NEO at every entry)
        # the readers fill both operand rings with explicit sync (stream_read_args())
        dm_ct={
            "page_stride": int(page_stride),
            "write_inflight": int(write_inflight),
            "write_group": int(sync_tiles) if write_inflight else 1,
            **stream_read_args(threads, sync_tiles, ring_entries, split_readers, number),
            **derive_args(counts, starts, page_stride),
        },
        filled=("cb_a_tiles", "cb_b_tiles") + (("cb_out_tiles",) if write_inflight else ()),
        kernel_threads=kernel_threads,
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            *(
                E.KernelRunArgs(kernel=k, runtime_arg_values=dm_args, common_runtime_arg_values=common)
                for k in reader_kernels(split_readers)
            ),
            E.KernelRunArgs(kernel="compute", runtime_arg_values=compute_args, common_runtime_arg_values=common),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=dm_args, common_runtime_arg_values=common),
        ]
    )
    return spec, run_args, _tensor_indices(b)


def _valid_rows_artifacts(
    a,
    b,
    out,
    compute_config,
    *,
    core_set,
    activations,
    threads,
    ring_depth_per_neo,
    sync_tiles,
    inflight,
    fast,
    bank_runs,
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of regime valid_rows (see VALID_ROWS)."""
    h = valid_rows_h(a, b, out)
    assert h is not None, "add: valid_rows needs a, b and the result interleaved, tile layout, one shape, H <= 16"
    P, pb, face = vr_geometry(out, h)
    N = out.buffer_num_pages()
    # bank runs: B = the banks of the result's buffer; a tensor of another bank count (or a padded page) has no
    # contiguous run of B-strided pages and is addressed page by page (vr_runs_<x> = 0), the same map
    B = interleaved_banks(out) if bank_runs else 1
    J = math.ceil(math.ceil(N / B) / P)
    NP = B * J
    engaged, counts, starts = split_tiles(core_set, NP)
    if threads is None:
        C = VR_THREAD_PLAN[1]
        while C > 1 and max(counts.values()) < C:
            C //= 2
        threads = (C, C, C)
    R, C, W = threads
    assert R == C == W and 3 * C <= FREE_DM_HARTS, f"add: valid_rows needs one DM hart per NEO, plan {threads}"
    if sync_tiles is None:
        sync_tiles = stream_sync_tiles(a, threads, max(counts.values()), activations, out.dtype)
    Q = max(1, min(inflight, 8))  # user trids 0 .. 7
    E_neo = entries_per_neo(max(ring_depth_per_neo, Q + sync_tiles), sync_tiles)
    blocks = {core: block_tiles_for(n, C, sync_tiles) for core, n in counts.items()}

    def runs(t):
        return int(B > 1 and interleaved_banks(t) == B and t.buffer_aligned_page_size() == t.buffer_page_size())

    dm_ct = {"vr_P": P, "vr_pb": pb, "vr_face": face, "vr_depth": E_neo, "vr_inflight": Q, "vr_fast": int(bool(fast))}
    for x, t in (("a", a), ("b", b), ("out", out)):
        dm_ct[f"vr_runs_{x}"] = runs(t)
        dm_ct[f"vr_page_step_{x}"] = int(t.buffer_aligned_page_size())
    common = {"vr_tiles": N, "vr_B": B, "vr_J": J}
    dm_args = {"start_pt": starts, "num_pt": counts}
    compute_args = {"num_tiles": counts, "block_tiles": blocks}
    ring_entries = E_neo * C
    spec = _program_spec(
        rings=[("cb_a_tiles", a, ring_entries), ("cb_b_tiles", b, ring_entries), ("cb_out_tiles", out, ring_entries)],
        tensors=(a, b, out),
        threads=threads,
        compute_config=compute_config,
        compute_ct={"sync_tiles": int(sync_tiles)},
        dm_rt_names=list(dm_args),
        compute_rt_names=list(compute_args),
        common_rt_names=list(common),
        defines={"ADD_VALID_ROWS": "1"},
        compute_defines=activation_defines(activations, out),
        engaged=engaged,
        split_readers=True,
        dm_ct=dm_ct,
        filled=("cb_a_tiles", "cb_b_tiles", "cb_out_tiles"),
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            *(
                E.KernelRunArgs(kernel=k, runtime_arg_values=dm_args, common_runtime_arg_values=common)
                for k in ("reader_a", "reader_b")
            ),
            E.KernelRunArgs(kernel="compute", runtime_arg_values=compute_args, common_runtime_arg_values=common),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=dm_args, common_runtime_arg_values=common),
        ]
    )
    return spec, run_args, _tensor_indices(b)


# --- Regime `row_major_tilize` (a row-major operand beside a tile one) -----------------------------------------------
#
# The row-major operand X ("a" or "b") is tilized in the kernel: no second dispatch. The result is in tile layout,
# so the output tile grid is the index space, as on interleaved_stream, but the unit dealt to NEOs is a
# chunk of one tile-row, cw tiles wide (cw divides Wt; tilize_chunk()), because a NEO tilizes 32 whole rows at once:
#
#     unit u = (tile-row g, chunk c), u = g * nch + c, nch = Wt / cw; tile-row g = image g // Ht, row g % Ht
#
# Units go to NEOs in rounds of C (unit q*C + t to NEO t), whole rounds to clusters (split_work_to_cores over the
# rounds: the full grid). The last round of the call is padded: a NEO left without a unit takes the call's last unit
# again, and the writer stores it again (the same values; the plan is lowered where the result is an operand's
# tensor, so that a padded unit never re-reads a page already written).
#
#     kernel reader_X (ADD_ROWS_READER, explicit sync): one entry of cb_X_rows per unit, 32 rows x cw*32 elements in
#                     row-major order, gathered from the operand's pages (a whole row, or a shard's piece of one, at
#                     any byte offset: the NoC of this part needs no alignment), zeroed first where the unit has
#                     padding (the last rows of an image, the last columns of a row).
#     compute         per unit: compute_kernel_lib::tilize of the entry into cb_X_tiles (the compute kernel produces
#                     and consumes it), then the add chain of interleaved_stream over the unit's cw tiles, unchanged.
#     reader of the tile operand, writer: the unit's cw tiles, tile j of the round's NEO t as ring entry j*C + t of
#                     the round (STRIDED: NEO t's slice holds its unit's tiles in order), implicit sync.
#
# Every placement of either operand and of the result goes through the accessors (a row-major shard does not hold whole
# tiles); the full-grid split of the rounds is the work split.
#
# Two row-major operands, or a row-major a beside a number b, give a
# row-major result. Each row-major operand's reader gathers the unit's rows through its accessor; a broadcast over the
# rows (an operand one row high) or over leading dims is the gather's address (every row of the unit reads the same
# row; the operand's image through add_broadcast::ImageWalk). Two modes:
#
#     direct          (no column operand) the gathered rows go straight into tile-sized entries of cb_X_tiles, 1024
#                     consecutive elements of the unit's 32 x cw*32 block each (a pseudo-tile): the add is elementwise
#                     and a tile's unpack and pack keep every element's place, so the compute kernel is the stream /
#                     number path as it is (no tilize, no untilize; a float32 sum is packed once and never read back)
#                     and the writer scatters cb_out_tiles' pseudo-tiles back as rows. A NEO's entries of a STRIDED ring
#                     are C slots apart: the DM kernels place piece k of a unit at slot k of their reservation.
#     tilize          (a column operand: W == 1 beside a wider result, over_w / over_hw) its element 0 of each row
#                     into a one-tile entry, the other operand's rows into one cb_X_rows entry per unit; the NEO
#                     tilizes both, adds the column tile with a column broadcast on the vector unit, packs the sum
#                     into cb_out_tiles (its own ring) and untilizes each unit into one cb_out_rows entry, which the
#                     writer scatters.
#
# a, b and the result row-major and sharded alike in whole-tile shards (row_major_shard_group) are served in place
# instead: regime sharded_in_place with every ring borrowed from its shard as pseudo-tiles.


def rows_operand(a, b):
    """The operand ("a" or "b") in row-major layout beside one in tile layout, or None."""
    if is_number(b) or a.layout == b.layout:
        return None
    return "a" if a.layout == ttnn.ROW_MAJOR_LAYOUT else "b"


def row_major_operands(a, b):
    """The tensor operands in row-major layout, ("a",), ("b",) or ("a", "b") (a number b is none), or ()."""
    return tuple(n for n, t in (("a", a), ("b", b)) if not is_number(t) and t.layout == ttnn.ROW_MAJOR_LAYOUT)


class _Entries:
    """A ring entry of `size` bytes holding values of `dtype` (cb_X_rows: 32 rows of one unit)."""

    def __init__(self, dtype, size):
        self.dtype, self.size = dtype, size

    def buffer_page_size(self):
        return self.size


def tilize_chunk(wt, fits, chunk_tiles=None):
    """cw, the width of a unit in tiles: `chunk_tiles` if given (it must divide wt), else the widest divisor of the
    row's wt tiles for which `fits(cw)` (the call's rings fit RING_BYTES_CAP each and the cluster's L1 budget together;
    the whole row so far where it fits). A divisor, so every unit has one width and the tilize is initialized for one
    row length."""
    if chunk_tiles is not None:
        if wt % chunk_tiles:
            raise ValueError(f"add: tilize chunk of {chunk_tiles} tiles does not divide a row of {wt} tiles")
        return chunk_tiles
    return max(d for d in range(1, wt + 1) if wt % d == 0 and (d == 1 or fits(d)))


def _row_geometry(t, out_shape):
    """(rows per image, elements per row, elements per page) of row-major tensor `t` read against a result of
    `out_shape` (its own H and W: 1 where it broadcasts them)."""
    n = len(out_shape)
    x = _padded(t.shape, n)
    elem = ttnn.tile_size(t.dtype) // (TILE_HW * TILE_HW)
    return (x[-2] if n >= 2 else 1), x[-1], t.buffer_page_size() // elem


def tilize_push_for(push_tiles, cw, banks, tensors):
    """Direct mode's handshake quantum (TILIZE_PUSH_TILES): the largest power-of-two divisor of cw not above push_tiles
    (the kernels shift, they do not divide), where the
    units are bank runs or a tensor is in DRAM; cw (the whole unit at once) elsewhere or for push_tiles None."""
    in_dram = any(t.memory_config().buffer_type == ttnn.BufferType.DRAM for t in tensors)
    if push_tiles is None or not (banks or in_dram):
        return cw
    return max(d for d in (1 << i for i in range(cw.bit_length())) if cw % d == 0 and d <= max(1, push_tiles))


def interleaved_banks(t):
    """The banks of an interleaved tensor's buffer: L1's, or DRAM's (one per DRAM core of the device)."""
    if t.memory_config().buffer_type == ttnn.BufferType.L1:
        from ttnn._ttnn import reports

        return reports.get_device_info(t.device()).l1_num_banks
    g = t.device().dram_grid_size()
    return g.x * g.y


def bank_run_banks(tensors, shape):
    """The bank count of the bank-run units (TILIZE_BANK_RUNS) for row-major `tensors` (the operands and the result,
    of the result's `shape`), or None where they do not apply: a tensor of another shape (a broadcast) or not row-major,
    not interleaved, in another buffer than the others, or with row pages the bank pads (page bytes not the aligned
    page bytes: its pages would not lie back to back)."""
    kinds = set()
    for t in tensors:
        mc = t.memory_config()
        if (
            t.layout != ttnn.ROW_MAJOR_LAYOUT
            or tuple(t.shape) != tuple(shape)
            or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or t.buffer_page_size() != t.buffer_aligned_page_size()
            or t.buffer_page_size() // (ttnn.tile_size(t.dtype) // (TILE_HW * TILE_HW)) != shape[-1]
        ):
            return None
        kinds.add(mc.buffer_type)
    return interleaved_banks(tensors[0]) if len(kinds) == 1 else None


def _tilize_artifacts(
    a,
    b,
    out,
    compute_config,
    *,
    core_set,
    activations,
    threads,
    ring_depth_per_neo,
    sync_tiles,
    chunk_tiles,
    block_units,
    rows_per_neo,
    rows_threads=None,
    out_rows_per_neo=TILIZE_OUT_ROWS_PER_NEO,
    push_tiles=TILIZE_PUSH_TILES,
    bank_runs=TILIZE_BANK_RUNS,
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of regime `row_major_tilize` (see above)."""
    rm = row_major_operands(a, b)
    assert rm, "add: row_major_tilize needs a row-major operand"
    number = is_number(b)
    untilize = out.layout == ttnn.ROW_MAJOR_LAYOUT  # a row-major result
    # the tile operand beside a row-major one
    tile_op = None if number or len(rm) == 2 else ("a" if rm == ("b",) else "b")
    tensors = {"a": a, "b": None if number else b}
    shape = tuple(out.shape)
    b_shape = () if number else tuple(b.shape)
    if tile_op is not None:
        assert tuple(a.shape) == tuple(b.shape) == shape, "add: a row-major operand beside a tile one: one shape"
    n_img, ht, wt, extents, a_s, b_s = broadcast_geometry(shape, tuple(a.shape), b_shape)
    image_dims, walk = image_walk_args(extents, {"a": a_s, "b": b_s})
    n_rows = n_img * ht
    H, W = (shape[-2] if len(shape) >= 2 else 1), shape[-1]
    geometry = {x: _row_geometry(tensors[x], shape) for x in rm}
    col = {x for x in rm if geometry[x][1] == 1 and W > 1}  # a column operand: one tile per unit
    # direct mode: a row-major result without a column operand is added as pseudo-tiles, no tilize or untilize
    direct = untilize and not col
    # bank runs: a unit is 32 consecutive pages (rows) of one bank (bank_run_banks), cw = wt pseudo-tiles
    banks = bank_run_banks([t for t in (a, b, out) if not is_number(t)], shape) if direct and bank_runs else None
    pages = math.prod(shape) // W if banks else 0
    jmax = math.ceil(math.ceil(pages / banks) / TILE_HW) if banks else 0
    dtype = a.dtype
    tile_bytes = ttnn.tile_size(dtype)
    elem = tile_bytes // (TILE_HW * TILE_HW)
    # the sum's tiles: float32 where the operands are (their add is in float32; a narrower result is rounded once, by
    # the untilize's pack), else the result's format
    out_tiles = _KernelTiles(ttnn.float32 if uses_sfpu_add(dtype) else out.dtype) if untilize else out
    out_tile_bytes = ttnn.tile_size(out.dtype)
    operands = (a, out) if number else (a, b, out)
    auto_plan = threads is None
    if auto_plan:
        # the plan of interleaved_stream for the tiles a cluster would hold (lowered below by the units)
        whole = math.ceil(n_rows * wt / max(1, core_set.num_cores()))
        threads = thread_plan_for(operands, whole, activations, clusters=min(core_set.num_cores(), max(1, n_rows * wt)))
        if not heavy_chain(activations):
            threads = _lower_plan(threads, TILIZE_MAX_COMPUTE_THREADS)
    R, C, W_ = threads

    def unit_count(cw):
        return banks * jmax if banks else n_rows * (wt // cw)

    def plan_rounds(cw, C):
        units = unit_count(cw)
        rounds = math.ceil(units / C)
        split = bank_affine_rounds(rounds, C) if banks else None
        return units, rounds, split or split_tiles(core_set, rounds)

    def bank_affine_rounds(rounds, C):
        """In L1, each bank's units to the cluster of that bank (its reads and writes local), where a bank's units
        are whole rounds and every bank's cluster is in the core set; else None."""
        if a.memory_config().buffer_type != ttnn.BufferType.L1 or jmax % C:
            return None
        cores = l1_bank_cores(a)
        if cores is None or len(cores) != banks:
            return None
        allowed = {(c.x, c.y) for c in ttnn.corerange_to_cores(core_set, None, True)}
        if not {(c.x, c.y) for c in cores} <= allowed or len({(c.x, c.y) for c in cores}) != banks:
            return None
        counts = {core: jmax // C for core in cores}
        starts = {core: k * (jmax // C) for k, core in enumerate(cores)}
        engaged = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]).merge(ttnn.CoreRangeSet([]))
        return engaged, counts, starts

    def rings_for(cw, C, block_units, sync):
        """The call's rings: (name, entry format, entries) for units cw tiles wide."""
        ring_entries = entries_per_neo(ring_depth_per_neo, sync) * C
        if direct:
            # pseudo-tile rings filled and drained a unit (cw entries) at a time by the DM kernels and a group (sync)
            # at a time by the NEO: a whole number of both per NEO, at least rows_per_neo units and two groups
            step = math.lcm(cw, sync)
            per_neo = _round_up(max(max(1, rows_per_neo) * cw, 2 * sync, cw + sync), step)
            out_per_neo = _round_up(max(max(1, out_rows_per_neo) * cw, 2 * sync, cw + sync), step)
            rings = [(f"cb_{x}_tiles", _KernelTiles(dtype), per_neo * C) for x in rm]
            if number:
                rings.append(("cb_b_tiles", _KernelTiles(kernel_tile_format(a).dtype), NUMBER_ENTRIES_PER_NEO * C))
            rings.append(("cb_out_tiles", _KernelTiles(out.dtype), out_per_neo * C))
            return rings
        rings = []
        for x in rm:
            wx = 1 if x in col else cw
            rings.append((f"cb_{x}_rows", _Entries(dtype, wx * tile_bytes), max(1, rows_per_neo) * C))
            per_neo = block_units if x in col else max(entries_per_neo(ring_depth_per_neo, sync), block_units * cw)
            rings.append((f"cb_{x}_tiles", _KernelTiles(dtype), per_neo * C))
        if tile_op is not None:
            rings.append((f"cb_{tile_op}_tiles", kernel_tile_format(tensors[tile_op]), ring_entries))
        if number:
            # a tile of the operands' format (kernel_tile_format: bfloat16 beside MX), not a's row-major page
            rings.append(("cb_b_tiles", _KernelTiles(kernel_tile_format(a).dtype), NUMBER_ENTRIES_PER_NEO * C))
        if untilize:
            per_neo = max(entries_per_neo(ring_depth_per_neo, sync), block_units * cw)
            rings.append(("cb_out_tiles", out_tiles, per_neo * C))
            rings.append(("cb_out_rows", _Entries(out.dtype, cw * out_tile_bytes), max(1, out_rows_per_neo) * C))
        else:
            rings.append(("cb_out_tiles", out, ring_entries))
        return rings

    l1_budget = ttnn.get_max_worker_l1_unreserved_size() - TILIZE_L1_RESERVE_BYTES

    def fits(cw):
        rings = rings_for(cw, C, 1, SYNC_TILES)
        sizes = [n * e.buffer_page_size() for _, e, n in rings]
        return max(sizes) <= RING_BYTES_CAP and sum(sizes) <= l1_budget

    cw = tilize_chunk(wt, fits, chunk_tiles)
    if banks and cw != wt:
        banks = None  # a bank-run unit is 32 whole rows: only where a whole row's unit fits
    units = unit_count(cw)
    if auto_plan:
        # fill the grid first: the smallest C (of the plan's and its halves) that gives a NEO no more units than the
        # plan's C does, so a NEO only pads where the grid is full
        cores = core_set.num_cores()
        per_neo = lambda c: math.ceil(math.ceil(units / c) / cores)  # noqa: E731
        C = min((c for c in (C, C // 2, C // 4) if c >= 1 and C % c == 0), key=lambda c: (per_neo(c), c))
    if out.buffer_address() in [t.buffer_address() for t in tensors.values() if t is not None]:
        # the result is an operand's tensor (output_tensor="a"): no padded unit, which would re-read a written page
        while C > 1 and units % C:
            C //= 2
    R, W_ = math.gcd(R, C), math.gcd(W_, C)
    threads = (R, C, W_)
    Rx = R if rows_threads is None else rows_threads  # each row-major operand's reader
    readers = {x: (Rx if x in rm else (1 if number and x == "b" else R)) for x in ("a", "b")}
    if not (
        C in (1, 2, 4)
        and all(n >= 1 and C % n == 0 for n in readers.values())
        and C % W_ == 0
        and sum(readers.values()) + W_ <= FREE_DM_HARTS
    ):
        raise ValueError(
            f"add: tilize plan (R, C, W) = {threads} with readers {readers}: need C in (1, 2, 4), each DM kernel's "
            f"threads dividing C, {sum(readers.values()) + W_} DM threads <= {FREE_DM_HARTS}"
        )
    if block_units < 1:
        raise ValueError(f"add: tilize_block_units must be >= 1, got {block_units}")

    units, rounds, (engaged, counts, starts) = plan_rounds(cw, C)
    # direct mode: the NEO's whole share is one block of the stream / number chain (a number tile is held for it)
    block_units = max(counts.values()) if direct else min(block_units, max(counts.values()))
    if sync_tiles is None:
        sync_tiles = tilize_sync_tiles(a, threads, block_units * cw, activations, out.dtype)
    if not direct:
        # whole groups per block (entries_per_neo), and per unit where a column operand's tile is held for one unit
        sync_tiles = math.gcd(sync_tiles, cw if col else block_units * cw)
    else:
        # whole groups per unit: a group that does not divide cw sizes the rings by lcm(cw, group) (a 33-tile unit
        # at a group of 8: 264 entries per NEO, beyond RING_BYTES_CAP at C = 2)
        sync_tiles = math.gcd(sync_tiles, cw)
    rings = rings_for(cw, C, block_units, sync_tiles)

    # direct mode's handshake quantum (a kernel without a thread per NEO takes the whole unit anyway,
    # add_tilize::piece_quantum)
    push = tilize_push_for(push_tiles, cw, banks, [t for t in (a, b, out) if not is_number(t)]) if direct else cw
    dm_args = {"start_round": starts, "num_rounds": counts}
    geo = {x: geometry.get(x, (1, 1, 1)) for x in ("a", "b")}
    common = {
        "tz_units": units,
        "tz_chunks": jmax if banks else wt // cw,
        "tz_Ht": ht,
        "tz_Wt": wt,
        "tz_H": H,
        "tz_W": W,
        "tz_elem_bytes": elem,
        **{f"tz_{x}_{k}": geo[x][i] for x in ("a", "b") for i, k in enumerate(("H", "W", "page_elems"))},
        "tz_o_page_elems": out.buffer_page_size() // (out_tile_bytes // (TILE_HW * TILE_HW)) if untilize else 1,
        "tz_o_elem_bytes": out_tile_bytes // (TILE_HW * TILE_HW),
        **walk,
    }
    if number:
        common["b_bits"] = number_tile_word(b, dtype)
    # the NEO's share: num_rounds units of cw tiles (num_tiles counts the cluster's C NEOs, padding included)
    compute_args = {
        "num_tiles": {core: n * cw * C for core, n in counts.items()},
        "block_tiles": {core: (n if direct else block_units) * cw for core, n in counts.items()},
    }
    walk_defines = {"ADD_MAX_IMAGE_DIMS": str(MAX_IMAGE_DIMS), "ADD_IMAGE_DIMS": str(image_dims)}
    if direct:
        # the compute kernel is the stream / number path as it is; only the DM kernels walk units
        defines = {**({"ADD_B_NUMBER": "1"} if number else {}), **walk_defines}
        dm_defines = {"ADD_TILIZE": "1", "ADD_ROWS_DIRECT": "1"}
    else:
        defines = {
            "ADD_TILIZE": "1",
            **{f"ADD_TILIZE_{x.upper()}": "1" for x in rm},
            **{f"ADD_COL_{x.upper()}": "1" for x in col},
            **({"ADD_UNTILIZE": "1"} if untilize else {}),
            **walk_defines,
        }
        dm_defines = {}
    kernel_defines = {
        **{f"reader_{x}": {**dm_defines, **({"ADD_ROWS_READER": "1"} if x in rm else {})} for x in ("a", "b")},
        "writer": dm_defines,
    }
    spec = _program_spec(
        rings=rings,
        tensors=(a, None if number else b, out),
        threads=threads,
        compute_config=compute_config,
        compute_ct={"sync_tiles": int(sync_tiles), "tz_cw": int(cw)},
        dm_rt_names=list(dm_args),
        compute_rt_names=list(compute_args),
        common_rt_names=list(common),
        defines=defines,
        compute_defines=activation_defines(activations, out),
        engaged=engaged,
        split_readers=True,
        dm_ct={"tz_cw": int(cw), "tz_push": int(push), "tz_banks": int(banks or 0), "tz_pages": int(pages)},
        filled=(
            *(f"cb_{x}_{'tiles' if direct else 'rows'}" for x in rm),
            *(("cb_b_tiles",) if number else ()),
            *((("cb_out_tiles",) if direct else ("cb_out_rows",)) if untilize else ()),
        ),
        kernel_threads={f"reader_{x}": n for x, n in readers.items()},
        kernel_defines=kernel_defines,
        rows=() if direct else rm,
        out_rows=untilize and not direct,
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            *(
                E.KernelRunArgs(kernel=k, runtime_arg_values=dm_args, common_runtime_arg_values=common)
                for k in reader_kernels(True)
            ),
            E.KernelRunArgs(kernel="compute", runtime_arg_values=compute_args, common_runtime_arg_values=common),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=dm_args, common_runtime_arg_values=common),
        ]
    )
    return spec, run_args, _tensor_indices(b)


def _tensor_indices(b, swapped=False):
    """{tensor parameter: index into generic_op's io tensors}: [a, b, out], or [a, out] beside a number b."""
    if is_number(b):
        return {"a": 0, "out": 1}
    return {"a": 1, "b": 0, "out": 2} if swapped else {"a": 0, "b": 1, "out": 2}


def _program_spec(
    *,
    rings,
    tensors,
    threads,
    compute_config,
    compute_ct,
    dm_rt_names,
    compute_rt_names,
    common_rt_names,
    defines,
    engaged,
    split_readers=False,
    borrowed=(),
    kernel_threads=None,
    kernel_defines=None,
    dm_ct=None,
    filled=(),
    compute_defines=None,
    compute_rings=(),
    full_dest=False,
    rows=(),
    out_rows=False,
    ring_tile=None,
    reversed_rings=(),
):
    """The ProgramSpec every regime shares: a reader filling cb_a_tiles / cb_b_tiles from the tensor parameters
    "a" / "b" (or, with split_readers, kernel "reader_a" filling cb_a_tiles and "reader_b" filling cb_b_tiles,
    both from add_reader.cpp), a compute kernel adding them into cb_out_tiles, a writer draining it to "out".
    `rings`: (name, tensor whose page and dtype the ring carries, num_entries); `tensors`: the (a, b, out)
    parameters.

    `borrowed` (regime sharded_in_place): the rings that are the resident shard of their tensor (zero copy,
    `dfb_spec_from_sharded_tensor`, num_entries = the shard's tiles); the DM kernel at their end credits them
    itself (explicit sync, listed in its `disable_dfb_implicit_sync_for`). `kernel_threads`: thread counts of the
    reader / writer kernels that differ from the plan's R / W (a credit-only kernel takes one);
    `kernel_defines`: defines of single kernels, beside the regime's `defines`; `dm_ct`: compile-time args of the
    reader and writer kernels, beside the plan's. `filled` (regime number_operand; the batched streams of
    sharded_in_place): rings of their own that the DM kernel at their end fills or drains with explicit sync, like a
    borrowed ring (a number tile it writes itself, or a whole shard moved in one tagged batch); a
    tensor of `tensors` that is None (b, a number) has no tensor parameter and no accessor. `compute_defines`: the
    compute kernel's own, beside the regime's (activation_defines()). `compute_rings`: rings of `rings` the compute
    kernel both produces and consumes (cb_b_act: B_ACT_ONCE). `rows` (regime row_major_tilize): the
    operands ("a", "b") whose readers fill cb_<x>_rows, which the compute kernel tilizes into cb_<x>_tiles, a ring it
    both produces and consumes. `out_rows` (a row-major result): the compute kernel packs the sum into
    cb_out_tiles, which it also consumes, and untilizes it into cb_out_rows, which the writer drains.
    `reversed_rings` (stream_lean_bindings()): operand rings declared the other way round, the compute
    kernel their producer and the reader their consumer, while the data still flows reader -> NEO."""
    R, C, W = threads
    kernel_threads = kernel_threads or {}
    kernel_defines = kernel_defines or {}
    ring_tensor = {"cb_a_tiles": "a", "cb_b_tiles": "b", "cb_out_tiles": "out"}
    dfbs = []
    for name, t, num_entries in rings:
        # valid faces (in_place_valid_faces()): the tile rings' entries stay full pages, the engines' tile is ring_tile
        tile = {"tile_format_metadata": ring_tile} if ring_tile is not None and name in _TILE_RINGS else {}
        if name in borrowed and not t.is_sharded():
            # an L1-interleaved tensor's bank, borrowed as a shard (InterleavedGroup): num_entries pages from
            # the buffer's address on every cluster
            assert num_entries * t.buffer_aligned_page_size() <= RING_BYTES_CAP, f"add: borrowed ring {name}"
            dfbs.append(
                E.DataflowBufferSpec(
                    unique_id=name,
                    entry_size=t.buffer_aligned_page_size(),
                    num_entries=num_entries,
                    data_format_metadata=t.dtype,
                    borrowed_from=ring_tensor[name],
                    **tile,
                )
            )
            continue
        if name in borrowed:
            # a row-major shard is borrowed as pseudo-tiles (row_major_shard_group)
            dfbs.append(
                dfb_spec_from_sharded_tensor(
                    name, t, borrowed_from=ring_tensor[name], page_as_tile=t.layout != ttnn.TILE_LAYOUT
                )
            )
            if tile:
                dfbs[-1].tile_format_metadata = ring_tile
            continue
        ring_bytes = num_entries * t.buffer_page_size()
        assert ring_bytes <= RING_BYTES_CAP, f"add: ring {name} of {ring_bytes} B exceeds {RING_BYTES_CAP} B"
        # A STRIDED ring is sliced into one sub-ring per NEO, so its capacity is counted per NEO.
        dfbs.append(
            E.DataflowBufferSpec(
                unique_id=name,
                entry_size=t.buffer_page_size(),
                num_entries=num_entries,
                data_format_metadata=t.dtype,
                **tile,
            )
        )
    tensor_parameters = [
        E.TensorParameter(unique_id=n, spec=t.spec) for n, t in zip(("a", "b", "out"), tensors) if t is not None
    ]
    bound = {n for n, t in zip(("a", "b", "out"), tensors) if t is not None}
    plan = {"reader_threads": R, "compute_threads": C, "writer_threads": W}
    # a regime's define switches the kernels' branch, which includes the regime's walk header from KERNEL_DIR (the
    # compute kernel includes add_activations.hpp on every path)

    def options(unique_id, extra=None):
        merged = {**(defines or {}), **(extra or {}), **kernel_defines.get(unique_id, {})}
        if not merged and unique_id != "compute":
            return {}
        return {"compiler_options": E.KernelSpec.CompilerOptions(include_paths=[str(KERNEL_DIR)], defines=merged)}

    def schema(names):
        return E.KernelSpec.RuntimeArgSchema(runtime_arg_names=names, common_runtime_arg_names=common_rt_names)

    def dm_config(make, rings_of_kernel):
        # Rings filled or drained by NoC transfers: implicit sync. Borrowed rings: explicit sync, opted out.
        hw = make()
        explicit = [r for r in rings_of_kernel if r in borrowed or r in filled]
        if explicit:
            hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(disable_dfb_implicit_sync_for=explicit)
        return hw

    def reader(unique_id, operands, extra_defines=None):
        rings_of_kernel = [f"cb_{x}_rows" if x in rows else f"cb_{x}_tiles" for x in operands]
        n = kernel_threads.get(unique_id, R)
        return E.KernelSpec(
            unique_id=unique_id,
            source=str(KERNEL_DIR / "add_reader.cpp"),
            hw_config=dm_config(E.create_reader_datamovement_config, rings_of_kernel),
            num_threads=n,
            dfb_bindings=[(E.consumer_of if r in reversed_rings else E.producer_of)(r, r) for r in rings_of_kernel],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name=x, accessor_name=x) for x in operands if x in bound],
            compile_time_args={**plan, **(dm_ct or {}), "reader_threads": n},
            runtime_arg_schema=schema(dm_rt_names),
            **options(unique_id, extra_defines),
        )

    if split_readers:
        readers = [
            reader("reader_a", "a", {"ADD_READ_A_ONLY": "1"}),
            reader("reader_b", "b", {"ADD_READ_B_ONLY": "1"}),
        ]
    else:
        readers = [reader("reader", "ab")]
    # the add on the vector unit: chosen by the operands' dtype (a and b have one: validate() refuses two), over
    # whichever regime of placement and broadcast the call has
    sfpu = uses_sfpu_add(tensors[0].dtype)
    wide = wide_sum(tensors[0].dtype, tensors[2].dtype)  # the add in DEST, default unpack
    # a row-major operand's tile ring, and a row-major result's tile ring, are the compute kernel's own (regime
    # row_major_tilize)
    compute_rings = (*compute_rings, *(f"cb_{x}_tiles" for x in rows), *(("cb_out_tiles",) if out_rows else ()))
    unpacked = ("cb_a_tiles", "cb_b_tiles", *(f"cb_{x}_rows" for x in rows), *(("cb_out_tiles",) if out_rows else ()))
    out_ring = "cb_out_rows" if out_rows else "cb_out_tiles"
    # The untilize reads the sum back: a float32 sum to DEST (the FPU source registers keep 19 bits), which is the
    # float32 operands' unpack already. A float32 sum of narrower operands cannot be read back exactly (UnpackToDest
    # is kernel-wide on Quasar and a bfloat16 page cannot be unpacked to DEST; through the source registers the sum
    # loses bits): validate() refuses that call (EXCLUSIONS), and no other row-major result reads its sum back
    # (direct mode).
    assert not (out_rows and wide), "add: a float32 sum of narrower operands is never untilized on the NEO"
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "add_compute.cpp"),
        hw_config=compute_hw_config(compute_config, unpacked if sfpu else (), full_dest),
        num_threads=C,
        dfb_bindings=[
            *(
                (E.producer_of if r in reversed_rings else E.consumer_of)(r, r)
                for r in ("cb_a_tiles", "cb_b_tiles")
                if r not in compute_rings
            ),
            *(E.consumer_of(f"cb_{x}_rows", f"cb_{x}_rows") for x in rows),
            E.producer_of(out_ring, out_ring),
            *(b for r in compute_rings for b in (E.producer_of(r, r), E.consumer_of(r, r))),
        ],
        compile_time_args={**plan, **compute_ct},
        runtime_arg_schema=schema(compute_rt_names),
        **options(
            "compute",
            {
                **({"ADD_SFPU": "1"} if sfpu else {}),
                **({"ADD_WIDE_SUM": "1"} if wide else {}),
                **({"ADD_OUT_TILES_TO_DEST": "1"} if out_rows and sfpu else {}),  # untilize_units()
                **(compute_defines or {}),
            },
        ),
    )
    n_writers = kernel_threads.get("writer", W)
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "add_writer.cpp"),
        hw_config=dm_config(E.create_writer_datamovement_config, [out_ring]),
        num_threads=n_writers,
        dfb_bindings=[E.consumer_of(out_ring, out_ring)],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="out")],
        compile_time_args={**plan, **(dm_ct or {}), "writer_threads": n_writers},
        runtime_arg_schema=schema(dm_rt_names),
        **options("writer"),
    )
    kernels = [*readers, compute, writer]
    return E.ProgramSpec(
        name="add",
        kernels=kernels,
        dataflow_buffers=dfbs,
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=[k.unique_id for k in kernels], target_nodes=engaged)],
    )


# --- Regime `sharded_in_place` (broadcast "none", tensors sharded alike) -----------------------------------------
#
# The shard grid is the core set and one cluster's block is its whole resident shard: S tiles, in the shard's own
# row-major tile order. Every tensor of the *shard group* (those of a, b, out whose memory config is that shard
# spec, of one tile grid) is consumed in place: its ring is borrowed from its shard (zero copy, no NoC transfer),
# and the DM kernel at the ring's other end only credits it (explicit sync: reserve/push S / C entries per NEO on
# the reader, wait/pop on the writer). A tensor outside the group (a result asked for in DRAM, operands interleaved
# beside a sharded result) is streamed through its accessor, page by page: shard-local tile i of the cluster at
# shard position (row0, col0), in tiles, is the tensor's page (row0 + i / shard_cols) * Wt + col0 + i % shard_cols
# of its 2D tile view (kernels/add_shard.hpp). Ring slot i is shard tile i, so NEO t adds tiles t, t+C, ... of
# every ring, borrowed or streamed alike.
#
# Taken where at least one ring can be borrowed: the group's shard fits one ring (RING_BYTES_CAP), and, when a
# tensor is streamed, every shard of the grid is whole (the streamed pages of a padded shard do not exist). Any
# other placement runs interleaved_stream through the accessors (they resolve sharded pages too).

_SHARDED_LAYOUTS = None


def _sharded_layouts():
    global _SHARDED_LAYOUTS
    if _SHARDED_LAYOUTS is None:
        L = ttnn.TensorMemoryLayout
        _SHARDED_LAYOUTS = {L.HEIGHT_SHARDED: "height", L.WIDTH_SHARDED: "width", L.BLOCK_SHARDED: "block"}
    return _SHARDED_LAYOUTS


def tile_view(shape):
    """(row tiles, column tiles) of the 2D tile view of a TILE tensor: every dim but the last flattened, each image
    tile-padded on its own (the page order of the tensor)."""
    shape = tuple(shape)
    w = math.ceil(shape[-1] / TILE_HW)
    h = math.ceil((shape[-2] if len(shape) >= 2 else 1) / TILE_HW)
    return math.prod(shape[:-2]) * h, w


def _shard_of(t):
    """(sharding word, memory config) of a TILE tensor sharded in L1 with a shard spec, else None."""
    mc = t.memory_config()
    sharding = _sharded_layouts().get(mc.memory_layout)
    if sharding is None or mc.buffer_type != ttnn.BufferType.L1 or mc.shard_spec is None:
        return None
    if t.layout != ttnn.TILE_LAYOUT:
        return None
    return sharding, mc


class ShardGroup:
    """The shard spec a sharded_in_place call works on, and which of a, b, out are borrowed from it."""

    def __init__(self, sharding, memory_config, borrowed, rows_t, cols_t, number=False, vector_add=False):
        spec = memory_config.shard_spec
        self.vector_add = vector_add  # the add runs on the vector unit (a float32 tensor): SFPU_MIN_TILES_PER_NEO
        self.number = number  # b is a Python number: its ring is filled by reader_b (regime number_operand)
        self.sharding = sharding
        self.memory_config = memory_config
        self.borrowed = borrowed  # names among "a", "b", "out"
        self.grid = spec.grid
        self.row_major = spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
        self.shard_rows, self.shard_cols = spec.shape[0] // TILE_HW, spec.shape[1] // TILE_HW
        self.rows_t, self.cols_t = rows_t, cols_t  # the tensors' 2D tile view
        self.tiles = self.shard_rows * self.shard_cols  # S: one cluster's block

    def positions(self):
        """{core: (row0, col0)}: the first tile row and column of each core's shard, in the buffer's core order."""
        cores = ttnn.corerange_to_cores(self.grid, None, self.row_major)
        if self.sharding != "block":
            step = (self.shard_rows, 0) if self.sharding == "height" else (0, self.shard_cols)
            return {core: (k * step[0], k * step[1]) for k, core in enumerate(cores)}
        x0 = min(c.x for c in cores)
        y0 = min(c.y for c in cores)
        out = {}
        for core in cores:
            i, j = (core.y - y0, core.x - x0) if self.row_major else (core.x - x0, core.y - y0)
            out[core] = (i * self.shard_rows, j * self.shard_cols)
        return out

    def whole(self):
        """Every core of the grid holds a whole shard of the tensor: no shard is padded, none is empty."""
        if self.rows_t % self.shard_rows or self.cols_t % self.shard_cols:
            return False
        rows, cols = self.rows_t // self.shard_rows, self.cols_t // self.shard_cols
        positions = self.positions()
        if self.sharding == "height":
            return cols == 1 and rows == len(positions)
        if self.sharding == "width":
            return rows == 1 and cols == len(positions)
        return all(r < self.rows_t and c < self.cols_t for r, c in positions.values()) and rows * cols == len(positions)


def vector_add_group(named):
    """Whether the add of a call whose (name, tensor) pairs are `named` (a number is none) runs on the vector unit:
    a float32 operand, or a float32 result of narrower operands (fpu_add_only())."""
    return any(t.dtype == ttnn.float32 for _, t in named)


def row_major_shard_group(a, b, out):
    """The ShardGroup of a call of row-major tensors served in place, or None: a, b (unless a number)
    and out all row-major, of one shape, sharded in L1 by one memory config, each shard a whole number of tiles' worth
    of elements, its rows unpadded in L1 in every tensor's dtype. Each shard is then a run of S pseudo-tiles (1024
    consecutive elements each, the same elements in every tensor whatever its dtype; the add is elementwise, so the
    NEO adds them as tiles: add_tilize.hpp, Slots), and every ring is borrowed from its shard (page_as_tile): no NoC
    transfer. Any other row-major placement is gathered through the accessors (regime row_major_tilize)."""
    named = [(n, t) for n, t in (("out", out), ("a", a), ("b", b)) if not is_number(t)]
    if any(t.layout != ttnn.ROW_MAJOR_LAYOUT for _, t in named):
        return None
    mc = out.memory_config()
    sharding = _sharded_layouts().get(mc.memory_layout)
    if sharding is None or mc.buffer_type != ttnn.BufferType.L1 or mc.shard_spec is None:
        return None
    if any(t.memory_config() != mc or tuple(t.shape) != tuple(out.shape) for _, t in named):
        return None
    sh, sw = mc.shard_spec.shape
    align = ttnn.get_l1_alignment()
    if (sh * sw) % (TILE_HW * TILE_HW) or any(
        sw * (ttnn.tile_size(t.dtype) // (TILE_HW * TILE_HW)) % align for _, t in named
    ):
        return None
    S = sh * sw // (TILE_HW * TILE_HW)
    group = ShardGroup(
        sharding, mc, tuple(n for n, _ in named), 1, 1, number=is_number(b), vector_add=vector_add_group(named)
    )
    # the shard as one column of S pseudo-tiles (positions() only feeds streamed tensors, of which there are none)
    group.shard_rows, group.shard_cols, group.tiles = S, 1, S
    group.rows_t, group.cols_t = S * mc.shard_spec.grid.num_cores(), 1
    return group


def shard_group(a, b, out, lead=None):
    """The ShardGroup of a call whose three tensors have one tile grid, or None (no tensor sharded, shards that do
    not fit one ring, or a streamed tensor beside padded shards): the memory config shared by the most of
    a, b, out, or, given `lead` ("a", "b" or "out"), the one of that tensor. Where several configs are shared by
    the most (each tensor sharded its own way), the usable one of least tie_cost(), out first on a tie, then a.
    Row-major tensors: row_major_shard_group()."""
    named = [(n, t) for n, t in (("out", out), ("a", a), ("b", b)) if not is_number(t)]
    if any(t.layout == ttnn.ROW_MAJOR_LAYOUT for _, t in named):
        group = row_major_shard_group(a, b, out)
        return None if group is None or (lead is not None and lead not in group.borrowed) else group
    views = {tile_view(t.shape) for _, t in named}
    if len(views) != 1:
        return None
    ((rows_t, cols_t),) = views
    groups = []
    for name, t in named:
        shard = _shard_of(t)
        if shard is None:
            continue
        for group in groups:
            if group[1] == shard[1]:
                group[2].append(name)
                break
        else:
            groups.append((shard[0], shard[1], [name]))
    if not groups:
        return None
    if lead is not None:
        groups = [g for g in groups if lead in g[2]]
    most = max((len(g[2]) for g in groups), default=0)
    tensors = dict(named)

    def usable(sharding, mc, names):
        group = ShardGroup(
            sharding, mc, tuple(names), rows_t, cols_t, number=is_number(b), vector_add=vector_add_group(named)
        )
        if any(group.tiles * tensors[n].buffer_page_size() > RING_BYTES_CAP for n in names):
            return None
        if len(names) < len(named) and not group.whole():  # a streamed tensor beside padded shards
            return None
        return group

    largest = [g for g in groups if len(g[2]) == most]
    if not SHARD_TIE_BY_LOAD:
        largest = largest[:1]  # out's, else a's
    return min((g for g in (usable(*g) for g in largest) if g is not None), key=tie_cost, default=None)


class InterleavedGroup(ShardGroup):
    """The ShardGroup of a call whose tensors are all interleaved in L1 (IN_PLACE_L1_INTERLEAVED): the
    cluster of L1 bank k holds pages k, k + NB, ... of each tensor back to back at its buffer's address, M =
    ceil(pages / NB) slots per bank (its allocation), so each ring is borrowed from that bank as from a shard. Every
    tensor is borrowed; there is no streamed tensor, so positions() only names the clusters."""

    def __init__(self, names, cores, num_tiles, nb, number=False, vector_add=False):
        self.vector_add = vector_add
        self.number = number
        self.sharding = "interleaved"
        self.memory_config = None
        self.borrowed = tuple(names)
        self.cores = list(cores[: min(nb, num_tiles)])  # banks without a page take no part
        self.grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in self.cores]).merge(ttnn.CoreRangeSet([]))
        self.row_major = True
        self.tiles = math.ceil(num_tiles / nb)  # M: one bank's slots, the cluster's block
        self.shard_rows, self.shard_cols = self.tiles, 1
        self.rows_t, self.cols_t = num_tiles, 1

    def positions(self):
        return {core: (0, 0) for core in self.cores}

    def whole(self):
        return True


def l1_banks_of(tensor, num_pages):
    """[logical core of L1 bank k for k < min(NB, num_pages)] (l1_bank_cores(), or for a tensor of fewer pages than
    banks the cores of the banks it has pages in: its page k < NB lives in bank k at the buffer's address), or None
    where a cluster holds more than one L1 bank."""
    cores = l1_bank_cores(tensor)
    if cores is not None:
        return cores
    from ttnn._ttnn import reports

    device = tensor.device()
    info = reports.get_device_info(device)
    if info.num_banks_per_storage_core != 1 or num_pages >= info.l1_num_banks:
        return None
    address = tensor.buffer_address()
    found = {
        p.page_index: (p.core_x, p.core_y)
        for p in reports.get_buffer_pages(device)
        if p.address == address and p.buffer_type == ttnn.BufferType.L1 and p.page_index < num_pages
    }
    if len(found) < num_pages:
        return None
    return [ttnn.CoreCoord(*found[k]) for k in range(num_pages)]


def interleaved_group(a, b, out, core_set=None):
    """The InterleavedGroup of a call (IN_PLACE_L1_INTERLEAVED), or None: a, out and b (unless a number) in tile
    layout, interleaved in L1, of one tile grid and page count; one L1 bank per cluster and every engaged bank's
    cluster in `core_set`; each borrowed ring within one ring's capacity; not an MX result beside a number
    with an edge (its tile order is the shard's or the stream's, number_edge())."""
    if not IN_PLACE_L1_INTERLEAVED:
        return None
    named = [(n, t) for n, t in (("out", out), ("a", a), ("b", b)) if not is_number(t)]
    for _, t in named:
        mc = t.memory_config()
        if t.layout != ttnn.TILE_LAYOUT or mc.buffer_type != ttnn.BufferType.L1:
            return None
        if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return None
    if len({tile_view(t.shape) for _, t in named}) != 1:
        return None
    num_tiles = out.buffer_num_pages()
    if num_tiles == 0 or any(t.buffer_num_pages() != num_tiles for _, t in named):
        return None
    if is_number(b) and number_edge(out):
        return None
    cores = l1_banks_of(out, num_tiles)
    if cores is None or len({(c.x, c.y) for c in cores}) != len(cores):
        return None
    if core_set is not None:
        allowed = {(c.x, c.y) for c in ttnn.corerange_to_cores(core_set, None, True)}
        if not {(c.x, c.y) for c in cores[:num_tiles]} <= allowed:
            return None
    from ttnn._ttnn import reports

    nb = reports.get_device_info(out.device()).l1_num_banks
    group = InterleavedGroup(
        tuple(n for n, _ in named), cores, num_tiles, nb, number=is_number(b), vector_add=vector_add_group(named)
    )
    if any(group.tiles * t.buffer_aligned_page_size() > RING_BYTES_CAP for _, t in named):
        return None
    return group


def in_place_interleaved_pays(group, activations=None):
    """Whether an InterleavedGroup runs in place (IN_PLACE_L1_INTERLEAVED). Its alternative is the bank-affine stream on
    the same clusters, not a wider grid, so no load ratio applies: in place moves nothing, and loses only where it
    gives the vector unit fewer NEOs than the stream (its borrowed rings deal evenly: C divides M). So: an FPU add with
    at most the packer's RELU on the sum, always; a bare vector-unit add (a float32 tensor), where the in-place plan
    has several NEOs; a vector-unit activation list, where it has all of them (NEOS)."""
    lists = vector_unit_lists(activations)
    if not (group.vector_add or lists):
        return bool(IN_PLACE_ZERO_COPY)
    C = sharded_thread_plan(group.tiles, activations=activations, vector_add=group.vector_add)[1]
    return bool(IN_PLACE_ZERO_COPY_SFPU) and C == NEOS if lists else bool(IN_PLACE_ZERO_COPY_SFPU) and C > 1


_KERNEL_OF = (("reader_a", "a"), ("reader_b", "b"), ("writer", "out"))


def batched_streams(group, batch_stream=None):
    """The tensors outside `group` that sharded_in_place streams in one batch (IN_PLACE_BATCH_STREAM, or
    `batch_stream`): all of them, where they move at most BATCH_STREAM_MAX_TILES tiles per cluster; else none."""
    if not (IN_PLACE_BATCH_STREAM if batch_stream is None else batch_stream):
        return ()
    streamed = tuple(n for _, n in _KERNEL_OF if n not in group.borrowed and not (n == "b" and group.number))
    if not streamed or group.tiles * len(streamed) > BATCH_STREAM_MAX_TILES:
        return ()
    return streamed


def sharded_kernel_threads(group, threads, batched=(), credit_threads=None):
    """{kernel: threads} of the shard grid's DM kernels: `credit_threads` (None: one; in_place_credit_threads()) for
    a credit-only kernel (borrowed ring; a divisor of C, lowered until the kernels fit the free harts), one for a
    batched stream (`batched`), the plan's R or W for a streaming one, R lowered until the two readers and the
    writer fit the free harts."""
    R, C, W = threads
    credit = math.gcd(credit_threads or 1, C)
    n_credit = sum(1 for _, n in _KERNEL_OF if n in group.borrowed)
    n_other = len(_KERNEL_OF) - n_credit
    while credit > 1 and n_credit * credit + n_other > FREE_DM_HARTS:
        credit //= 2
    kernel_threads = {
        k: (credit if n in group.borrowed else 1) for k, n in _KERNEL_OF if n in group.borrowed or n in batched
    }
    if group.number:
        kernel_threads["reader_b"] = 1  # fills the number tiles itself

    def harts(r):
        return kernel_threads.get("reader_a", r) + kernel_threads.get("reader_b", r) + kernel_threads.get("writer", W)

    while harts(R) > FREE_DM_HARTS:  # two streamed readers: fewer threads each, as split_readers_for() would
        R //= 2
    for k in ("reader_a", "reader_b"):
        kernel_threads.setdefault(k, R)
    kernel_threads.setdefault("writer", W)
    return (R, C, W), kernel_threads


def in_place_load(group, threads=None):
    """Tiles of the busiest thread of `group`'s shard grid: a NEO's S / C, or a streaming hart's S / R or S / W."""
    S = group.tiles
    plan, kernel_threads = sharded_kernel_threads(group, sharded_thread_plan(S, threads, vector_add=group.vector_add))
    load = S / plan[1]
    for kernel, tensor in (("reader_a", "a"), ("reader_b", "b"), ("writer", "out")):
        if tensor not in group.borrowed and not (tensor == "b" and group.number):  # a streaming kernel: S / threads
            load = max(load, S / kernel_threads[kernel])
    return load


def zero_copy(group):
    """Whether every tensor of the call is borrowed from its shard (a number b needs none): no NoC transfer."""
    return set(group.borrowed) | ({"b"} if group.number else set()) == {"a", "b", "out"}


def tie_cost(group):
    """How shard_group() orders configs shared by equally many tensors (SHARD_TIE_BY_LOAD): the busiest thread's
    tiles, counted as at least MIN_TILES_PER_NEO (below that a cluster's fixed cost binds, not its tiles), then
    the clusters of the grid (fewer clusters at that minimum: fewer to start and fewer shards to stream)."""
    return max(in_place_load(group), MIN_TILES_PER_NEO), group.grid.num_cores()


def in_place_pays(group, core_set=None, threads=None, batch_stream=None, fpu_only=False, add_only=False):
    """Whether sharded_in_place is the call's regime for `group`: where every tensor is borrowed and the call is an
    FPU add alone (`fpu_only`, IN_PLACE_ZERO_COPY), where its streamed tensors go in one batch (batched_streams(): at
    most BATCH_STREAM_MAX_TILES tiles per cluster cross the NoC), else where its busiest thread carries at most
    IN_PLACE_MAX_LOAD_RATIO times the tiles per cluster of an even spread over `core_set`. Never where the shard grid
    leaves `core_set` (the op runs on the cores it is given). `add_only` (no activation in any list) with a
    vector-unit add takes the zero-copy rule too where its plan has several NEOs (IN_PLACE_ZERO_COPY_SFPU)."""
    load = in_place_load(group, threads)
    if core_set is None:
        return True
    grid_cores = {(c.x, c.y) for c in ttnn.corerange_to_cores(group.grid, None, True)}
    if not grid_cores <= {(c.x, c.y) for c in ttnn.corerange_to_cores(core_set, None, True)}:
        return False
    if IN_PLACE_ZERO_COPY and fpu_only and zero_copy(group):
        return True
    if IN_PLACE_ZERO_COPY_SFPU and add_only and group.vector_add and zero_copy(group) and not group.number:
        if sharded_thread_plan(group.tiles, vector_add=True)[1] > 1:
            return True
    if batched_streams(group, batch_stream):
        return True
    spread = math.ceil(group.rows_t * group.cols_t / core_set.num_cores())
    return load <= IN_PLACE_MAX_LOAD_RATIO * spread


def sharded_thread_plan(shard_tiles, threads=None, activations=None, vector_add=False):
    """(R, C, W) on the shard grid: SHARDED_THREAD_PLAN (or `threads`) with C lowered to 1 below MIN_TILES_PER_NEO
    tiles per NEO (SFPU_MIN_TILES_PER_NEO where the add runs on the vector unit, `vector_add`; with a heavy chain,
    heavy_chain(): halved until each NEO has a tile) and then to a divisor of the shard's tiles, R and W to divisors
    of C."""
    r, c, w = threads or SHARDED_THREAD_PLAN
    min_tiles = SFPU_MIN_TILES_PER_NEO if vector_add else MIN_TILES_PER_NEO
    if threads is None and heavy_chain(activations):
        r, c, w = _lower_plan((r, c, w), shard_tiles)
    elif threads is None and vector_add:  # halved until each NEO has `min_tiles` tiles
        while c > 1 and shard_tiles < min_tiles * c:
            c //= 2
    elif threads is None and shard_tiles < min_tiles * c:
        c = 1
    while shard_tiles % c:
        c //= 2
    return math.gcd(r, c), c, math.gcd(w, c)


def dest_half_tiles(compute_config, vf=None):
    """Tiles of one DEST group at half sync (the kernel library's DEST_AUTO_LIMIT, dest_helpers.hpp): 4 with the
    32-bit DEST, 8 with the 16-bit one; full sync doubles it. Under valid faces `vf` = (F, r) a tile takes F faces of
    max(r, 8) DEST rows of a full tile's 64 (add_compute.cpp's add_faces DEST limit)."""
    full = 4 if compute_config.fp32_dest_acc_en else 8
    return full if vf is None else full * 64 // (vf[0] * max(vf[1], 8))


def in_place_full_dest(sync_tiles, compute_config, full_dest=None, vf=None, share=None):
    """Whether the in-place compute kernel runs with DEST single-buffered (IN_PLACE_FULL_DEST, or `full_dest`
    given): where the handshake quantum holds more tiles than a half-DEST group. Under valid faces `vf`: where the
    quantum is the NEO's whole `share` (every ring borrowed or batched, IN_PLACE_ONE_BLOCK) and fits one full-DEST
    group, so the share is one DEST section, which is no slower single-buffered. A quantum of one tile on a
    streamed ring keeps half sync: there the packer drains one half while math fills the other."""
    if full_dest is not None:
        return full_dest
    if vf is not None:
        return sync_tiles == share and sync_tiles <= 2 * dest_half_tiles(compute_config, vf)
    return IN_PLACE_FULL_DEST and sync_tiles > dest_half_tiles(compute_config)


def in_place_credit_threads(sync_tiles, compute_config, credit_threads=None):
    """Threads of each credit-only kernel (IN_PLACE_CREDIT_THREADS, or `credit_threads` given): several where the
    handshake quantum holds more tiles than a half-DEST group, as in_place_full_dest(); one otherwise."""
    if credit_threads is not None:
        return credit_threads
    return IN_PLACE_CREDIT_THREADS if sync_tiles > dest_half_tiles(compute_config) else 1


def in_place_sync_tiles(group, compute_threads, batched=()):
    """The handshake quantum on the in-place path: a NEO's whole share (S / C) where a, b and out are all borrowed
    or batched (IN_PLACE_ONE_BLOCK: every ring credited in full before the add, or drained in full after it), else
    SYNC_TILES."""
    if IN_PLACE_ONE_BLOCK and set(group.borrowed) | set(batched) | ({"b"} if group.number else set()) == {
        "a",
        "b",
        "out",
    }:
        return group.tiles // compute_threads
    return SYNC_TILES


def _sharded_artifacts(
    a,
    b,
    out,
    compute_config,
    *,
    core_set=None,
    shard_lead=None,
    activations=NO_ACTIVATIONS,
    threads,
    ring_depth_per_neo,
    sync_tiles,
    batch_stream=None,
    credit_threads=None,
    full_dest=None,
    valid_faces=None,
):
    group = shard_group(a, b, out, lead=shard_lead)
    if group is None and shard_lead is None:
        group = interleaved_group(a, b, out, core_set)  # L1-interleaved tensors, banks borrowed
    assert group is not None, "add: sharded_in_place needs tensors sharded alike (shard_group, interleaved_group)"
    S = group.tiles
    threads = sharded_thread_plan(S, threads, activations, vector_add=group.vector_add)
    R, C, W = threads
    assert S % C == 0, f"add: a borrowed ring of {S} entries does not deal evenly over {C} NEOs"
    borrowed = {f"cb_{n}_tiles" for n in group.borrowed}
    number = group.number
    # valid faces: VALID_FACES, or `valid_faces` given (tests)
    vf = in_place_valid_faces(a, b, out, activations) if (VALID_FACES if valid_faces is None else valid_faces) else None
    batched = batched_streams(group, batch_stream)
    if sync_tiles is None:
        sync_tiles = in_place_sync_tiles(group, C, batched)
    # a batched stream needs one thread, a credit-only kernel in_place_credit_threads(); split readers, so that every
    # DM kernel serves one ring and keeps one protocol (explicit on a borrowed ring or a batched stream, implicit on a
    # streamed one)
    threads, kernel_threads = sharded_kernel_threads(
        group, threads, batched, in_place_credit_threads(sync_tiles, compute_config, credit_threads)
    )
    R, C, W = threads
    assert C % R == 0 and C % W == 0, f"add: plan {threads} on the shard grid"
    stream_entries = entries_per_neo(ring_depth_per_neo, sync_tiles) * C

    def entries(name):  # a batched stream's ring is fresh and holds the whole shard; so does a borrowed one
        return S if name in batched or name in group.borrowed else stream_entries

    for n in batched:  # S <= BATCH_STREAM_MAX_TILES: far below one ring's capacity
        t = {"a": a, "b": b, "out": out}[n]
        assert S * t.buffer_page_size() <= RING_BYTES_CAP, f"add: a batched ring of {S} pages of {n}"

    positions = group.positions()
    counts = {core: S for core in positions}
    blocks = {core: block_tiles_for(S, C, sync_tiles) for core in positions}
    dm_args = {
        "num_tiles": counts,
        "row0": {core: p[0] for core, p in positions.items()},
        "col0": {core: p[1] for core, p in positions.items()},
    }
    common = {"shard_cols": group.shard_cols, "Wt": group.cols_t}
    compute_args = {"num_tiles": counts, "block_tiles": blocks}
    edge = number_edge(out) if number else None
    if number:
        common["b_bits"] = number_tile_word(b, a.dtype)
    if edge:
        # the shard's tile order: shard tile i is page (row0 + i / shard_cols) * Wt + col0 + i % shard_cols
        common.update(
            number_edge_args(out, a, edge), pg_span=group.shard_cols, pg_span_step=group.cols_t, pg_col_step=1
        )
        compute_args["pg_base"] = {core: p[0] * group.cols_t + p[1] for core, p in positions.items()}
    edge_define = {"ADD_NUMBER_EDGE": "1"} if edge else {}

    def ring_mode(name, word):
        if name in group.borrowed:
            return {f"ADD_{word}_BORROWED": "1"}
        return {f"ADD_{word}_BATCHED": "1"} if name in batched else {}

    kernel_defines = {
        "reader_a": ring_mode("a", "A"),
        "reader_b": ring_mode("b", "B"),
        **({"compute": {"ADD_B_NUMBER": "1", **edge_define}} if number else {}),
        "writer": ring_mode("out", "OUT"),
    }
    # both operand rings borrowed: one credit-only reader kernel credits the two (IN_PLACE_ONE_READER)
    split = number or not (IN_PLACE_ONE_READER and "a" in group.borrowed and "b" in group.borrowed)
    if number:
        kernel_defines["reader_b"] = {"ADD_B_NUMBER": "1", **edge_define}
    if not split:
        kernel_defines["reader"] = {**kernel_defines.pop("reader_a"), **kernel_defines.pop("reader_b")}
        kernel_threads["reader"] = 1
    spec = _program_spec(
        rings=[
            ("cb_a_tiles", a, entries("a")),
            ("cb_b_tiles", _KernelTiles(kernel_tile_format(a).dtype), number_entries_per_neo(edge) * C)
            if number
            else ("cb_b_tiles", b, entries("b")),
            ("cb_out_tiles", out, entries("out")),
        ],
        tensors=(a, None if number else b, out),
        threads=threads,
        compute_config=compute_config,
        compute_ct={"sync_tiles": int(sync_tiles)},
        filled=(("cb_b_tiles",) if number else ()) + tuple(f"cb_{n}_tiles" for n in batched),
        dm_rt_names=list(dm_args),
        compute_rt_names=list(compute_args),
        common_rt_names=list(common),
        defines={"ADD_SHARDED": "1"},
        compute_defines={**activation_defines(activations, out), **valid_faces_defines(vf)},
        engaged=group.grid,
        split_readers=split,
        borrowed=borrowed,
        kernel_threads=kernel_threads,
        kernel_defines=kernel_defines,
        full_dest=in_place_full_dest(sync_tiles, compute_config, full_dest, vf, S // C),
        ring_tile=valid_faces_tile(vf),
    )
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            *(
                E.KernelRunArgs(kernel=k, runtime_arg_values=dm_args, common_runtime_arg_values=common)
                for k in reader_kernels(split)
            ),
            E.KernelRunArgs(
                kernel="compute",
                runtime_arg_values=compute_args,
                common_runtime_arg_values=common,
            ),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=dm_args, common_runtime_arg_values=common),
        ]
    )
    return spec, run_args, _tensor_indices(b)


# --- Regime `broadcast_resident_operand` (broadcast "over_h", "over_w", "over_hw", "over_leading") --------------
#
# Each operand has a *role* against the result's last two dims (operand_role): FULL (it has the result's H and W),
# ROW (one row where the result has more: [..., 1, W]), COL (one column: [..., H, 1]) or SCALAR (one element:
# [..., 1, 1]). Add commutes, so the operands are bound to the tensor parameters "a" / "b" in the order
# that puts the larger role on "a" (FULL before COL before ROW / SCALAR); the bound pair is one of
#
#     (FULL, FULL)    over_leading: the shapes differ only before H, W; both streamed, FPU add (no broadcast)
#     (FULL, ROW)     over_h:  b's row slice resident per block, FPU add with BroadcastDim::Row
#     (FULL, COL)     over_w:  b's column tile streamed once per tile-row, FPU add with BroadcastDim::Col
#     (FULL, SCALAR)  over_hw, one operand a single element: b's tile resident per block, BroadcastDim::Scalar
#     (COL, ROW)      over_hw, each operand the smaller in one dim: a's column tile per tile-row and b's row slice,
#                     both expanded in DEST by the vector unit (the FPU broadcasts srcB only)
#
# and float32 operands add every pair in DEST on the vector unit.
#
# Tile space of the result: (image, h_tile, w_tile), image = the flattened leading dims, each operand addressed by
# per-operand image strides (0 on a leading dim it broadcasts). A work unit is one tile-row segment of chunk_tiles
# (wc) tiles: unit u = ((image * n_chunks) + chunk) * Ht + h_tile. Units are split into contiguous ranges over the
# clusters, so a cluster walks down the rows of one column chunk of one image: a block is a run of units of one
# (image, chunk), rows x wc tiles. Per block the reader loads a ROW operand's wc-tile slice once (held for the
# block, WaitPolicy::Upfront / PopPolicy::AtEnd) and a SCALAR operand's tile once per NEO; per tile-row it loads a
# COL operand's tile once per NEO (streamed, PerTile + InputTileMapping::Col) and a FULL operand's wc tiles.
#
# Inside a cluster every ring deals its entries round-robin over the C NEOs. wc is a multiple of C, so NEO t takes
# the columns t, t+C, ... of every row of a block (wc / C of them) and exactly those tiles of a row slice; a tile
# every NEO needs (a column tile, a scalar tile) is written C times in a row, one entry per NEO.

ROLE_FULL, ROLE_ROW, ROLE_COL, ROLE_SCALAR = 0, 1, 2, 3
# the order in which add's commuted operands are bound: the larger role goes to tensor parameter "a"
_ROLE_RANK = {ROLE_FULL: 0, ROLE_COL: 1, ROLE_ROW: 2, ROLE_SCALAR: 2}


def broadcast_of(a_shape, b_shape):
    """The broadcast of two operand shapes, as validate() names it (axes.tag_broadcast)."""
    return AXES["broadcast"]((tuple(a_shape), tuple(b_shape)), {})


def _padded(shape, n):
    shape = tuple(shape)
    return (1,) * (n - len(shape)) + shape


def operand_role(shape, out_shape):
    """ROLE_FULL / ROW / COL / SCALAR of an operand of `shape` against the result's last two dims (element counts,
    not tiles: a [1, 50] row against a [17, 50] result is a ROW though both are one tile high)."""
    n = len(out_shape)
    x = _padded(shape, n)
    row = n >= 2 and x[-2] == 1 and out_shape[-2] > 1
    col = x[-1] == 1 and out_shape[-1] > 1
    return {(False, False): ROLE_FULL, (True, False): ROLE_ROW, (False, True): ROLE_COL, (True, True): ROLE_SCALAR}[
        (row, col)
    ]


def _image_strides(lead_out, lead_x):
    """Stride, in images of operand x, of each leading dim of the result: 0 where x broadcasts it."""
    strides = []
    for d, extent in enumerate(lead_out):
        strides.append(math.prod(lead_x[d + 1 :]) if lead_x[d] == extent else 0)
    return strides


# Leading-dim groups the broadcast walk addresses (merged runs of leading dims, add_broadcast::MAX_IMAGE_DIMS): the
# op broadcasts within the last six dimensions, and a rank-8 result has six leading dims, so six groups cover every
# rank. One source of truth: the kernels take it as a define.
MAX_IMAGE_DIMS = 6


def broadcast_geometry(out_shape, a_shape, b_shape):
    """(N_img, Ht, Wt, extents, a_strides, b_strides): the result's tile space and, per group of merged leading dims
    (outer to inner, MAX_IMAGE_DIMS of them, padded on the outer side with extent 1 / stride 0), its extent and the
    stride of each operand in its own images (0 where the operand broadcasts the group). Result image i, written in
    the mixed radix of `extents` as digits (d_0, ..., d_5), is image sum(d_k * s_k) of an operand. Adjacent leading
    dims merge into one group where the outer one continues the inner one in both operands."""
    n = len(out_shape)
    lead_out = tuple(out_shape[:-2])
    lead_a, lead_b = _padded(a_shape, n)[:-2], _padded(b_shape, n)[:-2]
    sa, sb = _image_strides(lead_out, lead_a), _image_strides(lead_out, lead_b)
    dims = [(e, f, r) for e, f, r in zip(lead_out, sa, sb) if e > 1]
    merged = []
    for e, f, r in dims:  # outer to inner
        if merged:
            pe, pf, pr = merged[-1]
            # the previous (outer) dim continues this one in both operands: one dim of extent pe * e
            if pf == f * e and pr == r * e:
                merged[-1] = (pe * e, f, r)
                continue
        merged.append((e, f, r))
    if len(merged) > MAX_IMAGE_DIMS:
        raise NotImplementedError(
            f"add: {len(merged)} leading broadcast groups, the broadcast walk walks {MAX_IMAGE_DIMS}"
        )
    merged = [(1, 0, 0)] * (MAX_IMAGE_DIMS - len(merged)) + merged
    extents, a_strides, b_strides = (tuple(g[k] for g in merged) for k in range(3))
    ht = math.ceil(out_shape[-2] / TILE_HW) if n >= 2 else 1
    wt = math.ceil(out_shape[-1] / TILE_HW)
    return math.prod(lead_out), ht, wt, extents, a_strides, b_strides


def image_walk_args(extents, strides):
    """(IMAGE_DIMS, the walk's common runtime args) of a call: the groups of broadcast_geometry() its shapes have
    (the inner ones; the outer padded groups of extent 1 are dropped, at least one is kept), renumbered from 0, as
    img_e1.. (group 0's extent is implied) and <op>_img_s0.. for each operand of `strides`. The kernels load and
    divide by only these (add_broadcast::IMAGE_DIMS, define ADD_IMAGE_DIMS): walking the six padded groups would delay
    the reader's first read."""
    n = max(1, sum(1 for e in extents if e > 1))
    used = slice(MAX_IMAGE_DIMS - n, MAX_IMAGE_DIMS)
    e = extents[used]
    args = {f"img_e{k}": e[k] for k in range(1, n)}
    for op, s in strides.items():  # "a", "b" (and "o", the result's own, for a permuted walk)
        args.update({f"{op}_img_s{k}": s[used][k] for k in range(n)})
    return n, args


def resident_group(extents, a_strides, b_strides):
    """Regime `broadcast_resident_operand` with two FULL operands: (group, operand) whose tiles are held resident
    across images, or None. The group is a leading-dim group of broadcast_geometry() where that operand ("a" or "b")
    has stride 0 and the other does not, the one of largest extent (the most images share one of its tiles). Its
    tile-row segment is then read once per block of up to `extent` images instead of once per image."""
    best = None
    for k, e in enumerate(extents):
        for op, held, other in (("a", a_strides[k], b_strides[k]), ("b", b_strides[k], a_strides[k])):
            if e > 1 and held == 0 and other != 0 and (best is None or e > extents[best[0]]):
                best = (k, op)
    return best


def row_broadcast_geometry(out_shape, full_shape, row_shape):
    """broadcast_geometry() with the full operand first (the over_h binding)."""
    return broadcast_geometry(out_shape, full_shape, row_shape)


def row_chunk_for(num_images, ht, wt, num_cores, compute_threads, page_bytes, b_resident_slices=B_RESIDENT_SLICES):
    """wc for a resident ROW slice, the tiles of one unit (the block extent along w_tiles): the narrowest divisor
    of Wt, a multiple of C, that lets one block cover a cluster's share of the result (ceil(share / Ht) columns),
    so the row operand's slice is read about once per cluster. Divisors only: every slice is wc tiles, so a slice
    never straddles the wrap point of its ring. Capped so the resident ring (b_resident_slices slices) fits one
    ring. None when no divisor of Wt is a multiple of C under the cap."""
    cap = RING_BYTES_CAP // (page_bytes * b_resident_slices)
    candidates = [d for d in range(1, wt + 1) if wt % d == 0 and d % compute_threads == 0 and d <= cap]
    if not candidates:
        return None
    share = math.ceil(num_images * ht * wt / num_cores)
    want = math.ceil(share / ht)
    wider = [d for d in candidates if d >= want]
    return wider[0] if wider else candidates[-1]


def b_row_valid(y):
    """(piece, face) in bytes where a ROW b's tile pages are read as row 0 of faces 0 and 1 alone
    (kernels/add_row_valid.hpp): a row broadcast reads nothing else of the tile. A tile layout of
    16 x 16 faces in a dtype whose row 0 is two byte runs (bfloat16, float32); piece is the face row rounded up to the
    alignment of b's buffer (64 B in DRAM). None, the whole page, for a block format (bfloat8_b, the MX types: rows
    share an exponent or a scale) and any other tile."""
    if y.layout != ttnn.TILE_LAYOUT or y.dtype not in (ttnn.bfloat16, ttnn.float32):
        return None
    tile, face_shape = list(y.tile.tile_shape), list(y.tile.face_shape)
    if tile != [TILE_HW, TILE_HW] or face_shape != [TILE_HW // 2, TILE_HW // 2]:
        return None
    elem = 2 if y.dtype == ttnn.bfloat16 else 4
    align = ttnn.get_l1_alignment() if _in_l1(y) else ttnn.get_dram_alignment()
    row = face_shape[1] * elem
    piece = -(-row // align) * align
    face = face_shape[0] * face_shape[1] * elem
    if piece > face or y.buffer_page_size() != 4 * face:
        return None
    return piece, face


def stream_chunk_for(num_images, ht, wt, num_cores, compute_threads):
    """wc where no ROW slice is resident (the b roles FULL, COL, SCALAR): the divisor of Wt, a multiple of C, that
    gives the busiest cluster the fewest tiles (ceil(units / clusters) * wc), and among those the widest: a COL tile
    is read once per tile-row segment and a SCALAR tile once per block, so wider units read them less often and
    make fewer helper calls. None when no divisor of Wt is a multiple of C."""
    candidates = [d for d in range(1, wt + 1) if wt % d == 0 and d % compute_threads == 0]
    if not candidates:
        return None
    return min(candidates, key=lambda d: (math.ceil(num_images * ht * (wt // d) / num_cores) * d, -d))


def mcast_groups(counts, starts, ht):
    """The multicast of a ROW b's slice (B_MCAST): the size of the groups of clusters that share one block's b slice,
    or None where it does not apply. It applies where every engaged cluster's unit range [start, start + n) lies
    inside one block (one (image, chunk) run of Ht units, so its ring holds one slice and the slice lands in its
    first slots), the clusters sharing a block are equal groups of two or more, and the clusters are in row-major
    order (the order in which ttnn.Mcast partitions the receivers into consecutive groups)."""
    cores = list(counts)
    if [(c.y, c.x) for c in cores] != sorted((c.y, c.x) for c in cores):
        return None
    blocks = []
    for core in cores:
        first, last = starts[core] // ht, (starts[core] + counts[core] - 1) // ht
        if first != last:
            return None
        blocks.append(first)
    sizes = []
    for i, blk in enumerate(blocks):
        if i == 0 or blk != blocks[i - 1]:
            sizes.append(0)
        sizes[-1] += 1
    if len(set(sizes)) != 1 or sizes[0] < 2:
        return None
    return sizes[0]


def _broadcast_artifacts(
    a,
    b,
    out,
    compute_config,
    *,
    core_set,
    threads,
    ring_depth_per_neo,
    sync_tiles,
    chunk_tiles,
    b_resident_slices,
    split_readers,
    b_mcast=B_MCAST,
    activations=NO_ACTIVATIONS,
    resident_images=RESIDENT_IMAGES,
    b_act_once=B_ACT_ONCE,
    write_inflight=None,
):
    out_shape = tuple(out.shape)
    roles = (operand_role(a.shape, out_shape), operand_role(b.shape, out_shape))
    # the larger role on tensor parameter "a" (add commutes)
    swapped = _ROLE_RANK[roles[0]] > _ROLE_RANK[roles[1]]
    x, y = (b, a) if swapped else (a, b)
    a_role, b_role = (roles[1], roles[0]) if swapped else roles
    assert (a_role, b_role) in (
        (ROLE_FULL, ROLE_FULL),
        (ROLE_FULL, ROLE_ROW),
        (ROLE_FULL, ROLE_COL),
        (ROLE_FULL, ROLE_SCALAR),
        (ROLE_COL, ROLE_ROW),
    ), f"add: operand roles {roles} of {list(a.shape)} + {list(b.shape)}"
    num_images, ht, wt, extents, x_s, y_s = broadcast_geometry(out_shape, tuple(x.shape), tuple(y.shape))
    assert out.buffer_num_pages() == num_images * ht * wt == tile_pages(out_shape)
    o_s = tuple(math.prod(extents[k + 1 :]) for k in range(MAX_IMAGE_DIMS))  # the result's own image strides

    num_cores = core_set.num_cores()
    # resident across images (two FULL operands): the operand broadcast over a leading group is bound to "b" and held
    # like a ROW slice; its group goes innermost in the walk, and a block's rows are that group's images
    res_rows = 1
    resident = (
        resident_group(extents, x_s, y_s) if resident_images and (a_role, b_role) == (ROLE_FULL, ROLE_FULL) else None
    )
    total_tiles = num_images * ht * wt
    if resident is not None and total_tiles // num_cores < RESIDENT_MIN_TILES:  # some cluster would hold nothing twice
        if RESIDENT_CONCENTRATE_DRAM and not all(_in_l1(t) for t in (a, b)) and total_tiles >= RESIDENT_MIN_TILES:
            core_set = first_cores(core_set, total_tiles // RESIDENT_MIN_TILES)
            num_cores = core_set.num_cores()
        else:
            resident = None
    if resident is not None:
        g, held = resident
        if held == "a":  # the caller's x is the held one: bind it to "b"
            x, y, x_s, y_s, swapped = y, x, y_s, x_s, not swapped
        perm = [k for k in range(MAX_IMAGE_DIMS) if k != g] + [g]
        extents, x_s, y_s, o_s = (tuple(v[k] for k in perm) for v in (extents, x_s, y_s, o_s))
        res_rows = extents[-1]
    # the compute's role of b: a held segment is a ROW slice to it
    b_kind = ROLE_ROW if resident is not None else b_role
    # rows of a block run over Ht tile-rows, or over the held group's images (res_rows of them)
    rows_axis, row_images = (res_rows, num_images // res_rows * ht) if resident is not None else (ht, num_images)

    def chunk_for(c):
        if b_kind == ROLE_ROW:
            return row_chunk_for(row_images, rows_axis, wt, num_cores, c, y.buffer_page_size(), b_resident_slices)
        return stream_chunk_for(num_images, ht, wt, num_cores, c)

    if threads is None:
        core_tiles = math.ceil(num_images * ht * wt / num_cores)
        threads = thread_plan_for((a, b, out), core_tiles, activations, clusters=min(num_cores, num_images * ht * wt))
        if (
            a_role == ROLE_COL
            and threads == THREAD_PLAN
            and core_tiles >= MIN_TILES_PER_NEO * DEST_EXPAND_THREAD_PLAN[1]
        ):
            threads = DEST_EXPAND_THREAD_PLAN  # the in-DEST expansion is bound by the vector unit
    wc = chunk_tiles or chunk_for(threads[1])
    if wc is None and threads != THREAD_PLAN:  # no column chunk deals evenly over C NEOs: fewer threads
        threads = THREAD_PLAN
        wc = chunk_for(threads[1])
    split_readers = split_readers_for(threads, split_readers)
    validate_thread_plan(threads, split_readers)
    R, C, W = threads
    assert wc is not None and wt % wc == 0 and wc % C == 0, f"add: chunk of {wc} tiles for Wt={wt}, C={C}"
    n_chunks = wt // wc
    num_units = num_images * n_chunks * ht

    engaged, counts, starts = split_tiles(core_set, num_units)
    # B_MCAST: one DRAM read of each shared b slice, multicast to the group that shares it
    # (reader_b is its own kernel: split readers)
    group = (
        mcast_groups(counts, starts, ht)
        if b_mcast and b_kind == ROLE_ROW and resident is None and split_readers
        else None
    )
    # a ROW b's slice read as row 0 of each page (b_row_valid), by reader_b with explicit sync: its own kernel (split
    # readers), the slice a row broadcast (not a segment held across images), not multicast
    b_rv = b_row_valid(y) if b_kind == ROLE_ROW and resident is None and group is None and split_readers else None
    # handshake quantum of the streamed FULL rings and cb_out_tiles: it must divide a NEO's row of a block (wc / C
    # tiles), so a group never spans two rows (the 2D walk blocks inside a row) and the rings stay group-aligned
    sync = math.gcd(sync_tiles, wc // C)
    # the FULL rings filled with explicit sync, polled (walk_stream_reader); their window and cb_out_tiles' by
    # the call's DRAM traffic (walk_window())
    poll_a, poll_b = walk_polled(a_role, b_kind, split_readers)
    read_depth, out_depth, read_window = walk_window(
        a_role, b_kind, poll_a or poll_b, ring_depth_per_neo, max(counts.values()) * wc
    )
    stream_entries = entries_per_neo(read_depth, sync) * C
    out_entries = entries_per_neo(out_depth, sync) * C
    write_inflight = writer_inflight(threads, 1, write_inflight)  # the writer drains one tile a group here
    b_entries = {
        ROLE_FULL: stream_entries,
        ROLE_ROW: b_resident_slices * wc,  # wc / C per NEO per slice, times C NEOs
        ROLE_COL: entries_per_neo(ring_depth_per_neo, sync) * C,  # one tile per NEO per tile-row, streamed
        ROLE_SCALAR: b_resident_slices * C,  # one tile per NEO per block
    }[b_kind]
    # the image walk: the inner extents of the call's leading-dim groups (group 0's is implied) and each operand's
    # image strides (add_broadcast::ImageWalk)
    image_dims, walk = image_walk_args(extents, {"a": x_s, "b": y_s, **({"o": o_s} if resident else {})})
    common = {"Ht": ht, "Wt": wt, "chunk_tiles": wc, "n_chunks": n_chunks, **walk}
    if resident is not None:
        common["res_rows"] = res_rows
    if group is not None:
        common["b_page_bytes"] = y.buffer_page_size()
    roles_ct = {"a_role": int(a_role), "b_role": int(b_kind)}
    # b's list once per resident slice (B_ACT_ONCE): cb_b_act holds one block's activated b tiles per NEO
    b_act = (
        b_act_once
        and b_kind != ROLE_FULL
        and not uses_sfpu_add(x.dtype)
        and not wide_sum(x.dtype, out.dtype)  # cb_b_act is bfloat16: a float32 result keeps b's list per use, in DEST
        and bool(activation_names(activations[1 if swapped else 2]))
    )
    b_act_rings, b_act_defines = [], {}
    if b_act:
        b_act_per_neo = {ROLE_ROW: wc // C, ROLE_SCALAR: 1, ROLE_COL: B_ACT_COL_ROWS}[b_kind]
        b_act_rings = [("cb_b_act", kernel_tile_format(y), b_act_per_neo * C)]
        b_act_defines = {"ADD_B_ACT_ROWS": str(B_ACT_COL_ROWS)}
    spec = _program_spec(
        rings=[
            ("cb_a_tiles", x, stream_entries),
            ("cb_b_tiles", y, b_entries),
            ("cb_out_tiles", out, out_entries),
            *b_act_rings,
        ],
        tensors=(x, y, out),
        threads=threads,
        compute_config=compute_config,
        compute_ct={"sync_tiles": int(sync), **roles_ct},
        dm_rt_names=["num_units", "start_unit"],
        compute_rt_names=["num_units", "start_unit"],
        common_rt_names=list(common),
        defines={
            "ADD_BROADCAST": "1",
            "ADD_MAX_IMAGE_DIMS": str(MAX_IMAGE_DIMS),
            "ADD_IMAGE_DIMS": str(image_dims),
            **({"ADD_RESIDENT_IMAGES": "1"} if resident is not None else {}),
            **({"ADD_WALK_POLL_A": "1"} if poll_a else {}),
            **({"ADD_WALK_POLL_B": "1"} if poll_b else {}),
        },
        compute_defines={**activation_defines(activations, out, swapped), **b_act_defines},
        compute_rings=[name for name, _, _ in b_act_rings],
        engaged=engaged,
        split_readers=split_readers,
        dm_ct={
            **roles_ct,
            "write_inflight": int(write_inflight),
            **walk_read_args(threads, sync, stream_entries, split_readers, poll_a, poll_b, read_window),
            **({"b_rv_piece": b_rv[0], "b_rv_face": b_rv[1]} if b_rv else {}),
        },
        # B_MCAST: reader_b is one thread that fills cb_b_tiles itself (explicit sync); b_row_valid: reader_b
        # gathers each entry's row from two reads (explicit sync); with write_inflight the writer drains cb_out_tiles
        # itself (explicit sync); the polled FULL rings (walk_polled()): their reader fills them itself (explicit sync)
        filled=(("cb_b_tiles",) if group is not None or b_rv or poll_b else ())
        + (("cb_out_tiles",) if write_inflight else ())
        + (("cb_a_tiles",) if poll_a else ()),
        kernel_threads={"reader_b": 1} if group is not None else None,
        kernel_defines=(
            {"reader_b": {"ADD_B_MCAST": "1"}}
            if group is not None
            else {"reader_b": {"ADD_B_ROW_VALID": "1"}}
            if b_rv
            else None
        ),
    )
    args = {"num_units": counts, "start_unit": starts}
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel=k, runtime_arg_values=args, common_runtime_arg_values=common)
            for k in (*reader_kernels(split_readers), "compute", "writer")
        ]
    )
    if group is not None:
        # the first cluster of each group of `group` consecutive engaged clusters sends, the others receive; the
        # receivers signal ready before the sender writes into their ring (handshake)
        mcast = ttnn.Mcast(
            out.device(),
            ttnn.McastConfig(),
            engaged,
            group,
            ttnn.McastFixedSenderConfig(),
            ttnn.McastCoreOrder.RowMajor,
        )
        attach_mcast(mcast, spec, run_args, "b_mcast", ["reader_b"])
    # generic_op is handed [a, b, out]: the parameter "a" is the operand of the larger role, wherever the caller put it
    return spec, run_args, _tensor_indices(b, swapped)
