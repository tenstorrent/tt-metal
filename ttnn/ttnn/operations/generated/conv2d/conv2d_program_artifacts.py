# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts for conv2d, regime WS2D: a weight-stationary 2D cluster grid.

The convolution is the product OUT[M, C_out] = A[M, K] . Wm[K, C_out] + bias, with M = N*H_out*W_out output
positions and K = kH*kW*C_in window values. A (the windows) is never a tensor: each cluster gathers the windows
of its own output tile-rows straight from the input's L1 shards (through the input's accessor, halo included),
its NEOs tilize them, and multiply them by the weight slice the cluster holds resident.

Index space, in tiles: output tile-rows `m_t` (32 positions each), window tiles `k_t` (taps x C_in tiles, tap
major), output channel tiles `n_t`.

  unit    UNIT_TILE_ROWS (M_b) output tile-rows x the cluster's N_b channel tiles x the whole window K_t, owned by
          one NEO: gathered (reader thread t, one ring entry per tap and tile-row), tilized, multiplied in DEST onto
          the bias, in subblocks of N_sub channel tiles, and packed.
  round   C units, one per NEO of a cluster (NEO t takes unit round*C + t). A NEO left without a unit in the last
          round recomputes the round's first unit and the writer stores it again (identical bytes).
  plan    clusters on a g_m x g_n grid (`choose_plan`): cluster (m, n) takes the rounds of M group m
          (rounds_per_group consecutive rounds) and the channel tiles of N group n (N_b = n_t / g_n of them).
          Cluster (m, n) is the (n*g_m + m)-th core of the grid, row-major. M group m's output shard is on the
          cluster of (m, 0).

Thread plan (one host constant, THREAD_PLAN): R gather readers (thread t feeds NEO t), one weight reader, C NEOs,
W writers. Every count reaches the kernels as a compile-time argument; every ring capacity and loop count derives
from the knobs below. No knob is restated as a second literal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import ttnn

from ttnn.operations._op_placement import on_host

KERNEL_DIR = Path(__file__).parent / "kernels"
E = ttnn.experimental

TILE = 32

# --- Quasar's cluster model; Python has no query for it ---
FREE_DM_HARTS = 6  # of 8: DM0 serves the ring interrupts, DM1 the remapper
NEOS = 4
# The largest ring on the compute side: a uint16 extent in 16 B units.
RING_CAP = 1_048_560
# L1 kept back from the unreserved region for the runtime's own use.
L1_RESERVE_BYTES = 65536


@dataclass(frozen=True)
class ThreadPlan:
    readers: int  # gather readers: R == C, thread t feeds NEO t
    weight_readers: int  # fills the resident weight and bias rings (one thread: a matmul operand ring has one producer)
    compute: int  # NEOs
    writers: int


# (R, C, W) = (4, 4, 1) + 1 weight reader = 6 DM harts.
THREAD_PLAN = ThreadPlan(readers=4, weight_readers=1, compute=4, writers=1)

# --- block knobs ---
UNIT_TILE_ROWS = 1  # M_b: output tile-rows per NEO unit
OUT_DEPTH_SUBBLOCKS = 2  # cb_out_tiles depth, in subblocks per NEO: the writer drains one while the NEO packs the next
WINDOW_TILES_DEPTH = 1  # cb_window_tiles depth, in units per NEO
WINDOW_DEPTH_UNITS = 2  # cb_window_rows depth aimed at, in whole windows (units) per NEO, clamped by RING_CAP
# BAND's staging: a gather thread issues its band reads in batches and keeps two batches in flight at most (it waits
# for the batch before the one it has issued). The reads every engaged cluster has in flight at once share
# BAND_STAGE_INFLIGHT (half of the 16,384 queued NoC commands past which the simulator stops); the batch is that
# share, clamped to [BAND_STAGE_BATCH_MIN, BAND_STAGE_BATCH_MAX]. Plan.band_stage_batch derives it.
BAND_STAGE_INFLIGHT = 8192
BAND_STAGE_BATCH_MIN = 8
BAND_STAGE_BATCH_MAX = 256
# A band staged from a height-sharded input is read in reads of at most BAND_READ_BYTES (whole sticks, at least one),
# a thread's share one read after another (conv2d_reader.cpp, CONV2D_BAND_CHUNK), instead of one read a shard piece.
# A core serves the reads it is asked for one after another as they arrive: with one read a piece, the cluster whose
# large reads arrive first holds every core it reads from while the other readers of those cores wait. Short reads
# let the clusters that read the same cores take turns.
BAND_READ_BYTES = 4096
# Plan.band_chunked takes those reads where the bands of all the plan's clusters together are
# BAND_CHUNK_MIN_STAGED_BYTES or more. Under it the staging is over before the order of its reads matters, and the
# reader keeps one read a shard piece.
BAND_CHUNK_MIN_STAGED_BYTES = 2560 * 1024
# What a gather thread on the stateful read path has issued and not landed is bounded: the reads every engaged
# cluster's gather threads have in flight at once share GATHER_INFLIGHT (as the band's staging shares
# BAND_STAGE_INFLIGHT), a thread's share clamped to [GATHER_INFLIGHT_MIN, GATHER_INFLIGHT_MAX]. Plan.gather_inflight
# derives it.
GATHER_INFLIGHT = 8192
GATHER_INFLIGHT_MIN = 8
GATHER_INFLIGHT_MAX = 256
# The gathers whose reader takes the lean issue path (lean_gather below; conv2d_reader.cpp checks the same rule at
# compile time): a per-stick gather's stick must be under LEAN_BAND_STICK_BYTES where it is read from the cluster's
# band, under LEAN_SHARD_STICK_BYTES straight from the input's shards. A gather from the cluster's band takes the path
# for its runs of adjacent sticks too (one read a run), under the same LEAN_BAND_STICK_BYTES.
LEAN_BAND_STICK_BYTES = 2048
LEAN_SHARD_STICK_BYTES = 512
# UNBAND (a TILE input): cb_band_tiles depth, in input tile-rows per NEO in flight between the reader's whole-tile
# reads and the NEO's untilize.
UNBAND_IN_DEPTH = 2
# Regime WMC: the weight slice of an N group is read from DRAM once and multicast down its g_m clusters instead of
# each cluster reading the whole slice itself. WEIGHT_MCAST: the plan rule may take it (g_m > 1).
# WMC_MIN_SLICE_TILES: the least weight slice (K_t x N_b tiles) WMC is taken for: below it the wave's fixed hand-shake
# (a multicast's latency a share, the bias injector's, one DRAM round trip in sequence) costs more than the cluster's
# own read, whatever g_m.
# The wave: the slice is cut into S = clamp(ceil(slice / WMC_SHARE_TILES), 1, g_m) shares, read from DRAM by S evenly
# spaced members at once; the shares go down the injectors in K order, each multicast to the group's rectangles (a
# row-major run of the grid: at most WMC_MAX_RECTS) one after another, a rectangle handed from one injector to the
# next by a semaphore token; a landing value relayed behind each share lets every member push its rings share by
# share, and the compute starts unit 0's product as they land (wmc_progressive). WMC_SHARE_TILES: smaller shares
# start the products sooner, but each hand-over costs a semaphore round trip.
WEIGHT_MCAST = True
WMC_MIN_SLICE_TILES = 16
WMC_SHARE_TILES = 64
# A window of several entries a tile-row (row_entries > 1: a 3x3 on whole channel tiles) cuts its slice in shares of
# WMC_SHARE_TILES_TAPS tiles: with the PIPE wave the first share lands at the group's last rectangle earlier and
# the later ones keep pace with unit 0's products. A 1x1 window keeps WMC_SHARE_TILES (smaller shares slow its wave).
WMC_SHARE_TILES_TAPS = 48
# WMC_SHARE_MIN_TILES: a slice under WMC_SHARE_TILES is cut in TWO shares once each is at least this many tiles: two
# injectors read half the slice each at once (one cluster reads a DRAM stream no faster with more harts or transaction
# ids), and unit 0's product runs on the first half while the second is multicast. More shares are not taken: a
# multicast into a rectangle has a fixed latency before its first byte lands, and two into one rectangle do not
# overlap.
WMC_SHARE_MIN_TILES = 16
# WMC_BIAS_INJECT_MIN_TILES: a group's bias is read once and multicast by its bias injector (Plan.wmc_bias_inject)
# where the members' own reads would put at least this many tiles on the part's DRAM ahead of the wave (g_m x N_b);
# under it every member reads its own bias ahead of its share, which takes less than a multicast's fixed latency.
WMC_BIAS_INJECT_MIN_TILES = 64
WMC_MAX_RECTS = 3
# WMC_DRAM_READERS: the most injectors of a group reading their shares from DRAM at once (rank r >= L waits for rank
# r - L to finish). A few harts saturate the part's DRAM; more reading at once only share it, and share 0, which
# starts the wave, is read late. One at a time leaves the wave bound by a single hart's read.
WMC_DRAM_READERS = 6
# The PIPE wave (Plan.wmc_pipe; kernels/conv2d_weight_reader.cpp, CONV2D_WMC_PIPE): the wave's DRAM reads
# go under its multicasts.
# W_DRAM_HART: one hart's DRAM read of a tile page, relative to W_MM. W_DRAM_HART / W_DRAM_PART harts saturate the
# part's DRAM: a PIPE group's injectors read that many at a time over the N groups (Plan.wmc_dram_readers: 4 / 2
# / 1 for g_n = 1 / 2 / 4 and more), so the first shares land at a hart's full rate and the rest are read under the
# first multicasts.
# WMC_PIPE_MIN_RATIO: the wave is the PIPE wave where the slice is at least this share of what else a cluster's NoC
# interface lands for its products (the plan's band and gather terms). Under it the wave is already hidden behind the
# band and the gather, and an earlier wave only takes their place at the NoC interfaces.
W_DRAM_HART = 1.4
WMC_PIPE_MIN_RATIO = 0.55
# WMC_DRAM_BOUND_RATIO: where the part's DRAM term of Plan.limit is at least this many times every other term (the
# input staged from DRAM saturates it), the slice is ONE share: parallel injectors cannot read faster from a saturated
# DRAM and every extra share adds a hand-over.
WMC_DRAM_BOUND_RATIO = 1.5
# The least cb_window_rows depth (tap blocks per NEO) WS2D runs with: one block, gather and tilize then alternate
# (no overlap); the clamp above gives 2 or more for every C_in up to 63 tiles.
MIN_WINDOW_DEPTH_BLOCKS = 1
# FUSED2: a unit of TWO output tile-rows (M_b = 2) whose product unpacks both tile-rows' window entries straight from
# cb_window_rows (UNPACR_TILIZE into SrcB, as the progressive unit 0 does) and runs the 2 x N_b accumulators of one K
# tile as a snake, so consecutive products share one operand and the fresh side alternates (a cheaper product than
# one whose fresh operand is always on the same side). Every unit of such a plan is fused (no cb_window_tiles ring at
# all); the 2 x N_b accumulators must fit DEST (N_b <= DEST_TILES / 2).
# MB2_FUSED: the plan rule may take it. Its plans are ranked by the same Plan.limit, with two weights of their own:
# W_MM_SNAKE, one tile product of the snake relative to W_MM; W_COPY_FUSED, one gathered window tile of a FUSED2 plan
# (the other plans keep W_COPY). The best plan of each unit (M_b = 1, M_b = 2) is compared with the other's by
# Plan.unit_limit, in which the progressive unit 0 of M_b = 1 is not tilized.
MB2_FUSED = True
W_MM_SNAKE = 0.7
W_COPY_FUSED = 0.6
# MB2_PLACEMENT: "compact", each N group of a WMC plan with g_n > 1 on grid rows of its own (compact_placement);
# "linear", row-major n * g_m + m, which spreads a group's wave over more rows and rectangles.
MB2_PLACEMENT = "compact"
# Where the op puts an input that comes from the host (the op moves such an input to the device itself):
# `host_upload`. HOST_L1_SHARDS: height-sharded into the L1 of the clusters that compute it, M group m's input rows
# dealt over the group's g_n clusters (host_shard_rows, host_input_memory_config); the call then IS regime WS2D
# (UNBAND for a tile-layout input), the input never crosses DRAM and the plan rule's DRAM term holds the weight alone.
# HOST_DRAM: interleaved in DRAM (BAND, or UNBAND from DRAM). planning.plan_of chooses (host_upload_of): the L1 shards
# wherever a plan's L1 fits them (host_l1_budget). The shards go by M group AND N group: with an M group's rows on
# cluster (m, 0) alone, that core's L1 serves the group's g_n clusters and binds the call; dealt evenly over the whole
# grid whatever the plan, a g_n = 1 plan loses its local reads.
HOST_L1_SHARDS = "l1_shards"
HOST_DRAM = "dram"
HOST_UPLOADS = (HOST_L1_SHARDS, HOST_DRAM)
# The one-entry fused unit: FUSED2 for a window of ONE cb_window_rows entry a tile-row (a 1x1 window).
# The unit's two entries (one a tile-row) stay at the front of the NEO's ring for the whole unit, so the unit may run
# several N subblocks over them (2 x N_sub accumulators in DEST a pass, the window re-unpacked from L1 each pass: no
# second gather, no g_n > 1 for a wide output), and the second entry is addressed with the ring's wrap (the pair is
# waited for at once and popped one entry at a time), so an odd number of slots a NEO serves (three 65 KB entries of a
# 1,024-channel 1x1). MB2_ONE_ENTRY: the plan rule may take it. MB2_RESIDENT: the fused unit on a plan without the
# weight multicast (one M group, or a slice under WMC_MIN_SLICE_TILES): the resident slice is waited for once, before
# unit 0's first product (the kernel's share count is 1).
MB2_ONE_ENTRY = True
MB2_RESIDENT = True
# MB2_ONE_ENTRY_DRAM: the one-entry fused unit for a window gathered straight from DRAM (regime BAND's 1x1: one read a
# stick page). Off: the gather binds those calls, and the fused unit's gather (two whole windows a NEO before its first
# product, 65 KB entries in three slots) is the slower one. Plan.limit has no term for a cluster's DRAM gather rate,
# so the rule cannot rank such plans.
MB2_ONE_ENTRY_DRAM = False
# MB2_ONE_ENTRY_DENSE: the one-entry fused unit for DENSE's window (one entry of K_t tiles a tile-row). The kernel takes
# it (the entry is unpacked the same way) and its values are right, but the DENSE gather binds those calls (kH
# transfers a position) and two whole windows a NEO before its first product make them slower. Off.
MB2_ONE_ENTRY_DENSE = False
# W_COPY_REMOTE: one gathered window tile of a one-entry FUSED2 plan whose clusters do not hold their own input rows
# (Plan.gather_own_shard), in the rule's relative weights: a 1x1 window is read straight from the input's shards, and
# from other cores' shards the reads of all clusters share the NoC, so that the fused unit is bound by its gather.
# W_COPY_FUSED is the weight of a tile gathered from the cluster's own L1.
W_COPY_REMOTE = 1.7
# Regime TAPS: the window of a call whose input channels are a multiple of 16 that is not a multiple of 32 (a stick is
# then a whole number of 16-value faces, the unit of the unpacker's row pitch). A tile-row's window is ONE
# cb_window_rows entry, tap-major: the taps' blocks back to back, each the tile-row's 32 sticks back to back at the
# STICK's pitch (C_in values, not padded to a tile), so a run of adjacent positions is one NoC read (DENSE issues one
# read per position and window row) and a tile-row costs one reserve, one barrier and one push, not one a tap. The
# one-entry fused unit (FUSED2) unpacks it with the unpacker's row pitch set to the stick (Geometry.stick_faces): tile
# row r of a tap's last tile column then holds stick r's last 16 values and, behind them, the first 16 of what follows
# it in the entry (stick r + 1; the next tap's first stick; the slack behind the last tap, zeroed once a ring slot),
# which meet zero weight rows: the weight is prepared tap-major with every tap padded to whole tiles (K' = taps x
# ceil32(C_in) rows, row (a*kW + b) * ceil32(C_in) + c; conv2d.prepare_weight). K_t is taps x C_in_t (for a 4x4 window
# on 16 channels, 16 against DENSE's 8): there are more tile products and the window bytes stay the call's own. Every
# unit of a TAPS plan is the fused one (compute_kernel_lib::tilize takes no sub-tile row pitch). TAPS: the plan rule
# may take it (choose_plan enumerates its plans beside DENSE's and ranks them by the same Plan.limit). Under a stride
# along W a tap's positions are not adjacent sticks and TAPS reads stick by stick, kW times DENSE's reads: the rule's
# read term (W_DENSE_READ) then weighs against it.
TAPS = True
FACE = 16  # values a face row: the unit of UNPACR_TILIZE's row pitch (STRIDE_OFFSET_0)
# TAPS_SHARD_BAND: whether a TAPS plan on a height-sharded input (WS2D) stages the cluster's band and gathers its taps'
# runs from it by loopback reads (as every WS2D window larger than one position does), or reads the runs straight from
# the input's shards (no band is staged; the reads are remote wherever the cluster's rows lie in another core's
# shard). From the band is the faster of the two.
TAPS_SHARD_BAND = True
# TAPS_WINDOW_DEPTH_UNITS: cb_window_rows depth of a TAPS plan, in units a NEO (WINDOW_DEPTH_UNITS = 2 for every other
# plan). The reader keeps two entries in flight (an entry is pushed once the next one's reads are issued) and the
# fused unit holds its two entries until its last product: with two units of slots the second entry of unit u + 1 is
# pushed only after the NEO has popped unit u and the reader has issued the first entry of unit u + 2 (16 reads and
# more a TAPS entry), so every unit waits for half a unit's gather. With a third unit of slots the reader runs one
# entry further ahead and the NEO finds its pair.
TAPS_WINDOW_DEPTH_UNITS = 3
# W_DENSE_READ: one NoC read of a gather that reads stick by stick (or window row by window row) instead of in tile-row
# runs, in the plan rule's relative weights (one tile pair = 1), beyond the copy of its bytes. The rule counts it for
# the two forms of a channel count that is not a multiple of 32 only, DENSE and TAPS (Geometry.gather_reads).
W_DENSE_READ = 0.14
# W_TAPS_RUN: one run of a TAPS gather (the NoC read of a tap's adjacent positions: one a tap and tile-row, and one more
# for every image-row end inside the tile-row, Geometry.gather_runs), in the same relative weights, beyond its bytes at
# W_COPY_FUSED.
W_TAPS_RUN = 0.18


def lean_gather(geo: "Geometry", page_pitch: int, from_band: bool) -> bool:
    """Whether the call's gather issues its reads on the reader's lean path (the define CONV2D_LEAN: the API's stateful
    read, own ids, a bounded number in flight):
      - a DENSE gather (one read per position and window row);
      - a gather from the cluster's own band (loopback reads) whose stick is under LEAN_BAND_STICK_BYTES, whether it
        reads stick by stick (a stride along W) or run by run (adjacent sticks, one read a run);
      - a gather straight from the input's shards only where it reads stick by stick (`page_pitch` is not the stick, or
        a stride along W) and its stick is under LEAN_SHARD_STICK_BYTES. Larger sticks read one by one, and the runs
        of a 1x1 window, are slower on the path: those reads meet the weight wave at other clusters' NoC interfaces."""
    if geo.dense:
        return True
    if from_band:
        return geo.stick_bytes < LEAN_BAND_STICK_BYTES
    per_stick = not (page_pitch == geo.stick_bytes and geo.sw == 1)
    return per_stick and geo.stick_bytes < LEAN_SHARD_STICK_BYTES


def k_split_point(geo: "Geometry") -> int:
    """The K tile where a split ring pair is cut: after the first ceil(taps/2) taps (one entry a tile-row, DENSE, a
    1x1 window or TAPS: K_t, no split)."""
    if geo.row_entries == 1:
        return geo.k_t
    return -(-geo.row_entries // 2) * geo.entry_tiles


def k_weight_split(geo: "Geometry", compute: int, m_b: int, n_b: int, fused: bool = False) -> int:
    """K tiles of the low weight ring (`kw_lo`). With the window's K split, the slice splits at the same point (the
    product's two halves pair the two window rings with the two weight rings). Without it, the slice splits on its own
    where K_t x N_b tiles exceed a ring (the whole weight resident in two rings); else one ring."""
    k_lo = k_ring_split(geo, compute, m_b, fused)
    if k_lo < geo.k_t:
        return k_lo
    if geo.k_t * n_b * geo.tile_bytes > RING_CAP:
        return k_split_point(geo)
    return geo.k_t


def k_ring_split(geo: "Geometry", compute: int, m_b: int, fused: bool = False) -> int:
    if fused:  # FUSED2: every unit fused, no cb_window_tiles: nothing to split
        return geo.k_t
    return _k_ring_split(geo, compute, m_b)


def mb2_geometry(geo: "Geometry") -> bool:
    """Whether the call's window can feed the fused two-tile-row unit (FUSED2): not a TILE input (UNBAND's untilize
    aims the packer elsewhere; not built). A window of one entry a tile-row (a 1x1 window, DENSE) can where the
    MB2_ONE_ENTRY knobs allow it."""
    if geo.unband:
        return False
    if geo.row_entries > 1:
        return True
    return (
        MB2_ONE_ENTRY
        and (MB2_ONE_ENTRY_DENSE or not geo.dense)
        and (MB2_ONE_ENTRY_DRAM or geo.source != "dram" or geo.banded)
    )


def mb2_resident(geo: "Geometry") -> bool:
    """Whether the fused unit may run on a plan without the weight multicast (the resident slice waited for once):
    built for one-entry windows."""
    return MB2_RESIDENT and geo.row_entries == 1


def taps_geometry(geo: "Geometry") -> bool:
    """Whether regime TAPS can lay the call's window out: C_in a multiple of 16 that is not a multiple of 32 (the
    stick a whole number of faces; a multiple of 32 is the plain per-tap window already), and not a TILE input (UNBAND's
    band is tile-padded sticks and its unit is never the fused one)."""
    return TAPS and geo.c_in % TILE == FACE and not geo.unband


def _k_ring_split(geo: "Geometry", compute: int, m_b: int) -> int:
    """K tiles of the low window and weight rings (`k_ring_split_tiles`). A round's window (C x M_b x K_t tiles) in
    one ring up to RING_CAP; beyond it the window and the weight slice are each split at a tap boundary into a low
    ring (the first ceil(taps/2) taps) and a high ring (the rest): the whole K still accumulates in DEST in one
    pass, so there are no partial sums. Equal to K_t when one ring holds the window."""
    if compute * m_b * geo.k_t * geo.tile_bytes <= RING_CAP:
        return geo.k_t
    return k_split_point(geo)  # DENSE (one entry a tile-row): K_t, no split


def validate_thread_plan(plan: ThreadPlan):
    c = plan.compute
    if not (
        c in (1, 2, 4)
        and plan.readers == c
        and plan.weight_readers == 1
        and plan.writers >= 1
        and c % plan.writers == 0
        and plan.readers + plan.weight_readers + plan.writers <= FREE_DM_HARTS
    ):
        raise ValueError(
            f"conv2d: thread plan {plan}: need C in (1, 2, 4), R == C, one weight reader, W | C and "
            f"R + 1 + W <= {FREE_DM_HARTS}"
        )


def dest_tiles(fp32_dest_acc_en: bool) -> int:
    """DEST tiles live at once in half sync (double_buffer_dest=True): 4 with a 32-bit accumulator, 8 without."""
    return 4 if fp32_dest_acc_en else 8


@dataclass(frozen=True)
class Geometry:
    """Everything the call fixes, independent of the plan."""

    n: int
    h: int
    w: int
    c_in: int
    c_out: int
    kh: int
    kw: int
    sh: int
    sw: int
    pt: int
    pb: int
    pl: int
    pr: int
    dh: int
    dw: int
    h_out: int
    w_out: int
    tile_bytes: int  # one tile (and one ring entry of 32 sticks x 32 channels) in the input's dtype
    elem_bytes: int
    in_shard_rows: int  # sticks per input shard (S_in): a gather run never crosses one
    in_shard_bytes: int  # the input's bytes on its fullest core (it lives beside the op's rings)
    fp32_dest_acc_en: bool
    has_bias: bool
    # Where the gather's source is: "shard" (height-sharded in L1, read in place: WS2D; also a host input the op puts
    # there, host_upload), "l1" (interleaved in L1) or "dram" (interleaved in DRAM, or a host input the op puts
    # there): BAND.
    source: str = "shard"
    in_pitch: int = 0  # the pitch of consecutive sticks in a shard and in the band (TILE: an untilized row)
    # Regime UNBAND: the input in TILE layout. Its sticks are rows of tiles (channels padded to
    # c_in_t*32); an [N, H, W, C] tensor's tiles pad W, so image row r starts at stick r*in_w_stride.
    tiled: bool = False
    in_w_stride: int = 0  # sticks from one input image row to the next in the source: W, or ceil32(W) (nhwc TILE)
    # Where the op puts an input that comes from the host (HOST_L1_SHARDS or HOST_DRAM); "" for an input on the
    # device. With HOST_L1_SHARDS `source` is "shard" and the shard (in_shard_rows, in_shard_bytes) is the plan's own:
    # choose_plan sizes it for each plan it considers (host_shards_for).
    host_upload: str = ""
    # The cores of a height-sharded input's shards, (x, y) in shard order (shard k holds sticks
    # [k * in_shard_rows, (k + 1) * in_shard_rows)): where a 1x1 window's gather reads from (Plan.gather_own_shard)
    in_shard_cores: tuple = ()
    # ... or the input is still to be placed, by the plan's own M groups (a host input uploaded into L1 shards of the
    # plan's choosing): every cluster then holds its own rows whatever the plan
    in_shards_by_plan: bool = False
    # Regime TAPS: the window one cb_window_rows entry a tile-row, the taps' sticks back to back at the stick's
    # pitch, the weight tap-major with every tap padded to whole tiles (taps_geometry says where it can be;
    # choose_plan sets it on its TAPS plans). False with C_in % 32 != 0: regime DENSE.
    taps_regime: bool = False

    @property
    def banded(self) -> bool:
        """A band of input rows per cluster, under a window larger than one position: each cluster stages the input
        rows its windows read (halo included) once into an L1 band and the gather reads the band (a 1x1 window reads
        every stick at most once, so it is gathered straight from the source). Regime BAND: an input that is not
        sharded in L1. Regime WS2D: a height-sharded input too, its band read from the shards, so the gather's kH*kW
        reads of every stick are loopback reads in the cluster's L1 instead of remote reads from shards far from the
        cluster. Regime UNBAND: any TILE input, whatever its window and
        placement: the band is the cluster's input tile-rows untilized by its NEOs."""
        if self.taps_regime and self.source == "shard" and not TAPS_SHARD_BAND:
            return False  # TAPS: the runs read straight from the input's shards (TAPS_SHARD_BAND)
        return self.unband or self.taps > 1

    @property
    def unband(self) -> bool:
        """Regime UNBAND: the input in TILE layout."""
        return self.tiled

    @property
    def source_sticks(self) -> int:
        """The source's sticks (rows of its pages): N*H*W, or N*H*ceil32(W) for an [N, H, W, C] input in tile layout."""
        return self.n * self.h * (self.in_w_stride or self.w)

    @property
    def m(self) -> int:
        return self.n * self.h_out * self.w_out

    @property
    def m_t(self) -> int:
        return -(-self.m // TILE)

    @property
    def taps(self) -> int:
        return self.kh * self.kw

    @property
    def c_in_t(self) -> int:
        return -(-self.c_in // TILE)

    @property
    def dense(self) -> bool:
        """Regime DENSE: C_in is not a multiple of 32, so a tap's channels do not fill whole tiles.
        A tile-row's window is then one dense im2col block, the taps back to back (K = taps x C_in values a row,
        zero-padded to K_t whole tiles), in place of one block of C_in_t tiles per tap. Not where the call's window is
        laid out by regime TAPS (taps_regime: tap-major at the stick's pitch)."""
        return self.c_in % TILE != 0 and not self.taps_regime

    @property
    def stick_bytes(self) -> int:
        return self.c_in * self.elem_bytes

    @property
    def stick_faces(self) -> int:
        """`window_row_faces`: the pitch of consecutive rows of a cb_window_rows entry, in faces (16 values), as the
        fused unpack reads it: the entry's width (entry_tiles tiles), or with TAPS the stick (C_in / 16; a tap's block
        of 32 sticks is then C_in L1 rows one tile wide)."""
        return self.c_in // FACE if self.taps_regime else self.entry_tiles * TILE // FACE

    @property
    def entry_slack_bytes(self) -> int:
        """TAPS: the bytes behind an entry's last stick that the unpack of its last row reads (tile row 31 of the last
        tap's last tile column ends ceil32(C_in) - C_in values past the entry's taps x 32 sticks): zeroed once a ring
        slot by the reader, so that they are finite (they meet zero weight rows). 0 elsewhere."""
        return (self.c_in_t * TILE - self.c_in) * self.elem_bytes if self.taps_regime else 0

    @property
    def window_tiles(self) -> float:
        """The window bytes the gather moves a tile-row, in tiles: K_t, or with TAPS the sticks themselves
        (taps x C_in values a position: the entries' tile padding is never written)."""
        return self.taps * self.c_in / TILE if self.taps_regime else self.k_t

    @property
    def gather_reads(self) -> int:
        """The NoC reads a tile-row's gather issues stick by stick or window row by window row (the plan rule weighs
        each by W_DENSE_READ), for the two forms of a channel count that is not a multiple of 32; 0 for every other
        window. DENSE: one read per (position, window row), the kW taps of a window row being adjacent sticks; one per
        (position, tap) where they are not back to back in the source (a page pitch that is not the stick, or a
        dilation). TAPS: none where a tap's 32 positions are one run (stride 1 along W, sticks back to back), else one
        per (position, tap)."""
        if self.c_in % TILE == 0:
            return 0
        back_to_back = self.in_pitch == self.stick_bytes
        if self.taps_regime:
            return 0 if back_to_back and self.sw == 1 else TILE * self.taps
        return TILE * (self.kh if back_to_back and self.dw == 1 else self.taps)

    @property
    def gather_runs(self) -> float:
        """TAPS: the runs a tile-row's gather issues where a tap's adjacent positions are one NoC read (the plan rule
        weighs each by W_TAPS_RUN): one a tap, and one more a tap for every image-row end inside the tile-row
        (32 / W_out of them a tile-row on average). 0 where it reads stick by stick instead (gather_reads), and for
        every other form."""
        if not self.taps_regime or self.gather_reads:
            return 0
        return self.taps * (1 + TILE / self.w_out)

    @property
    def k(self) -> int:
        return self.taps * self.c_in

    @property
    def k_t(self) -> int:
        return -(-self.k // TILE) if self.dense else self.taps * self.c_in_t

    @property
    def entry_tiles(self) -> int:
        """`window_block_entries`: the tiles' bytes of one cb_window_rows entry (the tilize block width): one tap of
        one tile-row (C_in_t), or with DENSE the tile-row's whole window (K_t); with TAPS the tile-row's taps x 32
        sticks and the slack behind them, rounded up to whole tiles (a 4x4 window on 16 channels: 9 for 8 tiles of
        values)."""
        if self.taps_regime:
            return -(-(self.taps * TILE * self.stick_bytes + self.entry_slack_bytes) // self.tile_bytes)
        return self.k_t if self.dense else self.c_in_t

    @property
    def row_entries(self) -> int:
        """cb_window_rows entries a tile-row: one a tap, or one with DENSE or TAPS."""
        return 1 if self.dense or self.taps_regime else self.taps

    @property
    def n_t(self) -> int:
        return -(-self.c_out // TILE)


def output_size(h, w, kernel, stride, padding4, dilation):
    top, bottom, left, right = padding4
    return (
        (h + top + bottom - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1,
        (w + left + right - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1,
    )


def geometry_of(
    input_tensor,
    *,
    in_channels,
    out_channels,
    batch_size,
    input_height,
    input_width,
    kernel,
    stride,
    padding4,
    dilation,
    fp32_dest_acc_en,
    has_bias,
    host_upload=HOST_DRAM,
) -> Geometry:
    """`host_upload` is read for a host input only: where the op will put it (HOST_UPLOADS)."""
    h_out, w_out = output_size(input_height, input_width, kernel, stride, padding4, dilation)
    elem = input_tensor.element_size()
    tiled = input_tensor.layout == ttnn.TILE_LAYOUT
    c_in_t = -(-in_channels // TILE)
    # Sticks from one image row to the next: an [N, H, W, C] tensor in tile layout pads W to whole tiles.
    w_stride = (
        -(-input_width // TILE) * TILE
        if tiled
        and len(input_tensor.shape) == 4
        and int(input_tensor.shape[0]) == batch_size
        and int(input_tensor.shape[1]) == input_height
        and (batch_size, input_height) != (1, 1)
        else input_width
    )
    rows = batch_size * input_height * w_stride  # the source's sticks (rows of its pages)
    upload = ""
    if on_host(input_tensor):  # the op puts it on the device before the dispatch: `host_upload` says where
        if host_upload not in HOST_UPLOADS:
            raise ValueError(f"conv2d: host_upload {host_upload!r}; it is one of {HOST_UPLOADS}")
        upload = host_upload
        # HOST_L1_SHARDS: height-sharded in L1 (the shard is the plan's: host_shards_for); HOST_DRAM: interleaved in
        # DRAM
        source, shard = ("shard" if upload == HOST_L1_SHARDS else "dram"), None
        align = ttnn.get_l1_alignment() if upload == HOST_L1_SHARDS else ttnn.get_dram_alignment()
        pitch = -(-in_channels * elem // align) * align
    else:
        config = input_tensor.memory_config()
        shard = config.shard_spec if config.is_sharded() else None
        source = "shard" if shard is not None else ("l1" if config.buffer_type == ttnn.BufferType.L1 else "dram")
        pitch = 0 if tiled else int(input_tensor.buffer_aligned_page_size())
    if tiled:  # the band's pitch: a stick untilized is a row of c_in_t tiles
        pitch = c_in_t * TILE * elem
    page_bytes = ttnn.tile_size(input_tensor.dtype) if tiled else pitch
    pages = -(-rows // TILE) * c_in_t if tiled else rows
    shard_rows = int(shard.shape[0]) if shard is not None else (rows if upload == HOST_L1_SHARDS else 1)
    shard_cores = ()
    if shard is not None:
        in_shard_bytes = shard_rows * int(shard.shape[1]) * elem
        shard_cores = tuple(
            (c.x, c.y)
            for c in ttnn.corerange_to_cores(shard.grid, None, shard.orientation == ttnn.ShardOrientation.ROW_MAJOR)
        )
    elif source == "l1":  # interleaved in L1: pages dealt round-robin over the cores' banks
        grid = input_tensor.device().compute_with_storage_grid_size()
        in_shard_bytes = -(-pages // (grid.x * grid.y)) * page_bytes
    else:
        in_shard_bytes = 0
    geo = Geometry(
        n=batch_size,
        h=input_height,
        w=input_width,
        c_in=in_channels,
        c_out=out_channels,
        kh=kernel[0],
        kw=kernel[1],
        sh=stride[0],
        sw=stride[1],
        pt=padding4[0],
        pb=padding4[1],
        pl=padding4[2],
        pr=padding4[3],
        dh=dilation[0],
        dw=dilation[1],
        h_out=h_out,
        w_out=w_out,
        tile_bytes=ttnn.tile_size(input_tensor.dtype),
        elem_bytes=elem,
        in_shard_rows=min(shard_rows, rows),
        in_shard_bytes=in_shard_bytes,
        fp32_dest_acc_en=bool(fp32_dest_acc_en),
        has_bias=bool(has_bias),
        source=source,
        in_pitch=pitch,
        tiled=tiled,
        in_w_stride=w_stride,
        host_upload=upload,
        in_shard_cores=shard_cores,
        # a host input headed for L1 is sharded by the plan's own M groups (host_input_memory_config)
        in_shards_by_plan=upload == HOST_L1_SHARDS,
    )
    # A host input headed for L1 is one shard of all its rows here; choose_plan sizes the shards for each plan
    return host_shards_for(geo, geo.m)


def host_shard_rows(geo: Geometry, out_shard_rows: int, g_n: int) -> int:
    """The sticks of one input shard of a host input the op puts in L1 (HOST_L1_SHARDS), for a plan whose M
    groups are `out_shard_rows` output positions each, on `g_n` clusters each. Output position p reads around input
    stick p * sticks / M (exactly p for a window that keeps the image's size, 4p for a stride of 2 on even sizes), so
    an M group's positions read `out_shard_rows * sticks / M` consecutive sticks (and their halo): those are dealt
    evenly to the group's g_n clusters, a shard each. With g_n = 1 a cluster's 1x1 gather and most of its band are reads
    of its own L1; with more, a cluster reads 1 / g_n of them from its own L1 and no core serves more than its own
    shard to each of the group's other clusters. A tile-layout input is sharded in whole tile-rows."""
    sticks = geo.source_sticks
    group = -(-out_shard_rows * sticks // geo.m)
    rows = min(sticks, -(-group // g_n))
    return -(-rows // TILE) * TILE if geo.tiled else rows


def host_shard_count(geo: Geometry) -> int:
    """The shards of a host input put in L1 (a tile-layout tensor holds whole tile-rows)."""
    sticks = -(-geo.source_sticks // TILE) * TILE if geo.tiled else geo.source_sticks
    return -(-sticks // geo.in_shard_rows)


def host_shards_for(geo: Geometry, out_shard_rows: int, g_n: int = 1) -> Geometry:
    """`geo` with the input shard of a plan whose M groups are `out_shard_rows` positions on `g_n` clusters
    each (host_shard_rows); `geo` itself for any other input. The shard's bytes are what it takes of a core's L1: its
    pages at their aligned pitch (a tile-layout input: its tile-rows of C_in_t tiles)."""
    if geo.host_upload != HOST_L1_SHARDS:
        return geo
    rows = host_shard_rows(geo, out_shard_rows, g_n)
    shard_bytes = rows // TILE * geo.c_in_t * geo.tile_bytes if geo.tiled else rows * geo.in_pitch
    return replace(geo, in_shard_rows=rows, in_shard_bytes=shard_bytes)


def band_range(geo: Geometry, row_lo: int, row_hi: int):
    """(first stick, sticks) of the band of output tile-rows [row_lo, row_hi): the whole input rows, of every image
    the rows touch, that their windows read (halo included), as one contiguous range of the source's sticks. For a
    TILE input (UNBAND) the range is rounded out to whole tile-rows of the source."""
    p_lo, p_hi = row_lo * TILE, min(row_hi * TILE, geo.m) - 1
    if p_hi < p_lo:
        return 0, 0

    def input_row(p, last):
        img, rem = divmod(p, geo.h_out * geo.w_out)
        ii = (rem // geo.w_out) * geo.sh - geo.pt + (geo.dh * (geo.kh - 1) if last else 0)
        return img * geo.h + min(max(ii, 0), geo.h - 1)

    r0 = input_row(p_lo, False)
    r1 = max(input_row(p_hi, True), r0)
    stride = geo.in_w_stride or geo.w
    first, end = r0 * stride, (r1 + 1) * stride
    if geo.unband:
        first, end = first // TILE * TILE, -(-end // TILE) * TILE
    return first, end - first


# --- relative weights of the plan rule ---
# Per tile (2 KiB) of each kind of work, relative to one matmul tile pair on one NEO (W_MM): a tile tilized
# (W_TILIZE), copied in L1 (W_COPY), read from DRAM by one cluster (W_DRAM_CLUSTER), and read through the part's DRAM,
# which all the clusters share (W_DRAM_PART).
W_MM = 1.0
W_TILIZE = 1.0
W_COPY = 1.0
W_DRAM_CLUSTER = 1.0
W_DRAM_PART = 0.375
# W_MCAST_ROW: the wave's delivery of a slice that spans two weight rings (k_weight_split), per slice tile and per
# grid row the group's wave-fed members span: a multicast stream into a rectangle of r rows takes about r times as
# long as into one row.
W_MCAST_ROW = 0.375
# WMC_SELF_MAX: the most members a trailing rectangle may have, alone in its grid rows, to stay outside the wave's
# multicasts and pull the slice from a wave member itself, where the wave's delivery binds the plan
# (Plan.wmc_self_tail).
WMC_SELF_MAX = 1
# WMC_PAD_MAX_FRACTION: a group whose members are not one rectangle of the grid is closed into its bounding box with
# idle cores (pads: program cores with no rounds that reserve the same rings and only receive), so that every share
# goes out as ONE multicast into one rectangle, from the member of least reach (wmc_pad_groups). A multicast is slower
# the further its rectangle reaches from the injector (the most NoC hops to a destination), whatever its number of
# destinations; a second rectangle costs a second serial multicast a share, and a member that pulls the slice by
# unicast takes it more slowly than a multicast delivers it. Pads only where the box holds no member of another group
# (a multicast there would overwrite that group's slice) and its pads are at most WMC_PAD_MAX_FRACTION of the group
# (a larger share of pads gains nothing).
WMC_PAD_MAX_FRACTION = 0.3


@dataclass(frozen=True)
class Plan:
    geo: Geometry
    threads: ThreadPlan
    g_m: int
    g_n: int
    rounds_per_group: int
    m_b: int
    out_dram: bool = False  # the output interleaved in DRAM, else height-sharded in L1 (one shard per M group)
    weight_mcast: bool = False  # WMC: the weight slice multicast down the M groups (only with g_m > 1)
    grid_x: int = 0  # the grid's width (for the rows a group's wave spans); 0: unknown, the rule leaves that term out

    @property
    def C(self) -> int:
        return self.threads.compute

    @property
    def n_b(self) -> int:
        return self.geo.n_t // self.g_n

    @property
    def num_rounds(self) -> int:  # R_m
        return -(-self.geo.m_t // (self.C * self.m_b))

    @property
    def mb2(self) -> bool:
        """FUSED2: the fused two-tile-row unit (every unit unpacks its window from cb_window_rows, snake product):
        two tile-rows a unit, the weight multicast (unit 0 progressive), several entries a tile-row and the unit's
        2 x N_b accumulators in DEST. Another plan of two tile-rows (a test pins one) tilizes its window instead.
        A window of one entry a tile-row takes the unit too (mb2_geometry), with or without the multicast
        (mb2_resident), its N_b channel tiles in subblocks of N_sub <= DEST / 2 (n_sub)."""
        g = self.geo
        if not (self.m_b == 2 and mb2_geometry(g) and (self.wmc or mb2_resident(g))):
            return False
        # the unit's two entries of a tap side by side in this NEO's slots of cb_window_rows
        if RING_CAP // (self.C * g.entry_tiles * g.tile_bytes) < self.m_b:
            return False
        # a one-entry window stays resident over the unit, so the unit runs N_b / N_sub subblocks
        if g.row_entries == 1:
            return True
        return 2 * self.n_b <= dest_tiles(g.fp32_dest_acc_en)

    @property
    def n_sub(self) -> int:
        cap = dest_tiles(self.geo.fp32_dest_acc_en) // (self.m_b if self.mb2 else 1)
        return max(d for d in range(1, self.n_b + 1) if self.n_b % d == 0 and d <= cap)

    @property
    def clusters(self) -> int:
        return self.g_m * self.g_n

    @property
    def wmc(self) -> bool:
        """Regime WMC: the weight slice multicast down the g_m clusters of an N group."""
        return self.weight_mcast and self.g_m > 1 and self.geo.k_t * self.n_b >= WMC_MIN_SLICE_TILES

    @property
    def wmc_dram_bound(self) -> bool:
        """The part's DRAM binds the plan: its term of `limit` is at least WMC_DRAM_BOUND_RATIO times every other (the
        input staged from DRAM saturates it)."""
        terms = self.limit_terms()
        part = terms.pop("part")
        return part >= WMC_DRAM_BOUND_RATIO * max(terms.values())

    @property
    def wmc_dram_readers(self) -> int:
        """The injectors of a group that read their shares from DRAM at once in the PIPE wave: the
        harts that saturate the part's DRAM (W_DRAM_HART / W_DRAM_PART), dealt over the N groups, at least one."""
        return max(1, round(W_DRAM_HART / W_DRAM_PART / self.g_n))

    @property
    def wmc_pipe(self) -> bool:
        """Whether the wave's DRAM reads go under its multicasts (the weight reader's CONV2D_WMC_PIPE path): where the
        slice is at least WMC_PIPE_MIN_RATIO of what else a cluster's NoC interface lands for its products (the plan's
        band and gather terms)."""
        if not self.wmc:
            return False
        terms = self.limit_terms()
        return terms["weight"] >= WMC_PIPE_MIN_RATIO * (terms["stage"] + terms["gather"])

    @property
    def wmc_bias_inject(self) -> bool:
        """Whether a WMC group gets its bias from one bias injector (read once, multicast, a flag behind it) instead of
        every member reading its own ahead of its share: where the members' own reads would put
        WMC_BIAS_INJECT_MIN_TILES tiles or more on the part's DRAM (g_m x N_b), and not in a plan bound by the part's
        DRAM (wmc_dram_bound: its members stage their bands from DRAM, and a weight read issued a DRAM round trip
        earlier takes the cluster's DRAM stream from the staging its first unit waits for)."""
        return (
            self.wmc
            and self.geo.has_bias
            and not self.wmc_dram_bound
            and self.g_m * self.n_b >= WMC_BIAS_INJECT_MIN_TILES
        )

    @property
    def wmc_shares(self) -> int:
        """WMC: the shares the slice is cut into, one per injector (evenly spaced over the group): one where the part's
        DRAM binds the plan by WMC_DRAM_BOUND_RATIO, else one per WMC_SHARE_TILES tiles of the slice, two for a smaller
        slice of 2 x WMC_SHARE_MIN_TILES or more, at most g_m."""
        if not self.wmc:
            return 0
        # Not for a slice in two rings on its own with one round a group: the single unit's product overlaps the
        # slice's arrival share by share, and one share leaves nothing to overlap.
        one_unit_split = self.kw_hi > 0 and self.k_hi == 0 and self.rounds_per_group == 1
        if self.wmc_dram_bound and not one_unit_split:
            return 1
        tiles = self.geo.k_t * self.n_b
        per = WMC_SHARE_TILES_TAPS if self.geo.row_entries > 1 else WMC_SHARE_TILES
        return max(1, min(self.g_m, max(-(-tiles // per), min(2, tiles // WMC_SHARE_MIN_TILES))))

    @property
    def window_depth_blocks(self) -> int:
        """cb_window_rows entries per NEO: WINDOW_DEPTH_UNITS whole windows, clamped by the ring cap."""
        g = self.geo
        cap = RING_CAP // (self.C * g.entry_tiles * g.tile_bytes)
        units = TAPS_WINDOW_DEPTH_UNITS if g.taps_regime else WINDOW_DEPTH_UNITS
        depth = min(units * g.row_entries * self.m_b, cap)
        # FUSED2: the unit takes its entries a tap at a time, M_b of them (one per tile-row) side by side: a whole
        # number of such pairs a NEO, so a pair never wraps around the ring. The one-entry unit addresses its second
        # entry with the ring's wrap, so any depth of two or more serves.
        return depth - depth % self.m_b if self.mb2 and g.row_entries > 1 else depth

    @property
    def gather_inflight(self) -> int:
        """Reads a gather thread keeps in flight on one transaction id (conv2d_reader.cpp, bound_reads): a thread has
        two ids in flight where it has three ring slots or more."""
        ids = 2 if self.window_depth_blocks >= 3 else 1
        share = GATHER_INFLIGHT // (self.threads.readers * self.clusters * ids)
        return max(GATHER_INFLIGHT_MIN, min(GATHER_INFLIGHT_MAX, share))

    # Ring capacities, in entries. A STRIDED ring on the compute side is counted per NEO x C; an ALL ring once.
    @property
    def window_rows_entries(self) -> int:
        return self.window_depth_blocks * self.C

    @property
    def k_lo(self) -> int:  # k_ring_split_tiles: K tiles of the low window and weight rings
        return k_ring_split(self.geo, self.C, self.m_b, self.mb2)

    @property
    def k_hi(self) -> int:  # K tiles of the high rings (0: one ring of each)
        return self.geo.k_t - self.k_lo

    @property
    def kw_lo(self) -> int:  # K tiles of the low weight ring (k_weight_split)
        return k_weight_split(self.geo, self.C, self.m_b, self.n_b, self.mb2)

    @property
    def kw_hi(self) -> int:  # K tiles of the high weight ring (0: one ring)
        return self.geo.k_t - self.kw_lo

    @property
    def window_tiles_entries(self) -> int:
        if self.mb2:  # FUSED2: no tilized window: every unit unpacks cb_window_rows itself
            return 0
        return WINDOW_TILES_DEPTH * self.m_b * self.k_lo * self.C

    @property
    def window_tiles_hi_entries(self) -> int:
        return WINDOW_TILES_DEPTH * self.m_b * self.k_hi * self.C

    @property
    def weight_entries(self) -> int:
        return self.kw_lo * self.n_b

    @property
    def weight_hi_entries(self) -> int:
        return self.kw_hi * self.n_b

    @property
    def bias_entries(self) -> int:
        return self.n_b

    @property
    def out_entries(self) -> int:
        # FUSED2: the fused unit packs its M_b x N_b accumulators at once (one subblock of M_b tile-rows)
        return OUT_DEPTH_SUBBLOCKS * (self.m_b if self.mb2 else 1) * self.n_sub * self.C

    @property
    def out_in_place(self) -> bool:
        """The NEOs pack the output straight into the cluster's own output shard (cb_out_tiles is borrowed from it):
        the output in L1, one N group (cluster m holds M group m's shard) and one writer hart. No ring-to-shard copy
        then."""
        return not self.out_dram and self.g_n == 1 and self.threads.writers == 1

    @property
    def out_shadow(self) -> bool:
        """With several N groups, the output in L1 and one writer hart, cb_out_tiles is borrowed from the output on
        every cluster, a block = one unit across the whole C_out: N group 0's NEOs pack their columns in place into M
        group m's shard on (m, 0), the other groups' NEOs at the same offsets of their own L1 (the output's lockstep
        allocation, unused there), from where their writer stores them into the shard. Only the other groups'
        (g_n - 1) / g_n of the output is copied. Inexpressible where M group m's shard is larger than one ring
        (RING_CAP): such a plan keeps a ring of its own and the writer that stores it subblock by subblock (or the
        STRIDED path)."""
        return (
            not self.out_dram
            and self.g_n > 1
            and self.threads.writers == 1
            and self.out_shard_rows // TILE * self.geo.n_t * self.geo.tile_bytes <= RING_CAP
        )

    @property
    def out_shard_rows(self) -> int:
        return self.rounds_per_group * self.C * self.m_b * TILE

    def group_rounds(self, m: int):
        """(first round, rounds) of M group m."""
        first = m * self.rounds_per_group
        return first, max(0, min(self.rounds_per_group, self.num_rounds - first))

    def band_of(self, m: int):
        """(first stick, sticks) of M group m's band (BAND), or (0, 0) without one."""
        first, rounds = self.group_rounds(m)
        if not self.geo.banded or rounds == 0:
            return 0, 0
        unit_rows = self.C * self.m_b
        return band_range(self.geo, first * unit_rows, min((first + rounds) * unit_rows, self.geo.m_t))

    @property
    def band_sticks(self) -> int:
        """The largest band of the plan, in sticks: the scratchpad every engaged cluster allocates."""
        return max((self.band_of(m)[1] for m in range(self.g_m)), default=0)

    def band_rows_of(self, m: int) -> int:
        """UNBAND: the band's tile-rows each NEO of M group m untilizes (NEO t takes tile-rows t, t + C, ...; the
        band rounded up to whole rounds of C, the extra slots holding a repeat of its last tile-row)."""
        return -(-self.band_of(m)[1] // (TILE * self.C)) if self.geo.unband else 0

    @property
    def band_rows_per_neo(self) -> int:
        """UNBAND: cb_band_rows blocks per NEO, the plan's largest band."""
        return max((self.band_rows_of(m) for m in range(self.g_m)), default=0)

    @property
    def band_rows_entries(self) -> int:
        """UNBAND: cb_band_rows tiles, the whole band resident (every gather may read any of its rows)."""
        return self.band_rows_per_neo * self.C * self.geo.c_in_t

    @property
    def band_tiles_entries(self) -> int:
        """UNBAND: cb_band_tiles tiles, UNBAND_IN_DEPTH tile-rows per NEO."""
        return UNBAND_IN_DEPTH * self.C * self.geo.c_in_t if self.geo.unband else 0

    @property
    def band_stage_batch(self) -> int:
        """Band sticks a gather thread reads per batch (two batches in flight a thread)."""
        share = BAND_STAGE_INFLIGHT // (2 * self.threads.readers * self.clusters)
        return max(BAND_STAGE_BATCH_MIN, min(BAND_STAGE_BATCH_MAX, share))

    @property
    def band_bytes(self) -> int:
        """BAND's scratchpad (UNBAND's band is the ring cb_band_rows, counted in ring_bytes)."""
        return 0 if self.geo.unband else self.band_sticks * self.geo.in_pitch

    @property
    def band_staged_bytes(self) -> int:
        """The bytes the plan's clusters stage into their bands, all together."""
        return self.g_n * sum(self.band_of(m)[1] for m in range(self.g_m)) * self.geo.in_pitch

    @property
    def band_chunked(self) -> bool:
        """Whether a band staged from a height-sharded input is read in reads of BAND_READ_BYTES (the reader's
        CONV2D_BAND_CHUNK): where the sticks of a shard lie back to back and the plan stages
        BAND_CHUNK_MIN_STAGED_BYTES or more."""
        g = self.geo
        return (
            g.banded
            and not g.unband
            and g.source == "shard"
            and g.in_pitch == g.stick_bytes
            and self.band_staged_bytes >= BAND_CHUNK_MIN_STAGED_BYTES
        )

    def ring_bytes(self) -> int:
        g = self.geo
        return self.window_rows_entries * g.entry_tiles * g.tile_bytes + g.tile_bytes * (
            self.window_tiles_entries
            + self.window_tiles_hi_entries
            + self.weight_entries
            + self.weight_hi_entries
            + (self.bias_entries if g.has_bias else 0)
            + self.out_entries
            + self.band_rows_entries
            + self.band_tiles_entries
        )

    def footprint_bytes(self) -> int:
        """Per engaged core, the worst case: the rings, the band, the input's fullest shard, an output shard."""
        g = self.geo
        out_shard = 0 if self.out_dram else self.out_shard_rows * g.n_t * TILE * g.elem_bytes
        return self.ring_bytes() + self.band_bytes + g.in_shard_bytes + out_shard

    @property
    def rounds_rotated(self) -> bool:
        """Whether the clusters of an M group take its rounds in rotated orders (round_rot): for a gather straight from
        the source (a 1x1 window: no band) on a plan of several N groups and several rounds a group. An M group's
        tile-rows lie in its shards in order (host_shard_rows: dealt over the group's g_n clusters), so with every
        cluster on the group's first round first, that round's reads all go to the shards of its rows and the next
        round's to the others. Rotated, the clusters of a group read every slot from all of its shards evenly. And a
        NEO with no unit in a round gathers nothing (CONV2D_PAD_SKIP; see create_program_artifacts). Only from an
        input's L1 shards: an input interleaved in DRAM (or L1) has every round's pages on every bank, nothing to
        spread."""
        g = self.geo
        return self.g_n > 1 and self.rounds_per_group > 1 and not g.banded and not g.unband and g.source == "shard"

    def round_rot(self, n: int, rounds: int) -> int:
        """The round cluster (m, n) of a group of `rounds` rounds starts at (rounds_rotated): n mod rounds where the
        group has as many N groups as rounds or more (the clusters' first rounds spread over the rounds, as many on
        each where rounds divides g_n), else n * rounds // g_n (the first rounds as far apart as the shards)."""
        if not self.rounds_rotated or rounds <= 1:
            return 0
        return n % rounds if self.g_n >= rounds else n * rounds // self.g_n

    @property
    def gather_own_shard(self) -> bool:
        """Whether the plan's clusters gather their windows from L1 of their own: from the band (a banded window), or,
        for a 1x1 window read straight from a height-sharded input, from the shard on the cluster's own core for at
        least half of the sticks (cluster (m, 0) is core m, row-major; the clusters of the other N groups read the
        same rows from afar). An input the op's own output shards feed (one shard per M group, the same rounds a
        group) and a host input uploaded by the plan's M groups are such inputs; an input sharded evenly over the grid
        is not."""
        g = self.geo
        if g.banded or g.in_shards_by_plan:
            return True
        if g.source != "shard" or not g.in_shard_cores or not self.grid_x:
            return False
        own = total = 0
        unit_rows = self.C * self.m_b
        for m in range(self.g_m):
            first, rounds = self.group_rounds(m)
            lo, count = band_range(g, first * unit_rows, min((first + rounds) * unit_rows, g.m_t))
            total += count * self.g_n
            core = (m % self.grid_x, m // self.grid_x)
            for k, at in enumerate(g.in_shard_cores):
                if at == core:
                    own += max(0, min(lo + count, (k + 1) * g.in_shard_rows) - max(lo, k * g.in_shard_rows))
        return total > 0 and 2 * own >= total

    def limit(self) -> float:
        """What the plan rule ranks plans by: the largest of the plan's terms (limit_terms), in relative weights."""
        return max(self.limit_terms().values())

    def unit_limit(self) -> float:
        """`limit` as the choice between the units takes it (the best M_b = 1 plan against the best FUSED2 plan,
        choose_plan): the progressive unit 0 of a fused_tilize plan is not tilized, so its tilize leaves the engine
        term. The ranking within a unit keeps `limit`: with the tilize out of every engine term the ties among
        one-tile-row plans go to fewer clusters, which is slower for single-image calls."""
        terms = self.limit_terms()
        if fused_tilize(self):
            terms["engine"] -= self.m_b * self.geo.k_t * W_TILIZE
        return max(terms.values())

    def limit_terms(self) -> dict:
        """The terms of `limit`, by name: engine, gather, weight, stage, part (and deliver, for a wave over rows)."""
        g = self.geo
        # UNBAND: a NEO untilizes its share of the band before its first unit.
        untilize = self.band_rows_per_neo * g.c_in_t * W_TILIZE
        if self.mb2:  # FUSED2: the snake product, no tilize (every unit fused)
            engine = self.rounds_per_group * self.m_b * g.k_t * self.n_b * W_MM_SNAKE
        else:
            engine = self.rounds_per_group * self.m_b * g.k_t * (self.n_b * W_MM + W_TILIZE) + untilize
        w_copy = W_COPY
        if self.mb2:
            # a one-entry window read from other cores' shards (see W_COPY_REMOTE)
            remote = g.row_entries == 1 and not self.gather_own_shard
            w_copy = W_COPY_REMOTE if remote else W_COPY_FUSED
        # The window bytes the gather moves (Geometry.window_tiles: K_t, or TAPS' sticks) ...
        gather = self.rounds_per_group * self.C * self.m_b * (g.window_tiles if g.taps_regime else g.k_t) * w_copy
        # ... and, for the two forms of a channel count that is not a multiple of 32, what its NoC reads cost beyond
        # the bytes: the reads issued stick by stick or window row by window row (Geometry.gather_reads, W_DENSE_READ)
        # and TAPS' runs (Geometry.gather_runs, W_TAPS_RUN). No such term for any other window.
        if g.gather_reads or g.gather_runs:
            gather += (
                self.rounds_per_group * self.C * self.m_b * (g.gather_reads * W_DENSE_READ + g.gather_runs * W_TAPS_RUN)
            )
        weight = g.k_t * self.n_b * W_DRAM_CLUSTER
        # BAND / UNBAND: the busiest cluster stages its band; every N group reads the input from its source once more.
        stage = self.band_sticks * g.in_pitch / g.tile_bytes * W_DRAM_CLUSTER
        if g.source != "dram":
            source_tiles = 0
        elif g.banded:
            source_tiles = sum(self.band_of(m)[1] for m in range(self.g_m)) * g.in_pitch / g.tile_bytes
        else:  # a 1x1 window gathered straight from DRAM: each window stick read once
            source_tiles = self.num_rounds * self.C * self.m_b * g.k_t
        # The weight crosses the part's DRAM once per M group, or once with WMC.
        part = ((1 if self.wmc else self.g_m) * g.k_t * g.n_t + self.g_n * source_tiles) * W_DRAM_PART
        terms = {"engine": engine, "gather": gather, "weight": weight, "stage": stage, "part": part}
        rows = self.wave_rows()
        if rows:
            # A slice in two rings reaches each member through the wave at W_MCAST_ROW a tile a row.
            terms["deliver"] = g.k_t * self.n_b * rows * W_MCAST_ROW
            # A member outside the wave's multicasts (wmc_self_tail) adds the slice to the part's DRAM term once
            # more. It pulls the slice from a wave member, L1 to L1, and reads no DRAM itself: the term is the
            # rule's weight for that pull.
            if self.wmc_self_tail:
                terms["part"] += g.k_t * self.n_b * W_DRAM_PART
        return terms

    def group_rows(self, self_tail: bool):
        """The most grid rows an N group's wave-fed members span (with self_tail, the rows of the trailing rectangles
        that pull their slice themselves left out)."""
        most = 0
        for n in range(self.g_n):
            rects = wmc_group_rects(n * self.g_m, self.g_m, self.grid_x)
            selfs = wmc_tail_rects(rects) if self_tail else []
            rows = {y for i, r in enumerate(rects) if i not in selfs for y in range(r[1], r[3] + 1)}
            most = max(most, len(rows))
        return most

    def wave_rows(self) -> int:
        """The rows the wave spans, where the plan's slice spans two weight rings on its own (the window in one), else
        0 (limit_terms then has no delivery term)."""
        if not (self.wmc and self.grid_x and self.kw_hi > 0 and self.k_hi == 0):
            return 0
        return self.group_rows(self.wmc_self_tail)

    @property
    def wmc_self_members(self) -> int:
        """The members, over all N groups, that pull their slice themselves (Plan.wmc_self_tail)."""
        if not (self.wmc and self.grid_x and self.wmc_self_tail):
            return 0
        size = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
        count = 0
        padded = wmc_pad_groups(self, [(i % self.grid_x, i // self.grid_x) for i in range(self.clusters)])
        for n in range(self.g_n):
            if n in padded:  # closed into one rectangle with pads: no member pulls
                continue
            rects = wmc_group_rects(n * self.g_m, self.g_m, self.grid_x)
            count += sum(size(rects[i]) for i in wmc_tail_rects(rects))
        return count

    @property
    def wmc_self_tail(self) -> bool:
        """Whether the trailing rectangles of at most WMC_SELF_MAX members, alone in their rows, stay outside the wave's
        multicasts and pull the slice from a wave member themselves: where the wave's delivery over all the group's
        rows would bind the plan (exceed its engine term)."""
        if not (self.wmc and self.grid_x and self.kw_hi > 0 and self.k_hi == 0):
            return False
        g = self.geo
        engine = self.rounds_per_group * self.m_b * g.k_t * (self.n_b * W_MM + W_TILIZE)
        full = g.k_t * self.n_b * self.group_rows(False) * W_MCAST_ROW
        return full > engine and self.group_rows(True) < self.group_rows(False)

    def knobs(self) -> dict:
        """The plan described as a dict: its parameters by name."""
        return {
            "unit_tile_rows": self.m_b,
            "n_block_tiles": self.n_b,
            "k_block_tiles": self.geo.k_t,
            "k_ring_split_tiles": self.k_lo,
            "k_weight_split_tiles": self.kw_lo,
            "window_block_entries": self.geo.entry_tiles,
            "n_subblock_tiles": self.n_sub,
            # the pitch of an entry's rows as the fused unpack reads it, in faces (TAPS: the stick)
            "window_row_faces": self.geo.stick_faces,
            "g_m": self.g_m,
            "g_n": self.g_n,
            "rounds_per_group": self.rounds_per_group,
            "WINDOW_DEPTH_BLOCKS": self.window_depth_blocks,
            "OUT_DEPTH_SUBBLOCKS": OUT_DEPTH_SUBBLOCKS,
            "thread_plan": [self.threads.readers, self.C, self.threads.writers, self.threads.weight_readers],
            "band_sticks": self.band_sticks,
            "band_stage_batch": self.band_stage_batch,
            "out_dram": self.out_dram,
            "band_rows_per_neo": self.band_rows_per_neo,
            "UNBAND_IN_DEPTH": UNBAND_IN_DEPTH,
            "weight_mcast": self.wmc,
            "WMC_MIN_SLICE_TILES": WMC_MIN_SLICE_TILES,
            "WMC_SHARE_TILES": WMC_SHARE_TILES,
            "WMC_SHARE_TILES_TAPS": WMC_SHARE_TILES_TAPS,
            "WMC_SHARE_MIN_TILES": WMC_SHARE_MIN_TILES,
            "wmc_shares": self.wmc_shares,
            "WMC_BIAS_INJECT_MIN_TILES": WMC_BIAS_INJECT_MIN_TILES,
            # the slice N-subblock-major, unit 0's subblocks run as the wave lands them
            "wmc_sub_major": wmc_sub_major(self),
            "wmc_bias_inject": self.wmc_bias_inject,
            # the wave's DRAM reads under its multicasts and how many injectors of a group read at once; a band from
            # shards staged in reads of BAND_READ_BYTES
            "WMC_PIPE_MIN_RATIO": WMC_PIPE_MIN_RATIO,
            "wmc_pipe": self.wmc_pipe,
            "wmc_dram_readers": (self.wmc_dram_readers if self.wmc_pipe else WMC_DRAM_READERS) if self.wmc else 0,
            "BAND_READ_BYTES": BAND_READ_BYTES,
            "BAND_CHUNK_MIN_STAGED_BYTES": BAND_CHUNK_MIN_STAGED_BYTES,
            "band_chunked": self.band_chunked,
            # where a host input goes (None: the input is on the device), and its shard where that is L1
            "host_upload": self.geo.host_upload or None,
            "host_shard_rows": self.geo.in_shard_rows if self.geo.host_upload == HOST_L1_SHARDS else 0,
        }


def ws2d_predicate(geo: Geometry, threads: ThreadPlan, m_b: int):
    """Why WS2D cannot take the call, or None."""
    C = threads.compute
    k_lo = k_ring_split(geo, C, m_b)
    # (TAPS: a TAPS plan's unit is the fused one, which has no tilized-window ring: Plan.mb2 holds its ring predicate)
    if not geo.taps_regime and C * m_b * max(k_lo, geo.k_t - k_lo) * geo.tile_bytes > RING_CAP:
        what = "the window" if geo.dense else "half the window"
        return (
            f"WS2D: {what} of a round ({C} x {m_b} x {max(k_lo, geo.k_t - k_lo)} tiles) exceeds a ring "
            f"({RING_CAP} B); K-blocking (regime KB) is not built"
        )
    if C * MIN_WINDOW_DEPTH_BLOCKS * geo.entry_tiles * geo.tile_bytes > RING_CAP:
        return f"WS2D: one window block of {geo.entry_tiles} tiles per NEO exceeds a ring"
    return None


def choose_plan(
    geo: Geometry,
    num_clusters: int,
    budget: int,
    threads: ThreadPlan = THREAD_PLAN,
    m_b: int = UNIT_TILE_ROWS,
    out_dram: bool = False,
    weight_mcast: bool = WEIGHT_MCAST,
    grid_x: int = 0,
    fused=None,
    taps=None,
) -> Plan:
    """The plan rule: the WS2D plan of the call, the best by the rule's ranking of the plans that pass the ring
    predicates and fit the L1 `budget` on at most `num_clusters` clusters. planning.plan_of, where the op gets the
    plan of a call, calls this one function. Raises NotImplementedError naming the failed predicate when nothing fits.
    `fused`: None, the rule picks between the units; True, only the fused two-tile-row unit (the split FUSED2 pinned);
    False, only the unit of M_b = m_b.
    The plans of the fused two-tile-row unit (M_b = 2, Plan.mb2) join those of M_b = m_b where the call's window
    feeds it (mb2_geometry), the plan multicasts the weight (WMC; or mb2_resident allows the unit without it) and the
    unit's 2 x N_b accumulators fit DEST.
    TAPS: where the call's channels allow regime TAPS (taps_geometry) its plans (the same call with
    Geometry.taps_regime: the window tap-major at the stick's pitch, K_t = taps x C_in_t, every unit the fused one,
    with the weight multicast or without) are enumerated beside DENSE's and the best of each compared by the same
    unit_limit; the gather term weighs what each form moves and reads (Geometry.window_tiles, gather_reads,
    gather_runs). `taps`: None, the rule picks; True, only TAPS (a split with TAPS pinned, or a returned weight in
    TAPS' layout); False, only the form `geo` has. A `geo` that is a TAPS geometry already is planned as it is."""
    validate_thread_plan(threads)
    if geo.taps_regime:
        forms = [geo]
    else:
        forms = ([] if taps else [geo]) + (
            [replace(geo, taps_regime=True)] if taps is not False and taps_geometry(geo) else []
        )
    if not forms:
        raise NotImplementedError(
            f"conv2d: TAPS: {geo.c_in} input channels are not a multiple of {FACE} that is no multiple of {TILE}"
            + (", or the input is in tile layout (UNBAND)" if geo.unband else "")
        )
    best_of = {}  # the best plan of each form and unit, by (limit, clusters, -N_b)
    refusals = []
    for form in forms:
        try:
            _choose_unit_plans(
                form, num_clusters, budget, threads, m_b, out_dram, weight_mcast, grid_x, fused, best_of, refusals
            )
        except NotImplementedError as exc:  # the form's ring predicate: the other form may still take the call
            if len(forms) == 1:
                raise
            refusals.append(str(exc))
    # Between the units' best plans, by unit_limit (the progressive unit 0 not tilized), then as above.
    best = min((plan for _, plan in best_of.values()), key=lambda p: (p.unit_limit(), p.clusters, -p.n_b), default=None)
    if best is None:
        raise NotImplementedError(f"conv2d: no WS2D plan fits: {'; '.join(refusals[:4])}")
    return best


def _choose_unit_plans(
    geo: Geometry, num_clusters, budget, threads, m_b, out_dram, weight_mcast, grid_x, fused, best_of, refusals
):
    """choose_plan's enumeration of one form of the call (`geo`): the best plan of each of its units into `best_of`,
    keyed (TAPS or not, M_b)."""
    why = ws2d_predicate(geo, threads, m_b)
    if why:
        raise NotImplementedError(f"conv2d: {why}")
    C = threads.compute
    unit_rows = [m_b]
    if MB2_FUSED and m_b == 1 and (weight_mcast or mb2_resident(geo)) and mb2_geometry(geo):
        unit_rows.append(2)
    if fused is not None:
        unit_rows = [2] if fused else [m_b]
    if geo.taps_regime:
        # every unit of a TAPS plan is the fused one: the tilize helper of the one-tile-row unit takes no sub-tile pitch
        if 2 not in unit_rows:
            refusals.append(
                "TAPS: its window is unpacked by the fused two-tile-row unit alone (FUSED2), which "
                + ("the pinned split leaves out" if fused is False else "cannot take this call's window")
            )
            return
        unit_rows = [2]
    for mb in unit_rows:
        r_m = -(-geo.m_t // (C * mb))
        for g_n in range(1, geo.n_t + 1):
            if geo.n_t % g_n or g_n > num_clusters:
                continue
            # The one-entry fused unit runs N subblocks inside the unit, so more N groups buy it no DEST room: they
            # gather the windows once more each and take the output out of the shard it is packed in, which is
            # slower. Its plans are those of the fewest N groups whose slice fits its ring.
            if mb == 2 and geo.row_entries == 1 and (geo.taps_regime, mb) in best_of:
                break
            n_b = geo.n_t // g_n
            # A one-entry window's fused unit runs N subblocks, so its N_b is not bound by DEST.
            if mb == 2 and 2 * n_b > dest_tiles(geo.fp32_dest_acc_en) and geo.row_entries > 1:
                continue
            kw_lo = k_weight_split(geo, C, mb, n_b, mb == 2)
            k_ring = max(kw_lo, geo.k_t - kw_lo)  # K tiles of the larger weight ring
            if k_ring * n_b * geo.tile_bytes > RING_CAP:
                refusals.append(f"g_n={g_n}: weight slice {k_ring}x{n_b} tiles exceeds a ring")
                continue
            seen = set()
            for g in range(1, num_clusters // g_n + 1):
                rpg = -(-r_m // g)
                if rpg in seen:
                    continue
                seen.add(rpg)
                g_m = -(-r_m // rpg)
                # A host input headed for L1 is sharded by the plan's own M groups.
                plan = Plan(
                    host_shards_for(geo, rpg * C * mb * TILE, g_n),
                    threads,
                    g_m,
                    g_n,
                    rpg,
                    mb,
                    out_dram,
                    weight_mcast,
                    grid_x,
                )
                if mb == 2 and not plan.mb2:
                    continue
                if plan.band_rows_entries * geo.tile_bytes > RING_CAP:
                    refusals.append(f"{g_m}x{g_n}: UNBAND's band of {plan.band_rows_entries} tiles exceeds a ring")
                    continue
                if plan.footprint_bytes() > budget:
                    refusals.append(f"{g_m}x{g_n}: {plan.footprint_bytes()} B > budget {budget} B")
                    continue
                key = (plan.limit(), plan.clusters, -n_b)
                slot = (geo.taps_regime, mb)
                if slot not in best_of or key < best_of[slot][0]:
                    best_of[slot] = (key, plan)
    if geo.taps_regime and (True, 2) not in best_of:
        refusals.append(
            f"TAPS: no plan of the fused two-tile-row unit takes this call (FUSED2: two entries of "
            f"{geo.entry_tiles} tiles a NEO in a ring; not a window gathered straight from DRAM)"
        )


def l1_budget() -> int:
    return ttnn.get_max_worker_l1_unreserved_size() - L1_RESERVE_BYTES


def host_l1_budget(device) -> int:
    """The L1 budget of a plan that puts the op's own copy of a host input in L1 (HOST_L1_SHARDS): the op's budget
    (l1_budget), and no more than the largest block of L1 that is free on a core at the call, less the reserve. A
    shard takes its bytes at one address on every core, so what a caller's other L1 tensors hold counts on every
    cluster; the copy is the op's choice and must not be what makes a call run out of L1 that runs with its input in
    DRAM."""
    free = int(ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
    return min(l1_budget(), free - L1_RESERVE_BYTES)


def compact_cores(plan: Plan, grid_size):
    """The plan's clusters with each N group on grid rows of its own: group n on rows [n * r, (n + 1) * r),
    r = ceil(g_m / grid_x), ceil(g_m / r) clusters a row; cluster (m, n) at index n * g_m + m."""
    rows = -(-plan.g_m // grid_size.x)
    cols = -(-plan.g_m // rows)
    return [ttnn.CoreCoord(m % cols, n * rows + m // cols) for n in range(plan.g_n) for m in range(plan.g_m)]


def linear_cores(plan: Plan, grid_size):
    """The plan's clusters row-major over the grid, cluster (m, n) at index n * g_m + m."""
    core_set = ttnn.num_cores_to_corerangeset(plan.clusters, grid_size, True)
    return ttnn.corerange_to_cores(core_set, None, True)


def wave_multicasts(plan: Plan, grid_size, compact: bool) -> int:
    """The multicasts one share of the wave costs under a placement, on the N group that pays most: the rectangles
    its members make (a share goes out rectangle by rectangle, one stream at a time), one where idle cores close the
    group into its box (wmc_pad_groups); a trailing rectangle that pulls its slice (wmc_self_rects, row-major only)
    is not a multicast."""
    cores = compact_cores(plan, grid_size) if compact else linear_cores(plan, grid_size)
    padded = wmc_pad_groups(plan, cores)
    most = 0
    for n in range(plan.g_n):
        if n in padded:
            count = 1
        elif compact:
            count = len(group_rects_of(cores[n * plan.g_m : (n + 1) * plan.g_m]))
        else:
            rects = wmc_group_rects(n * plan.g_m, plan.g_m, grid_size.x)
            count = len(rects) - len(wmc_self_rects(plan, rects))
        most = max(most, count)
    return most


def compact_placement(plan: Plan, grid_size) -> bool:
    """Each N group of a WMC plan with g_n > 1 on grid rows of its own (MB2_PLACEMENT == "compact"): group n on rows
    [n * r, (n + 1) * r), r = ceil(g_m / grid_x), ceil(g_m / r) clusters a row, so no group shares a row with another.
    Where the groups do not fit the grid that way, row-major.
    Every FUSED2 plan (Plan.mb2) takes it (its wave feeds r rows in r rectangles).
    A plan of the one-tile-row unit takes it where it cuts the multicasts a share of the wave costs (wave_multicasts:
    the row-major run of a group whose g_m is not a whole number of grid rows is two or three rectangles, and its box
    holds another group's members, so no pad can close it; on rows of its own its pads close it into one: with g_m
    13 and g_n 2, three rectangles become one). A plan whose groups are one rectangle each row-major keeps row-major
    (rows of its own save it no multicast and are slower), and so does one whose trailing rectangle pulls its slice
    (Plan.wmc_self_tail: the pull is defined on the row-major rectangles, wmc_self_rects)."""
    if not (plan.wmc and plan.g_n > 1 and MB2_PLACEMENT == "compact"):
        return False
    rows = -(-plan.g_m // grid_size.x)
    if plan.g_n * rows > grid_size.y:
        return False
    if plan.mb2:
        return True
    if plan.wmc_self_tail:
        return False
    return wave_multicasts(plan, grid_size, True) < wave_multicasts(plan, grid_size, False)


# BAND_LOCAL: a plan that stages its clusters' bands from the input's L1 shards (a NEON plan: Plan.band_from_shards)
# puts cluster m on the core that holds the shard with most of M group m's sticks (shard_local_cores), where that
# makes a placement; elsewhere row-major.
BAND_LOCAL = True


def band_keeps_injectors_idle(plan: Plan, idle: int) -> bool:
    """Whether a shard-local placement (shard_local_cores) keeps the wave's injector cores free of clusters, given
    `idle` cores in the group's box: a plan that stages its band from the input's shards, idle cores for every
    injector (the shares and the bias injector) and a band of at least a share's size (a smaller band has landed
    before it costs the share anything, so its injectors may as well work: a band of 32 tiles against shares of 64).
    Not on a row-major placement: its pads are the end of the last grid row, the cores of most reach, and a wave
    injected from there is slower than one the clusters inject."""
    if not (plan.wmc and getattr(plan, "band_from_shards", False)):
        return False
    shares = getattr(plan, "placed_shares", plan.wmc_shares)  # the shares of the wave the placement is made for
    share_tiles = -(-plan.geo.k_t * plan.n_b // shares)
    return idle >= shares + int(plan.geo.has_bias) and plan.limit_terms()["stage"] >= share_tiles * W_DRAM_CLUSTER


def shard_local_cores(plan: Plan):
    """BAND_LOCAL's placement: the plan's clusters each on the core that HOLDS most of its band, or None where the
    rule makes no placement (the clusters then go row-major, linear_cores). For a plan of one N group that stages M
    group m's band (Plan.band_of(m): sticks [lo, lo + count) of the flattened input) from an input height-sharded in L1
    on the device (shard k = sticks [k S, (k + 1) S) on core Geometry.in_shard_cores[k]): cluster m goes on the core of
    the shard that holds most of the band's sticks, the first of equals. Most of the band is then a read of the
    cluster's own L1 and the rest comes from the next shard's core, where row-major cluster m reads shards
    ~m band / S from two or three cores up to a grid row away and the rows' links carry several clusters' bands.
    A placement only where (a) every cluster gets a core of its own (bands no shorter than about a shard: two bands
    inside one shard both name its core) and (b) the wave's group still closes into ONE rectangle: its members with the
    idle cores of their bounding box as pads (wmc_pad_groups), or the members alone.
    The wave's injectors stay idle: a band read from the cluster's own L1 lands at the port's whole rate, and at a
    cluster that injects a share it lands through the same port as the share's pages from DRAM, which then land later
    and hold the whole wave back (row-major the band is slow enough to leave the port to the share). So where
    band_keeps_injectors_idle says so (pads for every injector, and a band of a share's size or more), the
    Plan.wmc_shares cores of least reach in the box are kept free of clusters and the pads inject (wmc_pads_inject:
    wmc_runtime_args then picks exactly those cores); a cluster whose shard is on one of them goes on the free core
    that holds most of its band, else on the free core nearest to its shard. Idle injectors of least reach serve the
    wave better than the pads the placement happens to leave, and those better than injectors that work.
    A function of the call alone: the plan and where the input's shards are. The output's shard m stays on cluster m,
    in m order (cluster_cores), so the output's cores follow. A host input never comes here: the op uploads it into
    shards that ARE the M groups' sticks on the plan's own clusters (host_shards_for, host_input_memory_config), each
    cluster already holding its band."""
    geo = plan.geo
    if not (
        BAND_LOCAL
        and getattr(plan, "band_from_shards", False)
        and plan.g_n == 1
        and geo.source == "shard"
        and geo.in_shard_cores
        and not geo.in_shards_by_plan
    ):
        return None
    rows, shard_at = geo.in_shard_rows, [tuple(c) for c in geo.in_shard_cores]
    held = []  # held[m]: {the shard's core: the band's sticks it holds}
    for m in range(plan.g_m):
        lo, count = plan.band_of(m)
        hi = min(lo + count, geo.source_sticks)
        mine = {}
        for k, core in enumerate(shard_at):
            sticks = min(hi, (k + 1) * rows) - max(lo, k * rows)
            if sticks > 0:
                mine[core] = sticks
        if not mine:
            return None
        held.append(mine)
    want = [max(mine, key=lambda c: mine[c]) for mine in held]  # (max: the first of equals, in shard order)
    if len(set(want)) != len(want):
        return None

    def boxed(at):
        xs, ys = [x for x, _ in at], [y for _, y in at]
        return min(xs), min(ys), max(xs), max(ys)

    at = list(want)
    if plan.wmc:
        x0, y0, x1, y1 = boxed(want)
        box = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        idle = len(box) - len(want)
        if band_keeps_injectors_idle(plan, idle):
            reach = lambda c: max(c[0] - x0, x1 - c[0]) + max(c[1] - y0, y1 - c[1])
            keep = set(
                sorted(box, key=lambda c: (reach(c), c[1], c[0]))[: getattr(plan, "placed_shares", plan.wmc_shares)]
            )
            taken = {c for c in want if c not in keep}
            for m in range(plan.g_m):
                if want[m] in keep:
                    hops = lambda c: abs(c[0] - want[m][0]) + abs(c[1] - want[m][1])
                    at[m] = min(
                        (c for c in box if c not in taken and c not in keep),
                        key=lambda c: (-held[m].get(c, 0), hops(c), c[1], c[0]),
                    )
                    taken.add(at[m])
            if boxed(at) != (x0, y0, x1, y1):
                at = list(want)
        cores = [ttnn.CoreCoord(x, y) for x, y in at]
        if len(at) + len(wmc_pad_groups(plan, cores).get(0, [])) != len(box):
            return None
    return [ttnn.CoreCoord(x, y) for x, y in at]


def plan_cores(plan: Plan, grid_size):
    """The logical cores of the plan's clusters, cluster (m, n) at index n * g_m + m."""
    local = shard_local_cores(plan)
    if local is not None:
        return local
    return compact_cores(plan, grid_size) if compact_placement(plan, grid_size) else linear_cores(plan, grid_size)


def cores_to_set(cores):
    """A CoreRangeSet of the cores, one range per row run, in the cores' order (row-major runs)."""
    ranges, start, prev = [], None, None
    for c in cores:
        if start is not None and c.y == prev.y and c.x == prev.x + 1:
            prev = c
            continue
        if start is not None:
            ranges.append(ttnn.CoreRange(start, prev))
        start = prev = c
    ranges.append(ttnn.CoreRange(start, prev))
    return ttnn.CoreRangeSet(ranges)


def cluster_cores(plan: Plan, grid_size):
    """The clusters of the plan, cluster (m, n) at index n*g_m + m of `cores` (row-major, compact_placement or
    shard_local_cores), and the output shard cores (the g_m clusters of N group 0, in m order)."""
    cores = plan_cores(plan, grid_size)
    if not compact_placement(plan, grid_size) and shard_local_cores(plan) is None:
        core_set = ttnn.num_cores_to_corerangeset(plan.clusters, grid_size, True)
        shard_set = ttnn.num_cores_to_corerangeset(plan.g_m, grid_size, True)
        return core_set, cores, shard_set
    return cores_to_set(cores), cores, cores_to_set(cores[: plan.g_m])


def output_memory_config(plan: Plan, grid_size):
    if plan.out_dram:
        return ttnn.DRAM_MEMORY_CONFIG
    _, _, shard_set = cluster_cores(plan, grid_size)
    shard = ttnn.ShardSpec(shard_set, [plan.out_shard_rows, plan.geo.n_t * TILE], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)


def host_input_memory_config(plan: Plan, grid_size):
    """Where the op puts a host input (Geometry.host_upload). HOST_L1_SHARDS: height-sharded in L1, the
    shards (host_shard_rows sticks of the flattened input each, the last one partial) on the plan's clusters M group by
    M group, shard m * g_n + n on cluster (m, n); as many shards as the input fills (host_shard_count: at most
    g_m * g_n for the plan that sized them; a plan pinned onto a geometry sized for another one puts the shards its
    clusters do not take on the grid's other cores, row-major: any core serves a shard). HOST_DRAM: interleaved in
    DRAM."""
    geo = plan.geo
    if geo.host_upload != HOST_L1_SHARDS:
        return ttnn.DRAM_MEMORY_CONFIG
    placed = plan_cores(plan, grid_size)  # cluster (m, n) at n * g_m + m
    cores = [placed[n * plan.g_m + m] for m in range(plan.g_m) for n in range(plan.g_n)]
    taken = {(c.x, c.y) for c in cores}
    cores += [
        c
        for c in ttnn.corerange_to_cores(
            ttnn.num_cores_to_corerangeset(grid_size.x * grid_size.y, grid_size, True), None, True
        )
        if (c.x, c.y) not in taken
    ]
    cores = cores[: host_shard_count(geo)]
    width = geo.c_in_t * TILE if geo.tiled else geo.c_in
    shard = ttnn.ShardSpec(cores_to_set(cores), [geo.in_shard_rows, width], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)


def group_rects_of(cores):
    """The rectangles (x0, y0, x1, y1), logical, covering a group's cores laid out row by row (compact_placement):
    one per grid row, rows of the same span merged."""
    rows = {}
    for c in cores:
        lo, hi = rows.get(c.y, (c.x, c.x))
        rows[c.y] = (min(lo, c.x), max(hi, c.x))
    rects = []
    for y in sorted(rows):
        x0, x1 = rows[y]
        if rects and rects[-1][0] == x0 and rects[-1][2] == x1 and rects[-1][3] == y - 1:
            rects[-1] = (x0, rects[-1][1], x1, y)
        else:
            rects.append((x0, y, x1, y))
    return rects


# WMC's semaphores (the wave): wmc_ready (+1 at injector 0 from every other member once its rings are reserved),
# wmc_landed (the shares landed at a member: the value relayed behind each share), wmc_tok0..2 (rectangle r handed to
# the next injector), wmc_val (the value an injector relays). Raw NoC multicast + semaphores in place of ttnn.Mcast:
# its channel is one sender, or a rotation of senders over a rectangle, with a handshake a round; it has no ordered
# hand-over of a rectangle between members and no landing count (kernels/conv2d_weight_reader.cpp).
WMC_SEMAPHORES = ["wmc_ready", "wmc_landed", "wmc_tok0", "wmc_tok1", "wmc_tok2", "wmc_val"]
WMC_RUNTIME_ARGS = [
    "wmc_share_begin",
    "wmc_share_end",
    "wmc_others",
    "wmc_rank",
    "wmc_num_inj",
    "wmc_next",
    "wmc_first",
    "wmc_num_rects",
] + [f"wmc_r{r}_{f}" for r in range(WMC_MAX_RECTS) for f in ("sx", "sy", "ex", "ey", "dests")]
# The read chain's semaphore and arguments (CONV2D_WMC_DCHAIN: a group with more injectors than WMC_DRAM_READERS)
# and the pull's arguments (CONV2D_WMC_SELF: a member outside the wave's rectangles). A plan with neither has neither
# the semaphore nor the arguments: a path a plan does not take is not compiled into its kernel.
WMC_DCHAIN_SEMAPHORES = ["wmc_dgo"]
WMC_DCHAIN_ARGS = ["wmc_dram_readers", "wmc_dnext"]
WMC_PULL_ARGS = ["wmc_src", "wmc_nself", "wmc_self0", "wmc_self1"]
# The bias injector's flag and argument, of a WMC plan with a bias: one member of a group reads the group's bias from
# DRAM and multicasts it into the group's rectangles (kernels/conv2d_weight_reader.cpp).
WMC_BIAS_SEMAPHORES = ["wmc_bias"]
WMC_BIAS_ARGS = ["wmc_bias_inj"]


def wmc_group_rects(first: int, count: int, grid_x: int):
    """The rectangles (x0, y0, x1, y1), logical, of the row-major run of `count` clusters from index `first`:
    a partial first row, the full rows, a partial last row (at most WMC_MAX_RECTS)."""
    last = first + count - 1
    r0, r1 = first // grid_x, last // grid_x
    if r0 == r1:
        return [(first % grid_x, r0, last % grid_x, r0)]
    rects, top, bottom = [], r0, r1
    if first % grid_x:
        rects.append((first % grid_x, r0, grid_x - 1, r0))
        top += 1
    tail = None
    if last % grid_x != grid_x - 1:
        tail = (0, r1, last % grid_x, r1)
        bottom -= 1
    if top <= bottom:
        rects.append((0, top, grid_x - 1, bottom))
    if tail:
        rects.append(tail)
    return rects


def wmc_progressive(plan: Plan) -> bool:
    """The compute starts unit 0's product k-outer as the wave's shares land: one tile-row a unit, one subblock (the
    N_b accumulators held in DEST over the whole K) and the window in one ring (the weight in one ring, or in two on its
    own: k_weight_split)."""
    return plan.wmc and plan.m_b == 1 and plan.n_sub == plan.n_b and plan.k_hi == 0


def wmc_sub_major(plan: Plan) -> bool:
    """A wave plan whose unit has several subblocks (N_b > N_sub) and is not the fused one lays its slice out
    N-subblock-major in the weight rings (subblock s's K x N_sub tiles together, K-major inside it: the weight
    reader's CONV2D_WMC_SUB; the prepared tensor in DRAM is laid out as for any other plan) and has the wave deliver
    it in that order; unit 0 runs each subblock's products k-outer as its tiles land, one wait a share (the compute's
    CONV2D_WMC_SUB), instead of waiting for the whole slice before its first product: DEST holds one subblock's
    accumulators, so such a unit has no k-outer pass over the whole slice (wmc_progressive). The same products into the
    same accumulators in the same K order. For example ResNet-50 layer3's 1x1 from 256 to 1024 channels on a batch
    of 16 (25 x 1, N_b 32 in 4 subblocks of 8, K_t 8): the wave's 4 shares of 64 tiles are the 4 subblocks. A
    one-subblock plan keeps its progressive unit 0 (its K-major slice is this layout already), a plan without the
    wave its own read and its one wait (no shares to follow), the fused unit its own share wait: none of them
    compiles CONV2D_WMC_SUB."""
    return plan.wmc and not plan.mb2 and plan.n_sub < plan.n_b


def fused_tilize(plan: Plan) -> bool:
    """The progressive unit 0 is not tilized; its product unpacks the window straight from the row-major entries of
    cb_window_rows, entry by entry as the readers push them. Not where a tile-row's window is ONE entry (a 1x1 window,
    or DENSE): the product cannot start before the whole window has landed, so there is no wait to remove, and the
    fused unpack is the slower of the two there."""
    return wmc_progressive(plan) and plan.geo.row_entries > 1


def wmc_pads_inject(plan: Plan, num_pads: int) -> bool:
    """Whether a padded group's pads (idle cores) inject, the shares and the bias, in place of its members of least
    reach: where there are pads for every injector (the shares and the bias injector) and a member's own gather is at
    least a share's worth of DRAM read (the plan's gather term against the share's tiles). An idle injector then
    spares a working cluster's NoC interface the read and the multicast (for example a 1x1 of 1024 -> 256 channels at
    80 x 80 from L1 shards: 25 x 1, 7 pads, 4 shares); elsewhere reach decides (a large share's stream follows its
    injector's reach). Not where a member's gather is under a share (a gather of 32 tiles against shares of 64) or
    the pads are fewer than the injectors (13 x 1 with 3 pads and 9 shares): the members of least reach inject
    there, which is the faster of the two."""
    if not num_pads:
        return False
    # On a shard-local placement the pads inject wherever the placement kept the injectors' cores for them
    # (band_keeps_injectors_idle: the pads of least reach are the cores it left free).
    if shard_local_cores(plan) is not None and band_keeps_injectors_idle(plan, num_pads):
        return True
    shares = plan.wmc_shares
    share_tiles = -(-plan.geo.k_t * plan.n_b // shares)
    return num_pads >= shares + int(plan.geo.has_bias) and plan.limit_terms()["gather"] >= share_tiles * W_DRAM_CLUSTER


def wmc_injectors(plan: Plan) -> list:
    """The members that inject a share, evenly spaced over the group (Plan.wmc_shares of them)."""
    count = plan.wmc_shares
    return [i * plan.g_m // count for i in range(count)]


def wmc_tail_rects(rects) -> list:
    """The rectangles of a group that may stay outside the wave's multicasts, their members pulling the slice from a
    wave member instead (wmc_runtime_args): those of at most WMC_SELF_MAX members in rows no other rectangle of the
    group has, never the largest (it keeps the wave)."""
    limit = WMC_SELF_MAX
    if len(rects) < 2:
        return []
    size = lambda r: (r[2] - r[0] + 1) * (r[3] - r[1] + 1)
    largest = max(range(len(rects)), key=lambda i: size(rects[i]))
    rows_of = lambda r: set(range(r[1], r[3] + 1))
    return [
        i
        for i, r in enumerate(rects)
        if i != largest and size(r) <= limit and not any(rows_of(r) & rows_of(o) for j, o in enumerate(rects) if j != i)
    ]


def wmc_self_rects(plan, rects) -> list:
    """The rectangles of a group whose members pull the slice themselves (Plan.wmc_self_tail)."""
    return wmc_tail_rects(rects) if plan.wmc_self_tail else []


def wmc_pad_groups(plan: Plan, cores) -> dict:
    """{N group n: [(x, y) logical]} the idle cores that close group n's members (cores[n * g_m ..
    (n + 1) * g_m - 1], the plan's clusters as placed: plan_cores, or (x, y) pairs) into their bounding box, where the
    members are not one rectangle already, the box holds no member of another group and the pads are at most
    WMC_PAD_MAX_FRACTION of the group (WMC_PAD_MAX_FRACTION's note)."""
    if not plan.wmc:
        return {}
    at = [(c.x, c.y) if hasattr(c, "x") else tuple(c) for c in cores]
    taken = set(at)
    pads = {}
    for n in range(plan.g_n):
        group = at[n * plan.g_m : (n + 1) * plan.g_m]
        xs, ys = [x for x, _ in group], [y for _, y in group]
        box = [(x, y) for y in range(min(ys), max(ys) + 1) for x in range(min(xs), max(xs) + 1)]
        extra = [xy for xy in box if xy not in group]
        if extra and not any(xy in taken for xy in extra) and len(extra) <= WMC_PAD_MAX_FRACTION * len(group):
            pads[n] = extra
    return pads


def wmc_runtime_args(plan: Plan, device, cores, grid_x: int, pads=None) -> dict:
    """Per-core values of WMC_RUNTIME_ARGS: the member's share, its place among the injectors, the next injector and
    injector 0 (NoC x << 16 | y), and its group's rectangles in NoC coordinates, each with the number of destinations
    it has without the member itself. A member of a rectangle outside the wave (wmc_self_rects) gets the slice
    itself, share by share; the wave, its injectors and its ready count are the other members'. It pulls each share
    from its nearest wave member (wmc_src) once the share's injector has counted it there (wmc_nself, wmc_self0/1 on
    the injectors); the injectors' DRAM reads go WMC_DRAM_READERS at a time (wmc_dnext).
    A group with pads ({n: [CoreCoord]}, wmc_pad_groups) is ONE rectangle, its bounding box; its pads are members
    that only receive, and its injectors are the members of least reach (the most NoC hops to a destination). The
    pads inject first where wmc_pads_inject says so; one wave member a group is its bias injector
    (wmc_bias_inj = 1): the one of least reach that injects no share, a pad first under the same rule, or the last
    injector where every member injects a share. Only where Plan.wmc_bias_inject says so (the kernel's
    CONV2D_WMC_BIAS); elsewhere every member reads its own bias first and the argument is not bound."""
    pads = pads or {}
    values = {name: {} for name in WMC_RUNTIME_ARGS + WMC_DCHAIN_ARGS + WMC_PULL_ARGS + WMC_BIAS_ARGS}
    total = plan.geo.k_t * plan.n_b
    noc_xy = lambda core: (lambda w: (w.x << 16) | w.y)(device.worker_core_from_logical_core(core))
    compact = compact_placement(plan, device.compute_with_storage_grid_size())
    for n in range(plan.g_n):
        group = list(cores[n * plan.g_m : (n + 1) * plan.g_m]) + list(pads.get(n, []))  # member m: group[m]
        if n in pads:
            rects = [
                (min(c.x for c in group), min(c.y for c in group), max(c.x for c in group), max(c.y for c in group))
            ]
        elif compact or shard_local_cores(plan) is not None:  # (a shard-local group without pads is one rectangle)
            rects = group_rects_of(cores[n * plan.g_m : (n + 1) * plan.g_m])
        else:
            rects = wmc_group_rects(n * plan.g_m, plan.g_m, grid_x)
        assert len(rects) <= WMC_MAX_RECTS
        selfs = [] if compact or n in pads else wmc_self_rects(plan, rects)
        in_rect = lambda core, r: r[0] <= core.x <= r[2] and r[1] <= core.y <= r[3]
        wave_rects = [r for i, r in enumerate(rects) if i not in selfs]
        noc_rects = []
        for x0, y0, x1, y1 in wave_rects:
            lo = device.worker_core_from_logical_core(ttnn.CoreCoord(x0, y0))
            hi = device.worker_core_from_logical_core(ttnn.CoreCoord(x1, y1))
            noc_rects.append(((x0, y0, x1, y1), (lo.x, lo.y, hi.x, hi.y)))
        members = [m for m in range(len(group)) if any(in_rect(group[m], r) for r in wave_rects)]
        count = min(plan.wmc_shares, len(members))
        # the most NoC hops from member m to a destination of the wave's rectangles
        reach = lambda m: max(
            max(abs(group[m].x - x0), abs(group[m].x - x1)) + max(abs(group[m].y - y0), abs(group[m].y - y1))
            for x0, y0, x1, y1 in wave_rects
        )
        pads_first = n in pads and wmc_pads_inject(plan, len(pads[n]))
        idle_first = lambda m: pads_first and m < plan.g_m  # a pad (member g_m and on) ahead of a working cluster
        if n in pads:
            inj = sorted(members, key=lambda m: (idle_first(m), reach(m), m))[:count]
        else:
            inj = [members[i * len(members) // count] for i in range(count)]
        free = sorted((m for m in members if m not in inj), key=lambda m: (idle_first(m), reach(m), m))
        bias_inj = free[0] if free else inj[-1]
        # the members that pull the slice from the wave (at most a single-member first and last row), each from its
        # nearest wave member
        pullers = [m for m in range(len(group)) if m not in members]
        assert len(pullers) <= 2, pullers
        nearest = lambda core: min(
            (group[m] for m in members), key=lambda c: (abs(c.x - core.x) + abs(c.y - core.y), c.y, c.x)
        )
        # the injectors reading DRAM at once: the PIPE wave's own count (Plan.wmc_dram_readers)
        lag = plan.wmc_dram_readers if plan.wmc_pipe else WMC_DRAM_READERS
        for m in range(len(group)):
            core = group[m]
            own = m not in members
            i = inj.index(m) if m in inj else None
            begin, end = (i * total // count, (i + 1) * total // count) if i is not None else (0, 0)
            values["wmc_share_begin"][core], values["wmc_share_end"][core] = begin, end
            values["wmc_others"][core] = len(members) - 1
            values["wmc_rank"][core] = i if i is not None else 0  # place among the injectors
            values["wmc_num_inj"][core] = count
            values.setdefault("wmc_self", {})[core] = int(own)
            values["wmc_next"][core] = noc_xy(group[inj[((i or 0) + 1) % count]])
            values["wmc_first"][core] = noc_xy(group[inj[0]])
            values["wmc_num_rects"][core] = 0 if own else len(noc_rects)
            values["wmc_dram_readers"][core] = lag
            values["wmc_dnext"][core] = noc_xy(group[inj[i + lag]]) if i is not None and i + lag < count else 0
            # 1: the group's bias injector; 0: it waits for the injector's flag (bound where Plan.wmc_bias_inject)
            values["wmc_bias_inj"][core] = int(m == bias_inj)
            values["wmc_src"][core] = noc_xy(nearest(core)) if own else 0
            values["wmc_nself"][core] = len(pullers) if i is not None else 0
            for t in range(2):
                values[f"wmc_self{t}"][core] = noc_xy(group[pullers[t]]) if i is not None and t < len(pullers) else 0
            for r in range(WMC_MAX_RECTS):
                if r < len(noc_rects) and not own:
                    (x0, y0, x1, y1), (sx, sy, ex, ey) = noc_rects[r]
                    inside = x0 <= core.x <= x1 and y0 <= core.y <= y1
                    dests = (x1 - x0 + 1) * (y1 - y0 + 1) - (1 if inside else 0)
                else:
                    sx = sy = ex = ey = dests = 0
                for f, v in zip(("sx", "sy", "ex", "ey", "dests"), (sx, sy, ex, ey, dests)):
                    values[f"wmc_r{r}_{f}"][core] = v
    return values


# BAND's scratchpad and the semaphore its R gather threads meet at once their shares have landed.
BAND = "band"
BAND_READY = "band_ready"

# The activation codes the compute kernel knows (its compile-time argument `activation`: ACT_NONE, ACT_RELU).
ACTIVATIONS = {None: 0, "relu": 1}


def create_program_artifacts(
    input_tensor, weight, bias, output, compute_config, plan: Plan, *, activation=None, tag_threads=False
):
    """(ProgramSpec, ProgramRunArgs, tensor indices) of one call. `tag_threads` is a test hook of the thread plan:
    NEO t accumulates the product t + 1 times, so a test reads which NEO computed which tile-row."""
    geo, threads = plan.geo, plan.threads
    C, W = threads.compute, threads.writers
    has_bias = bias is not None
    if has_bias != geo.has_bias:
        raise ValueError("conv2d: the plan was sized for another bias setting")
    if geo.taps_regime and not plan.mb2:
        raise ValueError("conv2d: a TAPS plan's unit is the fused two-tile-row unit (FUSED2)")
    if int(weight.shape[2]) != geo.k_t * TILE:
        raise ValueError(
            f"conv2d: the prepared weight has {int(weight.shape[2])} rows, the plan's window "
            f"{geo.k_t * TILE} ({'TAPS' if geo.taps_regime else 'DENSE' if geo.dense else 'tap-major'})"
        )
    device = input_tensor.device()
    grid = device.compute_with_storage_grid_size()
    core_set, cores, _ = cluster_cores(plan, grid)
    # The idle cores that close an N group into one rectangle (wmc_pad_groups) join the program: no rounds, the same
    # rings, receivers of the wave. Not those of a FUSED2 plan under compact_placement (its groups on rows of their
    # own: two rectangles in two rows): it keeps its wave, which a pad does not make faster. A one-tile-row plan on
    # rows of its own takes its pads (g_m 13: one 7 x 2 box a group).
    pads = (
        {}
        if compact_placement(plan, grid) and plan.mb2
        else {n: [ttnn.CoreCoord(x, y) for x, y in xys] for n, xys in wmc_pad_groups(plan, cores).items()}
    )
    if pads:
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in list(cores) + [c for n in pads for c in pads[n]]])

    def ring(name, entries, dtype, entry_tiles=1, borrowed_from=None):
        return E.DataflowBufferSpec(
            unique_id=name,
            entry_size=entry_tiles * ttnn.tile_size(dtype),
            num_entries=entries,
            data_format_metadata=dtype,
            borrowed_from=borrowed_from,
        )

    # The output's way out of the NEOs. The NEOs' last pack is followed by the writer's stores, all of them after the
    # last product, and one implicit-sync write a tile through the accessor is the slowest way to make them.
    #   out_direct (output in L1, g_n = 1): the cluster's output rows are its own shard (M group m's, on cluster m), and
    #     that shard IS cb_out_tiles (borrowed from the output): BLOCKED, a block = one unit (M_b tile-rows x the N_b =
    #     n_t channel tiles), block k from NEO k mod C, which is the shard's unit k. The NEOs pack the output in place;
    #     the writer only returns the credits (explicit sync, no NoC transfer).
    #   out_shadow (output in L1, g_n > 1; Plan.out_shadow): cb_out_tiles borrowed from the output on every cluster,
    #     laid out as M group m's shard: BLOCKED, a block = one unit (M_b tile-rows across the whole C_out, N_t tiles
    #     each), block k from NEO k mod C, and each NEO packs its N_b columns at col_start in it. N group 0's cluster
    #     holds the shard: its NEOs pack in place and its writer only returns the credits. The other groups' NEOs pack
    #     at the same offsets of their own L1 (the output is allocated in lockstep on every core, tt-metal's default, so
    #     the shard's address range is the output's on their cores too and holds nothing else), and their writer
    #     stores each tile-row's N_b tiles to the same offset of the shard, the writes in flight (the ring holds every
    #     unit of the call: no slot is reused), one barrier at the end. So a shard-holding cluster lands only its
    #     partners' columns and copies nothing of its own.
    #   Inexpressible: a shard larger than one ring (RING_CAP) cannot be the borrowed ring; such a plan with g_n > 1
    #     takes a subblock-blocked ring of its own (one NoC write a subblock, explicit sync with the user id: write,
    #     barrier, pop; M group m's shard lands every cluster's columns by loopback or remote writes) where a NEO's
    #     blocks in the call fit its slots, else the STRIDED path.
    #   output in DRAM: STRIDED, one implicit-sync write a tile (consecutive pages lie on different banks).
    #   Inexpressible: a thread plan of several writer harts (a test pins one) keeps the STRIDED path, the blocked
    #   protocol being one hart that takes the ring's blocks in order.
    one_writer = W == 1
    out_direct = plan.out_in_place
    out_shadow = plan.out_shadow
    neo_blocks = plan.rounds_per_group * plan.m_b * (plan.n_b // plan.n_sub)
    out_blocked = (
        not plan.out_dram
        and one_writer
        and (out_direct or out_shadow or neo_blocks <= plan.out_entries // (plan.n_sub * plan.C))
    )
    # a block: one unit across the whole C_out (N_b = N_t where g_n = 1); a subblock on the fallback's ring
    out_block = plan.m_b * geo.n_t if out_direct or out_shadow else plan.n_sub
    sub_blocked = out_blocked and not out_shadow  # CONV2D_OUT_BLOCKED: the borrowed shard (g_n = 1), or the fallback

    # cb_window_rows: one entry is one tap block of one tile-row, 32 sticks x C_in, row-major and contiguous
    # whatever the dealing (the tilize unpack reads it so); STRIDED, reader thread t -> NEO t.
    dfbs = [
        ring("cb_window_rows", plan.window_rows_entries, input_tensor.dtype, geo.entry_tiles),
        *([] if plan.mb2 else [ring("cb_window_tiles", plan.window_tiles_entries, input_tensor.dtype)]),
        ring("cb_weight", plan.weight_entries, weight.dtype),
        ring("cb_out_tiles", plan.out_shard_rows // TILE * geo.n_t, output.dtype, borrowed_from="output")
        if out_direct or out_shadow
        else ring("cb_out_tiles", plan.out_entries, output.dtype),
    ]
    split_k = plan.k_hi > 0  # the window in a low and a high ring (k_ring_split)
    split_w = plan.kw_hi > 0  # the weight slice in a low and a high ring (k_weight_split)
    if split_k:
        dfbs.append(ring("cb_window_tiles_hi", plan.window_tiles_hi_entries, input_tensor.dtype))
    if split_w:
        dfbs.append(ring("cb_weight_hi", plan.weight_hi_entries, weight.dtype))
    if has_bias:
        dfbs.append(ring("cb_bias", plan.bias_entries, bias.dtype))
    # UNBAND (a TILE input): the reader's whole input tiles of the band (STRIDED, thread t -> NEO t) and the band
    # itself, untilized by the NEOs into cb_band_rows: BLOCKED, one block of c_in_t tiles = one tile-row as 32
    # row-major sticks, block k from NEO k mod C, so the ring's slots in order ARE the band's rows in order.
    unband = geo.unband
    if unband:
        dfbs += [
            ring("cb_band_tiles", plan.band_tiles_entries, input_tensor.dtype),
            ring("cb_band_rows", plan.band_rows_entries, input_tensor.dtype),
        ]

    def band_rows_binding(endpoint):
        return E.DFBBinding(
            dfb_spec_name="cb_band_rows",
            accessor_name="cb_band_rows",
            endpoint_type=endpoint,
            access_pattern=E.DFBAccessPattern.BLOCKED,
            block_size=geo.c_in_t,
        )

    # BAND: one scratchpad per cluster holding its band of input sticks (in_pitch apart), staged by the R gather
    # threads together, each every R-th stick, and released by the cluster-local semaphore BAND_READY.
    banded = geo.banded
    scratchpads = [E.ScratchpadSpec(unique_id=BAND, size_per_node=plan.band_bytes)] if banded and not unband else []
    semaphores = [E.SemaphoreSpec(unique_id=BAND_READY, target_nodes=core_set)] if banded else []
    # the bias by the group's bias injector (CONV2D_WMC_BIAS, WMC_BIAS_SEMAPHORES, WMC_BIAS_ARGS)
    wmc_bias = plan.wmc_bias_inject
    if plan.wmc:
        semaphores += [
            E.SemaphoreSpec(unique_id=s, target_nodes=core_set)
            for s in WMC_SEMAPHORES + (WMC_BIAS_SEMAPHORES if wmc_bias else [])
        ]

    named = (
        [("input", input_tensor), ("weight", weight)] + ([("bias", bias)] if has_bias else []) + [("output", output)]
    )
    tensor_parameters = [E.TensorParameter(unique_id=n, spec=t.spec) for n, t in named]
    tensor_indices = {n: i for i, (n, _) in enumerate(named)}
    defines = {
        **({"CONV2D_HAS_BIAS": "1"} if has_bias else {}),
        **({"CONV2D_SPLIT_K": "1"} if split_k else {}),
        **({"CONV2D_SPLIT_W": "1"} if split_w else {}),
    }

    threads_ct = {"reader_threads": threads.readers, "compute_threads": C, "writer_threads": W}
    unit_ct = {"unit_tile_rows": plan.m_b, "m_tiles": geo.m_t}
    channel_ct = {"n_tiles": geo.n_t, "n_block_tiles": plan.n_b, "n_subblock_tiles": plan.n_sub}
    window_ct = {"taps": geo.taps, "entry_tiles": geo.entry_tiles, "row_entries": geo.row_entries, "k_tiles": geo.k_t}
    split_ct = {"k_lo_tiles": plan.k_lo, "kw_lo_tiles": plan.kw_lo}

    # Gather reader: explicit sync on cb_window_rows (an entry is assembled from several transfers); every
    # transfer carries a user transaction id.
    reader_hw = E.create_reader_datamovement_config()
    reader_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
        disable_dfb_implicit_sync_for=["cb_window_rows"] + (["cb_band_tiles", "cb_band_rows"] if unband else [])
    )
    # the pitch of consecutive sticks in a shard or the band: a run is one NoC read where it equals the stick
    page_pitch = geo.in_pitch if unband else int(input_tensor.buffer_aligned_page_size())
    lean = lean_gather(geo, page_pitch, unband or banded)  # the reader's lean issue path (CONV2D_LEAN)
    band_chunk = plan.band_chunked and page_pitch == geo.stick_bytes  # the band staged in short reads
    # The rounds of a group's clusters rotated (Plan.rounds_rotated, CONV2D_ROT: the reader's and the writer's
    # round_rot), and a padded slot that gathers nothing (CONV2D_PAD_SKIP) where its products land in the output's
    # padding and are never stored (out_shadow: the writer skips rows past M). Without the skip such a slot reads the
    # round's first unit again, reads the unit's shard serves for nothing. The skip is built into the rotated plans
    # alone: on a plan without the rotation it is not a gain.
    rotated = plan.rounds_rotated
    pad_skip = rotated and (plan.out_shadow or plan.out_in_place)
    reader = E.KernelSpec(
        unique_id="reader",
        source=str(KERNEL_DIR / "conv2d_reader.cpp"),
        hw_config=reader_hw,
        num_threads=threads.readers,
        dfb_bindings=[E.producer_of("cb_window_rows", "cb_window_rows")]
        + (
            [E.producer_of("cb_band_tiles", "cb_band_tiles"), band_rows_binding(E.DFBBinding.EndpointType.CONSUMER)]
            if unband
            else []
        ),
        compiler_options=E.KernelSpec.CompilerOptions(
            # CONV2D_MB2 not for a one-entry window: its fused unit is the reader's own order (tile-row by tile-row)
            defines={
                **({"CONV2D_MB2": "1"} if plan.mb2 and geo.row_entries > 1 else {}),
                # TAPS: the entry tap-major at the stick's pitch (the slack behind it zeroed once a slot)
                **({"CONV2D_TAPS": "1"} if geo.taps_regime else {}),
                **({"CONV2D_ROT": "1"} if rotated else {}),
                **({"CONV2D_PAD_SKIP": "1"} if pad_skip else {}),
                **({"CONV2D_LEAN": "1"} if lean else {}),
                # a band from shards staged in reads of BAND_READ_BYTES (Plan.band_chunked)
                **({"CONV2D_BAND_CHUNK": "1"} if band_chunk else {}),
                **(
                    {"CONV2D_UNBAND": "1"}
                    if unband
                    else (
                        {"CONV2D_BAND": "1", **({"CONV2D_BAND_SHARD": "1"} if geo.source == "shard" else {})}
                        if banded
                        else {}
                    )
                ),
            }
        ),
        semaphore_bindings=[E.KernelSpec.SemaphoreBinding(semaphore_spec_name=BAND_READY, accessor_name=BAND_READY)]
        if banded
        else [],
        scratchpad_bindings=[E.ScratchpadBinding(scratchpad_spec_name=BAND, accessor_name=BAND)]
        if banded and not unband
        else [],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="input")],
        compile_time_args={
            **threads_ct,
            **unit_ct,
            **window_ct,
            "batch": geo.n,
            "in_h": geo.h,
            "in_w": geo.w,
            "in_c": geo.c_in,
            "elem_bytes": geo.elem_bytes,
            "out_h": geo.h_out,
            "out_w": geo.w_out,
            "kernel_w": geo.kw,
            "stride_h": geo.sh,
            "stride_w": geo.sw,
            "pad_top": geo.pt,
            "pad_left": geo.pl,
            "dil_h": geo.dh,
            "dil_w": geo.dw,
            "in_shard_rows": geo.in_shard_rows,
            "in_w_stride": geo.in_w_stride,
            "in_c_tiles": geo.c_in_t,
            "page_pitch": page_pitch,
            "band_stage_batch": plan.band_stage_batch,
            # the size of a staging read (an argument of the chunked staging alone)
            **({"band_read_bytes": BAND_READ_BYTES} if band_chunk else {}),
            "window_depth_blocks": plan.window_depth_blocks,  # DENSE: a thread's ring slots (first-lap K tails)
            # the reads a lean gather thread keeps in flight (an argument of the lean reader alone)
            **({"gather_inflight": plan.gather_inflight} if lean else {}),
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["num_rounds", "round_start", "band_first", "band_sticks", "band_rows"]
            + (["round_rot"] if rotated else [])
        ),
    )
    weight_bindings = [E.producer_of("cb_weight", "cb_weight")]
    if split_w:
        weight_bindings.append(E.producer_of("cb_weight_hi", "cb_weight_hi"))
    weight_tensors = [E.TensorBinding(tensor_parameter_name="weight", accessor_name="weight")]
    if has_bias:
        weight_bindings.append(E.producer_of("cb_bias", "cb_bias"))
        weight_tensors.append(E.TensorBinding(tensor_parameter_name="bias", accessor_name="bias"))
    # WMC: the weight reader fills its rings with explicit sync (a multicast lands without the DM0 handler's credit)
    # and the wave's semaphores (WMC_SEMAPHORES) are bound to it.
    weight_hw = E.create_reader_datamovement_config()
    wmc_values = wmc_runtime_args(plan, device, cores, grid.x, pads) if plan.wmc else {}
    # some member pulls its slice itself (wmc_self_rects); else the kernel is built without that path
    wmc_self = any(wmc_values.get("wmc_self", {}).values())
    if not wmc_self:
        wmc_values.pop("wmc_self", None)
        for name in WMC_PULL_ARGS:
            wmc_values.pop(name, None)
    # the injectors' DRAM reads chained WMC_DRAM_READERS at a time where a group has more injectors
    wmc_dchain = any(wmc_values.get("wmc_dnext", {}).values())
    if wmc_dchain:
        semaphores += [E.SemaphoreSpec(unique_id=s, target_nodes=core_set) for s in WMC_DCHAIN_SEMAPHORES]
    else:
        for name in WMC_DCHAIN_ARGS:
            wmc_values.pop(name, None)
    if not wmc_bias:
        for name in WMC_BIAS_ARGS:
            wmc_values.pop(name, None)
    if plan.wmc:
        weight_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
            disable_dfb_implicit_sync_for=["cb_weight"]
            + (["cb_weight_hi"] if split_w else [])
            + (["cb_bias"] if has_bias else [])
        )
    weight_reader = E.KernelSpec(
        unique_id="weight_reader",
        source=str(KERNEL_DIR / "conv2d_weight_reader.cpp"),
        hw_config=weight_hw,
        num_threads=threads.weight_readers,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={
                **defines,
                **({"CONV2D_WMC": "1"} if plan.wmc else {}),
                # the slice N-subblock-major (Plan.n_sub < n_b under the wave: wmc_sub_major)
                **({"CONV2D_WMC_SUB": "1"} if wmc_sub_major(plan) else {}),
                **({"CONV2D_WMC_SELF": "1"} if wmc_self else {}),
                **({"CONV2D_WMC_DCHAIN": "1"} if wmc_dchain else {}),
                **({"CONV2D_WMC_BIAS": "1"} if wmc_bias else {}),
                # the PIPE wave: its DRAM reads under its multicasts (Plan.wmc_pipe)
                **({"CONV2D_WMC_PIPE": "1"} if plan.wmc_pipe else {}),
            }
        ),
        dfb_bindings=weight_bindings,
        tensor_bindings=weight_tensors,
        compile_time_args={**channel_ct, **split_ct, "k_tiles": geo.k_t},
        semaphore_bindings=[
            E.KernelSpec.SemaphoreBinding(semaphore_spec_name=s, accessor_name=s)
            for s in WMC_SEMAPHORES
            + (WMC_DCHAIN_SEMAPHORES if wmc_dchain else [])
            + (WMC_BIAS_SEMAPHORES if wmc_bias else [])
        ]
        if plan.wmc
        else [],
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["col_start"]
            + (WMC_RUNTIME_ARGS if plan.wmc else [])
            + (["wmc_self"] if wmc_self else [])
            + (WMC_PULL_ARGS if wmc_self else [])
            + (WMC_DCHAIN_ARGS if wmc_dchain else [])
            + (WMC_BIAS_ARGS if wmc_bias else [])
        ),
    )
    compute_bindings = [
        E.consumer_of("cb_window_rows", "cb_window_rows"),
        *(
            []
            if plan.mb2
            else [
                E.producer_of("cb_window_tiles", "cb_window_tiles"),  # the NEO's own ring: tilized, then multiplied
                E.consumer_of("cb_window_tiles", "cb_window_tiles"),
            ]
        ),
        E.all_consumer_of("cb_weight", "cb_weight"),  # every NEO sees the whole resident slice
        E.blocked_producer_of("cb_out_tiles", "cb_out_tiles", out_block)
        if out_blocked
        else E.producer_of("cb_out_tiles", "cb_out_tiles"),
    ]
    if split_k:
        compute_bindings += [
            E.producer_of("cb_window_tiles_hi", "cb_window_tiles_hi"),
            E.consumer_of("cb_window_tiles_hi", "cb_window_tiles_hi"),
        ]
    if split_w:
        compute_bindings.append(E.all_consumer_of("cb_weight_hi", "cb_weight_hi"))
    if has_bias:
        compute_bindings.append(E.all_consumer_of("cb_bias", "cb_bias"))
    if unband:
        compute_bindings += [
            E.consumer_of("cb_band_tiles", "cb_band_tiles"),
            band_rows_binding(E.DFBBinding.EndpointType.PRODUCER),
        ]
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "conv2d_compute.cpp"),
        hw_config=E.ComputeHardwareConfig(
            fpu_math_fidelity=compute_config.math_fidelity,  # always explicit (the simulator stops on an unset one)
            sfpu_precision_mode=E.Precision.Approximate if compute_config.math_approx_mode else E.Precision.Precise,
            enable_32_bit_dest=bool(compute_config.fp32_dest_acc_en),
            double_buffer_dest=True,
        ),
        num_threads=C,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={
                **defines,
                **({"CONV2D_UNBAND": "1"} if unband else {}),
                **({"CONV2D_WMC_PROGRESSIVE": "1"} if wmc_progressive(plan) else {}),
                # unit 0's subblocks run as the wave lands them, the slice N-subblock-major
                **({"CONV2D_WMC_SUB": "1"} if wmc_sub_major(plan) else {}),
                **({"CONV2D_FUSED_TILIZE": "1"} if fused_tilize(plan) else {}),
                **({"CONV2D_OUT_BLOCKED": "1"} if sub_blocked else {}),
                **({"CONV2D_OUT_UNIT": "1"} if sub_blocked and out_block != plan.n_sub else {}),
                **({"CONV2D_OUT_SHADOW": "1"} if out_shadow else {}),
                **({"CONV2D_MB2": "1"} if plan.mb2 else {}),
                **({"CONV2D_MB2_ONE": "1"} if plan.mb2 and geo.row_entries == 1 else {}),
                # TAPS: the fused unpack's row pitch is the stick (window_row_faces), not the entry's width
                **({"CONV2D_TAPS": "1"} if geo.taps_regime else {}),
                **({"CONV2D_WMC_PADS": "1"} if pads else {}),
            }
        ),
        dfb_bindings=compute_bindings,
        compile_time_args={
            **threads_ct,
            **unit_ct,
            **channel_ct,
            **window_ct,
            **split_ct,
            "activation": ACTIVATIONS[activation],
            "tag_threads": int(bool(tag_threads)),
            "in_c_tiles": geo.c_in_t,
            **({"window_row_faces": geo.stick_faces} if geo.taps_regime else {}),
        },
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["num_rounds", "band_rows"]
            + (["wmc_shares"] if wmc_progressive(plan) or wmc_sub_major(plan) or plan.mb2 else [])
            + (["col_start"] if out_shadow else [])
        ),
    )
    writer_hw = E.create_writer_datamovement_config()
    if (
        out_blocked
    ):  # explicit sync: the writer waits for, stores (out_shadow, N group > 0) or not, and pops whole blocks
        writer_hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(
            disable_dfb_implicit_sync_for=["cb_out_tiles"]
        )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "conv2d_writer.cpp"),
        hw_config=writer_hw,
        num_threads=W,
        compiler_options=E.KernelSpec.CompilerOptions(
            defines={
                **({"CONV2D_ROT": "1"} if rotated else {}),
                **({"CONV2D_OUT_BLOCKED": "1"} if sub_blocked else {}),
                **({"CONV2D_OUT_DIRECT": "1"} if out_direct else {}),
                **({"CONV2D_OUT_SHADOW": "1"} if out_shadow else {}),
                # a fused unit of several subblocks packs subblock-major (both tile-rows of a subblock)
                **({"CONV2D_SUB_MAJOR": "1"} if plan.mb2 and plan.n_sub != plan.n_b else {}),
            }
        ),
        dfb_bindings=[
            E.blocked_consumer_of("cb_out_tiles", "cb_out_tiles", out_block)
            if out_blocked
            else E.consumer_of("cb_out_tiles", "cb_out_tiles")
        ],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
        compile_time_args={**threads_ct, **unit_ct, **channel_ct},
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["num_rounds", "round_start", "col_start"] + (["round_rot"] if rotated else [])
        ),
    )
    kernels = [reader, weight_reader, compute, writer]
    spec = E.ProgramSpec(
        name="conv2d",
        kernels=kernels,
        dataflow_buffers=dfbs,
        scratchpads=scratchpads,
        semaphores=semaphores,
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=[k.unique_id for k in kernels], target_nodes=core_set)],
    )

    # Cluster (m, n) = cores[n*g_m + m]: the rounds of M group m, the channel tiles of N group n.
    num_rounds, round_start, col_start, band_first, band_sticks, band_rows = {}, {}, {}, {}, {}, {}
    round_rot = {}  # the round cluster (m, n) starts at (Plan.round_rot)
    for n in range(plan.g_n):
        for m in range(plan.g_m):
            core = cores[n * plan.g_m + m]
            round_start[core], num_rounds[core] = plan.group_rounds(m)
            col_start[core] = n * plan.n_b
            band_first[core], band_sticks[core] = plan.band_of(m)
            band_rows[core] = plan.band_rows_of(m)
            round_rot[core] = plan.round_rot(n, num_rounds[core])
    for n, group_pads in pads.items():  # a pad has no rounds and no band; its bias is group n's
        for core in group_pads:
            round_start[core], num_rounds[core], col_start[core] = 0, 0, n * plan.n_b
            band_first[core], band_sticks[core], band_rows[core] = 0, 0, 0
            round_rot[core] = 0
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(
                kernel="reader",
                runtime_arg_values={
                    "num_rounds": num_rounds,
                    "round_start": round_start,
                    "band_first": band_first,
                    "band_sticks": band_sticks,
                    "band_rows": band_rows,
                    **({"round_rot": round_rot} if rotated else {}),
                },
            ),
            E.KernelRunArgs(kernel="weight_reader", runtime_arg_values={"col_start": col_start, **wmc_values}),
            E.KernelRunArgs(
                kernel="compute",
                runtime_arg_values={
                    "num_rounds": num_rounds,
                    "band_rows": band_rows,
                    **({"col_start": col_start} if out_shadow else {}),
                    # a fused plan without the wave waits for its resident slice once (one share)
                    **(
                        {"wmc_shares": wmc_values["wmc_num_inj"] if plan.wmc else {c: 1 for c in num_rounds}}
                        if wmc_progressive(plan) or wmc_sub_major(plan) or plan.mb2
                        else {}
                    ),
                },
            ),
            E.KernelRunArgs(
                kernel="writer",
                runtime_arg_values={
                    "num_rounds": num_rounds,
                    "round_start": round_start,
                    "col_start": col_start,
                    **({"round_rot": round_rot} if rotated else {}),
                },
            ),
        ]
    )
    return spec, run_args, tensor_indices
