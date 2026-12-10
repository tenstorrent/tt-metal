# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts for permute (ttnn.ProgramSpec; Quasar runs nothing else).

One call builds and dispatches exactly one ProgramSpec, of the regime `regimes.pick` names for the
layout, the canonical rank-4 permutation `p` (output dim k is input dim p[k]) and where the input lies:

    PageCopy           RM with W last, or TILE with H and W in place: input page src(j) -> output page j
                       reader harts -> cb_staged_pages -> writer harts (no compute kernel)
    TileRowGather      TILE, W last, H from a leading dim: an output tile assembled from <= 32 input
                       tile-rows (2 face-row reads per row) -> cb_gathered_tiles -> whole-tile write
    RowTranspose       RM, W moves: a stripe of 32 q-rows x stripe_width_tiles*32 columns ->
                       cb_stripe_rows -> tilize -> cb_stripe_tiles -> transpose -> cb_out_rows -> in the
                       bank-run domain (`bank_run_domain`) the tile packed whole and one write per DRAM bank
                       run of output pages; elsewhere pack-untilized and one row segment per valid output row.
                       Units are (b1, k, b2, i): slab dim b1, w-chunk k, slab dim b2, q-stripe i
    TileTranspose      TILE, H and W swapped: whole tile -> cb_input_tiles -> transpose -> cb_output_tiles
                       -> whole tile
    TileSlabTranspose  TILE, W moves otherwise: an M tile read whole or gathered by face rows ->
                       transpose -> written whole or scattered by face rows
    TileColumnGather   TileSlabTranspose's whole-read, scattered-row calls with few valid columns: no compute kernel
                       and no ring; each input tile's valid columns regrouped by the data-movement harts' loads and
                       stores into transposed rows, each written as two face rows (kernels/permute_gather.cpp)
    TileTransposeInPlace  TILE, H the input's last-but-one dim moved last (p[3] = 2: whole-tile reads), the input
                       interleaved in L1 with one bank a cluster (`in_place_layout`): each cluster's NEOs transpose its
                       own bank's tiles where they lie (cb_input_tiles borrowed from the input, credited by the
                       compute kernel itself) -> cb_output_tiles -> written whole, or scattered by face rows
                       (kernels/permute_in_place_compute.cpp, kernels/permute_in_place_writer.cpp)

Every kernel addresses the tensors from strides this file computes; there is no shape literal in a kernel.
Every knob of how a call's work is blocked and buffered is one constant (or one function) here and reaches the
kernels as one compile-time argument:

    THREAD_PLANS                  (R readers, C NEOs, W writers) per regime
    PAGE_RING_ENTRIES_PER_THREAD  ring depth per hart pair (PageCopy, TileRowGather)
    STRIPE_DEPTH                  stripes per NEO in cb_stripe_rows (RowTranspose)
    OUT_DEPTH_BLOCKS              blocks of TRANSPOSE_BLOCK_TILES per NEO in the tile rings
    TRANSPOSE_BLOCK_TILES         tiles transposed into DEST per section
    WHOLE_PAGE_OP_ENTRIES         entries of one explicit-sync op of whole-page transfers (whole_page_sides)
    GATHER_STAGE_ROWS             64-B staging rows per hart of TileColumnGather before a flush
    GATHER_READ_SLOTS             tile slots per hart of TileColumnGather's read path
    in_place_layout()             TileTransposeInPlace's NEOs, writer harts and DEST block, or None where the input
                                  is not bank-local or a bank's share does not fit one ring
    stripe_width_tiles_of()       stripe width in tiles: the coarsest that gives every cluster a round; for a
                                  DRAM-bound call the narrowest (down to one NoC word of a row) on at most
                                  DRAM_BOUND_CLUSTERS clusters; capped by the ring and the L1 budget
    transaction_ids()             the transaction id of each explicit-sync hart's transfers
    whole_page_sides()            which whole-page sides move in explicit-sync ops (all but one carve-out)
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import ttnn

from . import regimes

KERNEL_DIR = Path(__file__).parent / "kernels"
E = ttnn.experimental

# ---------------------------------------------------------------------------
# Knobs (single source of truth)
# ---------------------------------------------------------------------------

# (R readers, C NEOs, W writers) per cluster; C = 0: no compute kernel.
# RowTranspose and TileSlabTranspose give the heavier NoC side 4 harts (which forces C = 4: R | C, W | C).
# TileTranspose: (2, 2, 2), with the whole tiles in explicit-sync ops (whole_page_sides): one reader hart, one NEO
# and one writer hart per lane, the reader on the early DM harts (a kernel with more threads takes the lower DMs,
# equal counts go by name, and the last two DM harts start after the others). It measured faster than (4, 4, 2) on
# YOLOv8's tile transposes.
# TileSlabTranspose keeps the transfer-count rule (thread_plan_of) with its whole-tile reads explicit: a scatter
# writes 2 W face rows a tile, so its writers bind from two columns on, and a call of one or two columns is
# TileColumnGather's.
# PageCopy: (2, 0, 2) where the copy is bound by transactions (row-major pages, or any tensor in L1); (1, 0, 1)
# where whole tiles stream from DRAM and the DRAM bytes bind (there a second hart pair measured slower).
THREAD_PLANS = {
    "PageCopy": (2, 0, 2),
    "PageCopy_byte_bound": (1, 0, 1),
    "TileRowGather": (3, 0, 3),
    "TileTranspose": (2, 2, 2),
    "write_heavy": (2, 4, 4),
    "read_heavy": (4, 4, 2),
    # One data-movement kernel on every user hart, no compute kernel: the regroup scales with the harts.
    "TileColumnGather": (6, 0, 0),
    # (0, C, W): no reader kernel (the input ring is the input's own bank, credited by the compute kernel); C the most
    # NEOs of 1 and 2 up to the bank's slots M (in_place_layout), W = 4 writer harts, a multiple of C: a NEO posts its
    # blocks to W / C tile counters in turn. Two NEOs with two writer harts each measured the fastest of the plans
    # tried: the writes are what such a call waits for, and four NEOs or six writer harts gained nothing more.
    "TileTransposeInPlace": (0, 2, 4),
}
PAGE_RING_ENTRIES_PER_THREAD = 4
STRIPE_DEPTH = 2
OUT_DEPTH_BLOCKS = 2
TRANSPOSE_BLOCK_TILES = 4
# Entries of one explicit-sync op of whole-page transfers (whole_page_sides): reserve (wait), this many reads
# (writes) on the hart's own transaction id, one barrier (flush), push (pop). It divides one tile counter's share of
# every ring that carries such ops (the tile rings: 8 entries a NEO; PageCopy: 4 a hart pair). Ops of 4 measured
# faster than ops of 1, of 2 and of 8, and than two transaction ids used in turn.
WHOLE_PAGE_OP_ENTRIES = 4
# TileColumnGather: a hart's 64-B staging rows (transposed rows) before it waits for its writes to leave L1
# and reuses them, and its tile slots for the tiles it reads over the NoC (a DRAM input), whose valid faces are
# read GATHER_READ_SLOTS tiles at a time behind one barrier.
GATHER_STAGE_ROWS = 32
GATHER_READ_SLOTS = 8
TILE_COLUMN_GATHER_TRID_BASE = 1  # hart t tags its transfers 1 + t (user ids 1..6)

# Limits of the mechanisms and of a Quasar cluster; Python has no query for these.
FREE_DM_HARTS = 6  # of 8: DM0 serves the ring interrupts, DM1 the remapper
DFB_MAX_RING_BYTES = 1_048_560  # one ring, at most 1 MiB - 16 B
NOC_MAX_BURST_BYTES = 256 * 256  # one implicit-sync entry is one NoC packet (noc_parameters.h:395-396)
DEST_TILES_HALF_SYNC_16B = 8  # bf16 tiles in one half-sync DEST section
L1_RESERVE_BYTES = 262_144  # left free in a cluster's L1 beyond the rings and the L1 tensors
USER_TXN_ID_MAX = 7  # dataflow_buffer_config.h: user kernels own transaction ids [0, 7], the ring runtime the rest

# RowTranspose's stripe width (stripe_width_tiles_of).
# One NoC payload word (2,048 bit); NOC_MAX_BURST_BYTES is 256 of them. A stripe's row chunk is never narrower:
# row reads of half a word and of a quarter made the call slower than reads of one word.
NOC_WORD_BYTES = 256
# What one DRAM transfer of a cluster weighs, in DRAM bytes. A call is DRAM-bound on n clusters while
#     n x the DRAM bytes of its heavier direction >= this x its DRAM transfers (reads and writes),
# that is, while n clusters pass its transfers faster than the DRAM moves the bytes. A relative weight, not a rate:
# it is set between the cluster counts at which YOLOv8l's stem permute, (1,16,640,640) dims (0,2,3,1) row-major in
# DRAM, and its half-width variant (1,16,640,320) were seen to be bound by their clusters and by the DRAM. A call
# far under it is bound by its clusters, and there a narrower stripe only adds reads.
DRAM_TRANSFER_WEIGHT_BYTES = 4_480
# The most clusters a DRAM-bound RowTranspose call engages. The DRAM is saturated by a few clusters, and every
# cluster beyond what the engines need only adds R first stripes to what is read before any stripe is complete.
# Of the counts tried from 8 to 32 on YOLOv8l's stem permute, 20 was the fastest, and the gain is not monotone
# beyond it. A tile of the bank-run mode costs its cluster the same whatever the call, so the count is the
# regime's, not that call's. A call that is not DRAM-bound keeps the whole grid.
DRAM_BOUND_CLUSTERS = 20

REGIME_IDS = {name: i for i, name in enumerate(regimes.REGIMES)}


def _regime_macro(name):
    """`TileSlabTranspose` -> `PERMUTE_TILE_SLAB_TRANSPOSE`: the define a kernel tests PERMUTE_REGIME against."""
    return "PERMUTE_" + re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper()


# Every regime id reaches the kernels as a define, so the ids have one source (regimes.REGIMES' order).
REGIME_DEFINES = {_regime_macro(name): str(i) for name, i in REGIME_IDS.items()}


def validate_thread_plan(threads, regime=None):
    r, c, w = threads
    if regime == "TileColumnGather":  # one data-movement kernel of r harts, no ring
        if not (c == 0 and w == 0 and 1 <= r <= FREE_DM_HARTS):
            raise ValueError(f"permute: thread plan (R, C, W) = {threads}: TileColumnGather needs (1..6, 0, 0)")
        return
    if c == 0:  # a DM -> DM STRIDED ring: reader hart t and writer hart t share one tile counter
        ok = r == w and r >= 1 and r + w <= FREE_DM_HARTS
        need = "R = W and R + W <= 6"
    else:
        ok = c in (1, 2, 4) and r >= 1 and w >= 1 and r + w <= FREE_DM_HARTS and c % r == 0 and c % w == 0
        need = "C in {1, 2, 4}, R + W <= 6, R | C, W | C"
    if not ok:
        raise ValueError(f"permute: thread plan (R, C, W) = {threads}: need {need}")


def thread_plan_of(regime, read_transfers, write_transfers, *, page_bytes=0, tile_bytes=0, in_l1=False):
    if regime == "PageCopy":
        byte_bound = not in_l1 and page_bytes >= tile_bytes
        return THREAD_PLANS["PageCopy_byte_bound" if byte_bound else "PageCopy"]
    if regime in ("RowTranspose", "TileSlabTranspose"):
        # A tie goes to the writers: the stripe-width rule narrows YOLOv8l's stem permute, (1,16,640,640) dims
        # (0,2,3,1), to exactly as many row reads as bank runs, and there (2, 4, 4) measured the faster.
        return THREAD_PLANS["write_heavy" if write_transfers >= read_transfers else "read_heavy"]
    return THREAD_PLANS[regime]


# ---------------------------------------------------------------------------
# Call geometry
# ---------------------------------------------------------------------------


def canonical_dims(shape, dims):
    """`dims` as a list of indices in [0, rank): a negative entry counts from the last dimension (d + rank). Refuses a
    `dims` that does not have one entry per dimension, has an entry outside [-rank, rank - 1], or names a dimension
    twice."""
    rank = len(shape)
    try:
        dims = list(dims)
    except TypeError as exc:
        raise ValueError(f"permute: dims must be a list or tuple of ints, got {type(dims).__name__}") from exc
    if len(dims) != rank:
        raise ValueError(f"permute: dims {dims} has {len(dims)} entries; the tensor has rank {rank}")
    canon = []
    for d in dims:
        if isinstance(d, bool) or not isinstance(d, int):
            raise ValueError(f"permute: dims entries must be ints, got {d!r}")
        if not -rank <= d < rank:
            raise IndexError(f"permute: dims entry {d} outside [{-rank}, {rank - 1}]")
        canon.append(d + rank if d < 0 else d)
    if sorted(canon) != list(range(rank)):
        raise ValueError(f"permute: dims {dims} names a dimension twice")
    return canon


def _strides(sizes):
    out, acc = [0] * len(sizes), 1
    for k in range(len(sizes) - 1, -1, -1):
        out[k] = acc
        acc *= sizes[k]
    return out


def _cdiv(a, b):
    return -(-a // b)


def l1_budget_bytes(input_tensor, output_tensor_pages, output_aligned_page, grid):
    """The per-cluster bytes the rings may take: the unreserved L1, less a reserve, less this call's
    tensors' share of each L1 bank when they live in L1 (one bank per cluster of the grid)."""
    budget = ttnn.get_max_worker_l1_unreserved_size() - L1_RESERVE_BYTES
    banks = max(1, grid.x * grid.y)
    if input_tensor.memory_config().buffer_type == ttnn.BufferType.L1:
        budget -= _cdiv(input_tensor.buffer_num_pages(), banks) * input_tensor.buffer_aligned_page_size()
        budget -= _cdiv(output_tensor_pages, banks) * output_aligned_page
    return budget


def stripe_width_tiles_of(
    wt, C, tile_bytes, budget, cap=None, *, row_bytes_per_tile, clusters, slab_stripes, dram_bound
):
    """(stripe_width_tiles, Kw, the most clusters to engage) of a RowTranspose call whose W is `wt` tiles. Under
    the ring's and the L1 budget's caps, and never under one NoC word of a row:
      1. occupancy: the coarsest stripe that still gives every cluster of the grid a round of C stripes
         (`slab_stripes` = slabs x Qs stripes exist when W is one chunk);
      2. first fill: where the call is DRAM-bound on at most DRAM_BOUND_CLUSTERS clusters
         (`dram_bound(swt, kw, n)`), the narrowest such stripe, down to one NoC word, on those clusters; where it
         is DRAM-bound only on more, the narrowest such stripe on the grid. Every engaged reader hart reads one
         stripe before any stripe is complete, and until then the DRAM write side, such a call's bound, has
         nothing to write.
    `cap` pins the width's cap instead (a test turning the knob); the clusters follow the same rule."""
    cap_ring = DFB_MAX_RING_BYTES // (STRIPE_DEPTH * C * tile_bytes)
    out_rows_bytes = OUT_DEPTH_BLOCKS * TRANSPOSE_BLOCK_TILES * C * tile_bytes
    cap_budget = (budget - out_rows_bytes) // (C * tile_bytes * (STRIPE_DEPTH + 1))
    coarsest = min(cap_ring, cap_budget)
    if coarsest < 1:
        raise NotImplementedError("permute: a one-tile stripe does not fit this cluster's L1 budget")

    def chunks(swt_cap):
        kw = _cdiv(wt, swt_cap)
        return _cdiv(wt, kw), kw

    few = min(clusters, DRAM_BOUND_CLUSTERS)
    if cap:
        pinned = chunks(min(coarsest, cap))
        return (*pinned, few if dram_bound(*pinned, few) else clusters)
    word = min(coarsest, max(1, _cdiv(NOC_WORD_BYTES, row_bytes_per_tile)))  # tiles of one NoC word of a row
    # 1. Kw chunks give slab_stripes x Kw stripes; C x clusters of them are a round for every cluster.
    kw_grid = _cdiv(C * clusters, slab_stripes)
    swt_cap = min(coarsest, max(word, _cdiv(wt, kw_grid)))
    # 2. The narrowest stripe, from one NoC word up, at which the call is DRAM-bound: on `few` clusters, or, a
    #    call that needs more of them for that, on the grid.
    for n in dict.fromkeys((few, clusters)):
        for narrow in range(word, swt_cap + 1):
            if dram_bound(*chunks(narrow), n):
                return (*chunks(narrow), n)
    return (*chunks(swt_cap), clusters)


def dram_banks(device):
    """The allocator's DRAM bank count: interleaved page j lives in bank j mod this (the kernels' NUM_DRAM_BANKS;
    the writer checks the two agree)."""
    return ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks


def bank_run_domain(in_dram, S_q, elem, ow, face_row_bytes, slot_bytes, banks):
    """RowTranspose writes one NoC write per DRAM bank run of output pages when the transposed tile, packed in TILE
    format, holds the pages of a bank at the slot stride:
    (1) the output is in DRAM (it lives in the input's buffer); an L1 output has a bank per cluster;
    (2) an output page (S_q elements, the output's last dim) fits one face row, so it is one face row of the tile;
    (3) consecutive w are consecutive output pages (`ow` == 1), so the pages of one bank are w, w+banks, ...;
    (4) the output's slot (its page aligned to the DRAM alignment) is `banks` face rows, so those pages, `banks`
        face rows apart in the tile, are one slot apart in the bank. The slot padding takes the face rows of the
        other banks' pages: it is the output buffer's own page padding, never read.
    Every number comes from a query (the tile's face shape, the DRAM alignment, the allocator's bank count)."""
    return in_dram and S_q * elem <= face_row_bytes and ow == 1 and slot_bytes == banks * face_row_bytes


def bank_run_writes(S_w, kw, swt, tile_cols, face_rows, banks, slot_bytes):
    """(writes, DRAM bytes) of one slab's bank runs: per tile of the stripe, per face of up to face_rows valid rows,
    one write per bank, from its first page's slot to its last page's end. The DRAM moves a run's slots whole (its
    alignment is its beat): a run of 8 slots, 480 B sent, takes what 512 B take, so the bytes counted are the slots'."""
    writes = written = 0
    for k in range(kw):
        for t in range(swt):
            valid = max(0, min(tile_cols, S_w - (k * swt + t) * tile_cols))
            for g0 in range(0, valid, face_rows):
                n = min(face_rows, valid - g0)
                for b in range(min(banks, n)):
                    writes += 1
                    written += _cdiv(n - b, banks) * slot_bytes
    return writes, written


def transaction_ids(R, W, reader_explicit, writer_explicit):
    """(reader base, reader step, writer base, writer step): hart t of a kernel tags its explicit-sync transfers
    base + step * t. A cluster keeps one count of outstanding transfers per id for all of its data-movement harts,
    reads and writes alike, and a barrier or a flush on an id waits for all of them: so every explicit-sync hart
    takes an id of its own, the reader's harts 1..R and the writer's R+1..R+W (on one shared id a stripe's read
    barrier waited for the cluster's writes to be acknowledged). An implicit-sync side keeps id 0. A step of 0 leaves
    the kernel a constant id."""
    reader = (1, 1) if reader_explicit else (0, 0)
    writer = (1 + R, 1) if writer_explicit else (0, 0)
    ids = (*reader, *writer)
    assert max(ids[0] + ids[1] * (R - 1), ids[2] + ids[3] * (W - 1)) <= USER_TXN_ID_MAX, (ids, R, W)
    return {
        "reader_trid_base": ids[0],
        "reader_trid_step": ids[1],
        "writer_trid_base": ids[2],
        "writer_trid_step": ids[3],
    }


def whole_page_sides(regime, *, tile, in_l1, gather=False, scatter=False):
    """(reader, writer): whether each side of the call moves whole pages in explicit-sync ops of
    WHOLE_PAGE_OP_ENTRIES instead of one implicit-sync transfer per entry. An implicit-sync ring costs DM0 a set-up
    for every hart on it before the kernels start, and a credit post per transfer. The whole-page sides: PageCopy
    both, TileTranspose both, TileRowGather its writer, TileSlabTranspose the reader when q = H (no gather) and the
    writer when the output's H is w (no scatter).
    The carve-out: PageCopy of row-major pages in DRAM keeps implicit sync on both sides. There explicit ops measured
    slower, on either side or on both (each op waits for DRAM round trips behind its barrier, and the ring holds 4
    entries a hart); everywhere else they measured faster."""
    if regime == "PageCopy":
        both = tile or in_l1
        return both, both
    if regime == "TileTranspose":
        return True, True
    if regime == "TileRowGather":
        return False, True
    if regime == "TileSlabTranspose":
        return not gather, not scatter
    return False, False


_L1_BANK_CORES = {}


def l1_bank_cores(tensor, banks_used):
    """[logical core of L1 bank k for k < banks_used] of `tensor`'s device, or None where a cluster holds more than
    one L1 bank. Read from the allocator's page placement (ttnn's reports binding): page k < NB of an interleaved L1
    tensor lives in bank k. The whole map is kept per device once one tensor shows every bank; until then `tensor`'s
    own pages show the banks it uses (the same cores: a bank does not move)."""
    device = tensor.device()
    key = device.id()
    if key not in _L1_BANK_CORES:
        from ttnn._ttnn import reports

        info = reports.get_device_info(device)
        if info.num_banks_per_storage_core != 1:
            return None
        nb, address = info.l1_num_banks, tensor.buffer_address()
        cores = {
            page.page_index: ttnn.CoreCoord(page.core_x, page.core_y)
            for page in reports.get_buffer_pages(device)
            if page.address == address and page.buffer_type == ttnn.BufferType.L1 and page.page_index < nb
        }
        if len(cores) == nb:
            _L1_BANK_CORES[key] = [cores[k] for k in range(nb)]
        elif all(k in cores for k in range(banks_used)):
            return [cores[k] for k in range(banks_used)]
        else:
            return None
    return _L1_BANK_CORES[key][:banks_used]


def _in_place_blocks(per_neo, extra_neos, t, block):
    """NEO t's DEST blocks in TileTransposeInPlace (permute_common.hpp, InPlaceSchedule): per_neo ring entries, and
    for t < extra_neos the bank's slot past the ring, which closes the last block (block + 1 tiles when per_neo is a
    multiple of block)."""
    tiles = per_neo + (t < extra_neos)
    blocks = per_neo // block if (t < extra_neos and per_neo % block == 0) else _cdiv(tiles, block)
    return [block] * (blocks - 1) + [tiles - block * (blocks - 1)]


def in_place_layout(input_tensor, grid, out_pages, threads=None):
    """TileTransposeInPlace's layout of a call whose input is interleaved in L1 (regimes.takes, `bank_local`), or
    None where it cannot take it: a cluster holds more than one L1 bank, a bank that holds a page is off `grid`, a
    bank's M slots exceed one ring (they are the input ring), or the output ring that holds every block of the
    cluster exceeds one ring or the L1 budget (the writers never flush before a pop: nothing is packed into a slot
    twice). `threads` = (0, C, W) turns the plan for tests.

    Bank b holds pages b, b + NB, ... back to back at the buffer's address: M = ceil(pages / NB) slots, a bank with
    fewer pages leaving its last slot unused (in its allocation; transposed, never written). The ring is C * per_neo
    entries, NEO t taking slots t, t + C, ...; with M = C * per_neo + e, NEO t < e also takes slot C * per_neo + t.
    The DEST block is the largest of TRANSPOSE_BLOCK_TILES halved that leaves the busiest writer hart (one tile
    counter of the output ring) the fewest tiles: the writes are what the call waits for, so the more even deal to the
    writer harts is the faster."""
    mc = input_tensor.memory_config()
    if mc.buffer_type != ttnn.BufferType.L1 or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return None
    pages = input_tensor.buffer_num_pages()
    nb = ttnn.get_memory_view(input_tensor.device(), ttnn.BufferType.L1).num_banks
    cores = l1_bank_cores(input_tensor, min(nb, pages))
    if cores is None:
        return None
    on_grid = {(x, y) for x in range(grid.x) for y in range(grid.y)}
    placed = {(c.x, c.y) for c in cores}
    if len(placed) != len(cores) or not placed <= on_grid:
        return None
    M = _cdiv(pages, nb)
    page = input_tensor.buffer_aligned_page_size()
    tile_bytes = input_tensor.tile.get_tile_size(input_tensor.dtype)
    if M * page > DFB_MAX_RING_BYTES:
        return None
    _, C_most, W = THREAD_PLANS["TileTransposeInPlace"]
    if threads is not None:
        _, C, W = threads
    else:
        C = max(c for c in (1, 2, 4) if c <= C_most and c <= M)
    if not (C in (1, 2, 4) and C <= M and W % C == 0 and 1 <= W <= FREE_DM_HARTS):
        raise ValueError(
            f"permute: TileTransposeInPlace plan (0, {C}, {W}) for {M} slots a bank: need C in "
            f"{{1, 2, 4}}, C <= M, C | W, W <= {FREE_DM_HARTS}"
        )
    per_neo, extra_neos = divmod(M, C)
    r = W // C

    def busiest_counter(block):
        return max(sum(_in_place_blocks(per_neo, extra_neos, t, block)[tau::r]) for t in range(C) for tau in range(r))

    halvings = [TRANSPOSE_BLOCK_TILES >> k for k in range(TRANSPOSE_BLOCK_TILES.bit_length())]
    block = min(halvings, key=busiest_counter)
    assert block + 1 <= DEST_TILES_HALF_SYNC_16B  # a last block with the slot past the ring
    per_counter = busiest_counter(block)
    ring_bytes = per_counter * W * tile_bytes
    budget = l1_budget_bytes(input_tensor, out_pages, tile_bytes, grid)
    if ring_bytes > min(DFB_MAX_RING_BYTES, budget):
        return None
    return {
        "cores": cores,
        "banks": nb,
        "pages": pages,
        "slots": M,
        "page": page,
        "C": C,
        "W": W,
        "per_neo": per_neo,
        "extra_neos": extra_neos,
        "block": block,
        "out_entries_per_counter": per_counter,
    }


def split_units(num_units, grid, round_size, max_clusters=None):
    """(core set, {core: units}, {core: first unit}), whole rounds of `round_size` units per cluster
    (only the last engaged cluster can end on a short round). `max_clusters`: the rounds go to at most that many
    clusters, the grid's first ones row-wise."""
    rounds = _cdiv(num_units, round_size)
    cores = grid
    if max_clusters is not None and max_clusters < grid.x * grid.y:
        cores = ttnn.num_cores_to_corerangeset(max_clusters, grid, True)
    _, all_cores, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(cores, rounds, row_wise=True)
    counts, starts, start = {}, {}, 0
    for group, per_core in ((group_1, per_core_1), (group_2, per_core_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            n = min(per_core * round_size, num_units - start)
            counts[core], starts[core] = n, start
            start += n
    assert start == num_units, (start, num_units)
    return all_cores, counts, starts


@dataclass
class CallPlan:
    """Everything a call's program is built from."""

    regime: str
    threads: tuple
    S: list  # rank-4 input sizes
    p: list  # rank-4 permutation
    tile: bool
    grid: object
    num_units: int
    round_size: int
    core_set: object = None
    counts: dict = field(default_factory=dict)
    starts: dict = field(default_factory=dict)
    knobs: dict = field(default_factory=dict)  # the plan's choices by name (what a test reads; no kernel does)
    ct_args: dict = field(default_factory=dict)
    rings: list = field(
        default_factory=list
    )  # (name, entry_bytes, entries, explicit sides: a tuple of "reader"/"writer")
    read_transfers: int = 0  # NoC transfers of the call, per direction (thread_plan_of gives the heavier more harts)
    write_transfers: int = 0
    in_l1: bool = False
    write_runs: bool = False  # RowTranspose in the bank-run domain: each write is a run of DRAM slots
    dram_bound: bool = False  # RowTranspose: the clusters issue the transfers faster than the DRAM moves the bytes
    max_clusters: object = None  # RowTranspose, DRAM-bound: the most clusters engaged (None: the grid)
    gather: dict = field(default_factory=dict)  # TileColumnGather: own (the tiles are gathered in place)
    scratch_bytes: int = 0  # TileColumnGather: the scratchpad of a cluster
    in_place: dict = field(default_factory=dict)  # TileTransposeInPlace: in_place_layout()


def plan_call(input_tensor, dims, *, split=None, grid=None, threads=None, swt_cap=None):
    """The CallPlan of `permute(input_tensor, dims)`. `split` (a regime's name), `grid`, `threads` and `swt_cap` turn
    knobs for tests."""
    shape = list(input_tensor.shape)
    rank = len(shape)
    canon = canonical_dims(shape, dims)
    lead = 4 - rank
    S = [1] * lead + shape
    p = list(range(lead)) + [d + lead for d in canon]
    tile = input_tensor.layout == ttnn.TILE_LAYOUT
    if grid is None:
        grid = input_tensor.device().compute_with_storage_grid_size()
    in_l1 = input_tensor.memory_config().buffer_type == ttnn.BufferType.L1
    in_place = None
    # A plan given with a reader kernel (a test's knob) is not an in-place plan: such a call keeps the other splits.
    if tile and in_l1 and p[3] == 2 and (threads is None or threads[0] == 0):
        # The output's tile grid: the input's sizes in the new order (L1 budget of the output ring).
        th_, tw_ = input_tensor.tile.tile_shape
        O_ = [S[k] for k in p]
        out_pages_ = O_[0] * O_[1] * _cdiv(O_[2], th_) * _cdiv(O_[3], tw_)
        in_place = in_place_layout(
            input_tensor, grid, out_pages_, threads=threads if threads is not None and threads[0] == 0 else None
        )
    regime = regimes.pick(
        tile, p, split, columns=S[3], elem_bytes=input_tensor.element_size(), bank_local=in_place is not None
    )

    th, tw = input_tensor.tile.tile_shape
    fr, fc = input_tensor.tile.face_shape
    # A leading dim that is the input's H indexes tiles by h >> th_shift (tile row) and rows by h % th.
    th_shift = th.bit_length() - 1
    assert th == 1 << th_shift, f"permute: tile height {th} is not a power of two"
    elem = input_tensor.element_size()
    tile_bytes = input_tensor.tile.get_tile_size(input_tensor.dtype)
    O = [S[k] for k in p]

    # Page grids (4 levels) and their strides. RM: a page is a row, W lives inside it. TILE: a page is a tile.
    if tile:
        G = [S[0], S[1], _cdiv(S[2], th), _cdiv(S[3], tw)]
        OG = [O[0], O[1], _cdiv(O[2], th), _cdiv(O[3], tw)]
    else:
        G = [S[0], S[1], S[2], 1]
        OG = [O[0], O[1], O[2], 1]
    IGS, OGS = _strides(G), _strides(OG)
    in_pages, out_pages = math.prod(G), math.prod(OG)
    face = {
        "tile_rows": th,
        "face_rows": fr,
        "faces_per_row": tw // fc,
        "face_row_bytes": fc * elem,
        "face_bytes": fr * fc * elem,
    }

    plan = CallPlan(regime=regime, threads=(0, 0, 0), S=S, p=p, tile=tile, grid=grid, num_units=0, round_size=1)
    plan.in_l1 = in_l1
    ct = {}

    if regime in ("PageCopy", "TileTranspose"):
        # Output page j <- input page src(j) = sum_k og_k * IGS[p[k]]: a page map; TileTranspose transposes
        # each tile on the way.
        plan.num_units = out_pages
        ct.update({"og1": OG[1], "og2": OG[2], "og3": OG[3]})
        ct.update({f"ss{k}": IGS[p[k]] for k in range(4)})
        plan.read_transfers = plan.write_transfers = out_pages
    elif regime == "TileRowGather":
        # Output tile (o0, o1, ht', wt): row r' is output row h' = 32 ht' + r' (input dim p[2], a leading dim);
        # the output dim kh with p[kh] = 2 holds the input H coordinate (its tile row and row in tile).
        kh = p.index(2)
        assert kh in (0, 1)
        plan.num_units = out_pages
        ct.update({"og1": OG[1], "og2": OG[2], "og3": OG[3]})
        for k in (0, 1):
            ct[f"a{k}"] = IGS[p[k]]
            ct[f"sh{k}"] = th_shift if p[k] == 2 else 0
        ct.update({"row_dim": kh, "hs": IGS[p[2]], "o2": O[2], **face})
        rows = O[0] * O[1] * O[2] * OG[3]
        plan.read_transfers = 2 * rows
        plan.write_transfers = out_pages
    elif regime == "RowTranspose":
        q = p[3]
        b1, b2 = [d for d in (0, 1, 2) if d != q]
        k3 = p.index(3)
        S_q, S_w = S[q], S[3]
        wt = _cdiv(S_w, tw)
        qs = _cdiv(S_q, th)
        # Both RowTranspose plans run C = 4 NEOs; the stripe is sized for the plan's C before the plan's R and W
        # are chosen from the transfer counts the stripe width sets.
        C_plan = threads[1] if threads is not None else THREAD_PLANS["write_heavy"][1]
        out_aligned_page = _cdiv(O[3] * elem, ttnn.get_l1_alignment()) * ttnn.get_l1_alignment()
        budget = l1_budget_bytes(input_tensor, out_pages, out_aligned_page, grid)
        # Bank runs: the output lives in the input's buffer; its slot is its page aligned to the buffer's alignment.
        slab = S[b1] * S[b2]
        banks = dram_banks(input_tensor.device())
        slot = _cdiv(S_q * elem, ttnn.get_dram_alignment()) * ttnn.get_dram_alignment()
        runs = bank_run_domain(not in_l1, S_q, elem, OGS[k3], face["face_row_bytes"], slot, banks)
        clusters = grid.x * grid.y

        def transfers(swt_, kw_):
            """(reads, writes, read bytes, write bytes) of the call at a stripe width."""
            moved = slab * S_q * S_w * elem
            if runs:
                writes, written = bank_run_writes(S_w, kw_, swt_, tw, fr, banks, slot)
                return slab * S_q * kw_, slab * writes, moved, slab * written
            return slab * S_q * kw_, slab * S_w * qs, moved, moved

        def dram_bound(swt_, kw_, n):
            """At most n clusters pass the call's transfers faster than the DRAM moves its bytes
            (DRAM_TRANSFER_WEIGHT_BYTES); never a call on L1 tensors."""
            if in_l1:
                return False
            reads, writes, read_bytes, write_bytes = transfers(swt_, kw_)
            engaged = min(n, _cdiv(slab * kw_ * qs, C_plan))
            return engaged * max(read_bytes, write_bytes) >= DRAM_TRANSFER_WEIGHT_BYTES * (reads + writes)

        swt, kw, most = stripe_width_tiles_of(
            wt,
            C_plan,
            tile_bytes,
            budget,
            swt_cap,
            row_bytes_per_tile=tw * elem,
            clusters=clusters,
            slab_stripes=slab * qs,
            dram_bound=dram_bound,
        )
        plan.dram_bound = dram_bound(swt, kw, most)
        plan.max_clusters = most
        # Units (b1, k, b2, i), i fastest: the w-chunk outside the inner slab dim, so that the stripes a cluster
        # reads at one time are consecutive slabs, as they are when W is one chunk.
        plan.num_units = S[b1] * kw * S[b2] * qs
        ct.update({"mg1": kw, "mg2": S[b2], "mg3": qs})
        ct.update({"ib1": IGS[b1], "ib2": IGS[b2], "iq": IGS[q]})
        ob = {d: OGS[p.index(d)] for d in (b1, b2)}
        ct.update({"ob1": ob[b1], "ob2": ob[b2], "ow": OGS[k3]})
        ct.update(
            {"s_q": S_q, "s_w": S_w, "stripe_width_tiles": swt, "stripe_rows": th, "tile_cols": tw, "elem_bytes": elem}
        )
        plan.read_transfers, plan.write_transfers, _, _ = transfers(swt, kw)
        plan.write_runs = bool(runs)
        ct.update(face)
        ct.update(
            {
                "bank_runs": int(runs),
                "num_banks": banks,
                "slot_bytes": slot,
                "out_ring_per_neo": OUT_DEPTH_BLOCKS * TRANSPOSE_BLOCK_TILES,
            }
        )
        plan.knobs["stripe_width_tiles"] = swt
        plan.knobs["w_chunks"] = kw
        plan.knobs["stripe_depth"] = STRIPE_DEPTH
        plan.knobs["bank_runs"] = runs
        plan.knobs["max_clusters"] = most
    else:  # TileSlabTranspose, TileColumnGather, TileTransposeInPlace (the same geometry: M tiles of a slab)
        q = p[3]
        b1, b2 = [d for d in (0, 1, 2) if d != q]
        S_q, S_w = S[q], S[3]
        wt, qt = _cdiv(S_w, tw), _cdiv(S_q, th)
        gather = q != 2  # the q rows of an M tile come from different input tiles
        scatter = p[2] != 3  # the w rows of a transposed M tile go to different output tiles
        plan.num_units = S[b1] * S[b2] * wt * qt
        ct.update({"mg1": S[b2], "mg2": wt, "mg3": qt, "gather": int(gather), "scatter": int(scatter)})
        # Reader: input tile of (b1, b2, q, wt) = (b1 >> shb1) ib1 + (b2 >> shb2) ib2 + q-part + wt.
        ct.update(
            {"ib1": IGS[b1], "ib2": IGS[b2], "shb1": th_shift if b1 == 2 else 0, "shb2": th_shift if b2 == 2 else 0}
        )
        ct.update({"in_row_src": 1 if b1 == 2 else (2 if b2 == 2 else 0), "iq": IGS[q]})
        # Writer: output tile of (b1, b2, w, qt). Whole: the output tile grid is (.., .., wt, qt). Scatter: the
        # slab dim p[2] gives the output row; w sits at output dim k3 in {0, 1}.
        kpos = {d: p.index(d) for d in (b1, b2)}
        ct.update({"ob1": OGS[kpos[b1]], "ob2": OGS[kpos[b2]]})
        ct.update({"oshb1": th_shift if kpos[b1] == 2 else 0, "oshb2": th_shift if kpos[b2] == 2 else 0})
        ct.update({"out_row_src": 1 if kpos[b1] == 2 else (2 if kpos[b2] == 2 else 0)})
        ct.update({"ow": OGS[p.index(3)], "s_q": S_q, "s_w": S_w, **face})
        slab = S[b1] * S[b2]
        valid_q_rows = slab * S_q * wt
        valid_w_rows = slab * S_w * qt
        plan.read_transfers = 2 * valid_q_rows if gather else plan.num_units
        plan.write_transfers = 2 * valid_w_rows if scatter else plan.num_units
        if regime == "TileColumnGather":
            # The unit is an input tile (= its M tile: q = H). Each valid column is one transposed row, two face-row
            # writes (one when the tile has at most face_rows valid rows: the half of only padding rows is not moved).
            # On an L1 input whose banks are all on the grid's clusters (one bank a cluster: as many banks as
            # clusters), every tile is gathered in place by the cluster that holds it (the kernel finds its own
            # bank); otherwise the tiles go to the grid in contiguous ranges and their valid faces are read first.
            assert gather is False and scatter is True
            banks = ttnn.get_memory_view(input_tensor.device(), ttnn.BufferType.L1).num_banks
            own = in_l1 and banks == grid.x * grid.y
            last_rows = S_q - (qt - 1) * th
            halves = slab * S_w * (2 * qt - (1 if last_rows <= fr else 0))
            plan.write_transfers = halves
            # The read path reads, per tile half that holds valid rows, the faces that hold valid columns.
            reads = slab * wt * (2 * qt - (1 if last_rows <= fr else 0))
            plan.read_transfers = 0 if own else reads
            plan.gather = {"own": own}
            ct.update(
                {
                    "num_pages": plan.num_units,
                    "s1": S[1],
                    "ht": qt,
                    "wt": wt,
                    "tile_bytes": tile_bytes,
                    "elem_bytes": elem,
                    "own_path": int(own),
                    "extra_path": int(not own),
                    "stage_slots": GATHER_STAGE_ROWS,
                    "read_slots": GATHER_READ_SLOTS,
                    "trid_base": TILE_COLUMN_GATHER_TRID_BASE,
                }
            )
        if regime == "TileTransposeInPlace":
            return _in_place_plan(plan, in_place, ct, G, OGS, face)

    plan.threads = (
        tuple(threads)
        if threads is not None
        else thread_plan_of(
            regime,
            plan.read_transfers,
            plan.write_transfers,
            page_bytes=input_tensor.buffer_page_size(),
            tile_bytes=tile_bytes,
            in_l1=in_l1,
        )
    )
    validate_thread_plan(plan.threads, regime)
    R, C, W = plan.threads
    # Rounds: DM -> DM regimes deal whole rounds of R pages (R = W hart pairs); RowTranspose whole rounds
    # of C stripes (every NEO takes the same number of entries); the tile transposes deal single tiles.
    plan.round_size = {"PageCopy": R, "TileRowGather": R, "RowTranspose": C}.get(regime, 1)
    plan.core_set, plan.counts, plan.starts = split_units(plan.num_units, grid, plan.round_size, plan.max_clusters)
    if regime == "TileColumnGather" and plan.gather["own"]:
        # In place: every cluster of the grid runs and gathers the tiles of its own L1 bank(s), which the kernel
        # finds itself: the split above is not passed to it.
        plan.core_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]
        )

    if regime == "TileColumnGather":
        # No ring: each hart's staging rows, and on the read path its tile slots, are one scratchpad.
        plan.scratch_bytes = R * GATHER_STAGE_ROWS * 2 * face["face_row_bytes"] + (
            0 if plan.gather["own"] else R * GATHER_READ_SLOTS * tile_bytes
        )
        ct["gather_threads"] = R
        plan.knobs.update(
            {"thread_plan": list(plan.threads), "gather_stage_rows": GATHER_STAGE_ROWS, "in_place": plan.gather["own"]}
        )
        if not plan.gather["own"]:
            plan.knobs["gather_read_slots"] = GATHER_READ_SLOTS
        plan.ct_args = ct
        return plan
    # Rings: (ring name, entry bytes, entries, the sides that sync it explicitly). The whole-page sides move in
    # explicit-sync ops of WHOLE_PAGE_OP_ENTRIES unless whole_page_sides keeps them implicit.
    whole_read, whole_write = whole_page_sides(
        regime, tile=tile, in_l1=in_l1, gather=bool(ct.get("gather")), scatter=bool(ct.get("scatter"))
    )
    if regime == "PageCopy":
        align = ttnn.get_l1_alignment()
        entry = _cdiv(input_tensor.buffer_page_size(), align) * align
        # A whole entry is read from the input page's slot and written to the output page's (same page size).
        assert entry <= input_tensor.buffer_aligned_page_size(), (entry, input_tensor.buffer_aligned_page_size())
        plan.rings = [
            (
                "cb_staged_pages",
                entry,
                PAGE_RING_ENTRIES_PER_THREAD * R,
                ("reader",) * whole_read + ("writer",) * whole_write,
            )
        ]
        plan.knobs["page_ring_entries_per_thread"] = PAGE_RING_ENTRIES_PER_THREAD
    elif regime == "TileRowGather":
        plan.rings = [
            ("cb_gathered_tiles", tile_bytes, PAGE_RING_ENTRIES_PER_THREAD * R, ("reader",) + ("writer",) * whole_write)
        ]
        plan.knobs["page_ring_entries_per_thread"] = PAGE_RING_ENTRIES_PER_THREAD
    elif regime == "RowTranspose":
        swt = ct["stripe_width_tiles"]
        plan.rings = [
            ("cb_stripe_rows", swt * tile_bytes, STRIPE_DEPTH * C, ("reader",)),
            ("cb_stripe_tiles", tile_bytes, swt * C, ()),
            ("cb_out_rows", tile_bytes, OUT_DEPTH_BLOCKS * TRANSPOSE_BLOCK_TILES * C, ("writer",)),
        ]
        assert STRIPE_DEPTH * C * swt * tile_bytes <= DFB_MAX_RING_BYTES
    else:
        depth = OUT_DEPTH_BLOCKS * TRANSPOSE_BLOCK_TILES  # per NEO: whole blocks, so no block straddles the ring end
        # Every side of the tile transposes is explicit: the face-row sides assemble entries, the whole-tile sides
        # move them in explicit ops.
        plan.rings = [
            ("cb_input_tiles", tile_bytes, depth * C, ("reader",)),
            ("cb_output_tiles", tile_bytes, depth * C, ("writer",)),
        ]
    # One explicit op never straddles the end of a tile counter's share of its ring (a STRIDED ring of n entries
    # gives each of max(producer threads, consumer threads) counters n / that many entries; permute_common.hpp, Lanes).
    first, last = plan.rings[0], plan.rings[-1]
    ct["read_block"] = WHOLE_PAGE_OP_ENTRIES if whole_read else 0
    ct["write_block"] = WHOLE_PAGE_OP_ENTRIES if whole_write else 0
    assert not whole_read or (first[2] // max(R, C or R)) % WHOLE_PAGE_OP_ENTRIES == 0, (first, plan.threads)
    assert not whole_write or (last[2] // max(W, C or W)) % WHOLE_PAGE_OP_ENTRIES == 0, (last, plan.threads)
    if whole_read or whole_write:
        plan.knobs["whole_page_op_entries"] = WHOLE_PAGE_OP_ENTRIES
    assert THREAD_PLANS["write_heavy"][1] == THREAD_PLANS["read_heavy"][1]
    if C:
        assert TRANSPOSE_BLOCK_TILES <= DEST_TILES_HALF_SYNC_16B
        ct["transpose_block_tiles"] = TRANSPOSE_BLOCK_TILES
        plan.knobs["transpose_block_tiles"] = TRANSPOSE_BLOCK_TILES
        plan.knobs["out_depth_blocks"] = OUT_DEPTH_BLOCKS
    plan.knobs["thread_plan"] = list(plan.threads)
    plan.ct_args = ct
    return plan


# ---------------------------------------------------------------------------
# The ProgramSpec
# ---------------------------------------------------------------------------


def _dm_config(make, explicit_rings):
    hw = make()
    if explicit_rings:
        hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(disable_dfb_implicit_sync_for=explicit_rings)
    return hw


def _gather_program(plan, input_tensor, output_tensor):
    """TileColumnGather's (ProgramSpec, ProgramRunArgs, tensor_indices): one data-movement kernel on every hart of the
    plan, a scratchpad, no ring and no compute kernel."""
    own = plan.gather["own"]
    kernel = E.KernelSpec(
        unique_id="gather",
        source=str(KERNEL_DIR / "permute_gather.cpp"),
        hw_config=E.create_reader_datamovement_config(),
        num_threads=plan.threads[0],
        tensor_bindings=[
            E.TensorBinding(tensor_parameter_name="input", accessor_name="input"),
            E.TensorBinding(tensor_parameter_name="output", accessor_name="output"),
        ],
        scratchpad_bindings=[E.ScratchpadBinding(scratchpad_spec_name="pad", accessor_name="pad")],
        compile_time_args=plan.ct_args,
        runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["extra_start", "extra_count"]),
    )
    spec = E.ProgramSpec(
        name="permute_TileColumnGather",
        kernels=[kernel],
        scratchpads=[E.ScratchpadSpec(unique_id="pad", size_per_node=plan.scratch_bytes)],
        tensor_parameters=[
            E.TensorParameter(unique_id="input", spec=input_tensor.spec),
            E.TensorParameter(unique_id="output", spec=output_tensor.spec),
        ],
        work_units=[E.WorkUnitSpec(name="main", kernels=["gather"], target_nodes=plan.core_set)],
    )
    cores = ttnn.corerange_to_cores(plan.core_set, None, True)
    rt = {
        "extra_start": {c: 0 if own else plan.starts.get(c, 0) for c in cores},
        "extra_count": {c: 0 if own else plan.counts.get(c, 0) for c in cores},
    }
    run = E.ProgramRunArgs(kernel_run_args=[E.KernelRunArgs(kernel="gather", runtime_arg_values=rt)])
    return spec, run, {"input": 0, "output": 1}


def _in_place_plan(plan, ip, ct, G, OGS, face):
    """TileTransposeInPlace's CallPlan: the clusters of the banks that hold pages, each taking its bank's M
    slots; the slab geometry of the call (TileSlabTranspose's: its scatter writer's arguments) and the input page
    grid with the output strides of each input dim (the whole-tile writer: output page sum_d g_d os_d)."""
    p = plan.p
    assert not ct["gather"]  # p[3] = 2: the M tile is the input tile
    C, W = ip["C"], ip["W"]
    plan.in_place = ip
    plan.threads = (0, C, W)
    plan.read_transfers = 0
    plan.core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in ip["cores"]]).merge(ttnn.CoreRangeSet([]))
    nb = ip["banks"]
    plan.counts = {c: _cdiv(ip["pages"] - b, nb) for b, c in enumerate(ip["cores"])}
    plan.starts = {c: b for b, c in enumerate(ip["cores"])}
    ct.update(
        {
            "compute_threads": C,
            "writer_threads": W,
            "per_neo": ip["per_neo"],
            "extra_neos": ip["extra_neos"],
            "transpose_block_tiles": ip["block"],
            "num_banks": nb,
            "num_pages": ip["pages"],
            "g1": G[1],
            "g2": G[2],
            "g3": G[3],
            "writer_trid_base": 1,
            **face,
        }
    )
    ct.update({f"os{d}": OGS[p.index(d)] for d in range(4)})
    plan.knobs.update(
        {
            "thread_plan": [0, C, W],
            "transpose_block_tiles": ip["block"],
            "bank_slots": ip["slots"],
            "borrowed_entries": C * ip["per_neo"],
            "out_entries_per_counter": ip["out_entries_per_counter"],
        }
    )
    plan.ct_args = ct
    return plan


def _in_place_program(plan, input_tensor, output_tensor):
    """TileTransposeInPlace's (ProgramSpec, ProgramRunArgs, tensor_indices): the input ring borrowed from the input
    tensor's bank and credited by the compute kernel (its producer and its consumer), the output ring drained by the
    writer harts; no reader kernel."""
    ip = plan.in_place
    C, W = ip["C"], ip["W"]
    defines = {**REGIME_DEFINES, "PERMUTE_REGIME": str(REGIME_IDS[plan.regime])}
    options = E.KernelSpec.CompilerOptions(defines=defines)
    tile_bytes = input_tensor.tile.get_tile_size(input_tensor.dtype)
    dfbs = [
        E.DataflowBufferSpec(
            unique_id="cb_input_tiles",
            entry_size=ip["page"],
            num_entries=C * ip["per_neo"],
            data_format_metadata=input_tensor.dtype,
            borrowed_from="input",
        ),
        E.DataflowBufferSpec(
            unique_id="cb_output_tiles",
            entry_size=tile_bytes,
            num_entries=ip["out_entries_per_counter"] * W,
            data_format_metadata=input_tensor.dtype,
        ),
    ]
    kernels = [
        E.KernelSpec(
            unique_id="compute",
            source=str(KERNEL_DIR / "permute_in_place_compute.cpp"),
            # As every compute kernel here: nothing is multiplied, so the fidelity changes no value, but it must be
            # set; bf16 through a 16-bit DEST is exact.
            hw_config=E.ComputeHardwareConfig(fpu_math_fidelity=ttnn.MathFidelity.LoFi, enable_32_bit_dest=False),
            num_threads=C,
            compiler_options=options,
            dfb_bindings=[
                E.producer_of("cb_input_tiles", "compute_in"),
                E.consumer_of("cb_input_tiles", "compute_in"),
                E.producer_of("cb_output_tiles", "compute_out"),
            ],
            compile_time_args=plan.ct_args,
        ),
        E.KernelSpec(
            unique_id="writer",
            source=str(KERNEL_DIR / "permute_in_place_writer.cpp"),
            hw_config=_dm_config(E.create_writer_datamovement_config, ["cb_output_tiles"]),
            num_threads=W,
            compiler_options=options,
            dfb_bindings=[E.consumer_of("cb_output_tiles", "writer_in")],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
            compile_time_args=plan.ct_args,
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["bank"]),
        ),
    ]
    spec = E.ProgramSpec(
        name="permute_TileTransposeInPlace",
        kernels=kernels,
        dataflow_buffers=dfbs,
        tensor_parameters=[
            E.TensorParameter(unique_id="input", spec=input_tensor.spec),
            E.TensorParameter(unique_id="output", spec=output_tensor.spec),
        ],
        work_units=[E.WorkUnitSpec(name="main", kernels=["compute", "writer"], target_nodes=plan.core_set)],
    )
    run = E.ProgramRunArgs(kernel_run_args=[E.KernelRunArgs(kernel="writer", runtime_arg_values={"bank": plan.starts})])
    return spec, run, {"input": 0, "output": 1}


def create_program_artifacts(input_tensor, output_tensor, dims, *, split=None, grid=None, threads=None, swt_cap=None):
    """(ProgramSpec, ProgramRunArgs, tensor_indices) for one ttnn.generic_op([input, output], ...) call."""
    plan = plan_call(input_tensor, dims, split=split, grid=grid, threads=threads, swt_cap=swt_cap)
    if plan.regime == "TileColumnGather":
        return _gather_program(plan, input_tensor, output_tensor)
    if plan.regime == "TileTransposeInPlace":
        return _in_place_program(plan, input_tensor, output_tensor)
    R, C, W = plan.threads
    regime = plan.regime
    if plan.write_runs and output_tensor.buffer_aligned_page_size() != plan.ct_args["slot_bytes"]:
        raise RuntimeError(
            f"permute: the output's slot is {output_tensor.buffer_aligned_page_size()} B, the bank "
            f"runs were planned for {plan.ct_args['slot_bytes']} B"
        )
    defines = {**REGIME_DEFINES, "PERMUTE_REGIME": str(REGIME_IDS[regime])}
    options = E.KernelSpec.CompilerOptions(defines=defines)
    reader_explicit = [name for name, _, _, sides in plan.rings if "reader" in sides]
    writer_explicit = [name for name, _, _, sides in plan.rings if "writer" in sides]
    common = {
        "reader_threads": R,
        "compute_threads": C,
        "writer_threads": W,
        **plan.ct_args,
        **transaction_ids(R, W, bool(reader_explicit), bool(writer_explicit)),
    }

    dfbs = [
        E.DataflowBufferSpec(unique_id=name, entry_size=entry, num_entries=n, data_format_metadata=input_tensor.dtype)
        for name, entry, n, _ in plan.rings
    ]

    if C == 0:
        ((ring_name, *_),) = plan.rings
        reader_bindings = [E.producer_of(ring_name, "reader_out")]
        writer_bindings = [E.consumer_of(ring_name, "writer_in")]
    else:
        first, last = plan.rings[0][0], plan.rings[-1][0]
        reader_bindings = [E.producer_of(first, "reader_out")]
        writer_bindings = [E.consumer_of(last, "writer_in")]

    dm_schema = E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["unit_start", "num_units"])
    kernels = [
        E.KernelSpec(
            unique_id="reader",
            source=str(KERNEL_DIR / "permute_reader.cpp"),
            hw_config=_dm_config(E.create_reader_datamovement_config, reader_explicit),
            num_threads=R,
            compiler_options=options,
            dfb_bindings=reader_bindings,
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="input")],
            compile_time_args=common,
            runtime_arg_schema=dm_schema,
        )
    ]
    names = ["reader"]
    if C:
        compute_bindings = [
            E.consumer_of(plan.rings[0][0], "compute_in"),
            E.producer_of(plan.rings[-1][0], "compute_out"),
        ]
        if regime == "RowTranspose":
            # The tilized stripe: the compute kernel's own ring (produced and consumed by each NEO).
            compute_bindings += [
                E.producer_of("cb_stripe_tiles", "stripe_tiles"),
                E.consumer_of("cb_stripe_tiles", "stripe_tiles"),
            ]
        kernels.append(
            E.KernelSpec(
                unique_id="compute",
                source=str(KERNEL_DIR / "permute_compute.cpp"),
                # Nothing is multiplied, so the fidelity changes no value; it must be set (the simulator aborts on
                # an unset one). bf16 through a 16-bit DEST is exact.
                hw_config=E.ComputeHardwareConfig(fpu_math_fidelity=ttnn.MathFidelity.LoFi, enable_32_bit_dest=False),
                num_threads=C,
                compiler_options=options,
                dfb_bindings=compute_bindings,
                compile_time_args=common,
                runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units"]),
            )
        )
        names.append("compute")
    kernels.append(
        E.KernelSpec(
            unique_id="writer",
            source=str(KERNEL_DIR / "permute_writer.cpp"),
            hw_config=_dm_config(E.create_writer_datamovement_config, writer_explicit),
            num_threads=W,
            compiler_options=options,
            dfb_bindings=writer_bindings,
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
            compile_time_args=common,
            runtime_arg_schema=dm_schema,
        )
    )
    names.append("writer")

    spec = E.ProgramSpec(
        name=f"permute_{regime}",
        kernels=kernels,
        dataflow_buffers=dfbs,
        tensor_parameters=[
            E.TensorParameter(unique_id="input", spec=input_tensor.spec),
            E.TensorParameter(unique_id="output", spec=output_tensor.spec),
        ],
        work_units=[E.WorkUnitSpec(name="main", kernels=names, target_nodes=plan.core_set)],
    )
    dm_args = {"unit_start": plan.starts, "num_units": plan.counts}
    run = [E.KernelRunArgs(kernel="reader", runtime_arg_values=dm_args)]
    if C:
        run.append(E.KernelRunArgs(kernel="compute", runtime_arg_values={"num_units": plan.counts}))
    run.append(E.KernelRunArgs(kernel="writer", runtime_arg_values=dm_args))
    return spec, E.ProgramRunArgs(kernel_run_args=run), {"input": 0, "output": 1}
