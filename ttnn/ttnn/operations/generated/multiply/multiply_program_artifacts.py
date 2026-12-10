# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts (`ttnn.ProgramSpec`) for multiply: one program, reader / compute / writer on
every cluster that gets work, in one of four regimes chosen on the host (regimes.py):

    FlatStream       broadcast "none": a, b and out share page ids; the output's tiles are split into
                     contiguous runs over the clusters and streamed (every tensor crosses once).
    RowBcastStrips   broadcast "over_h": b has one tile row per image. Units are column strips
                     (n, g, c); the clusters get contiguous unit runs; a block is `rows x cols` tiles of
                     one image and row group, and b's `cols` tiles are read once per block and held while
                     compute walks the block's rows (b crosses G times, a and out once).
    ShardedLocal     both operands width-sharded in L1 (broadcast "none" or "over_h"): the shard is the
                     per-core block. a, b and out are DFBs borrowed from the resident shards (zero copy, no
                     NoC traffic at all); compute walks the whole local shard, b's window per image picked
                     by a tile offset into b's resident shard.
    BankLocal        every operand interleaved in L1 and its page p the output's page p: the cluster of
                     L1 bank k computes the pages that lie in bank k; a, b and out are DFBs borrowed from the
                     three tensors' slices of that bank (zero copy, no NoC traffic at all), read by index and
                     packed in place by the NEOs, the data-movement kernels returning at once.

`a_activation` ("silu" or None) is a compile-time switch of the compute kernel in every regime: with it the
product is silu(a) * b, the SiLU applied to a's tile in DEST before the multiply (same pass over the tile).

Every block knob is defined once here: the thread plans (FLAT_STREAM_PLAN, ROW_BCAST_PLAN, BLOCK_PLAN and the
rule `thread_plan`), STREAM_DEPTH and ROW_STREAM_DEPTH (`stream_depth`), BCAST_HANDSHAKE_TILES, B_WINDOW_DEPTH, and
the per-call `block_cols` and `row_groups` derivations; `tile_span_bytes` says what a tile of an image's last tile
row moves. Ring capacities, compile-time and runtime args derive from them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import ttnn

from . import regimes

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


# Thread plans (R readers, C NEOs, W writers) per cluster, by regime.
# FlatStream deals per tile and runs under any legal plan. Its compute chain costs a NEO far more a tile than
# the cluster's share of DRAM (most of all with the SiLU), so it takes the plan of tt-metal's own ops for
# compute-bound work: four NEOs. RowBcastStrips gives NEO t a contiguous sub-run of its cluster's column strips,
# walked by reader hart t (R == C, so hart t's ring counter is NEO t's) and by the writer hart serving NEO t: with
# one reader, NEO and writer a cluster the NEO's ring hand-shake alone bounded the call. ShardedLocal with b of
# a's shape deals its shard over C NEOs by the STRIDED rings (NEO t takes the shard's tiles t, t+C, ...), since
# with the SiLU one NEO a cluster was the bound; reader hart r holds the counters of NEOs r, r+R, ... and writer
# hart w those of NEOs w, w+W, ...: one reader hart setting up the four NEO counters of a and of b before it
# published the rings ready was the last data-movement core of the program's set-up, and four harts set up one
# each, side by side. ShardedLocal with b of size 1 along H keeps BLOCK_PLAN: its chain walks the image's rows
# with b's row indexed by column, which the dealing of a's tiles over NEOs would split. BankLocal: the NEOs read
# the cluster's own bank pages by index and the data-movement threads only set up the borrowed rings, so the call
# lasts as long as the program's set-up wherever a NEO's tiles fit inside it; four NEOs keep a bank of many pages
# inside it where one NEO's share would not fit.
FLAT_STREAM_PLAN = (4, 4, 2)
ROW_BCAST_PLAN = (4, 4, 2)
SHARDED_PLAN = (4, 4, 2)
BANK_LOCAL_PLAN = (4, 4, 2)
BLOCK_PLAN = (1, 1, 1)

# Quasar's cluster: its compute engines (NEOs), the data-movement harts a program's kernels can take, and the
# largest dataflow buffer ring. Python has no query for these.
NEOS = 4
FREE_DM_HARTS = 6
DFB_RING_MAX_BYTES = 1_048_560

# Ring depths, in entries per NEO.
STREAM_DEPTH = 4  # FlatStream's a, b and out rings: 2 tile pairs in flight a reader hart, 2 waiting for the NEO
ROW_STREAM_DEPTH = 8  # RowBcastStrips' a and out rings: 2 chunks of 2 a tiles in flight a hart, writer chunks of 4
# RowBcastStrips: a / out tiles a NEO takes per ring hand-shake (one wait / pop, one reserve / push, one DEST
# section). The compute kernel clamps it to a DEST section of the chain (2 with the SiLU). The a and out rings are
# read by index from their cursor and an indexed access does not wrap, so the depth is a multiple of it; and at
# least twice it, so the reader fills one section while the NEO works on the other.
BCAST_HANDSHAKE_TILES = 2
assert ROW_STREAM_DEPTH % BCAST_HANDSHAKE_TILES == 0 and ROW_STREAM_DEPTH >= 2 * BCAST_HANDSHAKE_TILES
B_WINDOW_DEPTH = 2  # b windows in the row_bcast ring: current + prefetched; >= 2 is a liveness requirement

REGIMES = {"FlatStream": 0, "RowBcastStrips": 1, "ShardedLocal": 2, "BankLocal": 3}
ACTIVATIONS = {None: 0, "silu": 1}

# Extra L1 the op leaves free beyond its rings.
L1_RESERVE_BYTES = 0


def thread_plan(regime: str, busiest_units: int, broadcast: str = "none") -> tuple:
    """The thread plan of a regime on a call. FlatStream (units: tiles) and RowBcastStrips (units: column strips)
    engage C NEOs only where the busiest cluster has at least C units (a cluster needs C units for C threads to
    help, and every thread costs its start), halving C until it does; R and W are capped at C, and
    RowBcastStrips keeps R == C (reader hart t feeds NEO t). ShardedLocal (units: the shard's tiles) with b of a's
    shape takes SHARDED_PLAN's C NEOs, halved until C divides the shard (tt-metal refuses a ring whose entries
    its consumers do not divide: dataflow_buffer.cpp, `num_entries % max(num_producers, num_consumers) == 0`), R and W
    capped at C; with b of size 1 along H it takes BLOCK_PLAN. BankLocal (units: the busiest bank's pages) takes
    BANK_LOCAL_PLAN's C NEOs, halved while the busiest bank holds fewer than C pages (its ring holds C entries at
    least), R and W capped at C."""
    if regime == "BankLocal":
        R, C, W = BANK_LOCAL_PLAN
        while C > 1 and C > busiest_units:
            C //= 2
        return (min(R, C), C, min(W, C))
    if regime == "ShardedLocal":
        if broadcast != "none":
            return BLOCK_PLAN
        R, C, W = SHARDED_PLAN
        while C > 1 and (C > busiest_units or busiest_units % C):
            C //= 2
        return (min(R, C), C, min(W, C))
    R, C, W = FLAT_STREAM_PLAN if regime == "FlatStream" else ROW_BCAST_PLAN
    while C > 1 and C > busiest_units:
        C //= 2
    if regime == "RowBcastStrips":
        return (C, C, min(W, C))
    return (min(R, C), C, min(W, C))


def stream_depth(regime: str) -> int:
    """Entries a NEO of the a and out rings (and FlatStream's b ring)."""
    return ROW_STREAM_DEPTH if regime == "RowBcastStrips" else STREAM_DEPTH


def validate_thread_plan(threads):
    r, c, w = threads
    if not (1 <= c <= NEOS and r >= 1 and w >= 1 and r + w <= FREE_DM_HARTS and c % r == 0 and c % w == 0):
        raise ValueError(f"thread plan (R, C, W) = {threads}: need C <= {NEOS}, R + W <= {FREE_DM_HARTS}, R | C, W | C")


def pad4(shape):
    shape = [int(d) for d in shape]
    if len(shape) > 4:
        raise NotImplementedError(f"multiply: rank above 4 is not supported (shape {shape})")
    return [1] * (4 - len(shape)) + shape


@dataclass
class Geometry:
    """The output's tile grid [N_out, Ht, Wt] and b's image strides over the two leading output dims."""

    o1: int
    n_out: int
    ht: int
    wt: int
    sb0: int
    sb1: int


def geometry(a_shape, b_shape, out_shape):
    o0, o1, h, w = pad4(out_shape)
    b0, b1, _, _ = pad4(b_shape)
    # b's image index for output image n = d0 * o1 + d1; an operand of size 1 along a dim does not step.
    sb1 = 0 if b1 == 1 else 1
    sb0 = 0 if b0 == 1 else b1
    return Geometry(o1=o1, n_out=o0 * o1, ht=math.ceil(h / 32), wt=math.ceil(w / 32), sb0=sb0, sb1=sb1)


def select_regime(
    broadcast: str, sharding: str = "interleaved", split: str | None = None, local_pages: bool = False
) -> str:
    """The regime of a call: regimes.pick, the one selection function. `split` names a regime; one whose
    predicate does not hold raises ValueError. `local_pages`: BankLocal's predicate on the tensors
    (bank_local_reason is None)."""
    return regimes.pick(broadcast, sharding, split, local_pages)


def split_units(num_units, grid_size):
    """(core set, {core: units}, {core: first unit}) over the clusters that get work, row-major."""
    _, all_cores, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(
        grid_size, num_units, row_wise=True
    )
    counts, starts, start = {}, {}, 0
    for group, per_core in ((group_1, per_core_1), (group_2, per_core_2)):
        if per_core == 0:
            continue
        for core in ttnn.corerange_to_cores(group, None, True):
            counts[core], starts[core] = per_core, start
            start += per_core
    return all_cores, counts, starts


def row_groups(num_cores, geo: Geometry) -> int:
    """G: split H across cores only when the (n, c) strips under-fill the grid (each extra group re-reads b)."""
    return max(1, min(math.ceil(num_cores / (geo.n_out * geo.wt)), geo.ht))


def block_cols_cap(a_tile_bytes, b_tile_bytes, out_tile_bytes, C, depth=ROW_STREAM_DEPTH) -> int:
    """Largest b window (in b tiles) a NEO's share of the b ring holds, the ring fitting one DFB ring and, beside
    the a and out streams, the L1 budget. Each ring is sized with its own page size (a, b and out may differ in
    dtype)."""
    budget = ttnn.get_max_worker_l1_unreserved_size() - L1_RESERVE_BYTES
    stream_bytes = depth * C * (a_tile_bytes + out_tile_bytes)
    return max(1, min(DFB_RING_MAX_BYTES, budget - stream_bytes) // (B_WINDOW_DEPTH * C * b_tile_bytes))


def tile_span_bytes(page_bytes: int, rows: int, align: int) -> int:
    """Bytes from the start of a tile page that hold its first `rows` rows of 32: the four
    16 x 16 faces lie in row-major face order, so rows [0, h) are face 0 and face 1's first h rows when h <= 16
    (F + h*R), and faces 0-2 and face 3's first h - 16 rows above it (3F + (h-16)*R); F = page/4, R = page/64.
    Rounded up to the NoC alignment of the tensor's buffer (F is a multiple of it). The whole page when
    rows % 32 == 0. One span, so a partial tile is still one transfer."""
    h = rows % 32
    if h == 0:
        return page_bytes
    face, row = page_bytes // 4, page_bytes // 64
    span = face + h * row if h <= 16 else 3 * face + (h - 16) * row
    return min(page_bytes, -(-span // align) * align)


def last_row_spans(a, b, out) -> dict:
    """CT args of the reader and the writer: `last_rows` (H % 32 of a and of the output, 0 when tile-aligned) and
    the bytes each tensor moves for a tile of its image's last tile row (b has H = 1 under RowBcastStrips: every
    tile of it is such a tile)."""
    dram = a.memory_config().buffer_type == ttnn.BufferType.DRAM
    align = ttnn.get_dram_alignment() if dram else ttnn.get_l1_alignment()
    spans = {
        name: tile_span_bytes(t.buffer_page_size(), int(t.shape[-2]), align)
        for name, t in (("a", a), ("b", b), ("out", out))
    }
    return {"last_rows": int(out.shape[-2]) % 32, "a_span": spans["a"], "b_span": spans["b"], "out_span": spans["out"]}


def compute_hardware_config(cfg):
    """The caller's compute config, passed through whole; validate() gates only fp32_dest_acc_en, and
    math_fidelity / math_approx_mode are taken as given."""
    return E.ComputeHardwareConfig(
        fpu_math_fidelity=cfg.math_fidelity,
        sfpu_precision_mode=E.Precision.Approximate if cfg.math_approx_mode else E.Precision.Precise,
        enable_32_bit_dest=bool(cfg.fp32_dest_acc_en),
        double_buffer_dest=not bool(cfg.dst_full_sync_en),
    )


TILE = 32


@dataclass
class WidthShards:
    """The resident blocks of two width-sharded operands: every core of `grid` holds all rows of each tensor
    and the same run of `cols` tile columns of both (b's rows are b's own: one tile row per b image when b has
    size 1 along H)."""

    grid: object
    cols: int
    a_tiles: int
    b_tiles: int


def _shard_tiles(t, cols):
    padded = [int(d) for d in t.padded_shape]
    rows = math.prod(padded[:-1]) // TILE
    return rows * cols


def width_shards(a, b) -> WidthShards:
    """Check that a and b are width-sharded so that each core's shards of the two cover the same columns, and
    return the per-core blocks. Raises NotImplementedError naming what differs."""
    sa, sb = a.memory_config().shard_spec, b.memory_config().shard_spec
    if sa is None or sb is None:
        raise NotImplementedError("multiply: a width-sharded operand without a shard spec")
    if a.layout != ttnn.TILE_LAYOUT:
        raise NotImplementedError("multiply: width-sharded operands are supported in tile layout only")
    if sa.grid != sb.grid or sa.orientation != sb.orientation or sa.shape[1] != sb.shape[1]:
        raise NotImplementedError(
            f"multiply: width-sharded operands must share the shard grid, orientation and shard width "
            f"(a: {sa.shape} on {sa.grid}, b: {sb.shape} on {sb.grid})"
        )
    if sa.shape[1] % TILE != 0:
        raise NotImplementedError(f"multiply: shard width {sa.shape[1]} is not a whole number of tiles")
    cols = sa.shape[1] // TILE
    shards = WidthShards(sa.grid, cols, _shard_tiles(a, cols), _shard_tiles(b, cols))
    for name, t, tiles in (("a", a, shards.a_tiles), ("b", b, shards.b_tiles)):
        if tiles * t.buffer_page_size() > DFB_RING_MAX_BYTES:
            raise NotImplementedError(
                f"multiply: {name}'s shard ({tiles} tiles) exceeds one dataflow buffer ring ({DFB_RING_MAX_BYTES} B)"
            )
    return shards


# {(device id, grid x, grid y, L1 banks): {bank: logical core}}: the allocator's bank -> core map, which no binding
# exposes; read from a tensor's own pages the first time a bank is needed and kept (fixed for an opened device and grid).
_BANK_CORES: dict = {}


def _device_key(device, num_banks):
    grid = device.compute_with_storage_grid_size()
    try:
        dev_id = device.id()
    except Exception:  # noqa: BLE001 - a mesh device without id(): key by the object
        dev_id = id(device)
    return (dev_id, grid.x, grid.y, num_banks)


def l1_banks(t) -> tuple:
    """(num_banks, {bank: logical core}) for the L1 banks holding t's first min(num_banks, pages) pages. Checks the
    interleaved layout BankLocal rests on: page p < num_banks lies on bank p at the buffer's base address, so page p
    lies on bank p % num_banks at base + (p // num_banks) * page size, the same local index in every tensor of the
    same page count. Raises NotImplementedError where it does not."""
    device = t.device()
    num_banks = int(ttnn._ttnn.reports.get_device_info(device).l1_num_banks)
    known = _BANK_CORES.setdefault(_device_key(device, num_banks), {})
    need = min(num_banks, t.buffer_num_pages())
    if any(k not in known for k in range(need)):
        base = t.buffer_address()
        found = {}
        for page in ttnn._ttnn.reports.get_buffer_pages(device):
            if page.address == base and page.page_index < need:
                if page.page_address != base:
                    raise NotImplementedError(
                        f"page {page.page_index} of an L1 tensor at {page.page_address}, not at its buffer's base "
                        f"{base}: not one bank per page round"
                    )
                found[int(page.page_index)] = ttnn.CoreCoord(int(page.core_x), int(page.core_y))
        if len(found) != need:
            raise NotImplementedError(f"found {len(found)} of the {need} pages' banks")
        if len(set((c.x, c.y) for c in found.values())) != need:
            raise NotImplementedError("two L1 banks on one core")
        known.update(found)
    return num_banks, known


def pages_coincide(a, b, out, broadcast: str) -> bool:
    """Every operand's page p is the output's page p: equal shapes, or b of size 1 along H where the output has one
    tile row (Ht == 1) and both operands' leading dims are the output's (no leading broadcast)."""
    if broadcast == "none":
        return True
    if broadcast != "over_h":
        return False
    geo = geometry(list(a.shape), list(b.shape), list(out.shape))
    lead = pad4(out.shape)[:2]
    return geo.ht == 1 and pad4(b.shape)[:2] == lead and pad4(a.shape)[:2] == lead


def bank_local_reason(a, b, out, broadcast, sharding, a_activation=None, fp32_dest_acc_en=True) -> str | None:
    """None where BankLocal can take the call, else the predicate that fails, in the call's own terms. The cheap
    checks first: the bank map is read only for an interleaved L1 call whose pages coincide."""
    if sharding != "interleaved" or a.memory_config().buffer_type != ttnn.BufferType.L1:
        return f"operands {a.memory_config().buffer_type} {sharding}, not interleaved in L1"
    if any(t.memory_config().buffer_type != ttnn.BufferType.L1 or t.memory_config().is_sharded() for t in (b, out)):
        return "an operand or the output is not interleaved in L1"
    if a.layout != ttnn.TILE_LAYOUT:
        return "not tile layout"
    if not pages_coincide(a, b, out, broadcast):
        return f"broadcast {broadcast}: the operands' pages are not the output's"
    if a_activation == "silu" and (broadcast != "none" or not fp32_dest_acc_en):
        return "the fused SiLU loop takes b of a's shape under a 32-bit DEST only"
    pages = out.buffer_num_pages()
    if a.buffer_num_pages() != pages or b.buffer_num_pages() != pages:
        return "the operands' page counts differ from the output's"
    try:
        num_banks, cores = l1_banks(out)
    except NotImplementedError as e:
        return str(e)
    grid = out.device().compute_with_storage_grid_size()
    outside = [k for k in range(min(num_banks, pages)) if cores[k].x >= grid.x or cores[k].y >= grid.y]
    if outside:
        return f"L1 banks {outside} lie outside the compute grid {grid.x}x{grid.y}"
    per_bank = math.ceil(pages / num_banks)
    if per_bank * max(t.buffer_page_size() for t in (a, b, out)) > DFB_RING_MAX_BYTES:
        return f"a bank's slice ({per_bank} pages) exceeds one dataflow buffer ring"
    return None


def bank_counts(pages: int, num_banks: int) -> list:
    """Pages bank k holds: p = k, k + num_banks, ... < pages."""
    return [max(0, -(-(pages - k) // num_banks)) for k in range(num_banks)]


@dataclass
class Plan:
    """Everything the host decided for one call; tests read it to see which regime and split ran."""

    regime: str
    threads: tuple
    geo: Geometry
    G: int
    num_units: int
    block_cols: int
    core_set: object
    counts: dict
    starts: dict
    b_tiles: int = 0  # ShardedLocal: b's resident shard, in tiles
    entries: int = 0  # BankLocal: entries of each borrowed ring, C * (busiest bank's pages // C)


def make_plan(
    a,
    b,
    out,
    broadcast: str,
    threads=None,
    sharding: str = "interleaved",
    split=None,
    a_activation=None,
    fp32_dest_acc_en=True,
) -> Plan:
    """`threads=None` takes the regime's plan (thread_plan); a test may pass a legal plan of its own."""
    reason = bank_local_reason(a, b, out, broadcast, sharding, a_activation, fp32_dest_acc_en)
    regime = select_regime(broadcast, sharding, split, reason is None)
    geo = geometry(list(a.shape), list(b.shape), list(out.shape))
    grid = a.device().compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    if regime == "BankLocal":
        pages = out.buffer_num_pages()
        num_banks, cores = l1_banks(out)
        per_bank = bank_counts(pages, num_banks)
        busiest = max(per_bank)
        threads = threads or thread_plan(regime, busiest)
        validate_thread_plan(threads)
        C = threads[1]
        if C > busiest:
            raise ValueError(f"BankLocal: C = {C} NEOs need {C} pages a bank, the busiest holds {busiest}")
        # The cluster of bank k computes bank k's pages; its ring entries are a multiple of every endpoint's threads,
        # within the bank's allocation (a NEO's last page may lie past the ring: read and packed by index).
        counts = {cores[k]: n for k, n in enumerate(per_bank) if n}
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(core, core) for core in counts])
        return Plan(
            regime,
            threads,
            geo,
            1,
            pages,
            1,
            core_set,
            counts,
            {core: 0 for core in counts},
            entries=C * (busiest // C),
        )
    if regime == "ShardedLocal":
        shards = width_shards(a, b)
        threads = threads or thread_plan(regime, shards.a_tiles, broadcast)
        validate_thread_plan(threads)
        if broadcast != "none" and threads != (1, 1, 1):
            raise ValueError(f"ShardedLocal with b of size 1 along H walks the shard on one NEO, got {threads}")
        cores = ttnn.corerange_to_cores(shards.grid, None, True)
        # The shard is the per-core block: block_cols is the shard's width, every core's run its whole shard.
        counts = {core: shards.a_tiles for core in cores}
        starts = {core: 0 for core in cores}
        return Plan(
            regime,
            threads,
            geo,
            1,
            shards.a_tiles * len(cores),
            shards.cols,
            shards.grid,
            counts,
            starts,
            b_tiles=shards.b_tiles,
        )
    if regime == "FlatStream":
        G = 1
        num_units = geo.n_out * geo.ht * geo.wt
        if num_units != out.buffer_num_pages():
            raise RuntimeError(f"multiply: tile count {num_units} != output pages {out.buffer_num_pages()}")
        core_set, counts, starts = split_units(num_units, grid)
        threads = threads or thread_plan(regime, max(counts.values()))
        validate_thread_plan(threads)
        block_cols = 1  # not a block axis of FlatStream (the run is one block)
    else:
        G = row_groups(num_cores, geo)
        num_units = geo.n_out * G * geo.wt
        core_set, counts, starts = split_units(num_units, grid)
        busiest = max(counts.values())
        threads = threads or thread_plan(regime, busiest)
        validate_thread_plan(threads)
        R, C, W = threads
        if R != C:
            raise ValueError(f"RowBcastStrips: reader hart t feeds NEO t, so R == C; got {threads}")
        # NEO t walks a contiguous sub-run of at most ceil(busiest / C) strips (multiply::neo_share); its b ring
        # share holds B_WINDOW_DEPTH windows. The blocks of a sub-run are made equal (same count, balanced sizes).
        per_neo = math.ceil(busiest / C)
        cap = block_cols_cap(a.buffer_page_size(), b.buffer_page_size(), out.buffer_page_size(), C)
        block_cols = min(geo.wt, per_neo, cap)
        block_cols = math.ceil(per_neo / math.ceil(per_neo / block_cols))
    return Plan(regime, threads, geo, G, num_units, block_cols, core_set, counts, starts)


# The rings each data-movement kernel keeps the credits of itself (explicit sync), listed in its
# disable_dfb_implicit_sync_for; every other ring it touches is implicit sync.
#   FlatStream      the reader pushes each tile pair as soon as it lands (two pairs in flight a hart, user trids 1
#                   and 2) and the writer pops each tile once its write has left L1 (user trid 7): the implicit-sync
#                   ISR on DM0 credits in batches spanning every hart, so a NEO's first tile would wait for sixteen
#                   reads of its cluster, and it flushes the rings at kernel exit.
#   RowBcastStrips  reader hart t posts NEO t's credits itself: a chunk of a tiles as soon as it lands, the b window
#                   (assembled from several reads) once whole; the writer pops a chunk once its writes have left L1
#                   (DM0's implicit-sync credits span every hart).
#   ShardedLocal    the rings are borrowed shards: the reader credits a and b, the writer retires out; where the
#                   fused SiLU loop runs (`resident_inputs`) the compute takes no credits on any of the three and
#                   both return at their first statement.
#   BankLocal       the rings are borrowed bank slices: the compute takes no credits on any of the three and both
#                   data-movement kernels return at their first statement.
EXPLICIT_RINGS = {
    "reader": {r: ["in_a", "in_b"] for r in REGIMES},
    "writer": {r: ["out"] for r in REGIMES},
}


def _dm_config(make, explicit_rings):
    hw = make()
    if explicit_rings:
        hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(disable_dfb_implicit_sync_for=explicit_rings)
    return hw


def create_program_artifacts(
    a,
    b,
    out,
    *,
    broadcast: str,
    compute_kernel_config,
    threads=None,
    sharding="interleaved",
    a_activation=None,
    split=None,
):
    plan = make_plan(
        a, b, out, broadcast, threads, sharding, split, a_activation, bool(compute_kernel_config.fp32_dest_acc_en)
    )
    R, C, W = plan.threads
    row = plan.regime == "RowBcastStrips"
    local = plan.regime == "ShardedLocal"

    if plan.regime == "BankLocal":
        # Zero copy: each ring is this cluster's slice of its tensor's L1 bank (local page i = entry i).
        dfbs = [
            E.DataflowBufferSpec(
                unique_id=ring,
                entry_size=t.buffer_page_size(),
                num_entries=plan.entries,
                data_format_metadata=t.dtype,
                borrowed_from=name,
            )
            for ring, name, t in (("in_a", "a", a), ("in_b", "b", b), ("out", "out", out))
        ]
    elif local:
        # Zero copy: each ring is the core's resident shard of its tensor (entry format and depth from it).
        dfbs = [
            dfb_spec_from_sharded_tensor(ring, t, borrowed_from=name)
            for ring, name, t in (("in_a", "a", a), ("in_b", "b", b), ("out", "out", out))
        ]
    else:
        depth = stream_depth(plan.regime)
        b_entries = (B_WINDOW_DEPTH * plan.block_cols if row else depth) * C
        dfbs = [
            E.DataflowBufferSpec(
                unique_id="in_a",
                entry_size=a.buffer_page_size(),
                num_entries=depth * C,
                data_format_metadata=a.dtype,
            ),
            E.DataflowBufferSpec(
                unique_id="in_b",
                entry_size=b.buffer_page_size(),
                num_entries=b_entries,
                data_format_metadata=b.dtype,
            ),
            E.DataflowBufferSpec(
                unique_id="out",
                entry_size=out.buffer_page_size(),
                num_entries=depth * C,
                data_format_metadata=out.dtype,
            ),
        ]
    tensor_parameters = [E.TensorParameter(unique_id=n, spec=t.spec) for n, t in (("a", a), ("b", b), ("out", out))]
    ct = {
        "regime": REGIMES[plan.regime],
        "reader_threads": R,
        "compute_threads": C,
        "writer_threads": W,
        "block_cols": plan.block_cols,
        "a_activation": ACTIVATIONS[a_activation],
        "b_bcast_row": int(broadcast == "over_h"),
        "bcast_k": BCAST_HANDSHAKE_TILES,
        # ShardedLocal's fused SiLU loop reads the resident shards by index and packs out in place without credits:
        # the reader posts none and the writer retires none; the chain paths (the plain product, b of size 1 along
        # H) keep their credits, which the kernel library's chain takes and posts itself.
        "resident_inputs": int(
            local and broadcast == "none" and a_activation == "silu" and bool(compute_kernel_config.fp32_dest_acc_en)
        ),
        **last_row_spans(a, b, out),
    }
    common_names = ["G", "Ht", "Wt", "o1", "sb0", "sb1", "b_tiles"]
    common_values = {
        "G": plan.G,
        "Ht": plan.geo.ht,
        "Wt": plan.geo.wt,
        "o1": plan.geo.o1,
        "sb0": plan.geo.sb0,
        "sb1": plan.geo.sb1,
        "b_tiles": plan.b_tiles,
    }
    schema = E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["start", "count"], common_runtime_arg_names=common_names)

    reader = E.KernelSpec(
        unique_id="reader",
        source=str(KERNEL_DIR / "multiply_reader.cpp"),
        hw_config=_dm_config(E.create_reader_datamovement_config, EXPLICIT_RINGS["reader"][plan.regime]),
        num_threads=R,
        dfb_bindings=[E.producer_of("in_a", "in_a"), E.producer_of("in_b", "in_b")],
        tensor_bindings=[
            E.TensorBinding(tensor_parameter_name="a", accessor_name="a"),
            E.TensorBinding(tensor_parameter_name="b", accessor_name="b"),
        ],
        compile_time_args=ct,
        runtime_arg_schema=schema,
    )
    compute = E.KernelSpec(
        unique_id="compute",
        source=str(KERNEL_DIR / "multiply_compute.cpp"),
        hw_config=compute_hardware_config(compute_kernel_config),
        num_threads=C,
        dfb_bindings=[E.consumer_of("in_a", "in_a"), E.consumer_of("in_b", "in_b"), E.producer_of("out", "out")],
        compile_time_args=ct,
        runtime_arg_schema=schema,
    )
    writer = E.KernelSpec(
        unique_id="writer",
        source=str(KERNEL_DIR / "multiply_writer.cpp"),
        hw_config=_dm_config(E.create_writer_datamovement_config, EXPLICIT_RINGS["writer"][plan.regime]),
        num_threads=W,
        dfb_bindings=[E.consumer_of("out", "out")],
        tensor_bindings=[E.TensorBinding(tensor_parameter_name="out", accessor_name="out")],
        compile_time_args=ct,
        runtime_arg_schema=schema,
    )
    spec = E.ProgramSpec(
        name=f"multiply_{plan.regime}",
        kernels=[reader, compute, writer],
        dataflow_buffers=dfbs,
        tensor_parameters=tensor_parameters,
        work_units=[E.WorkUnitSpec(name="main", kernels=["reader", "compute", "writer"], target_nodes=plan.core_set)],
    )
    rt = {"start": plan.starts, "count": plan.counts}
    run_args = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel=k, runtime_arg_values=rt, common_runtime_arg_values=common_values)
            for k in ("reader", "compute", "writer")
        ]
    )
    return spec, run_args, {"a": 0, "b": 1, "out": 2}, plan
