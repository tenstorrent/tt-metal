# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Metal 2.0 program artifacts for fold (ttnn.ProgramSpec; Quasar runs nothing else).

One call builds and dispatches exactly one ProgramSpec, of the regime `regimes.pick` names. A channels-first image
batch is regrouped into channels-last rows by three 32x32 tile transposes per element on the NEOs (TripleTranspose,
ContiguousStripe, LocalStripes); a channels-last one by data movement (ChannelsLastRuns) or by bank runs and the
NEOs (ChannelsLastSlots), further down.

    unit u = (n, ib, jb): image n, i-block ib of I_u output row-groups (Y = I_u * stride_h padded rows),
             j-block jb of jbt j-tiles (a stripe of jbt * stride_w * 32 padded columns)
    reader   per (unit, real channel): one stripe entry of 32 rows in cb_stripe_rows, a zero write per run of pad rows
             TripleTranspose   jbt * stride_w * 32 padded columns: one remote read per data row through the input
                               accessor, the whole slot zeroed on its first lap (one j-block) or the pad columns per
                               row (several)
             ContiguousStripe  the W input columns at the input's own row pitch (W % 32 = 0, one j-block): one read
                               per run of input rows contiguous in one shard (fold_contiguous_reader.cpp)
             LocalStripes      ContiguousStripe, except a stripe already in the consuming cluster's own input shard:
                               a token entry (no transfer), the NEO tilizes the stripe straight from the shard
                               (cb_in_shard, a DFB borrowed from the input)
    compute  every stage is one pass a tile: unpack-tilize straight into DEST, transpose in DEST, pack (untilize)
             stage A  the stripe's tiles -> X_c rows (32 * sw x-rows x 32 y an entry a j-tile; ContiguousStripe: one
                      entry a channel, packed at x-row offset `left`)                              -> cb_x_rows
             stage B  per j-tile: the X_c rows of the j-tile read with block width sw (tile a = x-rows j*sw + a),
                      transposed, packed side by side into the B block at column a * Cp + c_front + c -> cb_b_rows
             stage C  each 2,048-B slice k of the B block (rows of 32 = flat output index), transposed, packed in the
                      out mode                                                                     -> cb_out
             the j-tiles go in groups of D = b_depth: stage B of the group, then stage C of the group
             zeros    the NEO fills a DEST tile with +0.0 itself and packs, at kernel start, every X_c slot's pad
                      x-rows (ContiguousStripe) and every B slot's padded-channel columns: no zero tile in any ring
    writer   runs of whole output rows through the output accessor, split at shard boundaries

Out modes (stage C's pack, from C'): faces (C' = 16: one entry a j-tile, K whole tiles transposed within their faces,
so each output row-group's 32 result rows are one 1-KiB run), rows (C' % 32 = 0: one entry per output row-group i,
32 consecutive output rows of C' elements), wide (otherwise: the K tiles side by side, one write per output row).

Every setting of a plan is one constant (or one function) here and reaches the kernels as one compile-time
argument:

    FOLD_THREAD_PLAN    (R readers, C NEOs, W writers)
    STRIPE_DEPTH        stripes per NEO in cb_stripe_rows (LocalStripes: C_real, a unit's stripes all buffered)
    (cb_x_rows)         the X_c entries of one unit per NEO (C_real * jbt; ContiguousStripe C_real): stage B reads
                        every channel of a j-tile, so they are held together
    B_DEPTH             B blocks per NEO in cb_b_rows of ChannelsLastSlots
    B_DEPTH_CF          the most B blocks per NEO in cb_b_rows of the channels-first regimes: D = the largest depth
                        <= min(B_DEPTH_CF, jbt) whose rings fit (b_depth_of); the j-tile group of stages B and C
    OUT_DEPTH_JT        j-tiles of output per NEO in cb_out
    DEST_BLOCK_TILES    tiles per DEST section in stages B and C
    row_groups_per_unit I_u = floor(32 / stride_h)                                 (plan_call)
    j_block_tiles       jbt: the whole width W't, clamped by the ring and L1 caps  (j_block_tiles_of;
                        ContiguousStripe: always W't)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import ttnn

from . import regimes
from .axes import padding6

KERNEL_DIR = Path(__file__).parent / "kernels"
E = ttnn.experimental

# ---------------------------------------------------------------------------
# The plan's settings (single source of truth)
# ---------------------------------------------------------------------------

# (R readers, C NEOs, W writers) per cluster: C = 4 for the compute bound, W = 4 because output runs outnumber row
# reads, R = 2 divides C.
FOLD_THREAD_PLAN = (2, 4, 4)
STRIPE_DEPTH = 1
# LocalStripes: cb_in_shard's entry (a STRIDED view a NEO of the borrowed shard; nobody pushes or pops it). Its C
# entries must lie inside one shard's allocation.
SHARD_RING_ENTRY = 64
B_DEPTH = 1
# Channels-first regimes: stage B of D j-tiles runs ahead of their stage C (B0 B1 C0 C1 ...), so each stage's inits are
# set once a group. A deeper group puts stage C in one burst at the end, which lengthens the writer's tail.
B_DEPTH_CF = 2
OUT_DEPTH_JT = 2
DEST_BLOCK_TILES = 8
# Channels-first regimes on a height-sharded input: the reader walks a list of its copies the host made
# (kernels/fold_lists_reader.cpp) and keeps READER_LIST_WINDOW of them in flight a hart, each on a transaction id of
# its own (a third copy in flight gains nothing over two). The list is a runtime array of at most
# READER_LIST_MAX_WORDS words (tt-metal's 341 words a kernel and core hold the reader's named args and its tensor
# binding too); a longer one, or an interleaved input, runs fold_contiguous_reader.
READER_LIST_WINDOW = 2
READER_LIST_MAX_WORDS = 256

# Limits of the mechanisms and of Quasar's cluster; Python has no query for these.
FREE_DM_HARTS = 6  # of 8: DM0 serves the ring interrupts, DM1 the remapper
DFB_MAX_RING_BYTES = 1_048_560  # one ring, at most 1 MiB - 16 B
DEST_TILES_HALF_SYNC_16B = 8  # bf16 tiles in one half-sync DEST section (pack_untilize.h)
DEST_TILES_FULL_SYNC_16B = 16
L1_RESERVE_BYTES = 262_144  # left free in a cluster's L1 beyond the rings and the L1 tensors
USER_TXN_ID_MAX = 7  # user kernels own transaction ids [0, 7], the ring runtime the rest
NOC_MAX_BURST_BYTES = 256 * 256  # one NoC transfer (noc_parameters.h NOC_MAX_BURST_SIZE)

OUT_FACES, OUT_ROWS, OUT_WIDE = 0, 1, 2
OUT_MODE_NAMES = {OUT_FACES: "faces", OUT_ROWS: "rows", OUT_WIDE: "wide"}


def _cdiv(a, b):
    return -(-a // b)


def validate_thread_plan(threads):
    r, c, w = threads
    if not (c in (1, 2, 4) and r >= 1 and w >= 1 and r + w <= FREE_DM_HARTS and c % r == 0 and c % w == 0):
        raise ValueError(f"fold: thread plan (R, C, W) = {threads}: need C in {{1, 2, 4}}, R + W <= 6, R | C, W | C")
    if 1 + r + w - 1 > USER_TXN_ID_MAX:
        raise ValueError(f"fold: thread plan {threads} needs more than {USER_TXN_ID_MAX} user transaction ids")


# ---------------------------------------------------------------------------
# Call geometry
# ---------------------------------------------------------------------------


@dataclass
class Geometry:
    N: int
    C: int  # real channels (C_real)
    H: int
    W: int
    sh: int
    sw: int
    top: int
    bottom: int
    left: int
    right: int
    c_front: int
    c_back: int
    tile: int = 32  # tile rows = tile columns
    elem: int = 2

    @property
    def Hp(self):
        return self.H + self.top + self.bottom

    @property
    def Wp(self):
        return self.W + self.left + self.right

    @property
    def Cp(self):
        return self.C + self.c_front + self.c_back

    @property
    def Ho(self):
        return self.Hp // self.sh

    @property
    def Wo(self):
        return self.Wp // self.sw

    @property
    def Co(self):
        return self.sh * self.sw * self.Cp

    @property
    def K(self):  # tiles across one B block
        return self.sw * self.Cp

    @property
    def I_u(self):  # output row-groups per unit: Y = I_u * sh padded rows <= one tile height
        return self.tile // self.sh

    @property
    def Wt(self):  # j-tiles of the output width
        return _cdiv(self.Wo, self.tile)

    @property
    def num_ib(self):
        return _cdiv(self.Ho, self.I_u)

    @property
    def out_mode(self):
        if self.Co == self.tile // 2:
            return OUT_FACES
        if self.Co % self.tile == 0:
            return OUT_ROWS
        return OUT_WIDE

    @property
    def m(self):  # tiles of one output row-group in rows mode
        return self.Co // self.tile if self.out_mode == OUT_ROWS else 1


def geometry_of(shape, stride_h, stride_w, padding, tile=32, elem=2, nchw=True):
    """The call's geometry: `shape` is [N, C, H, W] (nchw) or [N, H, W, C] (channels last)."""
    n, c, h, w = shape if nchw else (shape[0], shape[3], shape[1], shape[2])
    top, bottom, left, right, cf, cb = padding6(padding)
    return Geometry(n, c, h, w, stride_h, stride_w, top, bottom, left, right, cf, cb, tile, elem)


def ring_set(
    g: Geometry,
    C: int,
    jbt: int,
    tile_bytes: int,
    contiguous: bool = False,
    b_depth: int = 1,
    stripe_depth: int = STRIPE_DEPTH,
):
    """[(ring, entry bytes, entries, explicit-sync side or None)] of TripleTranspose at j-block jbt (ContiguousStripe:
    `contiguous`, jbt = W't) with `b_depth` B blocks and `stripe_depth` stripes a NEO (LocalStripes: C_real). The
    borrowed cb_in_shard of LocalStripes takes no L1 of its own and is not listed. Every ring is STRIDED over the C
    NEOs, so its entries are C x the per-NEO count. The NEO's transposes run in DEST, so no ring holds a tile between
    passes, and its zeros are made in DEST, so no ring holds a zero tile."""
    st = jbt * g.sw  # stripe tiles
    K = g.K
    if g.out_mode == OUT_ROWS:
        out = (g.m * tile_bytes, OUT_DEPTH_JT * g.I_u)
    else:  # faces and wide: one entry a j-tile, its K tiles
        out = (K * tile_bytes, OUT_DEPTH_JT)
    if contiguous:
        stripe = (g.W // g.tile * tile_bytes, C * stripe_depth)  # the W input columns
        x_rows = (st * tile_bytes, C * g.C)  # one X_c entry a real channel: the whole padded width
    else:
        stripe = (st * tile_bytes, C * STRIPE_DEPTH)
        x_rows = (g.sw * tile_bytes, C * g.C * jbt)  # one X_c entry a (real channel, j-tile)
    return [
        ("cb_stripe_rows", stripe[0], stripe[1], "reader"),
        ("cb_x_rows", x_rows[0], x_rows[1], None),
        ("cb_b_rows", K * tile_bytes, C * b_depth, None),
        ("cb_out", out[0], C * out[1], "writer"),
    ]


def rings_fit(rings, budget):
    return (
        all(entry * n <= DFB_MAX_RING_BYTES for _, entry, n, _ in rings)
        and sum(entry * n for _, entry, n, _ in rings) <= budget
    )


def l1_budget_bytes(input_tensor, out_shard_bytes, num_cores):
    """The bytes a cluster's rings may take: the unreserved L1, less a reserve, less the largest input shard and
    the largest output shard on one core (a tensor in DRAM takes none). An interleaved L1 tensor's pages are dealt
    over the `num_cores` cores of the device's grid (queried, never a part's number)."""
    budget = ttnn.get_max_worker_l1_unreserved_size() - L1_RESERVE_BYTES
    mc = input_tensor.memory_config()
    if mc.buffer_type == ttnn.BufferType.L1:
        if mc.shard_spec is not None:
            rows, cols = mc.shard_spec.shape
            budget -= (
                rows * _cdiv(cols * input_tensor.element_size(), ttnn.get_l1_alignment()) * ttnn.get_l1_alignment()
            )
        else:
            budget -= _cdiv(input_tensor.buffer_num_pages(), num_cores) * input_tensor.buffer_aligned_page_size()
    return budget - out_shard_bytes


def j_block_tiles_of(g: Geometry, C: int, tile_bytes: int, budget: int, cap=None):
    """jbt: the whole width W't (the coarsest block), reduced until every ring fits one ring's capacity and the
    cluster's footprint fits the L1 budget; 0 if one j-tile does not fit. `cap` pins its upper bound (a test
    turning the knob)."""
    jbt = min(g.Wt, cap) if cap else g.Wt
    while jbt >= 1:
        if rings_fit(ring_set(g, C, jbt, tile_bytes), budget):
            return jbt
        jbt -= 1
    return 0


def contiguous_fact(g: Geometry, C: int, tile_bytes: int, budget: int, cap=None):
    """ContiguousStripe's own predicate (the `contiguous` of regimes.pick): an input row is whole tiles (W % 32 = 0,
    the stripe is read at the input's pitch), the padded row's data lies inside the W't j-tiles (the one X_c entry
    holds it), the whole width is one unit (no `cap` below W't) and its rings fit there."""
    return (
        g.W % g.tile == 0
        and g.left + g.W <= g.Wt * g.tile * g.sw
        and (not cap or cap >= g.Wt)
        and rings_fit(ring_set(g, C, g.Wt, tile_bytes, contiguous=True), budget)
    )


def b_depth_of(
    g: Geometry, C: int, jbt: int, tile_bytes: int, budget: int, contiguous: bool, stripe_depth: int = STRIPE_DEPTH
):
    """D: B blocks a NEO in the channels-first regimes, the largest depth <= min(B_DEPTH_CF, jbt) whose rings fit (jbt
    and the regime are chosen at depth 1 first, so a deeper B ring never narrows a j-block)."""
    for d in range(min(B_DEPTH_CF, jbt), 1, -1):
        if rings_fit(
            ring_set(g, C, jbt, tile_bytes, contiguous=contiguous, b_depth=d, stripe_depth=stripe_depth), budget
        ):
            return d
    return 1


def split_units(num_units, grid, round_size):
    """(core set, {core: units}, {core: first unit}): whole rounds of `round_size` units per cluster (only the
    last engaged cluster can end on a short round)."""
    rounds = _cdiv(num_units, round_size)
    _, all_cores, group_1, group_2, per_core_1, per_core_2 = ttnn.split_work_to_cores(grid, rounds, row_wise=True)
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


def output_placement(override_memory_config, rows):
    """(shard rows, is sharded) of the result's placement: a height-sharded result's runs are split at its shard
    boundaries; an interleaved result's pages each live in their own bank (runs of one row)."""
    mc = override_memory_config
    if mc is None:
        raise NotImplementedError("fold: a result placed like the input (override_memory_config=None) is not supported")
    if mc.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        return mc.shard_spec.shape[0], True
    return 1, False


# ---------------------------------------------------------------------------
# The plan of a call
# ---------------------------------------------------------------------------


@dataclass
class CallPlan:
    """Everything a call's program is built from. `knobs` names the plan's settings, for tests and for reading a
    plan; the program is built from the other fields."""

    regime: str
    threads: tuple
    g: Geometry
    jbt: int
    num_jb: int
    num_units: int
    grid: object
    tile_bytes: int
    out_shard_rows: int
    sharded_out: bool = True
    core_set: object = None
    counts: dict = field(default_factory=dict)
    starts: dict = field(default_factory=dict)
    rings: list = field(default_factory=list)
    ct_args: dict = field(default_factory=dict)
    knobs: dict = field(default_factory=dict)
    in_shard_rows: int = 0  # input rows a shard (0: interleaved; ContiguousStripe reads one row a transfer then)
    b_depth: int = 1  # D: B blocks a NEO, the j-tile group of stages B and C
    shards: dict = None  # LocalStripes: {(x, y): (first page, valid pages)} of each engaged core's input shard
    in_alloc_rows: int = 0  # LocalStripes: rows a shard's allocation holds
    out_shards: dict = None  # OwnerPacks: {(x, y): (first result row, valid rows)} of each engaged core's result shard
    # LocalStripes: a stripe with pad rows whose data rows lie in the shard is consumed in place too
    # (pad_rows_fact; regimes.PAD_ROWS_MAX_ROUNDS)
    pad_rows: bool = False
    # OwnerPacks: every j-tile's stage B before the unit's first stage C pair (cb_b_rows jbt entries a NEO)
    b_all_first: bool = False

    @property
    def rounds(self):
        """Rounds of the busiest NEO: the busiest cluster's units over C."""
        return _cdiv(max(self.counts.values()), self.threads[1]) if self.counts else 0

    @property
    def pad_margin(self):
        """Rows a padded stripe's 32-row window may start below the shard's first page (pad_rows): its pad rows."""
        return min(self.g.top, self.g.tile - 1) if self.pad_rows else 0

    @property
    def b_slots(self):
        """cb_b_rows entries a NEO: every j-tile's B entry with b_all_first, else the group's D."""
        return self.jbt if self.b_all_first else self.b_depth

    @property
    def contiguous(self):
        return self.regime in ("ContiguousStripe", "LocalStripes", "LocalStripes+OwnerPacks")

    @property
    def local(self):
        return self.regime in ("LocalStripes", "LocalStripes+OwnerPacks")

    @property
    def owner(self):
        return self.regime == "LocalStripes+OwnerPacks"

    # -- OwnerPacks: the row-groups stage C packs straight into the computing core's own result shard -------------
    def _own_range(self, u, core, local, jt):
        """kernels/fold_owner_rule.h's pair_range for unit u (the NEO's `local`-th unit of the cluster; a unit past
        the cluster's count is a repeat and packs nothing in place) at j-tile jt: the row-groups [lo, hi) of the pair
        packed in place."""
        g = self.g
        n, ib, _ = self._unit_coords(u)
        i_valid = min(g.I_u, g.Ho - ib * g.I_u)
        first, rows = (self.out_shards or {}).get((core.x, core.y), (0, 0))
        if local >= self.counts[core]:
            first = rows = 0
        row0 = (n * g.Ho + ib * g.I_u) * g.Wo
        jlo = (jt & ~1) * g.tile
        base, span = row0 + jlo, 2 * g.tile
        v = min(span, g.Wo - jlo)
        end = first + rows
        if end < base + span:
            return 0, 0, i_valid
        lo = (first - base + g.Wo - 1) // g.Wo if first > base else 0
        hi = min((end - span - base) // g.Wo + 1, i_valid if v == span else max(0, i_valid - 1))
        return (lo, hi, i_valid) if lo < hi else (0, 0, i_valid)

    def own_rows(self):
        """Result rows the call packs straight into their own shard (each real unit once)."""
        g = self.g
        total = 0
        for core, cnt in self.counts.items():
            for local in range(cnt):
                u = self.starts[core] + local
                for jt in range(0, self.jbt, 2):
                    lo, hi, _ = self._own_range(u, core, local, jt)
                    total += (hi - lo) * min(2 * g.tile, g.Wo - jt * g.tile)
        return total

    def local_mask(self, u, core):
        """Bit c set when channel c's stripe of unit u is consumed in place on `core` (the kernels' own test: its data
        rows [rs, re) in the core's shard, the 32-row tile window, from rs rows before the first data row, starting no
        more than pad_margin rows below the shard and ending inside its allocation; without pad_rows a stripe holding
        a pad row is copied). `shards` decides, so local_facts can ask before the regime is LocalStripes."""
        g = self.g
        n, y0, y_valid, rs, re = self._rows(u)
        shard = (self.shards or {}).get((core.x, core.y))
        if not self.pad_rows:
            rs, re = 0, y_valid
            if y0 < g.top or y0 + y_valid > g.top + g.H:
                return 0
        if not shard or re <= rs:
            return 0
        first0, pages = shard
        mask = 0
        for c in range(g.C):
            first = (n * g.C + c) * g.H + (y0 + rs - g.top)
            w = first - rs - first0  # the window's first row from the shard's first page
            if (
                first >= first0
                and first + (re - rs) <= first0 + pages
                and w >= -self.pad_margin
                and w + g.tile <= self.in_alloc_rows
            ):
                mask |= 1 << c
        return mask

    def padded_in_place(self):
        """(stripes, DEST rows the busiest-zeroing NEO zeroes): the in-place stripes holding pad rows (pad_rows); a
        stripe's pad row is 2 DEST rows (two faces) in each of its W/32 tiles."""
        if not self.pad_rows:
            return 0, 0
        g = self.g
        C = self.threads[1]
        stripes, worst = 0, 0
        for core, cnt in self.counts.items():
            per_neo = [0] * C
            for local in range(_cdiv(cnt, C) * C):
                u = self.starts[core] + (local if local < cnt else (local // C) * C)
                n, y0, y_valid, rs, re = self._rows(u)
                pad = rs + y_valid - re
                if pad:
                    k = bin(self.local_mask(u, core)).count("1")
                    if local < cnt:
                        stripes += k
                    per_neo[local % C] += k * pad * 2 * (g.W // g.tile)
            worst = max(worst, max(per_neo))
        return stripes, worst

    def in_place_stripes(self):
        """(stripes, input bytes) consumed in place over the call (each real unit's stripes, read once)."""
        g = self.g
        count = total = 0
        for core, cnt in self.counts.items():
            for u in range(self.starts[core], self.starts[core] + cnt):
                k = bin(self.local_mask(u, core)).count("1")
                count += k
                total += k * self._rows(u)[2] * g.W * g.elem
        return count, total

    # -- a unit's coordinates and the rows of its stripe ------------------------------------------------
    def _unit_coords(self, u):
        jb = u % self.num_jb
        rest = u // self.num_jb
        return rest // self.g.num_ib, rest % self.g.num_ib, jb

    def _rows(self, u):
        """(image, first padded row, valid padded rows, first data row, end of the data rows) of unit u's stripe."""
        g = self.g
        n, ib, _ = self._unit_coords(u)
        y0 = ib * g.I_u * g.sh
        y_valid = min(g.I_u, g.Ho - ib * g.I_u) * g.sh
        rs = min(max(g.top - y0, 0), y_valid)
        re = max(rs, min(max(g.top + g.H - y0, 0), y_valid))
        return n, y0, y_valid, rs, re


def plan_call(
    input_tensor,
    stride_h,
    stride_w,
    use_transpose_as_fold=False,
    padding=(0, 0),
    override_memory_config=None,
    collapse_output=False,
    *,
    split=None,
    threads=None,
    jbt_cap=None,
    grid=None,
    pad_rows=None,
):
    """The CallPlan of `fold(input_tensor, ...)`. `split` pins the regime and `threads`, `jbt_cap`, `grid` and
    `pad_rows` (None: the op's rule) turn knobs, for tests."""
    shape = tuple(input_tensor.shape)
    if not use_transpose_as_fold:
        return plan_channels_last(
            input_tensor,
            stride_h,
            stride_w,
            padding,
            override_memory_config,
            split=split,
            threads=threads,
            grid=grid,
            jbw_cap=jbt_cap,
        )
    tile = ttnn.TILE_SIZE
    elem = input_tensor.element_size()
    tile_bytes = tile * tile * elem
    g = geometry_of(shape, stride_h, stride_w, padding, tile, elem)
    threads = tuple(threads) if threads is not None else FOLD_THREAD_PLAN
    validate_thread_plan(threads)
    R, C, W = threads
    if grid is None:
        grid = input_tensor.device().compute_with_storage_grid_size()

    rows = g.N * g.Ho * g.Wo
    out_shard_rows, sharded_out = output_placement(override_memory_config, rows)
    align = ttnn.get_l1_alignment()
    row_aligned = (g.Co * elem) % align == 0 and (g.W * elem) % align == 0
    device_grid = input_tensor.device().compute_with_storage_grid_size()
    num_cores = device_grid.x * device_grid.y  # the banks an interleaved L1 tensor is dealt over
    if sharded_out:
        out_shard_bytes = out_shard_rows * g.Co * elem
    elif override_memory_config.buffer_type == ttnn.BufferType.L1:
        out_shard_bytes = _cdiv(rows, num_cores) * g.Co * elem
    else:
        out_shard_bytes = 0  # a result in DRAM takes no L1
    budget = l1_budget_bytes(input_tensor, out_shard_bytes, num_cores)
    jbt = j_block_tiles_of(g, C, tile_bytes, budget, jbt_cap) if g.sw <= regimes.MAX_STRIDE_W else 0
    if jbt < 1:
        # A valid call the op cannot serve is refused with NotImplementedError naming the limit, not with pick()'s
        # ValueError (which is for a pinned split that cannot take a call).
        cap = regimes.why_not(
            "TripleTranspose", nchw=True, stride_h=stride_h, stride_w=stride_w, row_aligned=row_aligned, fits=False
        )
        raise NotImplementedError(f"fold: {cap}")
    contiguous = contiguous_fact(g, C, tile_bytes, budget, jbt_cap)
    # LocalStripes' own facts need the plan's units and clusters: the call is first ContiguousStripe's, then the
    # facts decide (or check a pinned LocalStripes) below.
    wanted = split
    first = "ContiguousStripe" if wanted in ("LocalStripes", "LocalStripes+OwnerPacks") else split
    regime = regimes.pick(
        nchw=True,
        stride_h=stride_h,
        stride_w=stride_w,
        row_aligned=row_aligned,
        fits=jbt >= 1,
        contiguous=contiguous,
        split=first,
    )
    if regime in ("ContiguousStripe", "LocalStripes"):
        jbt = g.Wt  # the whole width in one unit: a stripe is whole input rows
    num_jb = _cdiv(g.Wt, jbt)
    num_units = g.N * g.num_ib * num_jb
    plan = CallPlan(
        regime=regime,
        threads=threads,
        g=g,
        jbt=jbt,
        num_jb=num_jb,
        num_units=num_units,
        grid=grid,
        tile_bytes=tile_bytes,
        out_shard_rows=out_shard_rows,
        sharded_out=sharded_out,
    )
    mc_in = input_tensor.memory_config()
    plan.in_shard_rows = mc_in.shard_spec.shape[0] if mc_in.shard_spec is not None else 0
    input_height_sharded = (
        mc_in.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED and mc_in.shard_spec is not None
    )
    plan.core_set, plan.counts, plan.starts = split_units(num_units, grid, C)
    # LocalStripes' in-place set takes the stripes with pad rows too where the op's rule says so (a NEO's one round;
    # regimes.PAD_ROWS_MAX_ROUNDS) and the window below a shard is L1 (pad_rows_fact)
    plan.pad_rows = (
        pad_rows_fact(plan, input_tensor)
        if pad_rows is None
        else (bool(pad_rows) and pad_rows_fact(plan, input_tensor, rule=False))
    )
    if regime == "ContiguousStripe" and wanted in (None, "LocalStripes", "LocalStripes+OwnerPacks"):
        # LocalStripes takes the call where stripes lie in the consuming cluster's own shard and save enough (a pinned
        # OwnerPacks needs LocalStripes first: its own facts are checked below)
        local, local_wins = local_facts(plan, input_tensor, tile_bytes, budget)
        plan.regime = regimes.pick(
            nchw=True,
            stride_h=stride_h,
            stride_w=stride_w,
            row_aligned=row_aligned,
            fits=True,
            contiguous=contiguous,
            local=local,
            local_wins=local_wins,
            split="LocalStripes" if wanted == "LocalStripes+OwnerPacks" else split,
        )
    if not plan.local:
        plan.shards, plan.in_alloc_rows, plan.pad_rows = None, 0, False
    depth = g.C if plan.local else STRIPE_DEPTH
    plan.b_depth = b_depth_of(g, C, jbt, tile_bytes, budget, plan.contiguous, depth)
    if plan.local and (wanted in (None, "LocalStripes+OwnerPacks")):
        # OwnerPacks layers on LocalStripes where stage C can pack the result's row-groups into the computing core's
        # own result shard, and is selected where enough of them lie there (regimes.OWNER_MIN_SHARE) at few units a
        # NEO (regimes.OWNER_MAX_ROUNDS)
        owner, owner_wins = owner_facts(plan, override_memory_config)
        plan.regime = regimes.pick(
            nchw=True,
            stride_h=stride_h,
            stride_w=stride_w,
            row_aligned=row_aligned,
            fits=True,
            contiguous=contiguous,
            local=True,
            local_wins=True,
            owner=owner,
            owner_wins=owner_wins,
            split=split,
        )
    if not plan.owner:
        plan.out_shards = None
    plan.rings = ring_set(g, C, jbt, tile_bytes, contiguous=plan.contiguous, b_depth=plan.b_depth, stripe_depth=depth)
    if plan.owner and jbt > plan.b_depth:
        # Under OwnerPacks every j-tile's stage B runs before the unit's first stage C pair, cb_b_rows holding jbt B
        # entries a NEO, where those fit: the call is shorter that way. The other regimes keep the group order: each
        # was slower with this order forced on.
        rings = ring_set(g, C, jbt, tile_bytes, contiguous=True, b_depth=jbt, stripe_depth=depth)
        if rings_fit(rings, budget):
            plan.rings, plan.b_all_first = rings, True
    st = jbt * g.sw
    plan.ct_args = {
        "reader_threads": R,
        "compute_threads": C,
        "writer_threads": W,
        # Hart t of the reader tags its transfers 1 + t, of the writer 1 + R + t.
        "reader_trid_base": 1,
        "writer_trid_base": 1 + R,
        "writer_trid_count": W,
        "in_channels": g.C,
        "in_h": g.H,
        "in_w": g.W,
        "pad_top": g.top,
        "pad_left": g.left,
        "padded_w": g.Wp,
        "out_h": g.Ho,
        "out_w": g.Wo,
        "stride_h": g.sh,
        "stride_w": g.sw,
        "row_groups_per_unit": g.I_u,
        "num_i_blocks": g.num_ib,
        "num_j_blocks": num_jb,
        "j_block_tiles": jbt,
        "stripe_tiles": st,
        "stripe_row_bytes": st * tile * elem,
        "elem_bytes": elem,
        "tile_rows": tile,
        # ContiguousStripe: the stripe is the W input columns at the input's row pitch (W / 32 tiles)
        "contiguous": int(plan.contiguous),
        "in_w_tiles": g.W // tile,
        "in_row_bytes": g.W * elem,
        "stripe_depth": depth,
        "zero_cols_per_row": int(num_jb > 1),
        # LocalStripes: in place or copied decided per stripe at run time (shard_first / shard_pages runtime args)
        "in_place": int(plan.local),
        "shard_alloc_rows": plan.in_alloc_rows,
        # In place with pad rows (their DEST rows zeroed before stage A's transpose), the window's rows below the
        # shard; cb_b_rows' entries a NEO and stage B's order
        "pad_in_place": int(plan.pad_rows),
        "pad_margin_rows": plan.pad_margin,
        "b_slots": plan.b_slots,
        "b_all_first": int(plan.b_all_first),
        "cp": g.Cp,
        "c_front": g.c_front,
        "b_tiles": g.K,
        "b_depth": plan.b_depth,
        "dest_block_tiles": DEST_BLOCK_TILES,
        "out_mode": g.out_mode,
        "out_row_elems": g.Co,
        "out_row_tiles": g.m,
        "out_depth_jt": OUT_DEPTH_JT,
        "out_shard_rows": out_shard_rows,
        "out_total_rows": rows,
        "tile_bytes": tile_bytes,
        "face_rows": tile // 2,
    }
    assert DEST_BLOCK_TILES <= DEST_TILES_HALF_SYNC_16B
    assert g.sw <= DEST_TILES_FULL_SYNC_16B
    plan.knobs = {
        "thread_plan": list(threads),
        "row_groups_per_unit": g.I_u,
        "j_block_tiles": jbt,
        "num_j_blocks": num_jb,
        "stripe_depth": depth,
        "x_entries_per_neo": g.C * (1 if plan.contiguous else jbt),
        "b_depth": plan.b_depth,
        "out_depth_jt": OUT_DEPTH_JT,
        "dest_block_tiles": DEST_BLOCK_TILES,
        "out_mode": OUT_MODE_NAMES[g.out_mode],
        "full_sync_dest": g.sw > DEST_TILES_HALF_SYNC_16B,
        # A height-sharded input's copies from the host's list, READER_LIST_WINDOW in flight a hart (a list past
        # READER_LIST_MAX_WORDS words falls back to row runs)
        "stripe_reads": (
            f"host lists, {READER_LIST_WINDOW} in flight"
            if plan.contiguous and input_height_sharded
            else "row runs"
            if plan.contiguous
            else "rows"
        ),
        "b_pack_block": stage_b_block(g),
        **(
            {
                "in_place_stripes": plan.in_place_stripes()[0],
                "entry_order": "tokens first",
                "pad_rows_in_place": plan.pad_rows,
                "padded_in_place_stripes": plan.padded_in_place()[0],
                "pad_margin_rows": plan.pad_margin,
            }
            if plan.local
            else {}
        ),
        **(
            {
                "stage_c": "j-tile pairs, descending",
                "result_rows_in_place": plan.own_rows(),
                "stage_b": "every j-tile first" if plan.b_all_first else "a group of D before its stage C",
                "b_slots": plan.b_slots,
            }
            if plan.owner
            else {}
        ),
    }
    plan.ct_args["owner"] = int(plan.owner)
    return plan


def pad_rows_fact(plan, input_tensor, rule=True):
    """Whether LocalStripes' in-place set takes the stripes with pad rows (CallPlan.pad_rows): the op's rule (the
    busiest NEO runs at most regimes.PAD_ROWS_MAX_ROUNDS rounds) and the window's rows below a shard are L1 (the
    input's address at least pad_margin rows of W elements; the shard descriptor moves in 16-B units). Only a
    LocalStripes plan keeps it. `rule=False`: the L1 facts alone (a test pinning the knob)."""
    g = plan.g
    row_bytes = g.W * g.elem
    margin = min(g.top, g.tile - 1)
    mc = input_tensor.memory_config()
    return (
        (not rule or plan.rounds <= regimes.PAD_ROWS_MAX_ROUNDS)
        and mc.buffer_type == ttnn.BufferType.L1
        and mc.shard_spec is not None
        and row_bytes % 16 == 0
        and input_tensor.buffer_address() >= margin * row_bytes
    )


def owner_facts(plan, override_memory_config):
    """(owner, owner_wins) of a LocalStripes plan (regimes.pick's facts). `owner`: stage C can pack into the computing
    core's own result shard: faces mode, a result height-sharded in L1 (its rows at C' * elem, which validate already
    requires of a sharded result), j-tiles in pairs inside groups of two (an even jbt, b_depth 2), a pair a half DEST
    section, at most 16 row-groups a unit (one descriptor each). `owner_wins`: the result rows packed in place are at
    least regimes.OWNER_MIN_SHARE of the result's and no NEO runs more than regimes.OWNER_MAX_ROUNDS units. Sets
    plan.out_shards (the caller clears it unless the regime is LocalStripes+OwnerPacks)."""
    g = plan.g
    mc = override_memory_config
    if not (
        g.out_mode == OUT_FACES
        and plan.sharded_out
        and mc.buffer_type == ttnn.BufferType.L1
        and plan.jbt % 2 == 0
        and plan.b_depth == 2
        and DEST_BLOCK_TILES >= 2
        and g.I_u <= 16
    ):
        return False, False
    spec = mc.shard_spec
    rows = spec.shape[0]
    order = ttnn.corerange_to_cores(spec.grid, None, spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)
    index = {(c.x, c.y): k for k, c in enumerate(order)}
    total = g.N * g.Ho * g.Wo
    shards = {}
    for core in plan.counts:  # an engaged core that holds no result shard packs nothing in place
        k = index.get((core.x, core.y))
        shards[(core.x, core.y)] = (0, 0) if k is None else (k * rows, max(0, min(rows, total - k * rows)))
    plan.out_shards = shards
    rounds = max(_cdiv(cnt, plan.threads[1]) for cnt in plan.counts.values())
    share = plan.own_rows() / total
    return True, share >= regimes.OWNER_MIN_SHARE and rounds <= regimes.OWNER_MAX_ROUNDS


def local_facts(plan, input_tensor, tile_bytes, budget):
    """(local, local_wins) of a ContiguousStripe plan (regimes.pick's facts): whether stripes lie in the consuming
    cluster's own input shard (height-sharded in L1, pages of W elements, every engaged core holding a shard whose
    allocation holds cb_in_shard's C entries, LocalStripes' rings fitting with C_real stripes a NEO) and whether the
    input bytes they save a cluster exceed regimes.LOCAL_MIN_BYTES_PER_CLUSTER. Sets plan.shards and
    plan.in_alloc_rows (the caller clears them unless the regime is LocalStripes)."""
    g = plan.g
    C = plan.threads[1]
    mc = input_tensor.memory_config()
    if (
        mc.buffer_type != ttnn.BufferType.L1
        or mc.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        or mc.shard_spec is None
        or input_tensor.buffer_aligned_page_size() != g.W * g.elem
        or g.C > 32
    ):
        return False, False
    spec = mc.shard_spec
    rows = spec.shape[0]
    if rows * g.W * g.elem < SHARD_RING_ENTRY * C:
        return False, False
    if not rings_fit(ring_set(g, C, g.Wt, tile_bytes, contiguous=True, stripe_depth=g.C), budget):
        return False, False
    order = ttnn.corerange_to_cores(spec.grid, None, spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)
    index = {(c.x, c.y): k for k, c in enumerate(order)}
    pages = g.N * g.C * g.H
    shards = {}
    for core in plan.counts:
        k = index.get((core.x, core.y))
        if k is None:  # a borrowed buffer needs the input's storage on every node it is placed on
            return False, False
        shards[(core.x, core.y)] = (k * rows, max(0, min(rows, pages - k * rows)))
    plan.shards, plan.in_alloc_rows = shards, rows
    saved = plan.in_place_stripes()[1]
    return saved > 0, saved / max(1, len(plan.counts)) > regimes.LOCAL_MIN_BYTES_PER_CLUSTER


# ---------------------------------------------------------------------------
# The ProgramSpec
# ---------------------------------------------------------------------------


def stage_b_block(g: Geometry) -> int:
    """Stage B's untilize block in tiles (kernels/fold_compute.cpp, PB): the largest divisor of C_real (of K when no
    channel is padded, so the B row is DEST's order itself) that fits one DEST section."""
    n = g.K if g.Cp == g.C else g.C
    return next(d for d in range(min(n, DEST_BLOCK_TILES), 0, -1) if n % d == 0)


def _dm_config(make, explicit_rings):
    hw = make()
    if explicit_rings:
        hw.config_2xx = E.DataMovementHardwareConfig.DataMovement2XXConfig(disable_dfb_implicit_sync_for=explicit_rings)
    return hw


class SourceMap:
    """Where an input page lies, for a height-sharded input: page p is row p % rows of shard p // rows, on the k-th core
    of the shard grid in its orientation, at the buffer's address (the same on every core); the NoC coordinates are the
    device's (worker_core_from_logical_core), what the input's TensorAccessor holds."""

    def __init__(self, input_tensor):
        spec = input_tensor.memory_config().shard_spec
        self.rows = spec.shape[0]
        device = input_tensor.device()
        order = ttnn.corerange_to_cores(spec.grid, None, spec.orientation == ttnn.ShardOrientation.ROW_MAJOR)
        self.xy = [device.worker_core_from_logical_core(c) for c in order]
        self.base = input_tensor.buffer_address()
        self.page = input_tensor.buffer_aligned_page_size()

    def runs(self, first, count):
        """[(noc_x | noc_y << 8 | pages << 16, L1 address)] of pages [first, first + count): one a run in one shard."""
        out = []
        while count:
            k, r = divmod(first, self.rows)
            cnt = min(count, self.rows - r)
            xy = self.xy[k]
            out.append((xy.x | (xy.y << 8) | (cnt << 16), self.base + r * self.page))
            first += cnt
            count -= cnt
        return out


def _reader_list(plan, src, core, t, capacity):
    """Reader hart t's list on `core` for kernels/fold_lists_reader.cpp, in issue order: [[w0, run words...]], or None
    when an entry does not fit its encoding. The op's order (a NEO's channel slot outer, the hart's NEOs inner); a copy
    names the slot of its NEO's tile counter by `skip`, the NEO's tokens since the counter's previous copy, credited with
    it; a counter whose round ends in tokens gets a token entry. `capacity`: the counter's slots (stripes a NEO)."""
    g = plan.g
    R, C, _ = plan.threads
    group = C // R
    cnt, start = plan.counts[core], plan.starts[core]
    nxt = [0] * group  # the next slot of each NEO's counter (over the call)
    last = [-1] * group  # the last slot credited, or to be credited by an entry already listed
    out = []
    for rnd in range(_cdiv(cnt, C)):
        copies, length = [], [0] * group
        for j in range(group):
            local = rnd * C + t + j * R
            u = start + (local if local < cnt else rnd * C)
            n, y0, y_valid, rs, re = plan._rows(u)
            mask = plan.local_mask(u, core) if plan.local else 0
            chans = [c for c in range(g.C) if mask >> c & 1] + [c for c in range(g.C) if not mask >> c & 1]
            length[j] = len(chans)
            for k, c in enumerate(chans):
                if mask >> c & 1:
                    continue
                runs = src.runs((n * g.C + c) * g.H + (y0 + rs - g.top), re - rs) if re > rs else []
                if len(runs) > 15 or max(rs, re, y_valid) > 63:
                    return None
                copies.append((k, j, nxt[j] + k, rs, re, y_valid, runs))
        copies.sort(key=lambda x: (x[0], x[1]))
        for k, j, slot, rs, re, y_valid, runs in copies:
            skip = slot - last[j] - 1
            if skip > 31:
                return None
            w = [
                rs
                | (re << 6)
                | (y_valid << 12)
                | (j << 18)
                | (len(runs) << 21)
                | (skip << 25)
                | (int(slot >= capacity) << 30)
            ]
            for a, addr in runs:
                w += [a, addr]
            out.append(w)
            last[j] = slot
        for j in range(group):
            end = nxt[j] + length[j] - 1
            if last[j] < end:
                if end - last[j] > 31:
                    return None
                out.append([(j << 18) | ((end - last[j]) << 25) | (int(end >= capacity) << 30) | (1 << 31)])
                last[j] = end
            nxt[j] += length[j]
    return out


def reader_lists(plan, input_tensor):
    """{core: rd_list words}, every core's list padded to the longest: R section offsets, then per hart [count,
    entries...]. None when the call takes fold_contiguous_reader instead: a regime that is not contiguous, an input that
    is not height-sharded (its pages are found by the TensorAccessor on the device), an entry past the encoding, or a
    list longer than READER_LIST_MAX_WORDS."""
    mc = input_tensor.memory_config()
    if not plan.contiguous or mc.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED or mc.shard_spec is None:
        return None
    src = SourceMap(input_tensor)
    R = plan.threads[0]
    lists = {}
    for core in plan.counts:
        sections = [_reader_list(plan, src, core, t, plan.ct_args["stripe_depth"]) for t in range(R)]
        if any(sec is None for sec in sections):
            return None
        words, offsets = [], []
        for ents in sections:
            offsets.append(R + len(words))
            words.append(len(ents))
            for w in ents:
                words += w
        lists[core] = offsets + words
    size = max(len(v) for v in lists.values())
    if size > READER_LIST_MAX_WORDS:
        return None
    return {core: v + [0] * (size - len(v)) for core, v in lists.items()}


def create_program_artifacts(
    input_tensor,
    output_tensor,
    stride_h,
    stride_w,
    use_transpose_as_fold,
    padding,
    override_memory_config,
    collapse_output,
    *,
    split=None,
    threads=None,
    jbt_cap=None,
    grid=None,
    pad_rows=None,
):
    """(ProgramSpec, ProgramRunArgs, tensor_indices) for one ttnn.generic_op([input, output], ...) call."""
    plan = plan_call(
        input_tensor,
        stride_h,
        stride_w,
        use_transpose_as_fold,
        padding,
        override_memory_config,
        collapse_output,
        split=split,
        threads=threads,
        jbt_cap=jbt_cap,
        grid=grid,
        pad_rows=pad_rows,
    )
    if plan.regime == "ChannelsLastRuns":
        return _runs_program(plan, input_tensor, output_tensor)
    if plan.regime == "ChannelsLastSlots":
        return _slots_program(plan, input_tensor, output_tensor)
    R, C, W = plan.threads
    # The writer steps result rows inside a shard at C' * elem bytes; an interleaved result's rows are each their
    # own page, addressed through the accessor one by one, whatever the page's alignment.
    if plan.sharded_out and output_tensor.buffer_aligned_page_size() != plan.g.Co * plan.g.elem:
        raise RuntimeError(
            f"fold: the result's page is {output_tensor.buffer_aligned_page_size()} B, the writer's "
            f"runs need {plan.g.Co * plan.g.elem} B"
        )
    dfbs = [
        E.DataflowBufferSpec(unique_id=name, entry_size=entry, num_entries=n, data_format_metadata=input_tensor.dtype)
        for name, entry, n, _ in plan.rings
    ]
    reader_explicit = [name for name, _, _, side in plan.rings if side == "reader"]
    writer_explicit = [name for name, _, _, side in plan.rings if side == "writer"]
    own = [name for name, _, _, side in plan.rings if side is None]
    if plan.local:
        # LocalStripes: the input's own shard as a ring of the compute kernel's own (STRIDED, nobody pushes or pops
        # it), so stage A unpacks a stripe where it lies; borrowed, it takes no L1.
        dfbs.append(
            E.DataflowBufferSpec(
                unique_id="cb_in_shard",
                entry_size=SHARD_RING_ENTRY,
                num_entries=C,
                data_format_metadata=input_tensor.dtype,
                borrowed_from="input",
            )
        )
        own.append("cb_in_shard")
    accessor = {
        "cb_stripe_rows": "stripe_rows",
        "cb_x_rows": "x_rows",
        "cb_b_rows": "b_rows",
        "cb_out": "out",
        "cb_in_shard": "in_shard",
    }
    compute_bindings = [E.consumer_of(name, accessor[name]) for name in reader_explicit]
    for name in own:  # the compute kernel's own rings: produced and consumed by each NEO
        compute_bindings += [E.producer_of(name, accessor[name]), E.consumer_of(name, accessor[name])]
    compute_bindings += [E.producer_of(name, accessor[name]) for name in writer_explicit]

    dm_schema = E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["unit_start", "num_units"])
    # The contiguous reader and the compute kernel test each stripe against the core's shard (LocalStripes; 0, 0 in
    # the other regimes: no stripe in place).
    in_schema = E.KernelSpec.RuntimeArgSchema(
        runtime_arg_names=["unit_start", "num_units", "shard_first", "shard_pages"]
    )
    zero = (0, 0)
    in_args = {
        "unit_start": plan.starts,
        "num_units": plan.counts,
        "shard_first": {core: (plan.shards or {}).get((core.x, core.y), zero)[0] for core in plan.counts},
        "shard_pages": {core: (plan.shards or {}).get((core.x, core.y), zero)[1] for core in plan.counts},
    }
    # OwnerPacks: each core's own result shard rows (0, 0 in the other regimes: nothing packed in place) and the result
    # buffer's L1 address in 16-B units (the same on every core of a height-sharded result)
    out_args = {
        "out_first": {core: (plan.out_shards or {}).get((core.x, core.y), zero)[0] for core in plan.counts},
        "out_rows": {core: (plan.out_shards or {}).get((core.x, core.y), zero)[1] for core in plan.counts},
    }
    out_base = output_tensor.buffer_address() >> 4 if plan.owner else 0
    compute_schema = E.KernelSpec.RuntimeArgSchema(
        runtime_arg_names=[
            "unit_start",
            "num_units",
            "shard_first",
            "shard_pages",
            "out_first",
            "out_rows",
            "out_base_16B",
        ]
    )
    writer_schema = E.KernelSpec.RuntimeArgSchema(
        runtime_arg_names=["unit_start", "num_units", "out_first", "out_rows"]
    )
    # A height-sharded input in a contiguous regime: the reader walks the host's list (fold_lists_reader.cpp) with
    # `window` copies in flight a hart, transaction ids [1, R * window]; the writer's harts share the ids left, up to
    # USER_TXN_ID_MAX (a shared id only makes a hart's flush wait for its neighbour's writes too).
    rd_list = reader_lists(plan, input_tensor)
    ct_args = plan.ct_args
    reader_ct, reader_source, reader_schema = plan.ct_args, "fold_reader.cpp", dm_schema
    if plan.contiguous:
        reader_source, reader_schema = "fold_contiguous_reader.cpp", in_schema
    if rd_list is not None:
        window = max(1, min(READER_LIST_WINDOW, (USER_TXN_ID_MAX - 1) // R))
        writer_base = 1 + R * window
        ct_args = dict(
            plan.ct_args, writer_trid_base=writer_base, writer_trid_count=min(W, USER_TXN_ID_MAX + 1 - writer_base)
        )
        reader_ct = dict(ct_args, rl_window=window)
        reader_source = "fold_lists_reader.cpp"
        reader_schema = E.KernelSpec.RuntimeArgSchema(
            runtime_arg_names=["unit_start", "num_units", "shard_first", "shard_pages"],
            runtime_array_args=[
                E.KernelSpec.RuntimeArgSchema.ArrayArgDecl(name="rd_list", size=len(next(iter(rd_list.values()))))
            ],
        )
    kernels = [
        E.KernelSpec(
            unique_id="reader",
            source=str(KERNEL_DIR / reader_source),
            hw_config=_dm_config(E.create_reader_datamovement_config, reader_explicit),
            num_threads=R,
            dfb_bindings=[E.producer_of(name, accessor[name]) for name in reader_explicit],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="input")],
            compile_time_args=reader_ct,
            runtime_arg_schema=reader_schema,
        ),
        E.KernelSpec(
            unique_id="compute",
            source=str(KERNEL_DIR / "fold_compute.cpp"),
            # Nothing is multiplied, so the fidelity changes no value; it is always set explicitly. bf16 through a
            # 16-bit DEST is exact. Full sync when stage A's X_c entry (sw tiles in one section) exceeds half DEST.
            # Every ring the NEO reads is unpacked straight into DEST (the transposes run there); on Quasar the mode
            # is kernel-wide, so every consumed ring is marked.
            hw_config=E.ComputeHardwareConfig(
                fpu_math_fidelity=ttnn.MathFidelity.LoFi,
                enable_32_bit_dest=False,
                double_buffer_dest=plan.g.sw <= DEST_TILES_HALF_SYNC_16B,
                unpack_modes={name: E.UnpackMode.UnpackToDest for name in reader_explicit + own},
            ),
            num_threads=C,
            dfb_bindings=compute_bindings,
            compile_time_args=ct_args,
            runtime_arg_schema=compute_schema,
        ),
        E.KernelSpec(
            unique_id="writer",
            source=str(KERNEL_DIR / "fold_writer.cpp"),
            hw_config=_dm_config(E.create_writer_datamovement_config, writer_explicit),
            num_threads=W,
            dfb_bindings=[E.consumer_of(name, accessor[name]) for name in writer_explicit],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
            compile_time_args=ct_args,
            runtime_arg_schema=writer_schema,
        ),
    ]
    spec = E.ProgramSpec(
        name=f"fold_{plan.regime.replace('+', '_')}",
        kernels=kernels,
        dataflow_buffers=dfbs,
        tensor_parameters=[
            E.TensorParameter(unique_id="input", spec=input_tensor.spec),
            E.TensorParameter(unique_id="output", spec=output_tensor.spec),
        ],
        work_units=[E.WorkUnitSpec(name="main", kernels=["reader", "compute", "writer"], target_nodes=plan.core_set)],
    )
    dm_args = {"unit_start": plan.starts, "num_units": plan.counts}
    run = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(
                kernel="reader",
                runtime_arg_values=in_args if plan.contiguous else dm_args,
                **({"runtime_array_arg_values": {"rd_list": rd_list}} if rd_list is not None else {}),
            ),
            E.KernelRunArgs(
                kernel="compute",
                runtime_arg_values=dict(in_args, **out_args, out_base_16B={core: out_base for core in plan.counts}),
            ),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=dict(dm_args, **out_args)),
        ]
    )
    return spec, run, {"input": 0, "output": 1}


# ---------------------------------------------------------------------------
# ChannelsLastRuns: a channels-last input, regrouped by data movement alone
# ---------------------------------------------------------------------------
#
#   unit u = (n, i, jb): image n, output row-group i, j-block jb of jbw result rows (j = jb * jbw ...)
#   reader  one entry of cb_cl_rows per unit: the jbw result rows of C' elements side by side. Zeroed once by iDMA
#           when the unit holds any padded element; then, per data row b of the block (y = i * sh + b) and per
#           result position j, the input positions x = j * sw + a, a < sw, that hold data: one read of the run of
#           their pages when they are contiguous in one bank or shard and the channels are not padded, else one
#           read per page, landing at ((b * sw + a) * Cp + c_front) * elem of row j
#   writer  the unit's result rows: one write per run of rows contiguous in one shard (a height-sharded result
#           whose rows are packed at C' * elem), else one write per row
#
# Knobs: CL_RUNS_THREAD_PLAN (R readers, W writers; R = W, so reader p's entries go to writer p),
# CL_RUNS_DEPTH (entries per thread), and the j-block jbw: the whole result row-group, clamped so an entry is one
# NoC transfer (NOC_MAX_BURST_BYTES).

CL_RUNS_THREAD_PLAN = (3, 3)
CL_RUNS_DEPTH = 2
# Transfers a hart keeps in flight before it waits for them (a barrier on its id): the simulator stops past 16,384
# NoC commands waiting at the NIUs of the whole part, and every hart of every cluster may be issuing at once:
# 32 clusters x 6 harts x 32 = 6,144.
CL_MAX_IN_FLIGHT = 32


def validate_runs_plan(threads):
    r, w = threads
    if not (r >= 1 and r == w and r + w <= FREE_DM_HARTS and r + w <= USER_TXN_ID_MAX):
        raise ValueError(f"fold: ChannelsLastRuns plan (R, W) = {threads}: need R = W >= 1, R + W <= {FREE_DM_HARTS}")


@dataclass
class RunsPlan:
    regime: str
    threads: tuple
    g: Geometry
    jbw: int
    num_jb: int
    num_units: int
    grid: object
    out_sharded: bool
    out_shard_rows: int
    out_runs: bool  # rows of one shard are contiguous at C' * elem: write runs
    in_runs: bool  # the input's pages may be contiguous (sharded, page = C * elem): read runs
    in_dram: bool
    out_dram: bool
    core_set: object = None
    counts: dict = field(default_factory=dict)
    starts: dict = field(default_factory=dict)
    rings: list = field(default_factory=list)
    ct_args: dict = field(default_factory=dict)
    knobs: dict = field(default_factory=dict)
    in_shard_rows: int = 0  # input pages per shard (0: interleaved)


def plan_channels_last(
    input_tensor,
    stride_h,
    stride_w,
    padding,
    override_memory_config,
    *,
    split=None,
    threads=None,
    grid=None,
    jbw_cap=None,
):
    """The plan of a channels-last call (input [N, H, W, C])."""
    elem = input_tensor.element_size()
    g = geometry_of(tuple(input_tensor.shape), stride_h, stride_w, padding, ttnn.TILE_SIZE, elem, nchw=False)
    if grid is None:
        grid = input_tensor.device().compute_with_storage_grid_size()
    slots_ok, slots_why = slots_facts(input_tensor, g, override_memory_config)
    if split == "ChannelsLastSlots" and not slots_ok:
        raise ValueError(f"fold: split 'ChannelsLastSlots' cannot take this call: {slots_why}")
    wants_slots = split in (None, "ChannelsLastSlots")
    if slots_ok and wants_slots and (threads is None or len(threads) == 3):
        plan = plan_slots(
            input_tensor, g, override_memory_config, split=split, threads=threads, grid=grid, iu_cap=jbw_cap
        )
        if plan is not None:
            return plan
        if split == "ChannelsLastSlots":
            raise ValueError(
                "fold: split 'ChannelsLastSlots' cannot take this call: its rings do not fit at one "
                "output row-group a unit"
            )
    threads = tuple(threads) if threads is not None else CL_RUNS_THREAD_PLAN
    validate_runs_plan(threads)
    R, W = threads
    row_bytes = g.Co * elem
    row_fits = row_bytes <= NOC_MAX_BURST_BYTES
    if not row_fits:
        raise NotImplementedError(
            f"fold: a result row of {row_bytes} B is larger than one NoC transfer "
            f"({NOC_MAX_BURST_BYTES} B): ChannelsLastRuns holds whole rows in one entry"
        )
    regime = regimes.pick(
        nchw=False, stride_h=stride_h, stride_w=stride_w, row_aligned=True, fits=True, row_fits=row_fits, split=split
    )
    jbw = max(1, min(g.Wo, NOC_MAX_BURST_BYTES // row_bytes))
    if jbw_cap:
        jbw = min(jbw, jbw_cap)
    num_jb = _cdiv(g.Wo, jbw)
    num_units = g.N * g.Ho * num_jb

    mc_out = override_memory_config
    if mc_out is None:
        raise NotImplementedError("fold: a result placed like the input (override_memory_config=None) is not supported")
    out_sharded = mc_out.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    out_shard_rows = mc_out.shard_spec.shape[0] if out_sharded else 1
    align_out = ttnn.get_l1_alignment() if mc_out.buffer_type == ttnn.BufferType.L1 else ttnn.get_dram_alignment()
    out_runs = out_sharded and row_bytes % align_out == 0
    mc_in = input_tensor.memory_config()
    in_sharded = mc_in.shard_spec is not None
    in_runs = in_sharded and input_tensor.buffer_aligned_page_size() == g.C * elem
    entry = _cdiv(jbw * row_bytes, ttnn.get_l1_alignment()) * ttnn.get_l1_alignment()

    plan = RunsPlan(
        regime=regime,
        threads=threads,
        g=g,
        jbw=jbw,
        num_jb=num_jb,
        num_units=num_units,
        grid=grid,
        out_sharded=out_sharded,
        out_shard_rows=out_shard_rows if out_runs else 1,
        out_runs=out_runs,
        in_runs=in_runs,
        in_dram=mc_in.buffer_type == ttnn.BufferType.DRAM,
        out_dram=mc_out.buffer_type == ttnn.BufferType.DRAM,
        in_shard_rows=mc_in.shard_spec.shape[0] if in_sharded else 1,
    )
    plan.core_set, plan.counts, plan.starts = split_units(num_units, grid, R)
    plan.rings = [("cb_cl_rows", entry, CL_RUNS_DEPTH * R, "both")]
    plan.ct_args = {
        "reader_threads": R,
        "writer_threads": W,
        "reader_trid_base": 1,
        "writer_trid_base": 1 + R,
        "in_h": g.H,
        "in_w": g.W,
        "in_channels": g.C,
        "pad_top": g.top,
        "pad_left": g.left,
        "cp": g.Cp,
        "c_front": g.c_front,
        "stride_h": g.sh,
        "stride_w": g.sw,
        "out_h": g.Ho,
        "out_w": g.Wo,
        "out_row_bytes": row_bytes,
        "elem_bytes": elem,
        "j_block": jbw,
        "num_j_blocks": num_jb,
        "out_runs": int(out_runs),
        "out_shard_rows": out_shard_rows if out_runs else 1,
        "max_in_flight": CL_MAX_IN_FLIGHT,
    }
    plan.knobs = {
        "thread_plan": [R, 0, W],
        "j_block_rows": jbw,
        "num_j_blocks": num_jb,
        "depth": CL_RUNS_DEPTH,
        "read_runs": in_runs,
        "write_runs": out_runs,
    }
    return plan


def _runs_program(plan, input_tensor, output_tensor):
    R, W = plan.threads
    name, entry, n, _ = plan.rings[0]
    dfbs = [
        E.DataflowBufferSpec(unique_id=name, entry_size=entry, num_entries=n, data_format_metadata=input_tensor.dtype)
    ]
    dm_schema = E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["unit_start", "num_units"])
    kernels = [
        E.KernelSpec(
            unique_id="reader",
            source=str(KERNEL_DIR / "fold_cl_reader.cpp"),
            hw_config=_dm_config(E.create_reader_datamovement_config, [name]),
            num_threads=R,
            dfb_bindings=[E.producer_of(name, "rows")],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="input")],
            compile_time_args=plan.ct_args,
            runtime_arg_schema=dm_schema,
        ),
        E.KernelSpec(
            unique_id="writer",
            source=str(KERNEL_DIR / "fold_cl_writer.cpp"),
            hw_config=_dm_config(E.create_writer_datamovement_config, [name]),
            num_threads=W,
            dfb_bindings=[E.consumer_of(name, "rows")],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
            compile_time_args=plan.ct_args,
            runtime_arg_schema=dm_schema,
        ),
    ]
    spec = E.ProgramSpec(
        name=f"fold_{plan.regime}",
        kernels=kernels,
        dataflow_buffers=dfbs,
        tensor_parameters=[
            E.TensorParameter(unique_id="input", spec=input_tensor.spec),
            E.TensorParameter(unique_id="output", spec=output_tensor.spec),
        ],
        work_units=[E.WorkUnitSpec(name="main", kernels=["reader", "writer"], target_nodes=plan.core_set)],
    )
    dm_args = {"unit_start": plan.starts, "num_units": plan.counts}
    run = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="reader", runtime_arg_values=dm_args),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=dm_args),
        ]
    )
    return spec, run, {"input": 0, "output": 1}


# ---------------------------------------------------------------------------
# ChannelsLastSlots: the call of the Quasar port of ResNet-50, 16-B pages in 64-B DRAM slots, read and written by
# bank runs
# ---------------------------------------------------------------------------
#
#   unit u = (n, ib): image n, i-block ib of I_u output row-groups (Y = I_u * sh padded rows)
#   region (y_local, a): the positions j of padded row y with stride column a, one per 64-B slot row
#   reader   per region one bank run read (every nb-th page of the image row: one bank, back to back), or one iDMA
#            zero write for a pad row; the whole slot zeroed on its first lap (its pad-position rows)
#   compute  per region: tilize with block width V = nb (tile e = positions of parity e), transpose, pack-untilize side
#            by side -> channel rows [c x F * 32] (cb_st); per unit: tilize the B entry 32 rows f at a time with
#            block width F, transpose, pack-untilize m tiles per position tile -> 32 result rows of one bank (cb_out)
#   writer   (hart w serves NEO w) per region one local copy of the C valid channel rows into the B entry at row
#            f = (y_local * sw + a) * Cp + c_front; per output entry one bank-run write
#
# Knobs: FOLD_THREAD_PLAN (shared with TripleTranspose; W = C here), SLOTS_ROWS_PER_ENTRY (k padded rows, k * sw
# regions, a cb_slots entry: the reads a hart keeps in flight), SLOTS_ENTRY_DEPTH (cb_slots entries per NEO),
# SLOTS_ST_DEPTH, OUT_DEPTH_JT (output row-groups per NEO in cb_out),
# DEST_BLOCK_TILES, and the unit height I_u = floor(32 / sh) clamped by the rings (slots_row_groups_of).

SLOTS_ROWS_PER_ENTRY = 4  # k: padded rows a cb_slots entry (k * sw bank-run reads in flight a hart); a divisor of Y
SLOTS_ENTRY_DEPTH = 2  # cb_slots entries per NEO
# I_u: the unit height in output row-groups, floor(32 / sh) at most, lowered until each NEO of the busiest cluster
# runs at least SLOTS_MIN_ROUNDS units, so a unit's gather and its result writes overlap the next unit's reads
# (with one unit a NEO every write waits for every read). None pins nothing: the rule alone sets it.
SLOTS_MIN_ROUNDS = 4
SLOTS_ROW_GROUPS_PER_UNIT = None
SLOTS_ST_DEPTH = 2


def dram_bank_count(device):
    """The DRAM banks an interleaved DRAM tensor's pages are dealt over (queried)."""
    return ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks


@dataclass
class SlotsPlan:
    regime: str
    threads: tuple
    g: Geometry
    I_u: int
    num_ib: int
    V: int
    Wq: int
    F: int
    m: int
    num_units: int
    grid: object
    tile_bytes: int
    slot_bytes: int
    core_set: object = None
    counts: dict = field(default_factory=dict)
    starts: dict = field(default_factory=dict)
    rings: list = field(default_factory=list)
    ct_args: dict = field(default_factory=dict)
    knobs: dict = field(default_factory=dict)


def slots_facts(input_tensor, g: Geometry, override_memory_config):
    """Whether ChannelsLastSlots can take the call, and why not."""
    tile = ttnn.TILE_SIZE
    mc_in = input_tensor.memory_config()
    out = override_memory_config
    if mc_in.buffer_type != ttnn.BufferType.DRAM or mc_in.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False, "the input is not interleaved in DRAM"
    if (
        out is None
        or out.buffer_type != ttnn.BufferType.DRAM
        or out.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        return False, "the result is not interleaved in DRAM"
    if input_tensor.buffer_aligned_page_size() != tile * g.elem:
        return False, "an input page's DRAM slot is not one tile row (64 B for bfloat16)"
    if g.Cp != g.C:
        return False, "the channels are padded"
    nb = dram_bank_count(input_tensor.device())
    if g.sw != nb:
        return False, f"stride_w {g.sw} is not the DRAM bank count {nb} (a bank run is one stride column)"
    if g.Co % tile or (g.Co * g.elem) % ttnn.get_dram_alignment():
        return False, "a result row is not a whole number of tile columns and DRAM slots"
    if g.sh > tile:
        return False, f"stride_h {g.sh} > {tile} (a unit is at most one tile height of padded rows)"
    return True, ""


def slots_rows_per_entry(Y: int, cap: int = SLOTS_ROWS_PER_ENTRY):
    """k: the largest divisor of the unit's Y padded rows not above the cap (a unit is whole entries)."""
    return max(d for d in range(1, min(Y, cap) + 1) if Y % d == 0)


def slots_ring_set(g: Geometry, C: int, I_u: int, F: int, m: int, tile_bytes: int, slot_bytes: int):
    k = slots_rows_per_entry(I_u * g.sh)
    depth = SLOTS_ENTRY_DEPTH
    return [
        ("cb_slots", k * g.sw * F * g.tile * slot_bytes, C * depth, "reader"),
        ("cb_s_tiles", tile_bytes, C * F, None),
        ("cb_st_rows", F * tile_bytes, C * SLOTS_ST_DEPTH, "writer"),
        ("cb_b_rows", I_u * m * F * tile_bytes, C * B_DEPTH, "writer"),
        ("cb_c_tiles", tile_bytes, C * m * F, None),
        ("cb_out", m * tile_bytes, C * OUT_DEPTH_JT * F, "writer"),
    ], depth


def slots_row_groups_of(g: Geometry, C: int, grid, cap=None):
    """I_u before the rings' fit: floor(32 / sh) (a unit is at most one tile height of padded rows), or `cap`,
    lowered while the busiest NEO runs fewer than SLOTS_MIN_ROUNDS units (SLOTS_MIN_ROUNDS)."""
    I_u = min(g.tile // g.sh, cap) if cap else g.tile // g.sh
    neos = grid.x * grid.y * C
    while I_u > 1 and _cdiv(g.N * _cdiv(g.Ho, I_u), neos) < SLOTS_MIN_ROUNDS:
        I_u -= 1
    return I_u


def plan_slots(input_tensor, g: Geometry, override_memory_config, *, split, threads, grid, iu_cap=None):
    tile = ttnn.TILE_SIZE
    elem = g.elem
    tile_bytes = tile * tile * elem
    threads = tuple(threads) if threads is not None else FOLD_THREAD_PLAN
    validate_thread_plan(threads)
    R, C, W = threads
    if W != C:
        raise ValueError(f"fold: ChannelsLastSlots needs one writer hart per NEO (W = C), got {threads}")
    V = g.sw
    Wq = _cdiv(g.Wo, tile * V)
    F = V * Wq
    m = g.Co // tile
    slot_bytes = input_tensor.buffer_aligned_page_size()
    budget = l1_budget_bytes(input_tensor, 0, 1)
    I_u = slots_row_groups_of(g, C, grid, iu_cap or SLOTS_ROW_GROUPS_PER_UNIT)
    while I_u >= 1:
        rings, depth = slots_ring_set(g, C, I_u, F, m, tile_bytes, slot_bytes)
        if all(e * n <= DFB_MAX_RING_BYTES for _, e, n, _ in rings) and sum(e * n for _, e, n, _ in rings) <= budget:
            break
        I_u -= 1
    if I_u < 1:
        return None
    regime = regimes.pick(
        nchw=False, stride_h=g.sh, stride_w=g.sw, row_aligned=True, fits=True, row_fits=True, slots=True, split=split
    )
    num_ib = _cdiv(g.Ho, I_u)
    num_units = g.N * num_ib
    plan = SlotsPlan(
        regime=regime,
        threads=threads,
        g=g,
        I_u=I_u,
        num_ib=num_ib,
        V=V,
        Wq=Wq,
        F=F,
        m=m,
        num_units=num_units,
        grid=grid,
        tile_bytes=tile_bytes,
        slot_bytes=slot_bytes,
    )
    plan.core_set, plan.counts, plan.starts = split_units(num_units, grid, C)
    plan.rings = rings
    plan.ct_args = {
        "reader_threads": R,
        "compute_threads": C,
        "writer_threads": W,
        "reader_trid_base": 1,
        "writer_trid_base": 1 + R,
        "in_h": g.H,
        "in_w": g.W,
        "in_channels": g.C,
        "pad_top": g.top,
        "pad_left": g.left,
        "stride_h": g.sh,
        "stride_w": g.sw,
        "out_h": g.Ho,
        "out_w": g.Wo,
        "cp": g.Cp,
        "c_front": g.c_front,
        "row_groups_per_unit": I_u,
        "num_i_blocks": num_ib,
        "slot_bytes": slot_bytes,
        "region_bytes": F * tile * slot_bytes,
        "slot_depth": depth,
        "rows_per_entry": slots_rows_per_entry(I_u * g.sh),
        "deinterleave": V,
        "chunks": Wq,
        "region_tiles": F,
        "unit_regions": I_u * g.sh * g.sw,
        "unit_f_blocks": I_u * m,
        "out_row_tiles": m,
        "dest_block_tiles": DEST_BLOCK_TILES,
        "out_row_bytes": g.Co * elem,
        "st_row_bytes": F * tile * elem,
        "tile_rows": tile,
    }
    plan.knobs = {
        "thread_plan": list(threads),
        "row_groups_per_unit": I_u,
        "region_tiles": F,
        "deinterleave": V,
        "rows_per_entry": slots_rows_per_entry(I_u * g.sh),
        "slot_depth": depth,
        "st_depth": SLOTS_ST_DEPTH,
        "b_depth": B_DEPTH,
        "out_depth_jt": OUT_DEPTH_JT,
        "dest_block_tiles": DEST_BLOCK_TILES,
        # The reader's DRAM reads: one bank run per (image row, bank), never a read a page.
        "read_runs": "bank",
        "reads_per_image_row_bank": 1,
    }
    return plan


def _slots_program(plan, input_tensor, output_tensor):
    R, C, W = plan.threads
    dfbs = [
        E.DataflowBufferSpec(unique_id=name, entry_size=entry, num_entries=n, data_format_metadata=input_tensor.dtype)
        for name, entry, n, _ in plan.rings
    ]
    acc = {
        "cb_slots": "slots",
        "cb_s_tiles": "s_tiles",
        "cb_st_rows": "st_rows",
        "cb_b_rows": "b_rows",
        "cb_c_tiles": "c_tiles",
        "cb_out": "out",
    }
    compute_bindings = [
        E.consumer_of("cb_slots", "slots"),
        E.producer_of("cb_s_tiles", "s_tiles"),
        E.consumer_of("cb_s_tiles", "s_tiles"),
        E.producer_of("cb_st_rows", "st_rows"),
        E.consumer_of("cb_b_rows", "b_rows"),
        E.producer_of("cb_c_tiles", "c_tiles"),
        E.consumer_of("cb_c_tiles", "c_tiles"),
        E.producer_of("cb_out", "out"),
    ]
    dm_schema = E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["unit_start", "num_units"])
    kernels = [
        E.KernelSpec(
            unique_id="reader",
            source=str(KERNEL_DIR / "fold_slots_reader.cpp"),
            hw_config=_dm_config(E.create_reader_datamovement_config, ["cb_slots"]),
            num_threads=R,
            dfb_bindings=[E.producer_of("cb_slots", acc["cb_slots"])],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="input", accessor_name="input")],
            compile_time_args=plan.ct_args,
            runtime_arg_schema=dm_schema,
        ),
        E.KernelSpec(
            unique_id="compute",
            source=str(KERNEL_DIR / "fold_slots_compute.cpp"),
            hw_config=E.ComputeHardwareConfig(
                fpu_math_fidelity=ttnn.MathFidelity.LoFi, enable_32_bit_dest=False, double_buffer_dest=True
            ),
            num_threads=C,
            dfb_bindings=compute_bindings,
            compile_time_args=plan.ct_args,
            runtime_arg_schema=E.KernelSpec.RuntimeArgSchema(runtime_arg_names=["num_units"]),
        ),
        E.KernelSpec(
            unique_id="writer",
            source=str(KERNEL_DIR / "fold_slots_writer.cpp"),
            hw_config=_dm_config(E.create_writer_datamovement_config, ["cb_st_rows", "cb_b_rows", "cb_out"]),
            num_threads=W,
            dfb_bindings=[
                E.consumer_of("cb_st_rows", "st_rows"),
                E.producer_of("cb_b_rows", "b_rows"),
                E.consumer_of("cb_out", "out"),
            ],
            tensor_bindings=[E.TensorBinding(tensor_parameter_name="output", accessor_name="output")],
            compile_time_args=plan.ct_args,
            runtime_arg_schema=dm_schema,
        ),
    ]
    spec = E.ProgramSpec(
        name=f"fold_{plan.regime}",
        kernels=kernels,
        dataflow_buffers=dfbs,
        tensor_parameters=[
            E.TensorParameter(unique_id="input", spec=input_tensor.spec),
            E.TensorParameter(unique_id="output", spec=output_tensor.spec),
        ],
        work_units=[E.WorkUnitSpec(name="main", kernels=["reader", "compute", "writer"], target_nodes=plan.core_set)],
    )
    dm_args = {"unit_start": plan.starts, "num_units": plan.counts}
    run = E.ProgramRunArgs(
        kernel_run_args=[
            E.KernelRunArgs(kernel="reader", runtime_arg_values=dm_args),
            E.KernelRunArgs(kernel="compute", runtime_arg_values={"num_units": plan.counts}),
            E.KernelRunArgs(kernel="writer", runtime_arg_values=dm_args),
        ]
    )
    return spec, run, {"input": 0, "output": 1}
