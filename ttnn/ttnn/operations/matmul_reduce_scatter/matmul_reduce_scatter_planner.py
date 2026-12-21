# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host planner of matmul_reduce_scatter: integers in, integers out (no device, no tensors).

A Python port of the in-tree ttnn op's planner (ttnn/cpp/ttnn/operations/experimental/ccl/
matmul_reduce_scatter_prefill/device/matmul_reduce_scatter_prefill_planner.cpp): the transport schedule
(build_schedule, plan_transport, entry_finish_plan), the matmul grid and blocking (choose_grid, footprint,
choose_k_block, super-block) and the output-chunk search (chunk_candidates, plan_chunk_geometry, chunk_cost_us).

Every knob of the design is a field of Plan (op_design.md "Knob table"); nothing here reads a device.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

# Schedule kinds and directions
LINE, RING_UNBALANCED, RING_BALANCED = "line", "ring_unbalanced", "ring_balanced"
FWD, BWD, FIN = 0, 1, 2
STRIP_ROW, STRIP_COL = "row", "col"
M_ON_X, M_ON_Y = "m_on_x", "m_on_y"
HALF_K, HALF_N, HALF_M = "k", "n", "m"

STAGE_TILE_BYTES = 2048  # bf16 tile: finished / arrival / zero slots, port chunks
HOLD_TILE_BYTES = 4096  # fp32 tile: the matmul partial hold
DEPTH_STREAM = 3  # A / W window depths of the stream regime
RESIDENT_STREAM_DEPTHS = (3, 2)
SUPER_BLOCK = 2  # K-windows per DEST-resident pack
SUPER_BLOCK_EXTRA = 2  # look-ahead windows beyond a super-block
DEPTH_HOLD = 2  # fp32 hold slots when some entry lags
ZONE_SETS = 2  # chunks' arrivals the zones hold at once
MAX_AUTO_CHUNKS = 256
KB_MAX = 24
KB_MAX_SMALL = 16
COMPUTE_BOUND_CORE_TILES = 8
KB_MAX_CHUNKED = 32
KB_MIN_RESIDENT = 8
DEST_TILES_FP32_FULL_SYNC = 8  # subblock area cap (fp32 DEST, full sync)
# chunk_cost_us fit (the in-tree planner's model)
COST_FPU_EFF = 0.93
COST_STEP_US = 1.4
COST_STEP_STREAM_US = 2.1
COST_HANDOFF_US = 0.29
COST_DRAM_GBPS = 200.0
COST_FLOOR_US = 8.0
CLOCK_MHZ = 1350.0

# Constants the descriptor needs too
DEPTH_HANDOFF = 2  # finished slots per matmul core
MAILBOX_STRIDE = 16  # bytes per matmul core in a port's mailbox
PORT_GROUP = 4  # chunks per port batch (PORT_CHUNKS holds 2 batches)
PREFETCH_STEPS = 1  # K-block windows a sender reads ahead
L1_HEADROOM = 64 * 1024  # bytes kept free per core beyond the footprint


class L1Miss(Exception):
    pass


class GeometryMiss(Exception):
    pass


def div_up(a, b):
    return -(-a // b)


@dataclass
class Role:
    dir: int = FIN
    is_start: bool = False
    distance: int = 0


@dataclass
class ChipSchedule:
    roles: list  # [block][half] -> Role
    entries: list  # [half] -> [block]
    arrivals: list = field(default_factory=lambda: [[[], []], [[], []]])  # [half][dir] -> [block]
    thresholds: list = field(default_factory=lambda: [[{}, {}], [{}, {}]])  # [half][dir] -> {block: thr}
    produced_at: list = field(default_factory=lambda: [[{}, {}], [{}, {}]])  # [half][dir] -> {block: entry}


@dataclass
class Transport:
    chips: list
    slots: tuple


@dataclass
class GridChoice:
    strip: str
    orient: str
    grid_m: int
    grid_n: int
    core_m: int
    core_n: int
    subblock: tuple


@dataclass
class Plan:
    n_m: int
    n_n: int
    chunk_m: int
    chunk_n: int
    zone_sets: int
    grid: GridChoice
    resident: bool
    kb: int
    depths: tuple  # (A, W) window depths in K-blocks
    super_block: int
    depth_hold: int
    half_split: str
    sched: Transport
    P: int  # slot tiles (core_m * core_n)
    footprint: int  # bytes per matmul core


def role_of(p, b, h, G, kind):
    if b == p:
        return Role(FIN, False, 0)
    if kind == LINE:
        if b > p:
            return Role(FWD, p == 0, b - p)
        return Role(BWD, p == G - 1, p - b)
    df = (b + G - p) % G
    db = G - df
    if kind == RING_UNBALANCED:
        nf = G // 2
        nb = G - 1 - nf
        if df <= nf:
            return Role(FWD, df == nf, df)
        return Role(BWD, db == nb, db)
    H = G // 2
    if h == 0:
        if df <= H:
            return Role(FWD, df == H, df)
        return Role(BWD, db == H - 1, db)
    if df <= H - 1:
        return Role(FWD, df == H - 1, df)
    return Role(BWD, db == H, db)


def build_schedule(p, G, kind, mirror):
    roles = [[role_of(p, b, h, G, kind) for h in range(2)] for b in range(G)]

    def sort_key(b, h):
        if not mirror:
            key = max(roles[b][0].distance, roles[b][1].distance)
            return (-key, 0 if roles[b][0].dir == FWD else 1, b)
        first = FWD if h == 0 else BWD
        return (-roles[b][h].distance, 0 if roles[b][h].dir == first else 1, b)

    entries = []
    for h in range(2):
        others = sorted((b for b in range(G) if b != p), key=lambda b: sort_key(b, h))
        entries.append(others + [p])
    return roles, entries


def plan_transport(G, kind, mirror):
    ring = kind != LINE
    mirror = mirror and kind == RING_BALANCED
    sch = [build_schedule(p, G, kind, mirror) for p in range(G)]

    def up(p, d):
        q = p - 1 if d == FWD else p + 1
        if ring:
            return q % G
        return q if 0 <= q < G else None

    chips = []
    for p in range(G):
        roles, entries = sch[p]
        sc = ChipSchedule(roles=roles, entries=entries)
        for h in range(2):
            for d in (FWD, BWD):
                u = up(p, d)
                lst = []
                for b in entries[h]:
                    r = roles[b][h]
                    if r.dir == d and not r.is_start:
                        assert u is not None and sch[u][0][b][h].dir == d, ("schedule", p, b, h, d)
                        lst.append(b)
                    elif r.dir == FIN and u is not None and sch[u][0][b][h].dir == d:
                        lst.append(b)
                seq = [b for b in sch[u][1][h] if sch[u][0][b][h].dir == d] if u is not None else []
                assert sorted(seq) == sorted(lst), ("arrival lists disagree", p, h, d)
                for i, b in enumerate(seq):
                    sc.thresholds[h][d][b] = i + 1  # every unit carries its increment
                    sc.produced_at[h][d][b] = sch[u][1][h].index(b)
                if mirror:
                    for b in lst:
                        if roles[b][h].dir != FIN:
                            assert sc.produced_at[h][d][b] < entries[h].index(b), ("mirror deadlock", p, b, h, d)
                sc.arrivals[h][d] = lst
        chips.append(sc)
    slots = []
    for d in (FWD, BWD):
        m = 1
        for sc in chips:
            for h in range(2):
                m = max(m, len(sc.arrivals[h][d]))
        slots.append(m)
    return Transport(chips=chips, slots=tuple(slots))


def entry_finish_plan(sc, half):
    """[(mask, lag)] per entry of `half`: mask bit 0 / 1 = the fwd / bwd arrival is added in."""
    entries = sc.entries[half]
    out = []
    for e, b in enumerate(entries):
        r = sc.roles[b][half]
        mask = 0
        if r.dir != FIN and not r.is_start:
            mask = 1 if r.dir == FWD else 2
        elif r.dir == FIN:
            for d in (0, 1):
                if b in sc.arrivals[half][d]:
                    mask |= 1 << d
        lag = any((mask >> d) & 1 and sc.produced_at[half][d][b] >= e for d in (0, 1))
        out.append((mask, 1 if (lag and e + 1 < len(entries)) else 0))
    return out


def hold_depth(t):
    for sc in t.chips:
        for h in range(2):
            if any(lag for _, lag in entry_finish_plan(sc, h)):
                return DEPTH_HOLD
    return 1


def window_depths(resident, depth):
    return (depth, depth) if resident else (DEPTH_STREAM, DEPTH_STREAM)


def choose_subblock(rows, cols):
    """The largest h x w (h | rows, w | cols, h * w <= 8), ties to the wider."""
    best = (1, 1)
    for h in range(1, rows + 1):
        if rows % h:
            continue
        for w in range(1, cols + 1):
            if cols % w or h * w > DEST_TILES_FP32_FULL_SYNC:
                continue
            if h * w > best[0] * best[1] or (h * w == best[0] * best[1] and w > best[1]):
                best = (h, w)
    return best


@dataclass
class _Geo:
    core_m: int
    core_n: int
    tA: int
    tW: int
    scatter_dim: int
    P: int
    slots: tuple
    hold_depths: tuple  # [resident]
    zone_sets: int


def footprint(kb, resident, depth, Kt, geo, depths=None):
    P = geo.P
    rA = resident and geo.scatter_dim == -1
    rW = resident and geo.scatter_dim == -2
    dA, dW = depths if depths is not None else window_depths(resident, depth)
    a = geo.tA * (geo.core_m * Kt if rA else dA * geo.core_m * kb)
    w = geo.tW * (Kt * geo.core_n if rW else dW * kb * geo.core_n)
    hold = HOLD_TILE_BYTES * geo.hold_depths[1 if resident else 0] * P
    staging = STAGE_TILE_BYTES * ((DEPTH_HANDOFF + geo.zone_sets * (geo.slots[0] + geo.slots[1])) * P)
    port = staging + STAGE_TILE_BYTES * 2 * PORT_GROUP * P
    return max(a + w + hold + staging + STAGE_TILE_BYTES, port)


def choose_grid(gx, gy, block_m, block_n, L, column_major):
    best = None
    for strip in (STRIP_ROW, STRIP_COL):
        strip_len = gx if strip == STRIP_ROW else gy
        if 2 * L > strip_len or (column_major and strip == STRIP_ROW):
            continue
        rx = gx if strip == STRIP_ROW else gx - 1
        ry = gy - 1 if strip == STRIP_ROW else gy
        for orient in (M_ON_X, M_ON_Y):
            ext_m = rx if orient == M_ON_X else ry
            ext_n = ry if orient == M_ON_X else rx
            core_m = div_up(block_m, min(ext_m, block_m))
            grid_m = div_up(block_m, core_m)
            core_n = div_up(block_n, min(ext_n, block_n))
            grid_n = div_up(block_n, core_n)
            sb = choose_subblock(core_m, core_n)
            ragged = grid_m * core_m * grid_n * core_n - block_m * block_n
            key = (strip != STRIP_ROW, core_m * core_n, -(sb[0] * sb[1]), ragged, grid_m * grid_n, strip != STRIP_ROW)
            if best is None or key < best[0]:
                best = (key, GridChoice(strip, orient, grid_m, grid_n, core_m, core_n, sb))
    if best is None:
        raise GeometryMiss(f"matmul_reduce_scatter: no transport strip of the {gx}x{gy} grid fits {2 * L} ports")
    return best[1]


def chunk_candidates(block_m, block_n, scatter_dim):
    inner_n = scatter_dim == -1
    seen = set()
    out = []
    limit = min(MAX_AUTO_CHUNKS, block_m * block_n)
    for total in range(1, limit + 1):
        pairs = [(total // d, d) for d in range(1, total + 1) if total % d == 0]
        pairs.sort(key=lambda x: -(x[1] if inner_n else x[0]))
        for n_m, n_n in pairs:
            if n_m > block_m or n_n > block_n:
                continue
            k = (div_up(block_m, n_m), div_up(block_n, n_n))
            if k in seen:
                continue
            seen.add(k)
            out.append((n_m, n_n))
    return out


@dataclass(frozen=True)
class PlanInputs:
    G: int
    kind: str
    L: int
    Mt: int
    Kt: int
    Nt: int
    block_m: int
    block_n: int
    gx: int
    gy: int
    tA: int
    tW: int
    scatter_dim: int
    budget: int
    column_major_ccl: bool


def plan_chunk_geometry(n_m_req, n_n_req, pin):
    chunk_m = div_up(pin.block_m, n_m_req)
    chunk_n = div_up(pin.block_n, n_n_req)
    n_m = div_up(pin.block_m, chunk_m)
    n_n = div_up(pin.block_n, chunk_n)
    chunks = n_m * n_n
    zone_sets = 1 if chunks == 1 else max(1, min(ZONE_SETS, chunks))
    gd = choose_grid(pin.gx, pin.gy, chunk_m, chunk_n, pin.L, pin.column_major_ccl)
    if pin.kind == RING_BALANCED and gd.grid_m * gd.grid_n < 2:
        raise GeometryMiss("matmul_reduce_scatter: a balanced ring needs >= 2 matmul cores (two halves)")
    mirror_split = HALF_K
    if pin.kind == RING_BALANCED:
        if pin.scatter_dim == -1 and gd.grid_n >= 2:
            mirror_split = HALF_N
        elif pin.scatter_dim == -2 and gd.grid_m >= 2:
            mirror_split = HALF_M
    P = gd.core_m * gd.core_n
    sched_of = [plan_transport(pin.G, pin.kind, r == 1 and mirror_split != HALF_K) for r in range(2)]
    geo = _Geo(
        core_m=gd.core_m,
        core_n=gd.core_n,
        tA=pin.tA,
        tW=pin.tW,
        scatter_dim=pin.scatter_dim,
        P=P,
        slots=sched_of[1].slots,
        hold_depths=(hold_depth(sched_of[0]), hold_depth(sched_of[1])),
        zone_sets=zone_sets,
    )
    # the footprint reads the slots of the regime it scores
    def geo_for(resident):
        g = _Geo(**{**geo.__dict__, "slots": sched_of[1 if resident else 0].slots})
        return g

    kb_cap = KB_MAX if chunks == 1 else KB_MAX_CHUNKED
    resident, kb, depth = _choose_k_block_regimes(pin.Kt, pin.budget, kb_cap, geo_for)
    if chunks == 1 and resident and gd.core_m * gd.core_n >= COMPUTE_BOUND_CORE_TILES:
        small = _choose_k_block_regimes(pin.Kt, pin.budget, KB_MAX_SMALL, geo_for)
        if small[0]:
            resident, kb, depth = small
    base = window_depths(resident, depth)
    super_block = 1
    depths = base
    g = geo_for(resident)
    if (pin.Kt // kb) % SUPER_BLOCK == 0:
        d = SUPER_BLOCK + SUPER_BLOCK_EXTRA
        deep = (max(d, base[0]), max(d, base[1]))
        if footprint(kb, resident, depth, pin.Kt, g, deep) <= pin.budget:
            super_block = SUPER_BLOCK
            depths = deep
    r = 1 if resident else 0
    half_split = mirror_split if (resident or mirror_split == HALF_N) else HALF_K
    return Plan(
        n_m=n_m,
        n_n=n_n,
        chunk_m=chunk_m,
        chunk_n=chunk_n,
        zone_sets=zone_sets,
        grid=gd,
        resident=resident,
        kb=kb,
        depths=depths,
        super_block=super_block,
        depth_hold=g.hold_depths[r],
        half_split=half_split,
        sched=sched_of[r],
        P=P,
        footprint=footprint(kb, resident, depth, pin.Kt, g, depths),
    )


def _choose_k_block_regimes(Kt, budget, kb_max, geo_for):
    """choose_k_block, scoring the resident regime with its own schedule's slots and the stream regime with its own."""

    def divisors(cap):
        out = [d for d in range(min(Kt, cap), 0, -1) if Kt % d == 0]
        out += [d for d in range(cap + 1, Kt + 1) if Kt % d == 0]
        return out

    gr, gs = geo_for(True), geo_for(False)
    for depth in RESIDENT_STREAM_DEPTHS:
        for kb in divisors(kb_max):
            if kb < min(Kt, KB_MIN_RESIDENT):
                continue
            if footprint(kb, True, depth, Kt, gr) <= budget:
                return True, kb, depth
    for kb in divisors(kb_max):
        if footprint(kb, False, RESIDENT_STREAM_DEPTHS[0], Kt, gs) <= budget:
            return False, kb, 0
    raise L1Miss("matmul_reduce_scatter: even kb=1 exceeds the L1 budget")


def chunk_cost_us(pl, pin):
    C = pl.n_m * pl.n_n
    cores = pl.grid.grid_m * pl.grid.grid_n
    k_steps = pin.Kt // pl.kb
    steps = C * pin.G * k_steps
    step_us = COST_STEP_US if pl.resident else COST_STEP_STREAM_US
    compute = C * pin.G * pl.P * pin.Kt * 32 / CLOCK_MHZ / COST_FPU_EFF + step_us * steps
    a_bytes = pin.Mt * pin.Kt * pin.tA
    w_bytes = pin.Kt * pin.Nt * pin.tW
    if pin.scatter_dim == -1:
        traffic = (a_bytes if pl.resident else pin.G * pl.n_n * a_bytes) + pl.n_m * w_bytes
    else:
        traffic = (w_bytes if pl.resident else pin.G * pl.n_m * w_bytes) + pl.n_n * a_bytes
    dram = traffic / (COST_DRAM_GBPS * 1e3)
    transport = COST_HANDOFF_US * C * (pin.G - 1) * cores / pin.L
    return COST_FLOOR_US + max(compute, dram, transport)


@functools.lru_cache(maxsize=64)
def solve_plan(pin: PlanInputs, chunks=None):
    """The plan: `chunks` = (n_m, n_n) forces a chunk split; None = the cheapest (chunk_cost_us) of the unchunked
    plan and the chunk candidates that fit L1 (scatter on M keeps the unchunked plan whenever it fits)."""
    if chunks is not None:
        return plan_chunk_geometry(chunks[0], chunks[1], pin)
    best = None
    try:
        unchunked = plan_chunk_geometry(1, 1, pin)
    except L1Miss:
        unchunked = None
    if unchunked is not None:
        if pin.scatter_dim == -2:
            return unchunked
        best = (chunk_cost_us(unchunked, pin), unchunked)
    for n_m, n_n in chunk_candidates(pin.block_m, pin.block_n, pin.scatter_dim):
        if n_m * n_n == 1:
            continue
        try:
            cand = plan_chunk_geometry(n_m, n_n, pin)
        except (L1Miss, GeometryMiss):
            continue
        cost = chunk_cost_us(cand, pin)
        if best is None or cost < best[0]:
            best = (cost, cand)
    if best is None:
        raise L1Miss(f"matmul_reduce_scatter: no split of the {pin.block_m}x{pin.block_n}-tile block fits L1")
    return best[1]
