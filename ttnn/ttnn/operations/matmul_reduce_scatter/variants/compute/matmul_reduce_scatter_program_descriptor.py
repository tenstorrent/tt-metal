# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program descriptor of matmul_reduce_scatter: the host plan and one ProgramDescriptor per chip.

Design: op_design.md. In short, per chip:
  * matmul cores (two halves of the matmul rectangle) compute pieces of the partial product in transport order with a
    2D multicast matmul (A along the N-band line, W along the M-band line), fp32 packer-L1 accumulation, then add
    the arriving partial(s) of the same piece and pack bf16;
  * port cores (one per direction and link, on the last grid column) pull finished pieces from the matmul cores'
    L1 and send them over the fabric into the next chip's DRAM landing pages, with a fused increment of the consuming
    core's arrival counter;
  * the owner's last piece is written to the output tensor(s).
Every block factor, depth and core assignment is a field of Plan (one source of truth).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import ttnn

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
READER = os.path.join(KERNEL_DIR, "matmul_reduce_scatter_reader.cpp")
COMPUTE = os.path.join(KERNEL_DIR, "matmul_reduce_scatter_compute.cpp")
WRITER = os.path.join(KERNEL_DIR, "matmul_reduce_scatter_writer.cpp")
PORT_READER = os.path.join(KERNEL_DIR, "matmul_reduce_scatter_port_reader.cpp")
PORT_SENDER = os.path.join(KERNEL_DIR, "matmul_reduce_scatter_port_sender.cpp")

# Circular buffer indices (semantic names in the kernels). cb_finished is FIRST and the same size on every core
# (matmul and port): the allocator then gives it the same L1 address everywhere, which the ports' pull relies on.
CB_FINISHED, CB_ACT, CB_WGT, CB_PARTIAL, CB_ARR_E, CB_ARR_W, CB_PORT = range(7)
# Program semaphores. Matmul cores: per-direction "consumed" acks from the ports. Port cores: per-half handoff counts.
SEM_CONSUMED = (0, 1)
SEM_HANDOFF = (0, 1)
SEM_FILL = 2  # matmul cores: the resident W's first-entry windows landed by the reader (wgt_fill)
FIRST_MCAST_SEM = 3
# Directions of travel: E = toward group position p + 1, W = toward p - 1.
E, W = 0, 1
ROLE_START, ROLE_RELAY, ROLE_FINAL = 0, 1, 2
TILE_BF16 = 2048
TILE_FP32 = 4096
MAX_MATMUL_CORES = 110  # Blackhole di/dt limit
MAX_COMMON_ARGS = 300
# A K-block window should carry at least this much matmul (busiest core, cycles: bm x bn x kb tile matmuls x 16 x
# fidelity phases) to cover the streamed feed's fixed cost per window (DRAM read latency + multicast handshake, ~2.4 us
# on deepseek_v3_o_proj with two senders). Below it the planner may double the K-block cap (Perf 1, bucket compute,
# measured with kb_max 32: deepseek_v3_o_proj (3072 cycles at kb 16) -4.7%, kimi_k3_dense_ffn_down_ring (2304 at kb
# 12) -9.7%; above it the larger K-block was slower: kimi_k3_kda_o_proj_ring (4608) +2.4%, glm53_o_proj (5120) +3.0%,
# mimo_v26_flash_o_proj (8192) +6.8%).
WINDOW_MIN_CYCLES = 4096

# First-pass group: a port's per-piece send rate (bytes / us). Measured on the column strip (perf_experiments/
# first_pass_interleave, kimi_k31_o_proj: 25 core chunks of 6 tiles, 307,200 B, in 17.8 us per item, back to back);
# the row strip's ports send 1.43x faster (Perf 2, port_rate). The group is taken only where the matmul paces the ring.
PORT_BYTES_PER_US = {"col": 17_300, "row": 24_700}
# First-pass group, second condition: the first pass's DRAM rate (bytes / us) measured on kimi_k3_dense_ffn_down_ring's
# entry 0 (18.8 MB in 54.2 us, perf_experiments/a_fill_noc0), and how far the first pass's reads (the resident operand
# once + one entry's streamed operand) must outlast one entry's matmul for the group to pay (Perf 1 of bucket compute,
# round 3, perf_experiments/integrate, on top of the per-piece band rotation): kimi_k3_dense_ffn_down_ring at 1.45x
# -4.2% / -4.3% (fastest / slowest chip); deepseek_v3_o_proj at 1.06x and kimi_k3_kda_o_proj_ring at 0.96x gain nothing
# (their entry-0 excess is the first window's latency, not a read-rate deficit) and lose on the slowest chip: +1.1% and
# +5.0% over the rotation alone (the chips drift apart: per-call spread 3.2 -> 5.2 and 2.0 -> 15.5 us).
FIRST_PASS_BYTES_PER_US = 347_000
GROUP_MIN_FILL_RATIO = 1.25

# Knobs (defaults; MRS_<NAME> environment variables override for perf experiments).
KNOBS = {
    "handoff_depth": 2,  # cb_finished slots per matmul core
    "port_depth": 8,  # core chunks buffered on a port (capped at ~600 KB)
    "stream_depth": 3,  # K-block windows of a streamed operand (read-ahead needs 3)
    # K-block windows of the streamed W ring when A is resident, taken only when they fit on top of the plan (its kb
    # and residency unchanged; make_plan)
    "w_depth": 4,
    "kb_max": 16,  # K tiles per block, upper bound
    "l1_budget": 1_400_000,  # bytes of CBs per core (minus L1 outputs); the allocator hands out 1,461,120
    "chunks": 0,  # pieces per half block; 0 = planner's rule (make_plan)
    "pkt_tiles": 0,  # bf16 tiles per fabric packet; 0 = max payload // 2048
    # entries K-interleaved at the start of a call over the resident operand's first pass (make_plan: only chain
    # starts, one fp32 partial slot each), and the bytes of CBs per core their extra slots may reach: above l1_budget
    # (the plan's knob) but under what the allocator hands out (1,461,120)
    "group": 2,
    "group_l1": 1_440_000,
    "rotate": 1,  # 0: no per-piece band shifts (rotations(); experiments only)
}


def zone_defines():
    """The per-stage device zones (kernels' MaybeDeviceZoneScope) are compiled in with MRS_ZONES=1 only."""
    d = [("MRS_PERF_ZONES", "1")] if os.environ.get("MRS_ZONES") == "1" else []
    # Ablation switches for the perf breakdown (wrong results by design; payload stubbed, synchronization kept):
    # MRS_ABLATE=nomm,nodram,nomcast,noxport (any subset). nomm: the matmul LLK call and the finish math
    # (kernel_lib SKIP_COMPUTE switches); nodram: the operands' DRAM reads; nomcast: the operand multicasts carry 16 B;
    # noxport: the exchange payload (port pulls, fabric writes, landing reads; arrival increments kept).
    for a in filter(None, os.environ.get("MRS_ABLATE", "").split(",")):
        d.append(("MRS_ABL_" + a.strip().upper(), "1"))
        if a.strip() == "nomm":
            d += [("SKIP_COMPUTE", "1"), ("CKL_ELTWISE_CHAIN_SKIP_COMPUTE", "1")]
    return d


def knob(name):
    env = os.environ.get("MRS_" + name.upper())
    return int(env) if env not in (None, "") else KNOBS[name]


@dataclass
class Plan:
    G: int
    ring: bool
    L: int
    scatter_dim: int
    Mt: int
    Kt: int
    Nt: int
    BR: int  # block rows / cols (tiles)
    BC: int
    C: int  # chunks per half block
    halves: list  # per half: (row_off, col_off, rows, cols) inside a block
    pieces: dict  # (half, chunk) -> (row_off, col_off, rows, cols) inside a block
    m_on_y: bool
    gm: int
    gn: int
    bm: int
    bn: int
    P: int
    kb: int
    nkb: int
    a_res: bool
    w_res: bool
    sb_h: int
    sb_w: int
    hw: int  # half width in grid columns
    strip: str  # transport strip: "col" (last grid column) or "row" (grid row 0, ports under their Ethernet cores)
    y0: int  # first grid row of the matmul region
    gx: int
    gy: int
    handoff: int
    port_depth: int
    stream_depth: int
    w_depth: int  # K-block windows of the streamed W ring (stream_depth, or w_depth with A resident when it fits)
    pkt_tiles: int
    footprint: int
    schedules: dict = field(default_factory=dict)  # p -> [entries of half 0, entries of half 1]
    grp: int = 1  # entries K-interleaved at the start of the call (1: none)


def _split(n, parts):
    """n tiles into `parts` contiguous ranges, the first ones one larger."""
    q, r = divmod(n, parts)
    out, off = [], 0
    for i in range(parts):
        size = q + (1 if i < r else 0)
        out.append((off, size))
        off += size
    return out


def _subblock(bm, bn, limit=4):
    """The largest h | bm, w | bn with h * w <= limit; among equal sizes a single reuse row (h == 1 or w == 1) first:
    the compute kernel's row MOP then writes the DEST offset once per (K-block, subblock) and runs the K steps back to
    back (Perf 1, bucket compute, perf_experiments/compute_entry: 4x12 block, 1x4 / 4x1 307.4 us per entry vs 2x2
    311.9), then the wider."""
    best = (1, 1)
    key = lambda h, w: (h * w, min(h, w) == 1, w)
    for h in range(1, bm + 1):
        if bm % h:
            continue
        for w in range(1, bn + 1):
            if bn % w or h * w > limit:
                continue
            if key(h, w) > key(*best):
                best = (h, w)
    return best


def _divisors_desc(n, cap):
    return [d for d in range(min(n, cap), 0, -1) if n % d == 0]


def block_origin(plan, owner):
    if plan.scatter_dim == -1:
        return 0, owner * plan.BC
    return owner * plan.BR, 0


def piece_rect(plan, owner, half, chunk):
    """Global (row_off, col_off, rows, cols) of a piece in the chip's (M, N) partial, in tiles."""
    r0, c0 = block_origin(plan, owner)
    pr, pc, rows, cols = plan.pieces[(half, chunk)]
    return r0 + pr, c0 + pc, rows, cols


def piece_gid(plan, owner, half, chunk):
    return (owner * 2 + half) * plan.C + chunk


def _geometry(Mt, Nt, G, scatter_dim, C):
    BR, BC = (Mt, Nt // G) if scatter_dim == -1 else (Mt // G, Nt)
    along_cols = BC >= BR
    side = BC if along_cols else BR
    if side < 2:
        raise ValueError(f"matmul_reduce_scatter: a {BR}x{BC}-tile block is too small to split between two ring halves")
    halves = []
    for off, size in _split(side, 2):
        halves.append((0, off, BR, size) if along_cols else (off, 0, size, BC))
    pieces = {}
    for h, (hr0, hc0, hr, hc) in enumerate(halves):
        cols_longer = hc >= hr
        side_h = hc if cols_longer else hr
        cc = min(C, side_h)
        for k, (off, size) in enumerate(_split(side_h, cc)):
            pieces[(h, k)] = (hr0, hc0 + off, hr, size) if cols_longer else (hr0 + off, hc0, size, hc)
        for k in range(cc, C):
            pieces[(h, k)] = pieces[(h, cc - 1)]
    return BR, BC, halves, pieces


def _schedules(G, ring, C):
    """Per chip p: [half 0 entries, half 1 entries]; an entry is (owner, chunk, role, send_dir, arr_mask)."""
    out = {}
    for p in range(G):
        per_half = []
        for h in range(2):
            entries = []
            if ring:
                s = 1 if h == 0 else -1
                d = E if s > 0 else W
                for t in range(G):
                    owner = (p - s * (1 + t)) % G
                    for k in range(C):
                        if t == 0:
                            entries.append((owner, k, ROLE_START, d, 0))
                        elif t < G - 1:
                            entries.append((owner, k, ROLE_RELAY, d, 1 << d))
                        else:
                            entries.append((owner, k, ROLE_FINAL, d, 1 << d))
            else:
                east = list(range(G - 1, p, -1))
                west = list(range(0, p))
                order = []
                for i in range(max(len(east), len(west))):
                    if i < len(east):
                        order.append(east[i])
                    if i < len(west):
                        order.append(west[i])
                order.append(p)
                for r in order:
                    for k in range(C):
                        if r > p:
                            entries.append((r, k, ROLE_START if p == 0 else ROLE_RELAY, E, 0 if p == 0 else 1 << E))
                        elif r < p:
                            entries.append(
                                (r, k, ROLE_START if p == G - 1 else ROLE_RELAY, W, 0 if p == G - 1 else 1 << W)
                            )
                        else:
                            mask = (1 << E if p > 0 else 0) | (1 << W if p < G - 1 else 0)
                            entries.append((r, k, ROLE_FINAL, E, mask))
            per_half.append(entries)
        out[p] = per_half
    _check_schedules(out, G, ring)
    return out


def _check_schedules(sched, G, ring):
    """Every arrival comes from the neighbour's send of the same piece, in the same order per (half, direction), and
    the chips can all finish (no cycle between the per-chip entry orders)."""

    def up(p, d):
        q = p - 1 if d == E else p + 1
        return q % G if ring else q

    for p in range(G):
        for h in range(2):
            for d in (E, W):
                need = [(o, k) for (o, k, role, sd, mask) in sched[p][h] if mask >> d & 1]
                if not need:
                    continue
                q = up(p, d)
                assert 0 <= q < G, (p, h, d)
                sent = [(o, k) for (o, k, role, sd, mask) in sched[q][h] if role != ROLE_FINAL and sd == d]
                assert need == sent, f"arrival order mismatch chip {p} half {h} dir {d}: {need} vs {sent}"
    # progress simulation at (chip, half) granularity
    pos = {(p, h): 0 for p in range(G) for h in range(2)}
    done = {}
    progressed = True
    while progressed:
        progressed = False
        for (p, h), i in pos.items():
            if i >= len(sched[p][h]):
                continue
            o, k, role, sd, mask = sched[p][h][i]
            ok = True
            for d in (E, W):
                if mask >> d & 1:
                    q = up(p, d)
                    if not done.get((q, h, o, k, d)):
                        ok = False
            if ok:
                if role != ROLE_FINAL:
                    done[(p, h, o, k, sd)] = True
                pos[(p, h)] = i + 1
                progressed = True
    stuck = [(p, h) for (p, h), i in pos.items() if i < len(sched[p][h])]
    assert not stuck, f"matmul_reduce_scatter: schedule deadlocks at {stuck}"


def make_plan(*, Mt, Kt, Nt, G, ring, L, scatter_dim, gx, gy, tA, tW, l1_reserved, max_payload, fidelity_phases=2):
    """The plan with the chunk count C chosen per shape (Perf 1, measured on all 20 production cases): two pieces per
    half when that costs no tile per core (2 * P2 <= P1), keeps the operand both pieces share resident and loses no
    residency the one-piece plan has; otherwise one piece. MRS_CHUNKS pins C."""
    args = dict(
        Mt=Mt,
        Kt=Kt,
        Nt=Nt,
        G=G,
        ring=ring,
        L=L,
        scatter_dim=scatter_dim,
        gx=gx,
        gy=gy,
        tA=tA,
        tW=tW,
        l1_reserved=l1_reserved,
        max_payload=max_payload,
        fidelity_phases=fidelity_phases,
    )
    strips = [os.environ["MRS_STRIP"]] if os.environ.get("MRS_STRIP") else ["row", "col"]
    plans = {}
    for strip in strips:
        try:
            plans[strip] = _choose_chunks(strip=strip, **args)
        except (ValueError, AssertionError):
            if len(strips) == 1:
                raise
    if "row" in plans and "col" in plans:
        # Perf 2 (port_rate experiment): four ports in grid row 0 under their Ethernet cores send 1.43x faster than four
        # on the last column; the row strip costs the matmul a grid row, so it is taken when that costs no tile per
        # core over the call (P x C) and no residency.
        r, c = plans["row"], plans["col"]
        if r.P * r.C <= c.P * c.C and r.a_res >= c.a_res and r.w_res >= c.w_res and r.kb >= min(c.kb, 8):
            return r
        return c
    return next(iter(plans.values()))


def _choose_chunks(*, strip, **args):
    if knob("chunks"):
        return _make_plan(C0=knob("chunks"), strip=strip, **args)
    p1 = _make_plan(C0=1, strip=strip, **args)
    try:
        p2 = _make_plan(C0=2, strip=strip, **args)
    except (ValueError, AssertionError):
        return p1
    if p1.C != 1 or p2.C != 2:
        return p1
    rows_const = all(len({p2.pieces[(h, k)][0] for k in range(2)}) == 1 for h in range(2))
    shared_resident = p2.a_res if rows_const else p2.w_res
    if 2 * p2.P <= p1.P and shared_resident and p2.a_res >= p1.a_res and p2.w_res >= p1.w_res:
        return p2
    return p1


def _make_plan(
    *, C0, strip, Mt, Kt, Nt, G, ring, L, scatter_dim, gx, gy, tA, tW, l1_reserved, max_payload, fidelity_phases
):
    handoff = knob("handoff_depth")
    port_depth = knob("port_depth")
    stream_depth = knob("stream_depth")
    kb_max = knob("kb_max")
    budget = knob("l1_budget") - l1_reserved
    pkt_tiles = knob("pkt_tiles") or max(1, max_payload // TILE_BF16)

    if strip == "col":  # ports on the last grid column, the matmul on columns 0.. of every row
        y0, rows = 0, gy
        mw = min(gx - 1, MAX_MATMUL_CORES // gy)
        if gy < 2 * L:
            raise ValueError(f"matmul_reduce_scatter: worker grid {gx}x{gy} too small for {L} links per direction")
    else:  # ports in grid row 0 (under their Ethernet cores), the matmul on rows 1..
        y0, rows = 1, gy - 1
        mw = min(gx, MAX_MATMUL_CORES // rows)
        if gx < 4 * L or rows < 2:
            raise ValueError(f"matmul_reduce_scatter: worker grid {gx}x{gy} too small for a row strip")
    mw -= mw % 2
    if mw < 2:
        raise ValueError(f"matmul_reduce_scatter: worker grid {gx}x{gy} too small")
    hw = mw // 2

    last_err = None
    for C in sorted({C0, 2 * C0, 4 * C0, 8 * C0, 16 * C0}):
        BR, BC, halves, pieces = _geometry(Mt, Nt, G, scatter_dim, C)
        PR = max(v[2] for v in pieces.values())
        PC = max(v[3] for v in pieces.values())
        best = None
        for m_on_y in (True, False):
            gm_max, gn_max = (rows, hw) if m_on_y else (hw, rows)
            bm0 = math.ceil(PR / min(gm_max, PR))
            bn0 = math.ceil(PC / min(gn_max, PC))
            # a prime block width forces 1-tile subblocks: one garbage row / column buys a wider subblock
            for bm in (bm0, bm0 + 1):
                for bn in (bn0, bn0 + 1):
                    gm, gn = math.ceil(PR / bm), math.ceil(PC / bn)
                    sh, sw = _subblock(bm, bn)
                    # a tile's cost is the larger of its subblock's unpack ratio (1 + 1/(sh sw)) and its math
                    # (fidelity_phases / 2: at HiFi4 every subblock, 1x1 included, is math-bound, so the block with
                    # the fewest tiles wins). Measured (split_110, LoudBox): mimo_v26_flash_mlp_down (HiFi4) 1x7 tiles
                    # per core in 1x1 subblocks on 100 cores 220.7 us vs 1x8 in 1x4 on 80 cores 242.0 (-8.8%),
                    # mimo_v26_flash_o_proj 120.3 vs 129.0 (-6.7%); at HiFi2 the 1x1 block lost: glm53_qkv_a_rows 1x5
                    # (1x1) 70.4 vs 1x6 (1x3) 67.3 us, mimo_v26_flash_mlp_down at HiFi2 1x7 vs 1x8 flat (165.1 vs 166.3
                    # fastest, slowest +0.6%), so below HiFi3 the unpack ratio decides as before.
                    cost = bm * bn * max(1.0 + 1.0 / (sh * sw), fidelity_phases / 2.0)
                    key = (cost, bm * bn, -(gm * gn), 0 if m_on_y else 1)
                    if best is None or key < best[0]:
                        best = (key, m_on_y, gm, gn, bm, bn)
        _, m_on_y, gm, gn, bm, bn = best
        P = bm * bn
        rows_const = all(len({pieces[(h, k)][0] for k in range(C)}) == 1 for h in range(2))
        cols_const = all(len({pieces[(h, k)][1] for k in range(C)}) == 1 for h in range(2))
        a_res_ok = scatter_dim == -1 and rows_const
        w_res_ok = scatter_dim == -2 and cols_const
        fixed = handoff * P * TILE_BF16 + P * TILE_FP32 + 2 * P * TILE_BF16

        def choose(cap):
            choice = None
            for kb in _divisors_desc(Kt, cap):
                for a_res, w_res in ((a_res_ok, w_res_ok), (False, w_res_ok), (a_res_ok, False), (False, False)):
                    act = (Kt * bm if a_res else stream_depth * bm * kb) * tA
                    wgt = (Kt * bn if w_res else stream_depth * kb * bn) * tW
                    fp = fixed + act + wgt
                    if fp <= budget:
                        # a K-block of at least 8 tiles first (the fp32 L1-acc pack per K-block is the matmul's
                        # overhead), then residency (each operand read once), then the larger K-block
                        score = (min(kb, 8), int(a_res) + int(w_res), kb)
                        if choice is None or score > choice[0]:
                            choice = (score, kb, a_res, w_res, fp)
            return choice

        choice = choose(kb_max)
        # a window too short to cover the feed's per-window cost: a K-block cap twice as large (unless MRS_KB_MAX pins
        # the cap); taken only when it keeps every residency the default cap has
        if choice is not None and not os.environ.get("MRS_KB_MAX"):
            if bm * bn * choice[1] * 16 * fidelity_phases < WINDOW_MIN_CYCLES:
                wide = choose(2 * kb_max)
                if wide is not None and wide[1] > choice[1] and wide[0][1] >= choice[0][1]:
                    choice = wide
        if choice is None:
            last_err = f"P={P} tiles per core does not fit {budget} B of L1"
            continue
        if G * C * 6 + 16 > MAX_COMMON_ARGS:
            last_err = f"{G * C} entries per half exceed the argument table"
            break
        _, kb, a_res, w_res, fp = choice
        sb_h, sb_w = _subblock(bm, bn)
        # A deeper streamed W ring where A is resident and the extra windows fit on top of the plan (kb and residency
        # unchanged): with the per-piece band rotation a column's short window still pays the feed's fixed per-window
        # cost, and the next window then arrives late; a 4th window absorbs it (Perf 1 of bucket compute, round 3,
        # perf_experiments/rotate_remainder + integrate: deepseek_v3_o_proj -2.7% / -3.5% (fastest / slowest) over the
        # rotation alone, kimi_k3_kda_o_proj_ring flat; kimi_k3_dense_ffn_down_ring does not fit it (kb 24 -> 12 would be
        # +11%), so it keeps 3; a deeper streamed A ring (mimo_v26_flash_mlp_down) measured +0.5%, so A keeps 3).
        w_depth = stream_depth
        if a_res and not w_res and knob("w_depth") > stream_depth:
            more = (knob("w_depth") - stream_depth) * kb * bn * tW
            if fp + more <= budget:
                w_depth = knob("w_depth")
                fp += more
        # First-pass group (Perf 1 of bucket compute, round 3, perf_experiments/first_pass_interleave): the first grp
        # entries are K-interleaved so each K-block of the resident operand's first pass feeds grp entries' compute
        # (kimi_k3_dense_ffn_down_ring -4.0% alone, -4.2% on top of the band rotation). A grouped
        # entry finishes later than it would alone, so the group is taken only where that delays nothing:
        # * only entries that start a chain on every chip and half: a chain's first piece finishing later delays every
        #   relay after it (a relay in the group: C = 1 on the ring, mimo_v26_flash_o_proj +6.4%,
        #   mimo_v26_flash_mlp_down slowest chip +9.5%, glm53_o_proj +17%; the line, kimi_k3_dense_ffn_down +3.4%; a
        #   third entry, a relay at C = 2: slowest chip +3..+12%);
        # * only where the matmul paces the ring: a busiest core's matmul per entry (+1 us of finish) at least a port's
        #   send of one piece; where the ports pace it, every send after entry 0's moves with it (kimi_k31_o_proj, 14.6
        #   vs 17.8 us: +6.9%; kimi_k27_dflash_fc +0.6%).
        # The plan above (kb, residency) is unchanged; the extra fp32 slots are taken on top of it where they fit
        # under `group_l1` (kimi_k3_dense_ffn_down_ring: 1,414,656 B).
        sched = _schedules(G, ring, C)
        E_ = len(sched[0][0])
        starts = min(
            next((e for e, en in enumerate(sched[p][h]) if en[2] != ROLE_START), E_) for p in sched for h in range(2)
        )
        mm_us = bm * bn * Kt * 16 * fidelity_phases / 1350.0 + 1.0
        port_us = (gm * gn // L) * P * TILE_BF16 / PORT_BYTES_PER_US[strip]
        # * only where the first pass is read-rate-bound: its reads (the resident operand once per chip + one entry's
        #   streamed operand) at FIRST_PASS_BYTES_PER_US outlast GROUP_MIN_FILL_RATIO x one entry's matmul; otherwise
        #   entry 0's excess is the first window's latency, which no order hides, and the group only delays entry 0's
        #   send (deepseek_v3_o_proj, kimi_k3_kda_o_proj_ring: slowest chip +1.1% / +5.0% over the rotation alone).
        rows0 = sum(pieces[(h, 0)][2] for h in range(2))
        cols0 = sum(pieces[(h, 0)][3] for h in range(2))
        if a_res:
            fill_bytes = Mt * Kt * tA + Kt * cols0 * tW
        elif w_res:
            fill_bytes = Kt * Nt * tW + rows0 * Kt * tA
        else:
            fill_bytes = 0
        rate_bound = fill_bytes / FIRST_PASS_BYTES_PER_US >= GROUP_MIN_FILL_RATIO * (mm_us - 1.0)
        grp = 1
        if (a_res or w_res) and mm_us >= port_us and rate_bound:
            for g in range(min(knob("group"), starts), 1, -1):
                if fp + (g - 1) * P * TILE_FP32 <= knob("group_l1") - l1_reserved:
                    grp = g
                    break
        fp += (grp - 1) * P * TILE_FP32
        port_depth_c = max(2, min(port_depth, (600 * 1024) // (P * TILE_BF16)))
        port_depth_c -= port_depth_c % 2
        return Plan(
            G=G,
            ring=ring,
            L=L,
            scatter_dim=scatter_dim,
            Mt=Mt,
            Kt=Kt,
            Nt=Nt,
            BR=BR,
            BC=BC,
            C=C,
            halves=halves,
            pieces=pieces,
            m_on_y=m_on_y,
            gm=gm,
            gn=gn,
            bm=bm,
            bn=bn,
            P=P,
            kb=kb,
            nkb=Kt // kb,
            a_res=a_res,
            w_res=w_res,
            sb_h=sb_h,
            sb_w=sb_w,
            hw=hw,
            strip=strip,
            y0=y0,
            gx=gx,
            gy=gy,
            handoff=handoff,
            port_depth=port_depth_c,
            stream_depth=stream_depth,
            w_depth=w_depth,
            pkt_tiles=pkt_tiles,
            footprint=fp,
            schedules=sched,
            grp=grp,
        )
    raise ValueError(f"matmul_reduce_scatter: no plan fits L1 ({last_err})")


# ----------------------------------------------------------------------------------------------------------------
# Cores
# ----------------------------------------------------------------------------------------------------------------


def matmul_cores(plan, h):
    """[(logical CoreCoord, band i, band j, index in half)] of half h, row-major over bands."""
    out = []
    for i in range(plan.gm):
        for j in range(plan.gn):
            x, y = (h * plan.hw + j, plan.y0 + i) if plan.m_on_y else (h * plan.hw + i, plan.y0 + j)
            out.append((ttnn.CoreCoord(x, y), i, j, i * plan.gn + j))
    return out


def link_of(plan, ci):
    n = plan.gm * plan.gn
    return ci * plan.L // n


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _rect_crs(plan):
    """The active matmul cores of both halves as rectangles."""
    rngs = []
    for h in range(2):
        x0 = h * plan.hw
        if plan.m_on_y:
            rngs.append(
                ttnn.CoreRange(ttnn.CoreCoord(x0, plan.y0), ttnn.CoreCoord(x0 + plan.gn - 1, plan.y0 + plan.gm - 1))
            )
        else:
            rngs.append(
                ttnn.CoreRange(ttnn.CoreCoord(x0, plan.y0), ttnn.CoreCoord(x0 + plan.gm - 1, plan.y0 + plan.gn - 1))
            )
    return ttnn.CoreRangeSet(rngs)


def strip_cells(plan):
    """Every grid cell of the transport strip (where ports may sit): the columns right of the matmul region, or row 0."""
    if plan.strip == "col":
        x0 = 2 * plan.hw
        return [ttnn.CoreCoord(x, y) for x in range(x0, plan.gx) for y in range(plan.gy)]
    return [ttnn.CoreCoord(x, 0) for x in range(plan.gx)]


def all_cores(plan):
    """Matmul cores + the whole strip: the global semaphores live on all of them (port cells differ per chip)."""
    return [c for h in range(2) for c, *_ in matmul_cores(plan, h)] + strip_cells(plan)


# ---- port placement (Perf 2 / Perf 3): each port at the free strip cell with the fewest NoC1 hops to its link's
# Ethernet core (row strip: grid row 0; column strip: the columns right of the matmul region) ----
# A connection's first runtime argument is its Ethernet channel, the index into the chip's non-harvested Ethernet
# cores (cluster descriptor eth_harvesting_mask over the arch SoC descriptor's eth list; checked against an on-device
# probe on all 16 ring connections). Workers are in translated coordinates, mapped back to physical columns through
# the Tensix harvest mask. No device program runs for this.
_ETH_CACHE = {}


def _eth_maps(mesh_device):
    key = id(mesh_device)
    if key not in _ETH_CACHE:
        import yaml

        desc = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
        root = os.environ.get("TT_METAL_HOME", os.getcwd())
        arch_yaml = {"BLACKHOLE": "blackhole_140_arch.yaml", "WORMHOLE_B0": "wormhole_b0_80_arch.yaml"}[
            str(mesh_device.arch()).split(".")[-1]
        ]
        soc = yaml.safe_load(open(os.path.join(root, "tt_metal", "soc_descriptors", arch_yaml)))
        arch_eth = [tuple(int(v) for v in e.split("-")) for e in soc["eth"]]
        tensix_cols = sorted({int(w.split("-")[0]) for w in soc["functional_workers"]})
        lists = {}
        for chip, uid in desc.get("chip_unique_ids", {}).items():
            h = desc.get("harvesting", {}).get(chip, {})
            mask = int(h.get("eth_harvesting_mask", 0))
            tmask = int(h.get("harvest_mask", 0))
            live = [x for i, x in enumerate(tensix_cols) if not (tmask >> i) & 1]
            t2p = {tensix_cols[k]: px for k, px in enumerate(live)} if h.get("noc_translation", False) else {}
            lists[int(uid)] = ([e for i, e in enumerate(arch_eth) if not (mask >> i) & 1], t2p)
        _ETH_CACHE[key] = (mesh_device, (lists, (int(soc["grid"]["x_size"]), int(soc["grid"]["y_size"]))))
    return _ETH_CACHE[key][1]


def _nearest_strip_core(mesh_device, coord, eth_xy, taken, cells):
    """The free strip cell with the fewest NoC1 hops to the Ethernet core (NoC1 routes -Y then -X, wrapping)."""
    lists, (ngx, ngy) = _eth_maps(mesh_device)
    node = mesh_device.get_fabric_node_id(coord)
    uid = int(ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id), int(node.chip_id)))
    t2p = lists[uid][1]
    ex, ey = eth_xy
    best = None
    for c in cells:
        if (c.x, c.y) in taken:
            continue
        v = mesh_device.worker_core_from_logical_core(c)
        px = t2p.get(v.x, v.x)
        score = ((v.y - ey) % ngy + (px - ex) % ngx, v.y, px)
        if best is None or score < best[0]:
            best = (score, c)
    return best[1]


def place_ports(plan, mesh_device, chips):
    """{(r, c): {(d, l): logical core}} for every chip (chips: coord -> (p, peers, links))."""
    out = {}
    for (r, c), (p, peers, links) in chips.items():
        dirs = [d for d in (E, W) if peers[d] is not None]
        coord = ttnn.MeshCoordinate(r, c)
        lists, _ = _eth_maps(mesh_device)
        node = mesh_device.get_fabric_node_id(coord)
        uid = int(
            ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id), int(node.chip_id))
        )
        eth_list = lists[uid][0]
        taken, placed = set(), {}
        for d in dirs:
            for l in range(plan.L):
                scratch = ttnn.ProgramDescriptor()
                ch = list(
                    ttnn.setup_fabric_connection(
                        mesh_device,
                        node,
                        mesh_device.get_fabric_node_id(peers[d]),
                        links[d][l],
                        scratch,
                        ttnn.CoreCoord(0, 0),
                    )
                )[0]
                core = _nearest_strip_core(mesh_device, coord, eth_list[ch], taken, strip_cells(plan))
                taken.add((core.x, core.y))
                placed[(d, l)] = core
        out[(r, c)] = placed
    return out


# ----------------------------------------------------------------------------------------------------------------
# Program per chip
# ----------------------------------------------------------------------------------------------------------------


def _band_valid(n, b, w):
    lo = b * w
    return max(0, min(w, n - lo))


def rotations(plan):
    """Per piece gid, the band shifts (M, N) of its split: grid line i of the half computes band
    (i + shift_m) mod gm of the piece's rows, line j band (j + shift_n) mod gn of its columns. A remainder leaves one
    band of an axis short; with fixed bands the same grid line is short in every piece and every other line carries
    the full band every entry. The shift moves the short band to another line per piece, so the busiest core's tiles
    over the call approach the even share. Only an axis whose operand is streamed may rotate (a resident operand fixes
    its band per core for the call): N when W streams (scatter -1 with A resident), M when A streams. Shifts are a
    function of the piece alone (the same on every chip), so a landing page (gid, direction, core) still meets the
    same band downstream. Greedy per half over its pieces in gid order: the shift whose per-core cumulative tiles
    (valid rows x valid cols, the compute skips the rest) sorted descending is lexicographically smallest (ties: the
    smallest shift, so a split without a remainder keeps shift 0). Measured (compute bucket Perf 1, round 3,
    perf_experiments/rotate_remainder; 20 x 14-tile pieces on a 10 x 5 half grid, busiest core 48 -> 46 tiles over
    the call): deepseek_v3_o_proj -2.6%, kimi_k3_kda_o_proj_ring -2.8%, kimi_k3_dense_ffn_down_ring -2.1% (fastest
    chip), bit-identical on all 23 LOOSE_CASES."""
    rot_m = knob("rotate") and not plan.a_res and 1 < plan.gm <= 64  # a shift is a 6-bit field of the entry word
    rot_n = knob("rotate") and not plan.w_res and 1 < plan.gn <= 64
    out = {}
    for h in range(2):
        gids = sorted({(piece_gid(plan, o, h, k), k) for o in range(plan.G) for k in range(plan.C)}, key=lambda t: t[0])
        load = [[0] * plan.gn for _ in range(plan.gm)]
        for gid, k in gids:
            _, _, rows, cols = plan.pieces[(h, k)]
            vr = [max(1, _band_valid(rows, b, plan.bm)) for b in range(plan.gm)]
            vc = [max(1, _band_valid(cols, b, plan.bn)) for b in range(plan.gn)]
            cands = [(a, b) for a in (range(plan.gm) if rot_m else [0]) for b in (range(plan.gn) if rot_n else [0])]
            best = None
            for sm, sn in cands:
                new = [
                    [load[i][j] + vr[(i + sm) % plan.gm] * vc[(j + sn) % plan.gn] for j in range(plan.gn)]
                    for i in range(plan.gm)
                ]
                key = sorted((v for row in new for v in row), reverse=True)
                if best is None or key < best[0]:
                    best = (key, sm, sn, new)
            _, sm, sn, load = best
            out[gid] = (sm, sn)
    return out


def _entry_words(plan, p, h, rot=None):
    """Per entry of chip p, half h: [row_off | col_off << 16, rows | cols << 16, role | send_dir << 2 | arr << 4 |
    gid << 8 | shift_m << 20 | shift_n << 26]."""
    rot = rotations(plan) if rot is None else rot
    words = []
    for owner, k, role, sd, mask in plan.schedules[p][h]:
        r0, c0, rows, cols = piece_rect(plan, owner, h, k)
        gid = piece_gid(plan, owner, h, k)
        assert gid < 4096, "piece id is a 12-bit field of the entry word"
        sm, sn = rot[gid]
        words += [
            r0 | (c0 << 16),
            rows | (cols << 16),
            role | (sd << 2) | (mask << 4) | (gid << 8) | (sm << 20) | (sn << 26),
        ]
    return words


def build_program(
    plan,
    mesh_device,
    p,
    coord,
    peers,
    links,
    a,
    w,
    scratch,
    outs,
    sems,
    compute_config,
    split_tiles,
    out_wt,
    placement,
):
    """One chip's ProgramDescriptor. peers[d] = neighbour MeshCoordinate (or None), links[d] = link indices."""
    E_ = len(plan.schedules[p][0])
    P = plan.P
    arr_e_addr, arr_w_addr, ready_addr = sems
    a_dt, w_dt = a.dtype, w.dtype
    tA = int(a.buffer_aligned_page_size())
    tW = int(w.buffer_aligned_page_size())
    mm = [matmul_cores(plan, h) for h in range(2)]
    mm_flat = [c for h in range(2) for c, *_ in mm[h]]
    mm_crs = _crs(mm_flat)
    ports = placement[(coord[0], coord[1])]
    port_crs = _crs(list(ports.values())) if ports else None
    every_crs = _crs(mm_flat + list(ports.values()))
    virt = lambda c: mesh_device.worker_core_from_logical_core(c)

    # ---- CBs ----
    act_tiles = plan.Kt * plan.bm if plan.a_res else plan.stream_depth * plan.bm * plan.kb
    wgt_tiles = plan.Kt * plan.bn if plan.w_res else plan.w_depth * plan.kb * plan.bn

    def cb(idx, tiles, page, dt, crs):
        return ttnn.CBDescriptor(
            total_size=tiles * page,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
        )

    cbs = [
        cb(CB_FINISHED, plan.handoff * P, TILE_BF16, ttnn.bfloat16, every_crs),
        cb(CB_ACT, act_tiles, tA, a_dt, mm_crs),
        cb(CB_WGT, wgt_tiles, tW, w_dt, mm_crs),
        cb(CB_PARTIAL, plan.grp * P, TILE_FP32, ttnn.float32, mm_crs),  # one fp32 slot per grouped entry
        cb(CB_ARR_E, P, TILE_BF16, ttnn.bfloat16, mm_crs),
        cb(CB_ARR_W, P, TILE_BF16, ttnn.bfloat16, mm_crs),
    ]
    if ports:
        cbs.append(cb(CB_PORT, plan.port_depth * P, TILE_BF16, ttnn.bfloat16, port_crs))

    sem_descs = [
        ttnn.SemaphoreDescriptor(
            id=SEM_CONSUMED[d], core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0
        )
        for d in (E, W)
    ] + [ttnn.SemaphoreDescriptor(id=SEM_FILL, core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0)]
    if ports:
        sem_descs += [
            ttnn.SemaphoreDescriptor(
                id=SEM_HANDOFF[h], core_type=ttnn.CoreType.WORKER, core_ranges=port_crs, initial_value=0
            )
            for h in range(2)
        ]
    program = ttnn.ProgramDescriptor()
    program.cbs = cbs
    program.semaphores = sem_descs

    # ---- matmul kernels ----
    rot = rotations(plan)
    table = _entry_words(plan, p, 0, rot) + _entry_words(plan, p, 1, rot)
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    s_ct = list(ttnn.TensorAccessorArgs(scratch).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args())
    o2_ct = list(ttnn.TensorAccessorArgs(outs[-1]).get_compile_time_args())
    nch = plan.gm * plan.gn
    # The streamed operand(s) belong to the reader (NCRISC, NoC0 reads, read-ahead); the resident one to the writer.
    # Carve-out (Perf 1, measured +25% on kimi_k3_dense_ffn_down_packed4): with neither operand resident, A stays a
    # streamed operand on the writer, so the two streams run on two RISCs.
    a_streamed = int(not plan.a_res and plan.w_res)  # A on the reader
    w_streamed = int(not plan.w_res)  # W on the reader
    # Senders per multicast line of the reader's streamed operand(s) (Perf 1, bucket compute: each window split over two
    # senders of its line). One sender where a line has one core or a window has no second part (nothing to split);
    # the writer's channels keep one sender (splitting the resident first pass measured +1.4..+4.6%).
    a_S = 2 if a_streamed and plan.gn >= 2 and (plan.bm >= 2 or plan.kb >= 2) else 1
    w_S = 2 if w_streamed and plan.gm >= 2 and plan.kb >= 2 else 1
    # Resident first pass (compute bucket Perf 1, round 2, perf_experiments/resident_fill; NoC0 delivers a read's data
    # along X then Y, so senders stacked in one grid column share that column's links; NoC1 along Y then X):
    # * scatter -1, A resident: both halves use the same A rows in every piece, so with M on y and the halves side by
    #   side one A line spans both halves (2 gn cores, one sender, the writer on NoC1): A crosses DRAM once per chip
    #   instead of once per half (kimi_k3_dense_ffn_down_ring -9.6%, kimi_k3_kda_o_proj_ring -5.0%, deepseek_v3_o_proj
    #   -2.4%, glm53_o_proj -0.5%). Reading A on the reader instead (NoC0, with or without two senders, read-ahead,
    #   staggered senders) was 1.5..11% slower on all four: NoC0 then carries both operands.
    # * scatter -2, W resident (wgt_fill): the writer keeps the W multicast (NoC1); its senders' first-entry reads are
    #   split by K-rows over both RISCs and NoCs: the reader reads K-rows [0, kb/2) of each window (NoC0, one window
    #   ahead) and hands them over on the L1 counter SEM_FILL, the writer reads K-rows [kb/2, kb) (NoC1, one window
    #   ahead) and multicasts the window. The senders sit at their line's last index: the NoC1 multicast's start corner
    #   (NoC1 runs toward -x / -y), so the multicast runs straight along the line; from any other index it first goes
    #   around the row ring, where the two halves' multicasts and the NoC1 reads share every link (bucket compute,
    #   round 4, perf_experiments/fill_split_noc, whole op vs the staggered reader-only path: mimo_v26_flash_o_proj
    #   -6.7% / slowest -7.1%, mimo_v26_flash_mlp_down -4.1% / -7.5%; the first pass alone 36.0 -> 27.9 us on
    #   mimo_v26_flash_o_proj. Measured slower: the split with staggered senders (NoC1 rows: multicast + reads),
    #   last-index senders with all reads on NoC0 (two columns' NoC0 links), uneven K-row splits, two windows in flight
    #   per RISC (DRAM-bound at ~420-450 GB/s per window)). Earlier (round 2): reader-only reads with staggered senders
    #   beat the writer's own NoC1 reads (mimo_v26_flash_mlp_down -7.6%).
    a_merged = (
        plan.a_res
        and plan.scatter_dim == -1
        and plan.m_on_y
        and plan.hw == plan.gn
        and len({(v[0], v[2]) for v in plan.pieces.values()}) == 1
    )
    a_line = 2 * plan.gn if a_merged else plan.gn
    wgt_fill = int(plan.w_res)
    w_order = ttnn.McastCoreOrder.ColumnMajor if plan.m_on_y else ttnn.McastCoreOrder.RowMajor
    fill_send = (
        set()
    )  # the W channel's senders (the Mcast helper's grouping: cores in w_order, lines of gm, last index)
    if wgt_fill:
        cores_ = sorted(mm_flat, key=(lambda c: (c.x, c.y)) if plan.m_on_y else (lambda c: (c.y, c.x)))
        for g in range(len(cores_) // plan.gm):
            c = cores_[g * plan.gm + plan.gm - 1]
            fill_send.add((c.x, c.y))
    reader_ct = (
        [
            CB_ACT,
            CB_WGT,
            CB_ARR_E,
            CB_ARR_W,
            plan.Kt,
            plan.Nt,
            plan.kb,
            plan.nkb,
            plan.bm,
            plan.bn,
            P,
            E_,
            a_streamed,
            w_streamed,
            tA,
            tW,
            nch,
            plan.stream_depth,
            plan.w_depth,
            a_S,
            w_S,
            wgt_fill,
            SEM_FILL,
            plan.grp,
        ]
        + a_ct
        + w_ct
        + s_ct
    )
    reader_common = [a.buffer_address(), w.buffer_address(), scratch.buffer_address(), arr_e_addr, arr_w_addr] + table
    writer_ct = (
        [
            CB_ACT,
            CB_WGT,
            CB_FINISHED,
            plan.Kt,
            plan.Nt,
            plan.kb,
            plan.nkb,
            plan.bm,
            plan.bn,
            P,
            E_,
            int(not a_streamed),
            int(not w_streamed),
            tA,
            tW,
            plan.handoff,
            out_wt,
            split_tiles,
            int(plan.a_res),
            int(plan.w_res),
            wgt_fill,
            SEM_FILL,
            plan.grp,
        ]
        + a_ct
        + w_ct
        + o_ct
        + o2_ct
    )
    blk_r0, blk_c0 = block_origin(plan, p)
    writer_common = [
        a.buffer_address(),
        w.buffer_address(),
        outs[0].buffer_address(),
        outs[-1].buffer_address(),
        blk_r0,
        blk_c0,
    ] + table
    compute_ct = [
        CB_ACT,
        CB_WGT,
        CB_PARTIAL,
        CB_FINISHED,
        CB_ARR_E,
        CB_ARR_W,
        plan.bm,
        plan.bn,
        plan.sb_h,
        plan.sb_w,
        plan.kb,
        plan.nkb,
        P,
        E_,
        plan.grp,
        1 if plan.a_res else (2 if plan.w_res else 0),
        w_streamed,  # the reader packs a short band's streamed W window at its valid width (in1 stride)
    ]
    r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for h in range(2):
        for core, i, j, ci in mm[h]:
            l = link_of(plan, ci)
            pe = virt(ports[(E, l)]) if (E, l) in ports else ttnn.CoreCoord(0, 0)
            pw = virt(ports[(W, l)]) if (W, l) in ports else ttnn.CoreCoord(0, 0)
            r_rt[core.x][core.y] = [h, i, j, ci, int((core.x, core.y) in fill_send), plan.gm, plan.gn]
            w_rt[core.x][core.y] = [h, i, j, ci, pe.x | (pe.y << 16), pw.x | (pw.y << 16), plan.gm, plan.gn]
            c_rt[core.x][core.y] = [h, i, j, plan.gm, plan.gn]
    reader = ttnn.KernelDescriptor(
        kernel_source=READER,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        defines=zone_defines(),
        core_ranges=mm_crs,
        compile_time_args=reader_ct,
        runtime_args=r_rt,
        common_runtime_args=reader_common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=WRITER,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        defines=zone_defines(),
        core_ranges=mm_crs,
        compile_time_args=writer_ct,
        runtime_args=w_rt,
        common_runtime_args=writer_common,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=COMPUTE,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        defines=zone_defines(),
        core_ranges=mm_crs,
        compile_time_args=compute_ct,
        runtime_args=c_rt,
        common_runtime_args=[table[3 * E_ * h + 3 * e + x] for h in range(2) for e in range(E_) for x in (1, 2)],
        config=compute_config,
    )

    # ---- multicast channels: A along the N-band line, W along the M-band line ----
    rect = _rect_crs(plan)
    a_order = ttnn.McastCoreOrder.RowMajor if plan.m_on_y else ttnn.McastCoreOrder.ColumnMajor
    # each channel on the kernel that owns its operand (and that kernel's NoC), absent on the other
    a_kernel, a_noc = (reader, ttnn.NOC.NOC_0) if a_streamed else (writer, ttnn.NOC.NOC_1)
    w_kernel, w_noc = (reader, ttnn.NOC.NOC_0) if w_streamed else (writer, ttnn.NOC.NOC_1)
    # one channel per window part: part s's fixed sender at line index s * L // S (S = 1: the line's first core); the
    # reader always names act1 / wgt1, absent when its operand has one sender
    sem = FIRST_MCAST_SEM
    for name, S, L, order, noc, own, other, place in (
        (
            "act",
            a_S,
            a_line,
            a_order,
            a_noc,
            a_kernel,
            writer if a_streamed else reader,
            ttnn.McastSenderPlacement.Uniform,
        ),
        (
            "wgt",
            w_S,
            plan.gm,
            w_order,
            w_noc,
            w_kernel,
            writer if w_streamed else reader,
            ttnn.McastSenderPlacement.Uniform,
        ),
    ):
        for s in range(2):
            prefix = name if s == 0 else name + "1"
            if s < S:
                mc = ttnn.Mcast(
                    mesh_device,
                    ttnn.McastConfig(noc=noc, handshake=True),
                    rect,
                    L,
                    # the resident W's sender at the line's last index (wgt_fill above); otherwise part s's at s L / S
                    ttnn.McastFixedSenderConfig(
                        sender_index=L - 1 if (name == "wgt" and wgt_fill) else s * L // S, placement=place
                    ),
                    order,
                )
                mc.attach(program, prefix, [own], sem)
                sem = mc.next_semaphore_id()
                ttnn.attach_absent_mcast(other, prefix)
            else:  # only the reader names a second part's channel
                ttnn.attach_absent_mcast(reader, prefix)
    kernels = [reader, compute, writer]

    # ---- ports ----
    if ports:
        pr_rt, ps_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        sched = plan.schedules[p]
        for (d, l), core in sorted(ports.items()):
            items = []
            for e in range(E_):
                for h in range(2):
                    o, k, role, sd, mask = sched[h][e]
                    if role != ROLE_FINAL and sd == d:
                        items.append(h | (e << 1) | (piece_gid(plan, o, h, k) << 12))
            cores = [[], []]
            for h in range(2):
                for c, i, j, ci in mm[h]:
                    if link_of(plan, ci) == l:
                        v = virt(c)
                        cores[h].append(v.x | (v.y << 8) | (ci << 16))
            peer = peers[d]
            back = W if d == E else E
            # this port tells the peer's opposite port (which sends into this chip) that this chip has started
            send_ready = 0
            if peer is not None:
                q = plan_peer_position(p, d, plan)
                psched = plan.schedules[q]
                send_ready = int(
                    any(psched[h][e][2] != ROLE_FINAL and psched[h][e][3] == back for h in range(2) for e in range(E_))
                )
            ready_core = virt(placement[(peer[0], peer[1])][(back, l)]) if peer is not None else ttnn.CoreCoord(0, 0)
            args = [d, len(items), len(cores[0]), len(cores[1])] + items + cores[0] + cores[1]
            pr_rt[core.x][core.y] = list(args)
            fab = []
            if peer is not None and (items or send_ready):
                src = mesh_device.get_fabric_node_id(coord)
                dst = mesh_device.get_fabric_node_id(peer)
                fab = list(ttnn.setup_fabric_connection(mesh_device, src, dst, links[d][l], program, core))
                dnode = dst
                head = [1, send_ready, ready_core.x | (ready_core.y << 16), int(dnode.mesh_id), int(dnode.chip_id)]
            else:
                head = [0, 0, 0, 0, 0]
            ps_rt[core.x][core.y] = head + args + fab
        port_ct = [CB_PORT, CB_FINISHED, P, plan.handoff, plan.pkt_tiles, nch, TILE_BF16, plan.port_depth] + s_ct
        port_common = [scratch.buffer_address(), arr_e_addr, arr_w_addr, ready_addr]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=PORT_READER,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                defines=zone_defines(),
                core_ranges=port_crs,
                compile_time_args=port_ct,
                runtime_args=pr_rt,
                common_runtime_args=port_common,
                config=ttnn.ReaderConfigDescriptor(),  # NCRISC, NoC0
            )
        )
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=PORT_SENDER,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                defines=zone_defines(),
                core_ranges=port_crs,
                compile_time_args=port_ct,
                runtime_args=ps_rt,
                common_runtime_args=port_common,
                config=ttnn.WriterConfigDescriptor(),  # BRISC, NoC1 (sends on NoC1)
            )
        )
    program.kernels = kernels
    return program


def plan_peer_position(p, d, plan):
    q = p + 1 if d == E else p - 1
    return q % plan.G if plan.ring else q
