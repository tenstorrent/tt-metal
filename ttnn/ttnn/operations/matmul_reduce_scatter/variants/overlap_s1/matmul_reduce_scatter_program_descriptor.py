# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program descriptor of matmul_reduce_scatter: the host plan and one ProgramDescriptor per chip.

Design: op_design.md. In short, per chip:
  * matmul cores (two halves of the matmul rectangle) compute pieces of the partial product in transport order with a
    2D multicast matmul (A along the N-band line, W along the M-band line), fp32 packer-L1 accumulation, then add
    the arriving partial(s) of the same piece and pack bf16;
  * port cores (one per direction and link, on the transport strip: place_ports) pull finished pieces from the matmul
    cores' L1 and send them over the fabric into the next chip's DRAM landing pages, with a fused increment of the
    consuming core's arrival counter on each chunk's last packet;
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
CB_PARTIAL2 = 8  # entry 1's fp32 slot when the first two entries interleave (entry0_a_interleave)
# Program semaphores. Matmul cores: per-direction "consumed" acks from the ports; the last entry's output share
# between writer and reader (the next tile to claim, the reader's share written). Port cores: per-half handoff counts.
SEM_CONSUMED = (0, 1)
SEM_HANDOFF = (0, 1)
SEM_OUT_CLAIM, SEM_OUT_DONE = 2, 3
FIRST_MCAST_SEM = 4
# Directions of travel: E = toward group position p + 1, W = toward p - 1.
E, W = 0, 1
ROLE_START, ROLE_RELAY, ROLE_FINAL = 0, 1, 2
TILE_BF16 = 2048
TILE_FP32 = 4096
MAX_MATMUL_CORES = 110  # Blackhole di/dt limit
MAX_COMMON_ARGS = 300

# Knobs (defaults; MRS_<NAME> environment variables override for perf experiments).
KNOBS = {
    "handoff_depth": 2,  # cb_finished slots per matmul core
    "port_depth": 8,  # core chunks buffered on a port (capped at ~600 KB)
    "stream_depth": 3,  # K-block windows of a streamed operand (read-ahead needs 3)
    "feed_depth": 4,  # windows of the reader's streamed operand when they fit next to the plan (else stream_depth)
    "kb_max": 16,  # K tiles per block, upper bound
    "l1_budget": 1_400_000,  # bytes of CBs per core (minus L1 outputs); the allocator hands out 1,461,120
    "chunks": 0,  # pieces per half block; 0 = planner's rule (make_plan)
    "pkt_tiles": 0,  # bf16 tiles per fabric packet; 0 = max payload // 2048
    "inc_pkts": 4,  # pack7: a fused, flushed counter increment every inc_pkts packets of an item (and on its last)
    "head": 2,  # entry0_a_interleave: entries whose matmuls interleave at the start (1 = off)
    "head_rho": 16,  # entry-1 K-blocks per entry-0 K-block in the head, in 1/16 (16: strict alternation; -1: the
    # A-rate model's gap ratio. Measured: kimi_k3_dense_ffn_down_ring -5.5% at 16 and 11 vs -4.2% at the model's 0.42;
    # glm53 packed4 flat from 8 to 16)
    "head_alias": 1,  # entry 1's slot may share the arrival CBs' memory (Ring); 0 = its own CB only
    "head_force": 0,  # 1 = interleave wherever expressible, past the perf rule (head_worth): correctness checks
}


# Ablation switches (perf measurement only; the output is wrong under any of them): MRS_ABL=<comma list> stubs a
# stage's payload and keeps its synchronization. nomm: the matmul LLK call (kernel_lib SKIP_COMPUTE); nosend: the
# fabric payload (each chunk still sends its arrival increment); nostream: the streamed operand's DRAM reads;
# nomcast: the streamed operand's multicast payload (the handshake stays); noact: the writer's A operand (resident or
# streamed): its DRAM reads and multicast payload.
_ABLATIONS = {
    "nomm": ("SKIP_COMPUTE", "1"),
    "nosend": ("MRS_ABL_NOSEND", "1"),
    "nostream": ("MRS_ABL_NOSTREAM", "1"),
    "nomcast": ("MRS_ABL_NOMCAST", "1"),
    "noact": ("MRS_ABL_NOACT", "1"),  # the writer's A (resident or streamed): DRAM reads and multicast payload
}


def zone_defines():
    """The per-stage device zones (kernels' MaybeDeviceZoneScope) are compiled in with MRS_ZONES=1 only; MRS_ABL adds
    the ablation switches."""
    d = [("MRS_PERF_ZONES", "1")] if os.environ.get("MRS_ZONES") == "1" else []
    if d and os.environ.get("MRS_LEAN_ZONES") == "1":  # output_tail: no per-window feed zones (profiler overflow)
        d.append(("MRS_LEAN_ZONES", "1"))
    for name in filter(None, os.environ.get("MRS_ABL", "").split(",")):
        d.append(_ABLATIONS[name])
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
    feed_depth: int  # windows of the reader's streamed operand (w_feed_stream)
    pkt_tiles: int
    footprint: int
    schedules: dict = field(default_factory=dict)  # p -> [entries of half 0, entries of half 1]
    head: int = 1  # entry0_a_interleave: 2 = entries 0 and 1 interleave their K-blocks (plan_head)
    head_alias: bool = False  # entry 1's slot shares the arrival CBs' memory


def plan_head(plan, budget):
    """(head, alias, extra L1 bytes) of entry0_a_interleave. With resident A (scatter -1: every piece holds every A row)
    entries 0 and 1 of a half use the same A panel, so compute runs their K-blocks interleaved and the entry-0 A load
    runs under two entries of matmul. Entry 1 needs a second fp32 slot of P tiles: on a Ring whose first two entries
    take no arrival (C >= 2) it shares memory with the arrival CBs (a Ring core receives in one direction only, so its
    two arrival CBs share one region of P fp32 tiles = 2 P bf16 pages too, and the reader reads the first arrival only
    after compute popped the slot): no extra L1. Otherwise its own CB if L1 has room, else no interleave."""
    E_ = len(plan.schedules[0][0])
    if knob("head") < 2 or not plan.a_res or E_ < 2 or 2 * plan.nkb > 256:
        return 1, False, 0
    sched = plan.schedules
    head_free = all(sched[p][h][e][4] == 0 for p in sched for h in range(2) for e in range(2))
    if knob("head_alias") and plan.ring and head_free:
        return 2, True, 0
    extra = plan.P * TILE_FP32
    if plan.footprint + extra <= budget:
        return 2, False, extra
    return 1, False, 0


# entry0_a_interleave head-order model: the entry-0 A load lands A windows at ~A_RATE over the chip (its lines in
# parallel; a_load_startup / a_load_halfline benches: 150-210 GB/s with the W feed running) and a K-block of matmul
# takes NS_PER_TILE_PHASE ns per tile-MM per fidelity phase (row MOP, ~95% of FPU peak: 23.5 ns at HiFi2).
A_RATE = 205.0  # bytes per ns
NS_PER_TILE_PHASE = 11.75
_PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}


def head_gap(plan, tA, fidelity, row_line):
    """The entry-0 A load's gap ratio by the model above: A window period / K-block matmul time - 1 (> 0: the load is
    slower than the matmul and leaves gaps for entry 1's blocks)."""
    lines = plan.gm if row_line else 2 * plan.gm
    alpha = lines * plan.bm * plan.kb * tA / A_RATE
    m = plan.bm * plan.bn * plan.kb * NS_PER_TILE_PHASE * _PHASES.get(str(fidelity).rsplit(".", 1)[-1], 2)
    return alpha / m - 1.0


def head_order(plan, tA, fidelity, row_line):
    """The head's K-block order (2 nkb steps, 0 = entry 0's next block, 1 = entry 1's): entry 0 takes each A window in
    turn and after its block b entry 1 has done round((b + 1) rho) blocks (never past window b), the rest after entry
    0's last. rho = knob head_rho / 16 (default 1: strict alternation), or with head_rho -1 the model's gap ratio
    clamped to [0, 1]."""
    nkb = plan.nkb
    r16 = knob("head_rho")
    if r16 >= 0:
        rho = min(16, r16) / 16.0
    else:
        rho = min(1.0, max(0.0, head_gap(plan, tA, fidelity, row_line)))
    order, d1 = [], 0
    for b in range(nkb):
        order.append(0)
        if b == nkb - 1:
            break
        tgt = min(b + 1, int((b + 1) * rho + 0.5))
        while d1 < tgt:
            order.append(1)
            d1 += 1
    order += [1] * (nkb - d1)
    words = [0] * 8
    for s_, bit in enumerate(order):
        words[s_ >> 5] |= bit << (s_ & 31)
    return order, words, rho


# Transport per item (one piece of one half over one port) at the pack7 per-connection rates measured on LoudBox:
# ~25 GB/s from the column strip, ~30 GB/s from the row strip (ports under their Ethernet cores).
LINK_RATE = {"col": 25.0, "row": 30.0}  # bytes per ns


def head_worth(plan, tA, fidelity, row_line):
    """(interleave?, gap ratio, matmul ns per entry, transport ns per item) of entry0_a_interleave's perf rule. The
    interleave only pays where (1) the entry-0 A load is slower than the matmul (head_gap > 0; else there is no gap to
    fill: kimi_k31_o_proj, gap 0, interleaved +0.7% / +0.6%), (2) the first two entries are chain starts on every chip
    (Ring, C >= 2: with a relay among them the interleave delays entry 0's send and the transport chain behind it;
    glm53_dense_ffn_down, C = 1, +15.1% / +15.2%), and (3) an entry's matmul takes at least an item's transport, so the
    chain after the head is the matmul's (kimi_k27_dflash_fc: 7.9 us of matmul against ~11.5 us per item, +3.4% /
    +2.5%). Where all three hold: glm53 packed4 -3.5% / -3.3%, kimi_k3_dense_ffn_down_ring -5.5% / -5.6% (fastest /
    slowest chip, ccl_perf, same-session base)."""
    rho = head_gap(plan, tA, fidelity, row_line)
    phases = _PHASES.get(str(fidelity).rsplit(".", 1)[-1], 2)
    t_mm = plan.nkb * plan.bm * plan.bn * plan.kb * NS_PER_TILE_PHASE * phases
    item = max(
        link_tiles(plan, *piece_rect(plan, 0, h, k)[2:], l)
        for h in range(2)
        for k in range(plan.C)
        for l in range(plan.L)
    )
    t_tr = item * TILE_BF16 / LINK_RATE.get(plan.strip, 25.0)
    sched = plan.schedules
    starts = all(sched[p][h][e][2] == ROLE_START for p in sched for h in range(2) for e in range(2))
    return plan.head == 2 and starts and rho > 0 and t_mm >= t_tr, rho, t_mm, t_tr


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
    best = (1, 1)
    for h in range(1, bm + 1):
        if bm % h:
            continue
        for w in range(1, bn + 1):
            if bn % w or h * w > limit:
                continue
            if (h * w, min(h, w), w) > (best[0] * best[1], min(best), best[1]):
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


def make_plan(*, Mt, Kt, Nt, G, ring, L, scatter_dim, gx, gy, tA, tW, l1_reserved, max_payload):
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


def _make_plan(*, C0, strip, Mt, Kt, Nt, G, ring, L, scatter_dim, gx, gy, tA, tW, l1_reserved, max_payload):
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
                    cost = bm * bn * (1.0 + 1.0 / (sh * sw))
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
        choice = None
        for kb in _divisors_desc(Kt, kb_max):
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
        if choice is None:
            last_err = f"P={P} tiles per core does not fit {budget} B of L1"
            continue
        if G * C * 6 + 16 > MAX_COMMON_ARGS:
            last_err = f"{G * C} entries per half exceed the argument table"
            break
        _, kb, a_res, w_res, fp = choice
        # w_feed_stream: the reader's streamed operand (W unless resident, else A) gets feed_depth windows when they fit
        # next to the chosen block (kb and residency are chosen with stream_depth, so the plan never changes): its lead
        # cap then lets the multicast run one window further ahead of compute
        feed_depth = stream_depth
        f_win = kb * bn * tW if not w_res else (bm * kb * tA if not a_res else 0)
        for d in range(max(stream_depth, knob("feed_depth")), stream_depth, -1):
            if f_win and fp + (d - stream_depth) * f_win <= budget:
                feed_depth = d
                fp += (d - stream_depth) * f_win
                break
        sb_h, sb_w = _subblock(bm, bn)
        port_depth_c = max(2, min(port_depth, (600 * 1024) // (P * TILE_BF16)))
        port_depth_c -= port_depth_c % 2
        plan = Plan(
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
            feed_depth=feed_depth,
            pkt_tiles=pkt_tiles,
            footprint=fp,
            schedules=_schedules(G, ring, C),
        )
        plan.head, plan.head_alias, extra = plan_head(plan, budget)
        plan.footprint += extra
        return plan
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


def link_tiles(plan, rows, cols, l):
    """Valid tiles of a rows x cols piece on the matmul cores of link l (one item's tile stream)."""
    n = plan.gm * plan.gn
    t = 0
    for ci in range(n):
        if link_of(plan, ci) == l:
            i, j = divmod(ci, plan.gn)
            t += max(0, min(plan.bm, rows - i * plan.bm)) * max(0, min(plan.bn, cols - j * plan.bn))
    return t


def pack_geometry(plan):
    """(ppr, cbt) of the pack7 transport. An item (one piece of one half on one port) is one tile stream of its cores'
    valid tiles, landing in a region of ppr pages of pkt_tiles tiles (interleaved, one packet per page). The port's
    tile ring holds cbt tiles, a multiple of pkt_tiles (items start packet-aligned, so no packet straddles the ring
    end), at least a gather batch plus four packets (the sender pops every 4 packets: never a gather/send deadlock)."""
    pkt = plan.pkt_tiles
    n = plan.gm * plan.gn
    per_link = max(sum(1 for ci in range(n) if link_of(plan, ci) == l) for l in range(plan.L))
    ppr = -(-(per_link * plan.P) // pkt)
    batch = max(1, plan.port_depth // 2)
    cbt = max(plan.port_depth * plan.P, batch * plan.P + 4 * pkt)
    cbt = -(-cbt // pkt) * pkt
    return ppr, cbt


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


# ---- port placement (Perf 2 / Perf 3 / bucket-overlap Perf 1): a NoC1-sending port at the free strip cell with the
# fewest NoC1 hops to its link's Ethernet core (row strip: grid row 0; column strip: the columns right of the matmul
# region); on the column strip 1-2 ports per chip send on NoC0 from the strip's bottom half (place_ports) ----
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


# Perf 1 (colstrip_port_rate): NoC1 routes -Y then -X, so every NoC1 send path runs along the Ethernet row; on the
# column strip all four paths cross the same Ethernet-row link (~66-68 GB/s: 4 flows at ~16.5 GB/s each, measured). A
# port whose sender runs on NCRISC / NoC0 (+X then +Y; its gather on BRISC / NoC1) takes a path off that row. Each chip
# gets the fewest NoC0 senders such that no directed NoC link carries more than MAX_SEND_FLOWS send paths: none on the
# row strip (each port under its Ethernet core), 1-2 on the column strip (transport bench: 16-17 -> 19 GB/s per
# connection, fastest-chip transport 117 -> 105 us at P = 6).
MAX_SEND_FLOWS = 2


def noc_path(noc, src, dst, ngx, ngy):
    """Directed NoC links of a unicast src -> dst (physical xy): NoC0 +X then +Y, NoC1 -Y then -X, both wrapping."""
    (x, y), (ex, ey) = src, dst
    out = []
    if noc == 0:
        while x != ex:
            nx = (x + 1) % ngx
            out.append((0, x, y, nx, y))
            x = nx
        while y != ey:
            ny = (y + 1) % ngy
            out.append((0, x, y, x, ny))
            y = ny
    else:
        while y != ey:
            ny = (y - 1) % ngy
            out.append((1, x, y, x, ny))
            y = ny
        while x != ex:
            nx = (x - 1) % ngx
            out.append((1, x, y, nx, y))
            x = nx
    return out


def _place_chip(plan, p, ports, eth, phys, ngx, ngy, k):
    """({(d, l): (logical core, sender noc)}, score) with k NoC0 senders. NoC1 senders take the op's rule in (d, l)
    order (the free strip cell with the fewest NoC1 hops to the link's Ethernet core); the k NoC0 senders take the
    ports and cells of the strip's bottom half (column strip) or row (row strip) that minimize (busiest directed send
    link, sum of squared send-link loads, busiest link counting each port's gather at 1/sources per source path,
    send hops)."""
    import itertools
    from collections import Counter

    strip = strip_cells(plan)
    sched = plan.schedules[p]
    srcs = {}
    for d, l in ports:
        halves = {h for h in range(2) for (o, kk, role, sd, m) in sched[h] if role != ROLE_FINAL and sd == d}
        srcs[(d, l)] = [
            phys[(c.x, c.y)] for h in sorted(halves) for c, i, j, ci in matmul_cores(plan, h) if link_of(plan, ci) == l
        ]
    memo = {}

    def paths(dl, cell, noc):
        key = (dl, cell.x, cell.y, noc)
        if key not in memo:
            send = noc_path(noc, phys[(cell.x, cell.y)], eth[dl], ngx, ngy)
            gather = Counter()
            for s in srcs[dl]:  # the gather runs on the other RISC's NoC
                for ln in noc_path(1 - noc, s, phys[(cell.x, cell.y)], ngx, ngy):
                    gather[ln] += 1.0 / len(srcs[dl])
            memo[key] = (send, gather)
        return memo[key]

    def score(placed):
        send, alll, hops = Counter(), Counter(), 0
        for dl, (cell, noc) in placed.items():
            sp, gp = paths(dl, cell, noc)
            hops += len(sp)
            for ln in sp:
                send[ln] += 1.0
                alll[ln] += 1.0
            alll.update(gp)
        return (
            max(send.values(), default=0),
            sum(v * v for v in send.values()),
            round(max(alll.values(), default=0), 2),
            hops,
        )

    def nearest_noc1(dl, taken):
        ex, ey = eth[dl]
        best = None
        for c in strip:
            if (c.x, c.y) in taken:
                continue
            px, py = phys[(c.x, c.y)]
            sc = ((py - ey) % ngy + (px - ex) % ngx, py, px)
            if best is None or sc < best[0]:
                best = (sc, c)
        return best[1]

    bottom = [c for c in strip if plan.strip == "row" or c.y >= plan.gy // 2]
    best = None
    for S in itertools.combinations(ports, k):
        taken, base = set(), {}
        for dl in ports:
            if dl not in S:
                c = nearest_noc1(dl, taken)
                taken.add((c.x, c.y))
                base[dl] = (c, 1)
        cand = [c for c in bottom if (c.x, c.y) not in taken]
        for perm in itertools.permutations(cand, k):
            placed = dict(base)
            placed.update({dl: (c, 0) for dl, c in zip(S, perm)})
            key = score(placed)
            if best is None or key < best[1]:
                best = (placed, key)
    return best


def place_ports(plan, mesh_device, chips):
    """{(r, c): {(d, l): (logical core, sender noc)}} for every chip (chips: coord -> (p, peers, links))."""
    lists, (ngx, ngy) = _eth_maps(mesh_device)
    out = {}
    for (r, c), (p, peers, links) in chips.items():
        dirs = [d for d in (E, W) if peers[d] is not None]
        coord = ttnn.MeshCoordinate(r, c)
        node = mesh_device.get_fabric_node_id(coord)
        uid = int(
            ttnn.cluster.get_chip_unique_id_from_fabric_node_id(mesh_device, int(node.mesh_id), int(node.chip_id))
        )
        eth_list, t2p = lists[uid]
        eth = {}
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
                eth[(d, l)] = tuple(eth_list[ch])
        phys = {}
        for x in range(plan.gx):
            for y in range(plan.gy):
                v = mesh_device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
                phys[(x, y)] = (t2p.get(v.x, v.x), v.y)
        ports = sorted(eth)
        placed = {}
        if ports:
            for k in range(len(ports) + 1):
                placed, key = _place_chip(plan, p, ports, eth, phys, ngx, ngy, k)
                if key[0] <= MAX_SEND_FLOWS:
                    break
        out[(r, c)] = placed
    return out


def halves_share_rows(plan):
    """Both halves hold the same A rows at every entry (scatter -1 with the halves splitting N)."""
    return all(plan.pieces[(0, k)][0::2] == plan.pieces[(1, k)][0::2] for k in range(plan.C))


def act_lines(plan, a_streamed):
    """(line length, [sender config per channel], handshake) of the A multicast. Resident A on the writer (head_entry0
    split streams): every line carries two fixed-sender channels without a readiness handshake (Flag signal; at entry
    0 every window slot is free), each sender reading and multicasting its part of every entry-0 window on its own.
    The senders sit at the line's east end and at the east end of its west half: on NoC1 (west / north) a multicast
    from the east end of its line never wraps the row (senders at in-line 0 and gn / 2 measured 20-46 us multicast
    stalls on glm53 packed4, their paths wrapping the row through the other half's line). When the halves hold the
    same A rows (scatter -1 with the halves splitting N, M bands on grid rows) the line is a grid row across both halves
    (each A band read from DRAM once, not once per half; a_load_startup), otherwise each half has its own line. A
    streamed A keeps the per-half line with one fixed sender and the handshake."""
    if not plan.a_res or a_streamed:
        return plan.gn, [ttnn.McastFixedSenderConfig()], True
    row_line = plan.m_on_y and plan.gn == plan.hw and plan.gn >= 1 and halves_share_rows(plan)
    L = 2 * plan.gn if row_line else plan.gn
    idx = [L // 2 - 1, L - 1] if L >= 2 else [0]
    return L, [ttnn.McastFixedSenderConfig(sender_index=i) for i in idx], False


# ----------------------------------------------------------------------------------------------------------------
# Program per chip
# ----------------------------------------------------------------------------------------------------------------


def _entry_words(plan, p, h):
    """Per entry of chip p, half h: [row_off | col_off << 16, rows | cols << 16, role | send_dir << 2 | arr << 4 |
    gid << 8]."""
    words = []
    for owner, k, role, sd, mask in plan.schedules[p][h]:
        r0, c0, rows, cols = piece_rect(plan, owner, h, k)
        gid = piece_gid(plan, owner, h, k)
        words += [r0 | (c0 << 16), rows | (cols << 16), role | (sd << 2) | (mask << 4) | (gid << 8)]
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
    arr_e_addr, arr_w_addr, ready_addr, done_addr = sems
    ppr, cbt = pack_geometry(plan)
    a_dt, w_dt = a.dtype, w.dtype
    tA = int(a.buffer_aligned_page_size())
    tW = int(w.buffer_aligned_page_size())
    mm = [matmul_cores(plan, h) for h in range(2)]
    mm_flat = [c for h in range(2) for c, *_ in mm[h]]
    mm_crs = _crs(mm_flat)
    port_noc = {k: v[1] for k, v in placement[(coord[0], coord[1])].items()}  # the sender's NoC per port
    ports = {k: v[0] for k, v in placement[(coord[0], coord[1])].items()}
    port_crs = _crs(list(ports.values())) if ports else None
    every_crs = _crs(mm_flat + list(ports.values()))
    virt = lambda c: mesh_device.worker_core_from_logical_core(c)

    # ---- CBs ----
    # The streamed operand(s) belong to the reader (NCRISC, NoC0 reads, read-ahead); the resident one to the writer.
    # Carve-out (Perf 1, measured +25% on kimi_k3_dense_ffn_down_packed4): with neither operand resident, A stays a
    # streamed operand on the writer, so the two streams run on two RISCs.
    a_streamed = int(not plan.a_res and plan.w_res)  # A on the reader
    w_streamed = int(not plan.w_res)  # W on the reader
    a_depth = plan.feed_depth if a_streamed else plan.stream_depth  # the reader's stream gets feed_depth windows
    w_depth = plan.feed_depth
    act_tiles = plan.Kt * plan.bm if plan.a_res else a_depth * plan.bm * plan.kb
    # entry0_a_interleave: the head where it pays (head_worth), else the one-entry path with the original CBs
    row_line = act_lines(plan, a_streamed)[0] == 2 * plan.gn and plan.a_res and not a_streamed
    order, head_words, _ = head_order(plan, tA, compute_config.math_fidelity, row_line)
    use = plan.head == 2 and (knob("head_force") or head_worth(plan, tA, compute_config.math_fidelity, row_line)[0])
    head, head_alias = (2, plan.head_alias) if use else (1, False)
    head_words = head_words if head == 2 else [0] * 8
    # the reader's window of entry 0's last block (its arrival service point)
    last0 = max(i for i, b in enumerate(order) if b == 0) if head == 2 else plan.nkb - 1
    wgt_tiles = plan.Kt * plan.bn if plan.w_res else w_depth * plan.kb * plan.bn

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
        cb(CB_PARTIAL, P, TILE_FP32, ttnn.float32, mm_crs),
    ]
    if head == 2 and head_alias:
        # entry0_a_interleave on a Ring: one region of P fp32 tiles holds entry 1's slot during the head and the
        # arrivals after it (2 P bf16 pages; a Ring core uses one direction's CB only)
        fmt = lambda i, dt, pg: ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=pg)
        cbs.append(
            ttnn.CBDescriptor(
                total_size=P * TILE_FP32,
                core_ranges=mm_crs,
                format_descriptors=[
                    fmt(CB_ARR_E, ttnn.bfloat16, TILE_BF16),
                    fmt(CB_ARR_W, ttnn.bfloat16, TILE_BF16),
                    fmt(CB_PARTIAL2, ttnn.float32, TILE_FP32),
                ],
            )
        )
    else:
        cbs += [
            cb(CB_ARR_E, P, TILE_BF16, ttnn.bfloat16, mm_crs),
            cb(CB_ARR_W, P, TILE_BF16, ttnn.bfloat16, mm_crs),
        ]
        if head == 2:
            cbs.append(cb(CB_PARTIAL2, P, TILE_FP32, ttnn.float32, mm_crs))
    if ports:
        cbs.append(cb(CB_PORT, cbt, TILE_BF16, ttnn.bfloat16, port_crs))

    sem_descs = [
        ttnn.SemaphoreDescriptor(
            id=SEM_CONSUMED[d], core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0
        )
        for d in (E, W)
    ]
    sem_descs += [
        ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0)
        for i in (SEM_OUT_CLAIM, SEM_OUT_DONE)
    ]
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
    table = _entry_words(plan, p, 0) + _entry_words(plan, p, 1)
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    s_ct = list(ttnn.TensorAccessorArgs(scratch).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args())
    o2_ct = list(ttnn.TensorAccessorArgs(outs[-1]).get_compile_time_args())
    nch = plan.gm * plan.gn
    head_ct = [head, int(head_alias), CB_PARTIAL2 if head == 2 else CB_PARTIAL] + head_words + [last0]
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
            a_depth,
            w_depth,
            plan.gn,
            plan.L,
            plan.pkt_tiles,
            ppr,
        ]
        + head_ct
        + a_ct
        + w_ct
        + s_ct
        + o_ct
        + o2_ct
        + [CB_FINISHED, plan.handoff, out_wt, split_tiles, SEM_OUT_CLAIM, SEM_OUT_DONE]
    )
    blk_r0, blk_c0 = block_origin(plan, p)
    reader_common = [
        a.buffer_address(),
        w.buffer_address(),
        scratch.buffer_address(),
        arr_e_addr,
        arr_w_addr,
        done_addr,
    ] + table
    reader_common += [outs[0].buffer_address(), outs[-1].buffer_address(), blk_r0, blk_c0]  # the last entry's share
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
            head,
        ]
        + a_ct
        + w_ct
        + o_ct
        + o2_ct
        + [SEM_OUT_CLAIM, SEM_OUT_DONE]
    )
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
        CB_PARTIAL2 if head == 2 else CB_PARTIAL,
        head,
    ] + head_words
    r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    # pack7, counted on the host: per (piece shape, link) the stream offset of each core's valid tiles and the item's
    # tiles; per reader core one word per entry (offset | item tiles << 16)
    shape_pref = {}

    def stream_pos(rows, cols, l, ci):
        key = (rows, cols, l)
        if key not in shape_pref:
            pref, t = {}, 0
            for c in range(nch):
                if link_of(plan, c) == l:
                    pref[c] = t
                    i_, j_ = divmod(c, plan.gn)
                    t += max(0, min(plan.bm, rows - i_ * plan.bm)) * max(0, min(plan.bn, cols - j_ * plan.bn))
            shape_pref[key] = (pref, t)
        pref, t = shape_pref[key]
        return pref[ci] | (t << 16)

    for h in range(2):
        for core, i, j, ci in mm[h]:
            l = link_of(plan, ci)
            pe = virt(ports[(E, l)]) if (E, l) in ports else ttnn.CoreCoord(0, 0)
            pw = virt(ports[(W, l)]) if (W, l) in ports else ttnn.CoreCoord(0, 0)
            # pack7: the item counters of arrivals in direction d sit on this chip's port facing the sender, (W, l)
            # for E arrivals and (E, l) for W arrivals
            locs = []
            for o, k, role, sd, mask in plan.schedules[p][h]:
                _, _, rows, cols = piece_rect(plan, o, h, k)
                locs.append(stream_pos(rows, cols, l, ci) if mask else 0)
            r_rt[core.x][core.y] = [h, i, j, ci, pw.x | (pw.y << 16), pe.x | (pe.y << 16)] + locs
            w_rt[core.x][core.y] = [h, i, j, ci, pe.x | (pe.y << 16), pw.x | (pw.y << 16)]
            c_rt[core.x][core.y] = [h]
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
        common_runtime_args=[table[3 * E_ * h + 3 * e + 2] for h in range(2) for e in range(E_)],
        config=compute_config,
    )

    # ---- multicast channels: A along the N-band line, W along the M-band line ----
    rect = _rect_crs(plan)
    a_order = ttnn.McastCoreOrder.RowMajor if plan.m_on_y else ttnn.McastCoreOrder.ColumnMajor
    w_order = ttnn.McastCoreOrder.ColumnMajor if plan.m_on_y else ttnn.McastCoreOrder.RowMajor
    # each channel on the kernel that owns its operand (and that kernel's NoC), absent on the other
    a_kernel, a_noc = (reader, ttnn.NOC.NOC_0) if a_streamed else (writer, ttnn.NOC.NOC_1)
    w_kernel, w_noc = (reader, ttnn.NOC.NOC_0) if w_streamed else (writer, ttnn.NOC.NOC_1)
    a_group, a_senders, a_handshake = act_lines(plan, a_streamed)
    mc_acts = [
        ttnn.Mcast(mesh_device, ttnn.McastConfig(noc=a_noc, handshake=a_handshake), rect, a_group, cfg, a_order)
        for cfg in a_senders
    ]
    mc_wgt = ttnn.Mcast(
        mesh_device,
        ttnn.McastConfig(noc=w_noc, handshake=True),
        rect,
        plan.gm,
        ttnn.McastFixedSenderConfig(),
        w_order,
    )
    sem = FIRST_MCAST_SEM
    for name, mc in zip(("act", "act1"), mc_acts):
        mc.attach(program, name, [a_kernel], sem)
        sem = mc.next_semaphore_id()
    if len(mc_acts) < 2 or a_streamed:  # the writer's second A channel (resident A's split streams)
        ttnn.attach_absent_mcast(writer, "act1")
    mc_wgt.attach(program, "wgt", [w_kernel], sem)
    ttnn.attach_absent_mcast(writer if a_streamed else reader, "act")
    ttnn.attach_absent_mcast(writer if w_streamed else reader, "wgt")
    kernels = [reader, compute, writer]

    # ---- ports ----
    if ports:
        pr_rts = {n: ttnn.RuntimeArgs() for n in (0, 1)}  # per sender NoC: one kernel pair per group of ports
        ps_rts = {n: ttnn.RuntimeArgs() for n in (0, 1)}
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
            ready_core = virt(placement[(peer[0], peer[1])][(back, l)][0]) if peer is not None else ttnn.CoreCoord(0, 0)
            rcs = []
            for e in range(E_):
                for h in range(2):
                    o, k, role, sd, mask = sched[h][e]
                    if role != ROLE_FINAL and sd == d:
                        _, _, rows, cols = piece_rect(plan, o, h, k)
                        rcs.append(rows | (cols << 16))
            # pack7 host duty: this port (d, l) hosts the item counters of the flow arriving in direction back over
            # link l (sent by the peer[back] chip's port (back, l)): items per half and consumers to wait for
            n_arr = [
                sum(
                    link_tiles(plan, *piece_rect(plan, sched[h][e][0], h, sched[h][e][1])[2:], l)
                    for e in range(E_)
                    if sched[h][e][4] >> back & 1
                )
                for h in range(2)
            ]  # tiles arriving per half (the counters count landed tiles)
            n_done = sum(len(cores[h]) for h in range(2) if n_arr[h])
            args = (
                [d, l, len(items), len(cores[0]), len(cores[1])]
                + items
                + rcs
                + cores[0]
                + cores[1]
                + [n_arr[0], n_arr[1], n_done]
            )
            pr_rts[port_noc[(d, l)]][core.x][core.y] = list(args)
            fab = []
            if peer is not None and (items or send_ready):
                src = mesh_device.get_fabric_node_id(coord)
                dst = mesh_device.get_fabric_node_id(peer)
                fab = list(ttnn.setup_fabric_connection(mesh_device, src, dst, links[d][l], program, core))
                dnode = dst
                head = [1, send_ready, ready_core.x | (ready_core.y << 16), int(dnode.mesh_id), int(dnode.chip_id)]
            else:
                head = [0, 0, 0, 0, 0]
            ps_rts[port_noc[(d, l)]][core.x][core.y] = head + args + fab
        port_ct = [
            CB_PORT,
            CB_FINISHED,
            P,
            plan.handoff,
            plan.pkt_tiles,
            nch,
            TILE_BF16,
            plan.port_depth,
            plan.gn,
            plan.bm,
            plan.bn,
            cbt,
            plan.L,
            ppr,
            knob("inc_pkts"),
        ] + s_ct
        port_common = [scratch.buffer_address(), arr_e_addr, arr_w_addr, ready_addr, done_addr]
        # A NoC1 port: gather on NCRISC / NoC0, sender on BRISC / NoC1. A NoC0 port (place_ports): the two swap RISCs, so
        # each RISC keeps one NoC (same sources and arguments).
        for snoc in (1, 0):
            group = [core for dl, core in sorted(ports.items()) if port_noc[dl] == snoc]
            if not group:
                continue
            crs = _crs(group)
            rd_cfg, sd_cfg = (
                (ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor())
                if snoc == 1
                else (ttnn.WriterConfigDescriptor(), ttnn.ReaderConfigDescriptor())
            )
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=PORT_READER,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    defines=zone_defines(),
                    core_ranges=crs,
                    compile_time_args=port_ct,
                    runtime_args=pr_rts[snoc],
                    common_runtime_args=port_common,
                    config=rd_cfg,
                )
            )
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=PORT_SENDER,
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    defines=zone_defines(),
                    core_ranges=crs,
                    compile_time_args=port_ct,
                    runtime_args=ps_rts[snoc],
                    common_runtime_args=port_common,
                    config=sd_cfg,
                )
            )
    program.kernels = kernels
    return program


def plan_peer_position(p, d, plan):
    q = p + 1 if d == E else p - 1
    return q % plan.G if plan.ring else q
