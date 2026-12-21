# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program descriptor of matmul_reduce_scatter: the host plan and one ProgramDescriptor per chip.

Design: op_design.md. In short, per chip:
  * matmul cores (two halves of the matmul rectangle) compute pieces of the partial product in transport order with a
    2D multicast matmul (A along the N-band line, W along the M-band line), fp32 packer-L1 accumulation, then add
    the arriving partial(s) of the same piece and pack bf16;
  * port cores (one per direction and link, on the transport strip) pull each matmul core's finished piece as soon as
    that core hands it off and send the item, packed into full packets, into the receiving port's L1 ring on the next
    chip; the receiving port tells each consuming core when its chunk landed, and the core reads it from there;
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
CB_FINISHED, CB_ACT, CB_WGT, CB_PARTIAL, CB_ARR_E, CB_ARR_W, CB_PORT, CB_RX = range(8)
CB_IDENT = 8  # dest_finish: one bf16 identity tile on the matmul cores (fin_mode 1)


def fin_mode(plan, compute_config):
    """Perf (dest_finish): 1 = the compute keeps the whole K of an entry in fp32 DEST and adds the arrival(s) there with
    the matmul itself (DEST += I x arrival, I a bf16 identity tile in CB_IDENT), one bf16 pack per entry; 0 = packer L1
    accumulation into the fp32 slot (CB_PARTIAL) plus a separate finish. 1 needs the whole block in one DEST subblock
    (half-sync fp32 DEST: at most 4 tiles; a larger block would hold several subblocks across K) and a fidelity of
    HiFi2 or more (I x arrival is exact only when srcA's second fidelity phase runs). Measured: -0.2..-1.5 us on the
    four single-subblock latency cases; the multi-subblock alternative (subblock-outer, K-inner) +4.7 us on
    glm53_qkv_a_rows (entry 0 waits for every K window before its last subblock; the arrival is needed one subblock
    early)."""
    if compute_config.math_fidelity == ttnn.MathFidelity.LoFi:
        return 0
    return int(plan.sb_h == plan.bm and plan.sb_w == plan.bn)


# Program semaphores. Matmul cores: per-direction "consumed" acks from the ports. After the multicast channels' ids:
# the receive ring's address (published by the receiving port to its consumers), and on the port cores the credits
# received from the downstream port and the ring slots freed by this core's reader (its sender returns the credits).
SEM_CONSUMED = (0, 1)
FIRST_MCAST_SEM = 2
FLAG_WORDS = 128  # per port core: one hand-off flag word per (half, core of the link group)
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
    "kb_max": 16,  # K tiles per block, upper bound
    "l1_budget": 1_400_000,  # bytes of CBs per core (minus L1 outputs); the allocator hands out 1,461,120
    "chunks": 0,  # pieces per half block; 0 = planner's rule (make_plan)
    "pkt_tiles": 0,  # bf16 tiles per fabric packet; 0 = max payload // 2048
    "pull_win": 4,  # port reads in flight in the sliding-window pull (0 = the batch pull everywhere)
}


RSF_NC_READ = 2  # resident gather: line positions < RSF_NC_READ read their chunks on the reader (NCRISC / NoC0)
RSF_INFLIGHT = 2  # resident gather: windows of a core's chunk reads in flight


def resident_gather(plan, tA, tW):
    """Perf 1 (latency bucket, resident_split_feed experiment): the resident operand's first pass split over its
    multicast line. Every core of the line reads its chunk of each window (line positions < RSF_NC_READ on the reader,
    NCRISC / NoC0, the others on the writer, NoC1), every core but the line's last writes its chunk to the last core
    (with a flag per position), and the last core multicasts the whole window from the line's high end on NoC1 (no
    torus wrap). Taken when the resident operand's window is larger than the streamed operand's. Carve-out, measured:
    with a smaller resident window (A resident beside a larger streamed W, e.g. deepseek_v3_q_a_proj +5.8..+10.3%,
    deepseek_v3_o_proj +4.3%) the gather's reader-side work slows the streamed operand on the same RISC, so those
    plans keep the helper's first pass (the line's first core reads and multicasts)."""
    if not (plan.w_res or plan.a_res):
        return False
    res_win = plan.kb * (plan.bn * tW if plan.w_res else plan.bm * tA)
    str_win = plan.kb * (plan.bm * tA if plan.w_res else plan.bn * tW)
    return res_win > str_win


def zone_defines():
    """The per-stage device zones (kernels' MaybeDeviceZoneScope) are compiled in with MRS_ZONES=1 only."""
    d = [("MRS_PERF_ZONES", "1")] if os.environ.get("MRS_ZONES") == "1" else []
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
    pkt_tiles: int
    footprint: int
    schedules: dict = field(default_factory=dict)  # p -> [entries of half 0, entries of half 1]
    nmaxl: int = 0  # cores in the largest link group of a half (hand-off flags per half on a port)
    rx_mode: str = "ring"  # "ring" / "credit": arrivals land in the receiving port's L1 ring; "dram": DRAM landing
    rx_K: int = 1  # chunks per slot of a port's receive ring
    rx_R: int = 1  # slots of the receive ring (credits only when a port receives more slots than R)
    budget: int = 0  # bytes of CBs per matmul core (l1_budget - L1 outputs)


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


def link_groups(gm, gn, L):
    """Cores of a half per link (a core of index ci in its half uses link ci * L // (gm * gn))."""
    n = gm * gn
    return [sum(1 for ci in range(n) if ci * L // n == l) for l in range(L)]


def send_items(schedules, q, d):
    """[(half, entry)] chip q's port (d, l) sends, in order (every link carries the same items)."""
    sched = schedules[q]
    return [
        (h, e) for e in range(len(sched[0])) for h in range(2) if sched[h][e][2] != ROLE_FINAL and sched[h][e][3] == d
    ]


def up_chip(p, d, G, ring):
    """The chip that sends chip p the items travelling in direction d (None at a line end)."""
    q = p - 1 if d == E else p + 1
    if ring:
        return q % G
    return q if 0 <= q < G else None


def rx_items(plan, p, d):
    """[(half, entry of the sender)] arriving at chip p travelling in direction d, in arrival order (they land on
    chip p's port (back(d), l))."""
    q = up_chip(p, d, plan.G, plan.ring)
    return [] if q is None else send_items(plan.schedules, q, d)


def rx_hdr_bytes(R):
    """The ring's slot-ack words ahead of its data (one word per slot, 64 B aligned)."""
    return -(-4 * R // 64) * 64


def _rx_ring(*, G, ring, L, gm, gn, P, schedules, handoff, port_depth, budget):
    """(mode, K, R) of the arrivals' landing (Perf 1, port_chunk_cost experiment): R slots of K core chunks in the
    receiving port's L1. "ring": one slot per item of the call (no credits) when the call fits. Else on a Ring
    "credit": two item slots, or three slots of as many chunks as fit, one credit returned per freed slot; a Ring
    consumes every arrival at the receiver's next entry, so a credit never waits on a later entry. Carve-out, measured
    (a hang on the Linear 2560x3072x6144 cells): on a line an arrival can wait for the receiver's last entry while
    the receiver waits on the sender's chip, so a credit cycle forms; a line that does not fit lands in DRAM ("dram",
    the Phase 0 transport: one page per core chunk, a flushed fused increment per chunk)."""
    nmax = max(link_groups(gm, gn, L))
    chunk = P * TILE_BF16
    items = max([len(send_items(schedules, q, d)) for q in range(G) for d in (E, W)] + [1])
    avail = budget - (handoff + port_depth) * chunk - 64 * 1024
    if items * nmax * chunk + rx_hdr_bytes(items) <= avail:
        return "ring", nmax, items
    if not ring:
        return "dram", 1, 1
    if 2 * nmax * chunk + rx_hdr_bytes(2) <= avail:
        return "credit", nmax, 2
    K = max(1, min(nmax, (avail - rx_hdr_bytes(3)) // (3 * chunk)))
    return "credit", K, 3


def pull_window(plan):
    """Reads in flight in the port's sliding-window pull (Perf 1 latency bucket, push_handoff experiment): each ready
    core's slot is read on its own transaction id, up to `pull_win` in flight, pushed and acked as soon as it and every
    earlier read landed, instead of a barrier per batch of reads. Carve-out, measured: the column strip keeps the batch
    pull (0) — deepseek_v3_q_a_proj's slowest chip was +0.7..+0.85 us at windows 2 / 4 / 8 there (its sender, not the
    gather, bounds item 0)."""
    if plan.strip == "col":
        return 0
    return knob("pull_win")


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
        sb_h, sb_w = _subblock(bm, bn)
        port_depth_c = max(2, min(port_depth, (600 * 1024) // (P * TILE_BF16)))
        port_depth_c -= port_depth_c % 2
        schedules = _schedules(G, ring, C)
        rx_mode, rx_K, rx_R = _rx_ring(
            G=G,
            ring=ring,
            L=L,
            gm=gm,
            gn=gn,
            P=P,
            schedules=schedules,
            handoff=handoff,
            port_depth=port_depth_c,
            budget=budget,
        )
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
            pkt_tiles=pkt_tiles,
            footprint=fp,
            schedules=schedules,
            nmaxl=max(link_groups(gm, gn, L)),
            rx_mode=rx_mode,
            rx_K=rx_K,
            rx_R=rx_R,
            budget=budget,
        )
    raise ValueError(f"matmul_reduce_scatter: no plan fits L1 ({last_err})")


# ----------------------------------------------------------------------------------------------------------------
# Whole-call slots feed of the reader's streamed operand (Perf 1 latency bucket, w_stream_twin experiment)
# ----------------------------------------------------------------------------------------------------------------

FEED_READERS = 2  # readers per multicast line (the line's first core + one helper)


def slots_feed(plan, tA, tW):
    """The reader's streamed operand with one slot per window of the whole call, when they fit L1: no slot is reused
    in a call, so the line needs no receiver handshake, and the reads of each window are split over FEED_READERS
    cores of the line (the first core and the helpers at k * len // FEED_READERS); a helper writes its part into the
    first core's slot, and the first core, the line's only multicast source (one tree from the line's start, as the
    base channel), multicasts the whole window and counts it on the line. Measured (fastest chip): deepseek_v3_q_a_proj
    44.6 -> 37.8 us (its W stream bound every entry), the four A-streamed latency cases -3.4..-5.8%. None = the base
    stream (3-window CB, handshake per window): the call's windows do not fit L1, or no operand is streamed."""
    a_streamed = not plan.a_res and plan.w_res
    w_streamed = not plan.w_res
    if not (a_streamed or w_streamed):
        return None
    op = "A" if a_streamed else "W"
    win = plan.bm * plan.kb if op == "A" else plan.kb * plan.bn
    tb = tA if op == "A" else tW
    total = len(plan.schedules[0][0]) * plan.nkb
    line_len = plan.gn if op == "A" else plan.gm
    nread = max(1, min(FEED_READERS, line_len, win))
    cb_tiles = total * win + -(-(total * 16) // tb)  # + the count words of the line's flag writes (16 B apart)
    fp = plan.footprint - plan.stream_depth * win * tb + cb_tiles * tb
    if fp > plan.budget:
        return None
    return dict(op=op, nread=nread, line_len=line_len, cb_tiles=cb_tiles)


def slots_line(plan, sf, h, i, j):
    """(position along the line, logical first core, logical last core) of the streamed operand's multicast line
    through band (i, j) of half h (W: the M-band line, A: the N-band line), in NoC0 order."""
    x0 = h * plan.hw
    if sf["op"] == "W":
        if plan.m_on_y:  # grid columns
            return i, (x0 + j, plan.y0), (x0 + j, plan.y0 + plan.gm - 1)
        return i, (x0, plan.y0 + j), (x0 + plan.gm - 1, plan.y0 + j)
    if plan.m_on_y:  # grid rows
        return j, (x0, plan.y0 + i), (x0 + plan.gn - 1, plan.y0 + i)
    return j, (x0 + i, plan.y0), (x0 + i, plan.y0 + plan.gn - 1)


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
    flags_addr,
    landing,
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
    # Core sets as rectangles (Perf 1, latency bucket): a set of one CoreRange per core makes the dispatcher write
    # every kernel binary, CB and semaphore config core by core; with the latency cases' device time at ~36-40 us that
    # dispatch set the call rate (ccl_perf DISPATCH-BOUND, 40.6-44.1 us per call back to back).
    mm_crs = _rect_crs(plan)
    ports = placement[(coord[0], coord[1])]
    port_crs = _crs(list(ports.values())) if ports else None
    every_crs = mm_crs.merge(port_crs) if ports else mm_crs
    virt = lambda c: mesh_device.worker_core_from_logical_core(c)
    nch = plan.gm * plan.gn
    rx_hdr = rx_hdr_bytes(plan.rx_R)
    land_dram = int(plan.rx_mode == "dram")  # landing: the receiving port's L1 ring, or (carve-out) DRAM pages
    s_ct = list(ttnn.TensorAccessorArgs(landing).get_compile_time_args())

    # ---- CBs ----
    act_tiles = plan.Kt * plan.bm if plan.a_res else plan.stream_depth * plan.bm * plan.kb
    wgt_tiles = plan.Kt * plan.bn if plan.w_res else plan.stream_depth * plan.kb * plan.bn
    sf = slots_feed(plan, tA, tW)  # the streamed operand in whole-call slots (else the base 3-window stream)
    if sf is not None:
        if sf["op"] == "W":
            wgt_tiles = sf["cb_tiles"]
        else:
            act_tiles = sf["cb_tiles"]

    def cb(idx, tiles, page, dt, crs):
        return ttnn.CBDescriptor(
            total_size=tiles * page,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
        )

    fm = fin_mode(plan, compute_config)
    cbs = [
        cb(CB_FINISHED, plan.handoff * P, TILE_BF16, ttnn.bfloat16, every_crs),
        cb(CB_ACT, act_tiles, tA, a_dt, mm_crs),
        cb(CB_WGT, wgt_tiles, tW, w_dt, mm_crs),
        cb(CB_PARTIAL, 1 if fm else P, TILE_FP32, ttnn.float32, mm_crs),
        cb(CB_ARR_E, P, TILE_BF16, ttnn.bfloat16, mm_crs),
        cb(CB_ARR_W, P, TILE_BF16, ttnn.bfloat16, mm_crs),
    ]
    if fm:
        cbs.append(cb(CB_IDENT, 1, TILE_BF16, ttnn.bfloat16, mm_crs))
    if ports:
        cbs.append(cb(CB_PORT, plan.port_depth * P, TILE_BF16, ttnn.bfloat16, port_crs))
        rx_tiles = 1 if land_dram else -(-(rx_hdr + plan.rx_R * plan.rx_K * P * TILE_BF16) // TILE_BF16)
        cbs.append(cb(CB_RX, rx_tiles, TILE_BF16, ttnn.bfloat16, port_crs))

    program = ttnn.ProgramDescriptor()
    program.cbs = cbs
    program.semaphores = [
        ttnn.SemaphoreDescriptor(
            id=SEM_CONSUMED[d], core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0
        )
        for d in (E, W)
    ]

    # ---- link groups: (half, link) -> [(core, ci, cl)] (cl = index in the link group) ----
    group = {}
    for h in range(2):
        for core, i, j, ci in mm[h]:
            l = link_of(plan, ci)
            group.setdefault((h, l), []).append((core, ci))
    cl_of = {}
    for (h, l), lst in group.items():
        for cl, (core, ci) in enumerate(lst):
            cl_of[(h, ci)] = cl

    # receive rings: the items travelling d land on this chip's port (back(d), l); the consumer of half h, link l
    # reads its chunk of the k-th such half-h item from slot (group base of that item + cl // K) % R
    rx_list = {d: rx_items(plan, p, d) for d in (E, W)}

    def group_bases(d, l):
        out, gb = [], 0
        for h, _e in rx_list[d]:
            out.append((h, gb))
            gb += -(-len(group[(h, l)]) // plan.rx_K)
        return out

    # ---- matmul kernels ----
    table = _entry_words(plan, p, 0) + _entry_words(plan, p, 1)
    a_ct = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
    w_ct = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    o_ct = list(ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args())
    o2_ct = list(ttnn.TensorAccessorArgs(outs[-1]).get_compile_time_args())
    # The streamed operand(s) belong to the reader (NCRISC, NoC0 reads, read-ahead); the resident one to the writer.
    # Carve-out (Perf 1, measured +25% on kimi_k3_dense_ffn_down_packed4): with neither operand resident, A stays a
    # streamed operand on the writer, so the two streams run on two RISCs.
    a_streamed = int(not plan.a_res and plan.w_res)  # A on the reader
    w_streamed = int(not plan.w_res)  # W on the reader

    # multicast channels first: the program semaphores after them are numbered from the channels' next id
    rect = _rect_crs(plan)
    a_order = ttnn.McastCoreOrder.RowMajor if plan.m_on_y else ttnn.McastCoreOrder.ColumnMajor
    w_order = ttnn.McastCoreOrder.ColumnMajor if plan.m_on_y else ttnn.McastCoreOrder.RowMajor
    a_noc = ttnn.NOC.NOC_0 if a_streamed else ttnn.NOC.NOC_1
    w_noc = ttnn.NOC.NOC_0 if w_streamed else ttnn.NOC.NOC_1
    # The line's first core sends on these channels. The resident operand's first pass bypasses its channel when
    # resident_gather() takes it (reads split over the line, multicast from the line's last core); the streamed
    # operand's channel is bypassed by the whole-call slots feed (slots_feed()). Both channels stay attached: the kernels
    # take their compile-time arguments, and the plans the two rules leave out use them.
    gather = resident_gather(plan, tA, tW)
    mc_act = ttnn.Mcast(
        mesh_device, ttnn.McastConfig(noc=a_noc, handshake=True), rect, plan.gn, ttnn.McastFixedSenderConfig(), a_order
    )
    mc_wgt = ttnn.Mcast(
        mesh_device, ttnn.McastConfig(noc=w_noc, handshake=True), rect, plan.gm, ttnn.McastFixedSenderConfig(), w_order
    )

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
            plan.stream_depth,
            plan.rx_K,
            plan.rx_R,
            rx_hdr,
            0,  # SEM_RXBASE, patched below
            land_dram,
            int(sf is not None),  # 24: whole-call slots feed
            sf["nread"] if sf else 1,  # 25: readers per line
            0,  # 26: SEM_FEED (the line's window counter; + 1: the first core's helper counter), patched below
        ]
        + a_ct
        + w_ct
        + s_ct
    )
    reader_common = [a.buffer_address(), w.buffer_address(), arr_e_addr, arr_w_addr, landing.buffer_address()] + table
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
            plan.nmaxl,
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
        CB_IDENT,
        fm,
    ]
    back = lambda d: W if d == E else E
    r_rt, w_rt, c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for h in range(2):
        for core, i, j, ci in mm[h]:
            l = link_of(plan, ci)
            cl = cl_of[(h, ci)]
            pe = virt(ports[(E, l)]) if (E, l) in ports else ttnn.CoreCoord(0, 0)
            pw = virt(ports[(W, l)]) if (W, l) in ports else ttnn.CoreCoord(0, 0)
            # arrivals travelling d come from this chip's port (back(d), l)
            rx_xy = []
            for d in (E, W):
                rc = virt(ports[(back(d), l)]) if (back(d), l) in ports else ttnn.CoreCoord(0, 0)
                rx_xy.append(rc.x | (rc.y << 16))
            # per entry: the group base of its arrival in each direction (the k-th half-h arrival is the k-th half-h
            # item of the receiving port's list)
            gbs = {d: [gb for hh, gb in group_bases(d, l) if hh == h] for d in (E, W)}
            k = {E: 0, W: 0}
            gb_words = []
            for o, kk, role, sd, mask in plan.schedules[p][h]:
                word = 0
                for d in (E, W):
                    if mask >> d & 1:
                        word |= gbs[d][k[d]] << (16 * d)
                        k[d] += 1
                gb_words.append(word)
            feed_words = [0xFFFF, 0, 0, 0]
            if sf is not None:  # [reader index (0 = the line's first core, 0xFFFF = none), first core, last core]
                pos, lo, hi = slots_line(plan, sf, h, i, j)
                readers = [q * sf["line_len"] // sf["nread"] for q in range(sf["nread"])]
                vlo, vhi = virt(ttnn.CoreCoord(*lo)), virt(ttnn.CoreCoord(*hi))
                feed_words = [
                    readers.index(pos) if pos in readers else 0xFFFF,
                    vlo.x | (vlo.y << 16),
                    vhi.x | (vhi.y << 16),
                    sf["line_len"] - 1,
                ]
            rargs = [h, i, j, ci, cl] + rx_xy + gb_words + feed_words
            wargs = [h, i, j, ci, pe.x | (pe.y << 16), pw.x | (pw.y << 16), cl, flags_addr]
            if gather:
                # the resident operand's multicast line: W lines = same (h, j) over i; A lines = same (h, i) over j
                if plan.w_res:
                    pos, line = i, [c for c, ii, jj, _ in mm[h] if jj == j]
                else:
                    pos, line = j, [c for c, ii, jj, _ in mm[h] if ii == i]
                vs = [virt(c) for c in line]
                others = vs[:-1] if len(vs) > 1 else vs
                mhi = max(v.x for v in others) | (max(v.y for v in others) << 16)
                mlo = min(v.x for v in others) | (min(v.y for v in others) << 16)
                rargs += [pos, vs[-1].x | (vs[-1].y << 16), RSF_NC_READ]
                wargs += [pos, mhi, mlo, RSF_NC_READ]
            r_rt[core.x][core.y] = rargs
            w_rt[core.x][core.y] = wargs
            c_rt[core.x][core.y] = [h]
    reader = ttnn.KernelDescriptor(
        kernel_source=READER,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        defines=zone_defines() + ([("MRS_IDENT_CB", str(CB_IDENT))] if fm else []),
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

    # each channel on the kernel that owns its operand (and that kernel's NoC), absent on the other
    a_kernel = reader if a_streamed else writer
    w_kernel = reader if w_streamed else writer
    mc_act.attach(program, "act", [a_kernel], FIRST_MCAST_SEM)
    mc_wgt.attach(program, "wgt", [w_kernel], mc_act.next_semaphore_id())
    ttnn.attach_absent_mcast(writer if a_streamed else reader, "act")
    ttnn.attach_absent_mcast(writer if w_streamed else reader, "wgt")
    sem_rxbase = mc_wgt.next_semaphore_id()
    sem_credit, sem_freed = sem_rxbase + 1, sem_rxbase + 2
    # Matmul-core semaphores after the channels' and sem_rxbase: ids sem_rxbase + 1 / + 2 are the ports' credit /
    # freed counters on the port cores only, so the matmul cores reuse them (ids are unique per core).
    cta = list(reader.compile_time_args)  # attach appended the channels' args: patch the placeholders in place
    cta[22] = sem_rxbase
    sem_feed = sem_rxbase + 1  # slots feed: the line's window counter, + 1: the first core's helper-part counter
    cta[26] = sem_feed
    reader.compile_time_args = cta
    program.semaphores = list(program.semaphores) + [
        ttnn.SemaphoreDescriptor(id=sem_rxbase, core_type=ttnn.CoreType.WORKER, core_ranges=every_crs, initial_value=0)
    ]
    if sf is not None:
        program.semaphores = list(program.semaphores) + [
            ttnn.SemaphoreDescriptor(id=sid, core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0)
            for sid in (sem_feed, sem_feed + 1)
        ]
    n_line = plan.gm if plan.w_res else plan.gn
    flag0 = sem_rxbase + 3  # resident gather: one flag per line position, then `landed`
    if gather and flag0 + n_line < 16:
        # (a line longer than the free semaphore ids keeps the helper's first pass: no production case, every resident
        # line on the 11x10 / 12x10 grids has <= 5 cores)
        landed_sem = flag0 + n_line
        defs = [
            ("RSF_GATHER", "1"),
            ("RSF_N", str(n_line)),
            ("RSF_FLAG0", str(flag0)),
            ("RSF_LANDED", str(landed_sem)),
            ("RSF_INFLIGHT", str(RSF_INFLIGHT)),
            ("RSF_RES_W", "1" if plan.w_res else "0"),
        ]
        writer.defines = list(writer.defines) + defs
        reader.defines = list(reader.defines) + defs
        program.semaphores = list(program.semaphores) + [
            ttnn.SemaphoreDescriptor(id=sid, core_type=ttnn.CoreType.WORKER, core_ranges=mm_crs, initial_value=0)
            for sid in range(flag0, landed_sem + 1)
        ]
    kernels = [reader, compute, writer]

    # ---- ports ----
    if ports:
        program.semaphores = list(program.semaphores) + [
            ttnn.SemaphoreDescriptor(id=sid, core_type=ttnn.CoreType.WORKER, core_ranges=port_crs, initial_value=0)
            for sid in (sem_credit, sem_freed)
        ]
        pr_rt, ps_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        sched = plan.schedules[p]
        for (d, l), core in sorted(ports.items()):
            items = [
                h | (e << 1) | (piece_gid(plan, sched[h][e][0], h, sched[h][e][1]) << 12)
                for h, e in send_items(plan.schedules, p, d)
            ]
            cores = [[], []]
            for h in range(2):
                for c, ci in group.get((h, l), []):
                    v = virt(c)
                    cores[h].append(v.x | (v.y << 8) | (ci << 16))
            # this port receives the items travelling back(d) (sent by the peer's port (back(d), l))
            rx = [h for h, _e in rx_list[back(d)]]
            peer = peers[d]
            # this port tells the peer's opposite port (which sends into this chip) that this chip has started
            send_ready = int(len(rx) > 0)
            if land_dram:
                rx = []  # DRAM landing: the arrivals go straight to the consumers, nothing for this port to fan out
            ready_core = virt(placement[(peer[0], peer[1])][(back(d), l)]) if peer is not None else ttnn.CoreCoord(0, 0)
            args = [d, len(items), len(cores[0]), len(cores[1]), len(rx)] + items + cores[0] + cores[1] + rx
            pr_rt[core.x][core.y] = list(args)
            fab = []
            if peer is not None and (items or send_ready):
                src = mesh_device.get_fabric_node_id(coord)
                dst = mesh_device.get_fabric_node_id(peer)
                fab = list(ttnn.setup_fabric_connection(mesh_device, src, dst, links[d][l], program, core))
                head = [1, send_ready, ready_core.x | (ready_core.y << 16), int(dst.mesh_id), int(dst.chip_id)]
            else:
                head = [0, 0, 0, 0, 0]
            ps_rt[core.x][core.y] = head + args + fab
        port_ct = [
            CB_PORT,
            CB_FINISHED,
            P,
            plan.handoff,
            plan.pkt_tiles,
            nch,
            TILE_BF16,
            plan.port_depth,
            CB_RX,
            plan.rx_K,
            plan.rx_R,
            rx_hdr,
            plan.nmaxl,
            sem_rxbase,
            sem_credit,
            sem_freed,
            land_dram,
        ] + s_ct
        port_common = [arr_e_addr, arr_w_addr, ready_addr, flags_addr, landing.buffer_address()]
        win = pull_window(plan)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=PORT_READER,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                defines=zone_defines() + ([("MRS_PULL_WIN", str(win))] if win else []),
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
