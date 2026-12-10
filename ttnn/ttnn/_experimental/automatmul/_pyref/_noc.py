"""_noc: the shared first-principles data-movement model of a Blackhole die (N1, 2026-11-24).

Every read, multicast, write and credit is priced from the hardware's mechanisms, each with its source:

  geometry   physical NoC coordinates (17 x 12 torus), harvest, DRAM doors        ISA Coordinates.md, CATALOG DRM-15
  routes     NoC0 east then south, NoC1 north then west, torus wrap                 ISA RoutingPaths.md
  links      one 64 B flit per cycle per one-way link (router-router, NIU in/out)   ISA NoC README "Performance"
  latency    ~5 cycles NIU -> router, 9 per hop, ~5 router -> NIU                   ISA NoC README; s10.6 confirms 9/hop
  reads      1-flit request, target service, response = header + ceil(B/64) flits ISA MemoryMap.md
  DRAM       GDDR6 channel at ~63.3 GB/s on its own clock, REQ_A per request;       DRM-1, MEAS_dm s10.6 / s2
             its door's request inputs (row / column) served in turn               MEAS_dm s17.3 (W9 BANK_PORT_RR)
  issue      RISC cycles per request = the compiled issue loop                       N1 disassembly (issue_loops.md)
  multicast  path reservation round trip per hop, linked runs reserve once,         NOC-19 / 21 / 22, MEAS_dm s3
             data at link rate, one ack flit per destination per packet
  atomics    one-flit request; increments to one word serialize at the target       MEAS_dm s17.5 (W9 w9_cred)
  sharing    flows on a link share it max-min (flit interleave between VCs)         ISA RoutingPaths.md "Congestion"

Two layers:
  * closed forms (lat_*, mc_*, read_*) the planners call; each is exact for the case it names (see the validation in
    qwen38-mm-bw/fp_model/test_noc_model.py);
  * `Sim`: a transaction / fluid-flow event simulator: readers issue requests (RISC issue cost, outstanding limit,
    block barriers), DRAM channels serve them (door input round robin, channel rate, pipelined access latency),
    responses and multicast packets stream over their links with max-min link sharing, senders run packet sequences
    (path reservation, linked runs, acks). It is the reference the closed forms are checked against.

Pure Python, no ttnn import (device-free tests). Units: cycles = AICLK cycles, bytes, B/clk = bytes per AICLK cycle.
"""
import heapq
import math

# ------------------------------------------------------------------------------------------------ constants register
# name -> (value, unit, class, mechanism / source). class: PHYS (datasheet / ISA), MECH (one-mechanism measurement)
REG = {}


def _c(name, value, unit, cls, src):
    REG[name] = (value, unit, cls, src)
    return value


GX, GY = 17, 12
FLIT = _c("FLIT", 64, "B", "PHYS", "ISA NoC/README.md: a flit is 512 bits")
LINK_B = _c("LINK_B", 64.0, "B/cycle", "PHYS", "ISA NoC/README.md Performance: 1 flit / cycle per link, per NoC")
PKT_MAX = _c("PKT_MAX", 16384, "B", "PHYS", "ISA Counters.md: max packet payload 16384 B (256 data flits)")
L_INJ = _c("L_INJ", 5, "cycles", "PHYS", "ISA NoC/README.md Performance: NIU -> router ~5")
L_HOP = _c("L_HOP", 9, "cycles", "PHYS", "ISA NoC/README.md Performance: router -> router 9; MEAS_dm s10.6 lone-read "
                                          "latency = A + 9 x (request + response hops) on every geometry")
L_EJ = _c("L_EJ", 5, "cycles", "PHYS", "ISA NoC/README.md Performance: router -> NIU ~5")
# lone 2 KB read, s10.6: same row 278 = 125 + 9 x 17, same column 230 = 122 + 9 x 12, both 390 = 129 + 9 x 29.
# 125 = issue (C_ISS_FLOOR 32) + request in/out (10) + L1 service + response in/out (10) + 33 flits; so
T_SVC_L1 = _c("T_SVC_L1", 40, "cycles", "MECH", "L1 target read service: MEAS_dm s10.6 lone read 278 / 230 / 390 less "
                                                "issue 32, NIU in/out 2 x 10, 9 per hop, 33 flits (fits 122-129 +-4)")
T_SVC_DRAM_X = _c("T_SVC_DRAM_X", 132, "cycles", "MECH", "DRAM tile + GDDR access beyond an L1 target: s10.6 DRAM - "
                                                       "L1 at equal geometry 128-136 (ttsim NOC_DRAM_LATENCY 142)")
CH_GBPS = _c("CH_GBPS", 63.3, "GB/s", "MECH", "GDDR6 channel service rate on its own clock (16 Gb/s x 32 = 64 "
                                            "nominal, DRM-1): measured 46.9 B/clk at 1.35 GHz (s10.6, 4 KB-16 KB, "
                                            "private links), DRM-2 63.7 one reader / 63.4 four")
REQ_A = _c("REQ_A", 5.0, "cycles", "MECH", "channel occupancy per request beyond its bytes (s2 run A affine fit 4-10, "
                                         "s10.6: 1 KB at 0.93 of 16 KB)")
C_ISS_FLOOR = _c("C_ISS_FLOOR", 32.0, "cycles", "MECH",
                 "RISC issue of one read (N1 disassembly, issue_loops.md): 1 poll of CMD_CTRL (NoC register load >= 7 "
                 "cycles, consumed by the next branch: ~6 stall) + 5 register writes + ~13 loop instructions; loops "
                 "under ~24 instructions sit at the poll floor 32")
# per kernel issue loop (instructions per request from the disassembly; measured zone values in brackets)
C_ISS = {
    "astream_dram": _c("C_ISS_astream_dram", 34.2, "cycles/page", "MECH", "astream_out DRAM page loop: 24 instr + 6 "
                                                                         "poll stall + bank-wrap branch (s18.1 34.2)"),
    "astream_l1": _c("C_ISS_astream_l1", 32.0, "cycles/page", "MECH", "astream_out L1 page loop: 21 instr, poll "
                                                                     "floor (s18.1 32.0)"),
    "in0_amm": _c("C_ISS_in0_amm", 34.0, "cycles/page", "MECH", "mm2d_in0_sender: 22 instr + poll (W7 C_ISS0_PG 34)"),
    "in0_tt": _c("C_ISS_in0_tt", 36.0, "cycles/page", "MECH", "tt-metal in0 reader: 30 instr incl. mul (W7b 36)"),
    "in1_row": _c("C_ISS_in1_row", 35.2, "cycles/req", "MECH", "mm2d_in1 strip-row request: 25 instr (W8 zone "
                                                              "2535 / 72)"),
    "lab": _c("C_ISS_lab", 34.0, "cycles/page", "MECH", "lab_pages counter walk: same 25-instr loop"),
    "dm_read": _c("C_ISS_dm_read", 70.0, "cycles/page", "MECH", "dm_read.cpp / w4_q counter walk: page -> bank p % nb "
                                                             "with runtime nb = 2 hardware divides (6-33 cycles each) "
                                                             "in a ~45-instr loop (N1 w4_q replica 59-61; s4 steady "
                                                             "69-71)"),
    "wstream": _c("C_ISS_wstream", 34.0, "cycles/req", "MECH", "wstream stateful 16 KB piece: poll + writes"),
}
C_ROW = _c("C_ROW", 34.0, "cycles/row", "MECH", "astream_out row prologue: 23 instr incl. 6 chained by-reference "
                                              "loads + mul + mispredicted exit (s18.1 34 per row x block)")
PR_HOP = _c("PR_HOP", 16.06, "cycles/hop", "MECH", "path-reservation round trip per hop of the reserved path (NOC-19: "
                                                 "one destination 1..9 hops, rms 0.8; ISA: 2 x 9 = 18 upper bound)")
PKT_GAP = _c("PKT_GAP", 11.0, "cycles/packet", "MECH", "NIU per-packet gap beyond its flits (VC assignment + command "
                                                      "re-issue): posted no-PR 268 = 257 + 11 (NOC-22)")
PR_FIX = _c("PR_FIX", 2.0, "cycles/packet", "MECH", "extra fixed part of a reserved packet: 270 - 257 - 11 (NOC-19)")
ACK = _c("ACK", 0.9, "cycles/dest", "MECH", "one write-ack flit per destination per non-posted packet through the "
                                          "sender's NIU (ISA Counters.md; NOC-21 slope 0.9 ~ 1 flit)")
ATOM_TGT = _c("ATOM_TGT", 10.3, "cycles/atomic", "MECH", "NoC atomic increments to one L1 word serialize at the target "
                                                       "(w9_cred, s17.5: last credit 850 + 10.3 N; issuer 12-20 "
                                                       "instr per atomic, so the slope is the target)")
C_ATOM_ISS = _c("C_ATOM_ISS", 25.0, "cycles", "MECH", "RISC issue of one atomic: 1 poll + 7 register writes (N1 "
                                                     "disassembly)")
SMALL_PKT = _c("SMALL_PKT", 104.0, "cycles", "MECH", "1-4 KB non-posted packet to one destination: issue + ack round "
                                                    "trip floor (NOC-29)")
# endpoints: response packets a DRAM door has streaming at once (the channel feeds them in request order)
N_VC_RESP = _c("N_VC_RESP", 4, "packets/link", "PHYS", "response VCs: class 0b11 x (dateline, buddy) = 4 numbers; "
               "packets on different VCs interleave flit by flit, a packet wanting a busy VC waits (ISA README VC "
               "number, RoutingPaths.md Congestion; WH Ordering.md: 4 response packets at once)")
N_VC_REQ = _c("N_VC_REQ", 4, "packets/link", "PHYS", "unicast-write / broadcast request VCs per class (ISA README: "
              "classes 0b00 / 0b01 unicast, 0b10 broadcast, x dateline x buddy)")
K_RESP = _c("K_RESP", 1, "packets", "MECH", "a DRAM door streams one response at a time: N1 probe P3 (results/n1/"
            "run2_p01t01): bank 5, reader A behind a link loaded by a 55 B/clk write, reader B on a free path; B ends "
            "26640 with the load vs 22524 without (dragged to A's pace). Model K=1: 28066 / 23160; K=2: 23229 (no drag). "
            "The W5 11-reader cases fit K=2 better: a second mechanism (router buffering ahead of the bottleneck) is open")

DOOR_KRESP = 1  # K_RESP counted per door (bank, NoC), not per channel (N2)

# DRAM doors (physical NoC coordinates): NoC0 = firmware tile (DESIGN 1.1 D3), NoC1 = tt-metal tile 1 (D4)
EP_NOC0 = ((0, 11), (0, 2), (0, 9), (0, 5), (9, 11), (9, 3), (9, 8), (9, 6))
EP_NOC1 = ((0, 1), (0, 10), (0, 4), (0, 7), (9, 1), (9, 10), (9, 4), (9, 7))
PHYS_TENSIX_COLS = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16)
MISSING_FOR_ANCHOR = {6: (7, 14, 16), 7: (14, 15, 16)}


def ch_bclk(f_ghz):
    """GDDR channel rate in bytes per AICLK cycle (its own clock: the B/clk figure moves with AICLK)."""
    return CH_GBPS / f_ghz


# ---- the DRAM door read model shared by the 1D il read and the 2D strip read (CMO round 4, DESIGN.md 2.32)
# One door = its GDDR channel (CH_GBPS, the GDDR clock: IBW 267697 / 269155 one door alone, 16 readers, 1088 B: 46.8-47.0
# B/clk at 1.345 GHz = 63.0-63.2 GB/s, alignment and request VC alike; 2048 B 47.4); a request costs at least T_REQ_MIN
# (576 B: 32.0 B/clk); one door column's four doors take reads from one request FIFO, each holding DOOR_RD accepted
# reads (door_hol_frac); the door's responses leave on one NoC link (LINK_B per AICLK, one header flit per packet).
T_REQ_MIN = _c("T_REQ_MIN", 18.0, "cycles", "MECH", "one door's floor per read request: IBW 269155 576 B at 32.0-32.2 "
                                                  "B/clk (1088 B and up are byte-bound) at 1.345 GHz")
DOOR_RD = _c("DOOR_RD", 8, "reads", "MECH", "reads a DRAM door accepts: the light-stream latency below row 7 (72 = 8 + "
                                          "4 x 16 queued) [M] NTP 266622 (_mode1d IL_DOOR_RD)")
DOOR_HOL_N = 20000
DOOR_COLS = ((0, 1, 2, 3), (4, 5, 6, 7))  # the banks of each door column (EP_NOC0 x 0 / x 9)


_HOL = {}


def door_hol_frac(k, cap=DOOR_RD, n=DOOR_HOL_N):
    """A door column's reads leave its one request FIFO in order, each only when its door holds fewer than `cap`
    accepted reads; the merged readers' door order is independent (a fixed LCG). Each door serves one read per slot.
    -> the fraction of the door rate each of k doors delivers (IBW round 6, `_mode1d.il_hol_frac`, the same code)."""
    if k <= 1:
        return 1.0
    if (k, cap, n) in _HOL:
        return _HOL[(k, cap, n)]
    import collections
    x = 1
    busy = [0] * k
    fins = [collections.deque() for _ in range(k)]
    t = 0
    for _ in range(n):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        d = (x >> 16) % k
        q = fins[d]
        while q and q[0] <= t:
            q.popleft()
        while len(q) >= cap:
            v = q.popleft()
            t = v if v > t else t
        st = t if t > busy[d] else busy[d]
        busy[d] = st + 1
        q.append(st + 1)
    _HOL[(k, cap, n)] = r = n / (k * max(busy))
    return r


def door_read_cycles(nbytes, f_ghz, k=1):
    """AICLK cycles one door spends on one read of nbytes with k doors of its column busy: the channel's bytes behind the
    column FIFO, at least T_REQ_MIN, at least its response flits on the door's link (one header flit per packet)."""
    return max(nbytes / (ch_bclk(f_ghz) * door_hol_frac(k)), T_REQ_MIN, flits(nbytes) * FLIT / LINK_B)


# ------------------------------------------------------------------------------------------------ geometry and routes
class Die:
    """Physical positions of the logical worker grid. phys_x[i] = physical NoC0 column of logical column i (harvest);
    rows are not harvested: logical y -> physical y + 2."""

    def __init__(self, phys_x=None, east_anchor=7, gx=11, gy=10):
        if phys_x is None:
            miss = MISSING_FOR_ANCHOR.get(east_anchor, ())
            phys_x = [c for c in PHYS_TENSIX_COLS if c not in miss][:gx]
        self.phys_x = list(phys_x)
        self.gx, self.gy = len(self.phys_x), gy

    def phys(self, x, y):
        return (self.phys_x[x], y + 2)

    @classmethod
    def from_geometry(cls, g):
        """From _cost_bands.Geometry (same harvest rules)."""
        return cls(phys_x=g.phys_x[:g.gx], gy=g.gy)

    def workers(self):
        return {self.phys(x, y) for x in range(self.gx) for y in range(self.gy)}


def hops(noc, src, dst):
    if noc == 0:
        return (dst[0] - src[0]) % GX + (dst[1] - src[1]) % GY
    return (src[0] - dst[0]) % GX + (src[1] - dst[1]) % GY


_RT = {}


def route(noc, src, dst):
    """Links of a unicast src -> dst: inject, router hops, eject. Link ids: ('i', noc, node), ('e', noc, node),
    (noc, node, next_node)."""
    key = (noc, src, dst)
    r = _RT.get(key)
    if r is not None:
        return r
    out = [("i", noc, src)]
    x, y = src
    if noc == 0:
        while x != dst[0]:
            nx = (x + 1) % GX
            out.append((0, (x, y), (nx, y)))
            x = nx
        while y != dst[1]:
            ny = (y + 1) % GY
            out.append((0, (x, y), (x, ny)))
            y = ny
    else:
        while y != dst[1]:
            ny = (y - 1) % GY
            out.append((1, (x, y), (x, ny)))
            y = ny
        while x != dst[0]:
            nx = (x - 1) % GX
            out.append((1, (x, y), (nx, y)))
            x = nx
    out.append(("e", noc, dst))
    r = _RT[key] = tuple(out)
    return r


# ------------------------------------------------------------------------- request head-of-line blocking (N9)
REQ_DOOR_ACC = _c("REQ_DOOR_ACC", 6.5, "requests", "MECH",
                  "N9 P13 (exabox 234433, p01t01): a reader whose 1-flit requests pass DRAM door 2's router on the same "
                  "static VC waits (4 d - 6.5) x the door's piece time behind its readers' unaccepted requests (d 2 / 3 "
                  "/ 4 / 6 / 8: 1.5 / 5.5 / 9.5 / 17.4 / 25.5 ahead; 0 at d 1), the same from 3 / 4 / 7 shared links: "
                  "the door holds ~6.5 accepted, the rest queue in one FIFO per VC on the path into its router")
N_REQ_VC = 4  # unicast request VC numbers a kernel can pin (classes 0b00 / 0b01 x buddy; ISA NoC README)
REQ_VC_BUF = _c("REQ_VC_BUF", 16, "requests", "PHYS",
                "N10 P16 (exabox 234689, p02t05): 6 row-9 readers load door 2 at depth d (backlog 6 d - 6.5); a reader "
                "whose L1 read turns south 2 / 3 links before the door's router waits once the backlog passes 2 x 16 / "
                "3 x 16 (t2: 0 at d 6 / backlog 29.5, 1.4 k at 35.5, 3.5 k at 41.5, then a 5.57 k plateau = 16 requests "
                "x 348 cycles; t3: onset between backlog 41.5 and 53.5, same plateau; P13's X through the door: "
                "plateau 16.8 k = 48 = 3 x 16). Sim(vc_buf=16) predicts 3.3 / 5.8 k (t2 d 8 / 10), 1.9 / 5.8 k (t3 d 10 "
                "/ 12), 14.5 / 17.3 k (p3 d 8 / 10). ttsim: 16 flits per VC")
NOC_LOW = _c("NOC_LOW", 48, "credits", "PHYS",
             "ttsim-private src/noc_perf.h NOC_LOW_THROUGHPUT (BH router, 'fitted to the BH RTL'): a link with 48 or more "
             "credits in use (flits in the next router's input buffers of every VC, plus credits on their way back) sends "
             "on a VC only once all of that VC's credits are back; = 3 x REQ_VC_BUF (P13's plateau 48 = 3 x 16). ISR-6: "
             "three standing request queues on a link that a door's responses cross throttle that door (Galaxy c3)")
NOC_CREDIT = _c("NOC_CREDIT", 7, "cycles", "PHYS",
                "ttsim-private src/noc_perf.h NOC_CREDIT: a flit leaving a router to the router before it seeing the "
                "credit back; a flit's credit loop on a link is L_HOP + NOC_CREDIT")


def req_dateline(noc, rt):
    """Dateline bit of a request on each link of its route rt (route()): set on the wrap link of the dimension it is
    travelling (NoC0 x 16 -> 0 / y 11 -> 0, NoC1 the reverse) and after it, cleared when the route turns into the other
    dimension. Requests on one static VC but different dateline bits use different VC numbers (ISA NoC README: dateline
    bit x class x buddy), so they do not queue behind each other. [M] N10 P15 (exabox 234689, p02t05): the gdn_in c3
    readers alone under three VC maps, door-FIFO replay (fp_model/n10/reqnet.py) RMS per-block lag 2.66 k cycles with
    this rule, 4.97 k without datelines, 5.0-5.2 k with a bit that never clears; 7.26 k without the head-of-line FIFO."""
    out, d, dim = [], 0, None
    for l in rt:
        if l[0] == noc:
            ldim = 0 if l[1][1] == l[2][1] else 1
            if ldim != dim:
                d, dim = 0, ldim
            a, b = l[1][ldim], l[2][ldim]
            if (noc == 0 and b < a) or (noc == 1 and b > a):
                d = 1
        out.append(d)
    return out


def req_crossings(noc, flows):
    """flows: [(reader (x, y), door (x, y))] physical. -> {(i, door)}: flow i's request route ENTERS another door's
    router on a link (and dateline bit, req_dateline) that requests to that door also arrive on (so i's requests queue
    behind that door's when they share a VC)."""
    rts = [route(noc, tuple(a), tuple(d)) for a, d in flows]
    dls = [req_dateline(noc, rt) for rt in rts]
    into = {}
    for i, (a, d) in enumerate(flows):
        into.setdefault(tuple(d), set()).add((rts[i][-2], dls[i][-2]) if len(rts[i]) > 1 else None)
    out = set()
    for i, (a, d) in enumerate(flows):
        for d2, links in into.items():
            if d2 == tuple(d):
                continue
            for k, l in enumerate(rts[i]):
                if l[0] == noc and tuple(l[2]) == d2:
                    if (l, dls[i][k]) in links:
                        out.add((i, d2))
                    break
    return out


def assign_vcs(noc, flows, nvc=N_REQ_VC):
    """The request VC per door that leaves the fewest crossing requests sharing a VC with the door they cross
    (exact branch and bound over the <= 8 doors; weight = crossing flows). -> {door: vc}"""
    doors = sorted({tuple(d) for a, d in flows})
    w = {}
    for i, d2 in req_crossings(noc, flows):
        k = tuple(sorted((tuple(flows[i][1]), d2)))
        w[k] = w.get(k, 0) + 1
    best = [float("inf"), None]
    col = {}

    def go(k, cost):
        if cost >= best[0]:
            return
        if k == len(doors):
            best[0], best[1] = cost, dict(col)
            return
        d = doors[k]
        for v in range(min(nvc, k + 1)):  # colour symmetry: door k uses at most colour k
            add = sum(w.get(tuple(sorted((d, e))), 0) for e, ve in col.items() if ve == v)
            col[d] = v
            go(k + 1, cost + add)
            del col[d]

    go(0, 0)
    return best[1] or {d: 0 for d in doors}


def hol_waits(noc, flows, vcs, outstanding, piece_cyc, acc=REQ_DOOR_ACC, mutual=False, merge=False):
    """Head-of-line wait per request of each flow (cycles) while every door is backlogged. flows as req_crossings;
    vcs[i] = flow i's request VC; outstanding[i] = its requests in flight; piece_cyc[door] = the door's cycles per
    accepted request. Flow i waits, for each door d2 it crosses on its own VC, behind d2's flows that arrive on the same
    link and VC: their outstanding requests beyond their share of `acc`, x d2's piece time; waits add over the doors
    passed. mutual=False drops pairs of doors that cross each other (one FIFO both drain: P12 rows 11, no inequality).
    merge=True (N10): every flow issues its requests at the same moment (a block barrier, e.g. program_1d's strip
    reads), so no standing queue exists yet: flow i's requests interleave round robin with the crossed door's at the
    router where they merge, and its last request has at most outstanding[i] of them ahead (back capped there). One
    K block of gdn_inproj M=256 1D in Sim(hol_acc=6) (fp_model/n10/hol1d.py): +1.3 / +1.9 k cycles per block at ibw
    8 / 16 against 9.3 / 19.7 k for the standing-backlog form. A standing queue (unpaced streams, P13) keeps
    merge=False.
    -> {i: cycles}"""
    rts = [route(noc, tuple(a), tuple(d)) for a, d in flows]
    dls = [req_dateline(noc, rt) for rt in rts]
    byd = {}
    for i, (a, d) in enumerate(flows):
        byd.setdefault(tuple(d), []).append(i)
    cross = {}
    for i, d2 in req_crossings(noc, flows):
        cross.setdefault(i, []).append(d2)
    pairs = {(tuple(flows[i][1]), d2) for i, ds in cross.items() for d2 in ds}
    out = {}
    for i, ds in cross.items():
        di = tuple(flows[i][1])
        t = 0.0
        for d2 in ds:
            if not mutual and (d2, di) in pairs:
                continue
            k_in = next(k for k, l in enumerate(rts[i]) if l[0] == noc and tuple(l[2]) == d2)
            l_in, dl_in = rts[i][k_in], dls[i][k_in]
            js = byd[d2]
            q = [j for j in js if vcs[j] == vcs[i] and len(rts[j]) > 1 and rts[j][-2] == l_in and dls[j][-2] == dl_in]
            back = sum(outstanding[j] for j in q) - acc * len(q) / len(js)
            if merge:
                back = min(back, outstanding[i])
            if back > 0:
                t += back * piece_cyc[d2]
        if t:
            out[i] = t
    return out


def rr_shares(noc, srcs, door):
    """Request-tree round-robin shares of one DRAM door's reader flows while all are backlogged (N11 rrshare, N12): at
    every router on the way to the door the active inputs (entry link + dateline bit, or local injection) take equal
    turns, recursively up the tree; a flow that merges last (the longest request route) gets the smallest share.
    srcs: reader cores (physical). -> [share per src]"""
    paths = []
    for s in srcs:
        rt = route(noc, tuple(s), tuple(door))
        el = list(zip(rt, req_dateline(noc, rt)))[::-1]
        paths.append([(("inj", e[0][2]) if e[0][0] == "i" else e) for e in el[1:]])
    share = [0.0] * len(srcs)

    def split(members, depth, s):
        groups = {}
        for i in members:
            groups.setdefault(paths[i][depth], []).append(i)
        for key, g in groups.items():
            if key[0] == "inj":
                for i in g:
                    share[i] += s / len(groups) / len(g)
            else:
                split(g, depth + 1, s / len(groups))
    split(list(range(len(srcs))), 0, 1.0)
    return share


def door_share(rate_bclk, flows, acc=REQ_DOOR_ACC):
    """N10 (for X4-1): the steady rate of each flow at one DRAM door shared by reads and writes of different programs.
    flows: [dict(input='row'|'col'|'local', out=requests the flow keeps outstanding at the door, nbytes=bytes per
    request, hw=its extra cycles per round trip (head-of-line waits on the way, latency), cap=bytes/cycle it cannot
    exceed)]. The door serves one request at a time at rate_bclk (bytes / cycle, REQ_A cycles each on top), its inputs
    in turn (W9 BANK_PORT_RR), and within an input in arrival order (the per-entry-link FIFO, P13): a flow's round trip is
    the input's queue wait W + hw + its service, so with every flow backlogged its rate is out x nbytes / round trip; W is
    solved per input so the input takes its share, and an input that cannot take its half leaves the rest to the other.
    Requests beyond the door's acceptance (acc) wait in the input FIFOs; that is the W term. -> [bytes / cycle]"""
    if not flows:
        return []
    svc = [REQ_A + f["nbytes"] / rate_bclk for f in flows]
    by = {}
    for i, f in enumerate(flows):
        by.setdefault(f.get("input", "row"), []).append(i)

    def take(g, W):
        return sum(min(flows[i].get("cap", float("inf")),
                       flows[i]["out"] * flows[i]["nbytes"] / max(1.0, W + flows[i].get("hw", 0.0) + svc[i])) for i in g)

    # the door's byte rate when busy: requests of mixed size, each REQ_A on top of its bytes
    nb = sum(flows[i]["out"] * flows[i]["nbytes"] for i in range(len(flows)))
    nt = sum(flows[i]["out"] * svc[i] for i in range(len(flows)))
    door = nb / nt if nt else rate_bclk
    share = {p: door / len(by) for p in by}
    if len(by) == 2:
        p1, p2 = list(by)
        m1, m2 = take(by[p1], 0.0), take(by[p2], 0.0)
        if m1 < share[p1]:
            share = {p1: m1, p2: door - m1}
        elif m2 < share[p2]:
            share = {p1: door - m2, p2: m2}
    out = [0.0] * len(flows)
    for p, g in by.items():
        W = 0.0
        if take(g, 0.0) > share[p]:
            lo, hi = 0.0, 1e9
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if take(g, mid) > share[p]:
                    lo = mid
                else:
                    hi = mid
            W = hi
        for i in g:
            f = flows[i]
            out[i] = min(f.get("cap", float("inf")), f["out"] * f["nbytes"] / max(1.0, W + f.get("hw", 0.0) + svc[i]))
    return out


def in_port(noc, src, dst):
    """Which input of dst's router a src -> dst request arrives on: 'row' (last hop along x), 'col' (along y) or
    'local'. NoC0 travels x first, so only dst's own row arrives on the row input; NoC1 travels y first, so only
    dst's own column arrives on the column input (MEAS_dm s17.3)."""
    if src == dst:
        return "local"
    if noc == 0:
        return "col" if src[1] != dst[1] else "row"
    return "row" if src[0] != dst[0] else "col"


def rect_span(rect):
    """rect = (x0, y0, x1, y1) physical, inclusive (x0 <= x1 on the NoC0 axis, no wrap). -> hops along the tree."""
    x0, y0, x1, y1 = rect
    return (x1 - x0) + (y1 - y0)


def mc_start(noc, rect):
    x0, y0, x1, y1 = rect
    return (x0, y0) if noc == 0 else (x1, y1)


def mc_hops(noc, src, rect):
    """Hops the reservation round trip pays: sender -> the rectangle's start corner (dimension order, torus) + the
    tree's span. When the sender sits inside its own rectangle away from the start corner, the tree comes back through
    the sender's router, which the packet already holds from injection: the closing hop of each dimension the route
    travelled is free (N1 probe P6, results/n1/run2_p01t01: wrong corner 1x2 / 2x1 / 2x2 / 4x4 / 7x10 = 11 / 16 / 27 /
    27 / 27 hops = full rings less one per dimension; start corner = span; a sender 1 / 3 hops outside = hops + span)."""
    sc = mc_start(noc, rect)
    h = hops(noc, src, sc) + rect_span(rect)
    x0, y0, x1, y1 = rect
    if src != sc and x0 <= src[0] <= x1 and y0 <= src[1] <= y1:
        h -= (src[0] != sc[0]) + (src[1] != sc[1])
    return h


def mc_tree(noc, src, rect, dests):
    """Links a multicast packet occupies: route to the start corner, then along the start row and down / up each
    column of the rectangle, plus the eject link at every destination (non-workers in the rectangle forward only)."""
    x0, y0, x1, y1 = rect
    sc = mc_start(noc, rect)
    links = list(route(noc, src, sc)[:-1])
    xs = range(x0, x1 + 1)
    if noc == 0:
        links += [(0, (x, y0), (x + 1, y0)) for x in range(x0, x1)]
        links += [(0, (x, y), (x, y + 1)) for x in xs for y in range(y0, y1)]
    else:
        links += [(1, (x, y1), (x - 1, y1)) for x in range(x1, x0, -1)]
        links += [(1, (x, y), (x, y - 1)) for x in xs for y in range(y1, y0, -1)]
    links += [("e", noc, d) for d in dests]
    return tuple(links)


# ------------------------------------------------------------------------------------------------ closed forms
def flits(nbytes):
    """Flits on the wire for a payload: one header per <= 16 KB packet + ceil(bytes / 64) data flits."""
    npk = max(1, math.ceil(nbytes / PKT_MAX))
    return npk + math.ceil(nbytes / FLIT)


def lat_oneway(h):
    """First flit of a packet, NIU to NIU, h router hops."""
    return L_INJ + L_HOP * h + L_EJ


def lat_read(noc, reader, target, nbytes=2048, dram=False, c_iss=C_ISS_FLOOR):
    """Lone read, issue to data in L1 (s10.6 method): issue + request + service + response first flit + flits."""
    h = hops(noc, reader, target) + hops(noc, target, reader)
    svc = T_SVC_L1 + (T_SVC_DRAM_X if dram else 0)
    return c_iss + 2 * (L_INJ + L_EJ) + L_HOP * h + svc + flits(nbytes)


def mc_packet(nbytes=PKT_MAX, H=0, D=1, reserve=True, posted=False):
    """One multicast packet as a sender sees it back to back: flits + per-packet gap + (path reservation round trip
    over H hops) + (one ack flit per destination when non-posted). NOC-19: 270 + 16.06 H; NOC-21: 267 + 0.9 D;
    NOC-22: 268."""
    c = flits(nbytes) + PKT_GAP
    if reserve:
        c += PR_FIX + PR_HOP * H
    elif not posted:
        c += ACK * D
    return c


def mc_linked_run(nbytes, H, D, posted=False):
    """A linked run of ceil(nbytes / 16 KB) packets: only the first reserves the path, the VC is held after it
    (ISA MemoryMap.md NOC_CMD_VC_LINKED); every packet still collects D acks unless posted."""
    npk = max(1, math.ceil(nbytes / PKT_MAX))
    first = min(nbytes, PKT_MAX)
    c = mc_packet(first, H, D, reserve=True, posted=posted) + (0 if posted else ACK * D)
    rest = nbytes - first
    for i in range(npk - 1):
        b = min(PKT_MAX, rest - i * PKT_MAX)
        c += mc_packet(b, 0, D, reserve=False, posted=posted)
    return c


def mc_unlinked(nbytes, H, D):
    """tt-metal default (non-posted, path-reserved, unlinked): every packet reserves again."""
    npk = max(1, math.ceil(nbytes / PKT_MAX))
    return sum(mc_packet(min(PKT_MAX, nbytes - i * PKT_MAX), H, D, reserve=True) for i in range(npk))


def credit_chain(nrecv, h_valid=0, react=49.0):
    """Valid word -> members -> nrecv atomic increments into the owner's semaphore: the last credit lands after the
    first atomic's one-way trip and nrecv serialized increments at the target (ATOM_TGT). react 49 = a member's go -> atomic issue (N1 probe P4; W10's 111-120 included zone cost)."""
    return lat_oneway(h_valid) + react + C_ATOM_ISS + lat_oneway(h_valid) + ATOM_TGT * nrecv


# ------------------------------------------------------------------------------------------------ fluid max-min
def maxmin(flows, cap=LINK_B):
    """Max-min fair rates. flows: {fid: (links, rate_cap)}. Every link has capacity `cap` (dict or float).
    Progressive filling: raise all unfrozen flows together; freeze the flows of the first saturated link or cap."""
    rate = {}
    if not flows:
        return rate
    users = {}
    for f, (links, _) in flows.items():
        for l in links:
            users.setdefault(l, []).append(f)
    rem = {l: (cap[l] if isinstance(cap, dict) else cap) for l in users}  # dict may supply a default
    live = {l: len(fs) for l, fs in users.items()}
    active = set(flows)
    level = 0.0
    while active:
        # next event: a link saturates or a flow reaches its cap
        d_link = min((rem[l] / live[l] for l in rem if live[l] > 0), default=1e18)
        d_cap = min(flows[f][1] - level for f in active)
        d = min(d_link, d_cap)
        level += d
        for l in rem:
            if live[l] > 0:
                rem[l] -= d * live[l]
        frozen = set()
        if d_cap <= d_link + 1e-12:
            frozen |= {f for f in active if flows[f][1] - level <= 1e-9}
        if d_link <= d_cap + 1e-12:
            for l in rem:
                if live[l] > 0 and rem[l] <= 1e-9:
                    frozen |= {f for f in users[l] if f in active}
        for f in frozen:
            rate[f] = level
            active.discard(f)
            for l in flows[f][0]:
                live[l] -= 1
    return rate


class _Caps(dict):
    """Link capacities: LINK_B unless listed."""

    def __init__(self, special):
        super().__init__(special)

    def __missing__(self, k):
        return LINK_B


def _fill(cap, demands):
    """Water-fill `cap` over demands {k: d} (max-min). -> {k: share}"""
    out, left, ks = {}, cap, sorted(demands, key=lambda k: demands[k])
    n = len(ks)
    for i, k in enumerate(ks):
        share = left / (n - i)
        out[k] = min(demands[k], share)
        left -= out[k]
    return out


def portfair(flows, cap=LINK_B, iters=40):
    """Rates under round-robin arbitration between a router output's INPUT PORTS, then between the flows of one input
    (W9's door rule applied to every link; R1 job j: the one rule for the weight responses of every mode, N12). Fixed
    point of: each link offers each flow its share when that flow asks for everything and the others
    ask for their current rates (damped). flows as maxmin; cap a float or a dict of link capacities (pseudo-links such as
    a DRAM channel ('ch', bank) keep their own capacity)."""
    if not flows:
        return {}
    at = {}
    for f, (links, _) in flows.items():
        prev = "src"
        for l in links:
            at.setdefault(l, {}).setdefault(prev, []).append(f)
            prev = l
    lk = [(ports, cap[l] if isinstance(cap, dict) else cap) for l, ports in at.items()]
    dem = {f: d for f, (_, d) in flows.items()}
    r = {f: min(d, LINK_B) for f, d in dem.items()}
    for _ in range(iters):
        offer = dict(dem)
        for ports, c in lk:
            if len(ports) == 1:
                (fl,) = ports.values()
                if len(fl) == 1:
                    offer[fl[0]] = min(offer[fl[0]], c)
                    continue
            tot = {q: sum(r[g] for g in fl) for q, fl in ports.items()}
            for p, fl in ports.items():
                for f in fl:
                    t2 = dict(tot)
                    t2[p] = tot[p] - r[f] + dem[f]
                    within = _fill(_fill(c, t2)[p], {g: (dem[f] if g == f else r[g]) for g in fl})[f]
                    offer[f] = min(offer[f], within)
        new = {f: 0.5 * r[f] + 0.5 * offer[f] for f in flows}
        conv = max(abs(new[f] - r[f]) for f in flows) < 1e-3
        r = new
        if conv:
            break
    return r


def _level(cap, others):
    """Share of one flow asking for everything when it water-fills cap with flows asking `others` (sorted)."""
    left, n = cap, len(others) + 1
    for i, x in enumerate(others):
        share = left / (n - i)
        if x >= share:
            return share
        left -= x
    return left


def portfair_finish(paths, sizes, cap, iters=40, tol=1e-3):
    """Port-fair rates (portfair's fixed point, every flow asking for everything) recomputed each time a flow finishes:
    paths {f: links}, sizes {f: bytes}, cap as portfair's. -> (time the last flow lands, {f: its landing}). N13: the 1D
    strip reads of one K block (_mode1d.door_fluid). Same fixed point as portfair, computed per input port once per
    iteration (the per-flow outer fill is the same for every flow of one port when all ask for everything) and
    warm-started from the previous phase's rates."""
    rem = {f: float(b) for f, b in sizes.items() if b > 0}
    r = {f: LINK_B for f in rem}
    t, land = 0.0, {}
    while rem:
        at = {}
        for f in rem:
            prev = "src"
            for l in paths[f]:
                at.setdefault(l, {}).setdefault(prev, []).append(f)
                prev = l
        lk = [(ports, cap[l] if isinstance(cap, dict) else cap) for l, ports in at.items()]
        for _ in range(iters):
            offer = {f: 1e18 for f in rem}
            for ports, c in lk:
                if len(ports) == 1:
                    (fl,) = ports.values()
                    if len(fl) == 1:
                        if c < offer[fl[0]]:
                            offer[fl[0]] = c
                        continue
                tot = [(q, sum(r[g] for g in fl)) for q, fl in ports.items()]
                for p, fl in ports.items():
                    ps = _level(c, sorted(v for q, v in tot if q != p))
                    if len(fl) == 1:
                        if ps < offer[fl[0]]:
                            offer[fl[0]] = ps
                        continue
                    rs = sorted((r[g], g) for g in fl)
                    for f in fl:
                        within = _level(ps, [v for v, g in rs if g != f])
                        if within < offer[f]:
                            offer[f] = within
            new = {f: 0.5 * r[f] + 0.5 * offer[f] for f in rem}
            conv = max(abs(new[f] - r[f]) for f in rem) < tol
            r.update(new)
            if conv:
                break
        dt = min(rem[f] / max(r[f], 1e-9) for f in rem)
        t += dt
        for f in list(rem):
            rem[f] -= r[f] * dt
            if rem[f] <= 1e-6 * sizes[f]:
                land[f] = t
                del rem[f]
    return t, land


# ------------------------------------------------------------------------------------------------ simulator
class Reader:
    """A RISC issuing reads: reqs = [(target, nbytes, dram_bank or None)], `depth` outstanding at most (trid ring),
    `block` > 0: barrier after each block of that many requests (wait for all before issuing the next)."""

    def __init__(self, core, noc, reqs, depth=8, c_iss=C_ISS_FLOOR, block=0, t0=0.0, name=None, c_blk=0.0,
                 on_done=None):
        self.core, self.noc, self.reqs = core, noc, list(reqs)
        self.on_done = on_done  # called with the reader once its last response has landed
        self.depth, self.c_iss, self.block, self.t0 = depth, c_iss, block, t0
        self.c_blk = c_blk
        self.name = name if name is not None else core
        self.i = 0          # next request to issue
        self.out = 0        # outstanding
        self.done = 0
        self.t_risc = t0    # RISC free at
        self.first = None   # first response landed
        self.end = None
        self.landed = []    # (time, nbytes)


class Sender:
    """A RISC sending multicast (or unicast write) packets: pkts = [(nbytes, reserve, linked_cont)], to `rect` with
    `dests` on `noc`. Packets go one at a time: the RISC can run one packet ahead (command buffer), so the sender's
    stream is: [reservation round trip] -> flits at the shared-link rate -> per-packet gap / acks."""

    def __init__(self, core, noc, rect, dests, pkts, posted=False, t0=0.0, name=None, on_done=None):
        self.core, self.noc, self.rect, self.dests = core, noc, rect, list(dests)
        self.on_done = on_done  # called with the sender once its last packet's tail has passed
        self.pkts = list(pkts)
        self.posted = posted
        self.t0 = t0
        self.name = name if name is not None else ("mc", core)
        self.links = mc_tree(noc, core, rect, self.dests) if rect else route(noc, core, self.dests[0])
        self.H = mc_hops(noc, core, rect) if rect else hops(noc, core, self.dests[0])
        self.k = 0
        self.end = None
        self.pkt_end = []


class Sim:
    """Event simulator: requests (1 flit, uncontended), DRAM channels (input round robin, one response streaming at a
    time, pipelined access latency), response / multicast flows sharing links max-min."""

    def __init__(self, f_ghz=1.35, k_resp=K_RESP, fair="flow", n_vc=N_VC_RESP, hol_acc=None, vc_buf=None):
        self.hol_acc = hol_acc  # N9: requests a DRAM door holds accepted (REQ_DOOR_ACC); None = requests uncontended
        self.gfifo = {}         # (door node, (entry link, dateline bit), vc) -> FIFO at that door's router (N9 HOL)
        # N10: requests per (link, VC, dateline) router input buffer (REQ_VC_BUF); None = FIFOs only at the door
        # routers, unbounded. Finite: every link is a FIFO, so a door's backlog fills buffers back up its request tree
        # and blocks requests of other doors that only share those links (tree saturation, P16). Needs hol_acc.
        self.vc_buf = vc_buf
        self.lq, self.lcnt, self.lwait = {}, {}, {}
        self.acc = {}           # door node -> requests accepted (queued at the door or streaming)
        self.f = f_ghz
        self.ch_b = ch_bclk(f_ghz)
        self.k_resp = k_resp
        self.fair = fair
        self.n_vc = n_vc    # packets of one class a link carries at once (0 = unlimited)
        self.link_cap = {}  # links whose capacity is not LINK_B (DRAM channels)
        self.vc_use = {}    # (link, class) -> packets holding a VC
        self.waiting = []   # flows waiting for a VC on some link of their path (FIFO)
        self.t = 0.0
        self.ev = []
        self.seq = 0
        self.flows = {}     # fid -> dict(links, rem, cap, on_done)
        self.fid = 0
        self.readers, self.senders = [], []
        self.ch = {}        # bank -> channel state
        self.l1 = {}        # L1 target node -> state (one response at a time per NoC port)

    # -- events
    def at(self, t, fn, *a):
        self.seq += 1
        heapq.heappush(self.ev, (t, self.seq, fn, a))

    def add_reader(self, r):
        self.readers.append(r)
        self.at(r.t0, self._issue, r)
        return r

    def add_sender(self, s):
        self.senders.append(s)
        self.at(s.t0, self._send_next, s)
        return s

    # -- readers
    def _issue(self, r):
        if r.i >= len(r.reqs) or r.out >= r.depth:
            return
        if r.block and r.i % r.block == 0 and r.i > 0 and r.done < r.i:
            return  # barrier: wait for the block
        t = max(self.t, r.t_risc)
        if r.block and r.i % r.block == 0:
            t += r.c_blk
        t += r.c_iss
        tgt, nb, bank = r.reqs[r.i]
        r.i += 1
        r.out += 1
        r.t_risc = t
        req = dict(reader=r, tgt=tgt, nb=nb, bank=bank)
        if self.hol_acc is not None and self.vc_buf is not None:
            self._ltravel(req, t)
        elif self.hol_acc is not None:
            self._travel(req, t)
        else:
            self.at(t + lat_oneway(hops(r.noc, r.core, tgt)), self._arrive, req)
        self.at(t, self._issue, r)

    # -- N9: request head-of-line blocking. A request crosses the routers of the DRAM doors on its route; at each it
    # joins that door router's FIFO for its entry link and VC. A request for that door leaves the FIFO when the door has
    # fewer than hol_acc accepted (queued or streaming); a passing request leaves when it reaches the head. [M] P13
    def _travel(self, req, t):
        r = req["reader"]
        doors = {tuple(e) for e in (EP_NOC0 if r.noc == 0 else EP_NOC1)}
        rt = route(r.noc, r.core, req["tgt"])
        dls = req_dateline(r.noc, rt)
        gates, h = [], 0
        for k, l in enumerate(rt):
            if l[0] != r.noc:
                continue
            h += 1
            if tuple(l[2]) in doors:
                gates.append((tuple(l[2]), (l, dls[k]), lat_oneway(h)))  # FIFO per entry link and dateline bit
        req["gates"], req["vc"], req["t0"] = gates, getattr(r, "vc", 0), t
        own = req["bank"] is not None and gates and gates[-1][0] == tuple(req["tgt"])
        req["own_last"] = bool(own)
        if gates:
            self.at(t + gates[0][2], self._gate_join, req, 0)
        else:
            self.at(t + lat_oneway(hops(r.noc, r.core, req["tgt"])), self._arrive, req)

    def _gate_join(self, req, k):
        node, l, _ = req["gates"][k]
        key = (node, l, req["vc"])
        self.gfifo.setdefault(key, []).append((req, k))
        self._gate_pump(key)

    def _gate_pump(self, key):
        q = self.gfifo.get(key)
        while q:
            req, k = q[0]
            last = k == len(req["gates"]) - 1
            if last and req["own_last"]:
                if self.acc.get(key[0], 0) >= self.hol_acc:
                    return
                q.pop(0)
                self.acc[key[0]] = self.acc.get(key[0], 0) + 1
                req["gated"] = key[0]
                self._arrive(req)
                continue
            q.pop(0)
            if last:  # passed its last door router: on to its target
                r = req["reader"]
                rest = lat_oneway(hops(r.noc, r.core, req["tgt"])) - req["gates"][k][2]
                self.at(self.t + max(0.0, rest), self._arrive, req)
            else:
                self.at(self.t + req["gates"][k + 1][2] - req["gates"][k][2], self._gate_join, req, k + 1)

    def _arrive(self, req):
        r = req["reader"]
        # one queue and one streaming response per DOOR (the bank's NoC0 tile and its NoC1 tile are separate NIUs);
        # both doors' responses share the GDDR channel's rate (the ("ch", bank) pseudo-link) [M] N2 sim2d: with one
        # response per CHANNEL a slow NoC1 in0 response blocks the bank's NoC0 in1 reads (k16k in1 read +3000 cycles
        # per block vs +370..+550 measured, W8 item 3); per door: see n2/N2_HANDOVER.md
        key = (("ch", req["bank"], r.noc) if DOOR_KRESP else ("ch", req["bank"])) if req["bank"] is not None \
            else ("l1", req["tgt"], r.noc)
        st = self.ch.setdefault(key, dict(q={}, order=[], turn=0, busy=0, rr={}))
        port = (r.noc, in_port(r.noc, r.core, req["tgt"]))
        st["q"].setdefault(port, {}).setdefault(id(r), []).append(req)
        if port not in st["order"]:
            st["order"].append(port)
        req["t_arr"] = self.t
        self._serve(key)

    def _pick(self, st):
        """Door input round robin (row / column, and the two NoCs' doors), then readers in turn within an input."""
        ports = [p for p in st["order"] if any(st["q"][p].values())]
        if not ports:
            return None
        n = len(st["order"])
        for k in range(n):
            p = st["order"][(st["turn"] + k) % n]
            if p in ports:
                st["turn"] = (st["order"].index(p) + 1) % n
                break
        rq = st["q"][p]
        ids = [i for i, l in rq.items() if l]
        last = st["rr"].get(p)
        keys = list(rq.keys())
        start = (keys.index(last) + 1) % len(keys) if last in keys else 0
        for k in range(len(keys)):
            i = keys[(start + k) % len(keys)]
            if rq[i]:
                st["rr"][p] = i
                return rq[i].pop(0)
        return None

    def _serve(self, key):
        st = self.ch[key]
        while st["busy"] < self.k_resp:
            req = self._pick(st)
            if req is None:
                return
            st["busy"] += 1
            r = req["reader"]
            dram = key[0] == "ch"
            svc = T_SVC_L1 + (T_SVC_DRAM_X if dram else 0)
            # pipelined access: the data of a request served now streams after its access latency, but never before
            # the previous response of this channel has left (one response streaming at a time)
            t0 = max(self.t, req["t_arr"] + svc)
            nb = req["nb"]
            links = route(r.noc, req["tgt"], r.core)
            cap = LINK_B
            if dram:  # the channel's own rate, shared by the responses it streams at once (a pseudo-link)
                links = (("ch", req["bank"]),) + links
                self.link_cap[("ch", req["bank"])] = nb / (REQ_A + nb / self.ch_b)
            lat = lat_oneway(hops(r.noc, req["tgt"], r.core))
            self.at(t0, self._start_flow, links, flits(nb) * FLIT, cap, self._resp_done, (key, req, lat))

    # -- N10: finite request buffers. A request (1 flit) moves link by link: from the head of its (link, VC, dateline)
    # buffer into the next one while that holds fewer than vc_buf, into its door while the door holds fewer than
    # hol_acc. A freed slot goes to the longest-blocked upstream input (round robin). [M] P16 (exabox 234689)
    def _ltravel(self, req, t):
        r = req["reader"]
        rt = route(r.noc, r.core, req["tgt"])
        req["rt"], req["k"], req["vc"], req["dl"] = rt, 0, getattr(r, "vc", 0), req_dateline(r.noc, rt)
        req["own_last"] = req["bank"] is not None
        key = (rt[0], req["vc"], 0)
        self.lq.setdefault(key, []).append([req, t + L_INJ])
        self.at(t + L_INJ, self._ltry, key)

    def _lwait(self, key, up):
        w = self.lwait.setdefault(key, [])
        if up not in w:
            w.append(up)

    def _ltry(self, key):
        q = self.lq.get(key)
        while q:
            req, ready = q[0]
            if ready > self.t:
                self.at(ready, self._ltry, key)
                return
            k = req["k"]
            nxt = req["rt"][k + 1]
            if nxt[0] == "e":
                node = tuple(nxt[2])
                if req["own_last"]:
                    if self.acc.get(node, 0) >= self.hol_acc:
                        self._lwait(("door", node), key)
                        return
                    self.acc[node] = self.acc.get(node, 0) + 1
                    req["gated"] = node
                q.pop(0)
                self._lfree(key)
                self.at(self.t + L_EJ, self._arrive, req)
                continue
            nkey = (nxt, req["vc"], req["dl"][k + 1])
            if self.lcnt.get(nkey, 0) >= self.vc_buf:
                self._lwait(nkey, key)
                return
            q.pop(0)
            self._lfree(key)
            req["k"] = k + 1
            self.lcnt[nkey] = self.lcnt.get(nkey, 0) + 1
            nq = self.lq.setdefault(nkey, [])
            nq.append([req, self.t + L_HOP])
            if len(nq) == 1:
                self.at(self.t + L_HOP, self._ltry, nkey)

    def _lfree(self, key):
        if key[0][0] != "i":
            self.lcnt[key] -= 1
            w = self.lwait.get(key)
            if w:
                self.at(self.t, self._ltry, w.pop(0))

    def _resp_done(self, key, req, lat):
        st = self.ch[key]
        st["busy"] -= 1
        node = req.get("gated")
        if node is not None and self.vc_buf is not None:  # N10: the door's blocked inputs in turn
            self.acc[node] -= 1
            w = self.lwait.get(("door", node))
            if w:
                self.at(self.t, self._ltry, w.pop(0))
        elif node is not None:  # N9 HOL: the door accepts the next request waiting at its router
            self.acc[node] -= 1
            for gk in [k for k in self.gfifo if k[0] == node]:
                self._gate_pump(gk)
        self._serve(key)
        self.at(self.t + lat, self._landed, req)

    def _landed(self, req):
        r = req["reader"]
        r.out -= 1
        r.done += 1
        r.landed.append((self.t, req["nb"]))
        if r.first is None:
            r.first = self.t
        if r.done == len(r.reqs):
            r.end = self.t
            if r.on_done is not None:
                r.on_done(r)
        self._issue(r)

    # -- senders
    def _send_next(self, s):
        if s.k >= len(s.pkts):
            s.end = self.t
            if s.on_done is not None:
                s.on_done(s)
            return
        nb, reserve, _ = s.pkts[s.k]
        s.k += 1
        t = self.t + (PR_FIX + PR_HOP * s.H if reserve else 0)
        tail = PKT_GAP + (0 if (s.posted or reserve) else ACK * len(s.dests))
        self.at(t, self._start_flow, s.links, flits(nb) * FLIT, LINK_B, self._pkt_done, (s, tail),
                "bcast" if s.rect else "req")

    def _pkt_done(self, s, tail):
        s.pkt_end.append(self.t)
        self.at(self.t + tail, self._send_next, s)

    # -- flows
    def _start_flow(self, links, nbytes, cap, on_done, args, cls="resp"):
        self.fid += 1
        fl = dict(links=links, rem=float(nbytes), cap=cap, done=on_done, args=args, rate=0.0, cls=cls)
        if self._admit(fl):
            self.flows[self.fid] = fl
            self._rates()
        else:
            self.waiting.append((self.fid, fl))

    def _admit(self, fl):
        """A packet streams only while it holds a VC on every link it spans (cut-through: a 257-flit packet spans
        its whole path)."""
        if not self.n_vc:
            return True
        lim = self.n_vc
        cl = fl["cls"]
        if any(self.vc_use.get((l, cl), 0) >= lim for l in fl["links"] if l[0] not in ("i", "e")):
            return False
        for l in fl["links"]:
            if l[0] not in ("i", "e"):
                self.vc_use[(l, cl)] = self.vc_use.get((l, cl), 0) + 1
        return True

    def _release(self, fl):
        if not self.n_vc:
            return
        for l in fl["links"]:
            if l[0] not in ("i", "e"):
                self.vc_use[(l, fl["cls"])] -= 1
        still = []
        for f, w in self.waiting:
            if self._admit(w):
                self.flows[f] = w
            else:
                still.append((f, w))
        self.waiting = still

    def _rates(self):
        caps = _Caps(self.link_cap)
        fl = {f: (v["links"], v["cap"]) for f, v in self.flows.items()}
        rates = portfair(fl, caps) if self.fair == "port" else maxmin(fl, caps)
        for f, v in self.flows.items():
            v["rate"] = rates.get(f, 0.0)

    def run(self, t_max=1e9):
        while True:
            t_ev = self.ev[0][0] if self.ev else 1e18
            t_fl, f_fl = 1e18, None
            for f, v in self.flows.items():
                if v["rate"] > 0:
                    tf = self.t + v["rem"] / v["rate"]
                    if tf < t_fl:
                        t_fl, f_fl = tf, f
            tn = min(t_ev, t_fl)
            if tn >= 1e17 or tn > t_max:
                break
            dt = tn - self.t
            if dt > 0:
                for v in self.flows.values():
                    v["rem"] -= v["rate"] * dt
            self.t = tn
            if t_fl <= t_ev:
                done = [f for f, v in self.flows.items() if v["rem"] <= 1e-6]
                for f in done:
                    v = self.flows.pop(f)
                    self._release(v)
                    v["done"](*v["args"])
                self._rates()
            else:
                _, _, fn, a = heapq.heappop(self.ev)
                fn(*a)
        return self


# ------------------------------------------------------------------------------------------------ stream helpers
def ring_reqs(banks, n, req, noc=0):
    """n requests of `req` bytes round robin over `banks` (wstream / w5_rd ring pattern)."""
    ep = EP_NOC0 if noc == 0 else EP_NOC1
    return [(ep[banks[i % len(banks)]], req, banks[i % len(banks)]) for i in range(n)]


def interleaved_pages(start, n, page=2048, noc=0, nbanks=8):
    """tt-metal interleaved pages start .. start + n - 1: page p in bank p % 8."""
    ep = EP_NOC0 if noc == 0 else EP_NOC1
    return [(ep[(start + i) % nbanks], page, (start + i) % nbanks) for i in range(n)]


def agg_rate(readers):
    """Bytes / (last end - first start) over a set of readers, B/clk."""
    tb = sum(sum(n for _, n in r.landed) for r in readers)
    t0 = min(r.t0 for r in readers)
    t1 = max(r.end for r in readers)
    return tb / (t1 - t0)


# ------------------------------------------------------------------------------------------------ fabric streams (N7)
# Blackhole Ethernet cores: physical row 1, channel c at x ETH_X[c] (SoC descriptor eth order; X1 x1/CCL.md).
ETH_Y = 1
ETH_X = (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10)
ETH_PKT_FLITS = _c("ETH_PKT_FLITS", 65, "flits", "PHYS", "one 4 KB fabric packet on the NoC: 64 data flits + header")


def eth_core(ch):
    """Physical NoC position of Ethernet channel ch."""
    return (ETH_X[ch], ETH_Y)


def eth_stream_times(streams, f_ghz=1.35, pkt_bytes=4096):
    """N7 (X3 DESIGN 2.17.X3: the per-die "Ethernet cap" is NoC links): time per packet (us) of each fabric stream.
    streams = [(worker physical (x, y), Ethernet channel, noc, loop_us)]; loop_us = the slower of the stream's own RISC
    loops per packet (X3: sender 0.126 us per 4 KB L1 write, 0.161 per 2-chunk DRAM scatter; reader ~0.22-0.23).
    Each stream is a flow worker -> its Ethernet core on `noc` (dimension-order route: NoC1 north then west along
    row 1, so senders converge on row 1's west-bound links), ETH_PKT_FLITS per packet; flows sharing a link take
    max-min shares (64 B/clk links), a stream no faster than its loop. Checks (X3 ethcap, p02t03 die 0, workers
    (1,11) (4,10) (10,9) (13,8), channels 8 / 9 / 2 / 4): NoC0 senders share nothing -> loop-bound 32.5 GB/s
    (measured 32.75); NoC1 tx3 has 2 flows on its busiest link, tx4 3, so tx4 / tx3 = 2 / 3 (measured 19.0 / 29.3 =
    0.65). OPEN: at 1.35 GHz the shared links deliver only 0.66-0.68 of their max-min share (tx3 29.3 / tx4 19.0
    measured vs 43.2 / 28.8 GB/s), while tx2b (also 2 flows on its busiest link) reaches the loop (32.0). A low
    AICLK (0.9 GHz) fits tx3 / tx4 but not tx2b; tx3's flows each cross two shared links (chained sharing). The
    missing mechanism is open (cf. P5h: packets of two flows interleaved on a link). Use with f_ghz = in-situ AICLK.
    -> [us per packet]"""
    flows = {}
    for i, (w, ch, noc, loop_us) in enumerate(streams):
        cap = pkt_bytes / (loop_us * 1e3 * f_ghz) * ETH_PKT_FLITS * FLIT / pkt_bytes if loop_us else 1e9
        flows[i] = (route(noc, tuple(w), eth_core(ch)), cap)  # wire B / clk
    rates = maxmin(flows)
    return [ETH_PKT_FLITS * FLIT / max(rates[i], 1e-9) / (f_ghz * 1e3) for i in range(len(streams))]
