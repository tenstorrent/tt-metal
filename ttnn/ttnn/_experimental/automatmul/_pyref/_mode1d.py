# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""1D activation-multicast mode (M = 33-512): tt-metal's MatmulMultiCoreReuseMultiCast1DProgramConfig with mcast_in0
(matmul_multicore_reuse_mcast_1d_program_factory.cpp, interleaved in0) rebuilt as a generic_op program that reads the
weight from the automatmul layout.

  cores    n = ceil(Nt / pcn) cores with work, per_core_M = Mt (the whole activation), per_core_N = pcn; the cores fill
           the grid row-major, their bounding box (gx = min(n, grid x) columns, gy rows) is the multicast rectangle
  in0      ONE sender reads each K block (Mt x ibw 2 KB pages, DRAM or L1 interleaved) and multicasts it, linked data +
           flag, into the whole bounding box (NoC1, RISCV_1). Sender kinds:
             "tt"  kernels/tt_mm2d_in0_sender.cpp (tt-metal's in0 sender, own copy), 2 slots: read, wait, multicast, in turn
             "amm" kernels/mm2d_in0_sender.cpp, 3 slots: block k + 1's reads issued before block k's multicast
           Placement: corner=True puts the sender at the rectangle's SE corner, NoC1's start corner (path reservation
           over the rectangle's span; any idle bounding-box cores at the NW end of row 0); corner=False is tt-metal's
           layout (sender at logical (0, 0), the wrong corner: 27 hops reserved, MEAS_dm s3).
           Receivers: kernels/tt_mm2d_in0_receiver.cpp (tt-metal's, own copy; RISCV_1, NoC1).
  in1      every core reads its own pcn columns of the weight (strip segments: one request per K row per segment) and
           writes its own output: kernels/mm2d_in1_sender_writer.cpp with SKIP_MCAST and IN1_STRIPS (RISCV_0, NoC0),
           2 or 3 slots (IN1_NSLOT). Placement of the N slices on the cores (layout()): "blind" (row-major, as
           tt-metal), "near" (each slice on the free core with the fewest physical NoC0 hops from its bank's endpoint) or
           "rows" (each bank's slices in its endpoint row, on its side of the DRAM column: no shared response link).
  compute  kernels/mm2d_compute.cpp (mm_fast.h, fp32 Dst, packer L1 accumulation, fused activation), unchanged.
No core runs two RISCs on one NoC; nothing is read under an open linked multicast (the in0 sender's read-ahead is
issued before the multicast, as in the 2D path).

The cost model below is model1d.py (fp_model/comms) ported onto _cost2d's measured constants: every term is the
mechanism of the kernel that runs, priced with _cost2d's rates wherever the mechanism is the same (page reads, linked
multicast, semaphores, compute per pair and per block, reload, writer table, dispatch floor, TDP clock). Terms of
its own, all measured: the per-channel DRAM rate of placement-blind NoC0 readers by request size and readers per channel
(MEAS_dm s2 run A: its aggregate, set by the slowest channel), and the start-corner path reservation over the rectangle
span (MEAS_dm s3).
The mode is in the planner by default (AMM_1D default 1 since 2026-11-18, see enabled(); AMM_1D=0 leaves it out;
plan="1D" forces it).
"""
import math
import os
from functools import lru_cache

from . import _cost2d as C2

C = C2.C
cdiv = lambda a, b: -(-a // b)
MT_MIN, MT_MAX = 2, 16  # M = 33..512: the mode is priced for 2..16 row tiles (one M block per core, in0 CB = Mt x ibw)
L1_CB_BUDGET = 1400 * 1024
# translated NoC x of the 11 logical columns (the DRAM column between logical 6 and 7 adds 2 hops) [D] model2d_x
TRANSLATED_COLS = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13)
# DRAM delivery of the 1D weight reads, by physical NoC0 response route [M] NOC-27 (perf-data/CATALOG.md, mc2d/dram4,
# mc2c/dram3): a channel whose responses share a physical link with another channel's (on the route endpoint ->
# reader, x first then y, on the die's PHYSICAL columns, NOC-20) runs at ~32 B/clk; a channel whose routes share no link
# reaches the channel limit, 47 B/clk. A NoC-cycle limit: B/clk x AICLK. Measured directly with the 1D read pattern
# alone (stream/probes/fp/w2_rd1d.py, fp_model/results/w2_1d/rd1d*.jsonl, die S = p04t03, 1.35 GHz): row-major and near
# placements (26 configurations each, 16-96 readers) always share links: busiest channel 28-42 B/clk, median 34.8 (the
# shared rate used here; NOC-27 quotes ~32), spread +-15 % by geometry not explained by request count, streams per
# link or a fluid link model. "rows" placement (each channel's slices in its endpoint row, on its side of the DRAM
# column) shares nothing where the slices align with the banks: 44-50 B/clk (5 configurations, measured / predicted
# 0.94-1.07); a slice straddling two banks puts the minority segment on a shared route (priced at the shared rate:
# 0.74-0.84, pessimistic). The busiest physical link (64 B/clk) is a second bound: across the 26 row-major
# configurations the rate falls as that link's share of all weight bytes rises (correlation -0.7; 0.16-0.25 of the
# bytes, the worst being lm_head pcn 3 at 28-29 B/clk).
CH_SHARED_BCLK = 34.8
CH_UNSHARED_BCLK = 47.0
# tt-metal's interleaved weight (every core reads every bank one tile at a time, so no channel serves a fixed subset of
# cores; only the in-place interleaved weight is read so) priced at run A's median channel, B/AICLK by request bytes
# [A] (not measured in that pattern; the model then runs 7 % slow on tt-metal's measured 1D configs)
CH_MED = ((576, 34.0), (1024, 36.4), (1088, 36.75), (2048, 40.5), (3072, 41.6), (4096, 42.05), (8192, 40.6),
          (16384, 39.45))
# Before W8 the planner offered only "rows": its read time is predicted within 0.94-1.07 (unshared routes); row-major and near
# placements carry a +-15-25 % geometry error the route-sharing and link terms do not capture (lm_head pcn 3 reads at
# 28 B/clk, ple_key pcn 1 at 38.5; p04t03 A/B 2026-11-18: lm_head M=256 DRAM 1.22x, ple_key M=256 1.06-1.12x when
# picked). They stay available as experiments (AMM_1D_PLACE=blind|near).
# W8 (2026-11-19, rc4 1D regressions): every placement is offered again. "rows" alone cannot place more than ~27-37
# cores at Mt = 8 (ple_key / lm_head / gdn_inproj M=256: pcn >= 3 / 7 / 5), so the M=256 1D prices rose to 103-143 us
# where the configurations the rc3 planner picked (row-major, 80-96 cores) run 60-95 us; priced with blind / near the
# rc3h sweep's ten M=256 1D points (p02t05) come out at measured / model 0.88-1.02 (one 1.17), fp_model/w8_1d.py.
# The +-15-25 % read-geometry error of blind / near stays an open model item (route sharing), not a reason to drop them.
IN0_KINDS = ("tt", "amm")
PLACES = ("blind", "near", "rows")
PLANNER_PLACES = PLACES


NOC1D = int(os.environ.get("AMM_1D_NOC", "1"))  # N2: 1D weight request priced as 2D's (G16); 0 = C_REQ_IN1 66

def enabled():
    """Whether the 1D mode is in the planner (AMM_1D, default 1; read per call so experiments can toggle it). First
    stage, off: on p04t03 (2026-11-18, 12 shapes x M = 64-512 x DRAM / L1, planner picks with 1D on vs off, same process) it changed 8
    of 96 picks: 2 faster (ff1_8b M=512 L1 0.92x, bf16_hifi4 M=256 L1 0.97x), 6 slower (lm_head M=256 DRAM 1.16x, ple_key
    M=256 1.07-1.11x, lm_head M=256 / 512 L1 1.03x, bf16_hifi4 M=256 DRAM 1.03x): the 1D estimate is 6-29 % fast there
    (weight-read geometry, now CH_SHARED_BCLK / CH_UNSHARED_BCLK; HiFi4 one-tile subblocks).
    Default ON since 2026-11-18 (rows placement, per-block latency, DRAM activation pages, in0 multicast receivers and
    the 3-slot in1 push modelled): same-die A/B (p04t03, 144 points) changed 13 picks, -3.4 % on them, 11 faster
    (0.92-0.98x), qkv4k M=64 DRAM 1.007x, sq4k M=64 DRAM 1.03x (a BANDS-side pricing error, being fixed). AMM_1D=0
    disables."""
    return os.environ.get("AMM_1D", "1") == "1"


def ch_blind(req_bytes, pts):
    """B/AICLK per DRAM channel for requests of req_bytes (log-linear between the measured sizes)."""
    if req_bytes <= pts[0][0]:
        return pts[0][1]
    for (s0, r0), (s1, r1) in zip(pts, pts[1:]):
        if req_bytes <= s1:
            u = math.log(req_bytes / s0) / math.log(s1 / s0)
            return r0 + (r1 - r0) * u
    return pts[-1][1]


_GEOM = {}


def _geometry(geo):
    """_cost_bands.Geometry for geo = (east anchor, gx, gy[, physical columns]) (the physical columns behind tt-metal's
    translated map; given, they override the anchor's harvest)."""
    if geo not in _GEOM:
        from ._cost_bands import Geometry

        _GEOM[geo] = Geometry(geo[0], geo[1], geo[2], phys_x=geo[3] if len(geo) > 3 else None)
    return _GEOM[geo]


@lru_cache(maxsize=8192)
def layout(geo, Nt, pcn, w_tb, segs, place, corner=True):
    """Where the N slices go. -> (holder core of each slice, sender core, bounding box (gx, gy), sender at its SE corner,
    weight bytes per K row per bank, per bank: its responses share a physical NoC0 link with another bank's, bytes per K
    row on the busiest physical NoC0 link) or None.
      blind  row-major in the bounding box (corner: idle cores at the NW end of row 0, sender SE; else tt-metal's)
      near   the same cores, each slice on the free core with the fewest physical NoC0 hops from its bank's endpoint
      rows   each bank's slices in its endpoint row, on its side of the DRAM column (no route shares a link); None when
             a bank has more slices than that row segment has cores"""
    from ._cost_bands import EP_NOC0

    g = _geometry(geo)
    gxg, gyg = geo[1], geo[2]
    n = cdiv(Nt, pcn)
    if n > gxg * gyg:
        return None
    sl = []
    for i in range(n):
        n0, n1 = i * pcn, min(Nt, (i + 1) * pcn)
        sl.append([(b, min(n1, c0 + w) - max(n0, c0)) for c0, w, b in segs if max(n0, c0) < min(n1, c0 + w)])
    major = [max(s, key=lambda t: (t[1], -t[0]))[0] for s in sl]
    if place == "rows":
        holder = [None] * n
        for b, (ex, ey) in enumerate(EP_NOC0):
            row = min(max(ey - 2, 0), gyg - 1)
            cores = sorted([(x, row) for x in range(gxg) if (g.phys[(x, row)][0] < 9) == (ex == 0)],
                           key=lambda c: -g.phys[c][0])
            mine = [i for i in range(n) if major[i] == b]
            if len(mine) > len(cores):
                return None
            for i, c in zip(mine, cores):
                holder[i] = c
        bx, by = max(c[0] for c in holder) + 1, max(c[1] for c in holder) + 1
        snd = max(holder, key=lambda c: (c[1], c[0]))
        ok = snd == (bx - 1, by - 1)
    else:
        work, snd, (bx, by) = core_layout(n, (gxg, gyg), corner)
        ok = corner
        if place == "near":
            cost = lambda b, c: g.hops0(EP_NOC0[b], g.phys[c])
            pairs = sorted((cost(major[i], c), i, k) for i in range(n) for k, c in enumerate(work))
            holder, used = [None] * n, set()
            taken = set()
            for _, i, k in pairs:
                if holder[i] is None and k not in taken:
                    holder[i] = work[k]
                    taken.add(k)
        else:
            holder = list(work)
    link_banks, link_bytes = {}, {}
    row_bytes = [0] * 8
    row_reqs = [0] * 8
    for i, s in enumerate(sl):
        for b, t in s:
            row_bytes[b] += t * w_tb
            row_reqs[b] += 1
            for l in g.path0(EP_NOC0[b], g.phys[holder[i]]):
                link_banks.setdefault(l, set()).add(b)
                link_bytes[l] = link_bytes.get(l, 0) + t * w_tb
    shared = [False] * 8
    for i, s in enumerate(sl):
        for b, _ in s:
            if not shared[b] and any(len(link_banks[l]) > 1 for l in g.path0(EP_NOC0[b], g.phys[holder[i]])):
                shared[b] = True
    return tuple(holder), snd, (bx, by), ok, tuple(row_bytes), tuple(shared), max(link_bytes.values()), tuple(row_reqs)


# N14: tt-metal's in0 sender (kind "tt") reads an L1-interleaved activation page by page through its TensorAccessor,
# which maps every page to (bank, offset) over the L1 banks (one per worker core, 110 here: not a power of two, so a
# constant-divisor division per page, where the 8 DRAM banks take a mask: C_ISS in0_tt 36). Stamped on p04t03
# (lmh_odd M=256 L1 1D tt, Mt 8 x ibw 8 = 64 pages): the multicast leaves -> the block's read barrier 3.31 k cycles =
# L_PAGE_L1 + 44.7 per page; C_PG_L1 (34) is the amm sender's counter walk (bank / offset by increments) [M] N14.
C_PG_L1_TT = 44.7


def in0_l1_page_cyc(cfg):
    """Cycles per in0 L1 page on the sender: tt-metal's TensorAccessor loop (C_PG_L1_TT) or the amm counter walk."""
    return C_PG_L1_TT if cfg.get("in0", "tt") == "tt" else C["C_PG_L1"]


def in0_page_cyc(cfg):
    """Cycles per in0 DRAM page on the sender: its compiled issue loop (_noc.C_ISS in0_tt 36 / in0_amm 34; N11). MEAS_dm
    s4's 70 (C2.c_pg_dram) was dm_read's probe loop with two runtime divides (N1), not the sender's loop."""
    from . import _noc
    return _noc.C_ISS["in0_tt" if cfg.get("in0", "tt") == "tt" else "in0_amm"]


# N14: GDDR channel time per request beyond its bytes, by request size: the channel alone on private links runs a 1 KB
# request stream at 0.93, 2 KB at 0.99 and 4 KB and up at 1.0 of its 16 KB rate (MEAS_dm s10.6, DESIGN.md 1.4), i.e.
# 1.6 / 0.4 / 0 cycles per request at 1.35 GHz (a GDDR-side time: it scales with 1 / AICLK in cycles). _noc.REQ_A (5,
# MEAS_dm s2 run A's affine fit over placement-blind readers) folded the shared response links in; with the door's
# route term (door_kresp) it double-counted: p03t08 attn_70b M=64 rows (private routes, 64 requests of 2 KB per door
# per block) lands every block at or before the in0 multicast, 3.03 k cycles, where REQ_A 5 prices 3.28 k [M] N14.
REQ_EFF = ((1024, 0.93), (2048, 0.99), (4096, 1.0))


def req_occ(nbytes, chb):
    """Cycles (at the clock where the channel moves chb B/clk) one request of nbytes holds the channel beyond its
    bytes (REQ_EFF, log-linear in size)."""
    if nbytes >= REQ_EFF[-1][0]:
        return 0.0
    e = ch_blind(nbytes, REQ_EFF)
    return nbytes / chb * (1.0 / e - 1.0)


# N15 (N14-7): an in0 DRAM page (2 KB, the in0 sender's NoC1 door) behind the strip reads (the bank's NoC0 door) at
# one GDDR channel. The channel serves its doors in turn, but by then it has committed the strip door's current
# responses: K_RESP of them stream at once (DESIGN 2.18 N14), each in AXI bursts of at most AXI_BURST bytes (256 beats
# of 32 B), so the page waits for the rest of the one in service (half on average) and the next whole: 1.5 bursts.
# P40 (exabox 238258, qb2-120-p01t01, 1.35 GHz; fp_model/n15/hw/p40.py): page reader at the 1D sender's SE corner on
# NoC1, strip readers in their banks' rows on NoC0, one page or blocks of 16 / 32 / 128 (the tt sender's order):
# the wait is per block, not per page (+176 / +192 cycles for 1 / 16 pages, +138 / +140 for 16 / 128 at 4 KB requests),
# saturated 4 KB strips (16 or 32 outstanding per door, 47.3 B/clk) +176..+202 = 1.5 x 87 + 50; 8 KB / 16 KB at 78 /
# 88 % channel load +226 / +242 (= 290 / 275 saturated: 1.5 x 175 bursts of 8 KB); no strips +0 [M] N15.
AXI_BURST = 8192


def in0_door_wait(cfg, Nt, pcn, w_tb, segs, f):
    """Cycles an in0 DRAM page block waits at its channel behind the strip door's committed bursts: 1.5 x the busiest
    bank's strip burst (min(request bytes, AXI_BURST)) at the GDDR channel's rate (the bank whose requests are largest
    sets the block's last page)."""
    from . import _noc
    chb = _noc.ch_bclk(f)
    if cfg.get("w_interleaved") or "geo" not in cfg:
        s = w_tb
    else:
        lay = layout(cfg["geo"], Nt, pcn, w_tb, tuple(segs), cfg.get("place", "blind"), cfg.get("corner", True))
        s = max((rb / rq for rb, rq in zip(lay[4], lay[7]) if rq), default=0.0)
    return 1.5 * min(s, AXI_BURST) / chb


def ch_time_us(cfg, ibw, w_tb, segs, req_bytes, occ, f, act_b=0.0, lb=False):
    """us for one K block's weight bytes through the busiest DRAM channel: strip slices by physical route sharing
    (layout, CH_SHARED_BCLK / CH_UNSHARED_BCLK); tt-metal's interleaved read at run A's median channel. act_b: the
    block's DRAM activation pages per channel (a DRAM input's in0 pages go through the same channels: p04t03,
    attn_70b_tp4 M=64 rows ibw 32, DRAM input 46.8 vs L1 43.1 us measured, 0.1 apart in the model without them)."""
    fk = f * 1e3
    if cfg.get("w_interleaved") or "geo" not in cfg:
        return (occ + act_b) / (ch_blind(req_bytes, CH_MED) * fk)
    lay = layout(cfg["geo"], cfg["Nt"], cfg["pcn"], w_tb, segs, cfg.get("place", "blind"), cfg.get("corner", True))
    from . import _noc
    # the GDDR channel per request: every bank's bytes (and the block's DRAM activation pages, read on NoC1 from the same
    # channel) at the channel's own clock + its per-request time (req_occ; N11 / N14, DESIGN.md 2.18)
    chb = _noc.ch_bclk(f)
    # the NoC0 side: each door streams K_RESP responses at once through its readers' routes; a door whose responses
    # share a link with another door's runs slower than its channel by door_kresp's factor (N14; lower_bound: none)
    slow = {} if lb else door_kresp(cfg["geo"], cfg["Nt"], cfg["pcn"], w_tb, tuple(segs), cfg.get("place", "blind"),
                                    cfg.get("corner", True), kresp_clock(f))
    ch = max(slow.get(b, 1.0) * ibw * (rb / chb + rq * req_occ(rb / rq, chb)) + act_b / chb
             + act_b / cfg.get("atb", 2048) * req_occ(cfg.get("atb", 2048), chb) for b, (rb, rq) in enumerate(zip(lay[4], lay[7])) if rb)
    ch /= fk
    # the busiest physical response link at the NoC link rate (64 B/clk [B] NOC-1): where many channels' streams
    # converge on one link (lm_head pcn 3: 25 % of all weight bytes on one link) it binds before the channels do
    return max(ch, ibw * lay[6] / (C["LINK_B_CLK"] * fk))


# N13 (DESIGN.md 2.18): the strip reads' door rates from their response routes (_noc.portfair over every (core,
# segment) flow, 64 B/clk links, each bank's GDDR channel a pseudo-link with REQ_A per request), the block ending when
# its last flow lands (_noc.portfair_finish): door_fluid, the placement tie-break of _pref (gdn_inproj M=256 L1 ibw 8 on
# p03t08: blind 68.84 us, near 60.16, tt-metal 65.5). As the price it is optimistic where two doors' responses share a
# link (every flow streaming at once: N13's 33-pick A/B, DESIGN.md 3).
DOOR_REF_BCLK = 47.0  # the GDDR channel at 1.35 GHz (63.3 GB/s): the reference clock of the placement tie-break

# N14 (DESIGN.md 2.18): a DRAM door streams at most K_RESP response packets at once. Responses travel in the response
# class (0b11) whose VC numbers are dateline x buddy; at the door's injection the dateline bit is clear, so a door can
# have two response packets in flight (one per buddy number), the rest of its read queue waiting behind them (ISA VC
# numbering, _noc.N_VC_RESP; WH Ordering.md). Where two doors' active responses share a link, each runs at its port's
# share (_noc.portfair) and the door's other requests wait: a door's K-row time is the sum over its flows of bytes x
# E[1 / rate while active] / K. Fits the stamped door rates where doors share links (p04t03 sq4k M=128 blind: door 0 /
# 4 at 4.10 / 3.63 k cycles per block measured, K = 2 3.62 / 3.60; gdn_inproj M=256 blind (q1a): door 0 8.4 measured,
# 7.62) and leaves private-route doors at the channel rate (near / rows; lm_head / lmh_odd M=256 near: priced at or
# below the measured in0-paced block). One response per door (K = 1, N13's serial form) over-prices near by 5-9 %;
# all flows at once (the fluid) under-prices sq4k's door 0 by 20 % [M] N14 (fp_model/n14/fluidb2.py).
K_RESP = 2
KRESP_SAMPLES = 32  # door states drawn (fixed seed) per layout: deterministic
KRESP_PASSES = 1  # time shares by bytes (a second pass by bytes x E[1 / rate] moves the factors by under 3 %)


def _kresp_flows(geo, Nt, pcn, w_tb, segs, place, corner):
    """Every (core, segment) strip read of one K row: [(bank, physical core, bytes)], its NoC0 response route, and the
    banks whose responses share a link with another bank's (the only ones the sampling has to resolve)."""
    from . import _noc
    lay = layout(geo, Nt, pcn, w_tb, segs, place, corner)
    g = _geometry(geo)
    flows = []
    for i, c in enumerate(lay[0]):
        n0, n1 = i * pcn, min(Nt, (i + 1) * pcn)
        for c0, wd, b in segs:
            lo, hi = max(n0, c0), min(n1, c0 + wd)
            if lo < hi:
                flows.append((b, tuple(g.phys[c]), (hi - lo) * w_tb))
    paths = [tuple(_noc.route(0, tuple(_noc.EP_NOC0[b]), c)) for b, c, _ in flows]
    lb = {}
    for (b, _, _), p in zip(flows, paths):
        for l in p:
            lb.setdefault(l, set()).add(b)
    coupled = frozenset(b for bs in lb.values() if len(bs) > 1 for b in bs)
    return flows, paths, coupled


KRESP_F_STEP = 0.1  # GHz: door_kresp is evaluated on this clock grid (cache), F_MIN .. F_MAX


def kresp_clock(f):
    """The clock door_kresp is evaluated at: the program's AICLK on a KRESP_F_STEP grid within [F_MIN, F_MAX] (the
    channel moves 63.3 GB/s whatever the clock, so at lower AICLK more bytes per cycle meet the same 64 B/clk links)."""
    return round(min(max(round(f / KRESP_F_STEP) * KRESP_F_STEP, C["F_MIN"]), C["F_MAX"]), 3)


@lru_cache(maxsize=8192)
def door_kresp(geo, Nt, pcn, w_tb, segs, place, corner, f=None):
    """{bank: slowdown} of the doors whose responses share a link with another door's: K row time with K_RESP responses
    at a time per door (port-fair links, each bank's channel a pseudo-link at DOOR_REF_BCLK with req_occ per request)
    over the channel-alone time; other doors are absent (factor 1). The coupled doors' K active flows are drawn by
    bytes (KRESP_SAMPLES states). f: the program's AICLK (kresp_clock's grid; None = DOOR_REF_BCLK, 1.35 GHz): the
    channel moves 63.3 GB/s whatever the clock, so at lower AICLK each door offers more bytes per cycle to the same
    64 B/clk links and the coupled doors slow more (N15, DESIGN.md 2.18: N14 evaluated at 1.35 GHz only). Each
    sample's port-fair rates come from _pf_cons on the layout's reduced constraints (_kresp_constraints): the same fixed
    point as _noc.portfair, 2.7x faster."""
    import random
    from . import _noc
    chb = _noc.ch_bclk(f) if f else DOOR_REF_BCLK
    flows, paths, coupled = _kresp_flows(geo, Nt, pcn, w_tb, segs, place, corner)
    bank_b, bank_q = {}, {}
    for b, _, by in flows:
        bank_b[b] = bank_b.get(b, 0) + by
        bank_q[b] = bank_q.get(b, 0) + 1
    cap = {b: bank_b[b] / (bank_b[b] / chb + bank_q[b] * req_occ(bank_b[b] / bank_q[b], chb)) for b in bank_b}
    t = {b: bank_b[b] / cap[b] for b in bank_b}
    if coupled:
        by_bank = {}
        for k, (b, _, _) in enumerate(flows):
            if b in coupled:
                by_bank.setdefault(b, []).append(k)
        caps = _LinkCaps({("ch", b): cap[b] for b in bank_b})
        cons = _kresp_constraints(paths, flows, [k for ks in by_bank.values() for k in ks], caps)
        rnd = random.Random(1)
        share = {k: float(flows[k][2]) for ks in by_bank.values() for k in ks}
        inv = {}
        for _ in range(KRESP_PASSES):
            inv = {k: 0.0 for k in share}
            cnt = {k: 0 for k in share}
            for _s in range(KRESP_SAMPLES):
                act = []
                for b, ks in by_bank.items():
                    pool, ws = list(ks), [share[k] for k in ks]
                    for _q in range(min(K_RESP, len(pool))):
                        j = rnd.choices(range(len(pool)), weights=ws)[0]
                        act.append(pool.pop(j))
                        ws.pop(j)
                r = _pf_cons(cons, act)
                for k in act:
                    inv[k] += 1.0 / r[k]
                    cnt[k] += 1
            share = {k: flows[k][2] * (inv[k] / cnt[k] if cnt[k] else 1.0 / cap[flows[k][0]]) for k in share}
        return {b: max(1.0, sum(share[k] for k in ks) / min(K_RESP, len(ks)) / t[b]) for b, ks in by_bank.items()}
    return {}


def _kresp_constraints(paths, flows, ks, caps):
    """The links of door_kresp's flows ks (each with its bank's channel pseudo-link first) as port-fair constraints
    [(capacity, (flows entering by port 1), (by port 2), ...)]; links with the same capacity and the same flows by port
    are one constraint (they offer every flow the same share), so a flow's private links collapse into one."""
    at = {}
    for k in ks:
        prev = "src"
        for l in (("ch", flows[k][0]),) + tuple(paths[k]):
            at.setdefault(l, {}).setdefault(prev, []).append(k)
            prev = l
    out = {}
    for l, ports in at.items():
        key = (caps[l], tuple(sorted(tuple(sorted(v)) for v in ports.values())))
        out[key] = 1
    return [(c, grp) for c, grp in out]


def _pf_cons(cons, act, iters=40, tol=1e-3):
    """_noc.portfair's fixed point on door_kresp's reduced constraints for the active flows act, every flow asking for
    everything: round robin between a constraint's input ports, then between one port's flows, damped iteration from
    LINK_B, as _noc.portfair_finish's inner loop (one water-fill per port, not two per flow): the same rates."""
    from ._noc import LINK_B, _level
    a = set(act)
    lk = []
    for c, grp in cons:
        g = [tuple(f for f in p if f in a) for p in grp]
        g = [p for p in g if p]
        if g:
            lk.append((c, g))
    r = {f: LINK_B for f in act}
    for _ in range(iters):
        offer = {f: 1e18 for f in act}
        for c, ports in lk:
            if len(ports) == 1:
                fl = ports[0]
                if len(fl) == 1:
                    if c < offer[fl[0]]:
                        offer[fl[0]] = c
                    continue
            tot = [sum(r[g] for g in fl) for fl in ports]
            for i, fl in enumerate(ports):
                ps = _level(c, sorted(v for j, v in enumerate(tot) if j != i))
                if len(fl) == 1:
                    if ps < offer[fl[0]]:
                        offer[fl[0]] = ps
                    continue
                rs = sorted((r[g], g) for g in fl)
                for f in fl:
                    w = _level(ps, [v for v, g in rs if g != f])
                    if w < offer[f]:
                        offer[f] = w
        new = {f: 0.5 * r[f] + 0.5 * offer[f] for f in act}
        conv = max(abs(new[f] - r[f]) for f in act) < tol
        r = new
        if conv:
            break
    return r


class _LinkCaps(dict):
    def __missing__(self, k):
        from . import _noc
        return _noc.LINK_B


@lru_cache(maxsize=4096)
def door_fluid(geo, Nt, pcn, w_tb, segs, place, corner, chb, ra, act_row):
    """Cycles for one K row of every core's strip reads (scale by ibw): every (core, segment) is a flow from its bank's
    NoC0 door to its core on the dimension-order route; each bank's channel ("ch", b) serves its rows' bytes plus
    act_row DRAM activation bytes (in0 pages, NoC1: channel only) at chb B/clk with ra cycles per request; rates by
    _noc.portfair (round robin between a router output's input ports, then between one port's flows) recomputed each
    time a flow finishes; -> the last flow's landing."""
    from . import _noc

    lay = layout(geo, Nt, pcn, w_tb, segs, place, corner)
    g = _geometry(geo)
    fl = {}
    bank_b, bank_q = [0.0] * 8, [0] * 8
    for i, c in enumerate(lay[0]):
        n0, n1 = i * pcn, min(Nt, (i + 1) * pcn)
        for c0, wd, b in segs:
            lo, hi = max(n0, c0), min(n1, c0 + wd)
            if lo < hi:
                by = (hi - lo) * w_tb
                fl[len(fl)] = ((("ch", b),) + _noc.route(0, tuple(_noc.EP_NOC0[b]), tuple(g.phys[c])), by)
                bank_b[b] += by
                bank_q[b] += 1
    if act_row:
        for b in range(8):
            fl[len(fl)] = ((("ch", b),), act_row)
            bank_b[b] += act_row
            bank_q[b] += act_row / 2048.0
    caps = _LinkCaps({("ch", b): (bank_b[b] / (bank_b[b] / chb + bank_q[b] * ra) if bank_b[b] else chb)
                      for b in range(8)})
    t, _ = _noc.portfair_finish({i: p for i, (p, _) in fl.items()}, {i: by for i, (_, by) in fl.items()}, caps)
    return t


def bbox(n, grid=(11, 10)):
    gx = min(n, grid[0])
    return gx, cdiv(n, gx)


def span_hops(gx, gy):
    """dx + dy of the multicast rectangle in translated coordinates (start-corner path reservation, MEAS_dm s3)."""
    from ._cost_bands import translated_cols  # any grid width (Galaxy dies have 12-13 columns)

    cols = translated_cols(gx)
    return cols[gx - 1] - cols[0] + gy - 1


@lru_cache(maxsize=65536)
def in1_shape(pcn, n, Nt, ibw, w_tb, segs, interleaved=False):
    """One K block of the per-core weight reads: (bytes of the busiest core, its requests, busiest bank's bytes,
    request bytes (byte-weighted mean)). segs: ((c0, width, bank), ...) of the weight's strips, column order;
    interleaved: tt-metal's [K, N] interleaved weight, one request per tile, tiles round-robin over the 8 banks."""
    if interleaved:
        b = ibw * pcn * w_tb
        return b, ibw * pcn, b * n / 8.0, float(w_tb)
    occ = [0.0] * 8
    link = nreq_max = 0
    rb = rw = 0.0
    for x in range(n):
        n0, n1 = x * pcn, min(Nt, (x + 1) * pcn)
        nreq = b = 0
        for c0, w, bank in segs:
            lo, hi = max(n0, c0), min(n1, c0 + w)
            if lo < hi:
                sz = (hi - lo) * w_tb
                occ[bank] += ibw * sz
                nreq += ibw
                b += ibw * sz
                rb += ibw * sz * sz
                rw += ibw * sz
        link, nreq_max = max(link, b), max(nreq_max, nreq)
    return link, nreq_max, max(occ), rb / max(rw, 1.0)


def _slots(nb, in0, ns1, Mt, pcn, ibw, w_tb, budget, ocb=2048, atb=2048):
    """(in0 slots, in1 slots) or None when the CBs do not fit. ocb: output CB bytes per computed tile (epilogue)."""
    dbuf = 2 if nb > 1 else 1
    s0 = 3 if (in0 == "amm" and nb >= 3) else dbuf
    s1 = min(ns1, 3 if nb >= 3 else dbuf)
    if Mt * ibw * s0 * atb + pcn * ibw * s1 * w_tb + Mt * pcn * (ocb + 4096) > budget:
        return None
    return s0, s1


def candidates(Mt, Kt, Nt, fid, w_tb, grid=(11, 10), budget=L1_CB_BUDGET, in0s=IN0_KINDS, corners=(True,),
               ibw_only=None, sub_only=None, places=PLACES, w_interleaved=False, pair=False, oscale=1.0, ocb=2048,
               geo=(6, 11, 10), segs=None, ns1_only=None, dst16=False, atb=2048):
    """The 1D configurations program_1d builds: every distinct core count n = ceil(Nt / pcn) from 2 to the grid; output
    subblock one row of the widest width <= 4 dividing pcn and the last core's width (below HiFi4 also the widest
    dividing pcn, the last core padded), plus the tallest height <= 4 / width dividing Mt; every K block dividing Kt up
    to 40; both in0 senders; 2 or 3 in1 slots; CBs within the L1 budget.
    Epilogue (AutoMatmulWeight.epi_kw): pair (SwiGLU) keeps every core's columns and subblock widths even; ocb = output
    CB bytes per computed tile; oscale = output bytes vs bf16 (cfg keys read by simulate / lower_bound)."""
    out = []
    segs = segs or C2.strip_segments(Nt)
    # (atb: the activation's bytes per page, NAT: bf8 / bf4 / fp32 inputs; a cfg key only when not 2048)
    epi = {k: v for k, v in (("oscale", oscale), ("ocb", ocb), ("atb", atb))
           if v != {"oscale": 1.0, "ocb": 2048, "atb": 2048}[k]}
    ev = (lambda d: d % 2 == 0) if pair else (lambda d: True)
    ncores = grid[0] * grid[1]
    from ._noc import PKT_MAX
    for pcn in sorted({cdiv(Nt, n) for n in range(2, ncores + 1)}):
        n = cdiv(Nt, pcn)
        if n < 2 or n > ncores:
            continue
        if not w_interleaved and pcn * w_tb > PKT_MAX:
            # K17 (N14): a strip segment of one K row is ONE read request; with the per-door VC map (AMM_IN1_VCMAP,
            # the default) it is issued by noc_async_read_one_packet_*, which must fit one NoC packet (16 KB). Above
            # it the request is malformed: p04t03, the vocabulary head 5120 x 62080 bf8 M=128 1D at pcn 27 (29.4 KB
            # segments) hung the die on its first call; BANDS on the same die ran
            continue
        last = Nt - (n - 1) * pcn
        if pair and (pcn % 2 or last % 2):
            continue
        gx, gy = bbox(n, grid)
        sw0 = max(d for d in range(1, 5) if pcn % d == 0 and last % d == 0 and ev(d))
        swp = max(d for d in range(1, 5) if pcn % d == 0 and ev(d))
        subs = {(1, sw0, False)}
        if swp > sw0 and fid != "HiFi4":
            subs.add((1, swp, True))
        for _, sw, pad in list(subs):
            sh = max(d for d in range(1, 5) if Mt % d == 0 and d * sw <= 4)
            if sh > 1:
                subs.add((sh, sw, pad))
        if sub_only:
            subs = {(sub_only[0], sub_only[1], False)} if Mt % sub_only[0] == 0 and pcn % sub_only[1] == 0 \
                and ev(sub_only[1]) else set()
        for ibw in [d for d in range(1, Kt + 1) if Kt % d == 0 and d <= 40]:
            if ibw_only and ibw != ibw_only:
                continue
            nb = Kt // ibw
            for in0 in in0s:
                for ns1 in ((2, 3) if nb >= 3 and not w_interleaved else (2,)):
                    if ns1_only and ns1 != ns1_only:
                        continue
                    sl = _slots(nb, in0, ns1, Mt, pcn, ibw, w_tb, budget, ocb, atb)
                    if sl is None or (in0 == "amm" and sl[0] < 3):
                        continue  # "amm" with 2 slots is the "tt" sender's schedule
                    for sh, sw, pad in sorted(subs):
                        for corner in corners:
                            for place in places if not w_interleaved else ("blind",):
                                lay = layout(geo, Nt, pcn, w_tb, segs, place, corner)
                                if lay is None or (place != "blind" and not corner):
                                    continue
                                out.append(dict(pcn=pcn, n=n, bbox=lay[2], ibw=ibw, sub=(sh, sw), pad=pad, in0=in0,
                                                corner=lay[3], nslot0=sl[0], nslot1=sl[1], Mt=Mt, Nt=Nt, place=place,
                                                w_interleaved=w_interleaved, geo=geo, **epi,
                                                **({"dst16": True} if dst16 else {})))
    return out


def in1_block_us(cfg, pcn, n, Nt, ibw, w_tb, segs, f, act_b=0.0, req_us=None, lb=False):
    """One K block of a core's own weight reads. -> (core us: its link (64 B/clk), request cost (C_REQ_IN1 per request)
    and per-reader cap (RD1_GBPS, MEAS_dm s10C), after its first response; channel us: the busiest DRAM channel's
    bytes at its route-sharing rate; requests of the busiest core). The two run side by side: a channel serving several
    readers stays busy across one reader's barrier gap (the read probe shows no per-block latency at ibw 8-32: rows
    reads at 46-50 B/clk whatever the block), so the first response is paid per block on the core's own path only."""
    fk = f * 1e3
    link, nreq, occ, rsz = in1_shape(pcn, n, Nt, ibw, w_tb, segs, bool(cfg.get("w_interleaved")))
    per = link / (C["RD1_GBPS"] * 1e3) if C.get("RD1_GBPS") else 0.0
    req = req_us if req_us is not None else C["C_REQ_IN1"] / fk
    core = max(link / (C["LINK_B_CLK"] * fk), nreq * req, per)
    return core, ch_time_us(cfg, ibw, w_tb, segs, rsz, occ, f, act_b, lb), nreq


# N11 G33 measured the NoC0 write phase as 146.7 cycles per 2 KB page per door (exabox 236461); CLK found its mechanism
# (below), which replaced that constant (DESIGN.md 2.18 CLK; N14 removed it).
OUT_WFLUSH_DEFAULT = "1"
# CLK G33: every output write is a 2 KB
# packet (33 flits) on one static VC (1) to its bank's door on the writer's NoC; a door ingests 2 KB per T_DOOR =
# WR_DOOR_CYC cycles (one door alone, SRC probe W1 replicated on p03t08 / p04t03: 45.6-46.0 cycles per page at 1.35
# GHz), slower than a link (33 cycles), so once the path backs up a packet advances at its door's pace and, its
# 33 flits spanning more than one 16-flit VC buffer, holds every link behind it (wormhole): a link passes one page
# per T_DOOR whatever door it goes to (WH DRAMTile.md "Performance": a door slower than the link fills the buffers
# along the path). Write phase = max(busiest link's pages, busiest door's pages) x T_DOOR. W1 (84 writers alone,
# p03t08): NoC0 all doors 728-page link 33.3 k vs 35.2 k measured, NoC0 west doors 33.3 vs 32.4, NoC1 382 pages
# 17.5 vs 20.1, one door 11.45 vs 11.46; in situ NoC0 -> NoC1 lmh_odd M=256 -15.8 k vs -16.1 k, ff2_70b_tp8 -15.4 vs
# -15.1 [M] CLK.
# N14: the door's pace is a NoC-side time, in AICLK cycles (2 KB per 45.8 cycles; CLK had it on the GDDR clock, 60.4
# GB/s). In situ at low clock the GDDR form under-prices the phase by a third: p04t03 stamps (NoC1 writer, first
# packed subblock -> last write acked), lm_head M=256 DRAM 1D at 1.069 GHz 19.8 k cycles vs 14.5 k (GDDR) / 18.3 k
# (cycles); lmh_odd M=256 pcn 4 at 1.22 GHz 21.8 k vs 15.8 k / 17.5 k; W1 replicated on p04t03 at 1.35 GHz (where the
# two forms agree): NoC1 all doors 19.3 k vs 17.5 k, one door 45.7 cycles per page [M] N14.
WR_DOOR_CYC = 45.8
# N15 (N14-4): with every write on one VC the NoC1 phase ran 8-20 % over this rule in situ and 10 % on W1: the two
# NoC1 doors of a door row (x = 0 / 9) block each other's pages head-of-line on the row's westbound links (flit-level
# model fp_model/n15/wsim.py: 19.1 k vs 19.0-20.1 k measured). amm_out_r1.h now writes banks 4-7 on VC 3: W1 measured
# 16.9-17.6 k cycles (P41, exabox 238931), the rule 17.5 k [M] N15.
# The paced phase prices every DRAM-output 1D plan with its core geometry: writer issue per flushed subblock + the
# paced doors from the first packed subblock, instead of MEAS_dm s1's writer table (which held NoC0's write time per
# subblock). Old NoC0 records (n11/chk1d.py, 42 traced 1D points, 1D_WNOC=0): mean error -4.1 % -> +0.3 %, median
# |err| 3.2 -> 4.7 %; p03t08 A/B (fp_model/clk/wr_var.py): NoC0 -> NoC1 priced -9.7 / -9.4 us for lmh_odd /
# ff2_70b_tp8 M=256 vs -9.1 / -8.9 measured [M] CLK. CLK kept it off (WR_PACED) while the 1D price was 4-9 % under at
# M <= 128 (the writer table hid that) and 13-25 % over at M=256; N14 landed it with the in-program door and in0
# credit terms that were the missing mechanisms (DESIGN.md 2.18 N14, CLK-4 closed).


@lru_cache(maxsize=4096)
def write_link_pages(geo, Nt, pcn, w_tb, segs, place, corner, Mt, noc):
    """Pages of the busiest link and of the busiest door of the 1D output writes on NoC noc: page r * Nt + c (bank
    (r * Nt + c) % 8) from its core to the bank's door on the dimension-order route."""
    from . import _noc
    lay = layout(geo, Nt, pcn, w_tb, segs, place, corner)
    g = _geometry(geo)
    EP = _noc.EP_NOC0 if noc == 0 else _noc.EP_NOC1
    link, door = {}, {}
    for i, c in enumerate(lay[0]):
        src = tuple(g.phys[c])
        for b in range(8):
            cnt = sum(1 for r in range(Mt) for col in range(i * pcn, min(Nt, (i + 1) * pcn)) if (r * Nt + col) % 8 == b)
            if not cnt:
                continue
            d = tuple(EP[b])
            door[d] = door.get(d, 0) + cnt
            for l in _noc.route(noc, src, d):
                if l[0] == noc:
                    link[l] = link.get(l, 0) + cnt
    return max(link.values(), default=0), max(door.values(), default=0)


@lru_cache(maxsize=4096)
def out_door_pages(Mt, Nt):
    """Output pages (r * Nt + c, interleaved over the 8 banks) of the busiest bank."""
    cnt = [0] * 8
    for r in range(Mt):
        for c in range(Nt):
            cnt[(r * Nt + c) % 8] += 1
    return max(cnt)


def out_writer(Mt, Nt, st, osc, dout, n, cfg=None, segs=None, w_tb=None, f=None):
    """(cycles per output subblock on the writer RISC, cycles of the DRAM doors' write service or 0). With the flushed
    writer (out_wflush) a subblock costs its issue (C_ISS per page); acked per subblock, the writer table (MEAS_dm s1).
    A DRAM output with the cfg's core geometry: the doors' service is door-paced (write_link_pages, CLK) on the
    writer's NoC (out_noc1); without a geometry (tt_cfg: tt-metal's own program) the writer table alone."""
    paced = bool(dout and cfg is not None and "geo" in cfg and segs is not None and f)
    if paced:
        lp, dp = write_link_pages(cfg["geo"], Nt, cfg["pcn"], w_tb, tuple(segs), cfg.get("place", "blind"),
                                  cfg.get("corner", True), Mt, 1 if out_noc1(dout) else 0)
        door = max(lp, dp) * osc * WR_DOOR_CYC
        if out_wflush():
            return st * C2._noc.C_ISS_FLOOR + C2._noc.C_ISS_FLOOR, door
        return C2.writer_cycles("dram", st, "max", n), door
    return C2.writer_cycles("dram" if dout else "l1", st, "max", n), 0.0


def simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, segs, act_cyc=0.0, tl=None):
    """Kernel span (us) at AICLK f and its terms; block by block over K with the CB slot counts the program allocates.
    The in0 sender as _cost2d's (issue cost on its RISC, request-queue stall, its own core's compute chain freeing its
    CB slots, receivers' slots gating the semaphore); every core's own weight reads (issue cost, barrier per block).
    tl: a list to receive the block timeline (offline replay against zoned profiles; no effect on the price)."""
    pcn, ibw = cfg["pcn"], cfg["ibw"]
    sh, sw = cfg["sub"]
    n = cdiv(Nt, pcn)
    gx, gy = cfg.get("bbox") or bbox(n)
    nbox = gx * gy
    nb = Kt // ibw
    nslot0, nslot1 = cfg["nslot0"], cfg["nslot1"]
    din, dout = C2._io(io)
    fk = f * 1e3
    dtype = dtype or C2.TB_NAME.get(w_tb, "bf8")

    # ---- in0: one sender, Mt x ibw 2 KB pages per block, linked multicast into the bounding box (NoC1)
    n0 = Mt * ibw
    atb = cfg.get("atb", 2048)  # activation bytes per page (NAT: the input's dtype)
    B0 = n0 * atb
    if din:
        bal = C2.in0_bank_balance(Mt, Kt, ibw, nb)
        r0 = min(atb * f / in0_page_cyc(cfg), 8 * C["CH_PG_GBPS"] * bal)  # GB/s
        L0 = C["L_PAGE_DRAM"]
    else:
        r0 = atb * f / in0_l1_page_cyc(cfg)
        L0 = C["L_PAGE_L1"]
    rd0 = B0 / (r0 * 1e3)
    H = span_hops(gx, gy) if cfg.get("corner") else C["H_WRONG"]
    B1 = ibw * pcn * w_tb
    # every receiver takes its own weight responses (NoC0) while the in0 multicast lands: MC_2S per further packet,
    # scaled by the weight bytes per in0 byte, as _cost2d does for the 2D receivers' column stream (MEAS_dm s10B / s4)
    # (only the cores of the rectangle that read weights take that stream: rows placement puts n readers in a box of
    # nbox; p04t03 profile, attn_70b_tp4 M=64 rows ibw 32: I0_MCAST 383 cycles per further 16 KB packet = 267 + 0.9 x
    # 109 destinations + MC_2S x B1 / B0 x 32 / 109 = 391; the unscaled form gave 452)
    x2s = C.get("MC_2S", 0.0) * min(1.0, B1 / B0) * min(1.0, n / nbox)
    mc0 = C2.mcast_us(B0, nbox - 1, H, f, x2s) if C.get("MC_2S") else C2.mcast_us(B0, nbox - 1, H, f)
    fl0 = C2.flag_us(H, f)
    # N14: the receivers' ready credits. A receiver reserves block k's slot (its compute has freed block k - nslot0)
    # only after it has pushed block k - 1, then sends one atomic increment to the sender's semaphore; the n - 1
    # increments serialize at the sender (ATOM_TGT each): _noc.credit_chain from the receivers' go (react + issue +
    # one-way + nrecv x ATOM_TGT). p04t04 stamps (gdn_out M=64 L1 1D, 79 receivers): sender ready 1.15 k cycles after
    # the receivers' median valid, priced 1.07 k; the flat 104-cycle semaphore it replaces left the amm sender's
    # block at 1.35-1.74 k against 2.09 k measured [M] N14.
    from . import _noc
    cred = (_noc.credit_chain(max(0, n - 1), H) - _noc.lat_oneway(H)) / fk  # the flag's own trip is in fl0
    q_frac = min(1.0, C["Q_RD"] / max(1, n0))
    iss0 = (C.get("C_ISS0_BLK", 0.0) + n0 * C.get("C_ISS0_PG", 0.0)) / fk
    own = bool(C.get("IN0_OWNSLOT", 0))

    # ---- in1: every core reads its own pcn columns (one request per K row per segment), barrier per block (NoC0)
    act_b = (Mt * ibw * atb / (8 * C2.in0_bank_balance(Mt, Kt, ibw, nb))) if din else 0.0
    # N2 (G16): the weight request as 2D prices it (IN1_CH_SHARE): C_REQ1_ALONE + the mean residual of an in0 page at
    # the request's channel, u0 from the in0 sender's DRAM rate (at most one block per compute block)
    req1 = None
    if NOC1D and C.get("IN1_CH_SHARE"):
        tb_ = (Mt * pcn * ibw * C2.eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, bool(cfg.get("dst16"))) +
               blk_fixed_cycles(dtype, Mt, pcn, sh, sw, fid, w_tb, ibw, nb, cfg)) / fk
        req1 = C2.in1_req_us(f, min(r0, B0 / (tb_ * 1e3)) if din else 0.0, atb)
    rd1c, rd1ch, nreq1 = in1_block_us(cfg, pcn, n, Nt, ibw, w_tb, segs, f, act_b, req1)
    if "geo" in cfg and not cfg.get("w_interleaved"):  # L1: request head-of-line wait on the slowest reader's path
        from . import _debug

        rd1c += strip_hol_cyc(cfg["geo"], Nt, pcn, w_tb, tuple(segs), cfg.get("place", "blind"), cfg.get("corner", True),
                              ibw, round(f, 3), _debug.get("1D_WVC")) / fk
    rd1 = max(rd1c, rd1ch)
    L1 = C["L_RD_IN1"]
    # N12: 3+ in1 slots: the door's other readers' next block served ahead of its last-merging reader. It needs the
    # in-situ door rate (with CH_SHARED_BCLK the model saw door-paced readers where the hardware is compute-paced:
    # bf16_hifi4 M=256 L1 ns1 3 priced +1.5 us, measured equal, P27); with the GDDR door it is the price's (N14).
    steal = 0.0
    if nslot1 > 2 and "geo" in cfg and not cfg.get("w_interleaved"):
        steal = rd1ch * readahead_steal(cfg["geo"], Nt, pcn, w_tb, tuple(segs), cfg.get("place", "blind"),
                                        cfg.get("corner", True))
    iss1 = (C.get("C_ISS1_BLK", 0.0) + nreq1 * C.get("C_ISS1_REQ", 0.0)) / fk
    w_in0 = in0_door_wait(cfg, Nt, pcn, w_tb, segs, f) / fk if din else 0.0

    # ---- compute (mm2d_compute.cpp without AMM_FASTBLK; CMO, DESIGN.md 2.32: per subblock the slower of math and the
    # pack thread, per block c_blk plus the partials handshake's exposed pops)
    cyc = C2.eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, bool(cfg.get("dst16")))
    cblk = blk_fixed_cycles(dtype, Mt, pcn, sh, sw, fid, w_tb, ibw, nb, cfg)
    t_blk = (Mt * pcn * ibw * cyc + cblk + C["C_NOCW"]) / fk
    rl_cyc = C2.reload_cycles(Mt * pcn, bool(cfg.get("dst16"))) if nb >= 2 else 0.0
    reload = rl_cyc / fk
    nsub = (Mt // sh) * (pcn // sw)

    # ---- output: each core writes its subblocks of the last block, one in flight, NoC0 (the slowest core of the
    # measured writer table at n writers, MEAS_dm s1). span_of: the kernel span from the last block's compute end and
    # the last landing (IBW round 11: also the request read's bound on T)
    osc = cfg.get("oscale", 1.0)  # epilogue hook (_hw.out_scale): output bytes per computed tile vs bf16
    w, door_cyc = out_writer(Mt, Nt, sh * sw * osc, osc, dout, n, cfg, segs, w_tb, f)
    w /= fk
    p_act = sh * sw * act_cyc / fk
    # N14: the writer's closing write barrier waits for its last subblock's acks: issue -> ack is a write round trip
    # (MEAS_dm s1: 389 + 47.4 x pages DRAM, 373 + 50.1 x pages L1); the flushed writer's issue (w) does not hold it.
    # p04t03 stamps, qsa_qg M=64 DRAM 1D (3-page subblocks): last subblock ready -> writer end 1.0-1.3 k cycles [M] N14
    rtt = C["RTT_W_DRAM_CYC"] if dout else C["RTT_W_L1_CYC"]

    def span_of(C_last, r1v):
        last_start = C_last - t_blk - reload
        per_sub = (t_blk + reload) / nsub
        wr = max(r1v, last_start)
        avail = last_start
        first = None
        for j in range(nsub):
            avail = max(avail, last_start + (j + 1) * per_sub) + p_act
            first = avail if first is None else first
            wr = max(wr, avail) + w
        if door_cyc:  # N11 G33: the DRAM doors' write service from the first packed subblock on
            wr = max(wr, first + door_cyc / fk)
        wr = max(wr, avail + (rtt + C["C_WPG"] * sh * sw * osc) / fk)
        return max(wr, C_last, avail), wr

    il = bool(cfg.get("w_interleaved")) and "geo" in cfg and il_enabled()
    if il:  # NTP: the in-place interleaved weight read by row groups and the request-merge rule (DESIGN.md 2.30)
        q = _ILR[0]
        if q is not None:  # IBW round 11: T from the last block's compute end (the last landing at 0: a lower bound)
            def T_of(c_last):
                per = C2.period(span_of(c_last, 0.0)[0], n)
                return q.disp_bin if q.disp_bin > per else per
            q.T_of = T_of
        C_last, r1, A0, B0_ = _simulate_il(Mt, Kt, Nt, w_tb, cfg, f, nb, nslot0, nslot1, t_blk, reload, rd0, L0, mc0,
                                           fl0, cred, iss0, q_frac, n, din, w_in0, own, atb, n0, tl)
        if q is not None:
            q.T_of = None
        C_end = [C_last] * nb
        exp0 = exp1 = 0.0
    else:
        NEG = -float("inf")
        C_end = [0.0] * nb
        Cs_end = [0.0] * nb  # the sender core's own compute (its copy is local once the multicast has left)
        risc0 = stream0 = r1 = 0.0
        rd_end0 = {}
        exp0 = exp1 = 0.0
        A0 = B0_ = 0.0
        A_prev = 0.0  # the receivers' valid of the previous block (kernel start for block 0)
        win = []  # the strip reads' channel windows [t1, end] of the blocks so far (N15: in0 pages wait behind them)
        crw = []  # the receivers' credit atomics at the sender's NIU [first, last landed] per block (N15)
        a_cred = max(0, n - 1) * _noc.ATOM_TGT / fk
        r_land = n0 * _noc.flits(atb) / fk  # the block's responses into the sender: one flit per cycle

        def in0_read(t, stream0, kk):
            """block kk's in0 pages issued from t: done = first response + the issue loop (N15:) + the strip door's
            committed bursts at the page's channel when a strip window is open as the pages arrive (in0_door_wait); then
            the sender's NIU takes the responses and the receivers' credit atomics one at a time: the atomics that land
            after the first response (ATOM_TGT each) push the block's end to first response + its flits + that work."""
            done = max(t + L0, stream0) + rd0
            if din and w_in0:
                t_last = done - L0 / 2  # the last pages reach their doors about half a round trip before they land
                if any(a <= t_last <= b for a, b in win[-3:]):
                    done += w_in0
            r0 = done - rd0
            busy = sum(min(a_cred, max(0.0, a1 - max(a0, r0))) for a0, a1 in crw[-2:])
            return max(done, r0 + r_land + busy)

        for k in range(nb):
            slot_free = C_end[k - nslot0] if k >= nslot0 else NEG
            ready = max(A_prev, slot_free) + cred  # every receiver's credit for block k has landed
            Cown = Cs_end if own else C_end
            own_free = Cown[k - nslot0] if k >= nslot0 else NEG
            t = max(risc0, own_free)
            crw.append((ready - a_cred, ready))
            # block k's strip window (its readers issue once their slot frees, after their previous block's barrier)
            s1k = C_end[k - nslot1] if k >= nslot1 else NEG
            t1k = max(r1, s1k)
            win.append((t1k, max(t1k + L1 + rd1c, t1k + rd1ch)))
            if k not in rd_end0:
                done = in0_read(t, stream0, k)
                stream0 = rd_end0[k] = done
                t = max(t + iss0, done - q_frac * rd0)
            slow = 1.0
            nxt = k + 1 - nslot0
            if nslot0 > 2 and k + 1 < nb and (Cown[nxt] if 0 <= nxt < k else (NEG if nxt < 0 else float("inf"))) <= t:
                done = in0_read(t, stream0, k + 1)
                stream0 = rd_end0[k + 1] = done
                t = max(t + iss0, done - q_frac * rd0)
                slow = C["MC_RESP_SLOW"]
            t = max(t, rd_end0[k], ready)
            t += mc0 * slow
            A_own = t
            A = t + fl0
            A_prev = A
            risc0 = t
            # in1 of a core: block k's reads when its slot is free, after the previous block's barrier
            slot1 = C_end[k - nslot1] if k >= nslot1 else NEG
            door_bound = r1 >= slot1  # the reader re-issues on its own landing, not on a freed slot: its door is the pace
            t1 = max(r1, slot1)
            r1 = max(t1 + L1 + rd1c, t1 + rd1ch, t1 + iss1)
            # with 3 slots the reader issues block k + 1's reads (once its slot, block k - 2's, is free) BEFORE it pushes
            # block k: compute gets block k one issue later (p04t03, attn_70b_tp4 M=64 rows ibw 32: 3 slots 44.7 / 46.8 us
            # vs 2 slots 43.0 / 45.4, L1 / DRAM; the slowest core's in1 waits 1.4k -> 15.3k cycles; no difference at ibw <= 16)
            # N12: with 3+ slots the door's last-merging reader lands block k late by `steal` (served after the other
            # readers' next block) when the door paces the readers; a slot-paced door idles each block and serves it last
            # but in time
            r1s = r1 + (steal if k > 0 and door_bound else 0.0)
            b1 = r1s
            if nslot1 > 2 and k + 1 < nb:
                nxt = k + 1 - nslot1
                b1 = max(r1s, C_end[nxt] if nxt >= 0 else NEG) + iss1
            prev = C_end[k - 1] if k > 0 else 0.0
            start = max(prev, A, b1)
            if k > 0 and start > prev:
                if A >= b1:
                    exp0 += start - prev
                else:
                    exp1 += start - prev
            if k == 0:
                A0, B0_ = A, b1
            tail = reload if k == nb - 1 else 0.0
            C_end[k] = start + t_blk + tail
            Cs_end[k] = max(Cs_end[k - 1] if k > 0 else 0.0, A_own, b1) + t_blk + tail
            if tl is not None:
                tl.append(dict(k=k, A=A, b1=b1, r1=r1, start=start, C_end=C_end[k]))

    # ---- output
    span, wr = span_of(C_end[-1], r1)
    if tl is not None:
        tl.append(dict(k="out", wr=wr, span=span))

    # ---- TDP activity: compute busy cycles + DRAM bytes + NoC-only bytes
    if il:
        # NTP (ACT-1 as far as il needs it, DESIGN.md 2.30): power per busy cycle by FPU duty (ACT's form and table,
        # 2.28). Every cycle at the probe's power over-predicts the il cores' power: measured clocks (exabox 266863,
        # p01t06 d0 / d1, the op's own RISC-V wall clock over host time) M128 pcn 2 amm ibw 5 / 8 / 16 1.326 / 1.329 /
        # 1.335 GHz (d0), priced 1.242 / 1.260 / 1.283 with the old form; the per-block cycles (c_blk + C_NOCW, 22 % of
        # the busy cycles at ibw 5) counted at the FPU's power made the shallow blocks the most throttled
        per_core = Mt * pcn * Kt * cyc + nb * (cblk + C["C_NOCW"]) + rl_cyc
        busy = n * per_core * C2.duty_k(dtype, fid, 16 * C2.PHASES[fid] * Mt * pcn * Kt / per_core, il=True)
    else:
        busy = n * (Mt * pcn * Kt * cyc + nb * (cblk + C["C_NOCW"]) + rl_cyc)
        busy *= C2.power_ratio(dtype, fid, sh, sw)
    A_b, W_b, O_b = Mt * Kt * atb, Kt * Nt * w_tb, Mt * Nt * 2048 * osc
    busy += C["DRAM_CYC_PER_B"] * (W_b + (A_b if din else 0) + (O_b if dout else 0))
    busy += C["NOC_CYC_PER_B"] * (A_b + (0 if din else A_b) + (0 if dout else O_b))
    terms = dict(f=f, cores=n, nb=nb, fill=max(A0, B0_), compute=nb * t_blk, reload=reload, blk_c=t_blk,
                 blk_in0_rd=rd0, blk_in0_mc=mc0 + fl0, blk_in1_rd=rd1 + L1, exp_in0=exp0, exp_in1=exp1, out_w=w,
                 out_tail=span - C_end[-1], cyc=cyc, busy=busy)
    return span, terms



# ------------------------------------------------------------------------------------------------ NTP: the il read
# NTP (DESIGN.md 2.30): the in-place interleaved weight's read (every core reads every bank tile by tile through the
# weight's TensorAccessor, request VC 1 for every door, a barrier per K block), priced as the readers' row groups served
# by the measured request-merge rule, coupled to the in0 chain and every group's compute as simulate couples one core.
# Measured (exabox 266622, p01t06 dies 0 / 1, `fp_model/ntp/`): a backed-up request merge serves its waiting (input
# port, request-VC class) streams in round robin, one request each (column 0: a row against the traffic from the north
# 1 : 1; column 9: a row's readers west of x 9 and those that wrapped round the torus are two classes, 2 : 1), equal per
# reader inside a stream, compounding per merge from the door outward; when everything in flight fits below the first
# merge (the door's reads + one 16-flit buffer per router of the column below it), the door serves in arrival order.
# With one request VC for every door a door column's four doors share one FIFO per (input, class): the column is one
# server of 4 r, r = min(door, link payload / f_L) per bank (DESIGN 2.29: f_L the busiest response link's load in bank
# streams). The block landing of a group = its last request through the column's queue + half the round trip.
# INT2 (DESIGN 2.32 / 2.33): the door rate, the door's accepted reads and the door column's head-of-line fraction are
# _noc.CH_GBPS / _noc.DOOR_RD / _noc.door_hol_frac (one door model for the 1D il read and the 2D strip read)
IL_RT = 437.0         # unloaded request round trip, cycles [M] DRM 263451
IL_ISS0, IL_ISS = 108.0, 40.5  # the il reader's issue: per block, per request (cycles) [M] HRV job G
IL_BUF = 16           # flits per router input VC buffer (one request = one flit) [B] ttsim / NTP 266622
IL_DT = 8.0           # time step of the read's fluid (cycles), for reads up to IL_T_REF cycles; longer reads step
IL_T_REF = 100000.0   # IL_DT x ceil(read bound / IL_T_REF) (numerics only: il_q27's read keeps 8; the 62080-column
#                       head's ~1.1 M-cycle read steps 96, its plan 190 s -> ~15 s on the device)
IL_GX, IL_GY = 17, 12
# IBW (DESIGN.md 2.33): a program's cores start their kernels over IL_SKEW cycles after the go (the dispatch's launch
# spread, fixed by the core's physical column: 725-742 cycles over 32 or 64 readers on two Galaxy chips and three QB2
# dies, every run [M] IBW 267265, NTP 267045). The readers of a door therefore start, and keep, distinct phases: a door
# serves one request at a time and each reader restarts on its own landing, so a door works through every reader's
# turnover (round trip + the block's first issue) while the others' requests wait. The read's fluid shares a door
# column between groups in proportion, which, with every group starting at t 0, ends every group's block at one instant
# and idles every door for the turnover each block (tra_m32 ibw 8: 8 x ~570 cycles). Each row group is split into
# IL_NPH phase classes starting at IL_SKEW p / (IL_NPH - 1) with 1 / IL_NPH of its requests (a power of two: exact
# scaling); the in0 sender's core is the middle class; block 0's in0 waits for the last receiver's launch.
IL_SKEW = 740.0
IL_NPH = 4


def il_enabled():
    from . import _debug
    return _debug.get("1D_ILQ") != "0"


def il_req_enabled():
    """IBW round 11 (DESIGN.md 2.33, §4 IBW-1 rounds 9-11): choose() refines the 1D il candidates with the request-level
    read (_il_req); debug hook 1D_ILR=0: the fluid il price only (A / B)"""
    from . import _debug
    return _debug.get("1D_ILR") != "0"


class _IlReqCtx:
    """one request-level run (_il_req_run): simulate sets T_of (the output tail and the period / dispatch floor: T (us)
    as a non-decreasing function of the last block's compute end); _simulate_il abandons the run once a hard lower bound
    on T passes limit(); bound_only: it computes the read's whole-run capacity bound on T only (lb)"""

    def __init__(self, best=None, tie=1.0, lim=float("inf"), bound_only=False):
        self.best = best  # [the walk's best T (us)]; None: never abandoned
        self.tie, self.lim, self.bound_only = tie, lim, bound_only
        self.disp_bin = 0.0
        self.aborted = False
        self.lb = 0.0
        self.T_of = None

    def limit(self):
        return min(self.best[0] * self.tie, self.lim) if self.best is not None else float("inf")


_ILR = [None]  # the context of the request-level run in progress (None: the fluid il price)


def _il_path0(s, d):
    x, y = s
    p = []
    while x != d[0]:
        nx = (x + 1) % IL_GX
        p.append(((x, y), (nx, y)))
        x = nx
    while y != d[1]:
        ny = (y + 1) % IL_GY
        p.append(((x, y), (x, ny)))
        y = ny
    return p


@lru_cache(maxsize=4096)
def il_readers(geo, Nt, pcn, w_tb):
    """((phys x, phys y, n0, ncols) per reader, index of the in0 sender's reader or -1) of the blind 1D layout"""
    from ._cost_bands import EP_NOC0  # noqa: F401
    g = _geometry(geo)
    lay = layout(geo, Nt, pcn, w_tb, ((0, Nt, 0),), "blind", True)
    rd = []
    snd = -1
    for i, c in enumerate(lay[0]):
        n0 = i * pcn
        px, py = g.phys[tuple(c)]
        rd.append((px, py, n0, min(Nt, n0 + pcn) - n0))
        if tuple(c) == tuple(lay[1]):
            snd = i
    return tuple(rd), snd


@lru_cache(maxsize=4096)
def il_link_load(geo, Nt, pcn, w_tb, Kt):
    """f_L: the busiest NoC0 response link's load in bank streams (every (reader, bank) flow at one rate)"""
    from ._cost_bands import EP_NOC0
    rd, _ = il_readers(geo, Nt, pcn, w_tb)
    tot = [0] * 8
    cnt = []
    for px, py, n0, nc in rd:
        c = [0] * 8
        for k in range(Kt):
            for n in range(n0, n0 + nc):
                c[(k * Nt + n) % 8] += 1
        cnt.append(c)
        for b in range(8):
            tot[b] += c[b]
    load = {}
    for (px, py, n0, nc), c in zip(rd, cnt):
        for b in range(8):
            if c[b]:
                for l in _il_path0(EP_NOC0[b], (px, py)):
                    load[l] = load.get(l, 0.0) + c[b] / tot[b]
    return max(load.values())


def il_rate(geo, Nt, pcn, w_tb, Kt, f):
    """bytes per AICLK cycle per bank: min(the door behind its column's request FIFO (four doors a column: the
    head-of-line fraction _noc.door_hol_frac(4)), the busiest response link's payload / f_L)"""
    from . import _noc
    return min(_noc.CH_GBPS / f * _noc.door_hol_frac(4), (w_tb / (w_tb // 64 + 1)) / il_link_load(geo, Nt, pcn, w_tb, Kt))


@lru_cache(maxsize=1024)
def _il_groups(geo, Nt, pcn, w_tb, Kt, ibw):
    """Row groups (y, side of x 9), readers per group, the in0 sender's group, and per group per K block the requests
    per door column arriving j requests after its block start (every reader issues its j-th request together)."""
    rd, snd = il_readers(geo, Nt, pcn, w_tb)
    keys = sorted({(py, 1 if px > 9 else 0) for px, py, _, _ in rd})
    gi = {k: i for i, k in enumerate(keys)}
    G = len(keys)
    nrd = [0] * G
    nreq = [0] * G
    for px, py, n0, nc in rd:
        g = gi[(py, 1 if px > 9 else 0)]
        nrd[g] += 1
        nreq[g] = max(nreq[g], ibw * nc)
    nb = Kt // ibw
    arr = []  # arr[g][k] = (counts column 0 per j, counts column 9 per j)
    for g in range(G):
        arr.append([([0] * nreq[g], [0] * nreq[g]) for _ in range(nb)])
    for px, py, n0, nc in rd:
        g = gi[(py, 1 if px > 9 else 0)]
        for k in range(nb):
            a0, a1 = arr[g][k]
            j = 0
            for h in range(ibw):
                base = (k * ibw + h) * Nt + n0
                for w in range(nc):
                    if (base + w) % 8 < 4:
                        a0[j] += 1
                    else:
                        a1[j] += 1
                    j += 1
    sg = gi[(rd[snd][1], 1 if rd[snd][0] > 9 else 0)] if snd >= 0 else G - 1
    # IBW: IL_NPH launch-phase classes per row group (consecutive: a stream's groups stay adjacent)
    P_ = IL_NPH
    sc = 1.0 / P_
    keys2, nrd2, nreq2, arr2, ph2 = [], [], [], [], []
    for g in range(G):
        for p in range(P_):
            keys2.append(keys[g])
            nrd2.append(nrd[g])
            nreq2.append(nreq[g])
            arr2.append([([v * sc for v in a0], [v * sc for v in a1]) for a0, a1 in arr[g]])
            ph2.append(IL_SKEW * p / (P_ - 1))
    return tuple(keys2), tuple(nrd2), tuple(nreq2), arr2, sg * P_ + P_ // 2, tuple(ph2)


def il_coupled(geo, Nt, pcn, w_tb, Kt, ibw, R, gate_fn):
    """The read's fluid, block by block per group: arrivals (issue), the two door-column servers (4 R each: a queue of
    C = _noc.DOOR_RD x 4 + IL_BUF x hops below the first merge, filled by the merge rule), landings. gate_fn(g, k, land)
    -> the earliest start of group g's block k (None: not known yet). -> land[g][k] (cycles), the group keys."""
    import collections
    from . import _noc
    keys, nrd, nreq, arr, sg, ph = _il_groups(geo, Nt, pcn, w_tb, Kt, ibw)
    G = len(keys)
    nb = Kt // ibw
    Rs = 4.0 * R
    dt = IL_DT * max(1, math.ceil(Kt * Nt * w_tb / 8.0 / R / IL_T_REF))
    blk = [0] * G
    start = list(ph)  # IBW: each phase class starts at its launch
    ptr = [0] * G
    started = [True] * G
    done = [False] * G
    pend = [[0.0, 0.0] for _ in range(G)]
    left = [float(sum(arr[g][0][0]) + sum(arr[g][0][1])) for g in range(G)]
    fifo = [collections.deque(), collections.deque()]
    occ = [0.0, 0.0]
    land = [[None] * nb for _ in range(G)]
    wait = [0.0] * G
    t = 0.0
    ndone = 0
    yd = 11  # both columns' binding doors are in row 11 (EP_NOC0[0] / [4])
    while ndone < G:
        for g in range(G):
            if done[g] or not started[g]:
                continue
            a0, a1 = arr[g][blk[g]]
            while ptr[g] < nreq[g] and start[g] + IL_ISS0 + IL_ISS * (ptr[g] + 1) + IL_RT / 2 <= t:
                pend[g][0] += a0[ptr[g]]
                pend[g][1] += a1[ptr[g]]
                ptr[g] += 1
        for s in (0, 1):
            out = Rs * dt / w_tb
            q = fifo[s]
            while out > 1e-12 and q:
                g, a = q[0]
                d = a if a < out else out
                left[g] -= d
                out -= d
                occ[s] -= d
                if a - d <= 1e-12:
                    q.popleft()
                else:
                    q[0][1] = a - d
            # streams: column 0 one per row, column 9 one per (row, side)
            streams = []
            for g in range(G):
                if pend[g][s] > 1e-9:
                    y, sd = keys[g]
                    sk = (y, sd if s == 1 else 0)
                    if streams and streams[-1][0] == sk:
                        streams[-1][1].append(g)
                    else:
                        streams.append((sk, [g]))
            if not streams:
                continue
            streams.sort(key=lambda e: ((yd - e[0][0]) % IL_GY, e[0][1]))
            C_ = _noc.DOOR_RD * 4 + IL_BUF * ((yd - streams[0][0][0]) % IL_GY)
            space = C_ - occ[s]
            if space <= 1e-12:
                continue
            npend = 0.0
            for _, gs in streams:
                for g in gs:
                    npend += pend[g][s]
            mv = []
            if npend <= space:
                for _, gs in streams:
                    for g in gs:
                        mv.append((g, pend[g][s]))
            else:
                avail = space
                i = 0
                while i < len(streams):
                    y = streams[i][0][0]
                    j = i
                    while j < len(streams) and streams[j][0][0] == y:
                        j += 1
                    ins = []
                    for e in streams[i:j]:
                        tp = 0.0
                        for g in e[1]:
                            tp += pend[g][s]
                        ins.append(tp)
                    north = 0.0
                    for e in streams[j:]:
                        for g in e[1]:
                            north += pend[g][s]
                    if j < len(streams):
                        ins.append(north)
                    a = [0.0] * len(ins)
                    act = list(range(len(ins)))
                    lft = avail
                    while act:
                        sh = lft / len(act)
                        sat = [k for k in act if ins[k] <= sh]
                        if not sat:
                            for k in act:
                                a[k] = sh
                            break
                        for k in sat:
                            a[k] = ins[k]
                            lft -= ins[k]
                        act = [k for k in act if ins[k] > sh]
                    for m, e in enumerate(streams[i:j]):
                        tp = ins[m]
                        for g in e[1]:
                            mv.append((g, a[m] * pend[g][s] / tp))
                    if j >= len(streams):
                        break
                    avail = a[-1]
                    i = j
            for g, m in mv:
                if m > 1e-12:
                    pend[g][s] -= m
                    occ[s] += m
                    q.append([g, m])
        t += dt
        for g in range(G):
            if done[g] or not started[g]:
                continue
            if left[g] <= 1e-6 and ptr[g] >= nreq[g]:
                k = blk[g]
                land[g][k] = t + IL_RT / 2
                if k + 1 >= nb:
                    done[g] = True
                    ndone += 1
                    continue
                blk[g] = k + 1
                started[g] = False
                wait[g] = land[g][k]
        for g in range(G):
            if done[g] or started[g]:
                continue
            k = blk[g]
            ready = wait[g]
            c = gate_fn(g, k, land)
            if c is None:
                continue
            ready = ready if ready > c else c
            if t >= ready:
                started[g] = True
                start[g] = ready if ready > t - dt else t - dt
                ptr[g] = 0
                left[g] = float(sum(arr[g][k][0]) + sum(arr[g][k][1]))
        if t > 1e8:
            raise RuntimeError("il read: no progress")
    return land, keys, nrd, sg


def _simulate_il(Mt, Kt, Nt, w_tb, cfg, f, nb, nslot0, nslot1, t_blk, reload, rd0, L0, mc0, fl0, cred, iss0, q_frac,
                 n, din, w_in0, own, atb, n0, tl):
    """simulate's block loop for the in-place interleaved weight (NTP): the in0 sender exactly as simulate's (credits,
    its DRAM read with the one-block prefetch at 3+ slots, the multicast, the flag; its own core's slots), every row
    group's compute (block k once its in1 and the in0 flag have landed and its block k - 1 is done) and the groups'
    reads by il_coupled (block k once its own block k - nslot1 is computed). Times in cycles inside, us out.
    -> (C_last us, last landing us, A0 us, B0 us, exp0 us, exp1 us)."""
    from . import _noc
    fk = f * 1e3
    cy = lambda us: us * fk  # noqa: E731
    t_blk_c, reload_c = cy(t_blk), cy(reload)
    rd0_c, L0_c, mc0_c, fl0_c, cred_c, iss0_c = cy(rd0), cy(L0), cy(mc0), cy(fl0), cy(cred), cy(iss0)
    w_in0_c = cy(w_in0) if din else 0.0
    a_cred_c = max(0, n - 1) * _noc.ATOM_TGT
    r_land_c = n0 * _noc.flits(atb)
    slow_mc = C["MC_RESP_SLOW"]
    R = il_rate(cfg["geo"], Nt, cfg["pcn"], w_tb, Kt, f)
    NEG = -float("inf")
    keys, nrd, nreq, arr, sg, ph = _il_groups(cfg["geo"], Nt, cfg["pcn"], w_tb, Kt, cfg["ibw"])
    # IBW: the sender's core starts at its launch phase; block 0's credits come as the receivers launch: the last one
    # leaves IL_SKEW after the first (one receiver's credit after it: cred less the other n - 2 serialized atomics)
    S = dict(A={}, Aown={}, risc0=ph[sg], stream0=ph[sg], rd_end0={}, crw=[], Aprev=0.0, Cs={}, C=None, nxt=None)
    cred1_c = cred_c - _noc.ATOM_TGT * max(0, n - 2)
    G = len(keys)
    C_ = [[None] * nb for _ in range(G)]
    S["C"] = C_
    nxt = [0] * G  # next block whose compute end is unknown, per group

    def in0_read(t):
        done = max(t + L0_c, S["stream0"]) + rd0_c + w_in0_c  # the il read keeps every door streaming
        r0 = done - rd0_c
        busy = 0.0
        for a0, a1 in S["crw"][-2:]:
            busy += min(a_cred_c, max(0.0, a1 - max(a0, r0)))
        return max(done, r0 + r_land_c + busy)

    def A_of(k):
        if k in S["A"]:
            return S["A"][k]
        if k >= nslot0:
            slot_free = NEG
            for g in range(G):
                v = C_[g][k - nslot0]
                if v is None:
                    return None
                slot_free = v if v > slot_free else slot_free
            own_free = S["Cs"].get(k - nslot0) if own else slot_free
            if own_free is None:
                return None
        else:
            slot_free = own_free = NEG
        ready = max(S["Aprev"], slot_free) + cred_c
        if k == 0:
            ready = max(ready, IL_SKEW + cred1_c)
        t = max(S["risc0"], own_free)
        S["crw"].append((ready - a_cred_c, ready))
        if k not in S["rd_end0"]:
            done = in0_read(t)
            S["stream0"] = S["rd_end0"][k] = done
            t = max(t + iss0_c, done - q_frac * rd0_c)
        slow = 1.0
        kn = k + 1 - nslot0
        if nslot0 > 2 and k + 1 < nb:
            if kn < 0:
                cn = NEG
            elif own:
                cn = S["Cs"].get(kn)
            else:
                cn = NEG
                for g in range(G):
                    v = C_[g][kn]
                    if v is None:
                        cn = None
                        break
                    cn = v if v > cn else cn
            if cn is not None and cn <= t:
                done = in0_read(t)
                S["stream0"] = S["rd_end0"][k + 1] = done
                t = max(t + iss0_c, done - q_frac * rd0_c)
                slow = slow_mc
        t = max(t, S["rd_end0"][k], ready)
        t += mc0_c * slow
        A = t + fl0_c
        S["Aprev"] = A
        S["risc0"] = t
        S["A"][k] = A
        S["Aown"][k] = t
        return A

    def advance(land):
        """every group's compute as far as its landings and the in0 flags allow, in block order (A_of in order)"""
        prog = True
        while prog:
            prog = False
            for g in range(G):
                k = nxt[g]
                if k >= nb or land[g][k] is None:
                    continue
                if k > len(S["A"]):
                    continue
                if k == len(S["A"]):
                    if A_of(k) is None:
                        continue
                A = S["A"][k]
                prev = C_[g][k - 1] if k > 0 else 0.0
                tail = reload_c if k == nb - 1 else 0.0
                C_[g][k] = max(prev, A, land[g][k]) + t_blk_c + tail
                if g == sg:
                    S["Cs"][k] = max(S["Cs"].get(k - 1, 0.0), S["Aown"][k], land[g][k]) + t_blk_c + tail
                nxt[g] = k + 1
                prog = True

    def gate(g, k, land):
        advance(land)
        if k < nslot1:
            return 0.0
        return C_[g][k - nslot1]

    q = _ILR[0]
    if q is not None:  # IBW round 11: the request-level read (_il_req) in place of il_coupled, same coupled loop
        from . import _il_req
        Sm = _il_req.Sim(il_readers(cfg["geo"], Nt, cfg["pcn"], w_tb)[0], keys, ph, Kt, Nt, cfg["ibw"], w_tb, f,
                         _noc.CH_GBPS, IL_RT, IL_ISS0, IL_ISS, _noc.DOOR_RD, IL_BUF, IL_NPH)
        land = Sm.land
        if q.bound_only:  # the whole-run capacity bound: the read's (every door, every response link) + one block;
            # the compute chain
            q.lb = q.T_of(max(Sm.read_bound(0.0) + t_blk_c, nb * t_blk_c + reload_c) / fk)
            q.aborted = True
            return 0.0, 0.0, 0.0, 0.0
        Sm.gate_fn = lambda g, k: gate(g, k, land)
        if q.best is not None:
            def abort(t):
                """a hard bound on C_last from the state at t (cycles): the read's last response (no read leaves its
                channel, no response crosses a link, faster) + one block; every group's known compute + its remaining
                blocks"""
                advance(land)
                lb = Sm.read_bound(t) + t_blk_c
                for g in range(G):
                    k = nxt[g]
                    if k >= nb:
                        lb = max(lb, C_[g][nb - 1])
                        continue
                    base = C_[g][k - 1] if k > 0 else 0.0
                    if land[g][k] is None:  # its block k has not landed: it lands after now
                        base = max(base, t)
                    lb = max(lb, base + (nb - k) * t_blk_c + reload_c)
                return q.T_of(lb / fk) > q.limit()
            Sm.abort_fn = abort
        if not Sm.run():  # abandoned (or no progress: priced out)
            q.aborted = True
            return 0.0, 0.0, 0.0, 0.0
    else:
        land, keys, nrd, sg = il_coupled(cfg["geo"], Nt, cfg["pcn"], w_tb, Kt, cfg["ibw"], R, gate)
    advance(land)
    C_last = NEG
    last = NEG
    for g in range(G):
        C_last = C_[g][nb - 1] if C_[g][nb - 1] > C_last else C_last
        last = land[g][nb - 1] if land[g][nb - 1] > last else last
    A0 = S["A"][0]
    B0 = max(land[g][0] for g in range(G))
    if tl is not None:
        for k in range(nb):
            tl.append(dict(k=k, A=S["A"][k] / fk, b1=max(land[g][k] for g in range(G)) / fk,
                           C_end=max(C_[g][k] for g in range(G)) / fk))
    return C_last / fk, last / fk, A0 / fk, B0 / fk


# TRC (2026-11-27; was N16's fit T_REPLAY_CYC 6455 + T_KRANGE_CYC 536 per kernel range). What a traced call costs
# beyond its in-replay period, from tt-metal's dispatch path (C2.dispatch_cyc / C2.replay_cyc, DESIGN.md 2.18 TRC):
# each launch's dispatch (one multicast + barrier round trip per config destination and per kernel-group rectangle,
# plus the binaries when they are not resident in the 69 KB kernel-config ring) runs while the previous program runs;
# only the first program of a replay is written serially, after the replay's reset handshake, with its binaries
# (E = C2.replay_cyc). E is paid once per replay: in a model's trace (hundreds of different ops per replay) it is
# negligible per call, and a call measured among other ops (6 other programs per cycle, binaries re-sent every cycle)
# costs its in-replay period P + 0..0.5 us at every mode and M (fp_model/trc/out/c1). So the planner prices the
# model-like context: no replay share in t_us; the contract's 10-call protocol adds E / TRACE_CALLS, reported as
# terms["replay10"]. FLR (2026-12-08): the period's floor is the dispatch WITH binaries, terms["disp_bin"]: in a model's
# trace a program's binaries are not resident (the 69 KB kernel-config ring holds a few programs; a layer has more), so
# each call's dispatch re-sends them, serially on dispatch_d, while the previous program runs; next to programs of its
# own length a call cannot start faster than its dispatcher writes it (was terms["disp"], cached binaries: the 10-call
# protocol's in-replay context). Binds for 1D rows below ~14.5 us, near ~7.2 us at 1.35 GHz (DESIGN.md 2.27 FLR).
TRACE_CALLS = 10


def n_rects(cores):
    """Rectangles _hw.rects_crs makes of these logical cores (x-runs per row, then stacked identical runs)."""
    rows = {}
    for x, y in set(cores):
        rows.setdefault(y, []).append(x)
    boxes = []
    for y, xs in sorted(rows.items()):
        xs = sorted(xs)
        runs, a = [], xs[0]
        for p, q in zip(xs, xs[1:] + [None]):
            if q != p + 1:
                runs.append((a, p))
                a = q
        for x0, x1 in runs:
            for bx in boxes:
                if bx[0] == x0 and bx[1] == x1 and bx[3] == y - 1:
                    bx[3] = y
                    break
            else:
                boxes.append([x0, x1, y, y])
    return len(boxes)


@lru_cache(maxsize=4096)
def kernel_ranges(geo, Nt, pcn, w_tb, segs, place, corner):
    """Kernel ranges of program_1d: the sender's kernel (1), the in1 and compute kernels on the workers, the in0
    receiver kernel on the workers but the sender."""
    lay = layout(geo, Nt, pcn, w_tb, segs, place, corner)
    holder, snd = list(lay[0]), lay[1]
    return 1 + 2 * n_rects(holder) + n_rects([c for c in holder if c != snd])


@lru_cache(maxsize=4096)
def dispatch_rects(geo, Nt, pcn, w_tb, segs, place, corner):
    """(config destination rectangles, kernel-group rectangles) of program_1d: kernel groups = the sender core
    {in0 sender, in1, compute} and the other workers {in1, in0 receiver, compute} (their rectangles); the CBs and
    semaphores sit on the bounding box, one more config destination."""
    lay = layout(geo, Nt, pcn, w_tb, segs, place, corner)
    holder, snd = list(lay[0]), lay[1]
    n_kg = 1 + n_rects([c for c in holder if c != snd])
    return n_kg + 1, n_kg


def dispatch_terms(cfg, Nt, w_tb, segs, f):
    """TRC terms (us at AICLK f): disp = in-replay dispatch (binaries cached), disp_bin = with binaries, replay10 = the
    replay boundary's share per call in the contract's TRACE_CALLS-call trace. Empty for a config without a core
    geometry (tt_cfg: tt-metal's own program)."""
    if "geo" not in cfg or segs is None:
        return {}
    n_cfg, n_kg = dispatch_rects(cfg["geo"], Nt, cfg["pcn"], w_tb, tuple(segs), cfg.get("place", "blind"),
                                 cfg.get("corner", True))
    fk = f * 1e3
    return dict(disp=C2.dispatch_cyc(n_cfg, n_kg) / fk, disp_bin=C2.dispatch_cyc(n_cfg, n_kg, True) / fk,
                replay10=C2.replay_cyc(n_cfg, n_kg) / fk / TRACE_CALLS, n_kg=n_kg)


def estimate(Mt, Kt, Nt, dtype, fid, cfg, io="dram", w_tb=None, segs=None, f_lo=None, act_cyc=0.0):
    """(t_us, terms) of one 1D program: kernel span + per-op overhead, AICLK self-consistent with the TDP contour."""
    w_tb = w_tb or C2.TB[dtype]
    segs = segs or C2.strip_segments(Nt)

    def run(f):
        span, tm = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, segs, act_cyc)
        tm.update(dispatch_terms(cfg, Nt, w_tb, segs, f))
        return max(C2.period(span, tm["cores"]), tm.get("disp_bin", 0.0)), tm  # FLR: the floor is the dispatch with binaries

    d16 = bool(cfg.get("dst16"))  # ISR-7: a bf16 Dst's own contour (_cost2d.clock)
    f, T, tm = C2.solve_clock(run, lambda T, tm, f: C2.clock(dtype, fid, tm["busy"] / (T * 1e3), d16), f_lo=f_lo)
    return T, tm


def _il_req_run(Mt, Kt, Nt, dtype, fid, cfg, io, w_tb, segs, f, act_cyc, q):
    """estimate's run(f) with the request-level read under context q: (T, terms), None when abandoned (q.aborted)"""
    dt = dispatch_terms(cfg, Nt, w_tb, segs, f)
    q.disp_bin = dt.get("disp_bin", 0.0)
    q.aborted = False
    prev = _ILR[0]
    _ILR[0] = q
    try:
        span, tm = simulate(Mt, Kt, Nt, w_tb, fid, cfg, io, f, dtype, segs, act_cyc)
    finally:
        _ILR[0] = prev
    if q.aborted:
        return None
    tm.update(dt)
    per = C2.period(span, tm["cores"])
    return (q.disp_bin if q.disp_bin > per else per), tm


def estimate_req(Mt, Kt, Nt, dtype, fid, cfg, io, w_tb, segs, f, act_cyc=0.0, best=None, tie=1.0, lim=float("inf")):
    """IBW round 11: a 1D in-place il config priced with the request-level read (_il_req) at clock f: (T us, terms);
    None when the il price does not apply, or when abandoned (best: [the walk's best T]: abandoned once a hard bound on
    T passes min(best x tie, lim))"""
    if not (cfg.get("w_interleaved") and "geo" in cfg and il_enabled()):
        return None
    return _il_req_run(Mt, Kt, Nt, dtype, fid, cfg, io, w_tb, segs, f, act_cyc, _IlReqCtx(best, tie, lim))


def req_bound(Mt, Kt, Nt, dtype, fid, cfg, io, w_tb, segs, f, act_cyc=0.0):
    """IBW round 11: estimate_req's whole-run capacity bound on T at clock f (every door's reads x its channel read time,
    the busiest response link's packets x FL, + one block; the compute chain; through the output tail and floors)"""
    if not (cfg.get("w_interleaved") and "geo" in cfg and il_enabled()):
        return 0.0
    q = _IlReqCtx(bound_only=True)
    _il_req_run(Mt, Kt, Nt, dtype, fid, cfg, io, w_tb, segs, f, act_cyc, q)
    return q.lb


def _il_req_refine(Mt, Kt, Nt, dtype, fid, io, w_tb, segs, act_cyc, ils, seed, lim, tie):
    """IBW round 11 (C++ cost1d il_req_refine, multithreaded there). The 1D il candidates (in lower_bound order) priced
    with the request-level read at their own clocks: phase 1 each one's fluid estimate (its solved clock: the single
    stage; T is not monotone in the clock, so no bound from F_MAX) and its whole-run capacity bound on T there (req_bound);
    phase 2 best-first by that bound, every run abandoned once its hard bound on T passes min(best x tie, lim) (best: the
    walk's least T, from seed), the walk stopped once a whole-run bound does. Exact: no candidate whose T is within the
    tie of the final best (and below lim) is abandoned or skipped, so the result does not depend on the walk's order
    (the C++ threads'). -> [(i, T, terms)] of those candidates (T <= final best x tie, T < lim), in list order."""
    m = len(ils)
    fq = [estimate(Mt, Kt, Nt, dtype, fid, c, io, w_tb, segs, act_cyc=act_cyc)[1]["f"] for c in ils]
    lbq = [req_bound(Mt, Kt, Nt, dtype, fid, ils[j], io, w_tb, segs, fq[j], act_cyc) for j in range(m)]
    order = sorted(range(m), key=lambda j: lbq[j])
    best = [seed]
    res = [None] * m
    for j in order:
        if lbq[j] > min(best[0] * tie, lim):  # in bound order: every later one too
            break
        r = estimate_req(Mt, Kt, Nt, dtype, fid, ils[j], io, w_tb, segs, fq[j], act_cyc, best, tie, lim)
        if r is None:
            continue
        if r[0] < best[0]:
            best[0] = r[0]
        res[j] = r
    fin = best[0] * tie
    return [(j, r[0], r[1]) for j, r in enumerate(res) if r is not None and r[0] <= fin and r[0] < lim]


def blk_fixed_cycles(dtype, Mt, pcn, sh, sw, fid, w_tb, ibw, nb, cfg):
    """CMO (DESIGN.md 2.32): the 1D compute's cycles per K block beyond its subblocks: c_blk (the drain and restart) and,
    with L1 accumulation (nb > 2; 1D runs without AMM_FASTBLK), the partials handshake's pops beyond the drain window."""
    hs = C2.handshake_cycles(dtype, sh, sw, fid, w_tb, ibw, (Mt // sh) * (pcn // sw), bool(cfg.get("dst16"))) if nb > 2 \
        else 0.0
    return C2.c_blk(sh * sw) + hs


def lower_bound(Mt, Kt, Nt, fid, cfg, io, w_tb, dtype, segs):
    """A valid lower bound on estimate() (at F_MAX, the highest clock): the compute chain; the in0 stream (with 2 slots
    every block pays first response + read + multicast in turn) + one block; the in1 stream + one block; the writer
    after all but the last block."""
    pcn, ibw = cfg["pcn"], cfg["ibw"]
    sh, sw = cfg["sub"]
    n = cdiv(Nt, pcn)
    gx, gy = cfg.get("bbox") or bbox(n)
    nb = Kt // ibw
    din, dout = C2._io(io)
    f = C["F_MAX"]
    fk = f * 1e3
    cyc = C2.eff_pair_cycles(dtype, sh, sw, fid, w_tb, ibw, bool(cfg.get("dst16")))  # CMO (DESIGN.md 2.32)
    blk = (Mt * pcn * ibw * cyc + blk_fixed_cycles(dtype, Mt, pcn, sh, sw, fid, w_tb, ibw, nb, cfg) + C["C_NOCW"]) / fk
    comp = nb * blk + (C2.reload_cycles(Mt * pcn, bool(cfg.get("dst16"))) / fk if nb >= 2 else 0.0)
    atb = cfg.get("atb", 2048)
    B0 = Mt * ibw * atb
    if din:
        r0 = min(atb * f / in0_page_cyc(cfg), 8 * C["CH_PG_GBPS"] * C2.in0_bank_balance(Mt, Kt, ibw, nb))
        L0 = C["L_PAGE_DRAM"]
    else:
        r0 = atb * f / in0_l1_page_cyc(cfg)
        L0 = C["L_PAGE_L1"]
    rd0 = B0 / (r0 * 1e3)
    H = span_hops(gx, gy) if cfg.get("corner") else C["H_WRONG"]
    mc0 = C2.mcast_us(B0, gx * gy - 1, H, f)
    s0 = L0 + nb * rd0 if cfg["nslot0"] > 2 else nb * (L0 + rd0 + mc0)
    s0 = max(s0, nb * mc0)
    rd1c, rd1ch, _ = in1_block_us(cfg, pcn, n, Nt, ibw, w_tb, segs, f,
                                  req_us=(C["C_REQ1_ALONE"] / (f * 1e3)) if (NOC1D and C.get("IN1_CH_SHARE")) else None,
                                  lb=True)
    s1 = nb * max(C["L_RD_IN1"] + rd1c, rd1ch)
    if cfg.get("w_interleaved") and "geo" in cfg and il_enabled():
        # NTP: every bank's bytes at the read's rate bound (the door, the busiest response link), its highest at F_MAX
        s1 = Kt * Nt * w_tb / 8.0 / (il_rate(cfg["geo"], Nt, pcn, w_tb, Kt, f) * fk)
    nsub = (Mt // sh) * (pcn // sw)
    osc = cfg.get("oscale", 1.0)
    w, door_cyc = out_writer(Mt, Nt, sh * sw * osc, osc, dout, n, cfg, segs, w_tb, f)
    span = max(comp, s0 + blk, s1 + blk, (nb - 1) * blk + max(nsub * w, door_cyc) / fk)
    return max(C2.period(span, n), dispatch_terms(cfg, Nt, w_tb, segs, f).get("disp_bin", 0.0))


TIE = 5e-4


def _pref(c, w_tb=None, segs=None):
    """Model ties go to tt-metal's sender and 2 in1 slots (fewer moving parts), then to the placement whose strip reads
    leave their doors soonest through the response routes (door_fluid, N13: the route-blind channel price ties blind
    and near; gdn_inproj M=256 on p03t08 measured blind 68.84 / near 60.16 us L1, 74.94 / 64.01 DRAM), then to fewer
    cores."""
    door = 0.0
    if w_tb and segs and "geo" in c and not c.get("w_interleaved"):
        door = door_fluid(c["geo"], c["Nt"], c["pcn"], w_tb, tuple(segs), c.get("place", "blind"), c.get("corner", True),
                          DOOR_REF_BCLK, round(C2._noc.REQ_A, 2), 0)
    return (c["in0"] == "tt", c["nslot1"] == 2, -round(door), -c["n"])


_BC = {}


def choose(Mt, Kt, Nt, dtype, fid, io="dram", grid=(11, 10), budget=L1_CB_BUDGET, w_tb=None, segs=None, bound=None,
           act_cyc=0.0, **cand_kw):
    """Best (t_us, cfg, terms) over candidates() (branch and bound on lower_bound: the exhaustive pick), or None.
    bound: only configurations faster than this."""
    w_tb = w_tb or C2.TB[dtype]
    segs = segs or C2.strip_segments(Nt)
    key = (Mt, Kt, Nt, dtype, fid, io if isinstance(io, str) else tuple(io), grid, budget, w_tb, segs,
           tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in cand_kw.items())))
    cands = _BC.get(key)
    if cands is None:
        cands = sorted(((lower_bound(Mt, Kt, Nt, fid, c, io, w_tb, dtype, segs), i, c) for i, c in
                        enumerate(candidates(Mt, Kt, Nt, fid, w_tb, grid, budget, segs=segs, **cand_kw))), key=lambda p: p[:2])
        if len(_BC) > 256:
            _BC.clear()
        _BC[key] = cands
    best = None
    lim = bound if bound is not None else float("inf")
    tie = 1.0 + TIE
    # IBW round 11: the in-place il candidates are priced by the request-level read (_il_req_refine) after the others
    # (their fluid lower_bound is no bound on it); 1D_ILR=0: every candidate by the fluid price, as before
    req = il_req_enabled()
    is_il = [bool(req and c.get("w_interleaved") and "geo" in c and il_enabled()) for _, _, c in cands]
    ils = [c for (_, _, c), x in zip(cands, is_il) if x]
    for (lb, _, c), x in zip(cands, is_il):
        if x:
            continue
        if lb >= (best[0] * tie if best else lim):
            break
        t, tm = estimate(Mt, Kt, Nt, dtype, fid, c, io, w_tb, segs, act_cyc=act_cyc)
        if best is None or t < best[0] / tie or (t <= best[0] * tie and _pref(c, w_tb, segs) > _pref(best[1], w_tb, segs)):
            best = (t, c, tm)
    if ils:
        for j, t, tm in _il_req_refine(Mt, Kt, Nt, dtype, fid, io, w_tb, segs, act_cyc, ils,
                                       best[0] if best else float("inf"), lim, tie):
            c = ils[j]
            if best is None or t < best[0] / tie or (t <= best[0] * tie and _pref(c, w_tb, segs) > _pref(best[1], w_tb, segs)):
                best = (t, c, tm)
    if best is not None and best[0] >= lim:
        return None
    return best


# ------------------------------------------------------------------------------------------------ tt-metal's 1D config
def parse_tt(key):
    """'1d_in0 g11x6 ibw10 sb2x2 2 acc1' (the tuner's key) -> (grid, ibw, sub, pcn) or None."""
    p = key.split()
    if not p or p[0] != "1d_in0":
        return None
    gx, gy = (int(v) for v in p[1][1:].split("x"))
    sh, sw = (int(v) for v in p[3][2:].split("x"))
    return (gx, gy), int(p[2][3:]), (sh, sw), int(p[4])


def tt_cfg(Mt, Kt, Nt, key):
    """tt-metal's own 1D program as this model sees it: its sender (2 slots) at logical (0, 0), 2 in1 slots, the
    interleaved [K, N] weight read one tile per request."""
    grid, ibw, sub, pcn = parse_tt(key)
    n = cdiv(Nt, pcn)
    nb = Kt // ibw
    d = 2 if nb > 1 else 1
    return dict(pcn=pcn, n=n, bbox=bbox(n, grid), ibw=ibw, sub=sub, pad=False, in0="tt", corner=False, nslot0=d,
                nslot1=d, Mt=Mt, Nt=Nt, w_interleaved=True, place="blind")


# ---------------------------------------------------------------------------------------------------------- planner
def plan(w, M, io, bound=None):
    """The 1D candidate for AutoMatmulWeight w at M: Plan("1D") or None (outside Mt 2..16, nothing fits, or nothing
    under `bound`). Cached in w._plans like plan2d."""
    from ._hw import Plan, act_cycles

    Mt = cdiv(M, 32)
    if not (MT_MIN <= Mt <= MT_MAX) or w.Kt < 1:
        return None
    key = ("1D", M, tuple(io), w.cb_room, w.epi, env_key())
    if key in w._plans:
        p = w._plans[key]
        return p if (p is None or bound is None or p.t_us < bound) else None
    segs = weight_segments(w)
    # an in-place DRAM-interleaved weight is read as tt-metal reads it (tile by tile over the 8 banks, natural column
    # order, no output permutation); strip-layout and DRAM-sharded weights by strip rows
    from ._cost_bands import east_anchor_of, geometry

    kw = dict(dict(places=PLANNER_PLACES), **_cand_kw())
    kw["geo"] = (east_anchor_of(w), w.g.x, w.g.y, tuple(geometry(w).phys_x))  # the weight's die (N9: real harvest)
    kw["w_interleaved"] = getattr(w, "layout_kind", "strips") == "interleaved" and w.num_devices == 1
    from ._hw import dst_fp32
    if not dst_fp32(w, getattr(w, "odt", "bf16")):  # ISR-7: a caller's bf16 Dst (priced activity)
        kw["dst16"] = True
    r = choose(Mt, w.Kt, w.Nt, C2.TB_NAME[w.tb], w.fidelity, tuple(io), (w.g.x, w.g.y), w.cb_budget2d(), w.tb, segs,
               bound=bound, act_cyc=act_cycles(w.act), **kw, **w.epi_kw())
    if r is None:
        if bound is None:
            w._plans[key] = None
        return None
    t, cfg, tm = r
    cfg = dict(cfg, terms=dict(t_us=round(t, 2), clk=round(tm["f"], 3), fill=round(tm["fill"], 2),
                               compute=round(tm["compute"], 2), exp_in0=round(tm["exp_in0"], 2),
                               exp_in1=round(tm["exp_in1"], 2), out_tail=round(tm["out_tail"], 2)))
    p = Plan("1D", t, dict(cfg=cfg), 32, Mt, 1, 0)
    w._plans[key] = p
    return p


def env_key():
    """The experiment hooks in effect (part of every plan cache key, so they can be toggled in one process):
    _debug.key() (the debug hooks and the AMM_1D* switches, by fixed lookups instead of a scan of the environment)."""
    from . import _debug

    return _debug.key()


def _cand_kw():
    """Experiments: AMM_1D_IN0=tt|amm, AMM_1D_CORNER=0|1, AMM_1D_PLACE=blind|near, AMM_1D_IBW, AMM_1D_SUB=HxW."""
    env = os.environ.get
    kw = {}
    if env("AMM_1D_IN0") in IN0_KINDS:
        kw["in0s"] = (env("AMM_1D_IN0"),)
    if env("AMM_1D_CORNER") in ("0", "1"):
        kw["corners"] = (env("AMM_1D_CORNER") == "1",)
    if env("AMM_1D_IBW"):
        kw["ibw_only"] = int(env("AMM_1D_IBW"))
    if env("AMM_1D_PLACE") in PLACES:
        kw["places"] = (env("AMM_1D_PLACE"),)
    if env("AMM_1D_NS1"):
        kw["ns1_only"] = int(env("AMM_1D_NS1"))
    if env("AMM_1D_SUB"):
        kw["sub_only"] = tuple(int(v) for v in env("AMM_1D_SUB").split("x"))
    return kw


def strip_vcs(mode=None):
    """The 1D strip reads' static request VC per bank: wstream's rule (_cost_bands.REQ_VC, bank & 3) by default; the
    debug hook 1D_WVC=0 gives every door the default read VC (the kernel's plain noc_async_read). -> {bank: vc} or
    None (default VC)."""
    from . import _debug
    from ._cost_bands import REQ_VC

    if (mode if mode is not None else _debug.get("1D_WVC")) == "0" or not REQ_VC:
        return None
    return {b: REQ_VC(b) & 3 for b in range(8)}


def strip_vcmap(w, cfg, holder):
    """AMM_IN1_VCMAP (2 bits per bank) for program_1d, or None. A request whose route enters another door's router on a
    link that door's own requests arrive on queues behind that door's unaccepted requests when both use one VC (N9 P13,
    DESIGN.md 2.18 N9); the kernel's plain reads put every door on one VC (gdn_inproj M=256: 25 crossing pairs), bank &
    3 separates them all there. [M] exabox 234508 (p01t01): gdn_inproj M=256 bf16 1D ibw 16 DRAM / L1 85.6 / 81.4 ->
    76.8 / 74.8 us, ibw 8 77.6 -> 76.2 (L1 equal), lm_head M=256 173.2 -> 166.2, bf16_hifi4 / gdn bf8 M=256 / gdn M=128
    equal; test_automatmul_1d 82 passed with it."""
    vc = strip_vcs()
    return None if vc is None else sum((vc[b] & 3) << (2 * b) for b in range(8))


@lru_cache(maxsize=4096)
def readahead_steal(geo, Nt, pcn, w_tb, segs, place, corner):
    """N12 (DESIGN.md 2.18, item 1): an in1 CB of 3+ blocks lets a door's fast readers issue their next block while its
    last-merging reader still waits for this one. The door then serves that reader at its round-robin request-tree
    share s (_noc.rr_shares) instead of finishing it alone: of the other readers' next block it serves the part
    (1 - n s) ahead of it, n readers at the door. -> that lag in bytes at the worst door / the busiest door's block
    bytes (multiply by the busiest door's block time). [M] p03t08 attn_70b_tp4 M=64 ibw 16 (P23 stamps): door 4's
    far reader (11, 11), s = 1/8 of 4: lag behind the in0 multicast 1.1 k cycles (3 slots) vs 0 (2 slots); priced
    0.5 x 3 x 34.8 KB / 46 B/clk = 1.13 k."""
    lay = layout(geo, Nt, pcn, w_tb, segs, place, corner)
    if lay is None:
        return 0.0
    g = _geometry(geo)
    noc_ = C2._noc
    by = {}
    for i, c in enumerate(lay[0]):
        n0, n1 = i * pcn, min(Nt, (i + 1) * pcn)
        for c0, wd, b in segs:
            lo, hi = max(n0, c0), min(n1, c0 + wd)
            if lo < hi:
                by.setdefault(b, []).append((tuple(g.phys[c]), (hi - lo) * w_tb))
    if not by:
        return 0.0
    big = max(sum(x[1] for x in fl) for fl in by.values())
    worst = 0.0
    for b, fl in by.items():
        if len(fl) < 2:
            continue
        sh = noc_.rr_shares(0, [x[0] for x in fl], tuple(noc_.EP_NOC0[b]))
        j = min(range(len(fl)), key=lambda k: (sh[k], -fl[k][1]))
        worst = max(worst, max(0.0, 1.0 - len(fl) * sh[j]) * (sum(x[1] for x in fl) - fl[j][1]))
    return worst / big


def strip_hol_cyc(geo, Nt, pcn, w_tb, segs, place, corner, ibw, f, vcmode):
    """_strip_hol_cyc (f is not an input: the piece time is CH_SHARED_BCLK's; N15 keyed the cache without it, the
    clock solve called it once per clock)."""
    return _strip_hol_cyc(geo, Nt, pcn, w_tb, segs, place, corner, ibw, vcmode)


@lru_cache(maxsize=4096)
def _strip_hol_cyc(geo, Nt, pcn, w_tb, segs, place, corner, ibw, vcmode):
    """N9's request head-of-line wait (_noc.hol_waits) of the slowest strip reader, cycles per K block: every core
    issues its block's ibw requests per segment at once (outstanding ibw per flow), each door's piece time = one
    request's bytes at the channel's shared route rate (CH_SHARED_BCLK); a flow waits, for each other door it crosses on
    its own VC, behind that door's backlog beyond its accepted share. The block's barrier waits for its slowest request,
    so a core pays its largest flow wait once per block."""
    lay = layout(geo, Nt, pcn, w_tb, segs, place, corner)
    if lay is None:
        return 0.0
    g = _geometry(geo)
    noc_ = C2._noc
    vcb = strip_vcs(vcmode)
    flows, vcs, out, core_of = [], [], [], []
    piece = {}
    for i, c in enumerate(lay[0]):
        n0, n1 = i * pcn, min(Nt, (i + 1) * pcn)
        for c0, wd, b in segs:
            lo, hi = max(n0, c0), min(n1, c0 + wd)
            if lo < hi:
                d = tuple(noc_.EP_NOC0[b])
                flows.append((tuple(g.phys[c]), d))
                vcs.append(vcb[b] if vcb else 0)
                out.append(ibw)
                core_of.append(i)
                piece[d] = max(piece.get(d, 0.0), (hi - lo) * w_tb / CH_SHARED_BCLK)
    hw = noc_.hol_waits(0, flows, vcs, out, piece, merge=True)  # N10: a flow's backlog capped at its own outstanding
    per_core = {}
    for k, t in hw.items():
        per_core[core_of[k]] = max(per_core.get(core_of[k], 0.0), t)
    return max(per_core.values(), default=0.0)


def out_wflush():
    """N11 (G33): the 1D writer keeps several output subblocks in flight (flush, not an ack barrier, per subblock; one
    write barrier at the kernel end), as the in-place interleaved weight's writer already does. With one subblock
    acked at a time the writers far up the DRAM doors' write trees (north rows) wait 12-24 k cycles for their first ack
    while the doors idle between their subblocks (exabox 236317). Debug hook 1D_WFLUSH=0|1 for A/B."""
    from . import _debug

    return _debug.get("1D_WFLUSH", OUT_WFLUSH_DEFAULT) == "1"


def out_noc1(dout):
    """CLK (G33): the output writes go on NoC1 from the in0 RISC (amm_out_r1.h) for a DRAM output. On NoC0 (E then S)
    all writes to a DRAM column's 4 doors share that column's southbound links on one VC; on NoC1 (N then W) the last
    leg is the door's own row (SRC probe W1 on p03t08, lmh_odd's 84 writers alone: 141 -> 80.5 cycles per 2 KB page per
    door, one door alone 46). Debug hook 1D_WNOC=0|1 for A/B (1 also takes an L1 output to NoC1)."""
    from . import _debug

    v = _debug.get("1D_WNOC")
    return v == "1" if v in ("0", "1") else bool(dout)


def weight_segments(w):
    """((c0, width, bank), ...) of the weight's live strips in column order (strip, DRAM-sharded or in-place
    interleaved layouts alike)."""
    return tuple((s.c0, s.w, s.bank) for s in sorted(w.strips, key=lambda s: s.c0) if s.w)


# ---------------------------------------------------------------------------------------------------- program builder
# tt-metal's matmul kernels that automatmul builds are its own copies: kernels/tt_mm2d_*.cpp (DESIGN.md, "Kernels:
# automatmul carries its own copies")


def core_layout(n, grid, corner):
    """(work cores in N-slice order, sender core, bounding box (gx, gy)). corner: idle bounding-box cores at the start
    of row 0 and the sender at the SE corner; else tt-metal's row-major fill from (0, 0) with the sender there."""
    gx, gy = bbox(n, grid)
    box = [(x, y) for y in range(gy) for x in range(gx)]
    if corner:
        work = box[gx * gy - n:]
        return work, work[-1], (gx, gy)
    work = box[:n]
    return work, work[0], (gx, gy)


def program_1d(device, a, w, out, cfg, act=None):
    """Program descriptor and info for the 1D config cfg (from choose / plan). a: [M, K] bf16 tiles (DRAM or L1
    interleaved), w: AutoMatmulWeight, out: [M, N] interleaved in w.odt (bf16 / fp32).
    SwiGLU (act "SWIGLU", a paired weight): pcn and the subblock width are even, the compute packs one tile per gate /
    up pair and the writers get the output geometry halved along N (as program_2d)."""
    import ttnn
    from ._hw import KDIR, FID, act_defines, dt_tile_bytes, is_pair, odt_ttnn, out_tile_bytes, probe_coords, rects_crs, dst_fp32, \
        part_tile_bytes

    Mt, Kt, Nt, NF = cfg["Mt"], w.Kt, w.Nt, w.Nt
    pcn, ibw = cfg["pcn"], cfg["ibw"]
    sh, sw = cfg["sub"]
    nslot0, nslot1 = cfg["nslot0"], cfg["nslot1"]
    assert Kt % ibw == 0 and Mt % sh == 0 and pcn % sw == 0
    odt = getattr(w, "odt", "bf16")
    otb = out_tile_bytes(32, odt)
    q = 2 if is_pair(act) else 1  # computed columns per output column
    assert q == 1 or (pcn % 2 == 0 and sw % 2 == 0 and Nt % 2 == 0), (pcn, sw, Nt)
    NFo, swo, pcno = NF // q, sw // q, pcn // q
    n = cdiv(Nt, pcn)
    nb = Kt // ibw
    l1acc_en = nb > 2
    in0_kind = cfg["in0"]
    w_tb, w_dtype = w.tb, w.wdtype
    lay = layout(cfg.get("geo", (6, w.g.x, w.g.y)), Nt, pcn, w_tb, weight_segments(w), cfg.get("place", "blind"),
                 cfg["corner"])
    holder, snd, (gx, gy) = list(lay[0]), lay[1], lay[2]
    work = sorted(holder, key=lambda c: (c[1], c[0]))
    assert n >= 2 and gx <= w.g.x and gy <= w.g.y
    co = probe_coords(device)
    noc0 = lambda c: co[c][:2]
    box = rects_crs([(x, y) for y in range(gy) for x in range(gx)])
    work_crs = rects_crs(work)
    recv = [c for c in work if c != snd]
    SEM_IN0_S, SEM_IN0_R, SEM_IN1_S, SEM_IN1_R = 0, 1, 2, 3
    _ta = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()

    # padding of the last core's columns (factory: last_per_core_N); M is never padded (pcm = Mt)
    last_bw = Nt - (n - 1) * pcn
    last_nz_sb_w = cdiv(last_bw, sw)
    last_sb_w = last_bw % sw or sw
    skip_sub_addr = otb * (sw - last_sb_w) // q
    skip_w = (sw * sh) * (pcn // sw - last_nz_sb_w) // q

    # --- compile-time args (tt-metal 1D factory, interleaved in0; destinations = cores with work but the sender,
    # multicast cores = the bounding box but the sender)
    in0_s_ct = [1, Kt, ibw, Mt * Kt, ibw, Mt, Mt * ibw, 0, 0, 0, 0, 0, nb, 1, 1, SEM_IN0_S, SEM_IN0_R,
                n - 1, gx * gy - 1, Mt * Kt, 1, 1, 0, 0, 0, 1, 0, 0] + _ta(a) + [0, 0] + [0]
    in0_r_ct = [ibw * Mt, nb, 1, 1, SEM_IN0_S, SEM_IN0_R, 1, 0]
    in1_ct = [1, NF, ibw * NF, pcn, pcn, ibw, pcn * ibw, nb, 1, 1, SEM_IN1_S, SEM_IN1_R, 0, 0, Kt * NF, 1, 1, 0, 0,
              1, NFo, swo, sh * NFo, pcno, Mt * NFo, swo, sh, swo * sh, Mt * NFo, 0, 0, 0, 0] + _ta(w.W) + [0, 0] + _ta(out)
    comp_ct = [ibw, Mt // sh, Mt * ibw, sh * ibw, pcn // sw, pcn * ibw, pcn, nb, 1, 1, sh, sw, sh * sw, 1, Mt * pcn,
               0, 0, 0]

    # --- weight segments per core (as program_2d's in1 senders), padded to the longest list (IN1_MAXSEG)
    waddr = w.W.buffer_address()

    def segments(i):
        n0, n1 = i * pcn, min(Nt, (i + 1) * pcn)
        seg = []
        for s in sorted(w.strips, key=lambda s: s.c0):
            lo, hi = max(n0, s.c0), min(n1, s.c0 + s.w)
            if s.w and lo < hi:
                seg += [s.bank, waddr + (s.off_tiles + lo - s.c0) * w_tb, s.row_stride or s.w * w_tb, hi - lo]
        assert sum(seg[3::4]) == n1 - n0
        return [len(seg) // 4] + seg

    il = bool(cfg.get("w_interleaved"))
    if il:  # tt-metal's interleaved read: the tensor accessor, column i * pcn onward, natural output order
        assert getattr(w, "layout_kind", "") == "interleaved" and nslot1 <= 2
        segs, maxseg = [[] for _ in range(n)], 0
        in1_def = [("SKIP_MCAST", "1")]
    else:
        segs = [segments(i) for i in range(n)]
        maxseg = max(sg[0] for sg in segs)
        in1_def = [("SKIP_MCAST", "1"), ("IN1_STRIPS", "1"), ("IN1_MAXSEG", str(maxseg)), ("IN1_NSLOT", str(nslot1))]
        vcmap = strip_vcmap(w, cfg, holder)
        if vcmap is not None:  # strip reads on a static request VC per door (DESIGN.md 2.18 L1)
            in1_def += [("AMM_IN1_VCMAP", str(vcmap))]
        if w.kt8:
            in1_def += [("IN1_KPERM", str(w.kt8)), ("IN1_KPERM_R", str(w.kr))]
        if w.out_perm:
            in1_def += [("AMM_OUT_PERM_WB", str(w.out_perm))]
    if out_wflush():
        in1_def += [("AMM_OUT_WFLUSH", "1")]
    o_dram = int(out.memory_config().buffer_type == ttnn.BufferType.DRAM)
    wr_r1 = out_noc1(o_dram)
    if wr_r1:  # the writer runs on the in0 RISC (NoC1) after its in0 loop; the in1 kernel only reads
        in1_def += [("AMM_OUT_R1", "1")]
        ow_def = [("AMM_OW_NF", str(NFo)), ("AMM_OW_SW", str(swo)), ("AMM_OW_SH", str(sh)), ("AMM_OW_TB", str(otb)),
                  ("AMM_OW_DRAM", str(o_dram))] + ([("AMM_OUT_PERM_WB", str(w.out_perm))] if w.out_perm and not il else [])
        # N14: an in-place interleaved weight read tile by tile (il) comes out in its natural column order, so the NoC1
        # writer must not apply the strip permutation (as the in1 writer's defines above): with it, test_automatmul_raw
        # interleaved DRAM M=512 2560 x 9216 ran 1D at PCC 0.03 (PF-8)

    # --- runtime args
    rt_s, rt_r, rt_1 = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    slots = []  # (role, x, y, arg index, 'a' | 'o'): tensor addresses, patched on program reuse
    st, en = noc0((gx - 1, gy - 1)), noc0((0, 0))  # NoC1 multicast: start at the max corner (tt-metal swaps for NoC1)
    sx, sy = snd
    rt_s[sx][sy] = [a.buffer_address(), 0, st[0], st[1], en[0], en[1], Mt, 0]
    slots.append(("in0_s", sx, sy, 0, "a"))
    sn = noc0(snd)
    for (x, y) in recv:
        rt_r[x][y] = [sn[0], sn[1]]
    for i, (x, y) in enumerate(holder):
        args = [waddr, pcn * i, 0, 0, 0, 0, 0, out.buffer_address(), pcno * i]
        if i == n - 1:
            wpad = [last_bw, Mt // sh, sh, 0, pcn // sw, last_nz_sb_w, last_sb_w // q, skip_sub_addr, skip_w]
        else:
            wpad = [pcn, Mt // sh, sh, 0, pcn // sw, pcn // sw, swo, 0, 0]
        args += wpad + [0, 0, 1]  # bias addr, bias start, out w blocks
        if not il:
            args += segs[i] + [0] * (4 * maxseg - (len(segs[i]) - 1))
        rt_1[x][y] = args
        slots.append(("in1", x, y, 7, "o"))
        if wr_r1:  # amm_out_r1.h: address, first page, rows, last h, h pad, subblocks per row, last w, L1 skip, w pad
            wa = [out.buffer_address(), pcno * i, wpad[1], wpad[2], wpad[3], wpad[5], wpad[6], wpad[7], wpad[8]]
            if (x, y) == snd:
                rt_s[x][y] = [a.buffer_address(), 0, st[0], st[1], en[0], en[1], Mt, 0] + wa
                slots.append(("in0_s", x, y, 8, "o"))
            else:
                rt_r[x][y] = [sn[0], sn[1]] + wa
                slots.append(("in0_r", x, y, 2, "o"))

    rd, wr = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1
    dm = lambda proc, noc: ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)
    R0, R1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
    FP = ttnn.KernelDescriptor.SourceType.FILE_PATH
    in_dram = int(a.memory_config().buffer_type == ttnn.BufferType.DRAM)
    ks = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, ("in0s_wr.cpp" if wr_r1 else "mm2d_in0_sender.cpp") if in0_kind == "amm"
                                       else ("in0s_tt_wr.cpp" if wr_r1 else "tt_mm2d_in0_sender.cpp")),
            source_type=FP,
            core_ranges=rects_crs([snd]),
            compile_time_args=in0_s_ct[:28] + [in_dram] if in0_kind == "amm" else in0_s_ct,
            runtime_args=rt_s,
            defines=[("IN0_NSLOT", str(nslot0))] + (ow_def if wr_r1 else []),
            named_compile_time_args=[("cb_in0", 0), ("cb_in0_sharded", 2), ("cb_sparsity", 6), ("num_active", 0)]
            + ([("cb_out", 4)] if wr_r1 else []),
            config=dm(R1, wr),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "mm2d_in1_sender_writer.cpp"),
            source_type=FP,
            core_ranges=work_crs,
            compile_time_args=in1_ct,
            runtime_args=rt_1,
            defines=in1_def,
            named_compile_time_args=[("cb_in1", 1), ("cb_bias", 3), ("cb_out", 4), ("cb_sparsity", 7),
                                     ("num_active", 0)],
            config=dm(R0, rd),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "in0r_wr.cpp" if wr_r1 else "tt_mm2d_in0_receiver.cpp"),
            source_type=FP,
            core_ranges=rects_crs(recv),
            compile_time_args=in0_r_ct,
            runtime_args=rt_r,
            defines=ow_def if wr_r1 else [],
            named_compile_time_args=[("cb_in0", 0)] + ([("cb_out", 4)] if wr_r1 else []),
            config=dm(R1, wr),
        ),
    ]
    roles = ["in0_s", "in1", "in0_r"]
    cc = ttnn.ComputeConfigDescriptor()
    d32 = dst_fp32(w, odt)  # ISR-7: the Dst and the partials (cb 5) in fp32 unless the caller asked for bf16
    cc.math_fidelity, cc.fp32_dest_acc_en, cc.dst_full_sync_en, cc.math_approx_mode = FID[w.fidelity], d32, False, False
    modes = [ttnn.UnpackToDestMode.Default] * 64
    if d32:
        modes[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    comp_def = ([("FP32_DEST_ACC_EN", "1")] if d32 else []) + ([("PACKER_L1_ACC", "1")] if l1acc_en else [])
    ks.append(
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "mm2d_compute.cpp"),
            source_type=FP,
            core_ranges=work_crs,
            compile_time_args=comp_ct,
            defines=comp_def + [("AMM_FAST_MM", "1")] + act_defines(act),
            named_compile_time_args=[("cb_in0", 0), ("cb_in1", 1), ("cb_bias", 3), ("cb_out", 4), ("cb_intermed0", 5),
                                     ("cb_in0_transposed", 10), ("bias_ntiles", pcn)],
            runtime_args=ttnn.RuntimeArgs(),
            config=cc,
        )
    )
    fmt = lambda i, df, ps: ttnn.CBFormatDescriptor(buffer_index=i, data_format=df, page_size=ps)
    # CBs and semaphores on the whole bounding box: the multicast lands in every core of it at the same addresses
    cbs = [
        ttnn.CBDescriptor(total_size=Mt * ibw * nslot0 * dt_tile_bytes(w.idt, 32), core_ranges=box,
                          format_descriptors=[fmt(0, odt_ttnn(w.idt), dt_tile_bytes(w.idt, 32))]),
        ttnn.CBDescriptor(total_size=pcn * ibw * nslot1 * w_tb, core_ranges=box,
                          format_descriptors=[fmt(1, w_dtype, w_tb)]),
        ttnn.CBDescriptor(total_size=Mt * pcno * otb, core_ranges=box, format_descriptors=[fmt(4, odt_ttnn(odt), otb)]),
        ttnn.CBDescriptor(total_size=Mt * pcn * part_tile_bytes(32, d32), core_ranges=box,
                          format_descriptors=[fmt(5, ttnn.float32 if d32 else ttnn.bfloat16, part_tile_bytes(32, d32))]),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=box, initial_value=0) for i in range(4)]
    info = dict(mode="1D", cores=n, grid=(gx, gy), pcn=pcn, ibw=ibw, sub=(sh, sw), in0=in0_kind, corner=cfg["corner"],
                place=cfg.get("place", "blind"), w_read="interleaved" if il else "strips", out_noc=1 if wr_r1 else 0,
                nslot0=nslot0, nslot1=nslot1, num_blocks=nb, l1acc_en=l1acc_en,
                l1_kb=round(sum(c.total_size for c in cbs) / 1024),
                kernel_ranges=sum(len(k.core_ranges.ranges()) for k in ks))
    info["addr_slots"] = [(roles.index(r), x, y, i, t) for r, x, y, i, t in slots]
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=sems, cbs=cbs), info
