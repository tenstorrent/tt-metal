# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul with the tensor-parallel collectives fused in, on a (1, 4) ring mesh (QB2: 4 Blackhole dies, 2 Ethernet
links per neighbour pair, FABRIC_1D). X1 / X2, 2026-11-24; DESIGN.md §2.17.

    w = automatmul.prepare_ag_weight(mesh, [W_0, ..., W_3])      # W_r: torch [K, N_r], y_r = gather(x) @ W_r
    y = automatmul.all_gather_matmul(x, w)                         # x: [1, 1, S, K / 4] per die (sharded on dim 3)
    w = automatmul.prepare_rs_weight(mesh, [W_0, ..., W_3])      # W_r: torch [K_r, N], row-parallel shards
    y = automatmul.matmul_reduce_scatter(x, w)                     # x: [1, 1, S, K_r] per die; y_r: columns r N/4.. of
                                                                   #    sum_q x_q @ W_q, [1, 1, S, N / 4]

In place of tt-metal's all_gather_minimal_matmul_async (AGMM) and minimal_matmul_strided_reduce_scatter_async (MMRS).

All-gather + matmul (FusedAG): one program per die. automatmul's 2D program on a grid that leaves 2L cores free, plus
the ring all-gather workers on those cores (kernels/xag_rd.cpp, xag_wr.cpp: one worker per (direction, link), DEPTH
DRAM reads in flight, one fabric scatter write per 2 tiles, an arrival increment every CH packets). The gathered
tensor G holds each die's K blocks in its ring order [own, r-1, r+1, r+2], slices 1 / 2 interleaved by K block (kbw
tiles); the weight's K rows are permuted per die to match (permute_k), so no kernel needs a slice table. The 2D in0
senders (xfu_in0_sender.cpp) read slice 0 from the local x and wait, per remote K block, for that block's gate (raised
by the workers as it lands). A multi-program plan (M chunks) gets its first chunk's rows first in the gather.

Matmul + reduce-scatter (FusedRS): 4 step programs per call. Each die computes the step's N/4 columns (step_runs: the
first half of one output block and the second half of another, read in place from the natural weight) and,
from step 2 on, adds the partial its neighbours computed in the previous step (sent during this step by the RS workers,
first half of the columns forward, second half backward): a 3-hop accumulate chain per half, whose transfer overlaps
the next step's K loop; the add is the 2D compute kernel's residual pre-add before its last K block (AMM_RESID).

Matmul + reduce-scatter, decoupled (FusedRSD, X4): the matmul's 4 phases never wait; the RS workers (and finisher
cores) read, add and forward bank-pair packets beside it (kernels/xrd_*.cpp). FusedRS1 (one multi-phase program with
the residual in the matmul) and the split path stay; choose_rs prices all three (DESIGN.md §2.17.X4).

Dispatch: each program goes through _dispatch.MeshLauncher (per-die argument tables, one SPMD launch per program).
Choice per call: fused vs split (own all-gather + automatmul) from the pricing in price_ag / rs_prices; the debug hooks
AG_PATH / RS_PATH (_debug.py) force one.
"""
from __future__ import annotations

import math
import os

import ttnn

from . import _debug, _dispatch
from ._hw import KDIR, act_cycles, act_key, act_variant

N = 4
# G's / the weight's K layout: 2 = every remote K block interleaved [own | s1 b0, s2 b0, s3 b0, s1 b1, ...] (X2: slice 3
# lands and is gated K block by K block like slices 1 / 2), 1 = slices 1 / 2 interleaved, slice 3 last (X1)
ILV = 2  # X5: constant (was AMM_AG_ILV; X2 measured interleave-everywhere the default, DESIGN §2.17.X2)
# packets per link per K block of chunk 0 from which the gather forwards K block by K block (ILV 2). Each K block's
# forwarded share waits for the neighbour's increment covering its first packet, which comes with the neighbour's last
# packet of that block (flushed) plus a hop: a ~2 us bubble per K block (measured: S = 128, K = 1536, 4 K blocks of
# 12 packets per link: 27.8 us vs 9.5 at S = 32 with one sub-block). Worth it only where slice 3 arriving per K block
# shortens a gather-bound tail by more (DESIGN.md §2.17, X2): from ~48 packets per K block per link.
SEGK_MIN_PKTS = 48  # X5: constant (was AMM_AG_SEGK_MIN; X2 measurement above)
GATE_BASE = 4  # FusedAG: per-worker gates on the in0 senders, ids 4 .. 4 + 4L - 1 (program_2d uses 0-3; X3)
RS_GATE = 4  # FusedRS: R has landed, on every matmul core. FusedRS1: the first of 2L per-worker R gates, ids 4 .. 4 + 2L - 1
# in Spec "per_worker" order (fwd links, bwd links); X6: a summed gate opened phase k on a fast neighbour's phase k + 1
# while the slow neighbour's share of R_k had not landed (DESIGN.md §2.17.X6)
assert RS_GATE == GATE_BASE, "FusedRS1's per-worker R gates use Spec's per_worker ids"
RS_CB = 8  # FusedRS: cb_resid
STASH_CB = 12  # FusedRS1: the activation's L1 stash (XRS_STASH)
# FusedRS1: K blocks per phase >= 4 (X6). The workers' WRITTEN counter is summed over the NWR writer cores, so it is
# exact only if no writer can finish phase k + 1 before every writer has signalled phase k. The 2D handshakes give
# that when a phase has more K blocks than the in0 CB has slots (<= 3, _mm2d.in1_slots): a core's last in0 block of
# phase k + 1 needs every core of its row to have freed block nblocks - 1 - slots >= 0 of that phase, i.e. to have
# received its in1, which needs every core of that in1 column to be in phase k + 1's in1 loop, which its writer enters
# only after phase k's output writes and signal (DESIGN.md §2.17.X6). The 3-block residual floor alone did not.
RS1_MIN_BLOCKS = 4
WORKER_SEM_BASE = 7  # the workers' FILLED / FREED words
_GEOM, _SEMS, _BUFS = {}, {}, {}


# ------------------------------------------------------------------------------------------------ ring geometry
def ring_order(r):
    return [r, (r - 1) % N, (r + 1) % N, (r + 2) % N]


class Ring:
    """The (1, 4) mesh as a ring: fabric node per rank, links per neighbour pair (checked in both directions)."""

    def __init__(self, mesh):
        try:  # GLX (2026-11-27): QB2-only for this release (DESIGN.md 2.21): N = 4 is built into the step schedules,
            # the K ring order, the phase kernels (XRS_NPH) and the RS slot layout; a Galaxy's TP8 needs an N = 8 ring
            ct = str(ttnn.cluster.get_cluster_type()).upper()
        except Exception:  # noqa: BLE001
            ct = ""
        if "GALAXY" in ct:
            raise NotImplementedError(
                "automatmul fused collectives (all_gather_matmul / matmul_reduce_scatter) run on QB2's (1, 4) ring only; "
                "on a Blackhole Galaxy use ttnn's collectives around automatmul.matmul")
        if tuple(int(v) for v in mesh.shape) != (1, N):
            raise ValueError(f"the fused collectives need the (1, {N}) mesh, got {tuple(mesh.shape)}")
        self.coords = [ttnn.MeshCoordinate(0, r) for r in range(N)]
        self.nodes = [mesh.get_fabric_node_id(c) for c in self.coords]
        self.links = {}
        for r in range(N):
            for d in (1, -1):
                o = (r + d) % N
                self.links[(r, o)] = list(ttnn.get_forwarding_link_indices(mesh, self.nodes[r], self.nodes[o]))
        self.L = min(len(v) for v in self.links.values())
        if self.L < 1:
            raise RuntimeError(f"not a ring on this fabric: link indices {self.links}")


def eth_channels(mesh):
    """{(die, dir, link): Ethernet channel} of the ring's fabric sender connections (dir 0 forward, 1 backward), read
    from setup_fabric_connection's first argument (X3 test_ethcap: the channel) on a throw-away seed program."""
    geo = ring(mesh)
    if getattr(geo, "eth", None) is None:
        geo.eth = {}
        for r in range(N):
            for d in (0, 1):
                o = (r + 1) % N if d == 0 else (r - 1) % N
                for link in range(geo.L):
                    seed = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
                    a = ttnn.setup_fabric_connection(mesh, geo.nodes[r], geo.nodes[o], geo.links[(r, o)][link], seed,
                                                     ttnn.CoreCoord(0, 0))
                    geo.eth[(r, d, link)] = int(list(a)[0])
    return geo.eth


def distinct_row_cores(grid_used, full, n):
    """n free logical cores in distinct rows: the free columns' cells (east of the used rectangle) row by row from the
    bottom, then the free rows' cells; None if fewer than n distinct rows are free."""
    gx, gy = grid_used
    fx, fy = full
    by_row = {}
    for y in range(fy - 1, -1, -1):
        xs = [x for x in range(fx - 1, -1, -1) if x >= gx or y >= gy]
        if xs:
            by_row[y] = xs[0]
    if len(by_row) < n:
        return None
    rows = sorted(by_row)[::-1][:n]
    return [ttnn.CoreCoord(by_row[y], y) for y in rows]


# X4 task 3: the CCL senders' NoC and the workers' placement from route pricing. Sender loop per 4 KB packet on L1
# (X3 ethcap: 0.126 us, the sender RISC's loop when no link binds); the worker -> Ethernet-core routes priced by
# _noc.eth_stream_times (N7: dimension-order routes, max-min link shares). N7's open item: on shared NoC1 links the
# hook predicts more than measured (0.66-0.68 of the share), so a configuration where any link is shared keeps the
# measured T_PKT_US (X1/X3 4-stream NoC1 cap) instead of the hook's time.
# X9 (X8-1): the item's mechanism is the senders' ONE static VC number per link (NOC_UNICAST_WRITE_VC = 1, the
# fabric worker adapter's), held by 66-flit packets that are blocked at a merge downstream (8-flit (link, VC) buffers):
# same-VC packets of other senders wait on links that carry no flit; the router's door writes (VC 2 / 3) only
# lengthen the hold (M1 since X7). A flit-level model reproduces X3 ethcap within 5 % and X8's M1 (fp_model/x9/m1,
# DESIGN.md §2.17.X9), but runs ~1 min per choose_workers call: the cap stays until its closed form exists (§4 X9-1).
XRD_LOOP_US = 0.126
# Decoupled RS worker loops per bank pair, from the per-RISC wait accounting (debug hook XRD_ACCT, `x4/prof_rsd.py`;
# eager, wo / down 2048, 320 pairs per stage; DESIGN §2.17.X4):
#  - reader issue: 2 x 4 KB read issue + group bookkeeping, ~135 cycles (busy time of the stage less its waits)
#  - read return on NoC1 under the matmul: 30-36 us of read-completion wait per stage (NoC0: ~2 us); deeper reads in
#    flight (32 / 48 pairs) made it slower (340 / 349 vs 322 us), so it is the NoC1 return path's rate, not latency
#  - sender: issue of a 4 KB payload + header to the router and its slot / sent waits, ~0.17 us
# The TRISC add has slack (a 100-cycle-per-pair probe on the math RISC adds ~2 us per stage).
# X8: since X7 the receiving router's R writes enter the NoC1 doors too, and this return measures 0.134 us per pair
# (rows + NoC0, wo 2048, p04t03; 0.107 before X7 there). Kept at the pre-X7 value: raising it alone would move FusedRSD
# onto the NoC1-sender placements, whose own X7 loss (a stream sharing the Ethernet row with other senders and the
# router's bank-0 / 4 writes, up to 0.28 us per packet) is not priced (DESIGN.md §2.17.X8, §4 X8-1)
XRD_RD_ISSUE_US = 0.10
XRD_RD_NOC1_US = 0.11
XRD_RD_NOC0_US = 0.006
XRD_SND_US = 0.17


# X8: FusedRS1's workers (xag_rd / xag_wr, RS mode) priced by the same placement rule with their own loops, from the
# wait accounting of x8 (amm_acct variants: XA_* / XB_* marks, eager wo / down 2048, 320 packets per worker and phase,
# p04t03): the sender's busy time per packet (phase window less its fill / sent / slot waits) is 0.185-0.19 us where its
# route shares no link; the reader's loop the same (its 2 x 2 KB reads + the header build), with read-return waits of
# 6.8 us per phase on NoC0 (0.021 us per packet) and 8.1-8.5 on NoC1 (0.025-0.026; senders on NoC0), before and after X7
XRS_SND_US = 0.19
XRS_RD_US = 0.19
XRS_RET_US = (0.021, 0.026)

# X9 (X8-3): FusedAG's workers (xag_rd / xag_wr, gather mode) priced by the same placement rule with the gather's own
# loops: the sender's 2-chunk DRAM scatter of a 2-tile packet into the neighbour's G, 0.161 us (X3 ethcap, pmode 168,
# loop-bound streams); the reader's two 2 KB DRAM reads + local copy + header build, 0.21 us per packet with its return
# on either NoC (X7 standalone gather, p01t01: 207.5 us with NoC0 senders / NoC1 readers, 208.1 with NoC1 senders /
# NoC0 readers at gdn_in 2048 before the door fix, i.e. (us - T0) / packets = 0.21 both ways)
XAG_SND_US = 0.161
XAG_RD_US = 0.21
XAG_RET_US = (0.0, 0.0)


def rx_door_links(mesh, r, L):
    """X8: the NoC1 links the receiving router's local writes use on die r: every fabric header names the bank's NoC1
    door (X7, FAB_NOC), and the router writes on NoC1 from its Ethernet core to each of the 8 doors (dimension order:
    north along the Ethernet core's column, then west along the door's row; banks 0 / 4's doors (0, 1) / (9, 1) sit on
    the Ethernet row itself). -> set of link ids"""
    from . import _noc

    eth = eth_channels(mesh)
    out = set()
    for d in (0, 1):
        for l in range(L):
            src = _noc.eth_core(eth[(r, d, l)])
            for door in _noc.EP_NOC1:
                out |= {k for k in _noc.route(1, src, tuple(door))[1:-1] if k[0] == 1}
    return out


def choose_workers(mesh, w, grid_used, L, loop_us=None, f_ghz=1.35, snd_us=None, rd_us=None, ret_us=None,
                   exclude=()):
    """-> (cores, sender noc, us per packet, table of the candidates priced): candidates "row" (free_cores: the last
    free row first) and "rows" (distinct rows, distinct_row_cores) x sender NoC 0 / 1, each priced on every die as the
    slowest of its 2L streams. Debug hooks XRD_PLACE (row | rows) / XRD_NOC (0 | 1) force a choice. snd_us / rd_us /
    ret_us = (NoC0, NoC1): the workers' sender loop, reader loop and the reader's DRAM return per packet (defaults: the
    decoupled RS's, XRD_*; FusedRS1 passes XRS_*). X8: a NoC1 sender's route counts as shared also where it meets the
    receiving router's NoC1 door writes on the same die (rx_door_links): with the X7 doors they cross the Ethernet row's
    west-bound links every NoC1 sender ends on (DESIGN.md §2.17.X8). exclude: (place, noc) pairs never chosen
    unless a debug hook forces them."""
    from . import _cost_bands, _noc

    snd_us = XRD_SND_US if snd_us is None else snd_us
    rd_us = XRD_RD_ISSUE_US if rd_us is None else rd_us
    ret_us = (XRD_RD_NOC0_US, XRD_RD_NOC1_US) if ret_us is None else ret_us

    full = mesh.compute_with_storage_grid_size()
    full = (full.x, full.y)
    loop_us = XRD_LOOP_US if loop_us is None else loop_us
    geo = _cost_bands.geometry(w)
    eth = eth_channels(mesh)
    cands = {"row": free_cores(grid_used, full, 2 * L)}
    dr = distinct_row_cores(grid_used, full, 2 * L)
    if dr is not None:
        cands["rows"] = dr
    table = []
    for name, cores in cands.items():
        phys = [geo.phys[(c.x, c.y)] for c in cores]
        for noc in (0, 1):
            worst, shared = 0.0, False
            for r in range(N):
                streams = [(phys[d * L + l], eth[(r, d, l)], noc, loop_us) for d in (0, 1) for l in range(L)]
                ts = _noc.eth_stream_times(streams, f_ghz=f_ghz)
                links = [_noc.route(noc, tuple(s[0]), _noc.eth_core(s[1]))[1:-1] for s in streams]
                seen = rx_door_links(mesh, r, L) if noc == 1 else set()
                for ls in links:
                    shared |= bool(seen & set(ls))
                    seen |= set(ls)
                worst = max(worst, max(ts))
            t = max(worst, T_PKT_US) if shared else worst
            # the decoupled RS worker's own loops per bank pair (X4 wait accounting, wo / down 2048): the sender's
            # issue + fabric slot waits, and the reader's issue + its two 4 KB DRAM reads' return on the reader's NoC
            # (the other one: the sender on NoC0 puts the reader on NoC1, whose DRAM return binds under the matmul)
            rd = rd_us + ret_us[1 - noc]
            t_pair = max(t, snd_us, rd)
            table.append(dict(place=name, noc=noc, t_pkt=round(t, 4), t_pair=round(t_pair, 4), hook=round(worst, 4),
                              shared=shared, cores=[(c.x, c.y) for c in cores]))
    fp, fn = _debug.get("XRD_PLACE"), _debug.get("XRD_NOC")
    ok = [e for e in table if (fp is None or e["place"] == fp) and (fn is None or e["noc"] == int(fn))
          and (fp is not None or fn is not None or (e["place"], e["noc"]) not in exclude)] or table
    # ties (equal price) keep the historical default: row placement, sender on NoC1
    best = min(ok, key=lambda e: (e["t_pair"], e["place"] != "row", e["noc"] != 1))
    return [ttnn.CoreCoord(*c) for c in best["cores"]], best["noc"], best["t_pair"], table


def ring(mesh):
    k = id(mesh)
    if k not in _GEOM:
        _GEOM[k] = Ring(mesh)
    return _GEOM[k]


def sems(mesh, cores):
    """(arrival, ready) GlobalSemaphores on the worker cores (persistent across programs: counters the neighbours'
    workers raise), created once per core set, before any trace."""
    key = (id(mesh), tuple((c.x, c.y) for c in cores))
    if key not in _SEMS:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        _SEMS[key] = tuple(ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2))
    a, b = _SEMS[key]
    return int(ttnn.get_global_semaphore_address(a)), int(ttnn.get_global_semaphore_address(b))


def default_cores(L, y=9, x0=0):
    """worker core of (dir, link) = cores[dir * L + link]: one per row (9, 8, ...), standalone gather only."""
    return [ttnn.CoreCoord(x0 + 3 * i, y - i) for i in range(2 * L)]


def free_cores(grid_used, full, n):
    """n logical cores outside the used rectangle [0, gx) x [0, gy): the last free row first, then the last column."""
    gx, gy = grid_used
    fx, fy = full
    out = [ttnn.CoreCoord(x, y) for y in range(fy - 1, gy - 1, -1) for x in range(fx)]
    out += [ttnn.CoreCoord(x, y) for x in range(fx - 1, gx - 1, -1) for y in range(gy)]
    if len(out) < n:
        raise ValueError(f"grid {grid_used} of {full} leaves {len(out)} cores, need {n}")
    return out[:n]


# ------------------------------------------------------------------------------------------------ worker programs
class Spec:
    """One gather (or RS step) on the workers: Mt x Ktl tiles per die (bf16), L links, DEPTH reads in flight, NSLOT
    ring slots, mode bits (1 local copy, 2 gates, 4 L1 probe, 4096 RS), kbw (K block width of the tile order), ilv
    (slices 1 / 2 interleaved by K block in G), chunks (row ends of the M chunks: chunk 0 first), gate cores / semaphore
    ids on the consumers. strides(d) -> (XS, XC0, GS, GC0): source / destination row strides and column offsets."""

    def __init__(self, Mt, Ktl, L, depth=8, nslot=12, mode=1, probe_pkts=0, cores=None, gate_cores=(),
                 gate_sems=(0, 0, 0), sem_base=0, ring_cb=31, tb=2048, ch=8, kbw=None, ilv=0, chunks=None):
        self.Mt, self.Ktl, self.L, self.depth, self.nslot, self.mode = Mt, Ktl, L, depth, nslot, mode
        self.probe_pkts = probe_pkts
        self.cores = cores or default_cores(L)
        self.gate_cores = list(gate_cores)
        self.gate_sems = gate_sems
        self.sem_base = sem_base
        self.ring_cb = ring_cb
        self.tb = tb
        self.ch = ch
        self.kbw = kbw or Ktl
        self.ilv = ilv
        self.chunks = list(chunks or [Mt])
        self.delay = 0
        self.rd_skew = [0] * N  # per die: cycles before the reader's first read (X6 debug hook XRS_SKEW, FusedRS1)
        self.nph_rs, self.php, self.nwr = 1, 0, 0  # RS multi-phase: phases, pages per phase, writer cores per phase
        self.rs_off = 0  # RS, M-chunked plan: first page of this program's rows in the stacked source / R (X3)
        self.strides = lambda d: (self.Ktl, 0, 4 * self.Ktl, 0)
        # ILV 2: forward each K block right after it (one sub-block per K block) only when a K block's share of the
        # link is long enough to hide the wait for the neighbour's first packet of it (~1 hop + flush, ~1.5 us)
        self.segk = 0 if ilv != 2 or self.chunks[0] * self.kbw // (2 * L) >= SEGK_MIN_PKTS else 1
        if depth > 15 or depth > nslot:
            raise ValueError("depth <= 15 (one trid per packet in flight) and <= nslot")
        if self.chunks[-1] != Mt or len(self.chunks) > 4 or sorted(self.chunks) != self.chunks:
            raise ValueError(f"chunk row ends {self.chunks} (<= 4, ascending, ending at Mt {Mt})")
        rows = [b - a for a, b in zip([0] + self.chunks[:-1], self.chunks)]
        if not (mode & 4) and (Ktl % 2 or Ktl % self.kbw or (self.chunks[0] * self.kbw) % 2
                               or (ilv == 2 and any(m * self.kbw % 2 for m in rows))):
            raise ValueError(f"Ktl {Ktl} even, kbw {self.kbw} | Ktl, chunk rows x kbw even")

    def ct_args(self, link, d):
        if self.gate_sems == "per_worker":  # X3: gate A of worker (d, link) and its gate B (xfu_in0_sender.cpp grp)
            ga, gb = GATE_BASE + d * self.L + link, GATE_BASE + 2 * self.L + d * self.L + link
        else:
            ga, gb = (self.gate_sems[0] if d == 0 else self.gate_sems[1]), self.gate_sems[2]
        return [self.Mt, self.Ktl, self.L, link, d, self.nslot, self.depth, self.mode, self.tb, self.sem_base,
                self.sem_base + 1, len(self.gate_cores), ga, gb,
                0 if (self.mode & 256 and d == 1) else self.probe_pkts, self.ring_cb, self.ch, self.kbw, self.ilv,
                len(self.chunks)] + (self.chunks + [self.Mt] * 4)[:4] + list(self.strides(d)) + [self.segk] + [
                self.nph_rs, self.php, self.nwr, self.rs_off]


# X3: AMM_CCL_SWAP=1 runs the fabric sender (xag_wr) on NCRISC with NoC0 and the DRAM reader (xag_rd) on BRISC with
# NoC1; default off. Mechanism (DESIGN.md §2.17.X3): a WriterConfig kernel issues on NoC1 (tt-metal's preferred
# DRAM-write NoC), whose route to an Ethernet core runs north to the Ethernet row, then west along it, so a die's senders
# converge on that row's west-bound links (64 B/clk): X1's "per-die Ethernet cap" (3-4 streams on one link). On NoC0
# with workers in distinct rows the routes are disjoint (probe: 4 x 32.75 GB/s per die, fp_model/x3/res/ethcap_swap.jsonl).
# Not the default: the gather's reader loop binds right above (own AG -5 % only), and in the fused programs the workers
# share one free row, so their NoC0 routes converge on that row and meet the matmul's NoC0 traffic (fused gdn_out 1024
# 203 vs 174 us).


# X7: the standalone gather (AllGather, the split path) swaps by default (Spec.swap): with the fabric headers on the
# receiving router's NoC1 doors (DESIGN.md §2.17.X7) the router's writes to banks 0 / 4 (doors (0, 1) / (9, 1), on the
# Ethernet row) run west along that row, over the links a NoC1 sender's route ends on: the gather alone went 208.1 ->
# 239.4 us (gdn_in 2048, +15 %); with its senders on NoC0 (workers in distinct rows: disjoint routes) 207.5 both ways.
def _kd(src, core, ct, rt, writer, swap=False):
    sw = _debug.get("CCL_SWAP")
    if (swap if sw is None else sw == "1") and os.path.basename(src) in ("xag_rd.cpp", "xag_wr.cpp"):
        writer = not writer
    return ttnn.KernelDescriptor(
        kernel_source=src, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]), compile_time_args=[int(a) for a in ct],
        defines=[], runtime_args=[(core, [int(a) for a in rt])],
        config=ttnn.WriterConfigDescriptor() if writer else ttnn.ReaderConfigDescriptor())


def die_programs(mesh, s, xa, ga, other=([], [], [])):
    """[(die, MeshCoordinate, ProgramDescriptor)]: per die, `other` = (kernels, cbs, semaphores) (or a function of the
    die returning them) plus the 2L workers (xag_rd on NCRISC, xag_wr on BRISC with the die's fabric connections). xa / ga: source and
    destination buffer addresses (one address on every die)."""
    geo = ring(mesh)
    if s.L > geo.L:
        raise ValueError(f"{s.L} links requested, the ring has {geo.L}")
    arr, rdy = sems(mesh, s.cores)
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in s.cores])
    slot = 64 + 2 * s.tb  # ring slot: [local-copy pages | header | 2 tiles] (kernels/xag_common.h SLOT)
    wcbs = [ttnn.CBDescriptor(total_size=s.nslot * slot, core_ranges=crs,
                              format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=s.ring_cb,
                                                                          data_format=ttnn.bfloat16, page_size=slot)])]
    # FILLED, FREED, WRITTEN (RS multi-phase: raised by the matmul's writers once per phase)
    wsems = [ttnn.SemaphoreDescriptor(id=s.sem_base + i, core_ranges=crs, initial_value=0) for i in range(3)]
    vxy = [mesh.worker_core_from_logical_core(c) for c in s.cores]
    gate_flat = [v for xy in s.gate_cores for v in xy]
    out = []
    for r in range(N):
        ok, ocb, osem = other(r) if callable(other) else other
        rd, wr_args = [], []
        for d in (0, 1):
            for link in range(s.L):
                i = d * s.L + link
                opp = vxy[(1 - d) * s.L + link]
                rd.append(_kd(os.path.join(KDIR, "xag_rd.cpp"), s.cores[i], s.ct_args(link, d),
                              [xa, ga, arr, getattr(s, "rd_delay", 0), s.rd_skew[r]], False, getattr(s, "swap", False)))
                wr_args.append([xa, ga, arr, s.delay, rdy, opp.x, opp.y] + gate_flat)

        def wr(extra):
            return [_kd(os.path.join(KDIR, "xag_wr.cpp"), s.cores[d * s.L + link], s.ct_args(link, d),
                        wr_args[d * s.L + link] + list(extra[d * s.L + link]), True, getattr(s, "swap", False))
                    for d in (0, 1) for link in range(s.L)]

        seed = ttnn.ProgramDescriptor(kernels=list(ok) + rd + wr([[]] * (2 * s.L)), semaphores=list(osem) + wsems,
                                      cbs=list(ocb) + wcbs)
        conn = []
        for d in (0, 1):
            o = (r + 1) % N if d == 0 else (r - 1) % N
            for link in range(s.L):
                li = geo.links[(r, o)][link]
                conn.append(list(ttnn.setup_fabric_connection(mesh, geo.nodes[r], geo.nodes[o], li, seed,
                                                              s.cores[d * s.L + link])))
        out.append((r, geo.coords[r], ttnn.ProgramDescriptor(kernels=list(ok) + rd + wr(conn),
                                                             semaphores=list(seed.semaphores), cbs=list(seed.cbs))))
    return out


def worker_slots(nk, s, x_io=None, g_io=None):
    """io-address slots of the workers appended after nk other kernels: arg 0 = source (x_io), arg 1 = destination."""
    out = []
    for kind in (0, 1):  # rd kernels first, then wr
        for i, c in enumerate(s.cores):
            ki = nk + kind * len(s.cores) + i
            if x_io is not None:
                out.append((ki, c.x, c.y, 0, x_io))
            if g_io is not None:
                out.append((ki, c.x, c.y, 1, g_io))
    return out


def _buf(mesh, key, shape):
    """A persistent DRAM buffer shared by every fused call of this shape on the mesh (G, P, R): consecutive calls reuse
    it, ordered by the workers' ready handshake (a die's neighbours write into it only once it has started the call)."""
    k = (id(mesh), key, tuple(shape))
    if k not in _BUFS:
        _BUFS[k] = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                                  ttnn.DRAM_MEMORY_CONFIG)
    return _BUFS[k]


# ------------------------------------------------------------------------------------------------ weights
def permute_k(w_full, K, kbw=None, ilv=ILV):
    """per-die weight [4K, N'] in that die's ring K order [own, r-1, r+1, r+2], from the full-K weight (column-
    parallel case; w_full: the die's [4K, N'] in natural K order). kbw (rows): the remote slices interleaved by K block
    of kbw rows, as G (kernels/xag_common.h): ilv 1 [own | s1 b0, s2 b0, s1 b1, ... | s3], ilv 2 (default)
    [own | s1 b0, s2 b0, s3 b0, s1 b1, ...]. -> list of 4 tensors (index r = die r's)."""
    import torch

    out = []
    for r in range(N):
        sl = [w_full[b * K:(b + 1) * K] for b in ring_order(r)]
        if kbw and ilv == 2:
            mid = [sl[b][i * kbw:(i + 1) * kbw] for i in range(K // kbw) for b in (1, 2, 3)]
            out.append(torch.cat([sl[0]] + mid, dim=0))
        elif kbw:
            mid = [t for i in range(K // kbw) for t in (sl[1][i * kbw:(i + 1) * kbw], sl[2][i * kbw:(i + 1) * kbw])]
            out.append(torch.cat([sl[0]] + mid + [sl[3]], dim=0))
        else:
            out.append(torch.cat(sl, dim=0))
    return out


def default_kbw(Ktl, cap=12):
    """The gather's K block (tiles) when the caller gives none: the largest divisor of the slice width <= cap that is
    even (whole 2-tile packets per row of a K block). Plans then use ibw | kbw."""
    return max(d for d in range(2, min(Ktl, cap) + 1) if Ktl % d == 0 and d % 2 == 0)


class CollectiveWeight:
    """A per-die automatmul weight prepared for a fused collective: kind "ag" (K in each die's ring order, slices 1 / 2
    interleaved by kbw tiles; K = 4 x slice) or "rs" (the row-parallel shard, natural order). Holds the
    AutoMatmulWeight (.w)."""

    def __init__(self, kind, w, mesh, Ktl=None, kbw=None, Nb=None, ilv=ILV):
        self.kind, self.w, self.mesh, self.Ktl, self.kbw, self.Nb, self.ilv = kind, w, mesh, Ktl, kbw, Nb, ilv
        self._calls = {}


def _per_die(weight, mesh, dim):
    import torch

    if isinstance(weight, (list, tuple)) and len(weight) == N:
        return [t.float() for t in weight]
    if isinstance(weight, torch.Tensor):
        return [t.contiguous().float() for t in weight.chunk(N, dim=dim)]
    raise ValueError(f"weight: a list of {N} per-die torch tensors or one torch tensor to shard")


def prepare_ag_weight(mesh, weight, *, dtype=ttnn.bfloat8_b, math_fidelity="LoFi", swiglu=False, kbw=None, ilv=None):
    """Weight for all_gather_matmul: y_r = gather(x) @ W_r on die r. weight: [W_0 .. W_3] torch [K, N'] each (or one
    [K, 4 N'] split column-parallel); swiglu: pairs (W_gate_r, W_up_r) or ((W_gate, W_up) split column-parallel), for
    activation="swiglu". kbw: the gather's K block in tiles (default default_kbw(K / 128))."""
    from . import prepare_weight

    _mesh_check(mesh)
    if swiglu:
        if isinstance(weight, (list, tuple)) and len(weight) == N:
            gs, us = [p[0].float() for p in weight], [p[1].float() for p in weight]
        else:
            gs, us = _per_die(weight[0], mesh, 1), _per_die(weight[1], mesh, 1)
        K = gs[0].shape[0]
    else:
        ws = _per_die(weight, mesh, 1)
        K = ws[0].shape[0]
    if K % (32 * N):
        raise ValueError(f"K = {K} must split into {N} whole-tile slices")
    Ktl = K // N // 32
    if Ktl % 2:
        raise ValueError(f"K / {N} = {K // N} must be an even number of tiles (the gather moves 2-tile packets)")
    kbw = kbw or default_kbw(Ktl)
    if kbw % 2 or Ktl % kbw:
        raise ValueError(f"kbw = {kbw} must be even and divide the slice's {Ktl} tiles")
    ilv = ILV if ilv is None else ilv
    if swiglu:
        parts = [(permute_k(gs[r], K // N, kbw * 32, ilv)[r], permute_k(us[r], K // N, kbw * 32, ilv)[r]) for r in range(N)]
        w = prepare_weight(mesh, parts, dtype=dtype, math_fidelity=math_fidelity, swiglu=True)
    else:
        w = prepare_weight(mesh, [permute_k(ws[r], K // N, kbw * 32, ilv)[r] for r in range(N)], dtype=dtype,
                           math_fidelity=math_fidelity)
    _dispatch.reserve(mesh, _dispatch.ARENA_CCL_KB)  # X7: the collectives' tables, while L1 is still empty
    return CollectiveWeight("ag", w, mesh, Ktl=Ktl, kbw=kbw, ilv=ilv)


def prepare_rs_weight(mesh, weight, *, dtype=ttnn.bfloat8_b, math_fidelity="LoFi"):
    """Weight for matmul_reduce_scatter: die r holds the row-parallel shard W_r [K_r, N] (weight: [W_0 .. W_3], or one
    [4 K_r, N] split on K); out_r = columns [r N/4, (r+1) N/4) of sum_q x_q @ W_q."""
    from . import prepare_weight

    _mesh_check(mesh)
    ws = _per_die(weight, mesh, 0)
    Nf = ws[0].shape[1]
    if Nf % (64 * N):
        raise ValueError(f"N = {Nf} must split into {N} blocks of whole-tile halves")
    # natural column order: each step's program reads its two half blocks in place (step_runs), so the same weight
    # also serves a plain automatmul.matmul (the split path)
    w = prepare_weight(mesh, ws, dtype=dtype, math_fidelity=math_fidelity)
    _dispatch.reserve(mesh, _dispatch.ARENA_CCL_KB)  # X7: the collectives' tables, while L1 is still empty
    return CollectiveWeight("rs", w, mesh, Nb=Nf // N)


def step_blocks(r, k):
    """FusedRS step k (1..4) on die r computes the first half of block a and the second half of block b: (a, b).
    First halves travel forward (r -> r+1), second halves backward; each half's 3-hop chain adds every die's partial."""
    return {1: ((r - 1) % N, (r + 1) % N), 2: ((r + 2) % N, (r + 2) % N), 3: ((r + 1) % N, (r - 1) % N),
            4: (r, r)}[k]


def step_runs(r, k, Nbt, nt0=0, Nt=None):
    """weight column runs [(first tile, width)] of columns [nt0, nt0 + Nt) of step k's Nbt on die r"""
    a, b = step_blocks(r, k)
    h = Nbt // 2
    full = [(a * Nbt, h), (b * Nbt + h, h)]
    Nt = Nbt - nt0 if Nt is None else Nt
    out, at = [], 0
    for r0, w in full:
        lo, hi = max(nt0, at), min(nt0 + Nt, at + w)
        if lo < hi:
            out.append((r0 + lo - at, hi - lo))
        at += w
    return out


def rsd_mult(Nbt):
    """FusedRSD: chunk rows must be a multiple of this (a phase block of Mt x Nbt tiles splits into 16-tile groups of 8
    bank pairs, xrd_common.h: Mt Nbt % 16 == 0; X5 task 3: the plan search keeps it, so no plan is refused)."""
    import math

    return 16 // math.gcd(Nbt, 16)


def rsd_runs(r, k, Nbt):
    """FusedRSD step k (1..4) on die r: weight column runs [(first tile, width)] of the phase block, whose position c
    holds column c of block a if c % 8 < 4 (the forward chain's lanes) and of block b otherwise ((a, b) =
    step_blocks(r, k)). The workers then move bank pairs (tiles g, g + 8 of the block's row-major order: one DRAM bank,
    adjacent pages, the same lane set) as single 4 KB transfers (kernels/xrd_common.h)."""
    a, b = step_blocks(r, k)
    out = []
    for c in range(0, Nbt, 4):
        blk = a if c % 8 < 4 else b
        t0 = blk * Nbt + c
        if out and out[-1][0] + out[-1][1] == t0:
            out[-1] = (out[-1][0], out[-1][1] + 4)
        else:
            out.append((t0, 4))
    return out


# ------------------------------------------------------------------------------------------------ plans
def _divisors(n, cap=40):
    return [d for d in range(1, min(n, cap) + 1) if n % d == 0]


def plan_2d(w, S, grid, ibws, act=None, ocb=None, min_blocks=1, Nt=None, rem=True, m_mult=1):
    """The cheapest automatmul 2D plan of [S, K] x [K, Nt] on `grid` over K blocks `ibws` (automatmul's in0 sender, the
    one the fused kernels extend). rem=False: no remainder-subblock candidates (AMM_2D_REM; the residual-adding
    FusedRS / FusedRS1 compute cannot take them). m_mult: every M chunk's rows a multiple of it (FusedRSD: rsd_mult).
    -> (t_us, [chunk cfg]) or None."""
    from . import _cost2d, _mm2d

    Nt = Nt or w.Nt
    best = None
    kw = dict(w.epi_kw())
    if ocb:
        kw["ocb"] = ocb
    if not rem:
        kw["rem"] = False
    for ibw in ibws:
        if w.Kt // ibw < min_blocks:
            continue
        try:
            r = _cost2d.plan(w.Kt * 32, Nt * 32, S, _mm2d._TB_NAME[w.tb], w.fidelity, "dram", grid, w.cb_budget2d(),
                             w.tb, in0s=("amm",), ibw_only=ibw, act_cyc=act_cycles(w.act), m_mult=m_mult, **kw)
        except Exception:  # noqa: BLE001
            r = None
        if r is None:
            continue
        t, cfgs = r
        if min_blocks >= 3 and any(not c.get("l1acc") for c in cfgs):
            continue
        if best is None or t < best[0]:
            best = (t, [dict(_mm2d._cfg_out(c["t_us"], c, c["terms"]), mt0=c["mt0"], nt0=c["nt0"], Mt=c["Mt"],
                             Nt=c["Nt"]) for c in cfgs])
    return best


def _program_2d(mesh, a, w, out, c, **kw):
    from . import _mm2d
    from ._bands import L1_CB_BUDGET_2D

    budget = kw.pop("budget", c.get("budget", L1_CB_BUDGET_2D))
    # F2's remainder subblock (AMM_2D_REM, default on): passed through for the residual-free programs (FusedAG,
    # FusedRSD); FusedRS / FusedRS1 plan with rem=False (mm2d_compute.cpp: AMM_REM_W excludes AMM_RESID)
    return _mm2d.program_2d(
        mesh, a, w.W, out, Mt=c["Mt"], Kt=w.Kt, Nt=c.get("Nt", w.Nt), nt0=kw.pop("nt0", c.get("nt0", 0)),
        Nt_full=w.Nt, grid=c["grid"], ibw=c["ibw"], sub=c["sub"], pcm=c["pcm"], pcn=c["pcn"], l1acc=c["l1acc"],
        fidelity=w.fidelity, in1="strips", strips=w.strips, w_tb=w.tb, w_dtype=w.wdtype, mt0=c["mt0"], kt8=w.kt8,
        kr=w.kr, read_ahead=c.get("read_ahead", False), cb_budget=budget, in0_kind="amm", act=w.act,
        out_perm=w.out_perm, odt="bf16", rem=c.get("rem", 0) or 0, **kw)


def _cores_of(kd):
    for r in kd.core_ranges.ranges():
        for y in range(r.start.y, r.end.y + 1):
            for x in range(r.start.x, r.end.x + 1):
                yield x, y


def _slots_2d(info, a_io, o_io):
    """program_2d's address slots -> (kernel, x, y, arg, io index); 'a' / 'o' mapped to a_io / o_io (None: constant)."""
    out = []
    for ki, x, y, i, t in info["addr_slots"]:
        j = a_io if t == "a" else o_io
        if j is not None:
            out.append((ki, x, y, i, j))
    return out


# ------------------------------------------------------------------------------------------------ all-gather + matmul
class FusedAG:
    """One call shape of all_gather_matmul: y_r = gather(x)_r @ W_r (the CollectiveWeight's K order), one program per
    M chunk; program 0 holds the gather workers. Launchers run with io [x, W, out]."""

    def __init__(self, cw, S, act=None, grid=(11, 9), depth=8, nslot=12, chunk_major=True):
        mesh, w = cw.mesh, cw.w
        self.mesh, self.cw, self.S = mesh, cw, S
        full = mesh.compute_with_storage_grid_size()
        self.L = ring(mesh).L
        w.act = act_variant(act_key(act), "bf16")
        w.odt = "bf16"
        w.cb_room = None
        self.act = w.act
        p = plan_2d(w, S, grid, [d for d in _divisors(cw.kbw) if cw.kbw % d == 0])
        if p is None:
            raise ValueError(f"no 2D plan on {grid} with ibw | {cw.kbw}")
        self.t_amm, self.chunks = p
        used = (max(c["grid"][0] for c in self.chunks), max(c["grid"][1] for c in self.chunks))
        # X9 (X8-3): the gather workers placed by choose_workers with the gather's loops (as FusedRS1 since X8): distinct
        # rows with NoC0 senders where the plan leaves a free column; X3's free row with NoC1 senders ran its routes over
        # the Ethernet row's west-bound links, which the receiving routers' writes to banks 0 / 4 cross since X7 (M1,
        # DESIGN.md §2.17.X8 / X9). Hooks XRD_PLACE / XRD_NOC force a candidate.
        self.cores, self.noc, self.t_pkt, self.place_table = choose_workers(
            mesh, w, used, self.L, snd_us=XAG_SND_US, rd_us=XAG_RD_US, ret_us=XAG_RET_US)
        self.g = _buf(mesh, "G", (1, 1, S, 4 * cw.Ktl * 32))
        self.out_spec = ttnn.TensorSpec(ttnn.Shape([1, 1, S, w.out_N()]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                        buffer_type=ttnn.BufferType.DRAM)
        Mt = S // 32
        ends, at = [], 0
        for c in self.chunks:
            if c["mt0"] != at:
                ends = None
                break
            at = c["mt0"] + c["Mt"]
            ends.append(at)
        self.row_chunks = ends if (chunk_major and ends and at == Mt and len(ends) <= 4) else [Mt]
        self.depth, self.nslot = depth, nslot
        self.launchers = None

    def build(self, x, out):
        cw, w = self.cw, self.cw.w
        launchers = []
        for i, c in enumerate(self.chunks):
            w.act = self.act
            prog, info = _program_2d(self.mesh, self.g, w, out, c)
            ks = list(prog.kernels)
            k0 = ks[0]  # the in0 sender (program_2d's first kernel)
            k0.kernel_source = os.path.join(KDIR, "xfu_in0_sender.cpp")
            k0.defines = list(k0.defines) + [
                ("XAG", "1"), ("XAG_KTL", str(cw.Ktl)), ("XAG_L", str(self.L if i == 0 else 0)),
                ("XAG_SEM_BASE", str(GATE_BASE)),
                ("XAG_ILV", str(cw.ilv)), ("XAG_KBW", str(cw.kbw))]
            nby = info["nby"]
            slots = _slots_2d(info, None, 2)
            for y in range(nby):
                k0.runtime_args[0][y][7] = x.buffer_address()
                slots.append((0, 0, y, 7, 0))
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, nby - 1))])
            gsems = [ttnn.SemaphoreDescriptor(id=GATE_BASE + g, core_ranges=crs, initial_value=0)
                     for g in range(4 * self.L)]
            sems_ = list(prog.semaphores) + gsems
            if i == 0:
                vxy = [self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, y)) for y in range(nby)]
                spec = Spec(self.S // 32, cw.Ktl, self.L, depth=self.depth, nslot=self.nslot, mode=2, cores=self.cores,
                            gate_cores=[(v.x, v.y) for v in vxy], gate_sems="per_worker", sem_base=WORKER_SEM_BASE,
                            kbw=cw.kbw, ilv=cw.ilv, chunks=self.row_chunks)
                spec.swap = self.noc == 0  # X9: sender on NoC0 = xag_wr on NCRISC, xag_rd on BRISC (K1; _kd)
                progs = die_programs(self.mesh, spec, x.buffer_address(), self.g.buffer_address(),
                                     (ks, list(prog.cbs), sems_))
                slots += worker_slots(len(ks), spec, x_io=0)
            else:
                pd = ttnn.ProgramDescriptor(kernels=ks, semaphores=sems_, cbs=list(prog.cbs))
                progs = [(r, ring(self.mesh).coords[r], pd) for r in range(N)]
            launchers.append(_dispatch.MeshLauncher(self.mesh, progs, slots, [x, w.W, out],
                                                    weights=((1, w.w_extent()),)))
        return launchers

    def __call__(self, x, out=None):
        out = out if out is not None else ttnn.allocate_tensor_on_device(self.out_spec, self.mesh)
        if self.launchers is None:
            self.launchers = self.build(x, out)
        io = [x, self.cw.w.W, out]
        for ln in self.launchers:
            ln.run(io)
        return out


# ------------------------------------------------------------------------------------------------ matmul + reduce-scatter
class FusedRS:
    """One call shape of matmul_reduce_scatter: 4 step programs (M chunks each); step k >= 2's first program holds the
    RS workers (RS mode: P_{k-1} halves to the neighbours' R) and every step k >= 2 core adds its block of R
    (AMM_RESID). Launchers run with io [x, W, out]."""

    def __init__(self, cw, S, grid=(11, 9), depth=8, nslot=12):
        mesh, w = cw.mesh, cw.w
        if cw.kind != "rs":
            raise TypeError("FusedRS needs prepare_rs_weight's weight")
        self.mesh, self.cw, self.S = mesh, cw, S
        self.Nbt = cw.Nb // 32
        full = mesh.compute_with_storage_grid_size()
        self.L = ring(mesh).L
        w.act = act_variant(act_key(None), "bf16")
        w.odt = "bf16"
        w.cb_room = None
        self.act = w.act
        p = plan_2d(w, S, grid, _divisors(w.Kt), ocb=4096, min_blocks=3, rem=False, Nt=self.Nbt)
        if p is None:
            raise ValueError(f"no 2D plan on {grid} with >= 3 K blocks")
        self.t_step, self.chunks = p
        used = (max(c["grid"][0] for c in self.chunks), max(c["grid"][1] for c in self.chunks))
        self.cores = free_cores(used, (full.x, full.y), 2 * self.L)
        shp = (1, 1, S, cw.Nb)
        self.P = [_buf(mesh, "P0", shp), _buf(mesh, "P1", shp)]
        self.R = _buf(mesh, "R", shp)
        self.out_spec = ttnn.TensorSpec(ttnn.Shape(list(shp)), ttnn.bfloat16, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.DRAM)
        self.depth, self.nslot = depth, nslot
        self.launchers = None

    def _step(self, k, c, x, dst, gate_n, o_io, r):
        w, Nbt = self.cw.w, self.Nbt
        from ._bands import L1_CB_BUDGET_2D

        pcm, pcn, Mt, Nt, sub = c["pcm"], c["pcn"], c["Mt"], c.get("Nt", Nbt), c["sub"]
        budget = c.get("budget", L1_CB_BUDGET_2D) - (pcm * pcn * 2048 if k > 1 else 0)
        w.act = self.act
        prog, info = _program_2d(self.mesh, x, w, dst, c, nt0=0, budget=budget, out_nt0=c.get("nt0", 0),
                                 out_Nt_full=Nbt, w_runs=step_runs(r, k, Nbt, c.get("nt0", 0), Nt))
        ks = list(prog.kernels)
        nbx, nby = info["nbx"], info["nby"]
        mm = [(x_, y_) for y_ in range(nby) for x_ in range(nbx)]
        slots = _slots_2d(info, 0, o_io)
        if k == 1:
            return ks, list(prog.cbs), list(prog.semaphores), mm, slots
        xrs = [("XRS", "1"), ("XRS_SEM", str(RS_GATE)), ("XRS_GATE_N", str(gate_n)), ("XRS_PCM", str(pcm)),
               ("XRS_PCN", str(pcn)), ("XRS_SH", str(sub[0])), ("XRS_SW", str(sub[1])), ("XRS_RNT", str(Nbt)),
               ("XRS_CB", str(RS_CB))]
        ra = self.R.buffer_address()

        def blk(x_, y_):
            return [ra, c["mt0"] + y_ * pcm, c.get("nt0", 0) + x_ * pcn, min(pcm, Mt - y_ * pcm), min(pcn, Nt - x_ * pcn)]

        for kd in ks:
            src = os.path.basename(kd.kernel_source)
            if src == "mm2d_in0_sender.cpp":
                kd.kernel_source = os.path.join(KDIR, "xfu_in0_sender.cpp")
                kd.defines = list(kd.defines) + xrs
                for x_, y_ in _cores_of(kd):
                    a = list(kd.runtime_args[x_][y_])[:8]
                    kd.runtime_args[x_][y_] = a + [0] * (8 - len(a)) + blk(x_, y_)
            elif src == "tt_mm2d_in0_receiver.cpp":
                kd.kernel_source = os.path.join(KDIR, "xrs_in0_receiver.cpp")
                kd.defines = list(kd.defines) + xrs
                for x_, y_ in _cores_of(kd):
                    kd.runtime_args[x_][y_] = list(kd.runtime_args[x_][y_])[:2] + blk(x_, y_)
            elif src == "mm2d_compute.cpp":
                kd.defines = list(kd.defines) + [("AMM_RESID", "1")]
                kd.named_compile_time_args = list(kd.named_compile_time_args) + [("cb_resid", RS_CB)]
        allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nbx - 1, nby - 1))])
        cbs = list(prog.cbs) + [ttnn.CBDescriptor(
            total_size=pcm * pcn * 2048, core_ranges=allc,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=RS_CB, data_format=ttnn.bfloat16, page_size=2048)])]
        sems_ = list(prog.semaphores) + [ttnn.SemaphoreDescriptor(id=RS_GATE, core_ranges=allc, initial_value=0)]
        return ks, cbs, sems_, mm, slots

    def build(self, x, out):
        w = self.cw.w
        launchers = []
        P, R = self.P, self.R
        for k in (1, 2, 3, 4):
            dst = out if k == 4 else P[(k - 1) % 2]
            for i, c in enumerate(self.chunks):
                # the output is io 2 (step 4); steps 1-3 write P (a constant buffer). The matmul differs per die only
                # in its in1 segment args (the step's two half blocks): one SPMD program after MeshLauncher's tables.
                parts = [self._step(k, c, x, dst, 2 * self.L if i == 0 else 0, 2 if k == 4 else None, r)
                         for r in range(N)]
                slots, mm = parts[0][4], parts[0][3]
                if k > 1 and i == 0:
                    vxy = [self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(*xy)) for xy in mm]
                    src = P[(k - 2) % 2]
                    # one summed R gate is exact here (X6): one phase per program, so each of the 2L workers
                    # raises it once and 2L increments mean every worker's share has landed
                    spec = Spec(self.S // 32, self.Nbt // 2, self.L, depth=self.depth, nslot=self.nslot,
                                mode=2 | 4096, cores=self.cores, gate_cores=[(v.x, v.y) for v in vxy],
                                gate_sems=(RS_GATE, RS_GATE, RS_GATE), sem_base=WORKER_SEM_BASE)
                    hw, nbt = self.Nbt // 2, self.Nbt
                    spec.strides = lambda d, hw=hw, nbt=nbt: (nbt, d * hw, nbt, d * hw)
                    progs = die_programs(self.mesh, spec, src.buffer_address(), R.buffer_address(),
                                         lambda r, parts=parts: parts[r][:3])
                else:
                    progs = [(r, ring(self.mesh).coords[r],
                              ttnn.ProgramDescriptor(kernels=parts[r][0], semaphores=parts[r][2], cbs=parts[r][1]))
                             for r in range(N)]
                launchers.append(_dispatch.MeshLauncher(self.mesh, progs, slots, [x, w.W, out],
                                                        weights=((1, w.w_extent()),)))
        return launchers

    def __call__(self, x, out=None):
        out = out if out is not None else ttnn.allocate_tensor_on_device(self.out_spec, self.mesh)
        if self.launchers is None:
            self.launchers = self.build(x, out)
        io = [x, self.cw.w.W, out]
        for ln in self.launchers:
            ln.run(io)
        return out


class FusedRS1:
    """matmul_reduce_scatter as ONE multi-phase program per M chunk of the plan (X2; X3: M-chunked plans): the 2D
    kernels loop over the 4 steps as phases (batch = 4 in the writers, XRS_NPH = 4 in the in0 kernels and the compute)
    on one grid, so a phase's fill and output tail overlap its neighbours' instead of being paid by 4 programs
    (FusedRS). Chunk c (rows [mt0, mt0 + Mt_c)) writes phase k's partial to rows mt0 + k Mt_c of the stacked partials
    P [3 S, Nb] (phases 1-3; the writers' batch stride) or to the output (phase 4); each writer core raises the RS
    workers' WRITTEN counter after phases 1-3, the workers send P_k's halves to the same rows of the neighbours'
    stacked R [3 S, Nb] while the next phases run, and phases 2-4 add their R block before their last K block (one
    gate per RS worker, each raised once per phase that has landed on its link; X6: a gate summed over the workers
    opened on a half-written R when one neighbour ran a phase ahead of the other). Chunks run as consecutive programs, each with its own RS workers (the ready handshake
    orders a chunk's writes into R after the neighbour's previous chunk). Launchers run with io [x, W, out]."""

    def __init__(self, cw, S, grid=(11, 9), depth=8, nslot=12, max_chunks=4):
        mesh, w = cw.mesh, cw.w
        if cw.kind != "rs":
            raise TypeError("FusedRS1 needs prepare_rs_weight's weight")
        self.mesh, self.cw, self.S = mesh, cw, S
        self.Nbt = cw.Nb // 32
        full = mesh.compute_with_storage_grid_size()
        self.L = ring(mesh).L
        w.act = act_variant(act_key(None), "bf16")
        w.odt = "bf16"
        w.cb_room = None
        self.act = w.act
        p = plan_2d(w, S, grid, _divisors(w.Kt), ocb=4096, min_blocks=RS1_MIN_BLOCKS, rem=False, Nt=self.Nbt)
        if p is None:
            raise ValueError(f"FusedRS1: no 2D plan on {grid} with >= {RS1_MIN_BLOCKS} K blocks")
        self.t_step, self.chunks = p
        at = 0
        for c in self.chunks:  # M chunks only, contiguous, full N each
            if c["mt0"] != at or c.get("nt0", 0) != 0 or c.get("Nt", self.Nbt) != self.Nbt:
                raise ValueError(f"FusedRS1 needs M chunks over the full N, got {[(c['mt0'], c.get('nt0')) for c in self.chunks]}")
            at += c["Mt"]
        if at != S // 32 or len(self.chunks) > max_chunks:
            raise ValueError(f"FusedRS1: chunks {[c['Mt'] for c in self.chunks]} for Mt {S // 32}")
        # X8: worker placement and sender NoC per chunk priced as the decoupled RS's (choose_workers, FusedRS1's own
        # loops): distinct rows with the senders on NoC0 where the plan leaves a free column. X3's free row with NoC1
        # senders put every sender's route on the Ethernet row's west-bound links, which the receiving routers' writes
        # to banks 0 / 4 cross since X7 (fabric headers on the NoC1 doors); measured wo / down 512-2048 on p04t03,
        # fixed kernels: 2-5 % faster than the free row, and faster than it before X7 too (DESIGN.md §2.17.X8)
        picks = [choose_workers(mesh, w, tuple(c["grid"]), self.L, snd_us=XRS_SND_US, rd_us=XRS_RD_US,
                                ret_us=XRS_RET_US) for c in self.chunks]
        self.cores = [p_[0] for p_ in picks]
        self.noc = [p_[1] for p_ in picks]
        self.t_pkt = [p_[2] for p_ in picks]
        self.place_table = [p_[3] for p_ in picks]
        self.P = _buf(mesh, "PS3", (1, 1, 3 * S, cw.Nb))
        self.R = _buf(mesh, "RS3", (1, 1, 3 * S, cw.Nb))
        self.out_spec = ttnn.TensorSpec(ttnn.Shape([1, 1, S, cw.Nb]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                        buffer_type=ttnn.BufferType.DRAM)
        self.depth, self.nslot = depth, nslot
        self.launchers = None

    def _die(self, r, x, c):
        """die r's matmul part of chunk c: (kernels, prog, info, nbx, nby, per-phase in1 segment rows)"""
        from ._bands import L1_CB_BUDGET_2D

        w, Nbt = self.cw.w, self.Nbt
        pcm, pcn = c["pcm"], c["pcn"]
        budget = c.get("budget", L1_CB_BUDGET_2D) - pcm * pcn * 2048
        w.act = self.act
        built = [_program_2d(self.mesh, x, w, self.P, c, nt0=0, budget=budget, out_nt0=0, out_Nt_full=Nbt,
                             w_runs=step_runs(r, k, Nbt)) for k in (1, 2, 3, 4)]
        prog, info = built[0]
        ks = list(prog.kernels)
        nbx, nby = info["nbx"], info["nby"]
        segs = []  # per phase, per in1 sender core x: the segment list [n, (bank, addr, stride, w) * n]
        for pk, _ in built:
            kd = next(k for k in pk.kernels if os.path.basename(k.kernel_source) == "mm2d_in1_sender_writer.cpp")
            row = {}
            for x_, y_ in _cores_of(kd):
                a = list(kd.runtime_args[x_][y_])
                n = a[21]
                row[x_] = a[21:22 + 4 * n]
            segs.append(row)
        return ks, prog, info, nbx, nby, segs

    def _build_chunk(self, x, out, ci):
        from ._bands import L1_CB_BUDGET_2D

        Nbt, S, c, cores = self.Nbt, self.S, self.chunks[ci], self.cores[ci]
        pcm, pcn, sub = c["pcm"], c["pcn"], c["sub"]
        Mt, Nt, mt0 = c["Mt"], c.get("Nt", Nbt), c["mt0"]
        wxy = [self.mesh.worker_core_from_logical_core(q) for q in cores]
        dies = [self._die(r, x, c) for r in range(N)]
        maxseg = max(len(rw[x_]) // 4 for d in dies for rw in d[5] for x_ in rw)
        php = Mt * Nbt  # pages per phase (the writers' batch stride Mt NFo)
        # X6: one R gate per RS worker (XRS_GATE_PW, ids RS_GATE + d L + link): phase k's R is complete only when
        # every worker's own count has reached k + 1 (a summed gate let one neighbour's phase k + 1 stand in for the
        # other neighbour's missing share of phase k: DESIGN.md §2.17.X6)
        xrs = [("XRS", "1"), ("XRS_SEM", str(RS_GATE)), ("XRS_GATE_N", str(2 * self.L)), ("XRS_GATE_PW", "1"),
               ("XRS_PCM", str(pcm)), ("XRS_PCN", str(pcn)), ("XRS_SH", str(sub[0])), ("XRS_SW", str(sub[1])),
               ("XRS_RNT", str(Nbt)), ("XRS_CB", str(RS_CB)), ("XRS_NPH", "4"), ("XRS_PH0", "1"), ("XRS_RPH", str(php))]
        sig = [("XRS_SIG", "1"), ("XRS_WSEM", str(WORKER_SEM_BASE + 2)),
               ("XRS_WXY", ",".join(f"{v.x},{v.y}" for v in wxy))]
        if _debug.get("XRS_PZ") == "1":  # profiling: per-phase marks instead of per-K-block zones (X3)
            xrs.append(("XRS_PZ", "1"))
            sig.append(("XRS_PZ", "1"))
        ra, oa = self.R.buffer_address(), out.buffer_address()
        # X3: the activation held in L1 across the phases (XRS_STASH): column x of a row keeps K blocks b = x (mod nbx)
        nbx0 = dies[0][3]
        nblk = self.cw.w.Kt // c["ibw"]
        stash = -(-nblk // nbx0) * pcm * c["ibw"] * 2048
        cb_use = sum(int(d.total_size) for d in dies[0][1].cbs) + pcm * pcn * 2048
        self.stash = cb_use + stash <= L1_CB_BUDGET_2D  # X5: always where it fits (was AMM_XRS_STASH; X3)
        if self.stash:
            xs = [self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x_, 0)).x for x_ in range(nbx0)]
            xrs += [("XRS_STASH", "1"), ("XRS_NBX", str(nbx0)), ("XRS_XS", ",".join(map(str, xs))),
                    ("XRS_STCB", str(STASH_CB))]
        parts = []
        for r, (ks, prog, info, nbx, nby, segs) in enumerate(dies):
            slots = _slots_2d(info, 0, None)

            def blk(x_, y_):
                return [ra, mt0 + y_ * pcm, x_ * pcn, min(pcm, Mt - y_ * pcm), min(pcn, Nt - x_ * pcn)]

            for ki, kd in enumerate(ks):
                src = os.path.basename(kd.kernel_source)
                if src == "mm2d_in0_sender.cpp":
                    kd.kernel_source = os.path.join(KDIR, "xfu_in0_sender.cpp")
                    kd.defines = list(kd.defines) + xrs
                    for x_, y_ in _cores_of(kd):
                        a = list(kd.runtime_args[x_][y_])[:8]
                        vy = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x_, y_)).y
                        kd.runtime_args[x_][y_] = a + [0] * (8 - len(a)) + blk(x_, y_) + [vy]
                elif src == "tt_mm2d_in0_receiver.cpp":
                    kd.kernel_source = os.path.join(KDIR, "xrs_in0_receiver.cpp")
                    kd.defines = list(kd.defines) + xrs
                    for x_, y_ in _cores_of(kd):
                        kd.runtime_args[x_][y_] = list(kd.runtime_args[x_][y_])[:2] + blk(x_, y_) + [x_]
                elif src == "mm2d_compute.cpp":
                    kd.defines = list(kd.defines) + [("AMM_RESID", "1"), ("XRS_NPH", "4"), ("XRS_PH0", "1")]
                    kd.named_compile_time_args = list(kd.named_compile_time_args) + [("cb_resid", RS_CB)]
                elif src == "mm2d_in1_sender_writer.cpp":
                    ct = [int(v) for v in kd.compile_time_args]
                    ct[15] = 4  # batch = phases
                    kd.compile_time_args = ct
                    kd.defines = [d for d in kd.defines if d[0] != "IN1_MAXSEG"] + [
                        ("IN1_MAXSEG", str(maxseg)), ("XRS_NPH", "4")] + sig
                    for x_, y_ in _cores_of(kd):
                        a = list(kd.runtime_args[x_][y_])[:21]
                        tbl = []
                        for ph in range(4):
                            sg = segs[ph][x_]
                            tbl += sg + [0] * (1 + 4 * maxseg - len(sg))
                        kd.runtime_args[x_][y_] = a + tbl + [oa]
                        slots.append((ki, x_, y_, len(a) + len(tbl), 2))
                elif src == "tt_mm2d_in1_receiver_writer.cpp":
                    kd.kernel_source = os.path.join(KDIR, "xrs_in1_receiver_writer.cpp")
                    ct = [int(v) for v in kd.compile_time_args]
                    ct[6] = 4
                    kd.compile_time_args = ct
                    kd.defines = list(kd.defines) + [("XRS_NPH", "4")] + sig
                    for x_, y_ in _cores_of(kd):
                        a = list(kd.runtime_args[x_][y_])
                        kd.runtime_args[x_][y_] = a + [oa]
                        slots.append((ki, x_, y_, len(a), 2))
            allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nbx - 1, nby - 1))])
            cbs = list(prog.cbs) + [ttnn.CBDescriptor(
                total_size=pcm * pcn * 2048, core_ranges=allc,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=RS_CB, data_format=ttnn.bfloat16,
                                                            page_size=2048)])]
            if self.stash:
                cbs.append(ttnn.CBDescriptor(total_size=stash, core_ranges=allc, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=STASH_CB, data_format=ttnn.bfloat16, page_size=2048)]))
            sems_ = list(prog.semaphores) + [ttnn.SemaphoreDescriptor(id=RS_GATE + g, core_ranges=allc, initial_value=0)
                                             for g in range(2 * self.L)]
            parts.append((ks, cbs, sems_, slots, nbx, nby))
        nbx, nby = parts[0][4], parts[0][5]
        vxy = [self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x_, y_)) for y_ in range(nby) for x_ in range(nbx)]
        spec = Spec(Mt, Nbt // 2, self.L, depth=self.depth, nslot=self.nslot, mode=2 | 4096, cores=cores,
                    gate_cores=[(v.x, v.y) for v in vxy], gate_sems="per_worker", sem_base=WORKER_SEM_BASE)
        spec.swap = self.noc[ci] == 0  # X8: sender on NoC0 = xag_wr on NCRISC, xag_rd on BRISC (K1; _kd)
        hw = Nbt // 2
        spec.strides = lambda d, hw=hw, nbt=Nbt: (nbt, d * hw, nbt, d * hw)
        spec.nph_rs, spec.php, spec.nwr, spec.rs_off = 3, php, nbx * nby, mt0 * Nbt
        sk = _debug.get("XRS_SKEW")  # X6: "die:us", that die's RS readers start late (a late launch, DESIGN §2.17.X6)
        if sk:
            d_, us_ = sk.split(":")
            spec.rd_skew = [int(float(us_) * 1350) if r == int(d_) else 0 for r in range(N)]
        progs = die_programs(self.mesh, spec, self.P.buffer_address(), self.R.buffer_address(),
                             lambda r: parts[r][:3])
        return _dispatch.MeshLauncher(self.mesh, progs, parts[0][3], [x, self.cw.w.W, out],
                                      weights=((1, self.cw.w.w_extent()),))

    def build(self, x, out):
        return [self._build_chunk(x, out, ci) for ci in range(len(self.chunks))]

    def __call__(self, x, out=None):
        out = out if out is not None else ttnn.allocate_tensor_on_device(self.out_spec, self.mesh)
        if self.launchers is None:
            self.launchers = self.build(x, out)
        io = [x, self.cw.w.W, out]
        for ln in self.launchers:
            ln.run(io)
        return out


XRD_CBS = (24, 25, 26)  # FusedRSD workers: cb_p, cb_r, cb_o
XRD_NSP = 24  # cb_p / cb_r slots (pairs); debug hook XRD_NSP
# pairs of reads in flight per worker (groups of B, one trid each); debug hook XRD_DEPTH. X5: 8, not 16. The readers'
# NoC1 DRAM reads share the NoC1 doors with the matmul's NoC1 output writers, and a door holds ~6.5 accepted requests
# (N9 REQ_DOOR_ACC) with the rest queued per entry link: 4 workers x 2 reads x DEPTH pairs over 8 doors = DEPTH reads
# per door. At 16 the RS reads crowd the writers out, the matmul's last phases stretch (wo 2048 eager: phase 3 67 us
# vs 53, its writes done at 245 vs 216 us) and the call ends later (290 vs 278 us); at 4 the readers bind (DESIGN
# §2.17.X5)
XRD_DEPTH = 8
XRD_NSO = 8  # cb_o slots (pairs)


class FusedRSD:
    """matmul_reduce_scatter with the reduction decoupled from the matmul (X4; X3's design, DESIGN.md §2.17.X4): one
    program per M chunk of the plan. The matmul is FusedRS1's multi-phase 2D program without the residual: it computes
    the 4 ring steps' blocks (step_blocks) as phases and writes every phase's partial to the stacked P [4 S, Nb]
    (chunk c, phase k at rows mt0 + k Mt_c), raising the workers' WRITTEN counter after each; it never waits for a
    transfer. The 2L workers (kernels/xrd_*.cpp, one per (direction, link)) do the ring reduction on their own RISCs:
    stage 0 sends P_0's half to the neighbour's stacked R [3 S, Nb], stages 1-2 add the arrived R_{k-1} pair to P_k's
    (TRISC) and send the sum on, stage 3 adds R_2 to P_3 and writes the output. The 3 transfer hops pipeline at packet
    granularity behind the matmul's phases, so a call costs ~ T_amm(N) + the last phase's chain, not 4 x (write tail +
    transfer + residual) as FusedRS1 at transfer-bound shapes (wo). Launchers run with io [x, W, out]."""

    def __init__(self, cw, S, grid=(11, 9), depth=None, max_chunks=4):
        mesh, w = cw.mesh, cw.w
        depth = int(_debug.get("XRD_DEPTH", XRD_DEPTH)) if depth is None else depth
        self.nsp = int(_debug.get("XRD_NSP", XRD_NSP))
        if cw.kind != "rs":
            raise TypeError("FusedRSD needs prepare_rs_weight's weight")
        self.mesh, self.cw, self.S = mesh, cw, S
        self.Nbt = cw.Nb // 32
        full = mesh.compute_with_storage_grid_size()
        self.L = ring(mesh).L
        if 2 * self.L != 4:
            raise ValueError("FusedRSD signals 4 workers (2 links each way)")
        w.act = act_variant(act_key(None), "bf16")
        w.odt = "bf16"
        w.cb_room = None
        self.act = w.act
        if self.Nbt % 8:
            raise ValueError("FusedRSD: bank pairs need Nb / 32 % 8 == 0")
        p = plan_2d(w, S, grid, _divisors(w.Kt), Nt=self.Nbt, m_mult=rsd_mult(self.Nbt))
        if p is None:
            raise ValueError(f"FusedRSD: no 2D plan on {grid} with chunk rows a multiple of {rsd_mult(self.Nbt)}")
        self.t_step, self.chunks = p
        at = 0
        for c in self.chunks:
            if c["mt0"] != at or c.get("nt0", 0) != 0 or c.get("Nt", self.Nbt) != self.Nbt:
                raise ValueError(f"FusedRSD needs M chunks over the full N, got {[(c['mt0'], c.get('nt0')) for c in self.chunks]}")
            if self.Nbt % 8 or (c["Mt"] * self.Nbt) % 16:
                raise ValueError("FusedRSD: bank pairs need Nb / 32 % 8 == 0 and Mt Nb / 32 % 16 == 0 per chunk")
            at += c["Mt"]
        if at != S // 32 or len(self.chunks) > max_chunks:
            raise ValueError(f"FusedRSD: chunks {[c['Mt'] for c in self.chunks]} for Mt {S // 32}")
        # X4 task 3: worker placement and sender NoC per chunk from route pricing (choose_workers)
        # X8: never the free row with NoC0 senders unless forced: it stalled the device at wo 512 with the X7 kernels
        # (twice on p04t03; DESIGN.md §4 X8-4); it is never the cheapest anyway (priced a tie with row + NoC1,
        # measured 3-50 % slower: X4, X8)
        picks = [choose_workers(mesh, w, tuple(c["grid"]), self.L, exclude=(("row", 0),)) for c in self.chunks]
        # X9 (X4-1 (b)): the placement whose whole call price_rsd prices cheapest (the readers' NoC1 door turns delay
        # the matmul's writes), not the cheapest worker loop alone; debug hooks XRD_PLACE / XRD_NOC still force
        want = price_rsd(cw, S, grid=grid).get("picks") or [None] * len(picks)
        for i, ((_, _, _, tab), pk) in enumerate(zip(picks, want)):
            e = next((e for e in tab if (e["place"], e["noc"]) == pk), None)
            if e is not None:
                picks[i] = ([ttnn.CoreCoord(*q) for q in e["cores"]], e["noc"], e["t_pair"], tab)
        self.cores = [p_[0] for p_ in picks]
        self.noc = [p_[1] for p_ in picks]
        self.t_pkt = [p_[2] for p_ in picks]
        self.place_table = [p_[3] for p_ in picks]
        # X4: finisher cores take the last stage (R_2 + P_3 -> output) off the fabric workers (debug hook XRD_FIN=0: off)
        self.fins = []
        for c, cs in zip(self.chunks, self.cores):
            fin = None
            if _debug.get("XRD_FIN", "1") == "1":
                used = {(q.x, q.y) for q in cs}
                free = [q for q in free_cores(tuple(c["grid"]), (full.x, full.y),
                                              (full.x * full.y) - c["grid"][0] * c["grid"][1])
                        if (q.x, q.y) not in used]
                fin = free[:2 * self.L] if len(free) >= 2 * self.L else None
            self.fins.append(fin)
        self.P = _buf(mesh, "PD4", (1, 1, 4 * S, cw.Nb))
        self.R = _buf(mesh, "RD3", (1, 1, 3 * S, cw.Nb))
        self.out_spec = ttnn.TensorSpec(ttnn.Shape([1, 1, S, cw.Nb]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                        buffer_type=ttnn.BufferType.DRAM)
        self.depth = depth
        self.launchers = None

    def _die(self, r, x, c):
        """die r's matmul part of chunk c: (kernels, prog, info, nbx, nby, per-phase in1 segment rows)"""
        w, Nbt = self.cw.w, self.Nbt
        w.act = self.act
        built = [_program_2d(self.mesh, x, w, self.P, c, nt0=0, out_nt0=0, out_Nt_full=Nbt,
                             w_runs=rsd_runs(r, k, Nbt)) for k in (1, 2, 3, 4)]
        prog, info = built[0]
        segs = []
        for pk, _ in built:
            kd = next(k for k in pk.kernels if os.path.basename(k.kernel_source) == "mm2d_in1_sender_writer.cpp")
            row = {}
            for x_, y_ in _cores_of(kd):
                a = list(kd.runtime_args[x_][y_])
                n = a[21]
                row[x_] = a[21:22 + 4 * n]
            segs.append(row)
        return list(prog.kernels), prog, info, info["nbx"], info["nby"], segs

    def _workers(self, ci, nwr, oa):
        """per die: the 2L worker kernels (reader, compute, sender w/o fabric args) and, with finishers, the 2L finisher
        kernels (reader, compute, output writer); their CBs and semaphores. -> (kernels(conn), cbs, sems)"""
        Nbt, c, cores, fins = self.Nbt, self.chunks[ci], self.cores[ci], self.fins[ci]
        Mt, mt0 = c["Mt"], c["mt0"]
        allw = cores + (fins or [])
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(q, q) for q in allw])
        cbp, cbr, cbo = XRD_CBS
        cbs = [ttnn.CBDescriptor(total_size=n * 4096, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)])
            for i, n in ((cbp, self.nsp), (cbr, self.nsp), (cbo, XRD_NSO))]
        # WRITTEN (id 9) and, with finishers, id 10: the finisher's local copy of its worker's arrival counter / the
        # worker's "finisher done" count (xrd_rd.cpp REMOTE)
        sems_ = [ttnn.SemaphoreDescriptor(id=WORKER_SEM_BASE + 2, core_ranges=crs, initial_value=0),
                 ttnn.SemaphoreDescriptor(id=WORKER_SEM_BASE + 3, core_ranges=crs, initial_value=0)]
        arr, rdy = sems(self.mesh, cores)
        arr_f = 0  # finishers poll their worker's counter (no counter of their own)
        vxy = [self.mesh.worker_core_from_logical_core(q) for q in cores]
        fxy = [self.mesh.worker_core_from_logical_core(q) for q in fins] if fins else [ttnn.CoreCoord(0, 0)] * len(cores)
        cc = ttnn.ComputeConfigDescriptor()
        cc.fp32_dest_acc_en = False  # every hop's sum is packed to bf16; a bf16 Dst holds 8 tiles (xrd_add.cpp batches)
        L = self.L
        # sender on NoC0: it runs on NCRISC (the reader config's NoC) and the reader on BRISC (never two RISCs of a core
        # on one NoC)
        snd0 = self.noc[ci] == 0
        split = 1 if fins else 0

        def ct(link, d, fin):
            # 19 K0, 20 K1, 21 FIN (this core writes the output), 22 ARR0, 23 SPLIT (xrd_common.h)
            rng = [3, 4, 1, 1] if fin else ([0, 3, 0, 1] if split else [0, 4, 1, 1])
            return [Mt, Nbt // 2, L, link, d, Nbt, Mt * Nbt, mt0 * Nbt, nwr, 8, self.depth, WORKER_SEM_BASE + 2,
                    cbp, cbr, cbo, 2048, self.nsp, XRD_NSO, 4] + rng + [split]

        def one(core, args, rt, kind):
            src = {"rd": "xrd_rd.cpp", "add": "xrd_add.cpp", "wr": "xrd_wr.cpp", "fin": "xrd_fin.cpp",
                   "frd": "xrd_rd.cpp"}[kind]
            cfg = {"rd": ttnn.WriterConfigDescriptor() if snd0 else ttnn.ReaderConfigDescriptor(),
                   "wr": ttnn.ReaderConfigDescriptor() if snd0 else ttnn.WriterConfigDescriptor(), "add": cc,
                   "frd": ttnn.ReaderConfigDescriptor(), "fin": ttnn.WriterConfigDescriptor()}[kind]
            kk = {"frd": "rd", "fin": "wr"}.get(kind, kind)
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]), compile_time_args=[int(a) for a in args],
                defines=([("XRD_ACCT", "1")] if kk != "add" and _debug.get("XRD_ACCT") == "1" else []) + (
                    [("XRD_DELAY", _debug.get(f"XRD_{kk.upper()}_DELAY"))]
                    if _debug.get(f"XRD_{kk.upper()}_DELAY") else []) + (
                    [(f"XRD_DBG_{v}", "1") for v in _debug.get("XRD_DBG", "").split("+") if v]
                    if kind == _debug.get("XRD_DBG_K", "frd") else []),
                runtime_args=[(core, [int(a) for a in rt])] if rt is not None else [], config=cfg)

        P, R = self.P.buffer_address(), self.R.buffer_address()
        idx = [(d, link) for d in (0, 1) for link in range(L)]

        def kernels(conn):
            ks = [one(cores[d * L + l], ct(l, d, False), [P, R, arr], "rd") for d, l in idx]
            ks += [one(cores[d * L + l], ct(l, d, False), None, "add") for d, l in idx]
            for d, l in idx:
                i = d * L + l
                opp = vxy[(1 - d) * L + l]
                ks.append(one(cores[i], ct(l, d, False), [R, oa, arr, rdy, opp.x, opp.y, fxy[i].x, fxy[i].y, arr_f]
                              + list(conn[i]), "wr"))
            if fins:
                ks += [one(fins[d * L + l], ct(l, d, True), [P, R, arr, vxy[d * L + l].x, vxy[d * L + l].y], "frd")
                       for d, l in idx]
                ks += [one(fins[d * L + l], ct(l, d, True), None, "add") for d, l in idx]
                ks += [one(fins[d * L + l], ct(l, d, True), [0, oa], "fin") for d, l in idx]
            return ks

        return kernels, cbs, sems_

    def _build_chunk(self, x, out, ci):
        from ._bands import L1_CB_BUDGET_2D

        Nbt, c, cores = self.Nbt, self.chunks[ci], self.cores[ci]
        pcm, pcn = c["pcm"], c["pcn"]
        wxy = [self.mesh.worker_core_from_logical_core(q) for q in cores + (self.fins[ci] or [])]
        dies = [self._die(r, x, c) for r in range(N)]
        maxseg = max(len(rw[x_]) // 4 for d in dies for rw in d[5] for x_ in rw)
        sig = [("XRS_SIG", "1"), ("XRS_WSEM", str(WORKER_SEM_BASE + 2)), ("XRS_ALLSTACK", "1"),
               ("XRS_WXY", ",".join(f"{v.x},{v.y}" for v in wxy))]
        xrs = [("XRS_NPH", "4")]
        if _debug.get("XRS_PZ") == "1":  # profiling: per-phase marks (as FusedRS1)
            xrs.append(("XRS_PZ", "1"))
            sig.append(("XRS_PZ", "1"))
        nbx0 = dies[0][3]
        nblk = self.cw.w.Kt // c["ibw"]
        stash = -(-nblk // nbx0) * pcm * c["ibw"] * 2048
        cb_use = sum(int(d.total_size) for d in dies[0][1].cbs)
        self.stash = cb_use + stash <= L1_CB_BUDGET_2D  # X5: always where it fits (was AMM_XRS_STASH; X3)
        if self.stash:
            xs = [self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x_, 0)).x for x_ in range(nbx0)]
            xrs += [("XRS_STASH", "1"), ("XRS_NBX", str(nbx0)), ("XRS_XS", ",".join(map(str, xs))),
                    ("XRS_STCB", str(STASH_CB))]
        pa = self.P.buffer_address()
        parts = []
        for r, (ks, prog, info, nbx, nby, segs) in enumerate(dies):
            slots = _slots_2d(info, 0, None)
            for ki, kd in enumerate(ks):
                src = os.path.basename(kd.kernel_source)
                if src == "mm2d_in0_sender.cpp":
                    kd.kernel_source = os.path.join(KDIR, "xfu_in0_sender.cpp")
                    kd.defines = list(kd.defines) + xrs
                    for x_, y_ in _cores_of(kd):
                        a = list(kd.runtime_args[x_][y_])[:8]
                        vy = self.mesh.worker_core_from_logical_core(ttnn.CoreCoord(x_, y_)).y
                        kd.runtime_args[x_][y_] = a + [0] * (8 - len(a)) + [0] * 5 + [vy]
                elif src == "tt_mm2d_in0_receiver.cpp":
                    kd.kernel_source = os.path.join(KDIR, "xrs_in0_receiver.cpp")
                    kd.defines = list(kd.defines) + xrs
                    for x_, y_ in _cores_of(kd):
                        kd.runtime_args[x_][y_] = list(kd.runtime_args[x_][y_])[:2] + [0] * 5 + [x_]
                elif src == "mm2d_compute.cpp":
                    kd.defines = list(kd.defines) + [("XRS_NPH", "4")]
                elif src == "mm2d_in1_sender_writer.cpp":
                    ct = [int(v) for v in kd.compile_time_args]
                    ct[15] = 4  # batch = phases
                    kd.compile_time_args = ct
                    kd.defines = [d for d in kd.defines if d[0] != "IN1_MAXSEG"] + [
                        ("IN1_MAXSEG", str(maxseg)), ("XRS_NPH", "4")] + sig
                    for x_, y_ in _cores_of(kd):
                        a = list(kd.runtime_args[x_][y_])[:21]
                        tbl = []
                        for ph in range(4):
                            sg = segs[ph][x_]
                            tbl += sg + [0] * (1 + 4 * maxseg - len(sg))
                        kd.runtime_args[x_][y_] = a + tbl + [pa]
                elif src == "tt_mm2d_in1_receiver_writer.cpp":
                    kd.kernel_source = os.path.join(KDIR, "xrs_in1_receiver_writer.cpp")
                    ct = [int(v) for v in kd.compile_time_args]
                    ct[6] = 4
                    kd.compile_time_args = ct
                    kd.defines = list(kd.defines) + [("XRS_NPH", "4")] + sig
                    for x_, y_ in _cores_of(kd):
                        kd.runtime_args[x_][y_] = list(kd.runtime_args[x_][y_]) + [pa]
            cbs = list(prog.cbs)
            if self.stash:
                allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nbx - 1, nby - 1))])
                cbs.append(ttnn.CBDescriptor(total_size=stash, core_ranges=allc, format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=STASH_CB, data_format=ttnn.bfloat16, page_size=2048)]))
            parts.append((ks, cbs, list(prog.semaphores), slots, nbx, nby))
        nbx, nby = parts[0][4], parts[0][5]
        wk, wcbs, wsems = self._workers(ci, nbx * nby, out.buffer_address())
        geo = ring(self.mesh)
        L = self.L
        progs = []
        for r in range(N):
            ks, cbs, sems_ = parts[r][:3]
            seed = ttnn.ProgramDescriptor(kernels=list(ks) + wk([[]] * (2 * L)), semaphores=list(sems_) + wsems,
                                          cbs=list(cbs) + wcbs)
            conn = []
            for d in (0, 1):
                o = (r + 1) % N if d == 0 else (r - 1) % N
                for link in range(L):
                    li = geo.links[(r, o)][link]
                    conn.append(list(ttnn.setup_fabric_connection(self.mesh, geo.nodes[r], geo.nodes[o], li, seed,
                                                                  cores[d * L + link])))
            progs.append((r, geo.coords[r], ttnn.ProgramDescriptor(kernels=list(ks) + wk(conn),
                                                                   semaphores=list(seed.semaphores),
                                                                   cbs=list(seed.cbs))))
        slots = list(parts[0][3])
        nk = len(parts[0][0])
        # the output address (arg 1, built with this call's): io 2, on the finishers' writers (else the senders')
        if self.fins[ci]:
            for i, q in enumerate(self.fins[ci]):
                slots.append((nk + 6 * 2 * L - 2 * L + i, q.x, q.y, 1, 2))
        for i, q in enumerate(cores):
            slots.append((nk + 4 * L + i, q.x, q.y, 1, 2))
        return _dispatch.MeshLauncher(self.mesh, progs, slots, [x, self.cw.w.W, out],
                                      weights=((1, self.cw.w.w_extent()),))

    def build(self, x, out):
        return [self._build_chunk(x, out, ci) for ci in range(len(self.chunks))]

    def __call__(self, x, out=None):
        out = out if out is not None else ttnn.allocate_tensor_on_device(self.out_spec, self.mesh)
        if self.launchers is None:
            self.launchers = self.build(x, out)
        io = [x, self.cw.w.W, out]
        for ln in self.launchers:
            ln.run(io)
        return out


# ------------------------------------------------------------------------------------------------ standalone gather
class AllGather:
    """Own ring all-gather (the split path): G [1, 1, S, 4 K] per die in its ring order (kbw: slices 1 / 2 interleaved,
    as the CollectiveWeight's K order), one program per call."""

    def __init__(self, mesh, S, K, kbw=None, depth=8, nslot=12, cores=None, ch=8, ilv=ILV):
        self.mesh, self.S, self.K = mesh, S, K
        L = ring(mesh).L
        self.s = Spec(S // 32, K // 32, L, depth=depth, nslot=nslot, mode=1, cores=cores, ch=ch, kbw=kbw,
                      ilv=ilv if kbw else 0)
        self.s.swap = True  # X7: senders on NoC0 (see _kd); the debug hook CCL_SWAP=0 restores NoC1 senders
        self.spec = ttnn.TensorSpec(ttnn.Shape([1, 1, S, 4 * K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.DRAM)
        self.ln = None

    def __call__(self, x, g=None):
        g = g if g is not None else ttnn.allocate_tensor_on_device(self.spec, self.mesh)
        if self.ln is None:
            progs = die_programs(self.mesh, self.s, x.buffer_address(), g.buffer_address())
            self.ln = _dispatch.MeshLauncher(self.mesh, progs, worker_slots(0, self.s, x_io=0, g_io=1), [x, g])
        self.ln.run([x, g])
        return g


# ------------------------------------------------------------------------------------------------ public API
def _x_check(x, mesh):
    shp = list(x.shape)
    if len(shp) != 4 or shp[0] != 1 or shp[1] != 1 or shp[2] % 32:
        raise ValueError(f"x must be [1, 1, S, K'] per die with S a multiple of 32, got {shp}")
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or list(x.tile.tile_shape) != [32, 32]:
        raise ValueError(f"x must be bfloat16 in TILE layout with 32x32 tiles, got {x.dtype}, {x.layout}, "
                         f"tile {list(x.tile.tile_shape)}")
    return shp[2]


def _x_sig(x):
    """x's placement in the call cache key (FIX-1): (buffer type, memory layout)."""
    mc = x.memory_config()
    return mc.buffer_type, mc.memory_layout


def _x_dram(x, sig):
    """x as the fused kernels read it: DRAM-interleaved pages (the gather reader's page_noc, xag_common.h: page p in
    bank p % 8; the 2D in0 sender's IN0_DRAM is fixed when a call shape is built). Any other placement (L1
    interleaved, L1 sharded) is first copied to DRAM interleaved (one ttnn.to_memory_config, freed after the call;
    FIX-1, 2026-11-27). A DRAM-interleaved x is returned as is. sig: _x_sig(x)."""
    if sig == (ttnn.BufferType.DRAM, ttnn.TensorMemoryLayout.INTERLEAVED):
        return x
    return ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)


def _mesh_check(mesh):
    if tuple(int(v) for v in mesh.shape) != (1, N):
        raise ValueError(f"the fused collectives need the (1, {N}) mesh, got {tuple(mesh.shape)}")


def all_gather_matmul(x, w, *, activation=None):
    """y_r = act(gather(x) @ W_r) on every die r of the (1, 4) ring: x [1, 1, S, K/4] per die (the activation sharded
        on its last dim, as for tt-metal's all_gather_minimal_matmul_async), w from prepare_ag_weight. The path is priced
    per call shape (choose_ag: "fused" = one program of gather workers + automatmul, "split" = own gather, then
    automatmul.matmul); debug hook AG_PATH forces one. Returns [1, 1, S, N'] per die (swiglu: N' / 2), bf16, DRAM.
    x may be DRAM or L1 interleaved or L1 sharded: both paths read DRAM-interleaved pages, so any other placement is
    copied to DRAM interleaved first (_x_dram)."""
    from . import matmul

    if not isinstance(w, CollectiveWeight) or w.kind != "ag":
        raise TypeError("w must come from automatmul.prepare_ag_weight")
    S = _x_check(x, w.mesh)
    if x.shape[-1] != w.Ktl * 32:
        raise ValueError(f"x K = {x.shape[-1]} does not match the weight's slice {w.Ktl * 32}")
    path = _debug.get("AG_PATH")
    xs = _x_sig(x)
    key = ("ag", S, activation, xs, _debug.key())
    ent = w._calls.get(key)
    if ent is None:
        kind = path or choose_ag(w, S, activation)
        if kind == "fused":
            ent = ("fused", FusedAG(w, S, act=activation))
        else:
            ent = ("split", AllGather(w.mesh, S, w.Ktl * 32, kbw=w.kbw, ilv=w.ilv))
        w._calls[key] = ent
    xd = _x_dram(x, xs)
    try:
        if ent[0] == "fused":
            return ent[1](xd)
        g = ent[1](xd, _buf(w.mesh, "G", (1, 1, S, 4 * w.Ktl * 32)))
    finally:
        if xd is not x:
            ttnn.deallocate(xd)
    return matmul(g, w.w, activation=activation)


_RS_SEMS = {}


def tt_reduce_scatter(p, mesh):
    """tt-metal's reduce_scatter_minimal_async on the last dim (Ring, the TP axis's links, 8 workers x 8 buffers per
    link: M2's settings, AGMM.md s8) with automatmul's own global semaphores (two sets, alternating per call as
    tt_transformers' TT_CCL does; created on the first call, which must precede any trace capture)."""
    st = _RS_SEMS.get(id(mesh))
    if st is None:
        g = mesh.compute_with_storage_grid_size()
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
        st = _RS_SEMS[id(mesh)] = dict(
            i=0, rs=[[ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(3)] for _ in range(2)],
            bar=[ttnn.create_global_semaphore(mesh, crs, 0) for _ in range(2)])
    i = st["i"]
    st["i"] ^= 1
    return ttnn.experimental.reduce_scatter_minimal_async(
        p, persistent_output_buffers=None, dim=3, multi_device_global_semaphore=st["rs"][i],
        barrier_semaphore=st["bar"][i], num_links=ring(mesh).L, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        intermediate_memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ttnn.Topology.Ring, chunks_per_sync=10,
        num_workers_per_link=8, num_buffers_per_channel=8)


def matmul_reduce_scatter(x, w):
    """out_r = columns [r N/4, (r+1) N/4) of sum over dies q of x_q @ W_q, on every die r of the (1, 4) ring: x
    [1, 1, S, K_r] per die, w from prepare_rs_weight. The path is priced per call shape (choose_rs): "decoupled"
    (FusedRSD: the reduction on the RS workers beside the matmul), "fused" (FusedRS1: the reduction in the matmul's
    phases) or "split" (automatmul.matmul, then tt-metal's reduce-scatter); debug hook RS_PATH forces one.
    Returns [1, 1, S, N/4] per die, bf16, DRAM.
    x may be DRAM or L1 interleaved or L1 sharded: the fused paths read DRAM-interleaved pages, so they first copy any
    other placement to DRAM interleaved (_x_dram); the split path's automatmul.matmul takes x as it is."""
    from . import matmul

    if not isinstance(w, CollectiveWeight) or w.kind != "rs":
        raise TypeError("w must come from automatmul.prepare_rs_weight")
    S = _x_check(x, w.mesh)
    if x.shape[-1] != w.w.K:
        raise ValueError(f"x K = {x.shape[-1]} does not match the weight's per-die K {w.w.K}")
    path = _debug.get("RS_PATH")
    xs = _x_sig(x)
    key = ("rs", S, xs, _debug.key())
    ent = w._calls.get(key)
    if ent is None:
        kind = path or choose_rs(w, S)
        ent = None
        if kind == "decoupled":  # choose_rs never picks it for a plan FusedRSD cannot take (price inf); forced: raises
            ent = ("fused", FusedRSD(w, S))
        if kind == "fused":
            try:  # the single multi-phase program; the 4-program set where the plan needs several chunks
                ent = ("fused", FusedRS1(w, S))
            except ValueError:
                ent = None
            ent = ent or ("fused", FusedRS(w, S))
        elif ent is None:
            ent = ("split", None)
        w._calls[key] = ent
    if ent[0] == "fused":
        xd = _x_dram(x, xs)
        try:
            return ent[1](xd)
        finally:
            if xd is not x:
                ttnn.deallocate(xd)
    p = matmul(x, w.w)
    y = tt_reduce_scatter(p, w.mesh)
    ttnn.deallocate(p)
    return y


# ------------------------------------------------------------------------------------------------ pricing
# Per-packet costs of the gather / RS workers (DESIGN.md §2.17; X2 measurements in fp_model/x2/): a stream (one worker,
# one link, one direction) moves one 4 KB packet per T_PKT_US when the 4 streams of a die run together (the per-die
# Ethernet aggregate, 85.6 GB/s each way, binds above the sender loop); a fixed T0 per program (ready handshake, first
# read, last hop).
T_PKT_US = 0.227
T0_US = 4.0


def gather_stream_packets(Mt, Ktl, L):
    """packets per worker of a gather: own-slice share + the forwarded half of the neighbour's (2-tile packets)."""
    P = Mt * Ktl // 2
    na = -(-P // L)
    return na + -(-na // 2)


def gate_arrivals(Ktl, kbw, ilv, rows0, L, segk=None):
    """Packets a worker has received (of its link's stream, kernels/xag_common.h order) when each remote gather K block
    of chunk 0 is complete, in G's K order after the own slice: ilv 2 [s1 b0, s2 b0, s3 b0, s1 b1, ...] (slice 3 = the
    forwarded halves), ilv 1 [s1 b0, s2 b0, s1 b1, ... | s3 whole], ilv 0 [s1 | s2 | s3]. Both directions run the same
    counts (s1 from the forward stream, s2 the backward one)."""
    lc = lambda b, l=0: (b - l + L - 1) // L if b > l else 0
    nkb = Ktl // kbw
    np_ = rows0 * Ktl // 2  # chunk 0 packets
    out = []
    if segk is None:
        segk = 0 if ilv != 2 or rows0 * kbw // (2 * L) >= SEGK_MIN_PKTS else 1
    if ilv == 2 and segk == 1:  # ILV 2 layout, one sub-block: s1 / s2 per K block within A, s3 whole at the end
        ppb = rows0 * kbw // 2
        na = lc(np_)
        nb = max(lc((np_ + 1) // 2), na - lc((np_ + 1) // 2))
        for kb in range(nkb):
            out += [lc((kb + 1) * ppb)] * 2 + [na + nb]
        return out
    if ilv == 2:
        nps = rows0 * kbw // 2  # packets per K block
        seq = 0
        for kb in range(nkb):
            na = lc((kb + 1) * nps) - lc(kb * nps)
            nb = lc(kb * nps + (nps + 1) // 2) - lc(kb * nps)
            nb = max(nb, na - nb)  # the slower of the two halves (fwd: first half, bwd: second half)
            out += [seq + na, seq + na, seq + na + nb]
            seq += na + nb
        return out
    na = lc(np_)
    nb = max(lc((np_ + 1) // 2), na - lc((np_ + 1) // 2))
    if ilv == 1:
        ppb = rows0 * kbw // 2
        for kb in range(nkb):
            out += [lc((kb + 1) * ppb)] * 2
        return out + [na + nb] * nkb
    return [na] * (2 * nkb) + [na + nb] * nkb


def price_ag(w, S, activation=None, grid=(11, 9)):
    """-> dict(fused, split, amm_full, amm_grid, gather, stall) in us: fused = T_amm(grid) + the worst gate stall,
    stall = max over remote K blocks of (arrival - need) with arrivals from the per-stream packet rate and needs at the
    plan's uniform K-block pace; split = own gather + automatmul on the full grid."""
    from . import _cost2d  # noqa: F401

    cw = w
    ww = cw.w
    ww.act = act_variant(act_key(activation), "bf16")
    ww.odt = "bf16"
    ww.cb_room = None
    Mt = S // 32
    p_red = plan_2d(ww, S, grid, [d for d in _divisors(cw.kbw) if cw.kbw % d == 0])
    try:  # the split's matmul: automatmul's own choice (any mode) on the full grid, input G in DRAM
        t_full = ww.plan(S, io=(False, False))[0].t_us
    except Exception:  # noqa: BLE001
        t_full = float("inf")
    npk = gather_stream_packets(Mt, cw.Ktl, 2)
    # X9: the packet time of the placement FusedAG runs (choose_workers with the gather's loops); offline: T_PKT_US
    tp = T_PKT_US
    if p_red is not None and getattr(cw, "mesh", None) is not None:
        used = (max(c["grid"][0] for c in p_red[1]), max(c["grid"][1] for c in p_red[1]))
        tp = choose_workers(cw.mesh, ww, used, ring(cw.mesh).L, snd_us=XAG_SND_US, rd_us=XAG_RD_US,
                            ret_us=XAG_RET_US)[2]
    t_g = T0_US + npk * T_PKT_US  # the split's standalone gather (AllGather's own placement), as before
    if p_red is None:
        return dict(fused=float("inf"), split=t_g + t_full, gather=t_g)
    t_red, chunks = p_red
    t0 = chunks[0]["t_us"]
    # X9: the gather's loops are cycles (eager profiles converted at F_LOOP_GHZ, as the RS workers'): at the clock of
    # program 0's matmul (its own 2D clock solve, the call's activity) each takes us x F_LOOP_GHZ / f (p01t01, x9 10_ag:
    # gdn_out 2048 gather priced 265.5 us at 1.35 GHz vs 365 measured; at the plan's 1.061 GHz 337)
    sc = F_LOOP_GHZ / (chunks[0]["terms"].get("clk") or F_LOOP_GHZ)
    rows0 = chunks[0]["Mt"] if len(chunks) > 1 and chunks[0].get("nt0", 0) == 0 and chunks[0]["mt0"] == 0 else Mt
    arr = gate_arrivals(cw.Ktl, cw.kbw, cw.ilv, rows0, 2)
    nkb = cw.Ktl // cw.kbw
    # the in0 K order over gather K blocks: own (no wait), then the remote ones in G's order; a block is needed when the
    # uniform K loop of program 0 (t0) reaches it; the program is late by the worst (arrival - need)
    stall = max([0.0] + [(T0_US + n * tp) * sc - t0 * (nkb + j) / (4 * nkb) for j, n in enumerate(arr)])
    # program 0 also ends no earlier than the whole gather (its workers wait for every arrival)
    t_fused = max(t0 + stall, (T0_US + npk * tp) * sc) + (t_red - t0)
    return dict(fused=t_fused, split=t_g + t_full, amm_full=t_full, amm_grid=t_red, gather=(T0_US + npk * tp) * sc,
                stall=stall, clk=F_LOOP_GHZ / sc)


def choose_ag(w, S, activation=None):
    p = price_ag(w, S, activation)
    return "fused" if p["fused"] <= p["split"] else "split"


def _dram_bw():
    """per-die DRAM rate for 2 KB page-interleaved traffic, bytes per us: 8 channels x CH_PG_GBPS (_cost2d: the 2 KB
    page request's channel rate, MEAS_dm s2 run A, 54.5 GB/s). X3 (DESIGN §2.17.X3): the RS phases move 17.4 / 25.3 MB
    in 44 / 60 us = 395-420 GB/s, against 436 here."""
    from . import _cost2d

    return 8 * _cost2d.C["CH_PG_GBPS"] * 1e3


def rs_phase_bytes(w, Mt, stash, rs_reads=3):
    """DRAM bytes of one phase of the multi-phase RS program per die: (phase 0, later phases). A phase reads a quarter
    of the weight, the activation (phase 0 only when it stays in L1: XRS_STASH) and writes its [Mt, N / 4] partial;
    from phase 1 on the reduce-scatter adds rs_reads x the partial's bytes (FusedRS1: the workers' P read, the
    neighbours' R write into this die, the consumers' R read; FusedRSD: P read, R write, R read by the workers)."""
    (r0, w0), (r1, w1) = rs_phase_rw(w, Mt, stash, rs_reads)
    return r0 + w0, r1 + w1


def rs_phase_rw(w, Mt, stash, rs_reads=3):
    """rs_phase_bytes split into (read bytes, write bytes) per phase: ((phase 0), (later phases)). Of the rs_reads
    partial-sized RS moves one is a write (the router's R into this die), the rest reads (X9)."""
    ww = w.w
    Nbt = w.Nb // 32
    wq = ww.Kt * Nbt * ww.tb
    act = Mt * ww.Kt * 2048
    part = Mt * Nbt * 2048
    return (wq + act, part), (wq + (0 if stash else act) + (rs_reads - 1) * part, part + part)


def _dram_us(rd, wr, f):
    """X9: us for rd read and wr write bytes of a die's page-interleaved DRAM traffic at AICLK f: the 8 channels' page
    rate (_dram_bw, GDDR side: not AICLK), and the writes no faster than their 8 NoC1 doors' ingest, one 2 KB page per
    WR_DOOR_CYC AICLK cycles per door (N14: a NoC-side pace, 45.8 cycles on p04t03; below 45.8 / 37.6 ns = 1.22 GHz
    the doors, not the channels, set the write rate)."""
    from ._mode1d import WR_DOOR_CYC

    return max((rd + wr) / _dram_bw(), wr / 2048 * WR_DOOR_CYC / (8 * f * 1e3))


def _stash_fits(c, ww):
    """whether the multi-phase RS program keeps the activation in L1 across phases (XRS_STASH) for plan chunk c: the
    stash (the row's K blocks dealt over its nbx cores) next to the 2D program's CBs (in0 / in1 K blocks, 3 slots each,
    the output block's fp32 partials + bf16 output) within the 2D CB budget, as FusedRS1 / FusedRSD check at build"""
    from ._bands import L1_CB_BUDGET_2D

    nb = max(ww.Kt // c["ibw"], 1)
    stash = -(-nb // c["grid"][0]) * c["pcm"] * c["ibw"] * 2048
    cbs = 3 * c["pcm"] * c["ibw"] * 2048 + 3 * c["pcn"] * c["ibw"] * ww.tb + c["pcm"] * c["pcn"] * (4096 + 2048)
    return cbs + stash <= L1_CB_BUDGET_2D


# X9: the clock a fused RS call runs at. The worker / fabric constants (XRD_*, XRS_*, T_PKT_US, T_LOC_US, T0_US) are RISC
# loops, NoC link shares and door turns timed in eager single-call profiles, whose timestamps are AICLK cycles converted
# at F_LOOP_GHZ = 1.35 with the die idle before the call: they are cycles, and at AICLK f each takes us x F_LOOP_GHZ / f.
# The DRAM terms are the channels' page rate (GDDR side, not AICLK) with the writes held to their doors' AICLK pace
# (_dram_us); the 2D phases are the 2D model at f (compute and NoC terms in cycles, DRAM pages at the channel rate).
# The AICLK is the TDP contour's clock at the activity of the call's matmul: its 4 phases' busy core-cycle equivalents
# and the RS traffic's DRAM / NoC bytes over the matmul's own span (fill, 4 phases, tail; not the gate waits). Before
# X9 each price read the quarter-N program's own clock solve (one phase alone, its fill, tail and dispatch in the
# denominator) for the matmul and 1.35 GHz for the loops (DESIGN.md §4 X5-2, X9).
F_LOOP_GHZ = 1.35
# the activity window of the call's clock: "matmul" (the matmul's span; the split prices its matmul the same way, at
# its own program's clock) or "call" (the whole call, i.e. a DVFS loop that averages the low-power gate waits too;
# refuted for the split: x9/clk/README)
CLK_WINDOW = "matmul"


def _chunk_at(ww, c, f):
    """plan_2d chunk c re-priced at AICLK f -> (t_us, fill, out_tail, busy core-cycle equivalents)"""
    from . import _cost2d, _mm2d

    T, tm = _cost2d.estimate(c["Mt"], ww.Kt, c["Nt"], _mm2d._TB_NAME[ww.tb], ww.fidelity, c, "dram", ww.tb,
                             act_cyc=act_cycles(ww.act), f_at=f)
    return T, tm["fill"], tm["out_tail"], tm["busy"]


def _rs_busy(ww, Mt, Nbt, stash, dram_parts, noc_parts):
    """busy core-cycle equivalents a 4-phase RS program adds to its 4 quarter-N matmul phases (each priced as a program
    of its own, so each counts the activation read): the activation's DRAM read in phases 1-3 when it stays in L1
    (minus), dram_parts / noc_parts partial-sized ([Mt, Nb]) DRAM / NoC-only moves of the reduce-scatter (MEAS_cp s3
    weights). The workers' RISC loops and the finishers' adds are not FPU-duty activity (left out)."""
    from . import _cost2d

    part = Mt * Nbt * 2048
    act = Mt * ww.Kt * 2048
    return (_cost2d.C["DRAM_CYC_PER_B"] * (dram_parts * part - (3 * act if stash else 0))
            + _cost2d.C["NOC_CYC_PER_B"] * noc_parts * part)


def _call_clock(ww, call):
    """AICLK fixed point of a call: call(f) -> (span us, busy core-cycle equivalents, activity window us, detail)
    -> (f, span, detail)"""
    from . import _cost2d, _mm2d

    dt = _mm2d._TB_NAME[ww.tb]
    f, T, st = _cost2d.solve_clock(lambda f: (lambda r: (r[0], r[1:]))(call(f)),
                                   lambda T, st, f: _cost2d.clock(dt, ww.fidelity, st[0] / (st[1] * 1e3)))
    return f, T, st[2]


def price_rs(w, S, grid=(11, 9), t_pkt=None, f=None):
    """FusedRS1 (one multi-phase program per M chunk) -> dict(fused, clk, step, xfer, phases) in us. Per chunk: fill,
    then 4 phases each the longer of the 2D pipeline's steady part (t_ph = t_step - fill - tail of the quarter-N
    program) and its DRAM bytes (_dram_us; rs_phase_bytes: the RS phases are DRAM-bound, X3); from phase 1 on a
    phase also ends no earlier than its R has arrived (the previous phase's writes + T0 + the per-worker packets at
    T_PKT_US) plus the R read and one K block; then the output tail. Activation in L1 (XRS_STASH) when it fits, as
    FusedRS1 decides. X9: at the call's AICLK (F_LOOP_GHZ note; f forces one); the residual's R read: the compute's
    pre-add before the last K block needs R in L1, and every matmul core reads its share of the [Mt, Nb] R at once
    when the gate opens, at the DRAM rate (eager down 2048, x8 rows + NoC0, die 0: gate 181.1 -> phase end 198.7 us =
    12.0 R read + 5.2 last K block; phase 3, gate open early: 96 vs 82 us steady)."""
    ww = w.w
    ww.act = act_variant(act_key(None), "bf16")
    ww.odt = "bf16"
    ww.cb_room = None
    p = plan_2d(ww, S, grid, _divisors(ww.Kt), ocb=4096, min_blocks=RS1_MIN_BLOCKS, rem=False, Nt=w.Nb // 32)
    if p is None:
        return dict(fused=float("inf"))
    Nbt = w.Nb // 32
    tps = []
    for c in p[1]:
        # X8: the packet time of the placement FusedRS1 runs (choose_workers with its loops); offline: T_PKT_US
        tp = t_pkt
        if tp is None:
            tp = T_PKT_US if getattr(w, "mesh", None) is None else choose_workers(
                w.mesh, ww, tuple(c["grid"]), ring(w.mesh).L, snd_us=XRS_SND_US, rd_us=XRS_RD_US, ret_us=XRS_RET_US)[2]
        tps.append(tp)

    def call(f):
        sc = F_LOOP_GHZ / f
        tot, busy, mm, phs, t_x = 0.0, 0.0, 0.0, [], 0.0
        for c, tp in zip(p[1], tps):
            t_us, fill, tail, b = _chunk_at(ww, c, f)
            t_ph = max(t_us - fill - tail, 0.0)
            nb = max(ww.Kt // c["ibw"], 1)
            stash = _stash_fits(c, ww)
            (r0, w0), (r1, w1) = rs_phase_rw(w, c["Mt"], stash)
            d0, d1 = _dram_us(r0, w0, f), _dram_us(r1, w1, f)
            part = c["Mt"] * Nbt * 2048
            r_rd = _dram_us(part, 0, f)  # the residual's R read, every core at once
            npk = -(-(c["Mt"] * (Nbt // 2) // 2) // 2)  # packets per worker: half block [Mt, Nb / 2], 2 links
            t_x = (T0_US + npk * tp) * sc
            e = fill + max(t_ph, d0)
            t_wr = _dram_us(0, part, f)  # a phase's partial written (X3: 14-18 us at wo 2048)
            for k in (1, 2, 3):
                w_prev = e + max(tail, t_wr)  # the previous phase's partial is in DRAM
                e = max(e + max(t_ph + r_rd, d1), w_prev + t_x + r_rd + t_ph / nb)
            tot += e + tail
            mm += fill + max(t_ph, d0) + 3 * max(t_ph + r_rd, d1) + tail
            # phases 1-3: the workers' P read, the router's R write, the residual's R read; the packets' NoC hop
            busy += 4 * b + _rs_busy(ww, c["Mt"], Nbt, stash, 9, 3)
            phs.append(dict(t_ph=round(t_ph, 2), dram0=round(d0, 2), dram=round(d1, 2), r_rd=round(r_rd, 2),
                            stash=stash))
        return tot, busy, (mm if CLK_WINDOW == "matmul" else tot), dict(xfer=t_x, mm=mm, phases=phs)

    if f is None:
        f, tot, d = _call_clock(ww, call)
    else:
        tot, _, _, d = call(f)
    return dict(fused=tot, clk=f, step=p[0], **d)


def price_rsd(w, S, grid=(11, 9), t_pkt=None, t_loc=None, f=None, noc=0):
    """FusedRSD (decoupled RS) -> dict(fused, clk, mm, stages, picks) in us, per M chunk in sequence: the matmul's phase k
    writes end at E_k = fill + (k + 1) T_ph + tail (T_ph = the quarter-N program's steady part: t_step - fill - tail);
    each worker runs its stages in order, stage k starting at max(E_k, end of stage k - 1) and taking npk T_PKT (stages
    0-2, one fabric packet per pair) or npk T_LOC (stage 3: two local DRAM writes per pair); a die's stage k packet i
    needs its neighbour's stage k - 1 packet i, which the same timing on every die delivers before. X9: at the call's
    AICLK (F_LOOP_GHZ note; f forces one).
    X9 (X4-1 (b)): readers on NoC1 (senders on NoC0) share the 8 NoC1 doors with the matmul's output writes. A door
    takes its inputs in turn (W9 BANK_PORT_RR) and the readers, bound by their read returns, keep requests queued there
    (DEPTH pairs per worker, X5: DEPTH per door), so while a stage's reads overlap phase k's write burst every written
    page waits one read page at the channel rate: the burst grows by the overlapped fraction of the partial's pages
    read at _dram_bw (one page per page; 12.0 us at down 2048). Readers on NoC0 read through the NoC0 doors (the weight
    readers' request doors, not the writers'). With a mesh every choose_workers candidate is priced this way and the
    cheapest is the pick (picks: per chunk (place, noc)); offline: t_pkt / noc (the sender's NoC) of one placement."""
    ww = w.w
    ww.act = act_variant(act_key(None), "bf16")
    ww.odt = "bf16"
    ww.cb_room = None
    Nbt = w.Nb // 32
    if Nbt % 8:
        return dict(fused=float("inf"))  # bank pairs need Nb / 32 % 8 == 0
    p = plan_2d(ww, S, grid, _divisors(ww.Kt), Nt=Nbt, m_mult=rsd_mult(Nbt))
    if p is None:
        return dict(fused=float("inf"))
    t_loc = T_LOC_US if t_loc is None else t_loc
    L = ring(w.mesh).L
    if Nbt % 8 or any((c["Mt"] * Nbt) % 16 or c.get("nt0", 0) for c in p[1]):
        return dict(fused=float("inf"))  # FusedRSD cannot take this plan (bank pairs, M chunks only)
    if t_pkt is not None or getattr(w, "mesh", None) is None:
        cands = [[(None, noc, T_PKT_US if t_pkt is None else t_pkt)] for _ in p[1]]
    else:
        cands = []
        for c in p[1]:
            tab = choose_workers(w.mesh, ww, tuple(c["grid"]), L, exclude=(("row", 0),))[3]
            fp, fn = _debug.get("XRD_PLACE"), _debug.get("XRD_NOC")
            ok = [e for e in tab if (fp is None or e["place"] == fp) and (fn is None or e["noc"] == int(fn))
                  and (fp is not None or fn is not None or (e["place"], e["noc"]) != ("row", 0))] or tab
            cands.append([(e["place"], e["noc"], e["t_pair"]) for e in ok])
    fin = _debug.get("XRD_FIN", "1") == "1"

    def chunk(c, tp0, rd_noc1, f, at):
        sc = F_LOOP_GHZ / f
        tp, tl = tp0 * sc, t_loc * sc
        t_us, fill, tail, b = at
        # the phase's steady part, or its DRAM bytes (weight quarter, partial write, and the workers' P / R reads
        # and the neighbours' R writes running beside it), whichever is longer
        stash = _stash_fits(c, ww)
        _, (r1, w1) = rs_phase_rw(w, c["Mt"], stash)
        t_ph = max(t_us - fill - tail, _dram_us(r1, w1, f), 0.0)
        npk = c["Mt"] * Nbt // 16 * (4 // L)  # this link's bank pairs per stage (xrd_common.h N)
        part = c["Mt"] * Nbt * 2048
        t_wr = _dram_us(0, part, f)  # the phase's partial written
        t_turn = _dram_us(part, 0, f) if rd_noc1 else 0.0  # one read page per written page at each NoC1 door
        end, door = 0.0, 0.0
        for k in range(4):
            w0 = fill + (k + 1) * t_ph + max(tail - t_wr, 0.0)  # phase k's write burst starts
            ov = min(max(end - w0, 0.0), t_wr) if k else 0.0  # stage k - 1's reads still on the doors
            dk = t_turn * ov / t_wr if t_wr else 0.0
            door = max(door, dk)
            e_k = w0 + t_wr + dk
            if k == 3 and fin:  # the finishers: stage 3 runs behind stage 2's arrivals, P_3 permitting
                end = max(e_k + npk * tl, end + 4 * tp)
            else:
                end = max(e_k, end) + npk * (tp if k < 3 else max(tl, tp))  # stage 3: the same reader loop
        mm = fill + 4 * t_ph + tail
        # stages 0-3: P reads (4), R writes (3), R reads (3), the output (1); 3 stages of fabric packets
        busy = 4 * b + _rs_busy(ww, c["Mt"], Nbt, stash, 11, 3)
        return T0_US * sc + end, mm, busy, dict(t_ph=round(t_ph, 2), npk=npk, t_pkt=round(tp, 4), end=round(end, 2),
                                                 door=round(door, 2))

    def call(f):
        tot, mm, busy, st, picks = 0.0, 0.0, 0.0, [], []
        for c, cs in zip(p[1], cands):
            at = _chunk_at(ww, c, f)
            # equal whole-call prices (the door term silent: stages end before the next write burst) fall back to
            # the worker loop's own price (choose_workers' rule), then its historical tie-break (row, NoC1)
            best = min(((chunk(c, tp0, nc == 0, f, at), (pl, nc), tp0) for pl, nc, tp0 in cs),
                       key=lambda r: (round(r[0][0], 6), r[2], r[1][0] != "row", r[1][1] != 1))
            (t, m, b, d), pick, _ = best
            tot, mm, busy = tot + t, mm + m, busy + b
            st.append(d)
            picks.append(pick)
        return tot, busy, (mm if CLK_WINDOW == "matmul" else tot), dict(mm=mm, stages=st, picks=picks)

    if f is None:
        f, tot, d = _call_clock(ww, call)
    else:
        tot, _, _, d = call(f)
    return dict(fused=tot, clk=f, **d)


# FusedRSD stage 3: per pair, two local 2 KB DRAM writes from the sender (issue + NIU, no fabric): placeholder until
# measured (X4)
T_LOC_US = 0.08


# tt-metal's reduce_scatter_minimal_async (8 workers x 8 buffers per link) on QB2, a black box we do not model inside,
# priced by the two stages every traced program goes through (X5, DESIGN §2.17.X5): the dispatcher delivers its launch
# messages and runtime args to the cores, then the cores run it after the previous program's go gap (~0.5 us). Device
# profiles (qb2-120-p01t01, exabox 234660, fp_model/x5/prof/wo32_*.csv, prof_prog.py): behind the matmul or a ttnn.add
# the RS's launch messages land 12-25 us before the previous program ends and its kernels start 0.5 us after it, so it
# costs only its run E (12.3-13.5 us at S = 32); behind another RS they land only 4.5 us after the previous RS ends and
# the kernels start 4.2 us later: back to back, RS -> RS dispatch does not overlap (8.7-11 us exposed per call). The
# "RS alone" 23.42 us at S = 32 that X4 priced the split with is that RS -> RS loop; the split never has it (the X4-3
# miss). E per S, measured behind a 43.7 us ttnn.add (x5/res/x43.jsonl; down and wo within 0.1 us).
TT_RS_ALONE_32_US = 23.42  # the RS -> RS loop at S = 32 (dispatch exposed), for the record only
_TT_RS = ((32, 12.24), (128, 19.07), (512, 50.13), (1024, 93.40), (2048, 179.66), (4096, 363.2))


def TT_RS_US(S):
    """E of tt-metal's reduce_scatter_minimal_async on QB2, N = 5120: its execution once its dispatch is hidden behind
    the op before it (measured, interpolated in S; X5). Above 1024 rows it is the per-die egress cap (~0.088 us per
    row)."""
    if S <= _TT_RS[0][0]:
        return _TT_RS[0][1]
    for (s0, t0), (s1, t1) in zip(_TT_RS, _TT_RS[1:]):
        if S <= s1:
            return t0 + (t1 - t0) * (S - s0) / (s1 - s0)
    return _TT_RS[-1][1] * S / _TT_RS[-1][0]


def split_us(t_amm, S):
    """matmul + tt-metal RS back to back: automatmul's price + the RS's run (its dispatch lands during the matmul; X5)."""
    return t_amm + TT_RS_US(S)


def split_price(ww, S, f=None):
    """X9: matmul + tt-metal's RS back to back -> dict(split, clk, amm). The matmul's 2D chunks at the clock of their
    own activity (CLK_WINDOW "matmul": as before X9, the program's own fixed point; "call": the (matmul, RS) loop's
    average, with the RS's DRAM / NoC bytes: it reads its [S, N] partial, writes the 3 / 4 it receives and its
    [S, N / 4] output, 3 / 4 cross the NoC to the fabric). The RS's run is TT_RS_US as measured (behind a low-power
    filler; its loops' clock dependence is unmeasured, held). Plans that are not 2D (S <= 128 here) keep their own
    clock."""
    from . import _cost2d

    pl = ww.plan(S, io=(False, False))[0]
    rs = TT_RS_US(S)
    if pl.mode != "2D" or not pl.terms.get("chunks"):
        return dict(split=split_us(pl.t_us, S), clk=None, amm=pl.t_us)
    chunks = pl.terms["chunks"]
    part = S * ww.Nt * 32 * 2
    rs_busy = _cost2d.C["DRAM_CYC_PER_B"] * part * (1 + 0.75 + 0.25) + _cost2d.C["NOC_CYC_PER_B"] * part * 0.75

    def call(f):
        t = b = 0.0
        for c in chunks:
            t1, _, _, b1 = _chunk_at(ww, c, f)
            t += t1
            b += b1
        if CLK_WINDOW == "matmul":
            return t + rs, b, t, dict(amm=t)
        return t + rs, b + rs_busy, t + rs, dict(amm=t)

    if f is None:
        f, tot, d = _call_clock(ww, call)
    else:
        tot, _, _, d = call(f)
    return dict(split=tot, clk=f, **d)


def choose_rs(w, S):
    """The cheapest of split (automatmul.matmul + tt-metal's reduce_scatter_minimal_async: split_us), FusedRS1
    (price_rs) and FusedRSD (price_rsd) (X4). -> "split" | "fused" (FusedRS1) | "decoupled"
    (FusedRSD)."""
    return min(rs_prices(w, S).items(), key=lambda kv: kv[1])[0]


def rs_prices(w, S):
    """{"split", "fused", "decoupled": us} for one matmul_reduce_scatter call shape (inf where a path cannot plan)."""
    ww = w.w
    ww.act = act_variant(act_key(None), "bf16")
    ww.odt = "bf16"
    ww.cb_room = None
    try:
        t_split = split_price(ww, S)["split"]  # X9: the matmul at the (matmul, RS) loop's AICLK
    except Exception:  # noqa: BLE001
        t_split = float("inf")
    out = dict(split=t_split, fused=price_rs(w, S)["fused"])
    try:
        ok = (w.Nb // 32) % 8 == 0 and ring(w.mesh).L == 2
        out["decoupled"] = price_rsd(w, S)["fused"] if ok else float("inf")
    except Exception:  # noqa: BLE001
        out["decoupled"] = float("inf")
    return out
