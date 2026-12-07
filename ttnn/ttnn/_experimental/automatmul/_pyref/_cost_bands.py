# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""First-principles time model of the weight-streaming mode (BANDS, program5) and of ROWS (_rowsmode.program).

Port of qwen38-mm-bw/fp_model/model_bands.py v2 (REPORT_BANDS.md section 11) with bands_geom.py's die geometry. Pure
Python, no ttnn, no file reads; every constant carries its source tag ([M] measured with the MEAS_dm / MEAS_cp section
or CATALOG id, [I] inferred, NM = needs measurement). No end-to-end factors.

The program is rebuilt as program5 builds it (the op's own shape5 / layout / width_rings / chunk_blocks / act_senders,
on the live weight or an offline one) and executed as a discrete-event model of the engines of every member core:
  weight reader  (wstream.cpp, RISCV_1 on noc_w): 16 KB pieces, <= 8 blocks in flight, ring of Dw blocks; its channel
                 is shared by the bank's readers and the activation pages in that bank; first response L_DRAM; P > 1:
                 forwards each chunk to its partners after their credits
  activation     (astream_out.cpp, RISCV_0 on noc_a): chunk c belongs to sender c % S; page issue C_PAGE cycles each
                 (4 chunks ahead), then one linked multicast run per rectangle (the first packet reserves the path,
                 H = span from the NoC's start corner, else min(route, 27)), then the valid word; a rectangle is a
                 serial resource. Variants (priced, plan terms["variant"]):
                   act = "onerect": one sender group per band, one rectangle across the DRAM column (MEAS_dm s7: crossing
                         is legal and costs 666-740 cycles per 16 KB chunk vs 1101-1275 for west-then-east)
                         "aside":   one sender group per side rectangle, both multicasting at once (540-608 cycles)
                         "split":   one sender, the two side rectangles in turn (AMM_ONERECT=0)
                   swap = NoC0 to the activation, NoC1 to the weight; compact = the decode compact block layout
  compute        (compute.cpp): pairs x mm_pair_cycles + 100 cycles per K block (incoming NoC writes) + spill packs
  output         one write per tile after the activation loop, capped by the die's write rate, then the barrier
Time = the launch gap (T_LAUNCH_CYC) + the kernel's preamble to its first request (T_PRE_W_CYC) + the last core's end,
floored by the empty program's launch period (launch_floor); ROWS: ROWS_FIXED_US + end. AICLK from the die's TDP contour
(_cost2d.clock: busy compute cycles + 0.022 per DRAM byte + 0.011 per NoC byte, MEAS_cp s2-s3).

Geometry: the op sees tt-metal's translated core map, identical on every die recorded ([1..7, 10..13] x [2..11]); the
only per-die input is tt-metal's east DRAM anchor column (logical 6 or 7). The physical columns (which the hardware
routes on) follow from it: anchor 6 = one west column missing (die S's map: logical 6 at physical 10), anchor 7 = none
(REPORT_BANDS.md s0, s8). geometry(w) derives it from a live weight (w.co, w.readers); offline_weight() builds a
device-free weight on the standard map for the planner without a device.
"""
import itertools
import math
from dataclasses import dataclass

from . import _cost2d as _c2

TB_NAME = {2048: "bf16", 1088: "bf8", 576: "bf4"}

# ----------------------------------------------------------------------------------------------------- geometry
PHYS_TENSIX_COLS = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16)
TRANSLATED_COLS = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13)
GRID_X, GRID_Y = 17, 12  # NoC torus (Blackhole)
# physical Tensix columns that are not compute columns, by tt-metal's east anchor column (logical):
#   6: die S (qb2-120-p04t03, NOC-20 mc2b/hops.log: missing {7, 14, 16}); the CSV die p03t08 has anchor 6 (all 60
#      decode P1 programs cover 100 cores) and p03t06 d1-d3 too (coords_p03t06_d*.json)
#   7: no west column missing (p03t06 d0)
MISSING_FOR_ANCHOR = {6: (7, 14, 16), 7: (14, 15, 16)}
# The anchor does not identify the harvest: dies with the same anchor differ in their east (and west) columns. The
# measured dies' physical columns (N9) come from the firmware's ENABLED_TENSIX_COL (tt-smi snapshot): bit i is physical
# Tensix column T6_X_ORDER[i], UMD's harvesting order (west / east interleaved), NOT PHYS_TENSIX_COLS order; tt-metal's
# p300c grid takes the first gx enabled columns in x order. Evidence: the device profiler's core x (physical NoC0) of
# every zoned in-situ run, p01t01 (exabox 233655 / 234229 / 234248) {1-7, 10, 13, 14, 15} and p02t03 (TTOP n7a)
# {1, 2, 3, 5, 6, 7, 11-15}, both = this rule (the x-order reading gives {.., 10, 11, 13, 15} / {1-6, 10-14}); and
# tt-metal's recorded east anchor 5 on p02t05 (N1 run1), = this rule's 5 west columns (x-order: 6).
# Key "box" = PCIe device 0 (tt-metal's device 0); "box:d" = PCIe device d.
# Sweeps: rc3h_s5 / rc5h / rc6h = exabox 232521 / 233417 on p01t01; rc2h / rc3h / rc4h = 219337 / 221584 on p02t05.
T6_X_ORDER = (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10)
DIE_TENSIX_MASK = {
    "p01t01": 0x35FF, "p01t01:1": 0x3FD7, "p01t01:2": 0x2BFF, "p01t01:3": 0x17FF,  # exabox 233670 / N1 run2 / N8 jobs
    "p02t03": 0x1FBF, "p02t03:1": 0x2FDF, "p02t03:2": 0x3E7F, "p02t03:3": 0x3DFD,  # TTOP n7a
    "p02t05": 0x3EFB, "p02t05:1": 0x3FF3, "p02t05:2": 0x3FED, "p02t05:3": 0x3FFC,  # N1 run1
    "p04t04": 0x3FCF,  # exabox 235958 (N10 physx: PHYS_X 1,2,4,5,6,7,10,11,12,13,15)
    "p03t08": 0x2FDF,  # TTOP N12 / N13 records (geo phys 1,2,3,4,5,6,10,11,12,13,15; column 16 assumed present)
    # HRV: exabox p01t06, tt-smi ENABLED_TENSIX_COL (job 262673); tt-metal's east anchors 5 / 7 / 7 / 7 agree
    "p01t06": 0x3FEE, "p01t06:1": 0x3FF5, "p01t06:2": 0x3DDF, "p01t06:3": 0x35FF,
}
# dies without a recorded mask: p04t03 (die S) from NOC-20's hop counts (mc2b/hops.log); p03t06 d0 (the old / new / rc2
# sweeps' die) is the anchor-7 assumption [A]: its translated map and anchors are recorded, its harvest is not
DIE_MISSING = {"p04t03": (7, 14, 16), "p03t06": (14, 15, 16)}


def die_phys_x(die, gx=11):
    """Physical NoC0 column of each logical column of a measured die (DIE_TENSIX_MASK / DIE_MISSING), or None."""
    m = DIE_TENSIX_MASK.get(die)
    if m is not None:
        cols = sorted(c for i, c in enumerate(T6_X_ORDER) if (m >> i) & 1)
    elif die in DIE_MISSING:
        cols = [c for c in PHYS_TENSIX_COLS if c not in DIE_MISSING[die]]
    else:
        return None
    return tuple(cols[:gx]) if len(cols) >= gx else None


def anchor_of_phys(phys_x):
    """tt-metal's east anchor (logical x of the first worker east of the DRAM column at x = 9)."""
    return sum(1 for c in phys_x if c < 9)
# NoC0 endpoint each DRAM channel uses with bank-id addressing (= _bands.EP_NOC0, blackhole_140_arch.yaml)
EP_NOC0 = ((0, 11), (0, 2), (0, 9), (0, 5), (9, 11), (9, 3), (9, 8), (9, 6))


def translated_cols(gx=11):
    """tt-metal's translated Tensix columns on Blackhole: the 7 west of the DRAM column (1-7) first, then the east ones
    from 10 up (harvested columns are hidden by the translation: p300c 11 columns, Galaxy 12-13)."""
    west = list(range(1, 8))
    return (west + list(range(10, 10 + max(0, gx - 7))))[:gx]


def standard_coords(gx=11, gy=10):
    """tt-metal's translated map: logical (x, y) -> (noc0 x, y, noc1 x, y), the same on every recorded die."""
    tc = translated_cols(gx)
    return {(x, y): (tc[x], 2 + y, tc[x], 2 + y) for x in range(gx) for y in range(gy)}


def phys_columns(east_anchor, gx, co=None):
    """Physical NoC column of each logical column. Known p300c harvests by tt-metal's east anchor (MISSING_FOR_ANCHOR,
    used when it gives exactly gx columns); else `east_anchor` west columns (1..) then the east ones (10..); else (an
    unknown layout: anchor outside 1-7, more columns than the chip has) the translated columns themselves, which keep
    the physical order. Never fails: a wrong guess only moves link / hop estimates."""
    missing = MISSING_FOR_ANCHOR.get(east_anchor)
    if missing is not None:
        good = [c for c in PHYS_TENSIX_COLS if c not in missing]
        if len(good) == gx:
            return good
    if isinstance(east_anchor, int) and 0 <= east_anchor <= 7:
        west = [c for c in PHYS_TENSIX_COLS if c < 9][:east_anchor]
        east = [c for c in PHYS_TENSIX_COLS if c > 9][: max(0, gx - len(west))]
        if len(west) + len(east) == gx:
            return west + east
    if co:
        tx = sorted({v[0] for v in co.values()})
        if len(tx) >= gx:
            return tx[:gx]
    return translated_cols(gx) if gx <= 14 else list(range(1, gx + 1))


class Geometry:
    """A Blackhole die as the model needs it (p300c, Galaxy; any harvest): physical NoC position of each logical core,
    routes and DRAM anchors. Everything comes from the probed translated map (co) and tt-metal's east anchor column;
    an unrecorded layout falls back to the translated coordinates (MEAS-free guesses only shift hop / link terms)."""

    def __init__(self, east_anchor=6, gx=11, gy=10, co=None, phys_x=None):
        self.co = dict(co) if co is not None else standard_coords(gx, gy)
        xs = sorted({c[0] for c in self.co})
        ys = sorted({c[1] for c in self.co})
        gx = max(gx, len(xs)) if xs else gx
        gy = max(gy, len(ys)) if ys else gy
        if phys_x is not None and len(phys_x) >= gx:  # a measured die's columns (die_phys_x): the anchor follows
            self.phys_x = list(phys_x[:gx])
            east_anchor = anchor_of_phys(self.phys_x)
        else:
            self.phys_x = phys_columns(east_anchor, gx, self.co)
        self.east_anchor = east_anchor
        self.gx, self.gy = gx, gy
        # rows: Blackhole harvests columns only, so the translated row is the physical row
        self.phys = {(x, y): (self.phys_x[x] if x < len(self.phys_x) else self.co.get((x, y), (x + 1, 2 + y))[0],
                              self.co[(x, y)][1] if (x, y) in self.co else 2 + y)
                     for x in range(gx) for y in range(gy)}
        for c, v in self.co.items():  # any probed core outside the gx x gy box
            self.phys.setdefault(c, (v[0], v[1]))
        self.inv = {v[:2]: c for c, v in self.co.items()}
        self._p0 = {}

    def anchors(self, ep=EP_NOC0):
        """tt-metal's DRAM-bank -> worker anchor (core_assignment.cpp, Blackhole): worker = (endpoint x + 1,
        max(endpoint y, 2)) in physical coordinates, moved east past non-worker columns. -> [(logical x, y)]
        (offline weights only; a live weight has the device's own reader list)"""
        out = []
        for ex, ey in ep:
            wx, wy = ex + 1, max(ey, 2)
            east = [c for c in self.phys_x if c >= wx]
            px = min(east) if east else max(self.phys_x)
            out.append((self.phys_x.index(px), min(max(wy - 2, 0), self.gy - 1)))
        return out

    def readers(self, ep=EP_NOC0, k=4):
        """_hw.endpoint_row_readers offline: the anchor and the next k - 1 cores east (west when the row ends).
        -> [(x, y, bank, j)]"""
        cores = []
        for b, (ax, ay) in enumerate(self.anchors(ep)):
            x0 = ax if ax + k <= self.gx else max(0, self.gx - k)
            cores += [(x0 + i, ay, b, i) for i in range(k)]
        return cores

    def hops0(self, src, dst):
        """NoC0 hops (east then south, torus) between physical (x, y) points."""
        return (dst[0] - src[0]) % GRID_X + (dst[1] - src[1]) % GRID_Y

    def hops1(self, src, dst):
        """NoC1 hops (north then west)."""
        return (src[0] - dst[0]) % GRID_X + (src[1] - dst[1]) % GRID_Y

    def path0(self, src, dst):
        """NoC0 links (from-node, to-node) of the route src -> dst, physical (cached)."""
        key = (src, dst)
        p = self._p0.get(key)
        if p is None:
            x, y = src
            p = []
            while x != dst[0]:
                nx = (x + 1) % GRID_X
                p.append(((x, y), (nx, y)))
                x = nx
            while y != dst[1]:
                ny = (y + 1) % GRID_Y
                p.append(((x, y), (x, ny)))
                y = ny
            p = self._p0[key] = tuple(p)
        return p

    def path1(self, src, dst):
        """NoC1 links of the route src -> dst (north first, then west; torus), physical."""
        x, y = src
        links = []
        while y != dst[1]:
            ny = (y - 1) % GRID_Y
            links.append(((x, y), (x, ny), 1))
            y = ny
        while x != dst[0]:
            nx = (x - 1) % GRID_X
            links.append(((x, y), (nx, y), 1))
            x = nx
        return links


def east_anchor_of(w):
    """tt-metal's east anchor column (logical x of the first reader of the banks whose endpoint is the east DRAM
    column) from a weight's reader list."""
    xs = [x for x, y, b, j in w.readers if j == 0 and EP_NOC0[b][0] == 9]
    return min(xs) if xs else 6


def geometry(w):
    """The weight's die geometry (cached on the weight): an offline weight carries its own; a live one is derived from
    its probed translated map and its readers' east anchor."""
    g = w.__dict__.get("_geom")
    if g is None:
        # HRV: the die's true physical columns when the weight carries them (WeightLayout.phys_x, probed in C++ from the
        # opened device; a parity record's phys_x); else inferred from the east anchor (phys_columns)
        px = getattr(w, "phys_x", None) or None
        try:
            g = Geometry(east_anchor_of(w), w.g.x, w.g.y, co=w.co, phys_x=px)
        except Exception:  # never fail the planner on an unrecorded die: price on the translated map
            g = Geometry(None, w.g.x, w.g.y, co=w.co, phys_x=px)
        w.__dict__["_geom"] = g
    return g


def offline_weight(K, N, wdtype="bf8", fidelity="LoFi", anchor=6, cb_room=None, gx=11, gy=10, co=None, die=None,
                   phys_x=None):
    """An AutoMatmulWeight of the op (strip layout, natural K order) with no device: the planner (plan, plan2d,
    estimate5, ROWS) runs on it; program building does not. anchor: tt-metal's east DRAM anchor column (6 or 7).
    die (a DIE_TENSIX_MASK / DIE_MISSING key) or phys_x: the die's real physical columns, which then set the anchor
    (pricing a measured die: the anchor alone does not identify the harvest)."""
    import types

    from . import _bands as B
    from . import _hw as H

    if die is not None and phys_x is None:
        phys_x = die_phys_x(die, gx)
        if phys_x is None:
            raise ValueError(f"offline_weight: unknown die {die!r} (DIE_TENSIX_MASK / DIE_MISSING)")
    g = Geometry(anchor, gx, gy, co=co, phys_x=phys_x)
    gx, gy = g.gx, g.gy
    w = B.AutoMatmulWeight.__new__(B.AutoMatmulWeight)
    w.device = None
    w.layout_kind = "strips"
    w.k_order_kind = "natural"
    w.K, w.N, w.Kt, w.Nt = K, N, K // 32, math.ceil(N / 32)
    w.wdtype, w.fidelity, w.tb = wdtype, fidelity, _c2.TB[wdtype]
    widths = H.strip_widths(w.Nt)
    c0s, c0 = {}, 0
    for j in range(H.STRIPS_PER_BANK):
        for b in range(H.NUM_BANKS):
            c0s[(b, j)] = c0
            c0 += widths[b][j]
    w.strips, bank_tiles = [], []
    for b in range(H.NUM_BANKS):
        off = 0
        for j in range(H.STRIPS_PER_BANK):
            ww = widths[b][j]
            w.strips.append(H.Strip(b, j, ww, c0s[(b, j)], off))
            off += ww * w.Kt
        bank_tiles.append(off)
    w.kt8, w.kr = 0, 0
    w.weight_bytes = w.Kt * w.Nt * w.tb
    w.bank_bytes_max = max(bank_tiles) * w.tb
    w.co = dict(g.co)
    w.g = types.SimpleNamespace(x=gx, y=gy)
    w.readers = g.readers(EP_NOC0, H.STRIPS_PER_BANK)
    w.G = [s for s in w.strips if s.w]
    w.inv0 = {v[:2]: c for c, v in w.co.items()}
    w._layouts, w._plans, w._progs, w._variants = {}, {}, {}, {}
    w.last_info = None
    w.cb_room = cb_room
    w._geom = g
    return w


# ----------------------------------------------------------------------------------------------------- constants
@dataclass
class Consts:
    """Every constant: value and source. NM = needs measurement (REPORT_BANDS.md s10)."""
    F_MAX: float = 1.35            # GHz, CLK-1
    CH_GBPS: float = 63.4          # per GDDR6 channel, 4 readers x 16 KB requests on NoC0 (DRM-2/3)
    CH_GBPS_NOC1: float = 58.5     # per channel, endpoint-row readers on NoC1 (DRM-7)
    EP_B_PER_CLK: float = 64.0     # DRAM endpoint port / NoC link, bytes per AICLK (NOC-1, DRM-11)
    L_DRAM_US: float = 1.3         # first DRAM response of the 16 KB weight stream (DRM-13)
    L_L1_US: float = 0.25          # [M] L1 page first response 0.21-0.27 us (MEAS_dm s4)
    L_PAGE_DRAM_US: float = 0.5    # [M] 2 KB DRAM page first response 0.43 idle, 0.47-0.55 under load (MEAS_dm s4)
    # ---- per call (BSM, 2026-11-26; DESIGN.md 2.18 BSM). A traced call's period = the launch gap + the kernel span.
    #      Wall clocks are per tile (offsets up to ~600 cycles across the die, fixed by position: stamp probe
    #      clkoff / pingpong), so spans and gaps are taken in each core's own clock: every core of a program starts at
    #      the same go signal; span = the slowest core's (last RISC end - own start), gap = period - span.
    T_LAUNCH_CYC: float = 911.0    # [M] last core's end -> next program's kernels start (dispatcher completion, go signal,
                                   #     firmware start-up), inside a trace: 0.67-0.68 us at 1.35 GHz for all 22 BANDS
                                   #     programs stamped (20-110 cores, DRAM / L1 I/O, P 1-2, cs 1-3, ks 1-2), tt-metal
                                   #     main 21a3626 and the 0.81.1 wheel, p11t03 d0 (fp_model/bsm/own.py). The dispatcher
                                   #     writes the next launch while the current one runs, so its per-launch work is not on
                                   #     the path unless the program is shorter than it (launch_floor). Was T_GAP 1.25 +
                                   #     0.0019 / core (MEAS_dm s6, per-core runtime args before the arg tables)
    T_PRE_W_CYC: float = 330.0     # [M] wstream kernel start -> its first request issued (args, ring setup, set_state):
                                   #     first block's requests issued 344-376 cycles after start for one-piece blocks
                                   #     (stamp 4, 20 programs), less that piece's issue (~30). The model's weight timeline
                                   #     starts at the first request. Was T_START 0.2 us [I]
    ROWS_FIXED_US: float = 1.45    # ROWS (rows_estimate): the old T_GAP 1.25 + T_START 0.2, kept: no ROWS program was
                                   #     stamped (BSM), and its span model is far under where it is picked (shared_fused
                                   #     M=4096 DRAM 91.7 priced / 122.5 measured, rc5 sweep), so the BANDS launch terms
                                   #     alone would move picks to it. The astream_out preamble is 183-195 cycles (DRAM
                                   #     input) / 252-266 (L1), stamped on BANDS programs
    REPLAY_US: float = 2.35        # [M] per execute_trace replay beyond the launch gap (the 10-call protocol's boundary):
                                   #     measured per call above the own-frame span 0.84-0.95 us (median 0.91) = 0.675 +
                                   #     2.35 / 10. Common to every mode; NOT in the price (DESIGN.md 4 N14-5): priced vs
                                   #     measured comparisons add REPLAY_US / calls per trace
    DISP_E0: float = 1.06          # [M] empty program's traced period (launch_floor), arg tables (no per-core runtime
    DISP_E1: float = 0.00055       #     args): 3 kernels, no CB 1.076 / 1.040 / 1.175 us on 1 / 32 / 110 cores; per CB
    DISP_CB0: float = 0.069        #     +0.069 / +0.099 / +0.134 us (5 CBs); per-core runtime args would add 0.032 us per
    DISP_CB1: float = 0.00059      #     core (old DISP_B 0.0342). p11t03 d0, main 21a3626 (fp_model/bsm/hw/empty_pt.py).
                                   #     Includes the replay share (REPLAY_US / 10), taken out in launch_floor
    C_PAGE_DRAM: float = 78.5      # [M] cycles per 2 KB DRAM page, 1 reader under the weight stream; 8 readers 88
    C_PAGE_DRAM_8: float = 88.0    #     (MEAS_dm s4)
    C_PAGE_L1: float = 77.0        # [M] L1 pages: 1 reader 77, 8 readers 73 (MEAS_dm s4)
    C_PAGE_L1_8: float = 73.0
    C_WPAGE0: float = 66.0         # [M] first output page write issue (MEAS_dm s1)
    C_WPAGE: float = 48.0          # [M] each further 2 KB page write issue 47-50 cycles (MEAS_dm s1)
    BW_W_DRAM: float = 236.0       # [M] aggregate DRAM write cap, B/AICLK, slowest core sets the end (MEAS_dm s1). BSM2:
                                   #     no longer used by BANDS (WR_DOOR_CYC on the writes' routes); _cost2d keeps its own
    BW_W_L1: float = 700.0         # [M] aggregate L1 write cap 680-720 B/clk (MEAS_dm s1)
    MC_WRONG_H: float = 27.0       # [M] multicast from the corner opposite the NoC's start corner: 705-714 cycles per
                                   #     16 KB = 270 + 16.06 x 27 (MEAS_dm s3)
    MC_RECV_SLOW: float = 1.2      # [M] a multicast is 19-24 % slower while DRAM traffic on the other NoC lands in its
                                   #     receivers (MEAS_dm s4; reverse direction NM, assumed equal)
    MC_RISS_PKT: bool = bool(int(__import__("os").environ.get("AMM_MC_RISS", "1")))  # N7: the RISC's multicast
                                   #     issue waits per packet (see mc_send); False = nbytes / 64 + MC_FIX
    MC_XCRED: bool = bool(int(__import__("os").environ.get("AMM_MC_XCRED", "1")))  # N7: groups whose members'
                                   #     credit atomics cross another group's reserved multicast tree take turns
                                   #     (see mc_resources)
    MC_XPAGE: bool = bool(int(__import__("os").environ.get("AMM_MC_XPAGE", "0")))  # N7: activation page responses
                                   #     crossing a multicast tree's links lengthen its data phase (see mc_send)
    RECV_LAND: float = 0.0         # N2: B/AICLK a receiver core's L1 takes from both NoCs' landings (0 = off: MC_RECV_SLOW)
    MC_LINK_FIX: float = 11.0      # [M] linked packet: 256 + 11 + 0.9 x D cycles per 16 KB (NOC-21; astream_out.cpp
    MC_LINK_DEST: float = 0.9      #     multicasts with linked = true, only the run's first packet reserves the path)
    C_BLK_NOC: float = 100.0       # [M] incoming NoC writes add 90-110 cycles per compute K-block (MEAS_cp s4: unpaced
                                   #     16 KB writes into the computing core's L1 at 44-53 B/clk; 0 without them). BSM: in
                                   #     situ the compute-bound BANDS points measure 0-66 cycles per block beyond pairs x
                                   #     mm_pair_cycles (gdn_out M=64 L1 0, k512 M=128 DRAM 44, qsa_merged M=64 L1 66); 44
                                   #     everywhere made ab_check 50 -> 55 wrong; BSM2: only while data still lands
                                   #     (MEAS_cp s4's condition) exposed a K-split under-price (section 4 BSM-5): kept
    WR_DOOR_CYC: float = 45.8      # [M] BSM2: the BANDS DRAM-output write phase (write_links, simulate) is the busiest
                                   #     link / door of the writes' routes on noc_a x this per 2 KB (replaces BW_W_DRAM's
                                   #     aggregate cap for BANDS). A DRAM door ingests one 2 KB write per 45.8 AICLK (SRC /
                                   #     CLK W1, one door alone, p03t08 / p01t01 / p04t03); a write path that backs up passes
                                   #     pages at that pace on every link (wormhole, 33 flits over 16-flit VC buffers). Same
                                   #     measurement as _mode1d.WR_DOOR_CYC (DESIGN.md 2.18 CLK, N14, N15)
    WR_CHAN: bool = True           # R2: output pages written while their channel's weight readers stream delay them
                                   #     (wr_chan; detail wr_delay, used by _bands.wr_tie)
    WR_CHAN_PRICE: bool = False    # R2: ... and that delay enters the BANDS end. Off until the 1D / 2D models price
                                   #     their own output writes against their weight streams (section 4 R2-1): alone
                                   #     it moves qkv4k M=128 / ff2_70b_tp8 M=64 DRAM from BANDS to 1D on BANDS' term only
    REQ_A_CYC: float = 5.0         # [M] per-request channel occupancy 4-10 cycles at ~47 B/clk (MEAS_dm s2): writes
                                   #     (out_tail); weight reads use REQ_A_RD (ISR)
    REQ_A_RD: float = 0.5          # [M] ISR: a weight read's channel occupancy beyond its bytes, endpoint-row readers:
                                   #     MEAS_dm s10.6 2-16 KB at 46.4-46.8 of 46.9 B/clk (0.4-1.5 cycles per request;
                                   #     its 1 KB 43.5 was the lab kernel's 91-cycle issue: 4 x 1024 / 91 = 45). In situ
                                   #     (ISR, p03t08, division-free wstream): 1-2 KB in-place rows at 44.7-45.5 B/clk
                                   #     per bank (l8_qkv, ttt8_qkv, q27_qkvg). REQ_A_CYC's 5 was s2 run A's
                                   #     placement-blind affine fit (link sharing in the intercept). NoC0 only: NoC1
                                   #     weight readers keep REQ_A_CYC (no NoC1 measurement; s2's NoC1 is path-bound)
    REQ_B: float = 47.0
    C_ISS_ROW: float = 32.0        # ISR: wstream's row-strided issue loop (division-free fast path, one request per
                                   #     strip row): 14 instructions incl. the CMD_CTRL and per-trid outstanding polls
                                   #     (NoC register loads >= 7 cycles each, consumed by the next branch) = the poll
                                   #     floor _noc.C_ISS_FLOOR (disassembly isr/ws_new.dis, loop 0x6990-0x69c4)
    C_ISS_PIECE: float = 238.0     # [M] ISR: wstream's generic piece loop (contiguous 16 KB pieces, slot-padded rings,
                                   #     rows > 16 KB): piece_end twice + src_off + l1_of = 6-7 divu / remu (6-33 cycles
                                   #     each, ISA BabyRISCV EX1) per piece; in situ 175-262 cycles per row request on
                                   #     the pre-ISR kernel (l8_qkv / q27_qkvg / g31_qkv_sl / q27_inproj: 235-247 at
                                   #     128-168 K rows; kv512_bf4 576 B: 175-181). Binds only below ~16 KB pieces
    T_RESP_MIN: float = 32.0       # [M] ISR: a DRAM door with more readers than response VC numbers (_noc.N_VC_RESP
                                   #     = 4) holds each response for at least this many AICLK cycles (its bytes at the
                                   #     channel rate when longer). ISR probes (p03t08, kernel fast_rows, P): 6-8 readers
                                   #     per bank at 1088-1152 B 31.0-34.0 cycles per request (l8_qkv c2 / c3, q27_qkvg
                                   #     c2, g31_qkv_sl c2), 1152 / 1728 B 35.4 (q27_o c2, priced 34.4), 1728 / 2304 B
                                   #     45.0 (l8_gateup c2, 43.0), 2304 / 2880 B 55.5 (q27_gateup c2, 55.3); 12
                                   #     readers at mostly 576 B 25.8 (q27_qkvg c3, priced 32). <= 4 readers: none (1-2
                                   #     KB rows at the channel rate, l8_qkv c1; MEAS_dm s10.6 1 KB 23.5 cycles)
    CH_BLIND_B: float = 99.0       # NoC0 placement-blind median not applied (BANDS readers sit in nearest slots;
                                   # link sharing is priced by the link bound); 42 applies MEAS_dm s2's median
    CH_BLIND_NOC1_B: float = 22.0  # [M] NoC1 readers outside the endpoint row: 19-26 B/clk per channel (MEAS_dm s2)
    MC_FIX: float = 14.0           # cycles per multicast packet beyond its flits (NOC-19: 270 = 256 + 14)
    MC_HOP: float = 16.06          # cycles per hop of path reservation (NOC-19)
    UC_FIX: float = 12.0           # cycles per unicast 16 KB packet beyond its flits (NOC-21/22)
    C_RD1_16K: float = 811.0       # [M] MEAS_dm s9B: a reader's 16 KB read alone (one in flight, P = 4 read phase): a
                                   #     forwarding reader's next chunk arrives no earlier than its previous forward's end
                                   #     + this per 16 KB. With the bank share it gives s9B's chunk = max(bank share,
                                   #     read alone + (P-1) x 370): P=1-4 1394 / 1394 / 1551 / 1921 vs 1387 / 1390 / 1534 /
                                   #     2086 measured, and the router M=128 P4 readers' 15.0 us (s10.10). FWD_SERIAL=False: off
    FWD_SERIAL: bool = True
    XCH_LOAD_T: bool = True        # N2: K-split partials at the loaded factor (XCH_WORST) only while weight streams run
    CH_NOC: bool = True            # N2: per-bank weight rate from _noc max-min on the real response routes (not CH_BLIND_*)
    WLAT_NOC: bool = True          # N2: weight block first response from _noc (lat_read + door wait), not L_DRAM_US (COMP)
    WLAT_START: bool = False       # GLX: the first fill's door wait at busy fraction 1 (every reader of a bank issues its
                                   # first DEPTH blocks at launch, so the door is saturated then, whatever the run's mean
                                   # busy fraction); on for BH Galaxy chips (_clockcal.install), QB2 prices unchanged
    FWD_RD_NOC: bool = False       # N2 trial: after a forward, the chunk's reads land at lone latency + channel share
    PAGE_NOC: bool = True          # N3: DRAM activation page reads from mechanisms (issue = astream_out's compiled loop,
                                   #     landing = max(page flits at the sender's port, per-bank door / channel share), first
                                   #     page = _noc.lat_read + door wait), not C_PAGE_DRAM* / L_PAGE_DRAM_US (MEAS_dm s4:
                                   #     measured with dm_read, whose issue loop is 70 cycles / page). Probe N3 P7
                                   #     (results/n2/n2.jsonl, n3/p7_pred.py). L1 input keeps C_PAGE_L1* (OPEN: P2's
                                   #     streamer lands L1 pages at 59-118 cycles / page in situ vs 33 flits, DESIGN 2.7)
    FWD_LINK_SHARE: bool = False   # W10 s18.5, OFF: a forwarding round no shorter than its busiest column link with every
                                   #     reader's round concurrent. router M=128 P2 15.66 -> 17.17 (17.26 measured), but P4
                                   #     17.96 -> 20.89 (18.78) and ff2_8b M=128 P2 95.3 -> 110.0 (90.1): the rounds overlap
                                   #     only in part; that overlap is the missing piece (W10_HANDOVER)
    FWD_OVERLAP: bool = True       # BSM (G4): a forward round shares its busiest NoC0 link with the rounds of other
                                   #     readers that cross it at the same time (simulate fwd_overlap_cyc)
    FWD_FLUSH_ONLY: bool = True    # wstream.cpp reissues into its ring after noc_async_writes_flushed (the forward's data
                                   #     has left the core: bytes / 64 + 12 per partner), not after the acknowledged
                                   #     write (s9B's 370 includes the write barrier)
    FWD_CYC_16K: float = 370.0     # [M] P >= 2 weight forwarding: ~370 cycles per partner per 16 KB, serial with the
                                   #     reader's read issue on its RISC; not starved by the reads (1.00-1.10x)
                                   #     (MEAS_dm s9B)
    XCH_FIX: float = 205.0         # [M] K-split partial unicast: 205 + 33 cycles per 2 KB idle (MEAS_dm s9C)
    XCH_PER_2K: float = 33.0
    XCH_WORST: tuple = ((2048, 1.52), (4096, 1.79), (8192, 2.09), (16384, 2.30))  # [M] slowest core / idle under the
                                   #     32-reader load, by payload (s9C: 364/239, 486/272, 710/340, 1083/471); the
                                   #     program waits for the slowest core
    XCH_SEM: float = 220.0         # [M] the trailing semaphore write, ~200-240 cycles (s9C)
    MC_ROUTE_ROUTE: bool = True    # [M] two far-corner routes crossing each other (stacked bands' senders sharing their
                                   #     column) conflict when each sender multicasts into ONE rectangle: MEAS_dm s10.1
                                   #     (dm4 mcstack) stacked 5-row bands, senders in one column, 2.00-2.14x alone each
                                   #     (NoC1 and NoC0); with two rectangles per sender ('split', west then east) the
                                   #     stacked pair costs only 1.22x per multicast (qsa_qg P2 split pattern: 1.12x span)
    MC_RR_SINGLE_RECT: bool = True # [M] s10.1: the route-route rule applies only between single-rectangle groups
    MC_RR_SPLIT_K: float = 1.17    # [M] s10.5 (linked, astream_out's sequence): stacked senders that each alternate two
                                   #     rectangles ('split') whose routes cross do not take turns: 3420 vs 2929 cycles
                                   #     per 64 KB chunk alone (unlinked s10.1: 1.22x)
    MC_STARVE: bool = True         # [M] s10.5: two far-corner linked streams that conflict do not alternate: one sender
                                   #     runs its whole stream at its alone rate (1636 cycles / 64 KB chunk) while the other
                                   #     waits (longest single chunk 113-127 k cycles = the whole other stream). Model: the
                                   #     later group's chunk c waits for the earlier group's chunk c + (its ring in
                                   #     chunks), i.e. the end of its stream when the activation is resident
    MC_FAR_CONC: float = 0.0       # s10.1 (unlinked 16 KB probe packets): conflicting multicasts on different rectangles
                                   #     ran concurrently, each at 2.0-2.38x alone (3 senders 2.13, 4: 2.17). Not applied
                                   #     (0 = off): the op's linked runs hold the path for a whole chunk, and the A/B
                                   #     sweep's P3 / P4 plans (3-4 stacked senders) measure 1.2-1.4x slower than this
                                   #     concurrency predicts (sq4k M=256 P3, router / mtp_fc M=128 P4)
    MC_CONFLICT_K: float = 1.04    # [M] s10.5 (linked): two conflicting far-corner streams take 3397-3620 cycles per
                                   #     64 KB chunk pair against 1638-1694 alone = serial x 1.04 (unlinked s9A / s10.1:
                                   #     2.00-2.38x = serial x 1.0-1.19)
    MC_SAME_RECT_K: float = 1.0    # s10.2 (dm4 actp): S = 4 senders multicasting into ONE rectangle CONCURRENTLY end
                                   #     1.2-2.9x the serial sum (unfair arbitration). Not applied (1.0): astream_out runs
                                   #     its senders in lockstep (each waits for the previous chunk's valid word), and the
                                   #     forced L1 decode variants fit without it (s10.4: 0.91-0.99 vs 0.52-0.87 with 1.8)
    CRED_LAND: bool = True         # R1: credit atomics at the ring owner delay its chunk's page landing (ring_iter)
    PAGE_MAXRES: bool = True       # R1: a chunk's read barrier waits for the max residual of its last pages (page_terms)
    RES_LINKED: bool = True        # R1: a resident activation's multicast at the linked cost, as the ring's (mc_send)
    C_RES_PRE: float = 120.0       # [M] R1 job a (p03t08) mtp_fc M=128 P2 zones: resident owner, from the read-ahead
                                   #     to the multicast (barrier on landed pages, flush, valid set) A_RDBAR start ->
                                   #     A_MC start 110-122 cycles (no reserve / credit check: C_RING_PRE's 250 is the ring's)
    C_RES_POST: float = 70.0       # [M] same zones: A_RDBAR end -> A_MC start 58-70 (its share of C_RES_PRE after the barrier)
    C_RING_POST: float = 143.0     # [M] R1 job a (p03t08) k16k M=32 P1c1k1 ring zones: A_RDBAR end -> A_MC start 136-151
                                   #     (credit check 45-50 + flush + valid set): C_RING_PRE's part after the read barrier,
                                   #     serial with a landing-bound barrier (the rest, 107, overlaps it)
    RES_RISC: bool = True          # R1: a resident activation's senders simulated as astream_out runs them (res_iter:
                                   #     ACT_AHEAD chunks issued before the first barrier, RISC-serial issue / multicast)
    SND_RISC_SERIAL: bool = False  # s10.2 probe (not the op's order): a sender's page issue and its multicast issue add
                                   #     up when the kernel waits for each multicast's acks (dm4 actp); astream_out reads
                                   #     up to 4 chunks ahead and only flushes, and the forced decode variants fit with the
                                   #     overlap (s10.4). Kept as a switch. Original note: per
                                   #     chunk read phase + multicast phase add (bf16_hifi4 cs3 pattern: span = 0.98-1.0
                                   #     x 24 x (read 2326 + multicast 4036)); the next chunk's page issue starts after
                                   #     this chunk's multicast data issue (bytes / 64 per rectangle)
    MC_CONFLICT: bool = True       # [M] concurrent multicasts whose reserved paths share a link take turns: far-corner
                                   #     senders reserve the whole ring and fully serialize (s9A: 730 alone, 1484-1696
                                   #     each when two run at once); start-corner senders do not interfere (391-541)
    # ---- activation ring sender (Da < NB): astream_out's loop, simulated as the kernel runs it (W10, MEAS_dm s18), per
    #      sender and iteration: loop-top flush (the last own multicast's data has left), read-ahead of every own chunk
    #      whose ring slots the sender's OWN compute has released (<= ACT_AHEAD in flight), reserve, then on the owner:
    #      read barrier, credit wait (credit chain below), multicast, and with RING_RA2 a second read-ahead right after
    #      the multicast. Replaces s10.16's RING_RISC_SERIAL with the effective C_PG_ISSUE 68 (W9 s17.2b: 68 = 32 + the
    #      flush wait of the loop-top 0 / 2 batching) and W9's credit term C_CRED_FIX / C_CRED_RECV (850 + 10.3 x nrecv
    #      from the probe's go word, which was counted from the wrong point: W10 s18.2)
    RING_RA2: bool = True          # [M] astream_out.cpp (W9, MEAS_dm s17.7): read-ahead also after each own multicast.
                                   #     False = the kernel before it (the A/B sweeps of 13-18 Nov ran it)
    C_PG_ISSUE_DRAM: float = 34.2  # [M] W10 s18.1: page issue in situ, RISC cycles per request: A_IS zone per chunk =
    C_PG_ISSUE_L1: float = 32.0    #     34.2 x pages + 34 x (rows x blocks) on DRAM (k16k 1264 / attn 1402 / gdn 1668 for
    C_ROW_ISSUE: float = 34.0      #     4 / 8 / 16 row-blocks of 32 pages), 32.0 x pages + 34 x rows on L1 (1190 / 1336),
                                   #     less the zone's own ~34
    C_RING_TOP: float = 45.0       # [M] W10 s18.3 (zone timeline, ~10 cycles per zone taken out): RISC time of one ring
    C_RA_STEP: float = 70.0        #     iteration outside its waits, issues and multicast: push + loop to the top flush 45;
    C_RING_PRE: float = 250.0      #     each read-ahead check that reaches the slot test 70 (also the one that fails);
                                   #     owner, from the last read-ahead to the multicast (reserve, barrier, credit check,
                                   #     flush, valid set) 250. RA1 k16k: 45 + 70 + 250 + 70 + 70 = 505 vs 516 measured
    C_VALID_FIRST: float = 80.0    # [M] W10 s18.2: first / last member's valid word after the multicast's data has left
    C_VALID_LAST: float = 280.0    #     the sender (A_VWAIT end - A_FL end, 6 plans: 720 / 900 vs 640 after A_MC's end)
    C_MEMB_CRED: float = 114.0     # [M] W10 s18.2: a member's credit issue after its valid word (A_VWAIT end -> A_RSV
                                   #     end: 111-120 in every plan; profiled)
    C_CRED_RET: float = 266.0      # [M] W10 s18.2: credits complete at the owner = first member credit issue + 266 +
    C_CRED_RECV: float = 10.3      #     10.3 x nrecv: one atomic per 10.3 cycles at the owner (probe s17.5; in situ, one-zone
                                   #     profiles: data left -> next multicast = 507 + 9.8 x nrecv at nrecv 31 / 95; with
                                   #     a zone on every member's credit 11.9); a lone late credit (slot-gated member)
    C_CRED_RET1: float = 320.0     #     completes 320 after its issue (ff2_8b ks2: 316-329)
    C_CRED_SEEN: float = 47.0      # [M] W10 s18.2: credits complete -> multicast start (A_CRED end -> A_MC start 57-67,
                                   #     less the A_MC zone's ~10)
    BANK_PORT_RR: bool = True      # [M] W9 (MEAS_dm s17, w9_bank.py): a DRAM endpoint serves the requests that reach it
                                   #     through its router's row input and through its column input in turn (round
                                   #     robin between the two inputs), the readers behind one input equally. NoC0 reads
                                   #     enter by the row only from the endpoint's own row (x first), every other reader
                                   #     by the column; NoC1 reads (y first) all enter by the row. Bank 5, 2 row + 6
                                   #     column readers alone: 31.5-32.0 / 64.2-66.0 us measured, 33.0 / 66.0 this rule
    PKT: int = 16384               # NOC_MAX_BURST_SIZE (NOC-18)
    L_WR_US: float = 0.3           # [M] write barrier after a burst 0.28-0.40 us (MEAS_dm s1)
    L_NOC_US: float = 0.1          # NM: one-way latency of a small NoC message (semaphores, credits)
    C_PACK_BF16: float = 25.0      # [M] bf16 pack 25 cycles per tile + ~100 per pass (MEAS_cp s5)
    C_PACK_BF16_PASS: float = 100.0
    C_PACK_ACC: float = 43.3       # [M] fp32 pack with L1 accumulation incl. Dst sync (MEAS_cp s5)
    C_COPY: float = 59.0           # [M] fp32 -> bf16 copy-out 59 cycles per tile + ~370 per pass (MEAS_cp s5)
    C_COPY_PASS: float = 370.0
    C_COPY_ACC: float = 102.0      # NM: K-split copy-add per tile = copy (59) + fp32 pack with L1 acc (43)
    DEPTH: int = 8                 # weight blocks in flight per reader (program5 runtime arg 17)
    REQ_HOL: int = 0               # N9 TRIAL, off (no env switch; scripts use dataclasses.replace / AB_SET): 1 steady +
                                   #     start, 2 steady (resident doors), 3 start only. Request head-of-line
                                   #     blocking: a reader whose NoC request route runs on links that carry another
                                   #     door's requests on the SAME static request VC (wstream: vc = bank & 3) waits
                                   #     behind that door's unaccepted requests (P12 / P13); its share of its own door
                                   #     input then follows its round trip (closed loop), not an equal split
    REQ_VC_BUF: float = 1e9        # [M] N9 P13 (exabox 234433): no cap seen: X 3 / 4 / 7 shared links from the door
                                   #     waits behind the same 25.5 requests at d 8
    DOOR_ACC: float = 6.5          # [M] N9 P13: X's wait = (door 2's outstanding requests - 6.5) x its piece time,
                                   #     linear over d 2 / 3 / 4 / 6 / 8 (1.5 / 5.5 / 9.5 / 17.4 / 25.5 ahead, 4 d - 6.5),
                                   #     0 at d 1 (4 outstanding); the door holds ~6.5 accepted (N4 P10: ~4.7 + service)
    ACT_AHEAD: int = 2             # activation chunks read ahead per sender (astream_out.cpp ACT_RA; 4 before R1: four
                                   #     chunk issues before the first barrier delayed every resident plan's first multicast)
    WDIST_RD: bool = True          # [M] s10.17: ROWS weight distribution, per block NS x KB reads then the multicast
    C_WDIST_RD: float = 95.0       # [M] s10.17, DRAM input: W_BRD / reads, 79-117 (sf / qsa_kv). QKV: W_BRD holds the
                                   #     multicast too ((W_BRD - W_BMC) / reads = 55 sf, 68 qsa_kv), so the DRAM form
                                   #     prices the multicast twice; kept for DRAM input only (wdist_cycles, QKV-3)
    C_WDIST_RD_L1: float = 47.0    # [M] QKV exabox 238958 (main, ROWS ACT_RA 1), L1 input (no activation in the channels):
                                   #     wdist W_BRD - W_BMC = 3.0 k cycles per 64 ~1 KB requests in situ = probe P9 alone
    ROWS_L1_AGG: bool = False      # [M] QKV exabox 238958 (ACT_RA 1): qsa_kv M=4096 L1, all 110 cores' 21 MB of L1 rows are
                                   #     read by 42 k cycles (slowest core, median 24 k: >= 650 GB/s), not at 365 GB/s; the
                                   #     s10.13 cap (True) was measured under the 4-chunk start-up burst
    ROWS_NOC: bool = True          # N4: ROWS page issue = astream_out's compiled loop (C_PG_ISSUE + C_ROW_ISSUE per row
                                   #     and block, as BANDS) and first responses from _noc.lat_read, instead of
                                   #     C_PAGE_DRAM / C_PAGE_L1 (dm_read's 70-cycle divide loop) and L_PAGE_DRAM_US / L_L1_US
    ROWS_DRAM_GBPS: float = 365.0  # [M] 110 spread readers, 2 KB interleaved pages, NoC0 (probe_row.py; DRM-9 388)
    DRAM_CYC_PER_B: float = 0.022  # [M] busy core-cycle equivalents per DRAM byte (MEAS_cp s3)
    NOC_CYC_PER_B: float = 0.011   # [M] per NoC-only byte (MEAS_cp s3)


C = Consts()


def dtype_name(w):
    return TB_NAME.get(w.tb, "bf8")


# ----------------------------------------------------------------------------------------------- program rebuild
def build(w, M, P, th=None, cs=1, ks=1, in_l1=False, out_l1=False, swap=False, act="onerect", compact=False,
          ring_senders=None, corner="member"):
    """Mirror _bands.program5 for one variant: every quantity the kernels receive. -> dict or None (infeasible)."""
    from . import _bands as B
    from . import _hw as H

    sh = w.shape5(M, P, th, cs, ks)
    if sh is None:
        return None
    lay = w.layout(ks if ks > 1 else P, cs, compact=compact)
    if lay is None or not B.buildable_layout(lay, ks):  # more forwarding partners than wstream has slots
        return None
    noc_a, noc_w = (0, 1) if swap else (1, 0)
    th, m_r, kb, NB, Da, act_tb = sh["th"], sh["m_r"], sh["kb"], sh["NB"], sh["Da"], sh["act_tb"]
    member_w = {c: g["strip"].w for g in lay["groups"] for c in g["cores"]}
    widths = sorted(set(member_w.values()))
    wr = w.width_rings(widths, sh["D"], NB, kb, sh["spill"], sh["KCB"], Da)
    if wr is None:
        return None
    Dw, KCB = wr
    wslot = w.ring_slot(widths, Dw, kb, NB)  # slot-padded ring (VOC): a narrower strip's pieces stop at block ends
    everyone = {c for br in lay["rects"] for r in br["rects"] for c in r["cores"]} | set(member_w)
    bbox = H.bbox_cores(sorted(everyone))
    readers, member_of = [], {}
    for g in lay["groups"]:
        st = g["strip"]
        wb = kb * st.w * w.tb
        Gw = B.chunk_blocks(NB, Dw[st.w], wb, 49152)
        for bi, rd, partners in B.wstream_readers(g, ks):
            row_b = st.row_stride or st.w * w.tb
            # a row-strided strip (column split, DRAM-sharded weight) is read one strip row per request: st.w tiles
            # (wstream.cpp row_bytes = st.w * tb), not the parent row stride [W6: was row_b, 2-5x too big at cs 2-3]
            strided = cs > 1 or bool(st.row_stride)
            piece = min(C.PKT, st.w * w.tb) if strided else C.PKT
            if wslot and kb * st.w < wslot and not strided:
                piece = wb / -(-wb // C.PKT)  # wstream: no piece crosses a padded block's end (mean piece)
            # ISR: the RISC cycles per request of the wstream loop this reader runs: the division-free row loop for a
            # row-strided strip whose rows fit one packet and whose ring is not slot-padded (wstream fast_rows), else
            # the generic piece loop
            padded = bool(wslot) and kb * st.w != wslot and Dw[st.w] < NB
            iss = C.C_ISS_ROW if (strided and st.w * w.tb <= C.PKT and not padded) else C.C_ISS_PIECE
            readers.append(dict(core=rd, bank=st.bank, w=st.w, blk=wb, nb=NB, Gw=Gw, D=Dw[st.w],
                                partners=partners, piece=piece, band=bi, iss=iss))
        for bi, c in enumerate(g["cores"]):
            member_of[c] = (g, bi)
    # activation chunks and groups, as program5
    strip_b = max(member_w.values()) * sh["Kt"] * w.tb
    ratio = strip_b / (NB * m_r * kb * act_tb)
    acap = (131072 if th < 32 else 65536) if ratio < 0.6 else (65536 if ratio <= 1.5 else 32768)
    l1_par = in_l1 and P <= 2 and NB >= 8
    if l1_par:
        acap = min(acap, max(1, NB // 4) * m_r * kb * act_tb)
    Ga = B.chunk_blocks(NB, Da, m_r * kb * act_tb, acap)
    nchunk = -(-NB // Ga)
    co = w.co
    agroups = []
    for bi, br in enumerate(lay["rects"]):
        band_members = sorted(br["members"], key=lambda c: (c[1], c[0]))
        groups = [(band_members, br["rects"])]
        if len(br["rects"]) > 1 and act == "aside":
            groups = [([c for c in band_members if c in set(r["cores"])], [r]) for r in br["rects"]]
            groups = [g for g in groups if g[0]]
        elif len(br["rects"]) > 1 and act == "onerect":
            xs0 = [v for r in br["rects"] for v in (r["noc0"][0], r["noc0"][2])]
            ys0 = [v for r in br["rects"] for v in (r["noc0"][1], r["noc0"][3])]
            box = (min(xs0), min(ys0), max(xs0), max(ys0))
            inside = [c for c in bbox if box[0] <= co[c][0] <= box[2] and box[1] <= co[c][1] <= box[3]]
            groups = [(band_members, [dict(noc0=box, cores=inside)])]
        for members, rects in groups:
            S = B.act_senders(P, th, Da >= NB, l1_par, nchunk, len(members))
            if ring_senders is not None and Da < NB:
                S = min(S, ring_senders)
            sides = [[c for c in members if c in set(r["cores"])] for r in rects]
            order = [c for pair in itertools.zip_longest(*sides) for c in pair if c is not None]
            order = _corner_order(B, co, order, rects, noc_a == 1)  # AMM_ACT_CORNER=start (W1): start-corner senders
            senders = order[:S]
            mv = min(m_r, sh["Mt"] - bi * m_r) if ks == 1 else m_r
            agroups.append(dict(band=bi, members=members, rects=rects, senders=senders, S=S, m_valid=mv))
    # ISR-5: an L1-sharded output's shard geometry (mh, kw, ncol, shard cores) when the caller set one (w.out_geo,
    # _l1s.matmul): its writes are priced on their NoC0 routes (out_l1_links); None prices the aggregate L1 write cap
    out_geo = getattr(w, "out_geo", None) if out_l1 else None
    return dict(sh=sh, lay=lay, swap=swap, noc_a=noc_a, noc_w=noc_w, Dw=Dw, wslot=wslot, KCB=KCB, readers=readers,
                member_of=member_of, member_w=member_w, agroups=agroups, Ga=Ga, nchunk=nchunk, ks=ks, P=P, cs=cs,
                th=th, m_r=m_r, kb=kb, NB=NB, Da=Da, act_tb=act_tb, in_l1=in_l1, out_l1=out_l1, bbox=bbox,
                spill=sh["spill"], M=M, act=act, compact=compact, corner=corner, out_geo=out_geo)


def _corner_order(B, co, order, rects, noc1):
    """The op's sender ranking (_bands.start_corner_order: AMM_ACT_CORNER=start puts the senders with the shortest NoC
    route to their rectangles' start corner first); the caller's order on an op without it."""
    f = getattr(B, "start_corner_order", None)
    return f(co, order, rects, noc1) if f is not None else order


# ----------------------------------------------------------------------------------------------- physical helpers
def rect_phys(die, rect_noc0):
    x0, y0, x1, y1 = rect_noc0
    px0, py0 = die.phys[die.inv[(x0, y0)]]
    px1, py1 = die.phys[die.inv[(x1, y1)]]
    return px0, py0, px1, py1


def start_corner(die, rect_noc0, noc):
    """The corner a multicast on `noc` starts from: NoC0 NW, NoC1 SE (MEAS_dm s3)."""
    px0, py0, px1, py1 = rect_phys(die, rect_noc0)
    return (px0, py0) if noc == 0 else (px1, py1)


def sender_pos(die, sender, rect_noc0, noc, corner="member"):
    """Physical position the multicast is injected from: the sender core, or (corner="start", a priced candidate only:
    no kernel places it there yet) the rectangle's start corner."""
    return start_corner(die, rect_noc0, noc) if corner == "start" else die.phys[sender]


def reserved_links(die, src, rect_noc0, noc):
    """Links a path-reserved multicast holds: the route from the injection point to the start corner plus the
    rectangle's fan-out tree in the NoC's dimension order [A]: NoC0 (x then y) east along the start row, then south
    down every column; NoC1 (y then x) north up the start column, then west along every row. With this tree two
    side-by-side far-corner senders collide on the shared bottom row (MEAS_dm s9A), while bands stacked on top of each
    other do not (their routes wrap through other bands only in the sender's column, whose north links no other band's
    tree uses: the K-split / P2 'split' plans that run two bands' far-corner senders at once fit without it).
    -> (route links, tree links). Two multicasts conflict when one's route or tree crosses the other's tree [A]: two
    routes crossing each other (stacked bands' senders in one column) measured no conflict (P1 ks2 split decode)."""
    px0, py0, px1, py1 = rect_phys(die, rect_noc0)
    sc = (px0, py0) if noc == 0 else (px1, py1)
    route = set((noc,) + l[:2] for l in (die.path0(src, sc) if noc == 0 else die.path1(src, sc)))
    links = set()
    if noc == 0:
        for x in range(px0, px1):
            links.add((0, (x, py0), (x + 1, py0)))
        for x in range(px0, px1 + 1):
            for y in range(py0, py1):
                links.add((0, (x, y), (x, y + 1)))
    else:
        for y in range(py1, py0, -1):
            links.add((1, (px1, y), (px1, y - 1)))
        for y in range(py0, py1 + 1):
            for x in range(px1, px0, -1):
                links.add((1, (x, y), (x - 1, y)))
    return route, links


def mc_hops(die, sender, rect_noc0, noc, corner="member"):
    """H of NOC-19 for a multicast from `sender` (logical) into a rectangle given in translated NoC0 coords (MEAS_dm
    s3): from the NoC's start corner (NoC0 NW, NoC1 SE) the path reservation follows the physical span; from elsewhere
    the torus route to the start corner and across, every wrong-corner rectangle measured H = 27 -> min(route, 27)."""
    px0, py0, px1, py1 = rect_phys(die, rect_noc0)
    s = sender_pos(die, sender, rect_noc0, noc, corner)
    span = (px1 - px0) + (py1 - py0)
    if noc == 0:
        route = die.hops0(s, (px0, py0)) + span
    else:
        route = die.hops1(s, (px1, py1)) + span
    return min(route, C.MC_WRONG_H)


def xch_cycles(nbytes, c=C, loaded=True):
    """[M] MEAS_dm s9C: one core's partial unicast (205 + 33 / 2 KB idle) at the slowest core's factor under the
    weight readers' load, plus the semaphore write. loaded=False (N2): no weight stream is running when the partials
    leave (the readers have finished), so the idle cost applies: XCH_WORST is s9C's 32-reader load."""
    if not loaded:
        return c.XCH_FIX + c.XCH_PER_2K * nbytes / 2048 + c.XCH_SEM
    pts = c.XCH_WORST
    if nbytes <= pts[0][0]:
        k = pts[0][1]
    else:
        k = pts[-1][1]
        for (b0, k0), (b1, k1) in zip(pts, pts[1:]):
            if nbytes <= b1:
                k = k0 + (k1 - k0) * (nbytes - b0) / (b1 - b0)
                break
    return (c.XCH_FIX + c.XCH_PER_2K * nbytes / 2048) * k + c.XCH_SEM


def mc_resources(die, pl, groups, c=C):
    """{(group, rect): resource id}: union of (group, rect) pairs whose multicasts' reserved links overlap."""
    keys, routes, trees = [], [], []
    for gi, g in enumerate(groups):
        for ri, r in enumerate(g["rects"]):
            keys.append((gi, ri))
            rs, ts = set(), set()
            if c.MC_CONFLICT:
                for s in g["senders"]:
                    a, b = reserved_links(die, sender_pos(die, s, r["noc0"], pl["noc_a"], pl["corner"]), r["noc0"],
                                          pl["noc_a"])
                    rs |= a
                    ts |= b
            routes.append(rs)
            trees.append(ts)
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}  # tree link -> first multicast holding it
    for i, ts in enumerate(trees):
        for l in ts:
            j = owner.setdefault(l, i)
            if j != i:
                parent[find(i)] = find(j)
    for i, rs in enumerate(routes):
        for l in rs:
            j = owner.get(l)
            if j is not None and j != i:
                parent[find(i)] = find(j)
    soft = set()
    if c.MC_ROUTE_ROUTE:  # routes crossing routes (stacked bands' far-corner senders sharing a column)
        rown, sown = {}, {}
        for i, rs in enumerate(routes):
            multi = c.MC_RR_SINGLE_RECT and len(groups[keys[i][0]]["rects"]) > 1
            for l in rs:
                if multi:  # [M] s10.1: a sender alternating two rectangles: no turns, 1.22x per multicast
                    j = sown.setdefault(l, i)
                    if keys[j][0] != keys[i][0]:
                        soft |= {keys[i], keys[j]}
                    continue
                j = rown.setdefault(l, i)
                if j != i:
                    parent[find(i)] = find(j)
    xc = {}
    # only where measured: a ring activation (credits exist; resident decode has none) and side groups of ONE band
    # ('aside'); stacked / K-split bands' groups (P2, ks2 split) measured no such penalty (ab_check: pricing them
    # this way moved attn_70b M=128 P1c1k2 split 66.8 -> 103.7 vs 70.7 measured)
    if c.MC_XCRED and len(groups) > 1 and pl["Da"] < pl["NB"] and pl.get("act") == "aside":
        # N7 (exabox 233655, gdn_in M=128 aside zones): every member issues its credit atomic for chunk c within
        # ~100 cycles of the others, yet the sender's credit wait runs 800-5600 cycles on 13 of 20 chunks (onerect:
        # ~190). The atomics (request class, the class a path-reserved multicast reserves) of one side group route
        # north then west along row 11 through the other side group's tree and wait for its linked run. Page
        # responses (response class) share such links flit by flit instead (2D in0 landing, MC_RESP_PG = 33).
        # Measured: the two groups' A_MC runs never overlap (they alternate). So such groups share one multicast
        # resource, taking turns at no extra cost per run and without starvation (each group's own chain paces it).
        noc = pl["noc_a"]
        cred = []
        for gi, g in enumerate(groups):
            ls = set()
            for s in g["senders"]:
                dst = tuple(die.phys[s])
                for m in g["members"]:
                    src = tuple(die.phys[m])
                    if src != dst:
                        ls |= {(noc, l[0], l[1]) for l in (die.path1(src, dst) if noc == 1 else die.path0(src, dst))}
            cred.append(ls)
        for i, ki in enumerate(keys):
            for j, kj in enumerate(keys):
                # only groups the tree / route rules leave independent (a real conflict keeps MC_CONFLICT_K and
                # MC_STARVE, s10.5)
                if (ki[0] != kj[0] and groups[ki[0]]["band"] == groups[kj[0]]["band"] and find(i) != find(j)
                        and cred[ki[0]] & (trees[j] | routes[j])):
                    xc[ki] = xc[kj] = True
                    parent[find(i)] = find(j)
    out = {k: find(i) for i, k in enumerate(keys)}
    out["_soft"] = soft
    out["_xc"] = xc
    return out


def page_crossings(die, pl, groups):
    """N7 (MC_XPAGE): {(group, rect): {sender: share of that sender's activation pages whose response route (on noc_a,
    from its DRAM doors or, for L1 input, every core) uses a link of the rectangle's reserved multicast tree}}."""
    noc = pl["noc_a"]
    N_ = _c2._noc
    if pl["in_l1"]:
        srcs = [tuple(v) for v in die.phys.values()]
    else:
        srcs = [tuple(d) for d in (N_.EP_NOC1 if noc == 1 else N_.EP_NOC0)]
    snd = sorted({s for g in groups for s in g["senders"]})
    routes = {}
    for s in snd:
        dst = tuple(die.phys[s])
        rl = []
        for src in srcs:
            if src == dst:
                rl.append(set())
                continue
            p = die.path1(src, dst) if noc == 1 else die.path0(src, dst)
            rl.append({(noc, l[0], l[1]) for l in p})
        routes[s] = rl
    out = {}
    for gi, g in enumerate(groups):
        for ri, r in enumerate(g["rects"]):
            links = set()
            for s in g["senders"]:
                a, b = reserved_links(die, sender_pos(die, s, r["noc0"], noc, pl["corner"]), r["noc0"], noc)
                links |= a | b
            x = {}
            for s in snd:
                n = sum(1 for rl in routes[s] if rl & links)
                if n:
                    x[s] = n / len(routes[s])
            out[(gi, ri)] = x
    return out


def mc_sets(res):
    """{(group, rect): (serial resource, cost factor)} and {("_hp", group, rect): earlier groups} from mc_resources:
    conflicting multicasts of different sender groups share one serial resource at MC_CONFLICT_K and the later group is
    starved (MC_STARVE, MEAS_dm s10.5); 'split' route crossings cost MC_RR_SPLIT_K (s10.5); MC_FAR_CONC (off) would
    run them concurrently instead (unlinked probe, s10.1)."""
    soft = res.get("_soft", set())
    xc = res.get("_xc", {})
    res = {k: r for k, r in res.items() if k not in ("_soft", "_xc")}
    members = {}
    for k, r in res.items():
        members.setdefault(r, []).append(k)
    out = {}
    for k, r in res.items():
        # earlier groups that starve this one (s10.5); not when the set exists only through crossing credits
        hp = sorted({kk[0] for kk in members[r] if kk[0] < k[0] and not (k in xc and kk in xc)})
        out[("_hp",) + k] = hp
        n_grp = len({kk[0] for kk in members[r]})  # sender groups in the conflict set (one group = one sender chain)
        if n_grp > 1 and C.MC_FAR_CONC:
            out[k] = (("own",) + k, C.MC_FAR_CONC)
        elif n_grp > 1:
            out[k] = (r, 1.0 if k in xc else C.MC_CONFLICT_K)
        else:
            out[k] = (r, C.MC_RR_SPLIT_K if k in soft else 1.0)
    return out


def uc_cycles(nbytes, c=C):
    n = max(1, -(-nbytes // c.PKT))
    return nbytes / 64.0 + n * c.UC_FIX


def link_load(w, pl):
    """Bytes on the busiest physical NoC0 link from the weight responses (NoC0 reads only)."""
    if pl["noc_w"] != 0:
        return 0.0
    die = geometry(w)
    load = {}
    for r in pl["readers"]:
        ep = EP_NOC0[r["bank"]]
        nbytes = r["blk"] * r["nb"]
        for l in die.path0(ep, die.phys[r["core"]]):
            load[l] = load.get(l, 0) + nbytes
    return max(load.values()) if load else 0.0


def port_share(act, rate, caps, piece):
    """[M] W9: the endpoint serves one request per turn, its router's inputs (row, column) in turn and the readers
    behind one input in turn, so a reader's byte rate is (turns it gets) x (its request size): per input an equal
    share of the turns, within the input an equal share of those. A reader limited by its own issue rate (cap) takes
    only that and leaves its turns to the others (iterated)."""
    fixed, R = {}, rate
    while True:
        live = {p: [i for i in g if i not in fixed] for p, g in act.items()}
        live = {p: g for p, g in live.items() if g}
        if not live:
            return fixed
        wsum = sum(piece[i] / len(live) / len(g) for g in live.values() for i in g)
        r_i = {i: R * piece[i] / len(live) / len(g) / wsum for g in live.values() for i in g}
        over = {i: caps[i] for i, v in r_i.items() if v > caps.get(i, float("inf"))}
        if not over:
            r_i.update(fixed)
            return r_i
        fixed.update(over)
        R -= sum(over.values())


REQ_VC = lambda b: b & 3  # the 1D model's strip VC map (_mode1d strip_vcmap) and the N9 req_hol trial; the BANDS
                          # programs set their weight readers' VCs with door_vcs since ISR (DESIGN 2.24)


def door_vcs(w, readers, noc_w):
    """N9: the static request VC of each DRAM door's weight readers for one program (wstream arg 16; _bands.program5
    and the model both call this with the program's (logical reader core, bank) list): _noc.assign_vcs, the 4-colouring
    of the doors' request-crossing graph with the fewest crossings left on a shared VC (a request that passes another
    door's router on that door's VC queues behind its unaccepted requests, P13). -> {bank: vc}"""
    N_ = _c2._noc
    die = geometry(w)
    ep = N_.EP_NOC0 if noc_w == 0 else N_.EP_NOC1
    key = ("vcs", noc_w, tuple(sorted(set(readers))))
    cache = w.__dict__.setdefault("_vcs", {})
    if key not in cache:
        flows = [(tuple(die.phys[c]), tuple(ep[b])) for c, b in readers]
        v = N_.assign_vcs(noc_w, flows)
        by_ep = {tuple(e): b for b, e in enumerate(ep)}
        cache[key] = {by_ep[d]: c for d, c in v.items()}
    return cache[key]


def req_hol(w, pl, ch_b, c=C, f=None, ub=None, bank_eff=None):
    """N9 (REQ_HOL): extra cycles per request of each weight reader from head-of-line blocking behind another door's
    requests. Requests are 1-flit packets on a STATIC VC (wstream: vc = bank & 3; tt-metal reads set NOC_CMD_VC_STATIC).
    Requests waiting for a busy door b2 queue on its request links back from b2's router (REQ_VC_BUF per link and VC).
    A request of reader i on the same VC whose route passes THROUGH b2's router on those links enters that queue at the
    first of them: ahead = min(backlog of the readers whose requests run on that last link into b2, REQ_VC_BUF x the
    contiguous shared links before b2), and moves one place per piece b2 accepts: wait = ahead x b2's piece time.
    backlog = their requests in flight beyond their part of the door's accepted queue (DOOR_ACC), when b2 is saturated
    (busy fraction u = 1); M/D/1 mean queue u^2 / (2 (1 - u)) when paced. Waits behind several doors add (the queues
    lie one after another on the route). -> ({reader index: {b2: cycles}}, {b2: piece cycles})"""
    N_ = _c2._noc
    die = geometry(w)
    noc = pl["noc_w"]
    ep = N_.EP_NOC0 if noc == 0 else N_.EP_NOC1
    R = pl["readers"]
    fk = (f or c.F_MAX) * 1e3
    vc = {b: REQ_VC(b) for b in range(8)} if REQ_VC else door_vcs(w, [(r["core"], r["bank"]) for r in R], noc)
    route = {i: N_.route(noc, tuple(die.phys[r["core"]]), ep[r["bank"]]) for i, r in enumerate(R)}
    # requests in flight per reader: DEPTH blocks of blk bytes issued as pieces of up to `piece` bytes (wstream)
    nfl = {i: max(1.0, min(r["nb"], c.DEPTH) * r["blk"] / max(1, r["piece"])) for i, r in enumerate(R)}
    byb = {}
    for i, r in enumerate(R):
        byb.setdefault(r["bank"], []).append(i)
    tpc = {}
    for b in byb:
        chb = ch_b[b] * 1e3 / fk  # B / cycle
        # the door accepts the next weight request after a weight piece AND its share of the other traffic of the
        # channel (DRAM activation pages read through the bank's other door): piece / (rate x weight share)
        wb = sum(R[j]["blk"] * R[j]["nb"] for j in byb[b])
        sh = min(1.0, wb / bank_eff[b]) if bank_eff and bank_eff[b] > 0 else 1.0
        pc = sum(min(R[j]["piece"], R[j]["blk"] * R[j]["nb"]) for j in byb[b]) / len(byb[b])  # queued request size
        tpc[b] = pc / (chb * sh) if chb > 0 else 0.0
    out, start, cross = {}, {}, set()
    for i, r in enumerate(R):
        ri = route[i]
        for b2, js in byb.items():
            if b2 == r["bank"] or vc[b2] != vc[r["bank"]]:
                continue
            node = tuple(ep[b2])
            # i's route must pass through b2's router: the link of i's route that enters it
            k = next((q for q, l in enumerate(ri) if l[0] == noc and tuple(l[2]) == node), None)
            if k is None:
                continue
            into = ri[k]
            q_js = [j for j in js if into in route[j]]  # b2's readers whose requests arrive on the same link
            if not q_js:
                continue
            lk = set().union(*(set(route[j]) for j in q_js))
            n = 0
            while k - n >= 0 and ri[k - n] in lk:
                n += 1
            # at kernel start every reader issues its first min(DEPTH, ring) requests at once: each door is backlogged
            # by them (the first blocks of a crossing reader wait behind it); afterwards only resident (unpaced) readers
            # keep their door saturated (ring readers are paced: arrivals at the consumption rate, no queue)
            nf = sum(nfl[j] for j in q_js) - c.DOOR_ACC * len(q_js) / len(js)
            if nf > 0 and n:
                wq = min(nf, c.REQ_VC_BUF * n) * tpc[b2]
                cross.add((r["bank"], b2))
                if c.REQ_HOL != 2:
                    start.setdefault(i, {})[b2] = wq
                if c.REQ_HOL != 3 and all(R[j]["D"] >= R[j]["nb"] for j in js):
                    out.setdefault(i, {})[b2] = wq
    # mutual blocking (two doors whose requests each pass the other's door on one VC, e.g. both doors of a row on
    # their row's ring): the requests share ONE FIFO that both doors drain, and P12 (all banks, one VC) shows bank 0 /
    # bank 4's row-11 readers equal (86.9-89.3 k): no per-door head-of-line term then
    pairs = cross
    out = {i: {b2: v for b2, v in d.items() if (b2, R[i]["bank"]) not in pairs} for i, d in out.items()}
    start = {i: {b2: v for b2, v in d.items() if (b2, R[i]["bank"]) not in pairs} for i, d in start.items()}
    out = {i: d for i, d in out.items() if d}
    start = {i: d for i, d in start.items() if d}
    return out, start, tpc


def port_share_hol(act, rate, caps, piece, hw, fk, depth):
    """N9 (REQ_HOL): the door's inputs in turn (W9), each input a FIFO closed loop: reader i keeps `depth` requests out,
    its round trip = the input's queue wait W + its own head-of-line wait hw[i] (cycles); with every reader backlogged
    its rate is depth x piece / (W + hw[i]), W solved so the input's readers take the input's share. Equal hw gives
    port_share's equal split. An input whose readers cannot take their half (W -> 0) leaves the rest to the other."""
    out = {}
    live = {p: g for p, g in act.items() if g}
    if not live:
        return out

    tsv = max(piece.values()) / (rate / fk)  # the door's service of one piece (cycles)

    def take(g, W):  # bytes / us of input g at queue wait W (cycles): depth pieces per round trip W + hw + service
        return sum(min(caps.get(i, float("inf")), depth[i] * piece[i] / max(1.0, W + hw[i] + tsv) * fk) for i in g)

    share = {p: rate / len(live) for p in live}
    if len(live) == 2:  # work conserving: an input that cannot take its half at W = 0 leaves the rest to the other
        p1, p2 = list(live)
        m1, m2 = take(live[p1], 0.0), take(live[p2], 0.0)
        if m1 < share[p1]:
            share = {p1: m1, p2: rate - m1}
        elif m2 < share[p2]:
            share = {p1: rate - m2, p2: m2}
    for p, g in live.items():
        lo, hi = 0.0, 1e9
        if take(g, 0.0) <= share[p]:
            W = 0.0
        else:
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if take(g, mid) > share[p]:
                    lo = mid
                else:
                    hi = mid
            W = hi
        for i in g:
            out[i] = min(caps.get(i, float("inf")), depth[i] * piece[i] / max(1.0, W + hw[i] + tsv) * fk)
    return out


def port_phases(w, pl, ch_b, bank_eff, stretch, c=C, caps=None, f=None):
    """[M] BANK_PORT_RR: each reader's service rate over time (bytes / us), the bank's rate shared round robin between
    its endpoint router's row and column inputs and equally among the readers behind one input (fluid: a reader that
    has all its bytes leaves its share to the rest). -> {reader index: [(t_from_us, rate), ...]}"""
    die = geometry(w)
    out = {}
    hol, ends = {}, None
    if c.REQ_HOL and pl["readers"]:
        hol, hol0, tpc = req_hol(w, pl, ch_b, c, f, None, bank_eff)
        pl["_hol0"] = hol0
        if hol:  # the blocking door's backlog exists until its own readers are done: their ends without blocking
            c0 = __import__("dataclasses").replace(c, REQ_HOL=False)
            base = port_phases(w, pl, ch_b, bank_eff, stretch, c0, caps, f)
            ends = {}
            for i, ph_ in base.items():
                r = pl["readers"][i]
                ends[r["bank"]] = max(ends.get(r["bank"], 0.0), phase_finish(ph_, 0.0, r["blk"] * r["nb"]))
    fk = (f or c.F_MAX) * 1e3
    for b in range(8):
        idx = [i for i, r in enumerate(pl["readers"]) if r["bank"] == b]
        if not idx:
            continue
        rate = ch_b[b] * 1e3 * sum(pl["readers"][i]["blk"] * pl["readers"][i]["nb"] for i in idx) / max(bank_eff[b], 1)
        rate /= stretch
        ex, ey = EP_NOC0[b]
        port = {i: ("row" if (pl["noc_w"] == 1 or die.phys[pl["readers"][i]["core"]][1] == ey) else "col") for i in idx}
        left = {i: float(pl["readers"][i]["blk"] * pl["readers"][i]["nb"]) for i in idx}
        caps = caps or {}
        t = 0.0
        ph = {i: [] for i in idx}
        bh = any(i in hol for i in idx)
        if bh:
            N_ = _c2._noc
            ep_ = (N_.EP_NOC0 if pl["noc_w"] == 0 else N_.EP_NOC1)[b]
            lat0 = {i: N_.lat_read(pl["noc_w"], tuple(die.phys[pl["readers"][i]["core"]]), ep_,
                                   min(pl["readers"][i]["piece"], pl["readers"][i]["blk"]), dram=True,
                                   c_iss=N_.C_ISS["wstream"]) for i in idx}
        while left:
            act = {}
            for i in left:
                act.setdefault(port[i], []).append(i)
            if bh:
                # round trip outside the door's queue: the lone read (issue, request / response hops, service, flits)
                # plus the head-of-line waits of the doors still streaming
                hw = {i: lat0[i] + sum(v for b2, v in hol.get(i, {}).items() if t < ends.get(b2, 0.0)) for i in left}
                r_i = port_share_hol(act, rate, caps, {i: pl["readers"][i]["piece"] for i in idx}, hw, fk,
                                     {i: max(1.0, min(c.DEPTH, rr["nb"], rr["D"]) * rr["blk"] / max(1, rr["piece"]))
                                      for i, rr in ((i, pl["readers"][i]) for i in idx)})
                nxt = [e for e in ends.values() if e > t]
            else:
                r_i = port_share(act, rate, caps, {i: pl["readers"][i]["piece"] for i in idx})
                nxt = []
            for i in r_i:
                if not ph[i] or ph[i][-1][1] != r_i[i]:
                    ph[i].append((t, r_i[i]))
            dt = min(left[i] / r_i[i] for i in r_i)
            if nxt:
                dt = min(dt, min(nxt) - t)
            t += dt
            for i in list(left):
                left[i] -= r_i[i] * dt
                if left[i] <= 1e-6 * max(1.0, r_i[i]):
                    del left[i]
        out.update(ph)
    return out


def phase_finish(ph, t0, nbytes):
    """time at which a reader with service phases ph (bytes / us from each time on) has moved nbytes more from t0"""
    t = t0
    for k, (ts, r) in enumerate(ph):
        te = ph[k + 1][0] if k + 1 < len(ph) else float("inf")
        if te <= t:
            continue
        cap = (te - max(t, ts)) * r
        if nbytes <= cap:
            return max(t, ts) + nbytes / r
        nbytes -= cap
        t = te
    return t


_PF_CACHE = {}


def _portfair_cached(flows, caps):
    """_noc.portfair of the weight-response flows, memoized: the same layouts recur across variants, budgets and the
    clock fixed point (505 calls, 37 distinct over 15 plans), and the fixed point costs ~10 ms. The channel caps are
    taken to 1/256 B/clk (0.01 % of a channel) so clock-iteration neighbours share an entry."""
    N_ = _c2._noc
    q = {k: round(v * 256) / 256 for k, v in caps.items()}
    key = (tuple(sorted((i, links) for i, (links, _) in flows.items())), tuple(sorted(q.items())))
    r = _PF_CACHE.get(key)
    if r is None:
        if len(_PF_CACHE) > 4096:
            _PF_CACHE.clear()
        r = _PF_CACHE[key] = N_.portfair(flows, N_._Caps(q))
    return r


def channel_rates(w, pl, f, c=C):
    """GB/s per DRAM channel for this program's weight readers (MEAS_dm s2): endpoint-row / unshared readers reach the
    channel rate (min(rate, 64 B x f)); NoC1 readers outside their endpoint row the path-bound blind rate; requests of
    s bytes occupy REQ_A + s / REQ_B cycles. -> (rates[8], bank bytes incl. activation pages[8])"""
    die = geometry(w)
    ch = c.CH_GBPS if pl["noc_w"] == 0 else c.CH_GBPS_NOC1
    ch = min(ch, c.EP_B_PER_CLK * f)
    bank_b = [0.0] * 8
    for r in pl["readers"]:
        bank_b[r["bank"]] += r["blk"] * r["nb"]
    ch_b = [ch] * 8
    eps = EP_NOC0

    def in_row(r):
        ex, ey = eps[r["bank"]]
        px, py = die.phys[r["core"]]
        return py == ey and (1 <= px <= 8 if ex == 0 else px >= 10)

    ra = c.REQ_A_RD if pl["noc_w"] == 0 else c.REQ_A_CYC  # ISR: REQ_A_RD is the NoC0 endpoint-row measurement
    eff16 = (c.PKT / c.REQ_B) / (ra + c.PKT / c.REQ_B)
    link_banks = {}
    if pl["noc_w"] == 0:
        for r in pl["readers"]:
            for l in die.path0(eps[r["bank"]], die.phys[r["core"]]):
                link_banks.setdefault(l, set()).add(r["bank"])
    mm = None
    if c.CH_NOC and pl["readers"]:
        # N2: the weight responses' link sharing from _noc: every reader is a flow from its bank's door (noc_w) to its
        # core on its dimension-order route (64 B/clk links), every bank's flows share its channel pseudo-link (ch);
        # max-min over all flows. A bank's rate = the sum of its readers' shares. Replaces the placement-blind caps
        # CH_BLIND_B / CH_BLIND_NOC1_B (COMP, MEAS_dm s2 medians)
        N_ = _c2._noc
        ep_ = N_.EP_NOC0 if pl["noc_w"] == 0 else N_.EP_NOC1
        fk_ = f * 1e3
        chb = ch * 1e3 / fk_  # B / AICLK
        flows, caps = {}, {}
        for i, r in enumerate(pl["readers"]):
            flows[i] = ((("ch", r["bank"]),) + N_.route(pl["noc_w"], ep_[r["bank"]], tuple(die.phys[r["core"]])), 1e9)
            caps[("ch", r["bank"])] = chb
        # R1: shared per router INPUT PORT (round robin between the ports, then among one port's flows: W9's door rule
        # applied to every link, _noc.portfair), not per flow. [M] R1 job j (p03t08, mtp_fc M=32 compact, weight
        # readers alone by bank mask): bank 0's three row-2 readers alone 6872 cycles, bank 4's two 5302; together
        # 8592 / 6723 (they share row 11 east of door 0, whose router splits it between door 0's injection and bank 4's
        # through traffic about equally: 29.5 / 28.0 B/clk). Port arbitration gives 7833 / 6839, per-flow max-min
        # 7400 / 7400 (the rest of bank 0's lag, ~760, is open: section 4 R1-4). N12: the only rule (CH_PORT and the
        # max-min branch removed); _noc.portfair is the one door / link rule of _cost_bands and _mode1d
        rr = _portfair_cached(flows, caps)
        mm = [0.0] * 8
        for i, r in enumerate(pl["readers"]):
            mm[r["bank"]] += rr.get(i, 0.0) * fk_ / 1e3  # GB/s
    for b in range(8):
        rs = [r for r in pl["readers"] if r["bank"] == b]
        if not rs:
            continue
        if mm is not None:
            tot = sum(r["blk"] * r["nb"] for r in rs)
            occ = sum(r["blk"] * r["nb"] * (ra / r["piece"] + 1.0 / c.REQ_B) for r in rs)
            ch_b[b] = min(ch, mm[b]) * (tot / c.REQ_B) / occ / eff16
            if len(rs) > _c2._noc.N_VC_RESP:
                # ISR: more readers than response VC numbers: each response holds the door for at least T_RESP_MIN
                # AICLK cycles (its bytes at the channel rate when longer): the bank runs at the slower of the two
                chc = ch_b[b] / f  # B / AICLK
                door = sum(r["blk"] * r["nb"] / r["piece"] * max(r["piece"] / chc, c.T_RESP_MIN) for r in rs)
                ch_b[b] = min(ch_b[b], tot / door * f)  # B / cycle x GHz = GB/s
            continue
        if pl["noc_w"] == 0:
            shared = any(len(link_banks.get(l, ())) > 1 for r in rs for l in die.path0(eps[b], die.phys[r["core"]]))
            ok = not shared
        else:
            ok = all(in_row(r) for r in rs)
        base = ch if ok else min(ch, (c.CH_BLIND_B if pl["noc_w"] == 0 else c.CH_BLIND_NOC1_B) * f)
        # channel occupancy summed over the bank's requests (REQ_A per request + bytes / REQ_B), against 16 KB requests
        tot = sum(r["blk"] * r["nb"] for r in rs)
        occ = sum(r["blk"] * r["nb"] * (ra / r["piece"] + 1.0 / c.REQ_B) for r in rs)
        eff = (tot / c.REQ_B) / occ / eff16
        ch_b[b] = base * eff
    if pl["noc_w"] == 0 and pl["readers"]:
        # ISR-6: a door whose responses cross a link held by other standing request queues streams slower there
        ext = credit_extra(w, pl, ch_b, f, c)
        for b, e in ext.items():
            ch_b[b] = bank_b[b] / (bank_b[b] / ch_b[b] + e / f)
    act_dram = 0.0 if pl["in_l1"] else sum(g["m_valid"] * pl["kb"] * pl["NB"] * pl["act_tb"] for g in pl["agroups"])
    return ch_b, [b + act_dram / 8 for b in bank_b]


CREDIT_NU = 32  # ISR-6: points of a door's stream at which its standing queues are evaluated (midpoint rule)


def standing_requests(w, pl, c=C):
    """ISR-6: the standing request queues of every door while its readers stream. A door accepts REQ_DOOR_ACC requests;
    the rest of its readers' requests in flight (DEPTH blocks of blk / piece requests each, Q in all) wait in the request
    network, in one REQ_VC_BUF FIFO per (link, VC, dateline), from the door backwards: its links in order of their
    distance from the door (a door's request routes form a tree), each split equally among the readers behind it that
    still have requests to place. Pass 2: a link pass 1 filled past NOC_LOW is in low-throughput mode while they stand
    (a VC refills only from empty), so each of its VC slots holds at most NOC_LOW / slots and the queues reach further
    back. The backlog B0 = Q - REQ_DOOR_ACC stands while the readers still have more than their in-flight requests to
    issue and then shrinks with the door's remaining requests (R of them): B(u) = min(B0, R (1 - u) - REQ_DOOR_ACC) at a
    fraction u of the door's stream; a link holds the part of B(u) beyond the flits placed nearer the door.
    -> ({link: [(bank, (vc, dateline), flits nearer the door, flits here)]}, {bank: (B0, R)})"""
    N_ = _c2._noc
    die = geometry(w)
    vcs = door_vcs(w, [(tuple(r["core"]), r["bank"]) for r in pl["readers"]], 0)
    trees = []
    for b in range(8):
        rs = [r for r in pl["readers"] if r["bank"] == b]
        if not rs:
            continue
        d = N_.EP_NOC0[b]
        q = [max(1.0, min(c.DEPTH, r["nb"], r["D"]) * r["blk"] / max(1, r["piece"])) for r in rs]
        R = 0.0
        for r in rs:
            R += r["blk"] * r["nb"] / r["piece"]
        lks = {}
        for i, r in enumerate(rs):
            rt = N_.route(0, tuple(die.phys[r["core"]]), d)
            dl = N_.req_dateline(0, rt)
            hops = [(rt[k], dl[k]) for k in range(len(rt)) if rt[k][0] == 0][::-1]
            for k, (l, dk) in enumerate(hops):
                key = (k, l[1][0], l[1][1], l[2][0], l[2][1], dk)
                if key not in lks:
                    lks[key] = []
                lks[key].append(i)
        trees.append((b, vcs[b], q, R, sorted(lks.items())))
    doors = {}
    for b, vc, q, R, order in trees:
        b0 = 0.0
        for v in q:
            b0 += v
        doors[b] = (b0 - N_.REQ_DOOR_ACC, R)

    def run(cap):
        cred = {}
        for b, vc, q, R, order in trees:
            back = doors[b][0]
            rem = list(q)
            prior = 0.0
            for (k, x1, y1, x2, y2, dk), us in order:
                if back <= 0:
                    break
                l = (x1, y1, x2, y2)
                room = min(cap(l), back)
                act = [i for i in us if rem[i] > 0]
                put = 0.0
                while room > 0 and act:
                    g = room / len(act)
                    nxt = []
                    for i in act:
                        x = min(g, rem[i])
                        rem[i] -= x
                        put += x
                        room -= x
                        if rem[i] > 0:
                            nxt.append(i)
                    if len(nxt) == len(act):
                        break
                    act = nxt
                back -= put
                if put > 0:
                    cred.setdefault(l, []).append((b, (vc, dk), prior, put))
                    prior += put
        return cred

    c1 = run(lambda l: float(N_.REQ_VC_BUF))
    cap2 = {}
    for l, ents in c1.items():
        tot, n = standing_at(ents, doors, 0.0)
        if tot > N_.NOC_LOW:
            cap2[l] = min(float(N_.REQ_VC_BUF), N_.NOC_LOW / n)
    return run(lambda l: cap2.get(l, float(N_.REQ_VC_BUF))), doors


def standing_at(ents, doors, u):
    """ISR-6: (request flits, VC slots) a link holds at stream fraction u (standing_requests)."""
    N_ = _c2._noc
    sl = {}
    for b, slot, prior, put in ents:
        b0, R = doors[b]
        back = min(b0, R * (1.0 - u) - N_.REQ_DOOR_ACC)
        v = min(put, max(0.0, back - prior))
        sl[slot] = min(float(N_.REQ_VC_BUF), sl.get(slot, 0.0) + v)
    tot = 0.0
    for _, v in sorted(sl.items()):
        tot += v
    return tot, len(sl)


def credit_extra(w, pl, ch_b, f, c=C):
    """ISR-6: extra AICLK cycles per bank from its responses' credit windows. A response crossing NoC0 link l can hold at
    most W = NOC_LOW - (standing request flits on l) credits there before l turns to low-throughput mode, so it streams
    at most W flits per credit loop (L_HOP + NOC_CREDIT); below the bank's own pace (flits(piece) per piece / channel
    B per cycle) its time grows to flits / rate, and the door, which sends one response at a time, waits for it. The
    standing flits are taken at CREDIT_NU points of the stream (standing_requests: the queues shrink as the door drains).
    [M] Galaxy a08u20 (job 257710): q27_gateup c3 bank 2 ends 61 vs 53 us, and runs at 53 with bank 7's two row-9 / 10
    readers or bank 6's row-9 readers not reading, or 4 / 2 blocks in flight (the cycle model with ttsim's router rules,
    fp_model/isr6/rqsim, reproduces these within -4..+4 us). -> {bank: cycles}"""
    N_ = _c2._noc
    die = geometry(w)
    sr = pl.get("_sreq")
    if sr is None:  # independent of the clock: computed once per plan (channel_rates runs in the clock fixed point)
        sr = pl["_sreq"] = standing_requests(w, pl, c)
    cred, doors = sr
    tl = N_.L_HOP + N_.NOC_CREDIT
    out = {}
    for b in range(8):
        e = 0.0
        chc = ch_b[b] / f  # B / AICLK
        for r in pl["readers"]:
            if r["bank"] != b:
                continue
            fl = N_.flits(r["piece"])
            ln = r["piece"] / chc
            pace = fl / ln
            ents = []
            for l in N_.route(0, N_.EP_NOC0[b], tuple(die.phys[r["core"]])):
                if l[0] != 0:
                    continue
                el = cred.get((l[1][0], l[1][1], l[2][0], l[2][1]))
                if el:
                    ents.append(el)
            if not ents:
                continue
            n = r["blk"] * r["nb"] / r["piece"]
            for j in range(CREDIT_NU):
                u = (j + 0.5) / CREDIT_NU
                rate = pace
                for el in ents:
                    tot, _ = standing_at(el, doors, u)
                    rate = min(rate, max(1.0, N_.NOC_LOW - tot) / tl)
                if rate < pace:
                    e += n / CREDIT_NU * (fl / rate - ln)
        if e > 0:
            out[b] = e
    return out


# ----------------------------------------------------------------------------------------------- engine model
def out_banks(w, pl):
    """BSM2: each output-writing member's DRAM pages as astream_out.cpp writes them -> {member: {bank: bytes}}.
    Page (mt0 + m) * Nt_out + col (col through AMM_OUT_PERM_WB's permutation for an in-place interleaved weight; SwiGLU
    pairs write output column c0 / 2 + n), interleaved over the 8 banks (page % 8); a 16-row view of a 32-row-tile
    output (ROWS_HALF) writes its half and zeros into the other half of page (u / 2) * Nt_out + col."""
    from . import _hw as H

    act = getattr(w, "act", None)
    pair = H.is_pair(act) if hasattr(H, "is_pair") else False
    th = pl["th"]
    half32 = bool(pl.get("half32", getattr(w, "half32", False))) and th == 16
    obytes = th * 64 * H.out_scale(act, getattr(w, "odt", "bf16")) * (2 if pair else 1)  # one output page's bytes
    if half32:
        obytes = 2 * th * 64 * H.out_scale(act, getattr(w, "odt", "bf16"))  # data half + zero half
    Nt_out = w.Nt // 2 if pair else w.Nt
    perm = getattr(w, "out_perm", 0) or 0
    out = {}
    for m, (g, bi) in pl["member_of"].items():
        if pl["ks"] > 1 and bi > 0:
            continue
        mv = min(pl["m_r"], pl["sh"]["Mt"] - bi * pl["m_r"]) if pl["ks"] == 1 else pl["m_r"]
        mt0 = bi * pl["m_r"] if pl["ks"] == 1 else 0
        c0, wd = g["strip"].c0, pl["member_w"][m]
        oc0, ow = (c0 >> 1, wd >> 1) if pair else (c0, wd)
        d = {}
        for r in range(mv):
            for n in range(ow):
                col = oc0 + n
                if col >= Nt_out:
                    continue
                if perm:
                    col = ((col % perm) << 3) + col // perm
                u = mt0 + r
                page = ((u >> 1) if half32 else u) * Nt_out + col
                d[page % 8] = d.get(page % 8, 0) + obytes
        out[m] = d
    return out


def write_links(w, pl, die=None):
    """BSM2: the DRAM output writes' resources on the writer NoC (noc_a: astream_out) -> {member: {resource: bytes}},
    a resource being every NoC link of the dimension-order route from the member to its page's bank door, and the door
    itself. Cached in the plan."""
    wl = pl.get("_wr_links")
    if wl is not None:
        return wl
    N_ = _c2._noc
    die = die or geometry(w)
    noc = pl["noc_a"]
    EP = N_.EP_NOC0 if noc == 0 else N_.EP_NOC1
    wl = {}
    for m, banks in out_banks(w, pl).items():
        src = tuple(die.phys[m])
        cnt = {}
        for b, nbytes in banks.items():
            d = tuple(EP[b])
            for l in N_.route(noc, src, d):
                if l[0] == noc:
                    cnt[l] = cnt.get(l, 0) + nbytes
            cnt[("door", noc, d)] = cnt.get(("door", noc, d), 0) + nbytes
        wl[m] = cnt
    pl["_wr_links"] = wl
    return wl


def out_l1_links(w, pl, die=None):
    """ISR-5: the writes of an L1-sharded output (pl["out_geo"] = (mh, kw, ncol, shard cores)) on NoC0, where they go
    out (l1s_astream.cpp AMM_OUT_NOCW: the weight kernel's NoC0; swap: the activation kernel's NoC0) -> {member:
    {link: bytes}}: every link (inject and eject included) of the NoC0 route from the member to the shard core of each
    output tile it writes. Output tile (row r, column oc) is in shard (r // mh) * ncol + oc // kw; a computed column n
    is output column n // 2 under SwiGLU, AMM_OCOL(n) for an in-place interleaved weight. Cached in the plan."""
    ol = pl.get("_ol_links")
    if ol is not None:
        return ol
    from . import _hw as H

    N_ = _c2._noc
    die = die or geometry(w)
    mh, kw, ncol, cores = pl["out_geo"]
    act = getattr(w, "act", None)
    pair = H.is_pair(act)
    out_tb = pl["th"] * 64 * H.out_scale(act, getattr(w, "odt", "bf16"))
    perm = getattr(w, "out_perm", 0)
    ks, m_r, Mt = pl["ks"], pl["m_r"], pl["sh"]["Mt"]
    ol = {}
    for m, (g_, bi) in pl["member_of"].items():
        if ks > 1 and bi > 0:
            continue
        mt0 = 0 if ks > 1 else bi * m_r
        mv = m_r if ks > 1 else min(m_r, Mt - bi * m_r)
        src = tuple(die.phys[m])
        cnt = {}
        for n in range(g_["strip"].c0, g_["strip"].c0 + pl["member_w"][m]):
            if n >= w.Nt:
                continue
            oc = n // 2 if pair else ((n % perm) * 8 + n // perm if perm else n)
            for r in range(mt0, mt0 + mv):
                d = tuple(die.phys[tuple(cores[(r // mh) * ncol + oc // kw])])
                for l in N_.route(0, src, d):
                    cnt[l] = cnt.get(l, 0) + out_tb
        ol[m] = cnt
    pl["_ol_links"] = ol
    return ol


def simulate(w, pl, f, c=C, fid=None):
    """One pass of the engine model at AICLK f (GHz). -> (end_us from the first request, busy cycles, detail)."""
    from . import _hw as H

    die = geometry(w)
    fk = f * 1e3
    us = lambda cyc: cyc / fk
    NB, kb, m_r, th = pl["NB"], pl["kb"], pl["m_r"], pl["th"]
    Ga, nchunk, Da, KCB = pl["Ga"], pl["nchunk"], pl["Da"], pl["KCB"]
    ks, spill, act_tb = pl["ks"], pl["spill"], pl["act_tb"]
    fid = fid or w.fidelity
    ch_b, bank_eff = channel_rates(w, pl, f, c)
    t_link = link_load(w, pl) / (c.EP_B_PER_CLK * fk)
    t_bank = max(be / (cb * 1e3) for be, cb in zip(bank_eff, ch_b))
    stretch = max(1.0, t_link / t_bank) if t_bank > 0 else 1.0  # a hot link slows its readers
    cyc_pair = {}

    def pair_cyc(wd):
        if wd not in cyc_pair:
            if spill:
                sbw = max(d for d in H.divisors(wd) if d <= 8)
                sbh = max(d for d in H.divisors(m_r) if d * sbw <= 8 and d <= sbw)
            else:
                sbh, sbw = m_r, wd
            cyc_pair[wd] = H.mm_pair_cycles(th, sbh, sbw, fid, w.tb, kdepth=kb)
        return cyc_pair[wd]

    all_members = list(pl["member_of"])
    member_grp = {}
    groups = [dict(g) for g in pl["agroups"]]
    lat = c.L_L1_US if pl["in_l1"] else c.L_PAGE_DRAM_US
    for gi, g in enumerate(groups):
        for m in g["members"]:
            member_grp[m] = gi
    busy = 0.0
    rstate = []
    caps = {i: r["piece"] / r["iss"] * fk for i, r in enumerate(pl["readers"])}  # ISR: the issue loop's cycles
    phases = port_phases(w, pl, ch_b, bank_eff, stretch, c, caps, f) if c.BANK_PORT_RR else {}
    nrd_bank = {}
    pcs_bank = {}  # ISR: the request each reader of a bank has queued at its door (one piece, at most one block)
    for r in pl["readers"]:
        nrd_bank[r["bank"]] = nrd_bank.get(r["bank"], 0) + 1
        pcs_bank[r["bank"]] = pcs_bank.get(r["bank"], 0.0) + min(r["piece"], r["blk"])
    ub = pl.get("_ub", {})

    def l_first(r, start=False):
        """N2: a weight block's first response, from mechanisms (replaces L_DRAM_US 1.3, DRM-13's saturated-stream
        figure): the lone read of its first piece (_noc.lat_read: issue, request / response hops between the reader and
        its bank's door on noc_w, DRAM service, the piece's flits) plus the wait at the door behind the other readers of
        that bank (one response streams at a time per door, readers in turn, W9 / N1 P3): the k - 1 other readers'
        pieces (ISR: their own piece sizes) at the channel rate, times the bank's busy fraction (from the previous clock iteration's end; 1 on the first)"""
        N_ = _c2._noc
        ep = (N_.EP_NOC0 if pl["noc_w"] == 0 else N_.EP_NOC1)[r["bank"]]
        pc = min(r["piece"], r["blk"])
        lat = N_.lat_read(pl["noc_w"], tuple(die.phys[r["core"]]), ep, pc, dram=True, c_iss=N_.C_ISS["wstream"])
        chb = ch_b[r["bank"]] * 1e3 / fk  # B / AICLK
        u = 1.0 if start else ub.get(r["bank"], 1.0)  # GLX WLAT_START: the launch burst saturates the door
        # ISR: each other reader's queued request is its own piece (a strip row when row-strided), not a 16 KB packet
        ra = c.REQ_A_RD if pl["noc_w"] == 0 else c.REQ_A_CYC
        wait = u * ((nrd_bank[r["bank"]] - 1) * ra + (pcs_bank[r["bank"]] - pc) / chb)
        return us(lat + wait)

    for i, r in enumerate(pl["readers"]):
        rate = ch_b[r["bank"]] * 1e3 * (r["blk"] * r["nb"]) / max(bank_eff[r["bank"]], 1) / stretch  # bytes / us
        rate = min(rate, r["piece"] / r["iss"] * fk)
        cap = r["piece"] / r["iss"] * fk
        ph = tuple((t, min(v, cap)) for t, v in phases[i]) if i in phases else None
        rstate.append(dict(r=r, rate=rate, ph=ph, issue=[None] * NB, done=[None] * NB, fwd_end=0.0,
                           L1st=l_first(r) if c.WLAT_NOC else c.L_DRAM_US,
                           L1st0=l_first(r, True) if (c.WLAT_NOC and c.WLAT_START) else None,
                           H0=us(sum(pl.get("_hol0", {}).get(i, {}).values())) if c.REQ_HOL else 0.0))
    # Identical readers (same rate, block, ring, chunking, width, and their cores and partners in the same activation
    # groups) give identical timelines to their cores: one representative per class is simulated (exact; the only
    # coupling between members is per group, through the activation ring and chunks, symmetric in identical members)
    classes, rep_of, mult = {}, {}, {}
    for st in rstate:
        r = st["r"]
        key = (st["rate"], st["ph"], st["H0"], r["blk"], r["D"], r["Gw"], r["w"], r["band"], r["piece"], member_grp[r["core"]],
               tuple(member_grp[p] for p in r["partners"]))
        rep = classes.setdefault(key, st)
        rep_of[r["core"]] = rep["r"]["core"]
        for i, p in enumerate(r["partners"]):
            rep_of[p] = rep["r"]["partners"][i]
    for m in all_members:
        mult[rep_of[m]] = mult.get(rep_of[m], 0) + 1
    rstate = list(classes.values())
    members = [m for m in all_members if rep_of[m] == m]
    w_av = {m: [None] * NB for m in members}
    pop = {m: [None] * NB for m in members}
    comp_end = {m: 0.0 for m in members}
    reader_of = {}
    for st in rstate:
        reader_of[st["r"]["core"]] = st
        for p in st["r"]["partners"]:
            reader_of[p] = st
    for gi, g in enumerate(groups):
        g["sim_members"] = [m for m in g["members"] if rep_of[m] == m]
        g["snd_rd_end"] = {s: 0.0 for s in g["senders"]}
        g["snd_mc_end"] = {s: 0.0 for s in g["senders"]}
        g["chunk_arr"] = [None] * nchunk
        g["H"] = {s: [mc_hops(die, s, r["noc0"], pl["noc_a"], pl["corner"]) for r in g["rects"]] for s in g["senders"]}
    # multicast resources: every rectangle is one; rectangles whose reserved paths (route to the start corner + fan-out)
    # share a link are one resource (MEAS_dm s9A: such multicasts take turns, NOC-25 for one rectangle)
    res = pl.get("_mc_res")
    if res is None:
        res = pl["_mc_res"] = mc_resources(die, pl, groups, c)
    mset = mc_sets(res)
    res_free = {}
    mc_runs = {}  # N7: group -> [(start, end)] of its linked multicast runs (MC_XCRED)
    xcg = {}
    for k_ in res.get("_xc", {}) if c.MC_XCRED else ():
        xcg.setdefault(k_[0], set()).update(kk[0] for kk in res["_xc"] if kk[0] != k_[0] and res.get(kk) == res.get(k_))
    pg_win = {}  # N7: activation sender -> [(first landing, last landing, pages)] (MC_XPAGE)
    xcross = pl.get("_xcross") if c.MC_XPAGE else {}
    if c.MC_XPAGE and xcross is None:
        xcross = pl["_xcross"] = page_crossings(die, pl, groups)
    cpage1 = c.C_PAGE_L1 if pl["in_l1"] else c.C_PAGE_DRAM
    n_conc = sum(g["S"] for g in groups)
    c8 = c.C_PAGE_L1_8 if pl["in_l1"] else c.C_PAGE_DRAM_8
    cpage = cpage1 + (c8 - cpage1) * (min(n_conc, 8) - 1) / 7  # [M] per-page issue vs concurrent readers (MEAS_dm s4)
    mc_bytes = [0.0]

    ring_c = Da // Ga if Da < NB else None
    kt8, kr = getattr(w, "kt8", 0), getattr(w, "kr", 0)
    cpg = c.C_PG_ISSUE_L1 if pl["in_l1"] else c.C_PG_ISSUE_DRAM
    pg_terms = {}

    def page_terms(s):
        """N3 (PAGE_NOC): the activation sender s's page reads from mechanisms -> (landing interval per page in cycles,
        first page's response in us). The issue (astream_out's compiled loop, C_PG_ISSUE + C_ROW_ISSUE) is priced apart.
        - landing: pages land FIFO in the sender (noc_a), each its flits through the sender's ejection port (64 B/clk,
          shared with its own weight landing when noc_w == noc_a), and no faster than their banks serve them. Pages
          interleave over the 8 banks, which serve in parallel: per page, the slowest bank's time per page / 8.
          A bank's time per page: noc_a == noc_w: the page and its door's weight responses take turns (W9: inputs
          alternate row / column, readers behind one input in turn), so a page waits one turn of each other reader
          (its piece) on its input and as many turns on the other input; noc_a != noc_w: the two doors share the
          channel (_noc.DOOR_KRESP), the page streams at half the channel while the weight door streams. Weighted by
          the bank's busy fraction (previous clock iteration, as l_first).
        - first page: _noc.lat_read (sender -> door / L1 bank, service, flits) + its bank's wait beyond its own bytes.
        L1 input: pages from the L1 banks of every core (no channel; the mean lone read over the die's cores)."""
        if s in pg_terms:
            return pg_terms[s]
        N_ = _c2._noc
        noc = pl["noc_a"]
        src = tuple(die.phys[s])
        pgb = act_tb
        flit = N_.flits(pgb)
        own = 0.0  # the sender's own weight landing on the same NoC (B / AICLK)
        if noc == pl["noc_w"]:
            st = reader_of.get(s) if reader_of else None
            if st is not None:
                own = min(st["rate"] / fk, c.EP_B_PER_CLK * 0.9)
        ej = flit * c.EP_B_PER_CLK / (c.EP_B_PER_CLK - own)
        if pl["in_l1"]:
            cores = [tuple(v) for v in die.phys.values()]
            lat = sum(N_.lat_read(noc, src, d, pgb, dram=False, c_iss=cpg) for d in cores) / len(cores)
            pg_terms[s] = (ej, us(lat), 0.0)
            return pg_terms[s]
        doors = N_.EP_NOC0 if noc == 0 else N_.EP_NOC1
        wdoors = N_.EP_NOC0 if pl["noc_w"] == 0 else N_.EP_NOC1
        tb, lats = [], []
        for b in range(8):
            chb = ch_b[b] * 1e3 / fk  # B / AICLK
            u = ub.get(b, 1.0)
            pcs = [min(r["piece"], r["blk"]) for r in pl["readers"] if r["bank"] == b]
            if noc == pl["noc_w"]:
                # same door: the door streams one response at a time, its readers in turn (all of them, whatever router
                # input they arrive on: N3 P7, 150 cycles / page = 3.45 x 16 KB per page per bank with 4 readers; W9's
                # input alternation would give 49), so a page waits one response of every other reader
                wait = u * sum(pcs) / chb
                first = wait
            else:
                # other door: the two doors share the channel finely (P7: the page slope stays at the issue rate under
                # the 378 B/clk load), but a new request first waits out the other door's response in service
                # (P7: +233 cycles on the first page; half a 16 KB piece = 174, the rest open)
                wait = u * pgb / chb if pcs else 0.0
                first = u * max(pcs) / 2 / chb if pcs else 0.0
            tb.append(pgb / chb + wait)
            lats.append(N_.lat_read(noc, src, doors[b], pgb, dram=True, c_iss=cpg) + first)
        xmax = 0.0
        if c.PAGE_MAXRES and noc != pl["noc_w"]:
            # R1: a chunk's read barrier waits for its LAST pages, one per bank (the issue walks the banks in turn, cpg
            # apart), each waiting out the weight response its bank streams (other door, one response per channel at a
            # time): a uniform residual on [0, T_b] (T_b = u_b x piece / channel rate). The mean (T_b / 2) is in `first`;
            # the barrier sees E[max_k (R_k - k cpg)] over the last 8 issues. [M] R1 job a (p03t08), k16k M=32 P1c1k1:
            # A_ISSUE end -> A_RDBAR end 1194 cycles vs lone read 520 + mean residual 174
            Tb = []
            for b in range(8):
                # the request a reader has in service: a 16 KB piece, or one block when its ring has D <= DEPTH
                # slots (wstream piece_end stops a request at the free part of the ring)
                pcs = [(r["piece"] if (r["D"] >= r["nb"] or r["D"] > c.DEPTH) else min(r["piece"], r["blk"]))
                       for r in pl["readers"] if r["bank"] == b]
                if pcs:
                    Tb.append(ub.get(b, 1.0) * ((c.REQ_A_RD if pl["noc_w"] == 0 else c.REQ_A_CYC)
                                                + max(pcs) / (ch_b[b] * 1e3 / fk)))
            if Tb:
                Tb.sort()
                step = cpg
                # E[max] = integral of (1 - F) over [lo, hi] with F(x) = prod_k clip((x + k step) / T_k, 0, 1); the
                # longest residuals placed last (the k-th last issue: offset k step)
                hi = max(Tb)
                lo = 0.0
                n_ = 200
                acc = 0.0
                for i in range(n_):
                    x = lo + (hi - lo) * (i + 0.5) / n_
                    F = 1.0
                    for k, T in enumerate(reversed(Tb)):
                        F *= min(1.0, max(0.0, (x + k * step) / T)) if T > 0 else 1.0
                    acc += (1.0 - F)
                emax = acc * (hi - lo) / n_
                xmax = max(0.0, emax - sum(Tb) / len(Tb) / 2)
        pg_terms[s] = (max(ej, max(tb) / 8), us(sum(lats) / 8), us(xmax))
        return pg_terms[s]

    def mc_send(gi, ci, s, t):
        """The multicast of chunk ci by sender s from time t: per rectangle a linked data run + the valid word, rectangles
        whose reserved paths share links taking turns. -> (end: the data has left / is delivered, end of the RISC's
        multicast issue)"""
        g = groups[gi]
        n = min(Ga, NB - ci * Ga)
        nbytes = n * m_r * kb * act_tb
        if c.MC_STARVE:  # [M] s10.5: an earlier conflicting group keeps the path for its stream (up to its ring)
            ahead = ring_c if ring_c is not None else nchunk
            for ri in range(len(g["rects"])):
                for hg in mset.get(("_hp", gi, ri), ()):
                    t = max(t, act_chunk(hg, min(ci + ahead, nchunk - 1)))
        k_same = c.MC_SAME_RECT_K if g["S"] > 1 else 1.0  # [M] s10.2
        riss = None
        for ri, rect in enumerate(g["rects"]):
            if len(rect["cores"]) == 1 and s in rect["cores"]:
                # N5 (F3): a rectangle that holds only its sender has no one to send to; the op leaves it out
                # (_bands.mc_rect_args, ndst = 0), so it costs nothing
                continue
            Hh = g["H"][s][ri]
            D = len(rect["cores"])
            npk = max(1, -(-nbytes // c.PKT))
            rk, kf = mset[(gi, ri)]
            t0_ = max(t, res_free.get(rk, 0.0))
            slow = 1.0
            if c.RECV_LAND:  # N2: receiver-side landing (probe P5 / P5b), replaces MC_RECV_SLOW
                wl = land_bclk(gi, t0_)
                # the multicast and the landing share the receiver's RECV_LAND B/clk; each keeps at least half of it
                slow = c.EP_B_PER_CLK / min(c.EP_B_PER_CLK, max(c.RECV_LAND - wl, c.RECV_LAND / 2))
            cy = (slow * nbytes / 64.0 + c.MC_FIX + c.MC_HOP * Hh + (npk - 1) * (c.MC_LINK_FIX + c.MC_LINK_DEST * D)
                  + 1 + c.MC_LINK_FIX + c.MC_LINK_DEST * D)  # linked data run (first packet reserves), valid word
            if riss is None:
                riss = t0_
            if c.RECV_LAND:
                pass
            elif ring_c is not None:
                # [M] W10 s18.4: astream_out's ring multicast in situ (A_MC start -> loop-top flush end = data left, 8
                # plans, 32-64 KB chunks, 55-110 cores) is NOC-21's linked cost without s4's x 1.2: 1035-1811 measured vs
                # -8..+14 % (D = 110 within 8 %; D = 55 under ~10 B/clk of weight landing per core 7-14 % slower, and
                # k16k M=128 after its weights are in 7 % faster). MC_RECV_SLOW stays on the resident (decode) path
                cy /= c.MC_RECV_SLOW
            xs = 0.0
            if c.MC_XPAGE and xcross.get((gi, ri)):
                # N7 (exabox 233655 zones): activation page responses (any group's sender, on noc_a) whose routes use a
                # link of this multicast's reserved tree share that link flit by flit: every crossing page that lands
                # during the data phase costs its flits there (the 2D in0 landing term, MC_RESP_PG = 33, for pages of
                # other routes). Fixed point over the lengthened phase.
                d0 = us(cy * kf * k_same)
                ts = t0_ + us(c.MC_FIX + c.MC_HOP * Hh)
                fpg = _c2._noc.flits(act_tb)
                d = d0
                for _ in range(3):
                    npg = 0.0
                    for s2, x2 in xcross[(gi, ri)].items():
                        for a_, b_, n_ in pg_win.get(s2, ()):
                            if b_ > ts and a_ < ts + d:
                                npg += x2 * n_ * (min(b_, ts + d) - max(a_, ts)) / max(b_ - a_, 1e-9)
                    d = d0 + us(npg * fpg)
                xs = d - d0
            slow_f = 1.0 if c.RECV_LAND else c.MC_RECV_SLOW
            if c.RES_LINKED and not c.RECV_LAND and ring_c is None:
                # R1: a resident activation's multicast is astream_out's same linked run as the ring's (W10 s18.4: in
                # situ at NOC-21's linked cost, without s4's x 1.2), weights landing or not. [M] R1 job a (p03t08)
                # mtp_fc M=128 P2 zones: data-left cadence 1.45 k (chunk 1, weight readers still streaming: W_READ end
                # median 10.15 k) and 1.51-1.58 k (chunks 2-4, weights done) per 64 KB, linked cost 1.60 k, x 1.2 1.92 k
                slow_f = 1.0
            t = t0_ + us(slow_f * cy * kf * k_same) + xs
            mc_runs.setdefault(gi, []).append((t0_, t))
            mc_bytes[0] += nbytes
            res_free[rk] = t
            if c.MC_RISS_PKT and npk > 1:
                # N7 (exabox 233655, A_MC zones: 1099-1140 measured, 1045-1141 this form): noc_async_write_multicast
                # splits the run into 16 KB packets and hands packet k + 1 to the command buffer only once packet k
                # has left: the RISC is held for the first packet's path reservation and the data of all but the
                # last packet (with their per-packet gaps); crossing pages stretch that part too
                data_ = (npk - 1) * c.PKT / 64.0
                riss += us(c.MC_FIX + c.MC_HOP * Hh + data_ + max(0, npk - 2) * c.MC_LINK_FIX) + xs * data_ / (nbytes / 64.0)
            else:
                riss += us(nbytes / 64.0 + c.MC_FIX)
        return t, (t if riss is None else riss)

    def land_bclk(gi, t):
        """N2: bytes per AICLK landing at time t, over the other NoC, in the busiest receiver of group gi's multicast:
        each member's own weight stream (its reader class's rate) while that stream still runs. A linked multicast tree
        moves at its slowest receiver's pace."""
        best = 0.0
        seen = set()
        for m in groups[gi]["sim_members"]:
            st = reader_of.get(m)
            if st is None or id(st) in seen:
                continue
            seen.add(id(st))
            dn, iss = st["done"], st["issue"]
            if dn[NB - 1] is not None and t >= dn[NB - 1]:
                continue
            r = st["rate"]  # not simulated that far yet: its channel share
            for b in range(NB):  # the block landing at t: its bytes over its landing interval
                if dn[b] is None:
                    break
                if t < dn[b]:
                    t0b = max(dn[b - 1] if b > 0 else 0.0, iss[b] + st["L1st"] if iss[b] is not None else 0.0)
                    r = st["r"]["blk"] / max(1e-9, dn[b] - t0b) if t >= t0b else 0.0
                    break
            best = max(best, min(r, st["rate"]) / fk)  # a reader's door delivers at most its channel share
        return best

    def popt(core, j):
        """When `core`'s compute released chunk j's ring slot (popped its last block); 0 before the ring wraps; None if
        that compute is not simulated yet (look-ahead)."""
        if j < 0:
            return 0.0
        return pop[rep_of[core]][j * Ga + min(Ga, NB - j * Ga) - 1]

    def ring_issue(g, st, j, t):
        """[M] W10 s18.1: one own chunk's page reads, issued by the sender's RISC from t (C_PG_ISSUE per request +
        C_ROW_ISSUE per row and block); pages land FIFO at the reader's page rate after the first response."""
        nj = min(Ga, NB - j * Ga)
        rows = nj * g["m_valid"]
        req = rows * (-(-kb // kr) if (kt8 and not pl["in_l1"]) else kb)
        t1 = t + us(req * cpg + rows * c.C_ROW_ISSUE)
        if c.PAGE_NOC and not pl["in_l1"]:  # N3: landing / first page from mechanisms (page_terms)
            cl, lat_, xm = page_terms(st["snd"])
            ls = max(t + lat_, st["land"])
            st["land"] = max(ls + us(rows * kb * cl), t1 + lat_ + xm)  # R1: the last pages' residual wait (xm)
            pg_win.setdefault(st["snd"], []).append((ls, st["land"], rows * kb))
        else:
            ls = max(t + lat, st["land"])
            st["land"] = max(ls + us(rows * kb * cpage), t1 + lat)
            pg_win.setdefault(st["snd"], []).append((ls, st["land"], rows * kb))
        st["iss"][j] = st["land"]
        st["nxt"] = j + g["S"]
        st.setdefault("log", []).append((j, t, t1, st["land"]))
        return t1

    def read_ahead(g, s, st, t, ci, after_mc):
        """astream_out's read-ahead at time t of iteration ci: issue own chunks while < ACT_AHEAD are in flight and the ring
        slots of chunks ci..next are reservable on this core (its compute popped what they held). After its own
        multicast the slot of ci is reserved by the core itself, so the check starts at ci + 1."""
        while st["nxt"] < nchunk and sum(1 for j in st["iss"] if j > ci or (j == ci and not after_mc)) < c.ACT_AHEAD:
            j = st["nxt"]
            t += us(c.C_RA_STEP)  # the reservable check (also when it fails)
            ok = True
            for jj in range(ci + 1 if after_mc else ci, j + 1):
                pt = popt(s, jj - ring_c)
                if pt is None or pt > t:
                    ok = False
                    break
            if not ok:
                break
            t = ring_issue(g, st, j, t)
        return t

    def ring_iter(gi, ci):
        """[M] W10 (MEAS_dm s18): iteration ci of astream_out's ring loop for every sender of group gi (all senders walk
        all chunks), the members' credits of chunk ci and the owner's multicast."""
        g = groups[gi]
        S = g["S"]
        R = g.get("_ring")
        if R is None:
            R = g["_ring"] = dict(x={s: dict(t=0.0, left=0.0, nxt=i, iss={}, land=0.0, snd=s) for i, s in enumerate(g["senders"])},
                                  left=None)
            snd = set(g["senders"])  # one per class of the plain members (their pops are the class representative's)
            R["plain"] = sorted({rep_of[m] for m in g["members"] if m not in snd})
        owner = g["senders"][ci % S]
        cred = []
        for s, st in R["x"].items():  # loop top: flush, read-ahead, reserve
            t = max(st["t"] + us(c.C_RING_TOP), st["left"])
            t = read_ahead(g, s, st, t, ci, False)
            fr = popt(s, ci - ring_c)
            t = max(t, fr or 0.0)
            st["t"] = t
            if s != owner:
                cred.append(t)  # a sender that does not own ci credits it like any member
        # plain members credit chunk ci after its slot is free and chunk ci - 1's valid word arrived
        lf = R["left"]
        v0 = lf + us(c.C_VALID_FIRST) if lf is not None else 0.0
        v1 = lf + us(c.C_VALID_LAST) if lf is not None else 0.0
        c_first = [max(v0 + us(c.C_MEMB_CRED), popt(m, ci - ring_c) or 0.0) for m in R["plain"]] + cred
        c_last = [max(v1 + us(c.C_MEMB_CRED), popt(m, ci - ring_c) or 0.0) for m in R["plain"]] + cred
        nrecv = len(g["members"]) - 1
        done = 0.0
        if nrecv > 0:  # [M] s18.2: nrecv atomics into one semaphore, one per C_CRED_RECV after the first lands
            done = max(min(c_first) + us(c.C_CRED_RET + c.C_CRED_RECV * nrecv), max(c_last) + us(c.C_CRED_RET1))
        if xcg.get(gi) and nrecv > 0:
            # N7 (MC_XCRED): credits issued while a crossing group's linked run holds the row wait for its end, then
            # take a lone credit's return (C_CRED_RET1)
            a0, a1 = min(c_first), max(c_last)
            for gj in xcg[gi]:
                for ra, rb in mc_runs.get(gj, ())[-3:]:
                    if ra < a1 + us(c.C_CRED_RET1) and rb > a0:
                        done = max(done, rb + us(c.C_CRED_RET1))
        st = R["x"][owner]
        t = st["t"]
        if ci not in st["iss"]:  # its slot was not free at any read-ahead: read in its own iteration
            t = ring_issue(g, st, ci, t)
        land_ci = st["iss"].pop(ci)
        if c.CRED_LAND and nrecv > 0 and c.PAGE_NOC and not pl["in_l1"]:  # (L1 input keeps C_PAGE_L1's fitted landing)
            # R1: the members' credit atomics for chunk ci reach the owner while chunk ci's page responses land there;
            # the owner's NIU serves one atomic per C_CRED_RECV and holds its inbound landing meanwhile, so the pages
            # landing inside the credit window finish later by the overlap (at most the window). [M] R1 jobs a / b
            # (p03t08), k16k M=32 P1c1k1 (nrecv 31, window 320): last page lands 674 (DRAM) / ~350 (L1 input) cycles
            # past the lone read; the DRAM residual term (PAGE_MAXRES) gives 264 of the 674, this window 320
            w0 = min(c_first) + us(c.C_CRED_RET)
            w1 = w0 + us(c.C_CRED_RECV * nrecv)
            lw = [a_ for a_, b_, n_ in pg_win.get(owner, ()) if abs(b_ - land_ci) < 1e-9]
            ls_ = lw[-1] if lw else land_ci
            ov = max(0.0, min(w1, land_ci) - max(w0, ls_))
            land_ci += min(ov, w1 - w0)
        # read barrier: the part of C_RING_PRE before it (reserve, reaching the barrier) overlaps the landing; the part
        # after it (C_RING_POST: credit check, flush, valid set) runs once the pages are in (R1)
        t = max(t + us(c.C_RING_PRE - c.C_RING_POST), land_ci) + us(c.C_RING_POST)
        trisc = t
        t = max(t, done + us(c.C_CRED_SEEN))
        te, riss = mc_send(gi, ci, owner, t)
        R.setdefault("trace", []).append((ci, trisc, done, t, riss, te, popt(owner, ci - ring_c)))
        st["left"] = R["left"] = te
        g["chunk_arr"][ci] = te + c.L_NOC_US
        t = riss
        if c.RING_RA2:
            t = read_ahead(g, owner, st, t, ci, True)
        st["t"] = t
        for s, st2 in R["x"].items():
            if s != owner:
                st2["t"] = max(st2["t"], g["chunk_arr"][ci])

    def res_iter(gi, ci):
        """R1: iteration ci of astream_out's loop with a resident activation (Da >= NB: no slots, no credits), as the
        kernel runs it, per sender RISC: loop top (C_RING_TOP), read-ahead of own chunks while fewer than ACT_AHEAD
        (astream_out ACT_RA) are issued and not yet waited for (each issue: ring_issue, the compiled page loop); then on
        the owner: its read barrier (C_RING_PRE: barrier, flush, valid set), the flush of its previous multicast (the
        valid word may change only once that data has left), the multicast; every other sender waits for the chunk's
        valid word. [M] exabox-TTOP p03t08 (R1 job a): mtp_fc M=128 P2 first A_MC at 6.3-6.4 k cycles after four
        1.27 k chunk issues (the old form multicast chunk 0 after its own issue, ~1.9 k); ff1_70b_tp8 M=1 th16 S=2 first
        A_MC at 8.3 / 9.7 k (4 x 1.81 k issues)."""
        g = groups[gi]
        S = g["S"]
        R = g.get("_res")
        if R is None:
            R = g["_res"] = dict(x={s: dict(t=0.0, nxt=i, iss={}, land=0.0, snd=s, mc_end=0.0)
                                     for i, s in enumerate(g["senders"])})
        owner = g["senders"][ci % S]
        for s, st in R["x"].items():
            t = st["t"] + us(c.C_RING_TOP)
            while st["nxt"] < nchunk and len(st["iss"]) < c.ACT_AHEAD:
                t = ring_issue(g, st, st["nxt"], t)
            st["t"] = t
        st = R["x"][owner]
        t = st["t"]
        if ci not in st["iss"]:
            t = ring_issue(g, st, ci, t)
        # read barrier (C_RES_PRE: its part after the barrier, C_RES_POST, runs once the pages are in); the previous
        # multicast's data has left (the flush before the valid word)
        t = max(t + us(c.C_RES_PRE - c.C_RES_POST), st["iss"].pop(ci), st["mc_end"]) + us(c.C_RES_POST)
        te, riss = mc_send(gi, ci, owner, t)
        R.setdefault("trace", []).append((ci, t, te, riss))
        st["mc_end"] = te
        g["chunk_arr"][ci] = te + c.L_NOC_US
        g["snd_mc_end"][owner] = te
        st["t"] = riss
        for s, st2 in R["x"].items():
            if s != owner:
                st2["t"] = max(st2["t"], g["chunk_arr"][ci])

    def act_chunk(gi, ci):
        g = groups[gi]
        if g["chunk_arr"][ci] is not None:
            return g["chunk_arr"][ci]
        if ci > 0:
            act_chunk(gi, ci - 1)
        if ring_c is not None:
            ring_iter(gi, ci)
            return g["chunk_arr"][ci]
        if c.RES_RISC:
            res_iter(gi, ci)
            return g["chunk_arr"][ci]
        # (RES_RISC False: the pre-R1 form) resident activation (Da >= NB): no slots, no credits; the sender reads
        # ahead at the page rate
        S = g["S"]
        s = g["senders"][ci % S]
        n = min(Ga, NB - ci * Ga)
        npages = n * g["m_valid"] * kb
        start = g["snd_rd_end"][s]
        prev = ci - S * c.ACT_AHEAD
        if prev >= 0:
            start = max(start, g["chunk_arr"][prev])
        if c.PAGE_NOC and not pl["in_l1"]:  # N3: the RISC issues (compiled loop), pages land FIFO (page_terms)
            rows = n * g["m_valid"]
            req = rows * (-(-kb // kr) if (kt8 and not pl["in_l1"]) else kb)
            iss_end = start + us(req * cpg + rows * c.C_ROW_ISSUE)
            cl, lat_, _xm = page_terms(s)
            land = g.setdefault("snd_land", {}).get(s, 0.0)
            land0 = max(start + lat_, land)
            land = max(land0 + us(npages * cl), iss_end + lat_)
            pg_win.setdefault(s, []).append((land0, land, npages))
            g["snd_land"][s] = land
            g["snd_rd_end"][s] = iss_end
            t = max(land, g["snd_mc_end"][s])
        else:
            rd_end = start + us(npages * cpage)
            pg_win.setdefault(s, []).append((start + lat, rd_end + lat, npages))
            g["snd_rd_end"][s] = rd_end
            t = max(rd_end + lat, g["snd_mc_end"][s])
        t, riss = mc_send(gi, ci, s, t)
        if c.SND_RISC_SERIAL:  # s10.2 probe order (not the op's): page issue after the multicast issue
            g["snd_rd_end"][s] = max(g["snd_rd_end"][s], riss)
        g["snd_mc_end"][s] = t
        g["chunk_arr"][ci] = t + c.L_NOC_US
        return g["chunk_arr"][ci]

    def weight_block(st, b):
        if st["done"][b] is not None:
            return st["done"][b]
        r = st["r"]
        if b > 0:
            weight_block(st, b - 1)
        slots = NB if r["D"] >= NB else r["D"]
        inflight = min(slots, c.DEPTH)
        t = st["issue"][b - 1] if b > 0 else 0.0
        if b - inflight >= 0:
            t = max(t, st["done"][b - inflight])
        if slots < NB and b - slots >= 0:  # ring slot released by the own compute
            p = pop[r["core"]][b - slots]
            t = max(t, p if p is not None else 0.0)
            if r["partners"]:  # writes flushed (sent, not acknowledged) before reissuing into the ring
                t = max(t, st.get("fwd_flush", st["fwd_end"]) if c.FWD_FLUSH_ONLY else st["fwd_end"])
        if r["partners"] and not c.FWD_SERIAL and st.get("fwd_start", 0.0) <= t < st["fwd_end"]:
            t = st["fwd_end"]  # (old rule) the reader's RISC issues no reads while it forwards; FWD_SERIAL replaces it
        st["issue"][b] = t
        prev_done = st["done"][b - 1] if b > 0 else 0.0
        l1st = st["L1st"] + (st["H0"] if b < inflight else 0.0)  # N9 REQ_HOL: the first fill waits the start backlog
        if b < inflight and st.get("L1st0") is not None:  # GLX WLAT_START: the first fill's door wait at u = 1
            l1st = st["L1st0"] + st["H0"]
        if st["ph"]:  # [M] BANK_PORT_RR: this reader's share of its bank over time
            d = max(t + l1st, phase_finish(st["ph"], prev_done, r["blk"]))
        else:
            d = max(t + l1st, prev_done + r["blk"] / st["rate"])
        if r["partners"] and c.FWD_SERIAL:  # [M] s9B / s10.10: no read data arrives while the reader forwards
            j = b // r["Gw"]
            if j > 0:
                forward(st, j * r["Gw"] - 1)  # the previous chunk's forward (computed first)
                fe = st["fwd_end_c"][j - 1]
                if c.FWD_RD_NOC:
                    # N2: the chunk's reads were issued before the forward (depth <= 8 in flight) and land after it:
                    # the first after one lone-read latency of a block (_noc.lat_read from the reader to its door, DRAM
                    # service), the rest at the reader's channel share, block after block (pipelined, not serial)
                    lat1 = _c2._noc.lat_read(0, (0, 0), (r.get("hops", 10), 0), r["blk"], dram=True)
                    d = max(d, fe + us(lat1) + (b - j * r["Gw"]) * r["blk"] / st["rate"])
                else:
                    d = max(d, fe + us(c.C_RD1_16K * (b - j * r["Gw"] + 1) * r["blk"] / c.PKT))
        st["done"][b] = d
        return st["done"][b]

    def forward(st, b):
        r = st["r"]
        Gw = r["Gw"]
        k0 = (b // Gw) * Gw
        k1 = min(NB, k0 + Gw)
        if w_av[r["core"]][k0] is not None:
            return
        done = weight_block(st, k1 - 1)
        t = max(done, st["fwd_end"])
        slots = NB if r["D"] >= NB else r["D"]
        if slots < NB and k1 - 1 - slots >= 0:  # the partners released the slots
            t = max(t, max(pop[p][k1 - 1 - slots] or 0.0 for p in r["partners"]) + c.L_NOC_US)
        nbytes = (k1 - k0) * r["blk"]
        st["fwd_start"] = t
        t_link = st["fwd_start"] + us(fwd_link_cyc(st) * nbytes / (r["Gw"] * r["blk"])) if c.FWD_LINK_SHARE else 0.0
        if c.FWD_OVERLAP:
            t_link = max(t_link, st["fwd_start"] + us(fwd_overlap_cyc(st, k0 // Gw, st["fwd_start"], nbytes)))
        for p in r["partners"]:
            t += us(c.FWD_CYC_16K * nbytes / c.PKT + 1 + c.UC_FIX)  # [M] s9B, plus the valid word
            for bb in range(k0, k1):
                # BSM: the partner has the chunk when its forward has crossed the shared column links (stamped
                # router M=128 P2: valid 1.1-5.4 us after the forward's issue where 3 forwards share a column, 0.85 alone)
                w_av[p][bb] = max(t, t_link) + c.L_NOC_US
        if c.FWD_LINK_SHARE:  # [M] W10 s18.5: the round's forwards of every reader share the column links
            t = max(t, t_link)
        st["fwd_end"] = t
        st["fwd_flush"] = st["fwd_start"] + us(len(r["partners"]) * (nbytes / 64.0 + c.UC_FIX))  # data left the core
        st.setdefault("fwd_end_c", {})[k0 // Gw] = t
        for bb in range(k0, k1):
            w_av[r["core"]][bb] = t

    flink = {}
    fwd_prev = pl.get("_fwd_iv") or {}  # the previous clock iteration's forward rounds: core -> {round: (start, end)}
    fwd_now = {}
    froutes = {}

    def fwd_overlap_cyc(st, j, t0, nbytes):
        """BSM (G4): a forward round's partners have their chunk once its bytes have crossed its busiest NoC0 link at
        that link's share among the forward rounds of every reader that cross it at the same time (each reader's
        rounds from the previous clock iteration, as l_first's busy fraction; the first iteration has none and
        prices the forward alone). [M] router M=128 P2 DRAM stamped (p11t03 d0, BSM r5): a 48 KB round reaches its
        partner 0.85 us after its issue alone on its column, 1.1-5.4 us where 3 readers' forwards share it."""
        if not froutes:
            for r2 in pl["readers"]:
                if r2["partners"]:
                    src = tuple(die.phys[r2["core"]])
                    froutes[r2["core"]] = (set(l for p in r2["partners"] for l in die.path0(src, tuple(die.phys[p]))),
                                           len(r2["partners"]))
        me = st["r"]["core"]
        mine, npart = froutes.get(me, (set(), 1))
        a0, b0 = (fwd_prev.get(me) or {}).get(j, (t0, t0 + us(npart * nbytes / c.EP_B_PER_CLK)))
        t1 = t0 + max(b0 - a0, us(npart * nbytes / c.EP_B_PER_CLK))  # this round's span as last priced
        worst = npart * nbytes
        for l in mine:
            load = npart * nbytes
            for core, (rts, n2) in froutes.items():
                if core == me or l not in rts:
                    continue
                for (a, b_) in (fwd_prev.get(core) or {}).values():
                    ov = min(b_, t1) - max(a, t0)
                    if ov > 0 and b_ > a:
                        load += n2 * nbytes * ov / (b_ - a)
            worst = max(worst, load)
        fwd_now.setdefault(me, {})[j] = (t0, t0 + us(worst / c.EP_B_PER_CLK))
        return worst / c.EP_B_PER_CLK

    def fwd_link_cyc(st):
        """[M] W10 s18.5 (router M=128 P4 profile, p04t03): wstream readers forward chunk j to their partners at about
        the same time (they run in lockstep with the compute), as NoC0 unicasts (x then y). Per link, one round carries
        every forward whose route uses it; a reader's round takes at least its busiest link's bytes / EP_B_PER_CLK.
        Router P4: 2.84-3.41 us per 48 KB round to 3 partners (5-6 forwards on a column link) vs 2.9-3.2 us measured
        (the serial FWD_CYC_16K price 2.47)."""
        if not flink:
            L = {}
            routes = {}
            for r2 in pl["readers"]:  # every reader (rstate keeps one per class)
                if not r2["partners"]:
                    continue
                src = tuple(die.phys[r2["core"]])
                rts = [die.path0(src, tuple(die.phys[p])) for p in r2["partners"]]
                routes[r2["core"]] = rts
                for rt in rts:
                    for l in rt:
                        L[l] = L.get(l, 0.0) + r2["Gw"] * r2["blk"]
            for core, rts in routes.items():
                flink[core] = max((L[l] for rt in rts for l in rt), default=0.0) / c.EP_B_PER_CLK
        return flink.get(st["r"]["core"], 0.0)

    def w_avail(m, b):
        if w_av[m][b] is not None:
            return w_av[m][b]
        st = reader_of[m]
        if st["r"]["partners"]:
            forward(st, b)
        else:
            w_av[m][b] = weight_block(st, b)
        return w_av[m][b]

    step = KCB if spill else 1
    mw = [(m, pl["member_w"][m], member_grp[m], w_av[m], pop[m]) for m in members]
    blk_cyc = {wd: kb * m_r * wd * pair_cyc(wd) + c.C_BLK_NOC for wd in set(pl["member_w"].values())}
    pack = {wd: (m_r * wd * c.C_PACK_ACC if spill else 0.0) for wd in blk_cyc}
    for b0 in range(0, NB, step):
        b1 = min(NB, b0 + step)
        ta_g = {}
        for m, wd, gi, wav, pm in mw:
            ta = ta_g.get(gi)
            if ta is None:
                ta = ta_g[gi] = max(act_chunk(gi, ci) for ci in range(b0 // Ga, (b1 - 1) // Ga + 1))
            tw = wav[b1 - 1]
            if tw is None:
                tw = w_avail(m, b1 - 1)
            for bb in range(b0, b1 - 1):
                if wav[bb] is None:
                    w_avail(m, bb)
            ce = comp_end[m]
            t0 = ta if ta > tw else tw
            if ce > t0:
                t0 = ce
            cyc = (b1 - b0) * blk_cyc[wd] + pack[wd]
            busy += cyc * mult[m]
            ce = comp_end[m] = t0 + cyc / fk
            for bb in range(b0, b1):
                pm[bb] = ce
    wrx = {}

    def wr_chan(out_starts, nt, wpt, tile_b, zero_b):
        """R2: DRAM output pages that land in a channel while its weight readers still stream. The channel serves
        reads and writes in turn, so a written page holds it like a read of its bytes (REQ_A + bytes at the channel
        rate) and every reader of that bank still streaming then finishes that much later; a member whose compute
        was weight-bound at its last block finishes (and writes) later by the same amount, less its slack. A member's
        pages spread over the 8 banks (consecutive output columns of interleaved pages). First order: the overlap is
        taken from the unshifted timeline. [M] p03t08 R2 jobs a / b, gdn_inproj M=128 bf16 HiFi2, resident
        activation: every bank's last reader 2.4-3.6 k cycles later with the writes than without (49-62 pages of each
        bank written while it streamed: 47-63 cycles per page, priced 48.7); whole op 52.93 vs 49.87 us."""
        pg_m = {m: nt[m] / 8.0 for m, _ in out_starts}  # output tiles per bank
        wrx.clear()
        order = sorted(out_starts, key=lambda x: x[1])
        shift = {}
        for st in rstate:
            b = st["r"]["bank"]
            e = st["done"][NB - 1]
            if e is None:
                continue
            W = sum(pg_m[m] for m, t in order if t < e)
            if W <= 0:
                continue
            d = us(W * (wpt * c.REQ_A_CYC + (tile_b + zero_b) / (ch_b[b] * 1e3 / fk)))
            wrx["d"] = max(wrx.get("d", 0.0), d)
            for m in [st["r"]["core"]] + list(st["r"]["partners"]):
                ce_last = comp_end[m] - us(blk_cyc[pl["member_w"][m]] * min(step, NB) + pack[pl["member_w"][m]])
                slack = max(0.0, ce_last - w_av[m][NB - 1]) if w_av.get(m) and w_av[m][NB - 1] is not None else 0.0
                shift[m] = max(shift.get(m, 0.0), d - slack)
        out = []
        for m, t in out_starts:
            sh_ = shift.get(rep_of[m], 0.0)
            out.append((m, max(t, epi_end[m] + sh_) if sh_ > 0 else t))
        return out

    # ---- tails (every member: the skipped ones copy their representative)
    for m in all_members:
        if m not in comp_end:
            comp_end[m] = comp_end[rep_of[m]]
    members = all_members
    ends, out_starts, part_arr, epi_end = {}, [], {}, {}
    for m in members:
        g_, bi = pl["member_of"][m]
        wd = pl["member_w"][m]
        if ks > 1 and bi > 0:
            ld = True
            if c.XCH_LOAD_T:  # N2: under load only while some weight reader still streams
                ld = any(st["done"][NB - 1] is None or st["done"][NB - 1] > comp_end[m] for st in rstate)
            t = comp_end[m] + us(xch_cycles(m_r * wd * th * 32 * 4, c, ld))
            part_arr.setdefault(g_["cores"][0], []).append(t)
            ends[m] = t
    # fused activation: compute.cpp runs it on the pack thread over the final Dst tiles before the bf16 pack (full-sync
    # Dst: nothing overlaps it), act_cyc SFPU cycles per output tile
    act = getattr(w, "act", None)
    for m in members:
        g_, bi = pl["member_of"][m]
        if ks > 1 and bi > 0:
            continue
        wd = pl["member_w"][m]
        t = comp_end[m]
        ntile = m_r * wd
        if not spill:
            cy = ntile * c.C_PACK_BF16 + c.C_PACK_BF16_PASS
        else:
            if ks > 1:
                t = max([t] + part_arr.get(m, [])) + us((ks - 1) * ntile * c.C_COPY_ACC)
            cy = ntile * c.C_COPY + c.C_COPY_PASS
        t += us(cy + H.act_tail_cycles(act, ntile, pl["M"], th))
        busy += cy  # the SFPU cycles are not TDP activity (_cost2d.simulate)
        epi_end[m] = t
        t = max(t, act_chunk(member_grp[m], nchunk - 1))
        out_starts.append((m, t))
    out_tb = th * 64 * H.out_scale(act, getattr(w, "odt", "bf16"))  # epilogue hook: SwiGLU halves, fp32 doubles
    # N2 (F1 hook c): a th = 16 view of a 32-row-tile input (w.half32, _bands.half_defines ROWS_HALF_ZERO): every output
    # tile is written as its 16 computed rows (faces 0-1, out_tb) plus one MEM_ZEROS write of min(MEM_ZEROS, 1 KB)
    # into faces 2-3: two writes per tile, each priced like a data write (issue + bytes on the write path)
    half32 = bool(pl.get("half32", getattr(w, "half32", False))) and th == 16
    zb = min(1024, out_tb) if half32 else 0
    wpt = 2 if half32 else 1
    tot_out = 0
    nt = {}
    for m, t in out_starts:
        mv = groups[member_grp[m]]["m_valid"]
        g_, _ = pl["member_of"][m]
        cols = sum(1 for n in range(pl["member_w"][m]) if g_["strip"].c0 + n < w.Nt)
        nt[m] = mv * cols
        tot_out += nt[m] * (out_tb + zb)
    if c.WR_CHAN and not pl["out_l1"] and out_starts:
        ws = wr_chan(out_starts, nt, wpt, out_tb, zb)
        if c.WR_CHAN_PRICE:
            out_starts = ws
    t_first = min(t for _, t in out_starts) if out_starts else 0.0
    # [M] MEAS_dm s1: per core 66 + 48 (n - 1) cycles of issue, the burst capped at 236 (DRAM) / 700 (L1) B/AICLK
    lwr = c.L_L1_US if pl["out_l1"] else c.L_WR_US
    fin = None
    if pl["out_l1"] and pl.get("out_geo") is not None:
        # ISR-5: an L1-sharded output's writes on their NoC0 routes (out_l1_links). Every link passes EP_B_PER_CLK
        # bytes per cycle; in the order the members' outputs become ready, a member's writes take each of its links
        # from the later of its ready time and the link's previous user, for its bytes on that link: its writes end
        # when its busiest share ends. Measured on qb2-120-p04t01 (L1 stamps, DESIGN 2.24 ISR-5): on NoC1 the shard
        # row's westward links carried 130-608 KB and the write tail was 1.5-6.9 us.
        ol = out_l1_links(w, pl, die)
        avail, fin = {}, {}
        for m, t in sorted(out_starts, key=lambda mt: (mt[1], mt[0])):
            e_ = t
            for l, nbytes in ol.get(m, {}).items():
                a_ = max(avail.get(l, 0.0), t) + us(nbytes / c.EP_B_PER_CLK)
                avail[l] = a_
                e_ = max(e_, a_)
            fin[m] = e_
        t_w = 0.0
    elif pl["out_l1"]:
        t_w = tot_out / (c.BW_W_L1 * fk)
    else:
        # BSM2 (BSM-2): the write phase on its routes. Every link of a page's route on noc_a and its bank's door pass
        # one 2 KB page per WR_DOOR_CYC once the path backs up (the door is slower than a link, and a blocked 33-flit
        # packet holds the links behind it: CLK / N15), so the phase is the busiest resource's bytes x WR_DOOR_CYC /
        # 2048 from the first member's output (replaces the aggregate BW_W_DRAM cap: same picks on BSM's 100 pab points;
        # k512 M=128 DRAM priced 10.18 -> 10.41 us); a member also waits for its
        # own issue (C_WPAGE0, C_WPAGE per page). The kernel writes banks 4-7 (NoC1 doors at x = 9) on VC 3
        # (astream_out.cpp AMM_OUT_WVC, as amm_out_r1.h), so a door row's two doors do not block each other (with one
        # VC the flit model, fp_model/bsm2/wsim2.py, gives k512 M=128 6.1 k cycles vs 4.3 k split, the rule 4.8 k).
        wl = write_links(w, pl, die)
        load = {}
        for m, _ in out_starts:
            for l, nbytes in wl.get(m, {}).items():
                load[l] = load.get(l, 0.0) + nbytes
        t_w = us(max(load.values(), default=0.0) * c.WR_DOOR_CYC / 2048.0)
    for m, t in out_starts:
        iss = us(c.C_WPAGE0 + c.C_WPAGE * max(wpt * nt[m] - 1, 0)) if nt[m] else 0.0
        ends[m] = max(t + iss, fin[m] if fin is not None else t_first + t_w) + lwr
    end = max(ends.values())
    if c.FWD_OVERLAP and fwd_now:  # BSM: this pass's forward rounds, for the next iteration's link sharing
        full = {}
        for st_ in rstate:  # every reader of a class shares its representative's rounds
            full[st_["r"]["core"]] = fwd_now.get(st_["r"]["core"], {})
        for r2 in pl["readers"]:
            rep_core = rep_of.get(r2["core"], r2["core"])
            if r2["core"] not in full and rep_core in full:
                full[r2["core"]] = full[rep_core]
        pl["_fwd_iv"] = full
    if c.WLAT_NOC and end > 0:  # each bank's busy fraction, for the next clock iteration's door wait (l_first)
        pl["_ub"] = {b: min(1.0, (be / (cb * 1e3)) / end) for b, (be, cb) in enumerate(zip(bank_eff, ch_b)) if cb > 0}
    if c.REQ_HOL:  # N9: each door's busy fraction over its own readers' streaming time (paced backlog, req_hol)
        wend = {}
        for st in rstate:
            d_ = st["done"][NB - 1]
            if d_:
                wend[st["r"]["bank"]] = max(wend.get(st["r"]["bank"], 0.0), d_)
        pl["_ubw"] = {b: min(1.0, (bank_eff[b] / (ch_b[b] * 1e3)) / e) for b, e in wend.items() if e > 0 and ch_b[b] > 0}
    dram_bytes = sum(bank_eff) + (0 if pl["out_l1"] else tot_out)
    detail = dict(t_bank=t_bank, t_link=t_link, act_end=max(max(g["chunk_arr"]) for g in groups),
                  w_end=max(st["done"][NB - 1] for st in rstate), comp_end=max(comp_end.values()), t_w=t_w, end=end,
                  wr_delay=wrx.get("d", 0.0),
                  busy_cyc=busy, cores=len(pl["bbox"]), dram_bytes=dram_bytes, noc_bytes=mc_bytes[0],
                  ring_trace=[g.get("_ring", {}).get("trace") for g in groups],
                  res_trace=[(g.get("_res") or {}).get("trace") for g in groups],
                  res_log=[{x: st.get("log") for x, st in g["_res"]["x"].items()} if "_res" in g else None for g in groups],
                  ring_log=[{x: st.get("log") for x, st in g["_ring"]["x"].items()} if "_ring" in g else None for g in groups])
    # per-core timeline (us from the first request; every member through its class representative): the weight reader's
    # first / last block landed, each member's compute end and end (comparisons with stamped runs, BSM)
    detail["tl"] = dict(rd={st["r"]["core"]: (st["done"][0], st["done"][NB - 1]) for st in rstate},
                        rep={m: rep_of.get(m, m) for m in all_members}, comp=dict(comp_end), ends=dict(ends),
                        chunks=[list(g["chunk_arr"]) for g in groups], wav={m: list(v) for m, v in w_av.items()},
                        pop={m: list(v) for m, v in pop.items()})
    return end, busy, detail


def _dst16(w):
    """ISR-7: the weight's calls run a bf16 Dst (a caller's fp32_dest_acc_en=False, a bf16 output): _cost2d.clock reads
    the bf16-Dst contour"""
    from ._hw import dst_fp32
    return not dst_fp32(w, getattr(w, "odt", "bf16"))


def _activity(w, det, T):
    """G busy core-cycle equivalents per second: compute + DRAM bytes + NoC bytes (MEAS_cp s3)."""
    return (det["busy_cyc"] + C.DRAM_CYC_PER_B * det["dram_bytes"] + C.NOC_CYC_PER_B * det["noc_bytes"]) / (T * 1e3)


def xchg_cycles(nw=32, hops=10, tile_bytes=2048, chunk_bytes=16384, H_mc=10, dests=100, spread=True, ahead_chunks=1):
    """N2 (F1 hook a): the hidden exchange of a chained program (fused MLP), from the last hidden tile packed to phase B's
    first chunk delivered, priced from _noc's mechanisms (AICLK cycles):
      last hidden tile write: issue + flits, one-way trip, then its ack back (the writer's barrier before signalling);
      signal: the atomic's issue + one-way trip; increments that reach the sender's word together serialize there
        (ATOM_TGT each). spread (default): the writers finish their last tiles at different times, so only the last
        increment is waited for (one ATOM_TGT): F3's fused-MLP zones (exabox 233310): last hidden write -> phase B's
        H_WAIT end 0.26-0.29 us for 5, 16, 32 and 64 writers (priced 0.30 us; with nw x ATOM_TGT 0.30-0.79 us).
        spread=False: nw simultaneous arrivals (nw x ATOM_TGT);
      chunk_bytes: phase B's FIRST chunk (Ga blocks x m_r x kb activation tiles), not a fixed 16 KB;
      first chunk: phase B's sender reads it from L1-interleaved pages (first page: a lone L1 read; then one page per
        max(issue loop, page flits)); then its linked multicast (path reservation over H_mc hops, flits, acks).
        ahead_chunks: astream_out's read-ahead issues min(4, nchunk, Da / Ga) chunks (in_flight < 4, bounded by the
        reservable ring pages) before chunk 0's barrier, so that barrier waits behind all of their page issues (F3 /
        N5, exabox 233310 zones: H_WAIT end -> A_RDBAR start 0.61-1.13 us of issue, A_RDBAR itself 0.04-0.22 us).
    Measured check pending: f1mlp zones H_SIGNAL / H_WAIT (DESIGN §4 G32)."""
    N = _c2._noc
    wr = N.C_ISS_FLOOR + N.flits(tile_bytes) + 2 * N.lat_oneway(hops)
    sig = N.C_ATOM_ISS + N.lat_oneway(hops) + N.ATOM_TGT * (1 if spread else nw)
    npg = max(1, -(-chunk_bytes // 2048)) * max(1, ahead_chunks)
    rd = N.lat_read(0, (0, 0), (hops, 0), 2048) + (npg - 1) * max(N.C_ISS["astream_l1"], N.flits(2048))
    mc = N.mc_linked_run(chunk_bytes, H_mc, dests)
    return wr + sig + rd + mc


def chain_price(pA, pB, ring_bytes_B, core_bytes_B, xchg_us, cover_rate_us=None, early_us=0.0):
    """N2 (F1 hook a): two BANDS plans chained in one program (phase B's weight streams into its ring while A finishes).
    pA, pB: estimate5 plans (terms end / w_end / t_bank). ring_bytes_B: B's weight ring per core (bytes);
    core_bytes_B: B's weight bytes per core (the busiest reader), streamed in t_bank. xchg_us: xchg_cycles at B's clock.
    Saved vs two calls: A's tail after its last weight byte, B's launch overhead, B's first-response head. Paid back: the
    part of A's tail + the exchange that B's ring cannot cover at B's per-core read rate (the ring fills while A ends).
    early_us (N5, F3 M1): phase B's readers on cores outside phase A start at kernel start (pb::run), so their ring
    fills share the channels with A's weight stream: A's weight phase lengthens by the busiest channel's B-ring bytes of
    those cores at its rate (the caller prices it; 0 when the kernel holds them until A's end).
    -> (fused_us, details)"""
    a, b = pA.terms, pB.terms
    tail_a = a["end"] - a["w_end"]
    ovh_b = pB.t_us - b["end"]
    head_b = max(0.0, b["w_end"] - b["t_bank"])
    cover = ring_bytes_B / (core_bytes_B / b["t_bank"]) if (core_bytes_B and b["t_bank"] > 0) else 0.0
    idle = max(0.0, tail_a + xchg_us - cover)
    fused = pA.t_us + early_us + pB.t_us - tail_a - ovh_b - head_b + idle
    return fused, dict(A=pA.t_us, B=pB.t_us, tail_a=tail_a, ovh_b=ovh_b, head_b=head_b, ring_cover_us=cover,
                       x_xchg_us=xchg_us, idle=idle, early_us=early_us, fused=fused)


def lower_bound(w, pl, c=C):
    """A valid lower bound on estimate_plan(pl). At AICLK f the program ends no earlier than the busiest bank's bytes at
    its channel rate (<= its rate at F_MAX) after the first response, nor than the busiest member's compute cycles / f.
    The busy cycles and bytes do not depend on f, and f = clock(activity / T) <= F_MAX, so T >= h(T) = gap + start +
    max(bank, compute / clock(activity / T)), h falling as T grows: its fixed point (bisection) is the bound."""
    from . import _hw as H

    f = c.F_MAX
    ch_b, bank_eff = channel_rates(w, pl, f, c)
    t_bank = max(be / (cb * 1e3) for be, cb in zip(bank_eff, ch_b))
    NB, kb, m_r, ks, spill, KCB = pl["NB"], pl["kb"], pl["m_r"], pl["ks"], pl["spill"], pl["KCB"]
    comp_max, busy = 0.0, 0.0
    nwin = -(-NB // KCB) if spill else 0
    for m, wd in pl["member_w"].items():
        if spill:
            sbw = max(d for d in H.divisors(wd) if d <= 8)
            sbh = max(d for d in H.divisors(m_r) if d * sbw <= 8 and d <= sbw)
        else:
            sbh, sbw = m_r, wd
        cyc = NB * kb * m_r * wd * H.mm_pair_cycles(pl["th"], sbh, sbw, w.fidelity, w.tb, kdepth=kb) + NB * c.C_BLK_NOC
        cyc += nwin * m_r * wd * c.C_PACK_ACC
        comp_max = max(comp_max, cyc)
        busy += cyc
        _, bi = pl["member_of"][m]
        if not (ks > 1 and bi > 0):
            busy += m_r * wd * (c.C_COPY if spill else c.C_PACK_BF16) + (c.C_COPY_PASS if spill else c.C_PACK_BF16_PASS)
    # the activation path: each rectangle takes its chunks' multicasts one after the other, and each sender issues its
    # chunks' page reads one after the other (cycles, so they scale with the clock like compute)
    die = geometry(w)
    Ga, nchunk, act_tb = pl["Ga"], pl["nchunk"], pl["act_tb"]
    n_conc = sum(g["S"] for g in pl["agroups"])
    cp1 = c.C_PAGE_L1 if pl["in_l1"] else c.C_PAGE_DRAM
    cp8 = c.C_PAGE_L1_8 if pl["in_l1"] else c.C_PAGE_DRAM_8
    cpage = cp1 + (cp8 - cp1) * (min(n_conc, 8) - 1) / 7
    for g in pl["agroups"]:
        own = [0.0] * g["S"]
        for ri, rect in enumerate(g["rects"]):
            Hh = min(mc_hops(die, sd, rect["noc0"], pl["noc_a"], pl["corner"]) for sd in g["senders"])
            D = len(rect["cores"])
            tot = 0.0
            for ci in range(nchunk):
                nbytes = min(Ga, NB - ci * Ga) * m_r * kb * act_tb
                npk = max(1, -(-nbytes // c.PKT))
                solo = D == 1 and rect["cores"][0] in g["senders"]  # N5: a sender-only rectangle is not multicast
                tot += 0.0 if solo else (1.0 if c.RECV_LAND else c.MC_RECV_SLOW) * (
                    nbytes / 64.0 + c.MC_FIX + c.MC_HOP * Hh + npk * (c.MC_LINK_FIX + c.MC_LINK_DEST * D) + 1)
                if ri == 0:
                    if c.PAGE_NOC and not pl["in_l1"]:  # N3: the issue alone (pages land no earlier than issued)
                        rows_ = min(Ga, NB - ci * Ga) * g["m_valid"]
                        kt8_, kr_ = getattr(w, "kt8", 0), getattr(w, "kr", 0)
                        req_ = rows_ * (-(-kb // kr_) if (kt8_ and not pl["in_l1"]) else kb)
                        own[ci % g["S"]] += req_ * (c.C_PG_ISSUE_L1 if pl["in_l1"] else c.C_PG_ISSUE_DRAM) \
                            + rows_ * c.C_ROW_ISSUE
                    else:
                        own[ci % g["S"]] += min(Ga, NB - ci * Ga) * g["m_valid"] * kb * cpage
            comp_max = max(comp_max, tot)
        comp_max = max([comp_max] + own)
    base = (c.T_LAUNCH_CYC + c.T_PRE_W_CYC) / (f * 1e3)  # cycles at F_MAX: the least time they can take
    disp = launch_floor(pl, c)
    # N2: with WLAT_NOC the weight's first response is priced per reader (>= a lone read at 0 hops): bound with that floor
    l_dram = (_c2._noc.lat_read(0, (0, 0), (0, 0), min(min(r["piece"], r["blk"]) for r in pl["readers"]), dram=True)
              / (f * 1e3)) if (c.WLAT_NOC and pl["readers"]) else c.L_DRAM_US
    T0 = max(disp, base + max(l_dram + t_bank, comp_max / (f * 1e3)))
    # bytes: weight + activation pages from DRAM (+ the output when it goes to DRAM); multicast bytes per rectangle
    out_b = sum(g["m_valid"] * sum(1 for n in range(pl["member_w"][mm]) if pl["member_of"][mm][0]["strip"].c0 + n < w.Nt)
                for g in pl["agroups"] for mm in g["members"] if not (ks > 1 and pl["member_of"][mm][1] > 0)) * pl["th"] * 64 \
        * H.out_scale(getattr(w, "act", None), getattr(w, "odt", "bf16"))  # epilogue hook
    dram_b = sum(bank_eff) + (0 if pl["out_l1"] else out_b)
    noc_b = 0.0
    for g in pl["agroups"]:
        noc_b += len(g["rects"]) * NB * m_r * kb * pl["act_tb"]
    act = busy + c.DRAM_CYC_PER_B * dram_b + c.NOC_CYC_PER_B * noc_b
    wdt = dtype_name(w)
    d16 = _dst16(w)  # ISR-7: a bf16 Dst's own contour
    h = lambda T: max(disp, base + max(l_dram + t_bank, comp_max / (_c2.clock(wdt, w.fidelity, act / (T * 1e3), d16) * 1e3)))
    hi = h(T0)
    if hi <= T0:
        return T0
    lo = T0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if h(mid) > mid:
            lo = mid
        else:
            hi = mid
    return lo


def launch_floor(pl, c=C, ncb=None):
    """The traced period of the same launch with nothing to run (us): the dispatcher's per-launch work (launch message,
    CB configs; no per-core runtime args with the arg tables), which a program shorter than it cannot hide. Excludes
    the replay share, as the price does."""
    n = len(pl["bbox"])
    if ncb is None:
        ncb = 4 + (1 if pl["ks"] > 1 else 0)  # cb_in0, cb_in1, cb_out, cb_part (+ cb_recv)
    return c.DISP_E0 + c.DISP_E1 * n + ncb * (c.DISP_CB0 + c.DISP_CB1 * n) - c.REPLAY_US / 10.0


def dispatch_terms_bands(pl, f, calls=10):
    """TRC (DESIGN.md 2.18 TRC): a BANDS launch's dispatcher work and the trace replay boundary (us at AICLK f), from
    _cost2d.dispatch_cyc / replay_cyc. All kernels, CBs and semaphores sit on the same core set (`everyone`), so every
    config destination is a kernel-group rectangle: n_cfg = n_kg = its rectangles. disp = in-replay (binaries cached),
    disp_bin = with binaries, replay10 = the boundary's share per call in a trace of `calls` calls (the contract's
    protocol). The planner prices the model-like context (a model's trace: hundreds of ops per replay): reported, not
    in t_us. BANDS' one-rectangle programs pay E = 4.3-4.6 k cycles per replay (measured 4.3-4.7 k, 10/40-call split)."""
    from ._mode1d import n_rects  # the rectangles _hw.rects_crs makes of a core list

    n = n_rects(pl["bbox"])
    fk = f * 1e3
    return dict(disp=_c2.dispatch_cyc(n, n) / fk, disp_bin=_c2.dispatch_cyc(n, n, True) / fk,
                replay10=_c2.replay_cyc(n, n) / fk / calls, n_kg=n)


def fixed_us(f, c=C, pre=None):
    """Per-call time outside the simulated timeline at AICLK f (us): the launch gap and the kernel's preamble."""
    return (c.T_LAUNCH_CYC + (c.T_PRE_W_CYC if pre is None else pre)) / (f * 1e3)


def estimate_plan(w, pl, c=C):
    """(t_us, detail) of a built program; AICLK at the TDP fixed point."""
    wdt = dtype_name(w)

    def run(f):
        end, busy, det = simulate(w, pl, f, c)
        return fixed_us(f, c) + end, det

    f, T, det = _c2.solve_clock(run, lambda T, det, f: _c2.clock(wdt, w.fidelity, _activity(w, det, T), _dst16(w)), c.F_MAX,
                                tol=1e-3)
    disp = launch_floor(pl, c)
    det.update(clk=f, dispatch_floor=disp, swap=pl["swap"], act=pl["act"], compact=pl["compact"],
               S=[g["S"] for g in pl["agroups"]], Ga=pl["Ga"], nchunk=pl["nchunk"], kb=pl["kb"], NB=pl["NB"],
               Da=pl["Da"], D=pl["sh"]["D"], spill=pl["spill"], th=pl["th"], m_r=pl["m_r"])
    return max(T, disp), det


def estimate(w, M, P, th=None, cs=1, ks=1, in_l1=False, out_l1=False, swap=False, act="onerect", compact=False,
             ring_senders=None, c=C, corner="member"):
    """-> (t_us, detail) or None (infeasible). corner="start": activation senders at their rectangle's start corner
    (a priced candidate only; the kernel does not place them there yet)."""
    pl = build(w, M, P, th, cs, ks, in_l1, out_l1, swap, act, compact, ring_senders, corner)
    if pl is None:
        return None
    return estimate_plan(w, pl, c)


# ----------------------------------------------------------------------------------------------- ROWS (_rowsmode)
def wdist_cycles(ns, kb, NB, blk_b, D, Hh, c=C, in_l1=False):
    """(QKV, 2026-11-26) ROWS weight distribution per grid rectangle, in cycles after the first strip row's response:
    each block is NS x KB strip-row reads (the issue loop, C_WDIST_RD per request; C_WDIST_RD_L1 with L1 input, where no
    activation shares the channels) and then one linked multicast of blk_b bytes to D cores (+ the count word): the
    linked form of mc_send (first packet reserves H hops, then MC_LINK_FIX + MC_LINK_DEST x D per packet) with
    MC_RECV_SLOW, as the receivers take activation landings meanwhile; reads and multicast in series on the sender's
    RISC, every block (wdist read-ahead off: neutral, below). [M] exabox 238958 (p05t03, main 21a3626), qsa_kv M=4096 L1
    zones (wdist W_BRD / W_BMC per block): reads 3.0 k cycles per 64 requests (47 per request), multicast 2.15 k per
    70 KB block to ~54 cores; priced 3.0 k / 1.9 k."""
    npk = max(1, -(-int(blk_b) // c.PKT))
    mc = (c.MC_RECV_SLOW * blk_b / 64.0 + c.MC_FIX + c.MC_HOP * Hh + (npk - 1) * (c.MC_LINK_FIX + c.MC_LINK_DEST * D)
          + 1 + c.MC_LINK_FIX + c.MC_LINK_DEST * D)
    if not in_l1:
        # DRAM input: the pre-QKV form, kept: its C_WDIST_RD (95) = W_BRD / reads holds the multicast as well (the zone
        # spans both), and that double count stands in for the unpriced late activation start of the two-row cores with
        # DRAM input (sf M=4096 DRAM: first window at ~47 k cycles, exabox 239049; DESIGN.md 4 QKV-3)
        return NB * (ns * kb * c.C_WDIST_RD + blk_b / 64.0 + c.MC_FIX + c.MC_HOP * Hh)
    return NB * (ns * kb * c.C_WDIST_RD_L1 + mc)


def rows_estimate(w, M, in_l1=False, out_l1=False, c=C, n1_rows=2):
    """ROWS: every core reads its own activation rows (2 KB pages from the 8 banks, NoC0 except the top n1_rows NoC
    rows, which read on NoC1), the weight is multicast once per grid rectangle (wdist.cpp) and stays resident, each
    core computes rows x N and writes them. A core's reads finish when the busiest link on its routes has drained its
    bytes at 64 B/clk (fair share), against the DRAM channels and the page issue. -> (t_us, detail) or None."""
    from . import _hw as H
    from . import _rowsmode as R

    die = geometry(w)
    sh = R.shape(w, M, 32)
    if sh is None:
        return None
    co = w.co
    cores = [(x, y) for y in range(w.g.y) for x in range(w.g.x)]
    nx = sorted({co[cc][0] for cc in cores})
    east = set(nx[-2:])
    order = sorted(cores, key=lambda cc: (co[cc][0] not in east, -co[cc][1], -co[cc][0]))
    extra = set(order[: sh["r"]])
    rows = {cc: sh["q"] + (1 if cc in extra else 0) for cc in cores}
    ny = sorted({co[cc][1] for cc in cores})
    top = {cc for cc in cores if co[cc][1] in set(ny[:n1_rows])}
    Kt, Nt, kb, NB = w.Kt, w.Nt, sh["kb"], sh["NB"]
    page = 2048
    load, routes = {}, {}
    srcs = [die.phys[s] for s in cores] if in_l1 else [EP_NOC0[b] for b in range(8)]
    for cc in cores:
        nbytes = rows[cc] * Kt * page
        dst = die.phys[cc]
        rl = []
        for src in srcs:
            links = die.path1(src, dst) if cc in top else [l + (0,) for l in die.path0(src, dst)]
            for l in links:
                load[l] = load.get(l, 0) + nbytes / len(srcs)
            rl.extend(links)
        routes[cc] = set(rl)
    rects = R._grid_rects(w, co)
    wb = Kt * Nt * w.tb
    lat_cyc, wlat_cyc = None, {}
    if c.ROWS_NOC:
        # N4: first page = _noc.lat_read from each core to its sources on its NoC (top rows NoC1), averaged; wdist's
        # first strip row = lat_read from the rectangle's sender to the 8 NoC1 doors
        N_ = _c2._noc
        cpg = c.C_PG_ISSUE_L1 if in_l1 else c.C_PG_ISSUE_DRAM
        acc = []
        l1_srcs = [die.phys[s] for s in cores[::7]]
        for cc in cores:
            noc = 1 if cc in top else 0
            dst = tuple(die.phys[cc])
            tg = l1_srcs if in_l1 else (N_.EP_NOC1 if noc else N_.EP_NOC0)
            acc.append(sum(N_.lat_read(noc, dst, tuple(t), page, dram=not in_l1, c_iss=cpg) for t in tg) / len(tg))
        lat_cyc = sum(acc) / len(acc)
        nsr = max(1, sum(1 for st in w.G if st.w > 0))
        rq = max(64, wb // max(1, NB * nsr * sh["kb"]))
        for x0, y0, x1, y1, rc in rects:
            sd = tuple(die.phys[rc[-1]])
            wlat_cyc[rc[-1]] = sum(N_.lat_read(1, sd, d, rq, dram=True, c_iss=36.0) for d in N_.EP_NOC1) / 8
    tot_act = sum(rows[cc] * Kt * page for cc in cores)
    wdt = dtype_name(w)

    def run(f):
        fk = f * 1e3
        us = lambda cyc: cyc / fk
        link_us = {l: v / (c.EP_B_PER_CLK * fk) for l, v in load.items()}
        t_ch = (tot_act + wb * 2) / (min(c.ROWS_DRAM_GBPS, 8 * c.EP_B_PER_CLK * f) * 1e3)
        t_ch_l1 = tot_act / (min(c.ROWS_DRAM_GBPS, 8 * c.EP_B_PER_CLK * f) * 1e3) if c.ROWS_L1_AGG else 0.0
        lat = us(lat_cyc) if lat_cyc is not None else (c.L_L1_US if in_l1 else c.L_PAGE_DRAM_US)
        act_end = {}
        for cc in cores:
            if c.ROWS_NOC:  # astream_out's loop: C_PG_ISSUE per page + C_ROW_ISSUE per row and K block
                t_issue = us(rows[cc] * Kt * (c.C_PG_ISSUE_L1 if in_l1 else c.C_PG_ISSUE_DRAM) + rows[cc] * NB * c.C_ROW_ISSUE)
            else:
                t_issue = us(rows[cc] * Kt * (c.C_PAGE_L1 if in_l1 else c.C_PAGE_DRAM))
            t_link = max(link_us[l] for l in routes[cc])
            # [M] MEAS_dm s10.13: 110 cores reading L1-interleaved rows aggregate at the same ~365 GB/s as from DRAM
            # (qsa_kv M=4096: slowest core's reads end 56.7 us for 21 MB = 370 GB/s), not at the link fair share
            act_end[cc] = lat + max(t_issue, t_link, t_ch_l1 if in_l1 else t_ch)
        t_w = 0.0
        for x0, y0, x1, y1, rc in rects:
            span = abs((die.phys[rc[-1]][0] - die.phys[rc[0]][0]) + (die.phys[rc[-1]][1] - die.phys[rc[0]][1]))
            n = max(1, -(-wb // c.PKT))
            wl = us(wlat_cyc[rc[-1]]) if rc[-1] in wlat_cyc else c.L_PAGE_DRAM_US
            t_w = max(t_w, wl + us(wb / 64.0 + n * (c.MC_FIX + c.MC_HOP * span)
                                                  + NB * (1 + c.MC_FIX + c.MC_HOP * span)))
            if c.WDIST_RD:  # [M] MEAS_dm s10.17: wdist reads each block as one request per strip per K row (NS x KB reads
                # of w x tile bytes), barriers, then multicasts it (wdist_cycles)
                ns = sum(1 for st in w.G if st.w > 0)
                t_w = max(t_w, wl + us(wdist_cycles(ns, sh["kb"], NB, wb / NB, len(rc) - 1, span, c, in_l1)))
        # L1 (2026-11-25): the start-up read-ahead burst. astream_out issues min(ACT_RA, NB) chunks (one K block of the
        # core's rows each) before chunk 0's barrier, on every core at once; the sources serve all cores' requests with
        # an equal share per reader (processor sharing over the aggregate rate), so core i's burst Bi is complete at
        # lat + sum_j min(B_j, Bi) / agg (R.act_ra(): astream_out ACT_RA), and wdist's first blocks queue behind the whole burst. A spill core (m_r x N >
        # 8 tiles) runs its KCB windows back to back only once its first window is in, so its whole compute follows
        # max(its burst, wdist's first window) [M] exabox 234434 (p01t01), qsa_kv M=4096 zones: 2-row first window
        # 37-68k cycles (L1 input, median ~51k = 38 us at 1.34 GHz; priced 38.6 us) / 40-62k (DRAM), then 46.2k cycles
        # of compute (34 cycles per pair, the Dst-path rate); wdist's first block at 29-37k, then 4.6-5.2k per block
        agg_b = min(c.ROWS_DRAM_GBPS, 8 * c.EP_B_PER_CLK * f) * 1e3
        burst = {cc: min(R.act_ra(), NB) * rows[cc] * kb * page for cc in cores}
        tot_b = {cc: rows[cc] * Kt * page for cc in cores}
        w_first = min(t_w, sum(burst.values()) / agg_b + t_w / NB * sh["KCB"])
        busy = 0.0
        ends = []
        tot_out = 0
        for cc in cores:
            n = rows[cc]
            if not n:
                continue
            spill = n * Nt > 8
            sbh, sbw = R.subs(Nt, n, spill)
            cyc = n * Kt * Nt * H.mm_pair_cycles(32, sbh, sbw, w.fidelity, w.tb, kdepth=kb)
            if spill:
                cyc += (NB // sh["KCB"]) * n * Nt * c.C_PACK_ACC + n * Nt * c.C_COPY
            busy += cyc
            cyc += H.act_tail_cycles(getattr(w, "act", None), n * Nt, M)  # fused activation (not TDP activity)
            t = max(act_end[cc], t_w) + us(cyc) * (kb / Kt)  # the last block after the data, the rest overlapped
            if spill:  # the last KCB window after the data; the whole compute after the first window (see agg_b)
                t_b = lat + sum(min(tot_b[j], burst[cc]) for j in cores) / agg_b
                t = max(max(act_end[cc], t_w) + us(cyc) * (sh["KCB"] * kb / Kt), max(t_b, w_first) + us(cyc))
            ends.append((cc, max(t, us(cyc))))
            tot_out += n * Nt * 2048 * H.out_scale(getattr(w, "act", None), getattr(w, "odt", "bf16"))  # epilogue hook
        t_first = min(t for _, t in ends)
        t_out = 0.0 if out_l1 else tot_out / (8 * c.CH_GBPS * 1e3)
        end = max(max(t + us(rows[cc] * Nt * c.C_WPAGE), t_first + t_out) for cc, t in ends) + (
            c.L_NOC_US if out_l1 else c.L_WR_US)
        T = c.ROWS_FIXED_US + end
        dram = (0 if in_l1 else tot_act) + wb + (0 if out_l1 else tot_out)
        det = dict(busy_cyc=busy, dram_bytes=dram, noc_bytes=wb * len(rects) + (tot_act if in_l1 else 0),
                   act_max=max(act_end.values()), act_med=sorted(act_end.values())[len(cores) // 2],
                   t_w=t_w, t_ch=t_ch, comp_max=max(t for _, t in ends), t_out=t_out)
        return T, det

    f, T, det = _c2.solve_clock(run, lambda T, det, f: _c2.clock(wdt, w.fidelity, _activity(w, det, T), _dst16(w)), c.F_MAX,
                                tol=1e-3)
    det["clk"] = f
    return T, det
