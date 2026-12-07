# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""BANDS path (decode and mid M) and the planner. out[M, N] = a[M, K] @ W[K, N] on one Blackhole die; the only inputs
beyond the tensors are the weight dtype and math fidelity. Every other choice is derived per call from M.

Weight layout (built once, independent of M): 32 strips = 8 DRAM channels x 4, widths q or q+1 tiles (no padding),
each strip one contiguous K-major byte range in its channel. Columns go to strips bank-interleaved (strip j of channel
0, 1, ..., 7, then j + 1), so a run of adjacent columns spans several channels.

Execution family BANDS(P), P = 1, 2, 3, ...: the worker grid is cut into P row-bands; every band holds one core per
strip at the same (column, row-in-band) position, and band i computes M-slice i (m_r = ceil(Mt / P) row tiles).
Variants: column split (cs = 2, 3: each strip shared by cs cores of a band, each reading its column slice row by row)
and K split (ks = 2, P = 1: the bands split K instead of M; every band core reads its K part of its strip, band 0
adds the other band's fp32 partials before writing the output).
  * weights: each strip is read from DRAM once, by the group member (one per band) nearest its channel's endpoint,
    in K-blocks into a ring; the reader forwards every block to the P-1 partners (credit flow control).
  * activation: one sender per band reads slice i once (DRAM or L1 interleaved input) and multicasts K-blocks into
    the band's west / east rectangles; resident when it fits, else a credit-controlled ring.
  * compute: K-blocked; Dst-resident accumulation when m_r x w <= 8 tiles, else fp32 partials accumulated by the
    packer in L1 (no reload) and copied out to bf16 once.
  * output: each core writes its m_r x w tiles.
Above decode the planner compares BANDS(P) with the 2D multicast path (_mm2d.py) and takes the cheaper.
"""
import itertools
import re
import math
import os

import ttnn

from ._hw import (
    KDIR,
    dst_fp32,
    part_tile_bytes,
    act_cycles,
    act_defines,
    act_half,
    dt_tile_bytes,
    p32_partials,
    is_pair,
    odt_ttnn,
    out_scale,
    out_tile_bytes,
    pair_widths,
    TB,
    FID,
    NUM_BANKS,
    STRIPS_PER_BANK,
    Plan,
    Strip,
    divisors,
    endpoint_row_readers,
    fast_mm_defines,
    probe_coords,
    rects_crs,
    bbox_cores,
    strip_widths,
)
from ._mm2d import L1_CB_BUDGET as L1_CB_BUDGET_2D, plan_2d, program_2d
from . import _cost_bands
from . import _debug
from . import _guards
from . import _dispatch

# BANDS CB budget. The hard limit is the CB room: the allocator base (0x1b480, ~109 KB) up to the lowest L1 buffer,
# ~1427 KB on an empty L1 (CAT L1-1, L1-2; w.cb_room when the caller's L1 tensors are lower). 1400 KB is the size
# verified clean on all 110 cores (CAT L1-3) and the 2D / 1D / ROWS budget. The old 900 KB came from the refuted "CBs
# above ~930 KB corrupt" belief (CAT L1-4, L1-7). AMM_BANDS_L1 (KB) sets it; whenever the full budget gives a
# structure a different ring shape than L1_BUDGET5_SMALL, both shapes are priced (variant key "l1b", DESIGN.md §2.3).
L1_BUDGET5_SMALL = 900 * 1024
L1_BUDGET5 = int(os.environ.get("AMM_BANDS_L1", "1400")) * 1024  # default 1400 since K1 (DESIGN.md §2.3)
# experiment: let the extra budget also make the weight resident next to a ring activation (measured slower, §2.3)
WRES = os.environ.get("AMM_BANDS_L1_WRES") == "1"
# NoC0 endpoint each DRAM channel uses with bank-id addressing (blackhole_140_arch.yaml dram_views, NoC0 subchannel)
EP_NOC0 = [(0, 11), (0, 2), (0, 9), (0, 5), (9, 11), (9, 3), (9, 8), (9, 6)]
SEM_WV, SEM_WC, SEM_AC, SEM_AV0 = 0, 1, 2, 3  # SEM_AV0..SEM_AV0+S_MAX-1: one valid word per activation sender
S_MAX = 4
# compact decode layout: NoC columns of the block (geometry; whether it runs is priced, see variants())
COMPACT_COLS = 4
# Plan space. K split (P = 1): every ks the kernels build, i.e. every divisor of Kt up to the grid's rows (one band per
# row group); the price decides (QKV, DESIGN.md 2.18 QKV: the old "ks = 4 measured slower" exclusion had no recorded
# case, and qsa_kv's forced K splits measure k1 7.53 / k2 6.37 / k4 5.16 / k8 5.36 us, TT1). Column split 1-3 cores per
# strip (strip_set refuses splits with > 2 widths).
CS_CHOICES = (1, 2, 3)


def ks_choices(Kt, rows):
    """K splits the planner prices at P = 1: the divisors of Kt that leave every band at least one grid row."""
    return tuple(d for d in divisors(Kt) if d <= rows)
# BANDS is priced up to M = 256 (any M when forced). Kept as a rule: the BANDS model has no measurement above M = 256 to
# stand on, and at M = 64-256 it already runs fast by 5-15 % (REPORT_BANDS s11: M=128 median 1.155, P2 1.11), so above
# it would trade 2D's validated estimate for an unvalidated one; on the CSV shapes it would pick BANDS at M = 512-2048
# for narrow N (e.g. 2560 x 256, P = 8-10), never measured.
BANDS_MAX_M = 256


# Model ties between variants of one BANDS(P, cs, ks) (within TIE relative) go to the crossing rectangle (measured never
# slower than two side rectangles from one sender, p03t06 2026-11-17), the activation on NoC1 and the spread layout: the
# defaults that were measured. A tie-break only; wherever the model separates the variants, its price decides.
TIE = 5e-4


def _vpref(v, small_first=True):
    """Tie-break key (larger wins). small_first: whether a tie goes to the 900 KB shape (variant key l1b). K1's
    measured loss behind "ties keep the 900 KB shape" (DESIGN.md 2.3) is a resident weight next to a RING activation;
    where the full budget's shape has no such pair (its activation is resident too) the 900 KB twin is the shape with the
    ring, and a ring activation coupled by credits to its slowest member loses there instead (R1, p03t08: k16k M=64
    P1c1k2, 900 KB twin Da 8 47.36 us vs full Da 32 43.94; DESIGN.md 2.18 R1). small_first is _bands' l1b_tie()."""
    return ({"onerect": 2, "split": 1, "aside": 0}[v["act"]], not v["swap"], not v["compact"],
            ("l1b" in v) == small_first)


def wr_tie(det_a, v_a, det_b, v_b):
    """R2: whether a model tie between a full-budget shape with a RESIDENT activation and its 900 KB twin (a RING
    activation) goes to the twin. The ring has two effects the model does not price, both through its credits (a slot
    is reused only once every member has popped it, so every member is held to the slowest member's pace, section 4
    R1-2): (1) it defers the output writes: they follow the last chunk, which in the op leaves near the end of the
    weight streams, so they no longer land in channels whose weight readers still stream (the resident shape's
    priced delay det["wr_delay"], _cost_bands wr_chan); (2) each slot reuse can stall every member behind the slowest
    one. The twin wins when (1) exists (wr_delay > 0) and the ring is short: at most 3 laps (nchunk <= 3 Da / Ga, every
    slot reused at most twice). [M] p03t08 R2 jobs a / b / d / f, same plan pairs, us (resident -> ring): gdn_inproj
    M=128 bf16 HiFi2 52.94 -> 50.48 (2.5 laps; without output writes 49.87 / 49.88), HiFi4 59.65 -> 57.96 (2.5),
    bf16_hifi4 M=128 49.13 -> 48.93 (3); qkv4k M=128 63.40 -> 67.25 (4), k16k M=64 43.9 -> 47.4 (4, R1; wr_delay 0),
    ff2_70b_tp8 M=64 68.31 -> 69.81 (7), lmh_odd M=64 76.98 -> 77.01 (8). The 3-lap boundary is these pairs', not
    priced (section 4 R2-2: price the ring's per-reuse stall and its write deferral from a per-reader timeline)."""
    if ("l1b" in v_a) == ("l1b" in v_b):
        return False  # not a full shape and its 900 KB twin
    full, twin = (det_a, det_b) if "l1b" not in v_a else (det_b, det_a)
    if not (full["Da"] >= full["NB"] and twin["Da"] < twin["NB"] and full.get("wr_delay", 0.0) > 0.0):
        return False
    return twin["nchunk"] * twin["Ga"] <= 3 * twin["Da"]


WSTREAM_PARTNER_SLOTS = 7  # wstream.cpp runtime args 7..13: the partners one weight reader forwards to


def wstream_readers(g, ks):
    """(band index, reader core, partner cores) of one strip group, as program5 builds wstream: with a K split every
    band's core reads its own K part (no partners); with M bands one core reads the whole strip and forwards it to the
    other bands' cores (at most WSTREAM_PARTNER_SLOTS of them: a plan needing more cannot be built)."""
    if ks > 1:
        return [(bi, c, []) for bi, c in enumerate(g["cores"])]
    r = g["reader"]
    return [(r, g["cores"][r], [c for i, c in enumerate(g["cores"]) if i != r])]


def buildable_layout(lay, ks):
    """Whether program5 can build this layout's weight readers (partner slots)."""
    return all(len(p) <= WSTREAM_PARTNER_SLOTS for g in lay["groups"] for _, _, p in wstream_readers(g, ks))


def chunk_blocks(nb, ring, blk_bytes, cap):
    """K-blocks per handshake: as many as fit `cap` bytes; on a ring (ring < nb) a divisor of the ring depth that
    leaves at least two chunks in it (so one fills while the other drains, and no chunk straddles the ring end)."""
    if ring >= nb:
        return max(1, min(nb, cap // blk_bytes))
    return max([g for g in range(1, ring // 2 + 1) if ring % g == 0 and g * blk_bytes <= cap] or [1])


DST_TILES = 8  # fp32 Dst, full sync: 8 32x32 tiles
PAIR_CYC_MVMUL = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}


# Activation senders per band. A sender reads its chunks (DRAM pages) and multicasts them into the band's rectangles
# (one crossing the DRAM column, or one per side: crossing is legal, MEAS_dm s7); several senders share that work by
# chunk ownership. One sender is best for P <= 2 with 32-row tiles (a second one's multicast contends with the first),
# two with 8/16-row tiles (the sender is then page-issue bound; the ~70 cycles per page once quoted here was 32-34 +
# flush, MEAS_dm s17.2b / s18.1), four for P >= 3 and for an L1-interleaved input (one read per tile).
# A ring (the slice does not fit L1) uses one sender: 2 measured no faster (N9, exabox 234315b, k16k M=64 L1 forced
# P2c1k1: 50.93 vs 51.85 us; DESIGN.md 2.18 / 3).
RING_SENDERS = 1


def act_senders(P, th, resident, l1_par, nchunk, nmembers):
    s_max = S_MAX if l1_par else ((2 if th < 32 else 1) if P <= 2 else S_MAX)
    return min(s_max, nchunk, nmembers, S_MAX if resident else RING_SENDERS)


# Activation sender placement. A path-reserved multicast travels from its sender to the rectangle's start corner on
# its NoC (NoC0: NW, the smallest x and y; NoC1: SE, the largest), then fans out over the rectangle. From the start
# corner a 16 KB packet costs 256 + 14 + 16.06 x span cycles and concurrent senders do not interfere; from the far
# corner the reservation runs around the whole 17 x 12 torus (705-730 cycles whatever the rectangle) and two such
# senders at once take 2.05-2.3x each (MEAS_dm s3, s9A). AMM_ACT_CORNER=start: each activation group's senders are
# its members with the shortest NoC route to the start corners of the rectangles they multicast to (the start corner
# itself first: a band rectangle's corners are members on the recorded layouts; the default, see act_corner); far
# (the old default): the order the callers pass (members by row, west and east interleaved: the first sender at the NW
# corner).
NOC_GRID = (17, 12)  # Blackhole NoC torus (translated coordinates keep the physical order, so the start corner is exact)


def act_corner():
    # default "start": measured 4-48 % faster on every NoC1-activation plan, never slower beyond 0.3 % over 70+ points
    # (W1, exabox p03t06, 2026-11-17; k16k M=64 DRAM 64.6 -> 50.8 us, router L1 decode 14.3 -> 9.3)
    return os.environ.get("AMM_ACT_CORNER", "start")


NSEM5 = SEM_AV0 + S_MAX + 1  # semaphores of a BANDS program (the K-split partial-arrival one is SEM_AV0 + S_MAX)


def mc_route_hops(src, rect_noc0, noc1):
    """Hops from src (NoC0 x, y) to the start corner of rect_noc0 = (x0, y0, x1, y1) on NoC1 (-x, -y) or NoC0."""
    gx, gy = NOC_GRID
    x0, y0, x1, y1 = rect_noc0
    if noc1:
        return (src[0] - x1) % gx + (src[1] - y1) % gy
    return (x0 - src[0]) % gx + (y0 - src[1]) % gy


def mc_rect_args(rects, sender, noc1):
    """A sender's multicast rectangles -> ([x_start, y_start, x_end, y_end, ndst] per rectangle, count), NoC1 order
    (end corner first) when noc1. ndst excludes the sender. A rectangle that holds only the sender itself (ndst = 0) is
    left out: a non-loopback multicast needs at least one destination other than self (tt-metal's
    noc_async_write_multicast contract), and one to a rectangle of only the source hung the die (F3, 2026-11-24: the fused
    MLP's fn phase A, BANDS P1 c2 "aside", a side group of one member). Nothing is lost: there is no one to send to."""
    out, n = [], 0
    for r in rects:
        nd = len(r["cores"]) - (1 if sender in r["cores"] else 0)
        if nd == 0:
            continue
        x0, y0, x1, y1 = r["noc0"]
        out += ([x1, y1, x0, y0] if noc1 else [x0, y0, x1, y1]) + [nd]
        n += 1
    return out, n


def start_corner_order(co, order, rects, noc1):
    """`order` (candidate senders, in the caller's preference) re-ranked by their summed route to the start corners
    of `rects` when AMM_ACT_CORNER=start; unchanged otherwise."""
    if act_corner() != "start":
        return order
    rank = {c: i for i, c in enumerate(order)}
    cost = lambda c: sum(mc_route_hops(co[c][:2], r["noc0"], noc1) for r in rects)
    return sorted(order, key=lambda c: (cost(c), rank[c]))


def out_wvc_defines(out, noc_a):
    """BSM2: a DRAM output written on NoC1 puts banks 4-7 (the NoC1 doors at x = 9) on static VC 3 (astream_out.cpp
    AMM_OUT_WVC, as amm_out_r1.h, DESIGN.md 2.18 N15 / BSM2): a door row's two doors then do not block each other's
    pages on the row's westbound links. NoC0 writes keep one VC."""
    dram = out.memory_config().buffer_type == ttnn.BufferType.DRAM
    return [("AMM_OUT_WVC", "1")] if dram and noc_a == ttnn.NOC.NOC_1 else []


def half_defines(a, th):
    """F1 (item 3): a 32-row-tile input planned in 16-row units (M <= 16): the activation senders read faces 0-1 of each
    2 KB page (1 KB, byte-identical to a 16x32 tile) and the writer puts each 16-row result tile into faces 0-1 of its
    32-row output tile (astream_out.cpp ROWS_HALF), and zeros into its rows 16-31 (ROWS_HALF_ZERO)."""
    return [("ROWS_HALF", "1"), ("ROWS_HALF_ZERO", "1")] if th == 16 and a.tile.tile_shape[0] == 32 else []


class AutoMatmulWeight:
    """A [K, N] weight converted to the strip layout on one device, plus the planner and program builders.
    Built by ttnn.experimental.automatmul.prepare_weight; call through ttnn.experimental.automatmul.matmul."""

    # Per call (set by automatmul.matmul, like cb_room): the fused activation key (_hw.act_key) or None. Plans and
    # programs are cached per key; the cost models add its SFPU cycles per output tile.
    act = None
    # Per call: the output dtype ("bf16" | "fp32" | "bf8" | "bf4", matmul(..., dtype=)) and the activation's dtype
    # (idt, the input tensor's; NAT); plans and programs are cached per (act, odt, half32, idt).
    odt = "bf16"
    # ISR-7: the compute's Dst format (C++ WeightLayout::dst_fp32): False when the caller's compute_kernel_config asks
    # for fp32_dest_acc_en=False (a bf16 Dst and bf16 partials for a bf16 output, _hw.dst_fp32); a copy of the weight
    dst_fp32 = True
    idt = "bf16"
    # A paired weight (prepare_weight(..., swiglu=True)): its columns are gate / up tile pairs [g0 u0 g1 u1 ...], every
    # strip holds whole pairs (even widths), and activation="swiglu" packs silu(g) * u, N / 2 columns. n_half: the
    # logical width of gate (and up).
    pairs = False
    n_half = None
    # Per call (set by automatmul.matmul): True when a 32-row-tile input is planned as its th = 16 view (F1 item 3,
    # half_defines). The output phase then writes two packets per tile (rows 0-15, then MEM_ZEROS into rows 16-31),
    # which _cost_bands prices (N2 hook c); plans and programs are cached per value (it is part of epi).
    half32 = False

    @property
    def epi(self):
        """The epilogue part of every plan / program cache key (half32: the th = 16 view's zero-row writes)."""
        return (self.act, self.odt, self.half32, self.idt)

    def _widths(self, Nt):
        return pair_widths(Nt) if self.pairs else strip_widths(Nt)

    def out_N(self):
        """Logical output width of this call (SwiGLU: the gate width)."""
        return self.n_half if is_pair(self.act) else self.N

    def out_Nt(self):
        """Output width in tiles of this call (SwiGLU: one tile per pair)."""
        return self.Nt // 2 if is_pair(self.act) else self.Nt

    def out_dtype(self):
        return odt_ttnn(self.odt)
    # In-place DRAM-interleaved weight (layout "interleaved"): Wb = Nt / 8, the writers' output-column permutation
    # (computed column b * Wb + j is output column b + 8 j); 0 for every other layout.
    out_perm = 0

    def k_order(self):
        """Strip K-row order: natural. (The bank-major order of prepare_weight(k_order="bank_major"), opt-in for small
        weights with a DRAM-interleaved decode activation, was removed with the option: DESIGN.md 3. kt8 / kr stay 0
        until the IN1_KPERM / kt8 kernel paths go with SWITCHES.md steps 2-3.)"""
        self.kt8, self.kr = 0, 0
        return list(range(self.Kt))

    def __init__(self, device, w_t, *, wdtype=ttnn.bfloat8_b, fidelity="LoFi", layout="strips", pairs=False,
                 n_half=None):
        """w_t: torch [K, N], or on a mesh a list with one [K, N] tensor per device (same shape on every device), or an
        existing ttnn weight (layout="dram_sharded": [1, 1, K, N] WIDTH_SHARDED over the 8 DRAM banks, tt-metal's
        DRAM-sharded weight, bank b holding columns [b*Wb, (b+1)*Wb) row-major, its 4 strips read row by row; or DRAM
        interleaved). A torch weight goes into the strip layout (8 channels x 4 contiguous K-major strips).
        pairs: w_t's columns are gate / up tile pairs (prepare_weight(..., swiglu=True) builds them; N a multiple of
        64); every strip then holds whole pairs. n_half: the logical gate width."""
        self.device = device
        self.pairs = bool(pairs)
        self.n_half = n_half
        self.layout_kind = layout
        import torch

        if isinstance(w_t, ttnn.Tensor):
            if w_t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
                self._wrap_interleaved(device, w_t, fidelity)
            else:
                self._wrap_dram_sharded(device, w_t, fidelity)
            return

        from ._hw import num_devices

        nd = num_devices(device)
        per_dev = list(w_t) if isinstance(w_t, (list, tuple)) else [w_t] * nd
        if len(per_dev) != nd or any(t.shape != per_dev[0].shape for t in per_dev):
            raise ValueError(f"need {nd} weights of one shape, got {[tuple(t.shape) for t in per_dev]}")
        self.num_devices = nd
        w_t = per_dev[0]
        K, N = w_t.shape
        assert K % 32 == 0, "K must be a multiple of 32"
        self.K, self.N, self.Kt, self.Nt = K, N, K // 32, math.ceil(N / 32)
        self.wdtype, self.fidelity, self.tb = wdtype, fidelity, TB[wdtype]
        if self.pairs and (N % 64 or self.n_half is None):
            raise ValueError(f"a paired weight needs N = 2 x whole tiles of gate / up columns, got N = {N}")
        self.layout_kind = "strips"
        widths = self._widths(self.Nt)
        # columns go to strips bank-interleaved (strip j of bank 0, of bank 1, ..., then j + 1): a run of adjacent
        # columns (one 2D core column's N range) then spans several banks instead of crowding one
        c0s, c0 = {}, 0
        for j in range(STRIPS_PER_BANK):
            for b in range(NUM_BANKS):
                c0s[(b, j)] = c0
                c0 += widths[b][j]
        assert c0 == self.Nt
        self.strips, bank_tiles = [], []
        for b in range(NUM_BANKS):
            off = 0
            for j in range(STRIPS_PER_BANK):
                w = widths[b][j]
                self.strips.append(Strip(b, j, w, c0s[(b, j)], off))
                off += w * self.Kt
            bank_tiles.append(off)
        T = max(bank_tiles)
        order = self.k_order()

        def to_strips(wt):
            Wp = torch.zeros(K, self.Nt * 32, dtype=wt.dtype)
            Wp[:, :N] = wt
            tiles = Wp.reshape(self.Kt, 32, self.Nt, 32).permute(0, 2, 1, 3)  # [Kt, Nt, 32, 32]
            tiles = tiles[order]  # strip row order
            shards = torch.zeros(NUM_BANKS, T, 32, 32, dtype=wt.dtype)
            for s in self.strips:
                if s.w:
                    shards[s.bank, s.off_tiles : s.off_tiles + s.w * self.Kt] = tiles[:, s.c0 : s.c0 + s.w].reshape(
                        -1, 32, 32
                    )
            return shards.reshape(1, 1, NUM_BANKS * T * 32, 32)

        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(NUM_BANKS - 1, 0))})
        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(grid, (T * 32, 32), ttnn.ShardOrientation.ROW_MAJOR),
        )
        if nd == 1:
            self.W = ttnn.from_torch(
                to_strips(w_t), dtype=wdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
            )
        else:
            same = all(t is per_dev[0] for t in per_dev)
            host = to_strips(w_t) if same else torch.cat([to_strips(t) for t in per_dev], dim=0)
            mapper = ttnn.ReplicateTensorToMesh(device) if same else ttnn.ShardTensorToMesh(device, dim=0)
            self.W = ttnn.from_torch(
                host, dtype=wdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc, mesh_mapper=mapper
            )
        self.weight_bytes = self.Kt * self.Nt * self.tb
        self.bank_bytes_max = max(bank_tiles) * self.tb
        self._finish_init(device)

    # ------------------------------------------------------------------ tt-metal's DRAM-sharded weight
    def _sharded_strips(self, Wb):
        """Bank b holds columns [b*Wb, (b+1)*Wb) (N padded to 8*Wb); 4 strips per bank (strip_widths of 8*Wb gives
        each bank exactly Wb columns, in order); strip rows are Wb tiles apart."""
        widths = self._widths(NUM_BANKS * Wb)
        self.strips, c0 = [], 0
        for b in range(NUM_BANKS):
            for j in range(STRIPS_PER_BANK):
                w = widths[b][j]
                live = w if c0 < self.Nt else 0  # strips wholly in the N padding are not computed
                self.strips.append(Strip(b, j, live, c0, c0 - b * Wb, Wb * self.tb))
                c0 += w
        self.kt8, self.kr = 0, 0  # a standard layout: K rows in natural order
        self.weight_bytes = self.Kt * self.Nt * self.tb
        self.bank_bytes_max = Wb * self.Kt * self.tb

    def _wrap_dram_sharded(self, device, t, fidelity):
        """Use an existing ttnn DRAM-sharded weight [1, 1, K, N] (8 shards of [K, Wb * 32], 8 Wb * 32 >= N) as is: no
        conversion, no copy. An uneven last shard (N not a multiple of the shard width, e.g. N 3584 in shards of 480) is
        the same bank layout: tt-metal keeps every shard [Kt, Wb] tiles row-major and leaves the columns past N as
        holes (buffer.cpp generate_buffer_page_mapping: core page x * Wb + y, PADDING where the tensor ends), so tile
        (k, c) of bank b sits at bank page k * Wb + c - b * Wb for every bank. The strips past N are not computed and
        the output writers stop at Nt (as for a weight padded to 8 equal shards)."""
        mc = t.memory_config()
        if mc.memory_layout != ttnn.TensorMemoryLayout.WIDTH_SHARDED or mc.buffer_type != ttnn.BufferType.DRAM:
            raise ValueError("a device weight must be WIDTH_SHARDED in DRAM (tt-metal's DRAM-sharded weight)")
        K, Np = t.padded_shape[-2], t.padded_shape[-1]
        shard_w = mc.shard_spec.shape[1]
        if shard_w * NUM_BANKS < Np or shard_w % 32 or mc.shard_spec.shape[0] != K:
            raise ValueError(f"expected 8 shards of [K, Wb*32] covering N = {Np}, got shard {mc.shard_spec.shape}")
        if t.dtype not in TB or t.layout != ttnn.TILE_LAYOUT or list(t.tile.tile_shape) != [32, 32]:
            raise ValueError("weight must be bfloat16 / bfloat8_b / bfloat4_b in TILE layout with 32x32 tiles")
        if any(d != 1 for d in list(t.padded_shape)[:-2]):  # FIX-6 (2026-11-27): as _wrap_interleaved
            raise ValueError(f"weight must be [1, 1, K, N] or [K, N], got {list(t.shape)}")
        from ._hw import num_devices

        self.num_devices = num_devices(device)
        self.K, self.N, self.Kt, self.Nt = K, t.shape[-1], K // 32, math.ceil(t.shape[-1] / 32)
        self.wdtype, self.fidelity, self.tb = t.dtype, fidelity, TB[t.dtype]
        self._sharded_strips(shard_w // 32)
        self.W = t
        self._finish_init(device)

    def _wrap_interleaved(self, device, t, fidelity):
        """Use an existing ttnn DRAM-interleaved weight [1, 1, K, N] (or [K, N]) as is: no conversion, no copy.
        Tile (k, n) is interleaved page p = k * Nt + n, in bank p % 8 at bank offset (p // 8) * page bytes
        (tt-metal Buffer::page_address; the kernels' TensorAccessor). With Nt % 8 == 0 every tile of column n sits in
        bank n % 8, and bank b's columns n = b + 8 j occupy bank pages k * Nt / 8 + j: bank b holds a row-major
        [Kt, Wb] array (Wb = Nt / 8) of the columns b, b + 8, b + 16, ..., exactly tt-metal's DRAM-sharded weight up to
        the column permutation sharded column b * Wb + j <-> tensor column b + 8 j. The strips are the DRAM-sharded
        ones (_sharded_strips); the programs compute in that bank-major column order and the output writers put
        computed column c at output column (c % Wb) * 8 + c // Wb (AMM_OUT_PERM_WB)."""
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM:
            raise ValueError("an interleaved device weight must be in DRAM")
        if t.dtype not in TB or t.layout != ttnn.TILE_LAYOUT or list(t.tile.tile_shape) != [32, 32]:
            raise ValueError("weight must be bfloat16 / bfloat8_b / bfloat4_b in TILE layout with 32x32 tiles")
        if any(d != 1 for d in list(t.padded_shape)[:-2]):
            raise ValueError(f"weight must be [1, 1, K, N] or [K, N], got {list(t.shape)}")
        K, Np = t.padded_shape[-2], t.padded_shape[-1]
        Nt = Np // 32
        if Nt % NUM_BANKS:
            raise ValueError(
                f"a DRAM-interleaved weight is read in place only when its N tiles are a multiple of {NUM_BANKS} "
                f"(N = {t.shape[-1]}: {Nt} tiles): otherwise a column's tiles move between DRAM banks from one K row "
                "to the next and no strip read covers them. Convert it once with "
                "ttnn.experimental.automatmul.prepare_weight(device, w) (a copy in the strip layout, same bytes), or "
                "pad N to a multiple of 256.")
        from ._hw import num_devices

        self.num_devices = num_devices(device)
        self.K, self.N, self.Kt, self.Nt = K, t.shape[-1], K // 32, Nt
        self.wdtype, self.fidelity, self.tb = t.dtype, fidelity, TB[t.dtype]
        self.layout_kind = "interleaved"
        self._sharded_strips(Nt // NUM_BANKS)
        self.out_perm = Nt // NUM_BANKS
        self.W = t
        self._finish_init(device)

    def _finish_init(self, device):
        self.co = probe_coords(device)
        self.g = device.compute_with_storage_grid_size()
        self.readers = endpoint_row_readers(device, STRIPS_PER_BANK)
        self.G = [s for s in self.strips if s.w]
        self.inv0 = {v[:2]: c for c, v in self.co.items()}
        self._layouts = {}
        self._plans = {}
        self._progs = {}
        self._variants = {}
        self.last_info = None
        self.cb_room = None  # L1 left for CBs below the caller's L1 tensors (None: all of it), set per call
        self.out_geo = None  # ISR-5: an L1-sharded output's (mh, kw, ncol, shard cores), set per call (_l1s.matmul)

    def perm_defines(self):
        """Output writers' defines: the column permutation of an in-place DRAM-interleaved weight."""
        return [("AMM_OUT_PERM_WB", str(self.out_perm))] if self.out_perm else []

    def pair_defines(self):
        """Output writers' defines: SwiGLU writes one output tile per gate / up pair (astream_out / l1s_astream)."""
        return [("AMM_OUT_PAIR", "1")] if is_pair(self.act) else []

    def cb_budget5(self, l1b=None):
        """CB bytes BANDS may use: the full budget, or l1b KB (a priced variant's smaller budget), within the room."""
        b = L1_BUDGET5 if l1b is None else min(L1_BUDGET5, l1b * 1024)
        return b if self.cb_room is None else min(b, self.cb_room)

    def _build5(self, M, P, th, cs, ks, in_l1, out_l1, v):
        """_cost_bands.build for one variant; its "l1b" key (smaller CB budget) reaches shape5 through self._l1b."""
        self._l1b = v.get("l1b")
        try:
            pl = _cost_bands.build(self, M, P, th, cs, ks, in_l1, out_l1, **{k: x for k, x in v.items() if k != "l1b"})
        finally:
            self._l1b = None
        # GRD: a candidate whose activation broadcasts can refuse each other's path reservation >= 2 hops out (K6) is
        # dropped before pricing (DESIGN.md §1.2 K6)
        return pl if _guards.bands_ok(self, pl) else None

    def cb_budget2d(self):
        return L1_CB_BUDGET_2D if self.cb_room is None else min(L1_CB_BUDGET_2D, self.cb_room)

    @staticmethod
    def _tile_h(M):
        return 8 if M <= 8 else (16 if M <= 16 else 32)

    # ------------------------------------------------------------------ geometry
    def _rd_cost(self, bank, core):
        """NoC0 response hops from the channel's endpoint to the core (east first, then south; 17 x 12 torus)."""
        cx, cy = self.co[core][:2]
        best = None
        for ex, ey in [EP_NOC0[bank]]:
            d = (cx - ex) % 17 + (cy - ey) % 12
            if best is None or d < best[0]:
                best = (d, (ex, ey))
        return best

    def strip_set(self, cs):
        """The strips as computed: cs = 1 one core per strip; cs > 1 each strip's columns split over cs cores, each
        reading its column slice row by row (row stride = the strip width). None if a split gives > 2 widths."""
        if cs == 1:
            return self.G
        out = []
        u = 2 if self.pairs else 1  # a paired weight splits in whole gate / up pairs
        for s in self.G:
            a = 0
            for i in range(cs):
                w = u * (s.w // u // cs + (1 if i < s.w // u % cs else 0))
                if w:
                    out.append(Strip(s.bank, s.j, w, s.c0 + a, s.off_tiles + a, s.row_stride or s.w * self.tb))
                a += w
        return out if len({s.w for s in out}) <= 2 else None

    def layout(self, P, cs=1, compact=None):
        """-> dict(bands=[rows], groups=[dict(strip, cores[P], reader i, ep)], h) or None if P bands do not fit.
        compact (P = 1, cs = 1 only): the decode strip cores in one compact block (see compact_allowed); None = the
        debug hook COMPACT, else the spread layout. The planner prices both (variants())."""
        compact = bool(compact if compact is not None else _debug.get("COMPACT") == "1")
        compact = compact and P == 1 and cs == 1 and self.compact_allowed()
        key = (P, cs, compact)
        if key in self._layouts:
            return self._layouts[key]
        G = self.strip_set(cs)
        gy, gx = self.g.y, self.g.x
        h = gy // P
        if G is None or h * gx < len(G) or h == 0:
            self._layouts[key] = None
            return None
        best = None
        if P == 1 and cs == 1:
            # decode: tt-metal's optimal worker per bank + the next cores east, same NoC row (responses travel
            # only along that row)
            rd = {(b, j): (x, y) for x, y, b, j in self.readers}
            if compact:
                # all strip cores in one compact block west of the middle DRAM column: one multicast rectangle with no
                # idle cores, at the cost of longer weight-read paths (see compact_decode)
                west = sorted({x for x in range(gx) if self.co[(x, 0)][0] < 9})
                cols = west[-COMPACT_COLS:]
                cores_c = [(x, y) for y in range(gy) for x in cols][: len(G)]
                rd = {(st.bank, st.j): c for st, c in zip(sorted(G, key=lambda s: (s.bank, s.j)), cores_c)}
            groups = [
                dict(
                    strip=st,
                    cores=[rd[(st.bank, st.j)]],
                    reader=0,
                    ep=self._rd_cost(st.bank, rd[(st.bank, st.j)])[1],
                    slot=rd[(st.bank, st.j)],
                )
                for st in sorted(G, key=lambda s: (s.j, s.bank))
            ]
            total = sum(self._rd_cost(g["strip"].bank, g["cores"][0])[0] for g in groups)
            best = (total, dict(bands=[list(range(gy))], groups=groups, h=gy, cost=total))
        for o in range(0, gy - P * h + 1) if best is None else []:
            starts = [o + i * h for i in range(P)]
            free = {(x, ly) for x in range(gx) for ly in range(h)}
            groups, total = [], 0
            # strips of the channel with the fewest good slots first: interleave banks, widest first
            order = sorted(G, key=lambda s: (s.j, s.bank))
            for st in order:
                cand = None
                for x, ly in free:
                    cores = [(x, s0 + ly) for s0 in starts]
                    for i, c in enumerate(cores):
                        d, ep = self._rd_cost(st.bank, c)
                        key = (d, ly, x)
                        if cand is None or key < cand[0]:
                            cand = (key, (x, ly), cores, i, ep)
                (d, _, _), slot, cores, i, ep = cand
                free.discard(slot)
                total += d
                groups.append(dict(strip=st, cores=cores, reader=i, ep=ep, slot=slot))
            if best is None or total < best[0]:
                best = (total, dict(bands=[list(range(s0, s0 + h)) for s0 in starts], groups=groups, h=h, cost=total))
        lay = best[1]
        # per band: west / east rectangles over the band rows (all workers), sender = first member in the west rect
        lay["rects"] = []
        for bi, rows in enumerate(lay["bands"]):
            members = {g["cores"][bi] for g in lay["groups"]}
            rects = []
            for side in (0, 1):
                part = [(x, y) for y in rows for x in range(gx) if (self.co[(x, y)][0] >= 9) == bool(side)]
                mine = set(part) & members
                if not part or not mine:
                    continue
                # the multicast rectangle covers this side's members only (every core inside it joins the program)
                box = mine
                xs = [self.co[c][0] for c in box]
                ys = [self.co[c][1] for c in box]
                box = [(x, y) for x in range(min(xs), max(xs) + 1) for y in range(min(ys), max(ys) + 1)]
                assert all(b in self.inv0 for b in box), ("band rectangle has non-workers", bi, side)
                rects.append(dict(noc0=(min(xs), min(ys), max(xs), max(ys)), cores=[self.inv0[b] for b in box]))
            sender = min(members & set(rects[0]["cores"]), key=lambda c: (c[1], c[0]))
            lay["rects"].append(dict(rects=rects, sender=sender, members=members))
        self._layouts[key] = lay
        return lay

    # ------------------------------------------------------------------ shapes and cost
    def shape5(self, M, P, th=None, cs=1, ks=1, l1b=None):
        """-> dict of block geometry for BANDS(P), or None if it cannot fit L1. th: activation tile height (8, 16 or
        32; None = the smallest that holds M at P = 1). cs: cores per strip (column split). ks: K split (P = 1 only):
        ks bands, band g computes K positions [g Kt/ks, (g+1) Kt/ks) of every strip and band 0 adds the fp32 partials."""
        if ks > 1 and (P != 1 or self.Kt % ks):
            return None
        lay = self.layout(ks if ks > 1 else P, cs)
        if lay is None:
            return None
        budget = self.cb_budget5(l1b if l1b is not None else getattr(self, "_l1b", None))
        # Above L1_BUDGET5_SMALL the extra room only deepens or makes resident the activation ring; the weight ring
        # keeps the depth the small budget gives unless the activation becomes resident too. Measured (K1, TTOP
        # p02t03, 2026-11-24): a resident activation -5..-14 % (k16k M=64 48.6 -> 44.4 us, attn_70b_tp4 M=128 59.0 ->
        # 56.0, sq4k M=128 47.7 -> 43.0); a resident weight next to a ring activation +4..+10 % (ff2_8b M=128 P2
        # pinned 89.8 -> 93.8, ff1_8b M=256 173.9 -> 192.0): DESIGN.md §2.3 "Rings".
        d_small = None
        if budget > L1_BUDGET5_SMALL:
            s0 = self.shape5(M, P, th, cs, ks, l1b=L1_BUDGET5_SMALL // 1024)
            d_small = s0["D"] if s0 is not None else None
        G = self.strip_set(cs)
        if th is None:
            th = self._tile_h(M) if P == 1 else 32
        elif P > 1 and th != 32:
            return None
        if th == 8 and (ks > 1 or math.ceil(M / th) * max(s.w for s in G) > 8):
            th = 16  # spill path: fp32 partials on 8-row tiles are not supported (an 8-row input then drops the plan)
        Mt = math.ceil(M / th)
        if P > Mt:
            return None
        m_r = math.ceil(Mt / P)
        act_tb = dt_tile_bytes(self.idt, th)  # the activation's dtype (NAT)
        wmax = max(s.w for s in G)
        Kt = self.Kt // ks
        # K-block: largest divisor of Kt with a weight block <= 16 KB (one DRAM request) and an activation block <= 32 KB
        kb = max([d for d in divisors(Kt) if d * wmax * self.tb <= 16384 and d * m_r * act_tb <= 32768] or [1])
        NB = Kt // kb
        spill = m_r * wmax > 8 or ks > 1  # a K split reduces fp32 partials: always the spill (L1 partial) path
        out_b = int(m_r * wmax * th * 64 * out_scale(self.act, self.odt))  # cb_out: SwiGLU halves it, fp32 doubles
        part_b = m_r * wmax * th * 32 * 4 if spill else th * 32 * 4
        w_res_b = NB * kb * wmax * self.tb
        a_res_b = NB * kb * m_r * act_tb
        fixed = out_b + part_b + (ks - 1) * m_r * wmax * th * 32 * 4  # + the received partials (band 0)
        best = None
        for D in [NB] + [d for d in (8, 6, 4, 3) if d < NB]:  # resident: no ring, any NB
            for Da in [NB] + [d for d in (8, 6, 4, 3) if d < NB]:
                need = fixed + min(D, NB) * kb * wmax * self.tb + min(Da, NB) * kb * m_r * act_tb
                if need <= budget and (d_small is None or min(D, NB) == d_small or Da >= NB or WRES):
                    key = (D >= NB and Da >= NB, D, Da)
                    if best is None or key > best[0]:
                        best = (key, D, Da, need)
        if best is None:
            return None
        _, D, Da, need = best
        # compute steps (spill): KCB stream blocks of ~16-32 K rows per pack; the ring must hold KCB + 1 blocks
        KCB = 1
        if spill:
            for c in divisors(NB):
                # a ring's consumer window (KCB blocks) must never straddle the ring end: the unpacker reads a
                # window linearly from its read pointer, so the ring depth must be a multiple of KCB (CB contract)
                if (
                    c * kb <= 32
                    and (D >= NB or (c + 1 <= D and D % c == 0))
                    and (Da >= NB or (c + 1 <= Da and Da % c == 0))
                ):
                    KCB = max(KCB, c)
        return dict(
            th=th,
            Mt=Mt,
            m_r=m_r,
            act_tb=act_tb,
            kb=kb,
            NB=NB,
            D=min(D, NB),
            Da=min(Da, NB),
            spill=spill,
            KCB=KCB,
            l1=need,
            w_res=D >= NB,
            a_res=Da >= NB,
            wmax=wmax,
            ks=ks,
            Kt=Kt,
        )

    @staticmethod
    def _io(io):
        """'dram' | 'l1' | (input in L1, output in L1) -> (in_l1, out_l1)."""
        if isinstance(io, str):
            if io not in ("dram", "l1"):
                raise ValueError(f"io must be 'dram', 'l1' or (in_l1, out_l1), got {io!r}")
            return (io == "l1", io == "l1")
        return (bool(io[0]), bool(io[1]))

    def variants(self, P, cs=1, ks=1, M=None, th=None):
        """The program5 variants of one band structure, each priced by the model (estimate5):
          swap     NoC0 to the activation, NoC1 to the weight (else the reverse)
          act      "onerect": one activation sender group per band multicasting one rectangle across the DRAM column;
                   "aside": one group per side rectangle, both multicasting at once (MEAS_dm s7: 540-608 cycles per
                   16 KB chunk vs 666-740 crossing, 1101-1275 for west-then-east from one sender)
          compact  (P = 1, cs = 1, ks = 1) the strip cores in one compact block instead of next to their banks
        Debug hooks (_debug): NOCSWAP=0/1, ASIDE=0/1, COMPACT=0/1; env AMM_ONERECT=0 (one sender, the two side
        rectangles in turn, instead of the crossing rectangle)."""
        dbg = _debug.get
        swaps = [dbg("NOCSWAP") == "1"] if dbg("NOCSWAP") in ("0", "1") else [False, True]
        can_c = P == 1 and cs == 1 and ks == 1 and self.compact_allowed()
        if dbg("COMPACT") in ("0", "1"):
            compacts = [dbg("COMPACT") == "1" and can_c]
        else:
            compacts = [False, True] if can_c else [False]
        one = "split" if os.environ.get("AMM_ONERECT") == "0" else "onerect"
        acts = ["aside"] if dbg("ASIDE") == "1" else ([one] if dbg("ASIDE") == "0" else ["aside", one])
        out = []
        for comp in compacts:
            lay = self.layout(ks if ks > 1 else P, cs, compact=comp)
            if lay is None:
                continue
            multi = any(len(br["rects"]) > 1 for br in lay["rects"])
            for sw in swaps:
                for act in acts if multi else [one]:
                    out.append(dict(swap=sw, act=act, compact=comp))
        if M is None:
            return out
        return out + [dict(v, l1b=b // 1024) for b in self._small_budgets(M, P, th, cs, ks) for v in out]

    def l1b_tie(self, M, P, th, cs, ks):
        """Whether a model tie between BANDS(P, cs, ks)'s full-budget shape and its 900 KB twin goes to the twin: only
        when the full shape holds a resident weight (D >= NB) next to a ring activation (Da < NB), K1's measured loss
        (see _vpref)."""
        a = self.shape5(M, P, th, cs, ks)
        return a is None or (a["D"] >= a["NB"] and a["Da"] < a["NB"])

    def _small_budgets(self, M, P, th, cs, ks):
        """[L1_BUDGET5_SMALL] when it gives BANDS(P, cs, ks) at M another ring shape than the full budget (both are
        priced: a deeper or resident ring removes credit waits, but changes KCB and the sender count), else []."""
        if self.cb_budget5() <= L1_BUDGET5_SMALL or os.environ.get("AMM_BANDS_L1_PRICE", "1") == "0":
            return []
        a, b = self.shape5(M, P, th, cs, ks), self.shape5(M, P, th, cs, ks, l1b=L1_BUDGET5_SMALL // 1024)
        if b is None or a is None or (a["D"], a["Da"], a["KCB"]) == (b["D"], b["Da"], b["KCB"]):
            return []
        return [L1_BUDGET5_SMALL]

    def estimate5(self, M, P, th=None, cs=1, ks=1, io="dram", variant=None, bound=None):
        """BANDS(P, cs, ks) priced by the model (_cost_bands: program5 rebuilt and simulated engine by engine), the
        cheapest of its variants (or the given one). bound: skip variants that cannot beat it (-> None if none can).
        -> Plan (terms["variant"]: the variant program5 builds) or None."""
        in_l1, out_l1 = self._io(io)
        vkey = tuple(sorted(variant.items())) if variant else None
        key = (M, P, th, cs, ks, in_l1, out_l1, self.cb_room, vkey, self.epi,
               getattr(self, "out_geo", None) if out_l1 else None)
        if key in self._variants:
            r = self._variants[key]
            if r is None or bound is None or r.t_us < bound:
                return r
            return None
        sh = self.shape5(M, P, th, cs, ks)
        if sh is None:
            self._variants[key] = None
            return None
        cands = []
        for v in [variant] if variant else self.variants(P, cs, ks, M, th):
            pl = self._build5(M, P, th, cs, ks, in_l1, out_l1, v)
            if pl is not None:
                cands.append((_cost_bands.lower_bound(self, pl), v, pl))
        if not cands:
            self._variants[key] = None
            return None
        cands.sort(key=lambda c: c[0])
        lim = math.inf if bound is None else bound
        best = None
        for lb, v, pl in cands:
            if lb >= (best[0] * (1 + TIE) if best else lim):
                break
            t, det = _cost_bands.estimate_plan(self, pl)
            sf = self.l1b_tie(M, P, th, cs, ks) or (best is not None and wr_tie(det, v, best[1], best[2]))
            if best is None or t < best[0] / (1 + TIE) or (t <= best[0] * (1 + TIE) and _vpref(v, sf) > _vpref(best[2], sf)):
                best = (t, det, v)
        if best is None:
            return None  # nothing under the bound (not cached: a looser bound may find one)
        t, det, v = best
        terms = dict(variant=v, clk=round(det["clk"], 3), t_bank=round(det["t_bank"], 2), w_end=round(det["w_end"], 2),
                     act_end=round(det["act_end"], 2), comp_end=round(det["comp_end"], 2), end=round(det["end"], 2),
                     cores=det["cores"], S=det["S"], l1_kb=self.shape5(M, P, th, cs, ks, l1b=v.get("l1b"))["l1"] / 1024)
        p = Plan("BANDS", t, terms, sh["th"], sh["Mt"], 1, P, cs, ks)
        self._variants[key] = p
        return p

    # Path choice: every candidate (BANDS(P, cs, ks) and its variants, 2D configs and chunkings, ROWS) is priced by the
    # first-principles models (_cost_bands, _cost2d) for this M, tile height and I/O placement; the cheapest runs.
    # When no 2D config fits L1, M is split into chunks that run as consecutive programs.

    def plan2d(self, M, io="dram", bound=None):
        """M split into the fewest chunks that fit L1, times 1-4 N chunks (each re-reads the activation), every chunk's
        config and the split priced by the 2D model (_mm2d.plan_2d). Chunks run as consecutive programs.
        bound: only a plan faster than this (None if there is none; such a None is not cached)."""
        io = self._io(io)
        key = ("2D", M, io, self.cb_room, self.epi)
        if key in self._plans:
            p = self._plans[key]
            return p if (p is None or bound is None or p.t_us < bound) else None
        Mt = math.ceil(M / 32)
        r = plan_2d(Mt, self.Kt, self.Nt, self.fidelity, self.tb, grid=(self.g.x, self.g.y),
                    budget=self.cb_budget2d(), io=io, bound=bound, act_cyc=act_cycles(self.act), **self.epi_kw(),
                    **self.out_kw())
        if r is None and bound is not None:
            return None
        self._plans[key] = None if r is None else Plan("2D", r[0], dict(cfg=r[1][0], chunks=r[1]), 32, Mt, len(r[1]), 0)
        return self._plans[key]

    def out_kw(self):
        """ISR-7: the 2D output keys of every 2D plan (_cost2d.OUT_KW): the DRAM output's write routes need the die's
        columns and the output column permutation, and a caller's bf16 Dst its own contour and reload (dst16). INT: the
        native 2D route on sharded tensors (plan2d_sharded, NAT) takes them too, as C++ Planner::plan2d_kw does for
        every 2D plan."""
        from ._cost_bands import geometry
        from ._hw import dst_fp32
        return dict(out_px=tuple(geometry(self).phys_x[:self.g.x]), out_perm=int(getattr(self, "out_perm", 0) or 0),
                    dst16=not dst_fp32(self, self.odt))

    def plan2d_sharded(self, M, out_l1, in_mh, in_kw):
        """NAT: the 2D plan reading an L1-sharded input in place (shard [in_mh, in_kw] tiles; the tt in0 sender, its
        TensorAccessor addressing the shards; the senders sharing a shard share its core's NoC port:
        _cost2d.in0_shard_cap) and writing the output in place (sharded or interleaved, the writers' TensorAccessor).
        None where no 2D configuration fits."""
        io = (True, bool(out_l1), (in_mh, in_kw))
        key = ("2Dsh", M, io, self.cb_room, self.epi)
        if key not in self._plans:
            Mt = math.ceil(M / 32)
            r = plan_2d(Mt, self.Kt, self.Nt, self.fidelity, self.tb, grid=(self.g.x, self.g.y),
                        budget=self.cb_budget2d(), io=io, bound=None, act_cyc=act_cycles(self.act), in0s=("tt",),
                        **self.epi_kw(), **self.out_kw())
            self._plans[key] = None if r is None else Plan("2D", r[0], dict(cfg=r[1][0], chunks=r[1]), 32, Mt,
                                                           len(r[1]), 0)
        return self._plans[key]

    def epi_kw(self):
        """The 2D / 1D candidate filters and output pricing of this call's epilogue (_cost2d / _mode1d candidates):
        pair (SwiGLU: every core's columns and subblocks hold whole gate / up pairs), oscale (output bytes per
        computed tile vs bf16, _hw.out_scale) and ocb (output CB bytes per computed tile)."""
        osc = out_scale(self.act, self.odt)
        # atb: the activation's bytes per page (NAT: its dtype), passed only when not a bf16 tile
        atb = {} if self.idt == "bf16" else dict(atb=dt_tile_bytes(self.idt, 32))
        if not is_pair(self.act) and osc == 1.0:
            return atb
        return dict(pair=is_pair(self.act), oscale=osc, ocb=int(2048 * osc), **atb)

    def _plan_others(self, M, th, io, bound):
        """2D (bounded), 1D (bounded; M = 33-512, on by default since 2026-11-18, AMM_1D=0 leaves it out) and ROWS
        candidates for plan()."""
        from . import _rowsmode, _mode1d

        out = []
        p2 = self.plan2d(M, io, bound=bound if bound < math.inf else None)
        if p2:
            out.append(p2)
        if _mode1d.enabled() and th in (None, 32):
            b1 = min([bound] + [p.t_us for p in out])
            p1 = _mode1d.plan(self, M, io, bound=b1 if b1 < math.inf else None)
            if p1:
                out.append(p1)
        pr = _rowsmode.estimate(self, M, io) if th in (None, 32) else None
        if pr:
            out.append(pr)
        return out

    def tile_h_for(self, M, io="dram"):
        """Activation tile height the planner would pick for M with a free choice of input tiling (8, 16 or 32)."""
        p, _ = self.plan(M, th=None, io=io)
        return p.tile_h

    def plan(self, M, th=32, force=None, io="dram"):
        """-> (plan, candidates). th: tile height of the input tensor (32 = standard tiles; 8 / 16 = tiny tiles,
        M <= 16; None = free choice). force: None, "2D", "BANDS", "ROWS", "P<P>c<cs>k<ks>" or a band count P.
        io: "dram" | "l1" | (input in L1, output in L1). Computed once per (M, th, force, io, L1 room) and cached.
        Candidates that cannot beat the best found (the model's lower bound) are not priced and not listed."""
        from . import _mode1d

        io = self._io(io)
        key = (M, th, force, self.cb_room, io, self.epi, _debug.key(), getattr(self, "out_geo", None))
        if key in self._plans:
            return self._plans[key]
        if force == "1D":
            p = _mode1d.plan(self, M, io)
            if not p or th not in (None, 32):
                raise ValueError(f"no 1D config for M={M} (th={th})")
            self._plans[key] = (p, [p])
            return p, [p]
        if th not in (None, 8, 16, 32):
            raise ValueError(f"unsupported activation tile height {th}")
        if th in (8, 16) and M > 32:
            raise ValueError(f"M={M} with {th}-row tiles: use 32-row tiles above M=32")
        if force == "ROWS":
            from . import _rowsmode as _rows

            p = _rows.estimate(self, M, io)
            if not p or th not in (None, 32):
                raise ValueError(f"no ROWS config for M={M} (th={th})")
            self._plans[key] = (p, [p])
            return p, [p]
        if force == "2D":
            p = self.plan2d(M, io)
            if not p or th not in (None, 32):
                raise ValueError(f"no 2D config for M={M} (th={th})")
            self._plans[key] = (p, [p])
            return p, [p]
        cands = []
        Mt32 = math.ceil(M / 32)
        if isinstance(force, str) and re.fullmatch(r"P\d+c\d+k\d+", force):  # one exact BANDS variant (experiments)
            P_, cs_, ks_ = map(int, re.findall(r"\d+", force))
            p = self.estimate5(M, P_, th, cs_, ks_, io)
            if not p:
                raise ValueError(f"no BANDS {force} for M={M}")
            self._plans[key] = (p, [p])
            return p, [p]
        # BANDS: every (P, cs, ks) and variant, built and bounded first, then priced in order of the bound (branch and
        # bound: a candidate whose lower bound is not under the best time found is never simulated); 2D and ROWS after,
        # bounded by the best BANDS time
        in_l1, out_l1 = io
        jobs = []
        if force is not None or M <= BANDS_MAX_M:
            for P in range(1, self.g.y + 1):
                if force not in (None, "BANDS") and P != force:
                    continue
                # bands of ceil(Mt / P) rows; a P that does not divide the row tiles leaves the last band short (its
                # missing rows are neither read nor written), but every band needs at least one row
                if P > 1 and (P - 1) * -(-Mt32 // P) >= Mt32:
                    continue
                for cs in CS_CHOICES:
                    if cs > 1 and len(self.strip_set(cs) or ()) <= len(self.G):
                        # no strip is split (cs > every strip's width, or a paired weight whose strips are one gate / up
                        # pair: pairs stay whole): the same cores and bytes, read row by row in 2-tile requests that
                        # leave a reader with 8 in flight latency-bound (F3: small M=8 cs 2 5.2-5.3 us vs 2.8-3.6 at
                        # cs 1, priced alike; the rule _mlp._splits applies to the fused MLP's phases)
                        continue
                    for ks in ks_choices(self.Kt, self.g.y) if P == 1 else (1,):
                        sh = self.shape5(M, P, th, cs, ks)
                        if sh is None or (th is not None and sh["th"] != th):
                            continue
                        for v in self.variants(P, cs, ks, M, th):
                            pl = self._build5(M, P, th, cs, ks, in_l1, out_l1, v)
                            if pl is not None:
                                jobs.append((_cost_bands.lower_bound(self, pl), P, cs, ks, v, pl, sh))
        jobs.sort(key=lambda j: j[0])
        best, struct = math.inf, {}
        others = force is None and M > 32
        for i, (lb, P, cs, ks, v, pl, sh) in enumerate(jobs):
            if i == 1 and others:
                # after the most promising BANDS candidate: 2D and ROWS, whose times then bound the rest
                cands += self._plan_others(M, th, io, best)
                best = min([best] + [p.t_us for p in cands])
                others = False
            if lb >= best * (1 + TIE):
                break
            t, det = _cost_bands.estimate_plan(self, pl)
            cur = struct.get((P, cs, ks))
            sf = self.l1b_tie(M, P, th, cs, ks) or (cur is not None and wr_tie(det, v, cur[1], cur[2]))
            if cur is None or t < cur[0] / (1 + TIE) or (t <= cur[0] * (1 + TIE) and _vpref(v, sf) > _vpref(cur[2], sf)):
                struct[(P, cs, ks)] = (t, det, v, sh)
            best = min(best, t)
        for (P, cs, ks), (t, det, v, sh) in struct.items():
            terms = dict(variant=v, clk=round(det["clk"], 3), t_bank=round(det["t_bank"], 2),
                         w_end=round(det["w_end"], 2), act_end=round(det["act_end"], 2),
                         comp_end=round(det["comp_end"], 2), end=round(det["end"], 2), cores=det["cores"], S=det["S"],
                         l1_kb=self.shape5(M, P, th, cs, ks, l1b=v.get("l1b"))["l1"] / 1024)
            cands.append(Plan("BANDS", t, terms, sh["th"], sh["Mt"], 1, P, cs, ks))
        if others:
            cands += self._plan_others(M, th, io, best)
        if not cands:
            raise ValueError(f"no feasible plan for M={M} (input tile height {th})")
        pick = min(cands, key=lambda p: p.t_us)
        if force is None and M > 32 and pick.mode == "BANDS" and pick.ks == 1 and Mt32 <= self.g.y and self.Nt <= self.g.x:
            # Kept rule: 2D whenever its cores hold one output tile each (narrow N at M = 64). The BANDS model cannot
            # decide this case for M bands: it prices qsa_kv / shared_fused M=64 BANDS P2 at 9.2 (DRAM) / 7.8 us (L1 I/O)
            # where 9.3-9.9 / 12.2-13.6 were measured (REPORT_BANDS s11: L1-input swapped P2 at M=64 +56-73 %,
            # unexplained), against 2D's measured 8.8-9.1 / 8.3-8.9. Not for a K split (QKV: those plans are priced
            # within 7 % there: qsa_kv M=64 L1 k8 7.46 priced / 6.95 measured vs 2D 8.00, DRAM k8 7.84 / 7.79 vs 8.65).
            p2 = self.plan2d(M, io)
            c2 = p2.terms["cfg"] if p2 else None
            if c2 is not None and len(p2.terms["chunks"]) == 1 and c2["pcm"] == 1 and c2["pcn"] == 1:
                if p2 not in cands:
                    cands.append(p2)
                pick = p2
        self._plans[key] = (pick, cands)
        return self._plans[key]

    def width_rings(self, widths, D, NB, kb, spill, KCB0, Da=None):
        """Ring depth per strip width for one shared cb_in1 of kb * L tiles (L a multiple of every width): every width's
        ring is exactly Dw = L / w blocks, so pushes end on the ring end. Resident (D >= NB): Dw = NB. With spill, the
        consumer window (KCB blocks) must divide every Dw too, so KCB is re-chosen here (largest that works, <= KCB0's
        32 K-row limit). -> ({w: Dw}, KCB) or None.
        No common L within D * wmax (widths with a large LCM: the vocabulary head's 60 / 61 tiles need L = 3660, VOC
        2026-11-26): every width gets a ring of D slots of kb * wmax tiles (ring_slot), a narrower strip's block filling
        the front of its slot. Same L1 as the widest strip's ring, no DRAM padding; the LCM ring is kept wherever it
        exists (it gives the narrow width more slots in the same L1), so no plan that had one changes."""
        wmax = max(widths)
        if D >= NB:
            return {w: NB for w in widths}, KCB0
        kcbs = sorted([c for c in divisors(NB) if c * kb <= 32], reverse=True) if spill else [1]
        ok = lambda d, kcb: d < NB and d <= 15 and d >= (kcb + 1 if spill else 2) and d % kcb == 0
        for kcb in kcbs:
            if Da is not None and Da < NB and (Da % kcb or kcb + 1 > Da):
                continue  # the activation ring has the same consumer-window rule
            for L in range(D * wmax, 0, -1):
                if any(L % w for w in widths):
                    continue
                dw = {w: L // w for w in widths}
                if all(ok(d, kcb) for d in dw.values()):
                    return dw, kcb
        for kcb in kcbs:  # slot-padded ring: D slots of kb * wmax tiles for every width
            if Da is not None and Da < NB and (Da % kcb or kcb + 1 > Da):
                continue
            if ok(D, kcb):
                return {w: D for w in widths}, kcb
        return None

    @staticmethod
    def ring_slot(widths, Dw, kb, NB):
        """Tiles per weight ring slot when width_rings had to pad (a narrower strip's ring slots are kb * wmax tiles,
        its block of kb * w tiles at the front of each: kernels' AMM_WSLOT); 0 when every ring is exactly Dw blocks of
        its own width (an LCM ring, a resident strip or one width)."""
        wmax = max(widths)
        if Dw[wmax] >= NB or len({Dw[w] * w for w in widths}) == 1:
            return 0
        return kb * wmax

    def compact_allowed(self):
        """Whether the compact decode block exists: every strip core fits COMPACT_COLS NoC columns west of the middle
        DRAM column. Whether it runs is priced (variants()): one small multicast rectangle with no idle cores against
        every weight response travelling down the block's few columns (the model's busiest-link bound)."""
        west = [x for x in range(self.g.x) if self.co[(x, 0)][0] < 9]
        return len(self.G) <= COMPACT_COLS * self.g.y and len(west) >= COMPACT_COLS

    def act_binds(self, M, P=1, th=None, cs=1, ks=1, io="dram"):
        """Whether the priced best variant of BANDS(P, cs, ks) gives NoC0 to the activation (used by the L1-sharded
        GATHER program)."""
        p = self.estimate5(M, P, th, cs, ks, io)
        return bool(p and p.terms["variant"]["swap"])

    def swapped(self, M, P, th=None, cs=1, ks=1, io="dram", variant=None):
        """NoC0 to the activation: the debug hook NOCSWAP=0/1 forces it, else the variant's (the priced best when not
        given)."""
        env = _debug.get("NOCSWAP")
        if env in ("0", "1"):
            return env == "1"
        if variant is not None:
            return bool(variant["swap"])
        return self.act_binds(M, P, th, cs, ks, io)

    def noc_pair(self, M, P, th=None, cs=1, ks=1, io="dram", variant=None):
        """(activation kernel NoC, weight kernel NoC)."""
        swap = self.swapped(M, P, th, cs, ks, io, variant)
        return (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1) if swap else (ttnn.NOC.NOC_1, ttnn.NOC.NOC_0)

    def program5(self, M, P, a, out, th=None, cs=1, ks=1, variant=None):
        """variant: dict(swap, act, compact) from the plan (estimate5's priced best when None)."""
        if variant is None:
            io = (a.memory_config().buffer_type != ttnn.BufferType.DRAM, out.memory_config().buffer_type != ttnn.BufferType.DRAM)
            pv = self.estimate5(M, P, th, cs, ks, io)
            variant = pv.terms["variant"] if pv else dict(swap=False, act="onerect", compact=False)
        sh = self.shape5(M, P, th, cs, ks, l1b=variant.get("l1b"))
        noc_a, noc_w = self.noc_pair(M, P, th, cs, ks, variant=variant)
        lay = self.layout(ks if ks > 1 else P, cs, compact=variant["compact"])
        th, m_r, kb, NB, D, Da, act_tb = sh["th"], sh["m_r"], sh["kb"], sh["NB"], sh["D"], sh["Da"], sh["act_tb"]
        wmax = sh["wmax"]
        everyone_l = sorted(
            {c for br in lay["rects"] for r in br["rects"] for c in r["cores"]}
            | {c for g in lay["groups"] for c in g["cores"]}
        )
        # run on the logical bounding box: dispatch costs ~1.25 us per core range (guide DSP-2/3) while extra cores cost
        # ~nothing (empty program 1.03 -> 1.08 us from 1 to 110 cores, B5); the members' union is not one rectangle on
        # every die's harvesting (qb2-120-p03t06: 2 ranges per kernel, decode qsa_kv M=32 9.6 vs 7.8 us). Extra cores
        # get role 0 and exit at once.
        everyone_l = bbox_cores(everyone_l)
        everyone = rects_crs(everyone_l)
        td = ttnn.TileDescriptor(th, 32)
        cb_in0, cb_in1, cb_out, cb_part, cb_recv = 0, 1, 16, 24, 25
        member_w = {c: g["strip"].w for g in lay["groups"] for c in g["cores"]}
        widths = sorted(set(member_w.values()))
        assert len(widths) <= 2, widths
        pair = is_pair(self.act)
        assert not pair or all(x % 2 == 0 for x in widths), widths
        otb = out_tile_bytes(th, self.odt)
        # One cb_in1 and one compute binary for both strip widths (q, q+1): per-width ones split the program into
        # 28-39 core ranges whose dispatch (~1.25 us each) cost more than the decode kernel itself. The CB contract
        # (a push never straddles the ring end) then needs a ring of exactly Dw blocks for every width w: the CB holds
        # kb * L tiles with L a multiple of every width, Dw = L / w (runtime arg of the weight stream).
        wr = self.width_rings(widths, D, NB, kb, sh["spill"], sh["KCB"], Da)
        if wr is None:
            raise ValueError(f"no common weight ring for widths {widths} (D={D}, NB={NB})")
        Dw, KCB = wr
        in1_tiles = kb * max(Dw[w] * w for w in widths)
        wslot = self.ring_slot(widths, Dw, kb, NB)  # slot-padded ring (no common LCM ring): AMM_WSLOT in both kernels
        wslot_def = [("AMM_WSLOT", str(wslot))] if wslot else []
        d32 = dst_fp32(self, self.odt)  # ISR-7: the partials in the Dst's format (_hw.dst_fp32)
        ptb, pfmt = part_tile_bytes(th, d32), (ttnn.float32 if d32 else ttnn.bfloat16)
        cbs = [
            ttnn.CBDescriptor(
                total_size=Da * kb * m_r * act_tb,
                core_ranges=everyone,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=cb_in0, data_format=odt_ttnn(self.idt), page_size=act_tb,
                                            tile=td)
                ],
            ),
            ttnn.CBDescriptor(
                total_size=m_r * (wmax // 2 if pair else wmax) * otb,
                core_ranges=everyone,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=cb_out, data_format=self.out_dtype(), page_size=otb, tile=td)
                ],
            ),
            ttnn.CBDescriptor(
                total_size=(m_r * wmax if sh["spill"] else 1) * ptb,
                core_ranges=everyone,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=cb_part, data_format=pfmt, page_size=ptb, tile=td
                    )
                ],
            ),
            ttnn.CBDescriptor(
                total_size=in1_tiles * self.tb,
                core_ranges=everyone,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=cb_in1, data_format=self.wdtype, page_size=self.tb)
                ],
            ),
        ]
        if ks > 1:  # band 0 receives the other bands' fp32 partials here (same L1 address on every core)
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=(ks - 1) * m_r * wmax * ptb,
                    core_ranges=everyone,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(
                            buffer_index=cb_recv, data_format=pfmt, page_size=ptb, tile=td
                        )
                    ],
                )
            )
        cb_bytes = sum(c.total_size for c in cbs)
        assert cb_bytes <= self.cb_budget5(), f"CBs {cb_bytes / 1024:.0f} KB > budget"
        xy = lambda c: (self.co[c][0] << 16) | self.co[c][1]
        w_rt, a_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for x, y in everyone_l:
            w_rt[x][y] = [0] * 21
            a_rt[x][y] = [0] * 34
        waddr = self.W.buffer_address()
        member_of = {}
        slots = []  # (kernel index, x, y, arg index, 'a' | 'o'): tensor addresses, patched on program reuse
        # ISR (2026-12-04): the weight readers' static request VC per bank from the program's own request routes
        # (_cost_bands.door_vcs: no bank's requests queue behind another door's backlog on a shared VC; DESIGN 2.24)
        vcs = _cost_bands.door_vcs(self, [(rd, g["strip"].bank) for g in lay["groups"]
                                          for _bi, rd, _p in wstream_readers(g, ks)],
                                   1 if noc_w == ttnn.NOC.NOC_1 else 0)
        for g in lay["groups"]:
            st = g["strip"]
            rows = [st.w * self.tb, st.row_stride] if st.row_stride else [0, 0]
            wb = kb * st.w * self.tb
            Gw = chunk_blocks(NB, Dw[st.w], wb, 49152)
            vc = vcs[st.bank]
            # K split: every band's core reads its own K part of the strip (rows [g Kt/ks, (g+1) Kt/ks)); M bands:
            # one core per group reads the whole strip and forwards it to its partners
            for bi, rd, partners in wstream_readers(g, ks):
                row_b = st.row_stride or st.w * self.tb
                addr = waddr + st.off_tiles * self.tb + (bi * sh["Kt"] * row_b if ks > 1 else 0)
                src = [0, st.bank, addr]
                x, y = rd
                assert len(partners) <= WSTREAM_PARTNER_SLOTS  # estimate5 prices only buildable layouts
                w_rt[x][y] = (
                    [1, NB, kb * st.w, *src, len(partners)]
                    + [xy(c) for c in partners]
                    + [0] * (WSTREAM_PARTNER_SLOTS - len(partners))
                    + [Gw, Dw[st.w], vc, 8, 1]
                    + rows
                )  # 8 requests in flight, arg 18 unused (the issue is always stateful), row-strided source (DRAM-sharded)
                for c in partners:
                    w_rt[c[0]][c[1]] = [2, NB, kb * st.w, xy(rd)] + [0] * 10 + [Gw, Dw[st.w], 0, 0, 0, 0, 0]
            for bi, c in enumerate(g["cores"]):
                member_of[c] = (g, bi)
        # activation chunk per multicast round: each round costs ~0.5 us of handshake latency, a bigger chunk delays the
        # first compute. When a core's weight strip is small next to the activation slice the op is activation-bound
        # and 1-2 rounds win; otherwise 32 KB chunks start the compute earliest.
        strip_b = wmax * sh["Kt"] * self.tb
        ratio = strip_b / (NB * m_r * kb * act_tb)
        # 32-row tiles: 64 KB beats 128 KB when activation-bound (M = 32: 7.5 vs 8.2 us, 2026-11-12); 8/16-row: 128 KB
        acap = (131072 if th < 32 else 65536) if ratio < 0.6 else (65536 if ratio <= 1.5 else 32768)
        in_l1 = a.memory_config().buffer_type != ttnn.BufferType.DRAM
        l1_par = in_l1 and P <= 2 and NB >= 8
        if l1_par:
            # L1-interleaved input: consecutive tiles live on different cores, one read per tile, so a single sender
            # is issue-bound (~80 reads at K = 2560); four senders each read and multicast a quarter of the chunks
            # (qsa_kv M=1: 8.06 -> 7.48 us; with 4 blocks or fewer the extra handshakes cost more: K = 1024 slower)
            acap = min(acap, max(1, NB // 4) * m_r * kb * act_tb)
        Ga = chunk_blocks(NB, Da, m_r * kb * act_tb, acap)
        nchunk = -(-NB // Ga)
        # activation groups per band (variant["act"], priced by the model): "aside" one group per side rectangle, its own
        # sender multicasting only there, both sides at once; "onerect" one group whose senders multicast a single
        # rectangle across the middle DRAM column (legal: non-worker columns do not count as destinations; MEAS_dm s7:
        # 666-740 cycles per 16 KB chunk vs 1101-1275 for the two side rectangles in turn; measured on p03t06, auto plans:
        # never slower, gdn_inproj M=128 37.97 -> 31.81 us, ff1_8b M=128 164.4 -> 158.2, k512 M=128 13.3 -> 12.5);
        # "split" one group, the two side rectangles in turn (AMM_ONERECT=0)
        act = variant.get("act", "onerect")
        for bi, br in enumerate(lay["rects"]):
            band_members = sorted(br["members"], key=lambda c: (c[1], c[0]))
            groups = [(band_members, br["rects"])]
            if act == "aside" and len(br["rects"]) > 1:
                groups = [([c for c in band_members if c in set(r["cores"])], [r]) for r in br["rects"]]
                groups = [g for g in groups if g[0]]
            elif act == "onerect" and len(br["rects"]) > 1:
                xs0 = [v for r in br["rects"] for v in (r["noc0"][0], r["noc0"][2])]
                ys0 = [v for r in br["rects"] for v in (r["noc0"][1], r["noc0"][3])]
                box = (min(xs0), min(ys0), max(xs0), max(ys0))
                inside = [
                    c for c in everyone_l if box[0] <= self.co[c][0] <= box[2] and box[1] <= self.co[c][1] <= box[3]
                ]
                groups = [(band_members, [dict(noc0=box, cores=inside)])]
            for members, rects in groups:
                S = act_senders(P, th, Da >= NB, l1_par, nchunk, len(members))
                sides = [[c for c in members if c in set(r["cores"])] for r in rects]
                order = [c for pair in itertools.zip_longest(*sides) for c in pair if c is not None]
                order = start_corner_order(self.co, order, rects, noc_a == ttnn.NOC.NOC_1)
                senders = order[:S]
                nrecv = len(members) - 1
                for c in members:
                    g, _ = member_of[c]
                    st = g["strip"]
                    me = senders.index(c) if c in senders else 0xFF
                    rect_args, nrect = mc_rect_args(rects, c, noc_a == ttnn.NOC.NOC_1) if me != 0xFF else ([], len(rects))
                    rect_args += [0] * (10 - len(rect_args))
                    sxy = [xy(t) for t in senders] + [0] * (4 - len(senders))
                    slots.append((1, c[0], c[1], 1, "a"))
                    slots.append((1, c[0], c[1], 2, "o"))
                    # K split: band bi reads activation blocks from bi * NB on, band 0 writes the output after adding
                    # the partials of bands 1.. (they send theirs to the band-0 core of their strip, slot bi - 1)
                    root = g["cores"][0]
                    a_rt[c[0]][c[1]] = [
                        1,
                        a.buffer_address(),
                        out.buffer_address(),
                        NB,
                        kb,
                        m_r,
                        0 if ks > 1 else bi * m_r,
                        S,
                        me,
                        *sxy,
                        *rect_args,
                        nrect,
                        nrecv,
                        st.c0,
                        st.w,
                        1 if ks == 1 or bi == 0 else 2,
                        Ga,
                        bi * NB if ks > 1 else 0,
                        xy(root),
                        max(bi - 1, 0),
                        ks - 1 if ks > 1 and bi == 0 else 0,
                        m_r if ks > 1 else min(m_r, sh["Mt"] - bi * m_r),
                    ]
        skip_read = skip_comp = act_skip = no_out = 0
        _skip = _debug.get("BANDS_SKIP") or ""  # experiment hook (wrong output): compute / weight reads skipped
        skip_comp, skip_read = int("c" in _skip), int("r" in _skip)
        wk = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "wstream.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=everyone,
            compile_time_args=[cb_in1, self.tb, 0, SEM_WV, SEM_WC, skip_read],
            runtime_args=w_rt,
            defines=wslot_def,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=noc_w),
        )
        in_dram = int(a.memory_config().buffer_type == ttnn.BufferType.DRAM)
        a_ct = [cb_in0, cb_out, self.Kt, self.out_Nt(), Da, SEM_AV0, SEM_AC, act_skip, no_out, in_dram, self.kt8, self.kr]
        a_ct += (
            ttnn.TensorAccessorArgs(a).get_compile_time_args() + ttnn.TensorAccessorArgs(out).get_compile_time_args()
        )
        a_ct += [cb_part, cb_recv, SEM_AV0 + S_MAX]  # K split: partial out / in, partial-arrival semaphore
        ak = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "astream_out.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=everyone,
            compile_time_args=a_ct,
            runtime_args=a_rt,
            defines=self.perm_defines() + self.pair_defines() + half_defines(a, th) + out_wvc_defines(out, noc_a),
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=noc_a),
        )
        cc = ttnn.ComputeConfigDescriptor()
        cc.math_fidelity, cc.fp32_dest_acc_en, cc.dst_full_sync_en, cc.math_approx_mode = (
            FID[self.fidelity],
            d32,
            True,
            False,
        )
        cc = p32_partials(cc, cb_part, cb_recv, odt=self.odt, d32=d32)  # fp32 output: lossless partials copy-out / K-split sum

        def subs(w):
            sbw = max(d for d in divisors(w) if d <= 8)
            sbh = max(d for d in divisors(m_r) if d * sbw <= 8 and d <= sbw) if sh["spill"] else m_r
            return (sbh, sbw if sh["spill"] else w)

        wa, wb_ = widths[0], widths[-1]
        rt = ttnn.RuntimeArgs()
        for x, y in everyone_l:
            bi = member_of[(x, y)][1] if (x, y) in member_of else 0
            ks_role = 0 if ks == 1 or (x, y) not in member_of else (1 if bi == 0 else 2)
            rt[x][y] = [int((x, y) in member_of), int(member_w.get((x, y), wa) != wa), ks_role, ks - 1]
        computes = [
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, "compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=everyone,
                compile_time_args=[
                    cb_in0,
                    cb_in1,
                    cb_out,
                    cb_part,
                    m_r,
                    wa,
                    kb,
                    NB,
                    *subs(wa),
                    int(sh["spill"]),
                    KCB,
                    int(sh["a_res"]),
                    int(sh["w_res"]),
                    skip_comp,
                    wb_,
                    *subs(wb_),
                    cb_recv,
                ],
                defines=fast_mm_defines(th) + act_defines(self.act, half=act_half(self.act, M, th)) + wslot_def,
                runtime_args=rt,
                config=cc,
            )
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=everyone, initial_value=0) for i in range(NSEM5)]
        info = dict(
            mode="BANDS",
            variant=dict(variant),
            noc_a=0 if noc_a == ttnn.NOC.NOC_0 else 1,
            P=P,
            cs=cs,
            ks=ks,
            th=th,
            m_r=m_r,
            kb=kb,
            NB=NB,
            D=D,
            Dw=Dw,
            wslot=wslot,
            Da=Da,
            spill=sh["spill"],
            KCB=KCB,
            cb_kb=round(cb_bytes / 1024),
            cores=len(everyone_l),
            members=len(member_of),
            n_ranges=len(everyone.ranges()),
            compute_groups=len(computes),
            activation=self.act,
            out_dtype=self.odt,
            layout_cost=lay["cost"],
            bands=lay["bands"],
            kernel_ranges=sum(len(k.core_ranges.ranges()) for k in [wk, ak, *computes]),
            cb_ranges=sum(len(c.core_ranges.ranges()) for c in cbs),
            addr_slots=slots,
        )
        return ttnn.ProgramDescriptor(kernels=[wk, ak, *computes], semaphores=sems, cbs=cbs), info

    # ------------------------------------------------------------------ execution
    def output_spec(self, a, plan, memory_config):
        """Output: logical [..., M, N] (SwiGLU: N / 2) tiles of the input's tile height in the call's output dtype,
        interleaved in memory_config."""
        shape = list(a.shape)
        shape[-1] = self.out_N()
        return ttnn.TensorSpec(
            ttnn.Shape(shape),
            self.out_dtype(),
            ttnn.TILE_LAYOUT,
            buffer_type=memory_config.buffer_type,
            tile=ttnn.Tile((max(plan.tile_h, a.tile.tile_shape[0]), 32)),  # th=16 on 32-row tiles: 32-row output
        )

    def _programs(self, M, plan, a, out):
        """Program descriptors for (M, plan, I/O placement), built once; later calls only patch tensor addresses."""
        var = plan.terms.get("variant") if plan.mode == "BANDS" else (
            {k: v for k, v in plan.terms["cfg"].items() if k != "terms"} if plan.mode == "1D" else None)
        from ._l1s import _sig  # NAT: a sharded input / output (the native 2D plan) has its own accessor args
        if plan.mode == "2D":
            var = tuple((c.get("in0"), c.get("ibw"), c.get("Mt"), c.get("mt0"), c.get("nt0")) for c in plan.terms["chunks"])
            var = {"chunks": var}
        key = (M, plan.mode, plan.s, plan.cs, plan.ks, plan.tile_h, a.memory_config().buffer_type, out.memory_config().buffer_type,
               _sig(a.memory_config()), _sig(out.memory_config()),
               self.cb_room, tuple(sorted(var.items())) if var else None, self.epi,
               act_corner(), _debug.key(),
               *(os.environ.get(v, "") for v in ("AMM_IN0_PFCAP", "AMM_BANDS_L1")))  # kernel switches (A/B in one process)
        progs = self._progs.get(key)
        if progs is None:
            progs = []
            if plan.mode == "2D":
                for c in plan.terms["chunks"]:
                    prog, info = program_2d(
                        self.device,
                        a,
                        self.W,
                        out,
                        Mt=c["Mt"],
                        Kt=self.Kt,
                        Nt=c.get("Nt", self.Nt),
                        nt0=c.get("nt0", 0),
                        Nt_full=self.Nt,
                        grid=c["grid"],
                        ibw=c["ibw"],
                        sub=c["sub"],
                        rem=c.get("rem", 0),
                        tr=c.get("tr", False),  # PF: the transposed 2D orientation (_mm2d.program_2d)
                        nob=c.get("nob", 1),  # PF: output blocks per core along M (_mm2d.program_2d)
                        nobw=c.get("nobw", 1),  # PF: ... and along N
                        pcm=c["pcm"],
                        pcn=c["pcn"],
                        l1acc=c["l1acc"],
                        fidelity=self.fidelity,
                        in1="strips",
                        strips=self.strips,
                        w_tb=self.tb,
                        w_dtype=self.wdtype,
                        mt0=c["mt0"],
                        kt8=self.kt8,
                        kr=self.kr,
                        read_ahead=c.get("read_ahead", False),
                        cb_budget=c.get("budget", L1_CB_BUDGET_2D),
                        in0_kind=c.get("in0"),
                        act=self.act,
                        out_perm=self.out_perm,
                        odt=self.odt,
                        dst_fp32=getattr(self, "dst_fp32", True),
                        idt=self.idt,
                    )
                    info = {
                        "mode": "2D",
                        "chunks": len(plan.terms["chunks"]),
                        **{k: v for k, v in c.items() if k != "terms"},
                        **info,
                    }
                    progs.append([prog, info, (a.buffer_address(), out.buffer_address())])
            elif plan.mode == "1D":
                from . import _mode1d

                prog, info = _mode1d.program_1d(self.device, a, self, out, plan.terms["cfg"], act=self.act)
                progs.append([prog, info, (a.buffer_address(), out.buffer_address())])
            elif plan.mode == "ROWS":
                from . import _rowsmode as _rows

                prog, info = _rows.program(self, M, a, out)
                progs.append([prog, info, (a.buffer_address(), out.buffer_address())])
            else:
                prog, info = self.program5(M, plan.s, a, out, plan.tile_h, plan.cs, plan.ks, variant=var)
                progs.append([prog, info, (a.buffer_address(), out.buffer_address())])
            self._progs[key] = progs
        else:
            addr = {"a": a.buffer_address(), "o": out.buffer_address()}
            for entry in progs:
                prog, info, last = entry
                if "_launcher" in info:
                    continue  # _dispatch.Launcher patches its own addresses
                if last != (addr["a"], addr["o"]):
                    ks = prog.kernels
                    for ki, x, y, i, t in info["addr_slots"]:
                        ks[ki].runtime_args[x][y][i] = addr[t]
                    entry[2] = (addr["a"], addr["o"])
        return progs

    def run(self, a, M, plan, out):
        for entry in self._programs(M, plan, a, out):
            self.last_info = entry[1]
            _dispatch.launch(self.device, entry, [a, self.W, out], weights=((1, self.w_extent()),))
        return out

    def w_extent(self):
        """Bytes above W.buffer_address() that hold this weight (an upper bound): weight-address args are found in it."""
        return self.Kt * self.Nt * self.tb
