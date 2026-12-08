# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP1 timing of the serial 2-row ``gdn_step2`` on ONE chip (defaults only; the PCC gate is wp1_smoke.py's), in a trace like the E1 probe:

  S  [sep]                         a small different program (the "previous program" of the real chain)
  B  [sep, call]                   gdn_step2 behind a different program                   -> in situ t = B - S
  K  [commit]                      the verify-side ``commit_step`` (sel ^= accept + ring fix-up) alone
  R0 [pre, post]  R1 [pre, call, post]  R2 [pre, call, commit, post]   the layer's own Lin / to_memory_config neighbours (M = 32 padded)
                                   -> in situ t = R1 - R0, with the commit = R2 - R0

  vs the NAIVE two-row path of b5-model's WP2 (``GdnShard.mixer_rows2``), same neighbours, ``--rows`` = lanes = users B (the kernels' lane count):
  RN [pre, up, gdn_step A, snapshot copy, gdn_step B, down, add, post]       the accept path of a round
  RB [snap -> state copy]                                                  the reject path's extra (host-triggered rollback trace)
  RR [pre, up, gdn_step A -> snap, gdn_step B snap -> state, down, add, post]   L-A (QWEN4_GDN_SNAPOUT): RN without the snapshot copy; RN2 / RR2 = second windows;
                                   alternating A/B: --only R0,RN,RR,RN2,RR2 -> snapout_saved_us_* (D-85 expected 12.8 us per layer at B = 4)
  RW / RX [pre, gdn_step A, (copy,) gdn_step B with in/out row bases, post]  L-B alone / on top of L-A (no shift.up / shift.down / add); --only R0,RN,RW,RN2,RW2 -> rowbase_saved_us_RN_RW
                                   (D-85 expected 9.0 us per layer at B = 4), --only R0,RR,RX,RR2,RX2 -> the increment over L-A
  RO1 / RO2 (+ b) = RN / RN2 built with QWEN4_GDN_OUTLINE=1 / 2 (TRISC binary shrink, bit-identical; --only R0,RN,RO2,RN2,RO2b -> outline_saved_us_L2_*; analytic ~0.17 us per KB)
  RF / RFb (RFR / RFRb) = RN (RR) built with QWEN4_GDN_FILL_UNROLL=1 (F1, reader fill loops unrolled x16, bit-identical): ABBA --only R0,RN,RF,RFb,RN2 -> fill_saved_*_us_naive (| R0,RR,RFR,RFRb,RR2 -> _shipped); gate >= 4.0 us per layer
  RT / RT2 (+ RTR / RTR2 on top of L-A) = RN / RN2 (RR / RR2) built with QWEN4_GDN_TAPS_PACKED=1 (E1: the 4 taps of the item's 12 conv tiles as one packed image read; --only R0,RN,RT,RN2,RT2 -> taps_saved_us_*)
  RD / RD2 = RN / RN2 built with QWEN4_GDN_DEPTH_IN_ITEMS=1 (state-in CBs sized by the busiest core's items: host-only, no kernel change, expected 0 us);
                                   alternating A/B: --only R0,RN,RD,RN2,RD2 -> depth_saved_us_* (informational; the gain is L1 headroom: 131,072 B per core at B <= 8)
  RE<n> / RE<n>b = RN / RN2 built with QWEN4_GDN_EARLY_SIG=n (L-C, sigmoid(z) of n z tiles at kernel start; both gdn_step calls of the chain):
                                   alternating A/B: --only R0,RN,RE2,RN2,RE2b -> earlysig_saved_us_n2_* (n = 1..4; plan: ~5 us per layer at B = 4, gate >= 2.5)
  RS [pre, up, gdn_step2, down, add, commit_step, post]                    both outcomes (sel ^= accept + ring fix-up always run)
  RSn [RS without commit_step]
  up / down = the 0/1 row-shift matmuls (x rows 0..B-1 | d rows B..2B-1 -> two B-lane projections, outputs merged back), common to both paths;
  per layer per round: naive = RN - R0 (+ RB on a reject), step2 = RS - R0.   env for the naive build: QWEN4_GDN_PRESET=p3 QWEN4_GDN_DEPTH_OUT=2
  (what ``gdn_p3.configure`` sets in the model), QWEN4_GDN_OPT=O2 for the naive kernel at the step2 opt level.

  chips.sh run b2-gdn -- python .../wp1_bench.py --label X --rows 32      (one variant per process, SIGTERM only)
"""

import argparse
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step2 as g2  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import Lin  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", type=int, default=32)
ap.add_argument("--secs", type=float, default=4.0, help="timing seconds per trace variant")
ap.add_argument("--units", type=int, default=20)
ap.add_argument("--replays", type=int, default=5)
ap.add_argument("--only", default="S,B,K,R0,R1,R2", help="comma list of variants")
ap.add_argument(
    "--prof",
    action="store_true",
    help="(TT_METAL_DEVICE_PROFILER=1) 3 replays of the B unit for prof_core_parse.py instead of the timing",
)
args = ap.parse_args()
ROWS = args.rows

OUT = f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")
stop = False


def on_term(*_):
    global stop
    stop = True


signal.signal(signal.SIGTERM, on_term)


def rec(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(ev="open", label=args.label, rows=ROWS, visible=os.environ.get("TT_VISIBLE_DEVICES"), args=vars(args),
    knobs={k: v for k, v in os.environ.items() if k.startswith(("QWEN4_GDN2", "TT_METAL_WATCHER", "TT_METAL_OPERATION"))},
    split=g2.SPLIT_TILES, out_split=g2.OUT_SPLIT, footprint=g2.FOOTPRINT, opt=g2.COMPUTE_OPT)  # fmt: skip


def up(t, dtype, mem=DRAM):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep)


def host_tile(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)


class Shard:
    """Shard 0 of the layer at ``ROWS`` lanes with the double-slot state (mixed ``sel``), everything the model places in L1 in L1."""

    def __init__(self, weights):
        taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
        self.ring = g2.alloc_ring2(mesh, ROWS, L1)
        self.taps = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
        self.constants = gs.constant_tiles(
            mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
        )
        self.norm = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
        self.state = g2.alloc_state2(mesh, ROWS)
        self.sel = g2.alloc_sel(mesh, values=torch.arange(ROWS) % 2)
        self.accept = g2.alloc_sel(mesh, values=(torch.arange(ROWS) + 1) % 2)
        self.proj = [up(torch.zeros(1, 1, ROWS, H.PROJECTION_WIDTH), ttnn.bfloat16, L1) for _ in range(2)]
        self.out = [
            fp.allocate((1, 1, ROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1) for _ in range(2)
        ]
        torch.manual_seed(3)
        wi = ttnn.from_torch(
            torch.randn(D.HIDDEN, H.PROJECTION_WIDTH) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT
        )
        wo = ttnn.from_torch(torch.randn(D.VALUE_WIDTH, D.HIDDEN) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        self.w_in, self.w_out = Lin(mesh, wi, "bf8", nc=32, readers=2), Lin(mesh, wo, "bf8", nc=16, readers=2)
        self.blk = up(torch.randn(1, 1, 32, D.HIDDEN), ttnn.bfloat16, L1)
        self.out32 = fp.allocate((1, 1, 32, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
        self.sep_a = up(torch.zeros(1, 1, 32, 32), ttnn.bfloat16, L1)
        self.sep_b = up(torch.zeros(1, 1, 32, 32), ttnn.bfloat16, L1)
        # ---- naive path + the shared row machinery (RowShift of mtp_rows.py: exact 0/1 matmuls)
        shift_up, shift_dn = torch.zeros(32, 32), torch.zeros(32, 32)
        for i in range(min(ROWS, 32 - ROWS)):  # B <= 16 users (rows 32: timing only, no shift)
            shift_up[i, ROWS + i] = 1
            shift_dn[ROWS + i, i] = 1
        self.p_up, self.p_dn = (up(m.reshape(1, 1, 32, 32), ttnn.bfloat16, DRAM) for m in (shift_up, shift_dn))
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        self.ring4 = [up(torch.zeros(1, 1, ROWS, D.QKV_WIDTH), ttnn.bfloat16, L1) for _ in range(4)]
        zeros = torch.zeros(D.HEADS, ROWS, D.HEAD_DIM, D.HEAD_DIM)
        self.mc = gs.state_memory_config(ROWS, mesh)
        self.state_n, self.snap = up(zeros, ttnn.float32, self.mc), up(zeros, ttnn.float32, self.mc)
        zero_out = lambda: up(torch.zeros(1, 1, 32, D.VALUE_WIDTH), ttnn.bfloat16, L1)  # noqa: E731
        self.out_n, self.out_n2, self.out_a32, self.out_b32 = zero_out(), zero_out(), zero_out(), zero_out()
        self.proj32 = up(torch.zeros(1, 1, 32, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)

    def mm(self, p, x):
        return ttnn.matmul(p, x, memory_config=x.memory_config(), dtype=ttnn.bfloat16, compute_kernel_config=self.ckc)

    def view(self, t):  # the B live lanes of a 32-row tile (layer.py ``step``: a zero-copy reshape view)
        w = t.shape[-1]
        return t if ROWS == 32 else ttnn.reshape(t, ttnn.Shape([1, 1, ROWS, w]), ttnn.Shape([1, 1, 32, w]))

    def merge(self, out_a, out_b):
        lo = self.mm(self.p_dn, out_b)
        both = ttnn.add(out_a, lo, memory_config=L1)
        ttnn.deallocate(lo)
        ttnn.deallocate(both)

    def naive(self):
        r = self.ring4
        proj2 = self.mm(self.p_up, self.proj32)
        gs.run(
            self.view(self.proj32),
            [r[1], r[2], r[3]],
            r[0],
            self.taps,
            self.constants,
            self.norm,
            self.state_n,
            self.out_n,
        )
        ttnn.copy(self.state_n, self.snap)
        gs.run(
            self.view(proj2), [r[2], r[3], r[0]], r[1], self.taps, self.constants, self.norm, self.state_n, self.out_n2
        )
        ttnn.deallocate(proj2)
        self.merge(self.out_n, self.out_n2)

    def redirect(
        self,
    ):  # b2-gdn L-A (QWEN4_GDN_SNAPOUT): the naive path without the snapshot copy: S0 -> snap (= S1), snap -> state (= S2)
        r = self.ring4
        proj2 = self.mm(self.p_up, self.proj32)
        gs.run(self.view(self.proj32), [r[1], r[2], r[3]], r[0], self.taps, self.constants, self.norm, self.state_n, self.out_n,
               recurrent_out=self.snap)  # fmt: skip
        gs.run(self.view(proj2), [r[2], r[3], r[0]], r[1], self.taps, self.constants, self.norm, self.snap, self.out_n2,
               recurrent_out=self.state_n)  # fmt: skip
        ttnn.deallocate(proj2)
        self.merge(self.out_n, self.out_n2)

    def rowbase(
        self, snapout
    ):  # b2-gdn L-B (QWEN4_GDN_ROWBASE): no shift.up / shift.down / add; call 2 on the SAME projection, rows B..2B-1 of the SAME out tensor
        r = self.ring4
        kw1 = dict(recurrent_out=self.snap) if snapout else {}
        gs.run(self.view(self.proj32), [r[1], r[2], r[3]], r[0], self.taps, self.constants, self.norm, self.state_n, self.out_n, **kw1)  # fmt: skip
        if snapout:
            gs.run(self.view(self.proj32), [r[2], r[3], r[0]], r[1], self.taps, self.constants, self.norm, self.snap, self.out_n,
                   recurrent_out=self.state_n, in_row_base=ROWS, out_row_base=ROWS)  # fmt: skip
        else:
            ttnn.copy(self.state_n, self.snap)
            gs.run(self.view(self.proj32), [r[2], r[3], r[0]], r[1], self.taps, self.constants, self.norm, self.state_n, self.out_n,
                   in_row_base=ROWS, out_row_base=ROWS)  # fmt: skip

    def rollback(self):
        ttnn.copy(self.snap, self.state_n)

    def step2(self, commit):
        proj2 = self.mm(self.p_up, self.proj32)
        g2.run2(self.view(self.proj32), self.view(proj2), self.ring[:3], self.ring[3], self.ring[4], self.taps, self.constants,
                self.norm, self.state, self.sel, self.out_a32, self.out_b32)  # fmt: skip
        ttnn.deallocate(proj2)
        self.merge(self.out_a32, self.out_b32)
        if commit:
            self.commit()

    def call(self):
        g2.run2(self.proj[0], self.proj[1], self.ring[:3], self.ring[3], self.ring[4], self.taps, self.constants, self.norm,
                self.state, self.sel, self.out[0], self.out[1])  # fmt: skip

    def commit(self):
        g2.commit_step(self.sel, self.ring[:3], self.ring[3], self.ring[4], self.accept, ROWS)

    def commit_sel_only(self):
        mask = g2.accept_mask(self.accept, ROWS)
        g2.commit_sel(self.sel, self.accept)
        ttnn.deallocate(mask)

    def commit_ring_only(self):
        mask = g2.accept_mask(self.accept, ROWS)
        g2.ring_commit(self.ring[:3], self.ring[3], self.ring[4], mask)
        ttnn.deallocate(mask)

    def sep(self):
        ttnn.copy(self.sep_a, self.sep_b)

    def pre(self):  # GdnShard.project, then the step's ttnn.deallocate(proj)
        xs = self.w_in.shard(self.blk)
        y = self.w_in(xs)
        ttnn.deallocate(xs)
        proj = ttnn.to_memory_config(y, L1)
        ttnn.deallocate(y)
        ttnn.deallocate(proj)

    def post(self):  # GdnShard.out_project
        gated = ttnn.to_memory_config(self.out32, self.w_out.act_mc)
        o = self.w_out(gated)
        ttnn.deallocate(gated)
        partial = ttnn.to_memory_config(o, L1)
        ttnn.deallocate(o)
        ttnn.deallocate(partial)


def with_env(var, value, unit):
    """The unit with ``var=value`` for the time its programs are built (``gdn_step.run`` reads these flags at every call)."""

    def run(s):
        old = os.environ.get(var)
        os.environ[var] = value
        try:
            return unit(s)
        finally:
            if old is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old

    return run


def with_depth_items(unit):
    return with_env(gs.DEPTH_IN_ITEMS_ENV, "1", unit)


def with_early_sig(n, unit):
    return with_env("QWEN4_GDN_EARLY_SIG", str(n), unit)


# QWEN4_GDN_ABLATE masks of the step-0 zone sweep (reader.cpp / writer.cpp / compute.cpp): 1 taps, 2 slots, 4 state read, 8 newest-slot write, 16 state write, 32 conv + silu, 64 l2 norms, 128 gates,
# 256 a/b/z reads, 512 gated norm, 1024 projection reads, 2048 / 4096 / 8192 / 16384 recurrence (k read, update, q read-out, all) ; combos: 224 = front-end compute, 20 = state IO,
# 1027 = conv input reads, 30720 = whole recurrence, 31456 = all compute zones; floor split: 32503 = 31456|1027|20, 32759 = 32503|256, 32767 = every bit
ABLATE_MASKS = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    224,
    20,
    1027,
    30720,
    31456,
    32503,
    32759,
    32767,
    31476,
    31484,
    32483,
)

FILL_GATE_US = (
    4.0  # F1 pass bar, us per layer (0.12 ms/round at 30 layers, 2 x the ~2 us replay-only noise), fixed before the run
)

UNITS = {
    "S": lambda s: (s.sep(),),
    "B": lambda s: (s.sep(), s.call()),
    "K": lambda s: (s.commit(),),
    "R0": lambda s: (s.pre(), s.post()),
    "R1": lambda s: (s.pre(), s.call(), s.post()),
    "R2": lambda s: (s.pre(), s.call(), s.commit(), s.post()),
    "RN": lambda s: (s.pre(), s.naive(), s.post()),
    "RR": lambda s: (s.pre(), s.redirect(), s.post()),  # L-A: RN without the snapshot copy (state_out redirect)
    "RN2": lambda s: (
        s.pre(),
        s.naive(),
        s.post(),
    ),  # a second RN / RR window for the alternating A/B: --only R0,RN,RR,RN2,RR2
    "RR2": lambda s: (s.pre(), s.redirect(), s.post()),
    "RD": with_depth_items(lambda s: (s.pre(), s.naive(), s.post())),  # RN with the depth = items state CBs
    "RD2": with_depth_items(lambda s: (s.pre(), s.naive(), s.post())),
    **{
        f"RO{lvl}{w}": with_env("QWEN4_GDN_OUTLINE", str(lvl), lambda s: (s.pre(), s.naive(), s.post()))
        for lvl in (1, 2)
        for w in ("", "b")
    },  # TRISC binary shrink: RN with QWEN4_GDN_OUTLINE=lvl (RO<lvl>b = the second window of the alternating A/B)
    **{
        f"RF{kind}{w}": with_env(
            "QWEN4_GDN_FILL_UNROLL",
            "1",
            (lambda s: (s.pre(), s.redirect(), s.post())) if kind else (lambda s: (s.pre(), s.naive(), s.post())),
        )
        for kind in ("", "R")
        for w in ("", "b")
    },  # F1: RN (RFR: RR, the shipped L-A chain) built with QWEN4_GDN_FILL_UNROLL=1; RF / RFb / RFR / RFRb = the two windows of an ABBA: --only R0,RN,RF,RFb,RN2 | R0,RR,RFR,RFRb,RR2
    "RT": with_env(
        "QWEN4_GDN_TAPS_PACKED", "1", lambda s: (s.pre(), s.naive(), s.post())
    ),  # E1: RN with the packed tap image (one read per item)
    "RT2": with_env("QWEN4_GDN_TAPS_PACKED", "1", lambda s: (s.pre(), s.naive(), s.post())),
    "RTR": with_env("QWEN4_GDN_TAPS_PACKED", "1", lambda s: (s.pre(), s.redirect(), s.post())),  # E1 on top of L-A
    "RTR2": with_env("QWEN4_GDN_TAPS_PACKED", "1", lambda s: (s.pre(), s.redirect(), s.post())),
    "RRD": with_depth_items(lambda s: (s.pre(), s.redirect(), s.post())),  # RR (L-A) with the depth = items state CBs
    "RRD2": with_depth_items(lambda s: (s.pre(), s.redirect(), s.post())),
    **{
        f"RE{n}{w}": with_early_sig(n, lambda s: (s.pre(), s.naive(), s.post()))
        for n in (1, 2, 3, 4)
        for w in ("", "b")
    },  # L-C: RN with QWEN4_GDN_EARLY_SIG=n (RE<n>b = a second window for the alternating A/B)
    **{
        f"RA{bit}": with_env("QWEN4_GDN_ABLATE", str(bit), lambda s: (s.pre(), s.naive(), s.post()))
        for bit in ABLATE_MASKS
    },  # step 0: RN with QWEN4_GDN_ABLATE=bit (results are GARBAGE, timing only): zone us per layer = RN - RA<bit>
    "RW": lambda s: (s.pre(), s.rowbase(False), s.post()),  # L-B alone (state copy kept)
    "RX": lambda s: (s.pre(), s.rowbase(True), s.post()),  # L-A + L-B
    "RW2": lambda s: (s.pre(), s.rowbase(False), s.post()),
    "RX2": lambda s: (s.pre(), s.rowbase(True), s.post()),
    "RB": lambda s: (s.rollback(),),
    "K1": lambda s: (s.commit_sel_only(),),  # accept mask + sel ^= accept: once per round, shared by every layer
    "K2": lambda s: (s.commit_ring_only(),),  # the ring fix-up of ONE layer (batchable over layers)
    "RS": lambda s: (s.pre(), s.step2(True), s.post()),
    "RSn": lambda s: (s.pre(), s.step2(False), s.post()),
}


def capture(sh, name, units):
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(units):
        UNITS[name](sh)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    return tid


def bench_run(sh):
    names = args.only.split(",")
    for name in names:  # eager compile of everything used
        UNITS[name](sh)
    ttnn.synchronize_device(mesh)
    res = {}
    for name in names:
        if stop:
            break
        tid = capture(sh, name, args.units)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        wins, t_end = [], time.time() + args.secs
        while time.time() < t_end and not stop:
            t0 = time.perf_counter()
            for _ in range(args.replays):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            wins.append((time.perf_counter() - t0) / (args.replays * args.units) * 1e6)
        ttnn.release_trace(mesh, tid)
        res[name] = dict(median_us=round(statistics.median(wins), 2), min_us=round(min(wins), 2), windows=len(wins))
        rec(ev="wp1_bench", rows=ROWS, unit=name, **res[name])
    return res


def prof_run(sh):
    UNITS["B"](sh)
    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
    tid = capture(sh, "B", 1)
    for _ in range(3):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(mesh)
        ttnn.ReadDeviceProfiler(mesh)
    ttnn.release_trace(mesh, tid)
    rec(ev="prof_done")


try:
    weights = H.make_layer(7)
    if args.prof:
        prof_run(Shard(weights))
        sys.exit(0)
    res = bench_run(Shard(weights))
    summary = dict(ev="wp1_summary", rows=ROWS)
    if {"S", "B"} <= set(res):
        summary["t_situ_sep_us"] = round(res["B"]["median_us"] - res["S"]["median_us"], 2)
    if {"R0", "R1"} <= set(res):
        summary["t_situ_us"] = round(res["R1"]["median_us"] - res["R0"]["median_us"], 2)
    if {"R0", "R2"} <= set(res):
        summary["t_situ_with_commit_us"] = round(res["R2"]["median_us"] - res["R0"]["median_us"], 2)
    if "K" in res:
        summary["commit_us"] = res["K"]["median_us"]
    if {"R0", "RN"} <= set(res):
        summary["naive_layer_us"] = round(res["RN"]["median_us"] - res["R0"]["median_us"], 2)
    for a, b in (
        ("RN", "RR"),
        ("RN2", "RR2"),
    ):  # L-A A/B windows (alternating order given by --only): saved_us per layer = naive - redirect
        if {a, b} <= set(res):
            summary[f"snapout_saved_us_{a}_{b}"] = round(res[a]["median_us"] - res[b]["median_us"], 2)
            summary[f"snapout_saved_min_us_{a}_{b}"] = round(res[a]["min_us"] - res[b]["min_us"], 2)
    for a, b in (
        ("RN", "RW"),
        ("RN2", "RW2"),
        ("RR", "RX"),
        ("RR2", "RX2"),
    ):  # L-B A/B windows: saved_us per layer = without - with (RN -> RW alone, RR -> RX on top of L-A)
        if {a, b} <= set(res):
            summary[f"rowbase_saved_us_{a}_{b}"] = round(res[a]["median_us"] - res[b]["median_us"], 2)
            summary[f"rowbase_saved_min_us_{a}_{b}"] = round(res[a]["min_us"] - res[b]["min_us"], 2)
    for a, b in (
        ("RN", "RD"),
        ("RN2", "RD2"),
        ("RR", "RRD"),
        ("RR2", "RRD2"),
    ):  # depth = items A/B windows: delta per layer = default - depth_in_items (expected 0)
        if {a, b} <= set(res):
            summary[f"depth_saved_us_{a}_{b}"] = round(res[a]["median_us"] - res[b]["median_us"], 2)
            summary[f"depth_saved_min_us_{a}_{b}"] = round(res[a]["min_us"] - res[b]["min_us"], 2)
    base = [res[n]["median_us"] for n in ("RN", "RN2") if n in res]
    base_min = [res[n]["min_us"] for n in ("RN", "RN2") if n in res]
    if (
        base
    ):  # step 0: zone us per layer (the V2 chain: both gdn_step calls) = stock - ablated, stock = mean of the RN windows around the ablated ones
        zones = {}
        for name in res:
            if name.startswith("RA"):
                zones[name[2:]] = dict(
                    zone_us=round(sum(base) / len(base) - res[name]["median_us"], 2),
                    zone_min_us=round(sum(base_min) / len(base_min) - res[name]["min_us"], 2),
                    ablated_us=res[name]["median_us"],
                )
        if zones:
            summary["ablate_stock_us"] = round(sum(base) / len(base), 2)
            summary["ablate_zones"] = zones
    for n in (
        1,
        2,
        3,
        4,
    ):  # L-C windows: saved_us per layer (both gdn_step calls of the naive chain) = default - early sigmoid of n tiles
        for a, b in (("RN", f"RE{n}"), ("RN2", f"RE{n}b")):
            if {a, b} <= set(res):
                summary[f"earlysig_saved_us_n{n}_{a}"] = round(res[a]["median_us"] - res[b]["median_us"], 2)
                summary[f"earlysig_saved_min_us_n{n}_{a}"] = round(res[a]["min_us"] - res[b]["min_us"], 2)
    for a, b in (
        ("RN", "RT"),
        ("RN2", "RT2"),
        ("RR", "RTR"),
        ("RR2", "RTR2"),
    ):  # E1 windows: saved_us per layer = default - packed taps (RN -> RT alone, RR -> RTR on top of L-A); D-85 analytic 4.5, gate >= 2.3
        if {a, b} <= set(res):
            summary[f"taps_saved_us_{a}_{b}"] = round(res[a]["median_us"] - res[b]["median_us"], 2)
            summary[f"taps_saved_min_us_{a}_{b}"] = round(res[a]["min_us"] - res[b]["min_us"], 2)
    for lvl in (
        1,
        2,
    ):  # TRISC binary shrink windows: saved_us per layer = default - outlined (D-85 analytic: ~0.17 us per KB of TRISC binary)
        for a, b in (("RN", f"RO{lvl}"), ("RN2", f"RO{lvl}b")):
            if {a, b} <= set(res):
                summary[f"outline_saved_us_L{lvl}_{a}"] = round(res[a]["median_us"] - res[b]["median_us"], 2)
                summary[f"outline_saved_min_us_L{lvl}_{a}"] = round(res[a]["min_us"] - res[b]["min_us"], 2)
    for tag, base, arms in (("naive", ("RN", "RN2"), ("RF", "RFb")), ("shipped", ("RR", "RR2"), ("RFR", "RFRb"))):
        # F1 fill unroll, ABBA (A = flag off, B = flag on): saved_us per layer = mean(A windows) - mean(B windows), median and min
        if set(base) | set(arms) <= set(res):
            for stat in ("median_us", "min_us"):
                summary[f"fill_saved_{stat[:-3]}_us_{tag}"] = round(
                    sum(res[n][stat] for n in base) / 2 - sum(res[n][stat] for n in arms) / 2, 2
                )
            summary[f"fill_windows_us_{tag}"] = {n: res[n]["median_us"] for n in (*base, *arms)}
    if "fill_saved_median_us_shipped" in summary or "fill_saved_median_us_naive" in summary:
        gate_key = (
            "fill_saved_median_us_shipped"
            if "fill_saved_median_us_shipped" in summary
            else "fill_saved_median_us_naive"
        )
        summary["fill_gate_us_per_layer"] = FILL_GATE_US  # fixed before any run (PROLOGUE_HOIST_PLAN.md section 5)
        summary["fill_gate_key"] = gate_key
        summary["fill_gate_pass"] = summary[gate_key] >= FILL_GATE_US
    if {"R0", "RS"} <= set(res):
        summary["step2_layer_us"] = round(res["RS"]["median_us"] - res["R0"]["median_us"], 2)
    if "RB" in res:
        summary["rollback_us"] = res["RB"]["median_us"]
    rec(**summary)
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed", terminated=stop)
