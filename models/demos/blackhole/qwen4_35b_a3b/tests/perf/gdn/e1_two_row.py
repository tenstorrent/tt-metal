# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""E1 of the MTP plan (b2-gdn): one GDN layer on ONE chip with ``--rows`` lanes live (16 = the B=16 x (1+1) product point).
No new kernel: the shipped ``gdn_step`` at rows = 16, and the naive 2-row form = two in-place ``gdn_step`` calls (token A, token B,
ring phases p and p + 1) with the S1 snapshot ``ttnn.copy(state, snap)`` in between, all in one trace.

  --mode pcc    one replay of the 1-unit trace from a zero state against ``gs.reference_step`` (= ``reference.gated_delta_recurrent``
                per lane + the kernel's conv / gates arithmetic) chained over the two tokens: S1 (the snapshot) and S2 (the state) PCC
  --mode bench  trace timing, UNITS units per trace, replays of REPLAYS traces per window, median / min per unit:
                  A  [call]            back-to-back gdn_step (no launch exposure)
                  S  [sep]             a small different program (the "previous program" of the real chain)
                  B  [sep, call]       gdn_step behind a different program        -> in situ t = B - S
                  K  [copy]            the state snapshot copy alone
                  C  [call, copy, call]
                  D  [sep, call, copy, call]                                       -> naive 2-row cost = D - S
                  the real neighbours (random weights, the layer's own Lin / to_memory_config programs, M = 32 padded):
                  R0 [pre, post]   R1 [pre, call, post]   R2 [pre, call, copy, call, post]
                     in situ t = R1 - R0, in situ naive 2-row = R2 - R0
  --mode prof   (TT_METAL_DEVICE_PROFILER=1) 3 replays of the D unit for prof_trace_parse.py (per-program span / gap)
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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import Lin  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", type=int, default=16)
ap.add_argument("--mode", choices=("pcc", "bench", "prof"), default="pcc")
ap.add_argument("--secs", type=float, default=4.0, help="timing seconds per trace variant")
ap.add_argument("--units", type=int, default=20)
ap.add_argument("--replays", type=int, default=5)
ap.add_argument("--only", default="", help="bench: comma list of variants A,S,B,K,C,D,R0,R1,R2 (default all)")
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
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=96 << 20)
rep = ttnn.ReplicateTensorToMesh(mesh)
rec(ev="open", label=args.label, rows=ROWS, visible=os.environ.get("TT_VISIBLE_DEVICES"), split=gs.SPLIT_TILES,
    out_split=gs.OUT_SPLIT, depth_out=gs.DEPTH_OUT, args=vars(args))  # fmt: skip


def up(t, dtype, mem=DRAM):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep)


def host_tile(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)


def down(t):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()


class TwoRow:
    """Shard 0 of the layer at ``ROWS`` lanes: ring / taps in L1 (the model's placement), head-major sharded state + its snapshot."""

    def __init__(self, weights):
        self.taps, self.dt_bias, self.neg_exp_a, self.norm, _ = H.shard_constants(weights, 0)
        self.ring = [up(torch.zeros(1, 1, ROWS, D.QKV_WIDTH), ttnn.bfloat16, L1) for _ in range(4)]
        self.taps_dev = [up(self.taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
        dt = up(self.dt_bias.reshape(1, 1, 1, -1), ttnn.float32)
        na = up(self.neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
        self.constants = gs.constant_tiles(mesh, dt, na)
        self.norm_dev = up(self.norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
        self.mc = gs.state_memory_config(ROWS, mesh)
        zeros = torch.zeros(D.HEADS, ROWS, D.HEAD_DIM, D.HEAD_DIM)
        self.state = up(zeros, ttnn.float32, self.mc)
        self.snap = up(zeros, ttnn.float32, self.mc)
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

    def call(self, k):
        """Token k (0 or 1) of the pair: ring phase k, projection k, output k, the state in place."""
        r = self.ring
        gs.run(self.proj[k], [r[(k + 1) % 4], r[(k + 2) % 4], r[(k + 3) % 4]], r[k % 4], self.taps_dev, self.constants,
               self.norm_dev, self.state, self.out[k])  # fmt: skip

    def copy(self):
        ttnn.copy(self.state, self.snap)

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

    def reset(self):
        fresh = up(torch.zeros(D.HEADS, ROWS, D.HEAD_DIM, D.HEAD_DIM), ttnn.float32, self.mc)
        ttnn.copy(fresh, self.state)
        ttnn.copy(fresh, self.snap)
        ttnn.synchronize_device(mesh)
        ttnn.deallocate(fresh)
        for slot in self.ring:
            ttnn.copy_host_to_device_tensor(host_tile(torch.zeros(1, 1, ROWS, D.QKV_WIDTH)), slot)

    def load(self, k, row):
        ttnn.copy_host_to_device_tensor(host_tile(row.reshape(1, 1, ROWS, -1)), self.proj[k])

    def read_state(self, t):
        return down(t).reshape(D.HEADS, ROWS, D.HEAD_DIM, D.HEAD_DIM).permute(1, 0, 2, 3).contiguous()


UNITS = {
    "A": lambda s: (s.call(0),),
    "S": lambda s: (s.sep(),),
    "B": lambda s: (s.sep(), s.call(0)),
    "K": lambda s: (s.copy(),),
    "C": lambda s: (s.call(0), s.copy(), s.call(1)),
    "D": lambda s: (s.sep(), s.call(0), s.copy(), s.call(1)),
    "R0": lambda s: (s.pre(), s.post()),
    "R1": lambda s: (s.pre(), s.call(0), s.post()),
    "R2": lambda s: (s.pre(), s.call(0), s.copy(), s.call(1), s.post()),
}


def capture(sh, name, units):
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(units):
        UNITS[name](sh)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    return tid


def pcc_run(sh, weights):
    """One replay of the 1-unit 'C' trace from a zero state vs the host reference chained over two tokens."""
    xs = H.step_inputs(11, 2, users=ROWS)
    rows = [H.shard_rows(weights, 0, x) for x in xs]
    for k in range(2):  # compile both calls and the copy eagerly, then capture
        sh.load(k, rows[k])
    UNITS["C"](sh)
    ttnn.synchronize_device(mesh)
    tid = capture(sh, "C", 1)
    sh.reset()
    for k in range(2):
        sh.load(k, rows[k])
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    s1, s2 = sh.read_state(sh.snap), sh.read_state(sh.state)
    g1, g2 = down(sh.out[0]).reshape(ROWS, D.VALUE_WIDTH), down(sh.out[1]).reshape(ROWS, D.VALUE_WIDTH)
    ring = HostRing = H.HostRing(ROWS)  # noqa: N806
    ref_state, res = torch.zeros(ROWS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM), []
    for k in range(2):
        older = ring.push(rows[k])
        ref_state, ref_gated, *_ = gs.reference_step(
            rows[k], older, list(sh.taps), sh.dt_bias, sh.neg_exp_a, sh.norm, ref_state
        )
        res.append((ref_state.clone(), ref_gated))
    lanes = [min(H.pcc(s1[u], res[0][0][u]), 1.0) for u in range(ROWS)]
    out = dict(
        ev="e1_pcc", rows=ROWS,
        s1_pcc=H.pcc(s1, res[0][0]), s2_pcc=H.pcc(s2, res[1][0]),
        gated1_pcc=H.pcc(g1, res[0][1]), gated2_pcc=H.pcc(g2, res[1][1]),
        s1_lane_min=min(lanes),
        s2_lane_min=min(H.pcc(s2[u], res[1][0][u]) for u in range(ROWS)),
        s1_ne_s2=bool(not torch.equal(s1, s2)), s1_nonzero=bool(s1.abs().max() > 0),
    )  # fmt: skip
    out["passed"] = bool(
        min(out["s1_pcc"], out["s2_pcc"], out["gated1_pcc"], out["gated2_pcc"]) >= 0.9999
        and out["s1_ne_s2"]
        and out["s1_nonzero"]
    )
    rec(**out)
    ttnn.release_trace(mesh, tid)
    return out["passed"]


def bench_run(sh):
    for k in range(2):
        sh.load(k, H.shard_rows(weights_g, 0, H.step_inputs(11, 2, users=ROWS)[k]))
    names = args.only.split(",") if args.only else list(UNITS)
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
        rec(ev="e1_bench", rows=ROWS, unit=name, **res[name])
    return res


def prof_run(sh):
    for k in range(2):
        sh.load(k, H.shard_rows(weights_g, 0, H.step_inputs(11, 2, users=ROWS)[k]))
    UNITS["D"](sh)
    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
    tid = capture(sh, "D", 1)
    for _ in range(3):
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(mesh)
        ttnn.ReadDeviceProfiler(mesh)
    ttnn.release_trace(mesh, tid)
    rec(ev="prof_done")


rc = 0
try:
    weights_g = H.make_layer(7)
    shard = TwoRow(weights_g)
    if args.mode == "pcc":
        rc = 0 if pcc_run(shard, weights_g) else 3
    elif args.mode == "bench":
        res = bench_run(shard)
        if {"R0", "R1", "R2"} <= set(res):
            rec(ev="e1_situ", rows=ROWS, t_situ_us=round(res["R1"]["median_us"] - res["R0"]["median_us"], 2),
                naive_situ_us=round(res["R2"]["median_us"] - res["R0"]["median_us"], 2))  # fmt: skip
        if {"A", "B", "S", "C", "D", "K"} <= set(res):
            t_b2b, t_situ = res["A"]["median_us"], res["B"]["median_us"] - res["S"]["median_us"]
            rec(ev="e1_summary", rows=ROWS, t_b2b_us=t_b2b, t_situ_us=round(t_situ, 2), copy_us=res["K"]["median_us"],
                naive_b2b_us=res["C"]["median_us"], naive_situ_us=round(res["D"]["median_us"] - res["S"]["median_us"], 2))  # fmt: skip
    else:
        prof_run(shard)
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed", terminated=stop)
sys.exit(rc)
