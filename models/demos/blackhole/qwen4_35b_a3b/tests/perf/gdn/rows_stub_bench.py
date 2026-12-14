# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A0 (KSPEC_KERNEL_PLAN.md s6 gate 2): per-layer time of the multi-row GDN stub on ONE chip, trace replay, B = 4 and 8 (one item per core).

``QWEN4_GDN_ROWS_STUB=R`` makes ``gdn_step`` run the recurrence of every item R times on the L1-resident state (compute.cpp, timing only, not chained).  This script captures one trace of
``--calls`` back-to-back ``gdn_step`` calls per (rows, R) on real-shape layer-0-style weights with a realistic warm state, replays the traces in ALTERNATING windows (R order rotates every
round, so drift hits every R alike) and reports the median us per call:

  t_R              one launch with R rows         (the 8-row layer time of the plan = t_8)
  slope            (t_R - t_1) / (R - 1)          us per extra row per layer          (x 30 layers = ms per round per extra row)
  serial_8         8 x t_1                        today's chain: one launch per row   (the plan quotes 572 us at B=4, 71.5 us/row)
  state roofline   read + write of the rows x 8 x 64 KB fp32 state at 455 GB/s         (80 % rule applies to the state-bytes part only)

PASS (plan, G-A0): t_8 <= 200 us AND slope <= 17 us/layer (0.5 ms/round at 30 layers).  A miss by more than 1.5x (t_8 > 300 us or slope > 25.5 us) ends the multi-row-GDN track (stop rule).
This is the optimistic bound of the recurrence zone: it leaves out the per-row extraction of k_j / q_j / v_j / decay_j / beta_j from the row tile, the per-row conv / l2 / gates / gated norm (vectorised
over the rows of one tile in the real design) and the pending-record write; the report says so.

Run on one claimed chip:  chips.sh run <task> -- python <this file> --label ga0 [--rows 4,8] [--reps 1,2,4,8]
Prints one JSON line per record (also appended to the log).  SIGTERM stops after the current window."""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)  # the JIT resolves relative kernel paths against the cwd first
sys.path.insert(0, str(REPO))
# the stub's host checks (gdn_step.check_rows_stub): one item per core, every state CB one item deep; set before gdn_step is imported
os.environ.setdefault("QWEN4_GDN_DEPTH_OUT", "1")
os.environ.setdefault("QWEN4_GDN_DEPTH_IN_ITEMS", "1")

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()  # before gdn_step is imported, as the model does
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", default="4,8", help="lanes B to measure (one item per core: 8 heads x B <= core count)")
ap.add_argument("--reps", default="1,2,4,8", help="stub repetition counts; must contain 1 and 8")
ap.add_argument("--calls", type=int, default=20, help="gdn_step calls per captured trace")
ap.add_argument("--secs", type=float, default=12.0, help="replay seconds per rows value")
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--out", default=None)
args = ap.parse_args()
ROWS_LIST = [int(r) for r in args.rows.split(",")]
REPS = [int(r) for r in args.reps.split(",")]
assert 1 in REPS and 8 in REPS, "G-A0 compares R = 8 with R = 1"

T_PASS_US, SLOPE_PASS_US, STOP_FACTOR = 200.0, 17.0, 1.5  # KSPEC_KERNEL_PLAN.md s6 gate 2 and stop rule
OUT = args.out or f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl"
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
rec(
    ev="open", label=args.label, visible=os.environ.get("TT_VISIBLE_DEVICES"), cache=os.environ.get("TT_METAL_CACHE"),
    grid=str(mesh.compute_with_storage_grid_size()), args=vars(args), preset=os.environ.get("QWEN4_GDN_PRESET"),
    depth_in=gs.DEPTH_IN, depth_out=gs.DEPTH_OUT, depth_in_items=gs.depth_in_items_enabled(),
)  # fmt: skip


def up(t, dtype, mem=DRAM):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep)


def host_tile(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)


weights = H.make_layer(7)
taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
constants = gs.constant_tiles(
    mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
)
taps_dev = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)


class Layer:
    """One layer at B = rows: a realistic warm state and ring (4 warm-up tokens through the 1-row host reference), the projection row of the next token."""

    def __init__(self, rows):
        self.rows = rows
        warm = [H.shard_rows(weights, 0, x) for x in H.step_inputs(args.seed + 50, 4, users=rows)]
        ring_host, state0 = H.HostRing(rows), torch.zeros(rows, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
        for row in warm:
            state0, *_ = gs.reference_step(row, ring_host.push(row), list(taps), dt_bias, neg_exp_a, norm, state0)
        self.ring = [up(torch.zeros(1, 1, rows, D.QKV_WIDTH), ttnn.bfloat16, L1) for _ in range(3)]
        for slot, rows_host in zip(self.ring, ring_host.rows[:3]):
            ttnn.copy_host_to_device_tensor(host_tile(rows_host.reshape(1, 1, rows, -1)), slot)
        self.newest = up(torch.zeros(1, 1, rows, D.QKV_WIDTH), ttnn.bfloat16, L1)
        self.proj = up(torch.zeros(1, 1, rows, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)
        x_row = H.shard_rows(weights, 0, H.step_inputs(args.seed, 1, users=rows)[0])
        ttnn.copy_host_to_device_tensor(host_tile(x_row.reshape(1, 1, rows, -1)), self.proj)
        self.state = gdn_p3.alloc_state(mesh, rows, state0)
        self.out = fp.allocate((1, 1, rows, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)

    def call(self, R):
        os.environ["QWEN4_GDN_ROWS_STUB"] = str(R)
        gs.run(self.proj, self.ring, self.newest, taps_dev, constants, norm_dev, self.state, self.out)


def state_bound_us(rows, gbps=455.0):
    return 2 * rows * D.HEADS * D.HEAD_DIM * D.HEAD_DIM * 4 / (gbps * 1e3)


def measure(rows):
    lay = Layer(rows)
    for R in REPS:  # compile + warm every variant eagerly (the stub is a different program per R)
        lay.call(R)
        ttnn.synchronize_device(mesh)
    traces = {}
    for R in REPS:
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        keep = [lay.call(R) for _ in range(args.calls)]
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        traces[R] = tid
        del keep
    wins = {R: [] for R in REPS}
    t_end, rnd = time.time() + args.secs, 0
    while time.time() < t_end and not stop:
        order = REPS[rnd % len(REPS) :] + REPS[: rnd % len(REPS)]
        if rnd % 2:
            order = order[::-1]
        for R in order:
            t0 = time.perf_counter()
            for _ in range(10):
                ttnn.execute_trace(mesh, traces[R], cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            wins[R].append((time.perf_counter() - t0) / (10 * args.calls) * 1e6)
        rnd += 1
    for tid in traces.values():
        ttnn.release_trace(mesh, tid)
    med = {R: sorted(w)[len(w) // 2] for R, w in wins.items() if w}
    mn = {R: min(w) for R, w in wins.items() if w}
    t1, t8 = med[1], med[8]
    slope = (t8 - t1) / 7
    slopes = {R: round((med[R] - t1) / (R - 1), 2) for R in med if R > 1}
    bound = state_bound_us(rows)
    verdict = "PASS" if t8 <= T_PASS_US and slope <= SLOPE_PASS_US else "FAIL"
    if t8 > STOP_FACTOR * T_PASS_US or slope > STOP_FACTOR * SLOPE_PASS_US:
        verdict = "FAIL_STOP (> 1.5x the pre-registered number: ends the multi-row GDN track)"
    rec(
        ev="ga0", rows=rows, windows={R: len(w) for R, w in wins.items()}, median_us={R: round(v, 2) for R, v in med.items()},
        min_us={R: round(v, 2) for R, v in mn.items()}, t1_us=round(t1, 2), t8_us=round(t8, 2), slope_us_per_row=round(slope, 2),
        slopes_us=slopes, serial8_us=round(8 * t1, 2), speedup_vs_serial8=round(8 * t1 / t8, 2),
        slope_ms_per_round_30_layers=round(slope * 30 / 1000, 3), state_bound_us_455=round(bound, 1),
        state_bound_pct_of_t1=round(100 * bound / t1, 1), state_bound_pct_of_t8=round(100 * bound / t8, 1),
        pass_rule=dict(t8_us_max=T_PASS_US, slope_us_max=SLOPE_PASS_US), verdict=verdict,
        optimistic_bound="recurrence zone x R only: no per-row k/q/v/decay/beta extraction, no per-row conv/l2/gates/gated norm, no pending-record write",
    )  # fmt: skip
    return verdict


rc, verdicts = 0, {}
try:
    for rows in ROWS_LIST:
        if stop:
            break
        verdicts[rows] = measure(rows)
        rc = rc or (0 if verdicts[rows] == "PASS" else 3)
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed", terminated=stop, verdicts=verdicts)
sys.exit(rc)
