# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A0 timing stub (``QWEN4_GDN_ROWS_STUB``) smoke: ONE chip OR the simulator (``bin/sim.sh run``).

The stub repeats the recurrence of every item R times on the L1-resident state, every repetition from the same state, k, q, v, decay and beta (NOT chained; KSPEC_KERNEL_PLAN.md
s6 gate 2: timing only).  So the contract to check is small and exact:
  * no hang / no CB protocol deadlock for R in ``--reps`` (the simulator's job: a hang is a C++ spin, ``bin/sim.sh`` has the time box);
  * R = 1 (the stub off) equals the host reference ``gdn_step.reference_step`` (state PCC, gated-output PCC) and the ring slot written;
  * every R > 1 gives BIT-IDENTICAL state, output and ring slot to R = 1 (the dropped repetitions leave no trace, the last one writes the state the writer gets: this also proves the
    snew / outs and state / smm CB pointers stay in step across the extra push / pop cycles, the reason the stub needs one item per core and every state CB one item deep).
Prints ``ROWS_STUB PASS`` / ``ROWS_STUB FAIL``.  Not a check of the deferred write-back or of the accepted-prefix commit: that is the host oracle
(tests/test_gdn_rows_stub_no_device.py) and the real K-A build."""

import argparse
import copy
import json
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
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
ap.add_argument(
    "--rows", type=int, default=4, help="lanes (B); one item per core needs 8 heads x rows <= the core count"
)
ap.add_argument("--reps", default="1,2,8", help="comma list of stub repetition counts; the first must be 1")
ap.add_argument("--seed", type=int, default=5)
args = ap.parse_args()
ROWS = args.rows
REPS = [int(r) for r in args.reps.split(",")]
assert REPS[0] == 1, "the first repetition count is the stub-off reference"

OUT = f"/home/ttuser/ssinghal/qwen4_program/b2/b2-gdn/logs/{args.label}.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT, "a")
# on the simulator a hang sits in the ttsim C++ spin where a Python-level handler never runs: keep SIGTERM's default (kernel-delivered) action there
signal.signal(signal.SIGTERM, signal.SIG_DFL if os.environ.get("TT_METAL_SIMULATOR") else (lambda *_: sys.exit(143)))


def rec(**k):
    s = json.dumps(k, default=str)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
rep = ttnn.ReplicateTensorToMesh(mesh)


def up(t, dtype, mem=DRAM):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep)


def host_tile(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)


def down(t):
    return ttnn.to_torch(t).float()


def same(a, b):
    return bool(torch.equal(a, b))


# ---- host state: 4 warm-up tokens through the 1-row reference give a realistic committed state and ring (as snapout_smoke / wp1_smoke)
weights = H.make_layer(7)
taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
warm = [H.shard_rows(weights, 0, x) for x in H.step_inputs(args.seed + 50, 4, users=ROWS)]
ring_host, state0 = H.HostRing(ROWS), torch.zeros(ROWS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
for row in warm:
    older = ring_host.push(row)
    state0, *_ = gs.reference_step(row, older, list(taps), dt_bias, neg_exp_a, norm, state0)

r_dev = [up(torch.zeros(1, 1, ROWS, D.QKV_WIDTH), ttnn.bfloat16, L1) for _ in range(3)]
for slot, rows_host in zip(r_dev, ring_host.rows[:3]):
    ttnn.copy_host_to_device_tensor(host_tile(rows_host.reshape(1, 1, ROWS, -1)), slot)
taps_dev = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
constants = gs.constant_tiles(
    mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
)
norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
x_row = H.shard_rows(weights, 0, H.step_inputs(args.seed, 1, users=ROWS)[0])
proj = up(torch.zeros(1, 1, ROWS, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)
ttnn.copy_host_to_device_tensor(host_tile(x_row.reshape(1, 1, ROWS, -1)), proj)
rec(
    ev="open", label=args.label, args=vars(args), preset=os.environ.get("QWEN4_GDN_PRESET"), p3=gdn_p3.enabled(),
    depth_in=gs.DEPTH_IN, depth_out=gs.DEPTH_OUT, depth_in_items=gs.depth_in_items_enabled(),
    split=gs.SPLIT_TILES, out_split=gs.OUT_SPLIT, kernel_dir=os.environ.get("QWEN4_GDN_KERNEL_DIR"),
)  # fmt: skip

# host reference of the one row (what R = 1 must equal)
ref_ring = copy.deepcopy(ring_host)
ref_state, ref_gated, *_ = gs.reference_step(
    x_row, ref_ring.push(x_row), list(taps), dt_bias, neg_exp_a, norm, state0.clone()
)

results, passed = {}, True
for R in REPS:
    os.environ["QWEN4_GDN_ROWS_STUB"] = str(R)
    state = gdn_p3.alloc_state(mesh, ROWS, state0)
    w1 = up(torch.zeros(1, 1, ROWS, D.QKV_WIDTH), ttnn.bfloat16, L1)
    out = fp.allocate((1, 1, ROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
    rec(ev="launch", R=R)
    gs.run(proj, r_dev, w1, taps_dev, constants, norm_dev, state, out)
    ttnn.synchronize_device(mesh)
    got = dict(
        state=gdn_p3.read_state(state),
        out=down(out).reshape(ROWS, D.VALUE_WIDTH),
        w1=down(w1).reshape(ROWS, D.QKV_WIDTH),
    )
    ok = all(bool(torch.isfinite(v).all()) for v in got.values())
    if R == 1:
        s_pcc, g_pcc = H.pcc(got["state"], ref_state), H.pcc(got["out"], ref_gated)
        ring_ok = same(got["w1"].to(torch.bfloat16), x_row[:, : D.QKV_WIDTH])
        ok = ok and s_pcc >= 0.9999 and g_pcc >= 0.999 and ring_ok
        rec(ev="ref", R=R, state_pcc=s_pcc, gated_pcc=g_pcc, ring_exact=ring_ok, passed=ok)
    else:
        eq = {k: same(v, results[1][k]) for k, v in got.items()}
        ok = ok and all(eq.values())
        rec(ev="vs_R1", R=R, bit_equal=eq, passed=ok)
    results[R] = got
    passed = passed and ok
rec(ev="done", rows=ROWS, reps=REPS, passed=passed)
print("ROWS_STUB PASS" if passed else "ROWS_STUB FAIL", flush=True)
ttnn.close_mesh_device(mesh)
sys.exit(0 if passed else 3)
