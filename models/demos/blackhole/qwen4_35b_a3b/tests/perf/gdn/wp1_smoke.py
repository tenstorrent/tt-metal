# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP1 FIRST SMOKE of the serial 2-row ``gdn_step2`` on ONE chip, exactly as the audit lists (audits/gdn_step2_audit_1.md "First smoke"): defaults
only (no trace, no knob changes unless the variant is the point), projA / projB / ring / taps in L1, ``sel`` mixed 0/1 words in DRAM, every input row
finite (zero padding), NaN only in the UNSELECTED state slot.  One variant per process.

  --rows N        lanes (1 -> 4 -> 16 -> 32)
  --steps 1|2     2 = a second step after ``commit_step`` (sel xor accept + ring fix-up from ONE accept tensor), checked against the host model
  Before the launch it logs: l1 bytes, the per-core work table, every tensor address, the sel words.  After: both state slots (S1 in slot sel,
  S2 in the other) per lane vs ``gdn_step2.reference_two_row`` through the host protocol model, stage rows (bit exact), outA / outB, ring and sel
  unchanged.  Gate: PCC >= 0.99998 per state slot.

  env: TT_METAL_OPERATION_TIMEOUT_SECONDS=30 TT_METAL_WATCHER=5 QWEN4_GDN2_OPT=Os (the watcher's text growth: O2 would not fit the kernel config buffer) ; run: chips.sh run b2-gdn -- timeout -s TERM 120 python .../wp1_smoke.py --label X --rows 4
"""

import argparse
import hashlib
import json
import os
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.tests.gdn_two_row_model import TwoRowShard  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step2 as g2  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--steps", type=int, default=1)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument(
    "--stage-dram",
    default="",
    choices=["", "b", "ab"],
    help="A3-5 plan: the staged rows B (b) or A and B (ab) in DRAM interleaved tensors instead of L1 (the kernel writes whole tile pages and never reads them back), so the "
    "40-layer model keeps today's four persistent L1 ring tensors",
)
ap.add_argument(
    "--digests",
    default=None,
    help="sha256 of S1, S2, outA, outB, stage rows per step: written if the file does not exist (a sim run), else compared (the silicon first run vs the sim)",
)
ap.add_argument(
    "--vs-naive",
    action="store_true",
    help="also run the stock gdn_step twice (token A, snapshot copy, token B) on the same device S0 / ring / projections and compare S1, S2, outA, outB, stage rows BIT for BIT with gdn_step2",
)
ap.add_argument(
    "--sel-offset", type=int, default=1, help="sel[lane] = (lane + offset) % 2: lane 0 reads slot 1 by default"
)
args = ap.parse_args()
ROWS = args.rows
GATE = 0.99998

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


def lane_pcc(a, b):
    return min(H.pcc(a[u], b[u]) for u in range(a.shape[0]))


# ---- host state: 4 warm-up tokens through the 1-row reference give a realistic committed state and ring
weights = H.make_layer(7)
taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
warm = [H.shard_rows(weights, 0, x) for x in H.step_inputs(args.seed + 50, 4, users=ROWS)]
ring_host, state0 = H.HostRing(ROWS), torch.zeros(ROWS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
for row in warm:
    older = ring_host.push(row)
    state0, *_ = gs.reference_step(row, older, list(taps), dt_bias, neg_exp_a, norm, state0)
model = TwoRowShard(weights, 0, ROWS)
model.ring = [r.clone() for r in ring_host.rows]
sel_host = (torch.arange(ROWS) + args.sel_offset) % 2
model.sel = sel_host.clone()
lanes = torch.arange(ROWS)
model.slots[sel_host, lanes] = state0
poisoned = model.slots.clone()
poisoned[1 - sel_host, lanes] = float("nan")  # the UNSELECTED slot: the kernel must never read it

# ---- device tensors (the model's placement: projections / ring / taps / outputs in L1)
proj_a = up(torch.zeros(1, 1, ROWS, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)
proj_b = up(torch.zeros(1, 1, ROWS, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)
ring_dev = g2.alloc_ring2(mesh, ROWS, L1)  # R0, R1, R2, SA, SB: distinct, zero-filled
for _i, _flag in ((3, "a" in args.stage_dram), (4, "b" in args.stage_dram)):
    if _flag:
        ttnn.deallocate(ring_dev[_i])
        ring_dev[_i] = up(torch.zeros(1, 1, ROWS, D.QKV_WIDTH), ttnn.bfloat16, DRAM)
for slot, rows_host in zip(ring_dev[:3], model.ring):
    ttnn.copy_host_to_device_tensor(host_tile(rows_host.reshape(1, 1, ROWS, -1)), slot)
taps_dev = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
constants = gs.constant_tiles(
    mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
)
norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
state = g2.alloc_state2(mesh, ROWS, poisoned)
sel = g2.alloc_sel(mesh, values=sel_host)
out_a = fp.allocate((1, 1, ROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
out_b = fp.allocate((1, 1, ROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)

rec(ev="open", label=args.label, args=vars(args), visible=os.environ.get("TT_VISIBLE_DEVICES"),
    knobs={k: v for k, v in os.environ.items() if k.startswith(("QWEN4_GDN2", "TT_METAL_WATCHER", "TT_METAL_OPERATION"))},
    split=g2.SPLIT_TILES, out_split=g2.OUT_SPLIT, depth_in=g2.DEPTH_IN, chunk=g2.STATE_CHUNK, footprint=g2.FOOTPRINT)  # fmt: skip
info = g2.describe(
    ROWS, mesh, proj_a=proj_a, proj_b=proj_b, r0=ring_dev[0], r1=ring_dev[1], r2=ring_dev[2], stage_a=ring_dev[3], stage_b=ring_dev[4],
    state=state, sel=sel, out_a=out_a, out_b=out_b, norm=norm_dev,
)  # fmt: skip
rec(ev="describe", sel=sel_host.tolist(), **info)

# the negative checks of the host asserts (no launch): each must raise
dram_proj = ttnn.from_torch(torch.zeros(1, 1, ROWS, H.PROJECTION_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                            memory_config=DRAM, mesh_mapper=rep)  # fmt: skip
tile_sel = ttnn.from_torch(torch.zeros(1, 1, 32, 32, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=DRAM, mesh_mapper=rep)  # fmt: skip
common = (ring_dev[:3], ring_dev[3], ring_dev[4], taps_dev, constants, norm_dev, state)
KW = (
    {"l1_budget": g2.MODEL_L1_BUDGET} if g2.FOOTPRINT == "model" else {}
)  # run2 with footprint=model refuses a missing L1 budget (a ValueError would mask the negatives)
for name, call in (
    ("c3_dram_projection", lambda: g2.run2(dram_proj, proj_b, *common, sel, out_a, out_b, **KW)),
    ("c2_tile_sel", lambda: g2.run2(proj_a, proj_b, *common, tile_sel, out_a, out_b, **KW)),
    ("c5_stage_aliases_ring", lambda: g2.run2(proj_a, proj_b, ring_dev[:3], ring_dev[2], ring_dev[4], taps_dev, constants, norm_dev,
                                              state, sel, out_a, out_b, **KW)),
):  # fmt: skip
    try:
        call()
        rec(ev="negative", name=name, raised=False)
        sys.exit(5)
    except ValueError as e:
        rec(ev="negative", name=name, raised=True, msg=str(e)[:120])
ttnn.deallocate(dram_proj)
ttnn.deallocate(tile_sel)


def naive_compare(s0_dev, s1_dev, s2_dev, pa, pb, ring, o_a, o_b):
    """Two stock ``gdn_step`` calls on the same inputs (ring R0..R2 older, A then B, state in place, S1 snapshotted by a copy) against gdn_step2's results, bitwise."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3

    st = gdn_p3.alloc_state(mesh, ROWS, s0_dev)
    snap = gdn_p3.alloc_state(mesh, ROWS)
    z = lambda: up(torch.zeros(1, 1, ROWS, D.QKV_WIDTH), ttnn.bfloat16, L1)  # noqa: E731
    sa, sb = z(), z()
    oa = fp.allocate((1, 1, ROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
    ob = fp.allocate((1, 1, ROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)
    r0, r1, r2 = ring[:3]
    gs.run(pa, [r0, r1, r2], sa, taps_dev, constants, norm_dev, st, oa)
    ttnn.copy(st, snap)
    gs.run(pb, [r1, r2, sa], sb, taps_dev, constants, norm_dev, st, ob)
    ttnn.synchronize_device(mesh)
    n1, n2 = gdn_p3.read_state(snap), gdn_p3.read_state(st)
    same = lambda a, b: bool(torch.equal(a, b))  # noqa: E731
    out = dict(
        naive_s1_bits=same(n1, s1_dev), naive_s2_bits=same(n2, s2_dev),
        naive_out_a_bits=same(down(oa), down(o_a)), naive_out_b_bits=same(down(ob), down(o_b)),
        naive_stage_a_bits=same(down(sa), down(ring[3])), naive_stage_b_bits=same(down(sb), down(ring[4])),
        naive_s1_maxabs=float((n1 - s1_dev).abs().max()), naive_s2_maxabs=float((n2 - s2_dev).abs().max()),
    )  # fmt: skip
    for t_ in (st, snap, sa, sb, oa, ob):
        ttnn.deallocate(t_)
    return out


inputs = {
    "proj_a": proj_a,
    "proj_b": proj_b,
    "r0": ring_dev[0],
    "r1": ring_dev[1],
    "r2": ring_dev[2],
    "sa": ring_dev[3],
    "sb": ring_dev[4],
}
xa = H.step_inputs(args.seed, args.steps, users=ROWS)
xb = H.step_inputs(args.seed + 100, args.steps, users=ROWS)
passed = True
DIGESTS = json.load(open(args.digests)) if args.digests and os.path.exists(args.digests) else {}
DIGESTS_NEW = not DIGESTS
for t in range(args.steps):
    row_a, row_b = H.shard_rows(weights, 0, xa[t]), H.shard_rows(weights, 0, xb[t])
    ttnn.copy_host_to_device_tensor(host_tile(row_a.reshape(1, 1, ROWS, -1)), proj_a)
    ttnn.copy_host_to_device_tensor(host_tile(row_b.reshape(1, 1, ROWS, -1)), proj_b)
    g2.assert_finite(**inputs)  # C6: every row finite (the unselected state slot is the only NaN)
    sel_before = model.sel.clone()
    ring_before = [r.clone() for r in model.ring]
    gated_a, gated_b = model.step(
        row_a, row_b
    )  # the host protocol model = the kernel's contract (and the oracle chain)
    rec(ev="launch", step=t, sel=sel_before.tolist())
    if args.vs_naive:
        s0_dev = g2.read_state2(state, ROWS)[
            sel_before, lanes
        ]  # the device bits of S0 (the selected slot; the other one is poison)
    g2.run2(
        proj_a, proj_b, ring_dev[:3], ring_dev[3], ring_dev[4], taps_dev, constants, norm_dev, state, sel, out_a, out_b,
        **KW,
    )  # fmt: skip
    ttnn.synchronize_device(mesh)
    both = g2.read_state2(state, ROWS)
    s1_dev, s2_dev = (
        both[sel_before, lanes],
        both[1 - sel_before, lanes],
    )  # S1 in place over S0 (slot sel), S2 in the other
    s1_ref, s2_ref = model.slots[sel_before, lanes], model.slots[1 - sel_before, lanes]
    res = dict(
        ev="step", step=t, rows=ROWS,
        s1_pcc=H.pcc(s1_dev, s1_ref), s1_lane_min=lane_pcc(s1_dev, s1_ref),
        s2_pcc=H.pcc(s2_dev, s2_ref), s2_lane_min=lane_pcc(s2_dev, s2_ref),
        s1_finite=bool(torch.isfinite(s1_dev).all()), s2_finite=bool(torch.isfinite(s2_dev).all()),
        s1_ne_s2=bool(not torch.equal(s1_dev, s2_dev)),
        out_a_pcc=H.pcc(down(out_a).reshape(ROWS, -1), gated_a), out_b_pcc=H.pcc(down(out_b).reshape(ROWS, -1), gated_b),
        stage_a_exact=bool(torch.equal(down(ring_dev[3]).reshape(ROWS, -1).bfloat16(), row_a[:, : D.QKV_WIDTH])),
        stage_b_exact=bool(torch.equal(down(ring_dev[4]).reshape(ROWS, -1).bfloat16(), row_b[:, : D.QKV_WIDTH])),
        ring_unchanged=all(
            torch.equal(down(r).reshape(ROWS, -1).bfloat16(), want) for r, want in zip(ring_dev[:3], ring_before)
        ),
        sel_unchanged=bool(torch.equal(ttnn.to_torch(sel).reshape(-1)[:ROWS].long(), sel_before)),
    )  # fmt: skip
    dig = {
        n: hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
        for n, x in dict(s1=s1_dev, s2=s2_dev, out_a=down(out_a), out_b=down(out_b), sa=down(ring_dev[3]), sb=down(ring_dev[4])).items()
    }  # fmt: skip
    if args.digests:
        if str(t) in DIGESTS:
            res["sim_digests_equal"] = DIGESTS[str(t)] == dig
        else:
            DIGESTS[str(t)] = dig
    if args.vs_naive:
        res.update(naive_compare(s0_dev, s1_dev, s2_dev, proj_a, proj_b, ring_dev, out_a, out_b))
    res["per_slot_gate"] = bool(min(res["s1_pcc"], res["s2_pcc"]) >= GATE)
    res["passed"] = bool(
        res["per_slot_gate"] and res["s1_finite"] and res["s2_finite"] and res["s1_ne_s2"] and res["stage_a_exact"]
        and res["stage_b_exact"] and res["ring_unchanged"] and res["sel_unchanged"] and min(res["out_a_pcc"], res["out_b_pcc"]) >= 0.9999
        and res.get("sim_digests_equal", True)
    )  # fmt: skip
    rec(**res)
    if not res["passed"]:
        bad = [
            (int(u), int(h)) for u in range(ROWS) for h in range(D.HEADS) if H.pcc(s2_dev[u, h], s2_ref[u, h]) < GATE
        ][:12]
        rec(ev="bad_items_s2", items=bad)
        passed = False
        break
    if t + 1 < args.steps:  # the verify: a mixed accept pattern, ONE accept tensor for sel and the ring
        accept = (torch.arange(ROWS) + t) % 2 if ROWS > 1 else torch.tensor([t % 2])
        g2.commit_step(sel, ring_dev[:3], ring_dev[3], ring_dev[4], g2.alloc_sel(mesh, values=accept), ROWS)
        ttnn.synchronize_device(mesh)
        model.commit(accept.bool())
        ring_ok = all(
            torch.equal(down(r).reshape(ROWS, -1).bfloat16(), want) for r, want in zip(ring_dev[:3], model.ring)
        )
        sel_ok = bool(torch.equal(ttnn.to_torch(sel).reshape(-1)[:ROWS].long(), model.sel))
        rec(ev="commit", step=t, accept=accept.tolist(), sel=model.sel.tolist(), sel_ok=sel_ok, ring_ok=ring_ok)
        if not (sel_ok and ring_ok):
            passed = False
            break
if args.digests and DIGESTS_NEW:
    json.dump(DIGESTS, open(args.digests, "w"))
rec(ev="done", rows=ROWS, steps=args.steps, passed=passed)
ttnn.close_mesh_device(mesh)
sys.exit(0 if passed else 3)
