# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn L-A smoke (``QWEN4_GDN_SNAPOUT``): the redirected state write against the stock call sequence, BIT for bit.  One chip OR the simulator (``bin/sim.sh run``).

  stock    ``gdn_step(x rows)`` in place, ``ttnn.copy(state, snap)``, ``gdn_step(d rows)`` in place          (state = S2, snap = S1)
  redirect ``gdn_step(x rows, recurrent_out=snap)`` (state untouched), ``gdn_step(d rows, state=snap, recurrent_out=state)``   (same final buffers)

Same projections, ring history, taps and S0 for both; every buffer the redirect writes is NaN-poisoned first (snap), so a tile that is never written shows.  Per step: after call 1
state == S0 (read only) and snap == the stock snapshot; after call 2 state == the stock S2, snap == S1, both outputs and both ring scratch rows identical.  ``--steps 2`` chains
(the second step starts from the S2 the first wrote).  ``--digests F``: sha256 of S1, S2, outA, outB, w1, w2 per step, written when F does not exist (the sim), compared when it does (silicon).
``--mutant read_state | write_snap`` deliberately breaks the HOST sequence (call 2 in place / S2 into a third tensor) (the kernel mutants are ``snapout_mutants.sh``); the smoke must then FAIL.  Prints ``SNAPOUT PASS`` / ``FAIL``.
The p3 preset (the model's default, reader writes the state tail on NoC 1) is selected as in the model: ``QWEN4_GDN_P3`` (default 1).  Set ``QWEN4_GDN_P3=0`` for the writer-only path."""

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
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3  # noqa: E402

gdn_p3.configure()  # before gdn_step is imported, as the model does
from models.demos.blackhole.qwen4_35b_a3b.tests import gdn_harness as H  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--steps", type=int, default=1)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--digests", default=None)
ap.add_argument("--mutant", default="", choices=["", "read_state", "write_snap"])
ap.add_argument(
    "--fence", default="none", choices=["none", "fit", "clash", "new_end"]
)  # QWEN4_GDN_DEPTH_IN_ITEMS footprint check, see place_fence
ap.add_argument("--expect", default="run", choices=["run", "clash"])
args = ap.parse_args()
ROWS = args.rows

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


def sha(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


# ---- host state: 4 warm-up tokens through the 1-row reference give a realistic committed state and ring (as wp1_smoke)
weights = H.make_layer(7)
taps, dt_bias, neg_exp_a, norm, _ = H.shard_constants(weights, 0)
warm = [H.shard_rows(weights, 0, x) for x in H.step_inputs(args.seed + 50, 4, users=ROWS)]
ring_host, state0 = H.HostRing(ROWS), torch.zeros(ROWS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM)
for row in warm:
    older = ring_host.push(row)
    state0, *_ = gs.reference_step(row, older, list(taps), dt_bias, neg_exp_a, norm, state0)

zero_ring = lambda mem: up(torch.zeros(1, 1, ROWS, D.QKV_WIDTH), ttnn.bfloat16, mem)  # noqa: E731
r_dev = [
    zero_ring(L1) for _ in range(3)
]  # a, b, c: the committed history rows (read only), the V2 layer's ring placement
for slot, rows_host in zip(r_dev, ring_host.rows[:3]):
    ttnn.copy_host_to_device_tensor(host_tile(rows_host.reshape(1, 1, ROWS, -1)), slot)
taps_dev = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, L1) for i in range(4)]
constants = gs.constant_tiles(
    mesh, up(dt_bias.reshape(1, 1, 1, -1), ttnn.float32), up(neg_exp_a.reshape(1, 1, 1, -1), ttnn.float32)
)
norm_dev = up(norm.reshape(1, 1, 1, -1), ttnn.bfloat16)
proj_a = up(torch.zeros(1, 1, ROWS, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)
proj_b = up(torch.zeros(1, 1, ROWS, H.PROJECTION_WIDTH), ttnn.bfloat16, L1)
out_mem = lambda: fp.allocate((1, 1, ROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, L1)  # noqa: E731


class Seq:
    """One of the two sequences: its own state, snap, scratch rows w1 (L1) / w2 (DRAM, the model's placement) and outputs."""

    def __init__(self, poison_snap):
        self.state = gdn_p3.alloc_state(mesh, ROWS, state0)
        nan = torch.full((ROWS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM), float("nan")) if poison_snap else None
        self.snap = gdn_p3.alloc_state(mesh, ROWS, nan)
        self.spare = gdn_p3.alloc_state(mesh, ROWS) if args.mutant == "write_snap" else None
        self.w1, self.w2 = zero_ring(L1), zero_ring(DRAM)
        self.oa, self.ob = out_mem(), out_mem()

    def call1(self, redirect):
        gs.run(
            proj_a,
            r_dev,
            self.w1,
            taps_dev,
            constants,
            norm_dev,
            self.state,
            self.oa,
            recurrent_out=self.snap if redirect else None,
        )

    def call2(self, redirect):
        hist = [r_dev[1], r_dev[2], self.w1]
        if not redirect:
            gs.run(proj_b, hist, self.w2, taps_dev, constants, norm_dev, self.state, self.ob)
        elif (
            args.mutant == "read_state"
        ):  # the host bug: call 2 forgets the redirect and updates the committed state in place (S0 -> step(B, S0))
            gs.run(proj_b, hist, self.w2, taps_dev, constants, norm_dev, self.state, self.ob)
        elif (
            args.mutant == "write_snap"
        ):  # the host bug: call 2 reads S1 but writes S2 into a third tensor, the state stays S0
            gs.run(proj_b, hist, self.w2, taps_dev, constants, norm_dev, self.snap, self.ob, recurrent_out=self.spare)
        else:
            gs.run(proj_b, hist, self.w2, taps_dev, constants, norm_dev, self.snap, self.ob, recurrent_out=self.state)


stock, redir = Seq(False), Seq(True)
rec(
    ev="open", label=args.label, args=vars(args), preset=os.environ.get("QWEN4_GDN_PRESET"), p3=gdn_p3.enabled(),
    split=gs.SPLIT_TILES, out_split=gs.OUT_SPLIT, depth_in=gs.DEPTH_IN, depth_out=gs.DEPTH_OUT,
    depth_in_items=gs.depth_in_items_enabled(), early_sig=gs.early_sig_tiles(), taps_packed=gs.taps_packed_enabled(),
    kernel_dir=os.environ.get("QWEN4_GDN_KERNEL_DIR"), mutant=args.mutant,
)  # fmt: skip
rec(
    ev="describe",
    state_mc=str(redir.state.memory_config()),
    snap_mc=str(redir.snap.memory_config()),
    same_mc=redir.state.memory_config() == redir.snap.memory_config(),
)


def place_fence():
    """``--fence``: an L1 buffer on core (0, 0) whose lowest address is the expected end of the static CB region, so the runtime's own "static CBs clash with L1 buffers" check
    measures the footprint: ``fit`` = the first 64 B granule at or above the end the CURRENT flags give (the launch must pass), ``clash`` = one 64 B granule below it (the launch must
    throw, and the log line "static circular buffer region ends at N" must read the expected end), ``new_end`` = the end of the depth = busiest-core-items allocation whatever the
    flag (without QWEN4_GDN_DEPTH_IN_ITEMS=1 the stock allocation must clash with it)."""
    busy = max(w.count for w in gs.head_major_work(ROWS, mesh))
    end = gs.CB_REGION_START + gs.l1_bytes(gs.state_depth(busy))
    target = {"fit": end, "clash": end - 64, "new_end": gs.CB_REGION_START + gs.l1_bytes(busy)}[args.fence]

    def shard(nbytes):
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
        spec = ttnn.ShardSpec(cores, [1, nbytes // 2], ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
        return fp.allocate((1, 1, 1, nbytes // 2), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)

    probe = shard(64)
    top = probe.buffer_address()
    fence = shard(top - target)
    got = fence.buffer_address()
    rec(
        ev="fence", mode=args.fence, busiest_items=busy, expected_end=end, target=target, probe_addr=top, fence_addr=got
    )
    assert target <= got < target + 64, f"fence landed at {got}, wanted {target}"
    return fence, end, got


if args.fence != "none":
    fence_keep, expected_end, fence_addr = place_fence()  # noqa: F841  (kept alive)
if args.expect == "clash":
    assert args.fence != "none"
    try:
        stock.call1(False)
        ttnn.synchronize_device(mesh)
        rec(ev="no_clash", passed=False)
        print("FENCE FAIL (no clash)", flush=True)
        ok = False
    except Exception as e:  # noqa: BLE001
        rec(ev="clash", err=str(e)[:300], expected_end=expected_end, fence_addr=fence_addr, passed=True)
        print("FENCE CLASH", flush=True)
        ok = True
    ttnn.close_mesh_device(mesh)
    sys.exit(0 if ok else 3)

xa = H.step_inputs(args.seed, args.steps, users=ROWS)
xb = H.step_inputs(args.seed + 100, args.steps, users=ROWS)
DIGESTS = json.load(open(args.digests)) if args.digests and os.path.exists(args.digests) else {}
NEW = {}
passed = True
for t in range(args.steps):
    ttnn.copy_host_to_device_tensor(host_tile(H.shard_rows(weights, 0, xa[t]).reshape(1, 1, ROWS, -1)), proj_a)
    ttnn.copy_host_to_device_tensor(host_tile(H.shard_rows(weights, 0, xb[t]).reshape(1, 1, ROWS, -1)), proj_b)
    s0 = gdn_p3.read_state(
        redir.state
    )  # the committed state both sequences start from (identical by construction after step 0)
    rec(ev="launch", step=t)
    # ---- call 1
    stock.call1(False)
    ttnn.copy(stock.state, stock.snap)
    redir.call1(True)
    ttnn.synchronize_device(mesh)
    s1_stock, s1_redir = gdn_p3.read_state(stock.snap), gdn_p3.read_state(redir.snap)
    state_after_1 = gdn_p3.read_state(redir.state)
    c1 = dict(
        state_untouched=same(state_after_1, s0), s1_bits=same(s1_stock, s1_redir), s1_finite=bool(torch.isfinite(s1_redir).all()),
        out_a_bits=same(down(stock.oa), down(redir.oa)), w1_bits=same(down(stock.w1), down(redir.w1)),
    )  # fmt: skip
    # ---- call 2
    stock.call2(False)
    redir.call2(True)
    ttnn.synchronize_device(mesh)
    s2_stock, s2_redir = gdn_p3.read_state(stock.state), gdn_p3.read_state(redir.state)
    s1_after = gdn_p3.read_state(redir.snap)
    c2 = dict(
        s2_bits=same(s2_stock, s2_redir), snap_still_s1=same(s1_after, s1_stock),
        s2_finite=bool(torch.isfinite(s2_redir).all()), s1_ne_s2=not same(s1_redir, s2_redir),
        out_b_bits=same(down(stock.ob), down(redir.ob)), w2_bits=same(down(stock.w2), down(redir.w2)),
        s2_maxabs=float((s2_stock - s2_redir).abs().max()),
    )  # fmt: skip
    ok = all(v for k, v in {**c1, **c2}.items() if k != "s2_maxabs")
    digests = {
        "s1": sha(s1_redir), "s2": sha(s2_redir), "out_a": sha(down(redir.oa)), "out_b": sha(down(redir.ob)),
        "w1": sha(down(redir.w1)), "w2": sha(down(redir.w2)),
    }  # fmt: skip
    NEW[str(t)] = digests
    if DIGESTS:
        dig_ok = DIGESTS.get(str(t)) == digests
        ok = ok and dig_ok
        c2["digests_equal"] = dig_ok
    rec(ev="step", step=t, rows=ROWS, **c1, **c2, passed=ok)
    passed = passed and ok
if not DIGESTS and args.digests and not args.mutant and passed:
    json.dump(NEW, open(args.digests, "w"), indent=1)
    rec(ev="digests_written", path=args.digests)
rec(ev="done", rows=ROWS, steps=args.steps, passed=passed)
print("SNAPOUT PASS" if passed else "SNAPOUT FAIL", flush=True)
ttnn.close_mesh_device(mesh)
sys.exit(0 if passed else 3)
