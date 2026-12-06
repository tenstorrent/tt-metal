# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn L-B smoke (``QWEN4_GDN_ROWBASE``): call 2 on the SAME projection with row bases, against the stock two-row chain with the shift programs, BIT for bit.  One chip OR the simulator.

  stock      ``shift.up`` (0/1 matmul), ``gdn_step(x rows)``, ``ttnn.copy(state, snap)``, ``gdn_step(shifted d rows)``, ``shift.down``, ``ttnn.add``  (state = S2, snap = S1, both = outA | outB rows)
  candidate  ``gdn_step(x rows)`` [-> snap with --snapout 1], ``gdn_step(SAME proj, in_row_base = B, out_row_base = B)`` writing rows B..2B-1 of the SAME out tensor

Same projection (x rows 0..B-1, d rows B..2B-1, random FINITE junk in rows >= 2B), ring history, taps, S0.  Compared: S1 (snap), S2 (state), the whole 32-row gated output, ring scratch rows w1 / w2
(live rows).  The candidate keeps the d rows (and junk) in the other tile rows where the stock chain has zeros: the live lanes must not care.  ``--digests F``: sha256 per step, written when F does not exist
(the sim), compared when it does (silicon).  ``--mutant`` (HOST breaks, the kernel mutants are ``rowbase_mutants.sh``): ``no_in_base`` (call 2 without in_row_base: reads the x rows again), ``no_out_base``
(call 2 without out_row_base: overwrites rows 0..B-1).  Prints ``ROWBASE PASS`` / ``FAIL``.  p3 preset as the model (``QWEN4_GDN_P3`` default 1); B <= 16."""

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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import RowShift  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--steps", type=int, default=1)
ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--digests", default=None)
ap.add_argument("--mutant", default="", choices=["", "no_in_base", "no_out_base"])
ap.add_argument("--snapout", type=int, default=1, help="candidate also uses L-A (call 1 -> snap, call 2 snap -> state)")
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


W = H.PROJECTION_WIDTH
shift = RowShift(mesh, ROWS)
proj = up(torch.zeros(1, 1, 32, W), ttnn.bfloat16, L1)


def view(t):
    return (
        t if ROWS == 32 else ttnn.reshape(t, ttnn.Shape([1, 1, ROWS, t.shape[-1]]), ttnn.Shape([1, 1, 32, t.shape[-1]]))
    )


class Seq:
    """One of the two sequences: its own state, snap, scratch rows w1 (L1) / w2 (DRAM, the model's placement) and output tensors."""

    def __init__(self, poison_snap):
        self.state = gdn_p3.alloc_state(mesh, ROWS, state0)
        nan = torch.full((ROWS, D.HEADS, D.HEAD_DIM, D.HEAD_DIM), float("nan")) if poison_snap else None
        self.snap = gdn_p3.alloc_state(mesh, ROWS, nan)
        self.w1, self.w2 = zero_ring(L1), zero_ring(DRAM)
        self.out = up(torch.zeros(1, 1, 32, D.VALUE_WIDTH), ttnn.bfloat16, L1)  # dead rows zero, as GdnShard.out
        self.out2 = up(torch.zeros(1, 1, 32, D.VALUE_WIDTH), ttnn.bfloat16, L1)

    def stock(self):
        proj2 = shift.up(proj)
        gs.run(view(proj), r_dev, self.w1, taps_dev, constants, norm_dev, self.state, self.out)
        ttnn.copy(self.state, self.snap)
        gs.run(
            view(proj2), [r_dev[1], r_dev[2], self.w1], self.w2, taps_dev, constants, norm_dev, self.state, self.out2
        )
        lo = shift.down(self.out2)
        self.both = ttnn.add(self.out, lo, memory_config=L1)
        ttnn.deallocate(lo)
        ttnn.deallocate(proj2)

    def call1(self):
        kw = dict(recurrent_out=self.snap) if args.snapout else {}
        gs.run(view(proj), r_dev, self.w1, taps_dev, constants, norm_dev, self.state, self.out, **kw)
        if not args.snapout:
            ttnn.copy(self.state, self.snap)

    def call2(self):
        kw = dict(in_row_base=ROWS, out_row_base=ROWS)
        if args.mutant == "no_in_base":
            kw.pop("in_row_base")
        if args.mutant == "no_out_base":
            kw.pop("out_row_base")
        s_in, kw2 = (self.snap, dict(recurrent_out=self.state)) if args.snapout else (self.state, {})
        gs.run(
            view(proj),
            [r_dev[1], r_dev[2], self.w1],
            self.w2,
            taps_dev,
            constants,
            norm_dev,
            s_in,
            self.out,
            **kw,
            **kw2,
        )


stock, cand = Seq(False), Seq(True)
rec(
    ev="open", label=args.label, args=vars(args), preset=os.environ.get("QWEN4_GDN_PRESET"), p3=gdn_p3.enabled(),
    split=gs.SPLIT_TILES, out_split=gs.OUT_SPLIT, kernel_dir=os.environ.get("QWEN4_GDN_KERNEL_DIR"), mutant=args.mutant,
)  # fmt: skip

xa = H.step_inputs(args.seed, args.steps, users=ROWS)
xb = H.step_inputs(args.seed + 100, args.steps, users=ROWS)
DIGESTS = json.load(open(args.digests)) if args.digests and os.path.exists(args.digests) else {}
NEW = {}
passed = True
g = torch.Generator().manual_seed(args.seed)
for t in range(args.steps):
    rows = torch.zeros(32, W)
    rows[:ROWS] = H.shard_rows(weights, 0, xa[t])
    rows[ROWS : 2 * ROWS] = H.shard_rows(weights, 0, xb[t])
    if 2 * ROWS < 32:
        rows[2 * ROWS :] = torch.randn(32 - 2 * ROWS, W, generator=g)  # finite junk rows: the live lanes must not care
    ttnn.copy_host_to_device_tensor(host_tile(rows.reshape(1, 1, 32, W)), proj)
    s0 = gdn_p3.read_state(cand.state)
    rec(ev="launch", step=t)
    stock.stock()
    cand.call1()
    ttnn.synchronize_device(mesh)
    s1_stock, s1_cand = gdn_p3.read_state(stock.snap), gdn_p3.read_state(cand.snap)
    c1 = dict(
        s1_bits=same(s1_stock, s1_cand), s1_finite=bool(torch.isfinite(s1_cand).all()),
        state_untouched=same(gdn_p3.read_state(cand.state), s0) if args.snapout else True,
        w1_bits=same(down(stock.w1), down(cand.w1)),
    )  # fmt: skip
    cand.call2()
    ttnn.synchronize_device(mesh)
    s2_stock, s2_cand = gdn_p3.read_state(stock.state), gdn_p3.read_state(cand.state)
    both, out = down(stock.both), down(cand.out)
    c2 = dict(
        s2_bits=same(s2_stock, s2_cand), snap_still_s1=same(gdn_p3.read_state(cand.snap), s1_stock),
        s2_finite=bool(torch.isfinite(s2_cand).all()), out_bits=same(both, out), out_x_bits=same(both[..., :ROWS, :], out[..., :ROWS, :]),
        out_d_bits=same(both[..., ROWS : 2 * ROWS, :], out[..., ROWS : 2 * ROWS, :]), out_dead_zero=bool((out[..., 2 * ROWS :, :] == 0).all()),
        w2_bits=same(down(stock.w2), down(cand.w2)), s2_maxabs=float((s2_stock - s2_cand).abs().max()),
    )  # fmt: skip
    # diagnostics (not part of the verdict): rows == 1 runs the stock whole-tile writer, which copies the gated tile's non-lane rows (uninitialised L1 on silicon, zero on the sim) into
    # out rows 1..31, in the stock reference AND in the candidate's call 1, so the rows >= 1 compare is only meaningful for rows >= 2
    diag = dict(
        stock_dead_zero=bool((both[..., 2 * ROWS :, :] == 0).all()), stock_finite=bool(torch.isfinite(both).all()),
        cand_finite=bool(torch.isfinite(out).all()),
        d_rows_maxabs=float((both[..., ROWS : 2 * ROWS, :] - out[..., ROWS : 2 * ROWS, :]).abs().nan_to_num(float("inf")).max()),
    )  # fmt: skip
    ok = all(v for k, v in {**c1, **c2}.items() if k != "s2_maxabs")
    digests = {
        "s1": sha(s1_cand),
        "s2": sha(s2_cand),
        "out": sha(out),
        "w1": sha(down(cand.w1)),
        "w2": sha(down(cand.w2)),
    }
    NEW[str(t)] = digests
    if DIGESTS:
        dig_ok = DIGESTS.get(str(t)) == digests
        ok = ok and dig_ok
        c2["digests_equal"] = dig_ok
    rec(ev="step", step=t, rows=ROWS, **c1, **c2, diag=diag, passed=ok)
    passed = passed and ok
if not DIGESTS and args.digests and not args.mutant and passed:
    json.dump(NEW, open(args.digests, "w"), indent=1)
    rec(ev="digests_written", path=args.digests)
rec(ev="done", rows=ROWS, steps=args.steps, passed=passed)
print("ROWBASE PASS" if passed else "ROWBASE FAIL", flush=True)
ttnn.close_mesh_device(mesh)
sys.exit(0 if passed else 3)
