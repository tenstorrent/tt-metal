# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""U1 (D-301 / D-302) on the ttsim SIMULATOR (ONE chip, eager, functional, no timing): the real ``PleLaneRing.tap`` with ``QWEN4_PLE_TAP_L1`` off (DRAM product) and on (L1 product) on a random [9,4,32,2048] ring with random per-lane one-hot
tap masks; the three taps of both calls must be BIT-EQUAL between the two placements (and equal to a torch reference within bf16), the product must really sit in L1 / DRAM (the multiply's output memory config is recorded), and a negative control
(one flipped bit) must be detected.  The sim grid is 12 x 10 = 120 L1 banks (the real chips: 110 -> 21 tiles = 43,008 B per bank instead of 20 = 40,960 B): the no-OOM check on the real grid stays with the chip window (G cells).

  nice -n 19 taskset -c 4-7,12-15 /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run u1_tap -t 1500 -- python models/demos/blackhole/qwen4_35b_a3b/tests/perf/mtp/u1_tap_sim.py [--b 4 8 16]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2 as mv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--b", type=int, nargs="+", default=[4, 8, 16])
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()


def rec(**k):
    print(json.dumps(k), flush=True)


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)
ring_host = torch.randn(mv.SLOTS, mv.STREAMS, mv.ROWS, mv.HIDDEN).bfloat16()
fails = 0
seen = []
orig_mul = ttnn.multiply


def spy(a, b, **kw):
    out = orig_mul(a, b, **kw)
    seen.append(out.memory_config().buffer_type)
    return out


ttnn.multiply = spy


def taps(env, B, pos):
    """The six taps (2 calls x 3) of a ring built under ``env``, as host float tensors; also the buffer type of every product."""
    if env is None:
        os.environ.pop("QWEN4_PLE_TAP_L1", None)
    else:
        os.environ["QWEN4_PLE_TAP_L1"] = env
    ring = mv.PleLaneRing(mesh, B)
    mv._upload(ring_host.float(), ring.ring)
    ring.set_taps(pos)
    seen.clear()
    out = []
    for c in range(2):
        ring.call = c
        for j in range(3):
            g = ring.tap(j)
            out.append(ttnn.to_torch(g).float())
    for t in ring._tmp:
        ttnn.deallocate(t)
    ring._tmp.clear()
    kinds = [str(k) for k in seen]
    return ring, out, kinds


try:
    for B in args.b:
        t0 = time.time()
        pos = np.concatenate([rng.integers(0, 200, size=2 * B), np.zeros(mv.ROWS - 2 * B, dtype=np.int64)])
        ring_off, off, k_off = taps(None, B, pos)
        ring_on, on, k_on = taps("1", B, pos)
        ref = []
        for c in range(2):
            for j in range(3):
                m = ring_off._onehot(pos + (c + mv.DIL * j))  # [9,1,32,1] float32, as set_taps uploads it (bf16)
                ref.append((ring_host.float() * m.bfloat16().float()).sum(0, keepdim=True))
        eq = all(torch.equal(a, b) for a, b in zip(off, on))
        near = max(float((a - r).abs().max()) for a, r in zip(off, ref))
        ctrl = off[0].clone()
        ctrl.view(-1).view(torch.int32)[7] ^= 1  # negative control: one flipped bit must be caught
        caught = not torch.equal(ctrl, on[0])
        bt = ttnn.BufferType
        placed = (
            all(k == str(bt.DRAM) for k in k_off)
            and all(k == str(bt.L1) for k in k_on)
            and len(k_off) == len(k_on) == 6
        )
        ok = (
            eq
            and caught
            and placed
            and ring_on.tap_mem == ttnn.L1_MEMORY_CONFIG
            and ring_off.tap_mem == ttnn.DRAM_MEMORY_CONFIG
        )
        fails += not ok
        rec(
            ev="u1_tap",
            B=B,
            bit_equal_off_on=eq,
            max_abs_vs_torch=near,
            negative_control_caught=caught,
            product_placement_ok=placed,
            kinds_off=sorted(set(k_off)),
            kinds_on=sorted(set(k_on)),
            ok=ok,
            secs=round(time.time() - t0, 1),
        )
        for r in (ring_off, ring_on):
            for t in (r.ring, *r.stash_buf, *[m for row in r.tap_masks for m in row], *r.write_masks):
                ttnn.deallocate(t)
finally:
    ttnn.multiply = orig_mul
    ttnn.close_mesh_device(mesh)
rec(ev="SUMMARY", checks=len(args.b), failed=fails)
sys.exit(1 if fails else 0)
