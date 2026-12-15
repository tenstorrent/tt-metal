# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-724): numerics of the ``QWEN4_WIDE_FEED=dev`` device ops on the ttsim Blackhole simulator (one chip, slow dispatch; run it through ``qwen4_program/bin/sim.sh``, never on a chip claim).
Checks, with the REAL stock kernels (eq / ge / broadcast multiply / sum / where / matmul), against the D-720 feed:
  1. ``derive_taps``: the 9 derived rotation masks == the old one-hot of ``(pos + o) % 9`` (logical [9, 1, 32, 1]);
  2. the consumers do not read the pad columns the old masks and the derived ones differ in: ``PleLaneRingD.tap`` (multiply by the mask + sum over the slots) on a random ring == the same ops on the old uploaded mask;
  3. ``commit`` (derived write masks + the where-chain) leaves the same ring as the D-720 write masks, for random advances / stashes;
  4. ``PleRowsPacked.rows(c)``: the selected PLE rows == the D-720 per-call staging, bit for bit.
A hidden size of 64 stands in for 2048 in the ring / stash / PLE rows (the ops do not depend on it; keeps the simulator fast).
usage (sim only): sim.sh run kh-feed -t 1500 -- bash -c 'cd <main tree> && PYTHONPATH=<worktree> taskset -c 12 python .../feed_dev_sim.py [--widths 4,8] [--rounds 3]'
Prints one JSON line per check and a final ``{"ev": "summary", "sim": 1, "ok": ...}``; exit 0 iff every check passed."""
import argparse
import json
import sys

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed_dev as FD
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import SLOTS, _dev, _upload

HID = 64


def to_t(t):
    return ttnn.to_torch(t).float()


def old_onehot(slots):
    s = np.array([-1 if x < 0 else int(x) % SLOTS for x in slots])
    m = np.zeros((SLOTS, 1, 32, 1), dtype=np.float32)
    lanes = np.flatnonzero(s >= 0)
    m[s[lanes], 0, lanes, 0] = 1
    return torch.from_numpy(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="4,8")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    results = []

    def rec(name, ok, **kw):
        results.append(ok)
        print(json.dumps(dict(ev="check", name=name, ok=bool(ok), **kw)), flush=True)

    try:
        for W in [int(x) for x in a.widths.split(",")]:
            B = 4
            ring = FD.PleLaneRingD(mesh, B, W)
            ring.ring = _dev(mesh, torch.randn(SLOTS, 4, 32, HID))  # a small stand-in for the [9, 4, 32, 2048] ring
            ring.stash_buf = [_dev(mesh, torch.randn(1, 4, 32, HID)) for _ in range(W)]
            pk = FD.PleRowsPacked(mesh, B, W, HID)
            old_mask = _dev(mesh, torch.zeros(SLOTS, 1, 32, 1))
            for r in range(a.rounds):
                pos = rng.integers(0, 10**6, size=B)
                adv = rng.integers(1, W + 1, size=B)
                ring.set_slots(pos)
                ring.set_adv32(adv)
                ring.derive_taps()
                ok = all(torch.equal(to_t(ring.rot[o]), old_onehot((pos + o) % 9)) for o in range(9))
                rec("derive_taps", ok, W=W, round=r, pos=pos.tolist())
                # 2. the tap consumer on the derived mask vs the old uploaded mask
                ring.call = int(rng.integers(0, W))
                for j in range(3):
                    kind, src = ring.kinds[ring.call][j]
                    if kind != "ring":
                        continue
                    _upload(old_onehot((pos + ring.call + 3 * j) % 9), old_mask)
                    want = ttnn.sum(ttnn.multiply(ring.ring, old_mask), dim=0, keepdim=True)
                    got = ring.tap(j)
                    rec("tap_consumer", torch.equal(to_t(got), to_t(want)), W=W, round=r, call=ring.call, tap=j)
                # 3. commit: derived write masks vs the D-720 ones
                ring._tmp.clear()
                ring_before = to_t(ring.ring).clone()
                ring.commit(W)
                after_new = to_t(ring.ring).clone()
                ring.ring = _dev(mesh, ring_before)
                wm = [_dev(mesh, torch.zeros(SLOTS, 1, 32, 1)) for _ in range(W)]
                for c, s in enumerate(WF.write_slots(W, pos, adv)):
                    _upload(old_onehot(s), wm[c])
                    ttnn.where(wm[c], ring.stash_buf[c], ring.ring, output_tensor=ring.ring)
                rec("commit_write_masks", torch.equal(after_new, to_t(ring.ring)), W=W, round=r, adv=adv.tolist())
                # 4. the PLE call rows
                rows = (torch.randn(B, W, HID) * 3).bfloat16().view(torch.int16).numpy()
                pk.upload(rows)
                ok = True
                for c in range(W):
                    old = torch.zeros(32, HID, dtype=torch.int16)
                    old[:B] = torch.from_numpy(np.ascontiguousarray(rows[:, c]))
                    got = ttnn.to_torch(pk.rows(c)).reshape(32, HID).contiguous().view(torch.int16)
                    ok &= torch.equal(got, old)
                rec("ple_rows", ok, W=W, round=r)
    finally:
        ttnn.close_mesh_device(mesh)
    ok = all(results)
    print(json.dumps(dict(ev="summary", sim=1, ok=ok, checks=len(results), failed=results.count(False))), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
