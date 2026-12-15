# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-732): the batched PLE pass (``QWEN4_WIDE_PLE_BATCH=1``) against the per-call path on the ttsim Blackhole simulator (one chip, slow dispatch; run it through ``qwen4_program/bin/sim.sh``, never on a chip claim).

REAL shapes: a ``PleDevice(ring=True, lean=True, mid=L1)`` with random weights of the real geometry (key [8192, 2048], value [2048, 2048], conv [8192, 1, 4]), the [9, 4, 32, 2048] ring, B users x W calls (default 4 x 8).  One round of random
PLE rows / residual / ring / positions / advances is run twice on the same ``PleDevice``:
  per-call  ``ple_vk`` (``RowShiftW`` up / down, ``PleLaneRingW`` taps by the per-call one-hot masks and the same-round stash) + ``set_writes`` + ``commit``;
  batched   ``ple_batched`` (ONE ``PleDevice.step`` over the compact [1, 1, 32, 2048] rows from ``PleRowsPacked.upload``, ``PleBatch`` taps / stash) + the same ``set_writes`` + ``commit``.
Checks per config: the PLE-injected residual (all 32 rows incl. the zero dead rows), ``stash_buf[c]`` lanes < B for every call, and the ring after the commit (all 9 slots x 4 streams x 32 lanes): bit-equal, or PCC >= 0.9999 (reported both).
A negative control (``--mutate``, default on for the first config): the batched pass with the carrier slot row off by one slot must NOT equal the per-call result (the gate is not vacuous).
usage (sim only): sim.sh run kh-plebatch -t 3000 -- bash -c 'cd <main tree> && WT=<worktree> PYTHONPATH=<worktree> taskset -c 12 python <worktree>/models/demos/blackhole/qwen4_35b_a3b/tests/perf/wide/ple_batch_sim.py [--cfgs 4x8,4x4,8x4]'
Prints one JSON line per check and a final ``{"ev": "summary", "sim": 1, "ok": ...}``; exit 0 iff every check passed."""
import argparse
import json
import sys

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tt.ple import PleWeights
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ple_device as pd
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed_dev as FD
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import BRANCHES, CFG, HIDDEN
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import SLOTS, _dev, _upload
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_vk import ple_vk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_wide import PleLaneRingW, RowShiftW
from models.demos.blackhole.qwen4_35b_a3b.ttnn.wide_ple_batch import CommitBatch, PleBatch, ple_batched

ROWS = 32


def to_t(t):
    return ttnn.to_torch(t).float()


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    d = a.norm() * b.norm()
    return float((a @ b) / d) if d > 0 else 1.0


def random_weights(seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, sc=1.0: torch.randn(*s, generator=g) * sc  # noqa: E731
    width = BRANCHES * HIDDEN
    return PleWeights(
        hidden_size=HIDDEN,
        branches=BRANCHES,
        conv_kernel=pd.CONV_TAPS,
        conv_dilation=pd.DILATION,
        eps=float(CFG.rms_norm_eps),
        key=r(width, HIDDEN, sc=0.03),
        value=r(HIDDEN, HIDDEN, sc=0.03),
        norm_key=r(width, sc=0.1),
        norm_query=r(width, sc=0.1),
        norm_conv=r(width, sc=0.1),
        conv=r(width, 1, pd.CONV_TAPS, sc=0.5),
    )


def host_inputs(rng, B, W):
    """bf16 host tensors of one round: the PLE rows [B, W, C], the residual, the ring (live lanes < B only, like the model), positions, advances."""
    q = lambda t: t.to(torch.bfloat16)  # noqa: E731
    rows = q(torch.from_numpy(rng.standard_normal((B, W, HIDDEN)).astype(np.float32)))
    h = q(torch.from_numpy(rng.standard_normal((1, BRANCHES, ROWS, HIDDEN)).astype(np.float32)))
    ring = torch.zeros(SLOTS, BRANCHES, ROWS, HIDDEN)
    ring[:, :, :B] = torch.from_numpy(rng.standard_normal((SLOTS, BRANCHES, B, HIDDEN)).astype(np.float32))
    pos = rng.integers(0, 4000, size=B)
    adv = rng.integers(1, W + 1, size=B)
    return rows, h, q(ring), pos, adv


def per_call(ple, mesh, B, W, C, rows, h, ring0, pos, adv):
    pc = PleLaneRingW(mesh, B, C)
    _upload(ring0, pc.ring)
    pc.set_taps(pos, W)
    rs = RowShiftW(mesh, WP.cfg_of(B, C))
    per = []
    for c in range(W):
        r = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
        r[:B] = rows[:, c]
        per.append(_dev(mesh, r.reshape(1, 1, ROWS, HIDDEN)))
    ple.lane_hook = pc
    out = ple_vk(ple, pc, per, _dev(mesh, h), rs)
    got = to_t(out)
    stash = [to_t(pc.stash_buf[c]) for c in range(W)]
    pc.set_writes(pos, adv, W)
    pc.commit(W)
    return got, stash, to_t(pc.ring)


def batched(ple, mesh, B, W, C, rows, h, ring0, pos, adv, slot_shift=0, cb=False):
    bt = PleLaneRingW(mesh, B, C)
    _upload(ring0, bt.ring)
    bt.slot_offset = slot_shift  # the negative control: the carrier slot row is off by this many slots (the commit masks use ``set_write``'s own slots: keep them right)
    cbatch = CommitBatch(mesh, bt, B, C) if cb else None  # D-734: the commit as one gather matmul + one where
    hook = PleBatch(mesh, bt, B, C, lambda: W, xn_keep=None if cbatch is None else cbatch.xn)
    hook.set_slots(pos, W)
    bt.slot_offset = 0
    pk = FD.PleRowsPacked(mesh, B, C, HIDDEN, select=False)
    pk.upload(rows.contiguous().view(torch.int16).numpy())
    ple.lane_hook = hook
    out = ple_batched(ple, hook, pk.packed, _dev(mesh, h), W)
    got = to_t(out)
    if cbatch is not None:  # the per-call stash buffers are not written in this mode
        cbatch.set_masks(pos + slot_shift, adv, W)  # (the negative control moves the write slots)
        cbatch.commit(W)
        return got, None, to_t(bt.ring)
    stash = [to_t(bt.stash_buf[c]) for c in range(W)]
    bt.set_writes(pos, adv, W)
    bt.commit(W)
    return got, stash, to_t(bt.ring)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cfgs",
        default="4x8",
        help="BxW[@C] list, e.g. 4x8,4x4,8x4,4x5@8 (W = the round's width, C = the compile width the buffers / hooks were built for: the window compiles 8 and replays 4 / 5 / 6 / 8)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wdtype", default="bf16")
    ap.add_argument("--mid", default="l1", choices=["l1", "dram"])
    ap.add_argument("--no-mutate", action="store_true")
    ap.add_argument(
        "--commit-batch",
        action="store_true",
        help="D-734: the batched pass keeps xn and the commit is ``CommitBatch`` (one gather matmul + one where): compare the rows and the post-commit ring with the per-call path",
    )
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    results = []

    def rec(name, ok, **kw):
        results.append(ok)
        print(json.dumps(dict(ev="check", name=name, ok=bool(ok), **kw)), flush=True)

    def cmp(name, x, y, live=None):
        if live is not None:
            x, y = x[..., :live, :], y[..., :live, :]
        eq = bool(torch.equal(x, y))
        p = pcc(x, y)
        rec(name, eq or p >= 0.9999, bit_equal=eq, pcc=round(p, 6), max_abs=float((x - y).abs().max()))

    try:
        mid = ttnn.L1_MEMORY_CONFIG if a.mid == "l1" else ttnn.DRAM_MEMORY_CONFIG
        ple = pd.PleDevice(mesh, random_weights(a.seed), wdtype=a.wdtype, readers=3, mid=mid, ring=True, lean=True)
        for i, cfg in enumerate(a.cfgs.split(",")):
            bw, _, comp = cfg.partition("@")
            B, W = (int(x) for x in bw.split("x"))
            C = int(comp) if comp else W
            rows, h, ring0, pos, adv = host_inputs(rng, B, W)
            tag = f"B{B}W{W}" + (f"c{C}" if C != W else "")
            ref, ref_stash, ref_ring = per_call(ple, mesh, B, W, C, rows, h, ring0, pos, adv)
            rec(
                f"{tag}:reference_is_live",
                float(ref[:, :, : W * B].abs().max()) > 0 and not torch.equal(ref, to_t(_dev(mesh, h))),
                pos=pos.tolist(),
                adv=adv.tolist(),
            )
            got, stash, ring = batched(ple, mesh, B, W, C, rows, h, ring0, pos, adv, cb=a.commit_batch)
            if a.commit_batch:
                tag = "cb:" + tag
            cmp(f"{tag}:rows_all32", got, ref)
            for c in range(W if stash is not None else 0):
                cmp(f"{tag}:stash{c}_lanes<B", stash[c], ref_stash[c], live=B)
            cmp(f"{tag}:ring_after_commit", ring, ref_ring)
            if i == 0 and not a.no_mutate:
                bad, _, bad_ring = batched(
                    ple, mesh, B, W, C, rows, h, ring0, pos, adv, slot_shift=1, cb=a.commit_batch
                )
                rec(
                    f"{tag}:negative_control_differs",
                    not torch.equal(bad, ref) or not torch.equal(bad_ring, ref_ring),
                    pcc=round(pcc(bad, ref), 6),
                    ring_pcc=round(pcc(bad_ring, ref_ring), 6),
                )
    finally:
        ttnn.close_mesh_device(mesh)
    ok = all(results)
    print(json.dumps(dict(ev="summary", sim=1, ok=ok, n=len(results))), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
