# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G2 pre-flight WITHOUT the model (~3 min on the 1 x 4 ring mesh, run BEFORE the 60 min boot of ``g2_run.py``): the multi-device facts the loop leans on and no test could see on one chip.
NOT a pytest (opens devices):

    g2_smoke.py                 the real thing: ``dd.open_ring``'s mesh (FABRIC_1D_RING, 1 x 4), ``mesh.create_submesh(1 x 1)`` for the drafter, K-G's ``hc_taps.Taps`` (five REPLICATED mesh slots) written from the host,
                                ``g2_run.SubmeshTapsFeed`` (chip 0 -> host -> submesh), two independent tp-4 tiny-fixture drafters on the submesh: A fed through the feed, B fed straight from the host rows on the submesh.
                                Gates: A and B give bit-equal block hidden and equal proposals on every round (the cross-device tap path and compute on a submesh == the single-device behaviour that ttsim / G-E1 / G-E3
                                validated); ``--trace-draft``: a third drafter (traced subclass: append + block in one trace after 2 eager steps) must equal B too; the mesh is closed cleanly afterwards.
    g2_smoke.py --single        ttsim / one chip: no mesh, the submesh is the device itself, the taps a local stand-in (checks the glue of this script and of ``SubmeshTapsFeed`` only)
One SUMMARY line, exit 0 iff the gates hold."""
import argparse
import importlib.util
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import LockstepDrafter, RoundIn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft

spec = importlib.util.spec_from_file_location("g2_run", Path(__file__).parent / "perf" / "wide" / "g2_run.py")
g2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g2)

ap = argparse.ArgumentParser()
ap.add_argument("--single", action="store_true")
ap.add_argument("--trace-draft", action="store_true")
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument(
    "--no-quiesce",
    action="store_true",
    help="skip mesh.quiesce_devices() at the verify <-> drafter hand-offs (default on: tt-metal allows ONE MeshDevice per hardware CQ at a time)",
)
a = ap.parse_args()
CFG, B, tp, K = CFG_TP4, 4, 4, 7
H = CFG.hidden
t0 = time.time()
say = lambda *s: print(f"[{time.time() - t0:5.0f}s]", *s, flush=True)

if a.single:
    mesh = sub = open_dev()
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import DRAM

    class LocalTaps:  # the K-G ``Taps`` interface on one device
        def __init__(self):
            self.slots = [
                ttnn.from_torch(
                    torch.zeros(1, 1, 32, H),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=sub,
                    memory_config=DRAM,
                )
                for _ in range(5)
            ]

        def read_host(self, device=0):
            return torch.stack([ttnn.to_torch(s).reshape(32, H) for s in self.slots])

    taps = LocalTaps()

    def write_slot(i, rows):
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(rows.reshape(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), taps.slots[i]
        )

else:
    from models.demos.blackhole.qwen4_35b_a3b.demo import decode_demo as dd
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_taps

    mesh, ms, hooks = dd.open_ring(argparse.Namespace(trace_mb=768, l1_small=4096))
    say("ring mesh open", mesh)
    sub = mesh.create_submesh(ttnn.MeshShape(1, 1))
    say("submesh", sub)
    taps = hc_taps.Taps(mesh)
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def write_slot(
        i, rows
    ):  # the real Taps slots are [1, 1, 32, 2048] (hc_taps.HIDDEN): the tiny fixture's H = 512 columns go into the first H, the rest is zero (SubmeshTapsFeed crops to H)
        full = torch.zeros(1, 1, 32, hc_taps.HIDDEN, dtype=torch.bfloat16)
        full[..., :H] = rows.reshape(1, 1, 32, H)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(full, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep), taps.slots[i]
        )


d = synth_draft(tempfile.mkdtemp(), CFG, seed=1, base_config=str(PROGRAM / "g0/draft/config.json"))
g = torch.Generator().manual_seed(2)
embed = (torch.randn(CFG.vocab, H, generator=g) * 0.5).to(torch.bfloat16)
head = (torch.randn(CFG.vocab, H, generator=g) * 0.5).to(torch.bfloat16)
raw, per = load_raw(d), CFG.vocab // tp


def drafter(cls=LockstepDrafter):
    return cls(
        [
            DraftFused(
                sub,
                shard_weights(raw, CFG, tp, r),
                CFG,
                lanes=B,
                embed=embed,
                lm_head_shard=head[r * per : (r + 1) * per],
                opts=FusedOpts(),
            )
            for r in range(tp)
        ]
    )


Q = (
    (lambda: None) if a.single or a.no_quiesce else mesh.quiesce_devices
)  # D-733: the parent mesh and its 1x1 submesh both use cq 0 of chip 0 (the mock's close throws 'cq is in use by child submesh' without it)
dA, dB = drafter(), drafter()
dC = drafter(g2.traced_lockstep(LockstepDrafter)) if a.trace_draft else None
feed = g2.SubmeshTapsFeed(taps, sub, H)
slotsB = [
    ttnn.from_torch(
        torch.zeros(1, 1, 32, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=sub,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(5)
]
for dr in (dA, dB, dC):
    for u in range(B) if dr else ():
        dr.start_lane(u, 0)
say("drafters up")
rng = np.random.default_rng(5)
pos, bad, rows_done = np.zeros(B, np.int64), [], 0
for rnd in range(a.rounds):
    adv = np.ones(B, np.int64) * 8 if rnd == 0 else rng.integers(1, 9, B)
    x_next = rng.integers(5, 900, B)
    rows = (torch.randn(CFG.ntaps, 32, H, generator=g) * 0.7).to(torch.bfloat16)
    for i in range(CFG.ntaps):
        write_slot(i, rows[i])
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(rows[i].reshape(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), slotsB[i]
        )
    Q()  # the parent's writes are done: drain + reset before the submesh's ops
    ri = RoundIn(pos.copy(), adv, x_next, np.ones(B, bool))
    outs = [dA.step(feed(), ri, K), dB.step(slotsB, ri, K)] + ([dC.step(feed(), ri, K)] if dC else [])
    props = [o.read()[0] for o in outs]
    hids = [ttnn.to_torch(x.last_hid).float() for x in (dA, dB) + ((dC,) if dC else ())]
    Q()  # the submesh is done: drain + reset before the parent's next writes
    eq_h = [bool((hids[0] == h).all()) for h in hids[1:]]
    eq_p = [bool((props[0] == p).all()) for p in props[1:]]
    dmax = max(float((hids[0] - h).abs().max()) for h in hids[1:])
    say(f"round {rnd}: hidden equal {eq_h} (max |diff| {dmax:.4f}) proposals equal {eq_p}")
    if not (all(eq_h) and all(eq_p)):
        bad.append(rnd)
    pos += adv
if dC is not None:
    say("traced drafter: trace_error =", dC.trace_error, "captured =", getattr(dC, "_tid", None) is not None)
    if dC.trace_error:
        bad.append("trace")
if a.single:
    close_dev(mesh)
else:
    Q()
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
print(
    f"SUMMARY g2_smoke single={int(a.single)} rounds={a.rounds} trace_draft={int(a.trace_draft)} bad={bad} {'PASS' if not bad else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(1 if bad else 0)
