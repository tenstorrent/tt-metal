# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: the glue of the silicon numerics gate (``lockstep.Compare``, ``draft_ge1 --fused v3 --ref v0``) on the ttsim simulator, synthetic tp 4 fixture of ``draft_sim_check`` (2 layers, hidden 512). NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_numref -t 3000 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/numerics_ref_sim.py [--fused v3] [--ref v0] [--rounds 3]

Two rank sets (the spec'd config and the reference config) get the same ring appends; per round ``Compare.block`` runs both blocks and records the per-layer residual PCC + the final hidden PCC; the selectors of both run
on their own hidden. One SUMMARY line; exit 0 iff every layer PCC >= 0.995 and the final PCC >= 0.998 (the window's gate) and the per-layer hooks fired once per layer."""

import argparse
import sys
import tempfile
import time

import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import build_tables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.lockstep import Compare, selector_lockstep
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft

ap = argparse.ArgumentParser()
ap.add_argument("--fused", default="v3")
ap.add_argument("--ref", default="v0")
ap.add_argument("--rounds", type=int, default=3)
a = ap.parse_args()
CFG, B, tp, K = CFG_TP4, 4, 4, 3
t0 = time.time()
d = synth_draft(tempfile.mkdtemp(), CFG, seed=1, base_config=str(PROGRAM / "g0/draft/config.json"))
g = torch.Generator().manual_seed(2)
embed = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
head = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
raw = load_raw(d)
dev = open_dev()
per = CFG.vocab // tp


def make(spec):
    return [
        DraftFused(
            dev,
            shard_weights(raw, CFG, tp, r),
            CFG,
            lanes=B,
            embed=embed,
            lm_head_shard=head[r * per : (r + 1) * per],
            opts=FusedOpts.from_spec(spec),
        )
        for r in range(tp)
    ]


ranks, refs = make(a.fused), make(a.ref)
print(f"ranks {a.fused}: {ranks[0].o}\nrefs  {a.ref}: {refs[0].o}  {time.time() - t0:.0f}s", flush=True)
cmp = Compare(ranks, refs)
p, adv = [0] * B, [LANE_ROWS] * B


def d5():
    global p
    rows = (torch.randn(CFG.ntaps, B * LANE_ROWS, CFG.hidden, generator=g) * 0.7).to(torch.bfloat16)
    T = build_tables(CFG, B, p, p, ranks[0].s.q_heads)
    cat = rows.permute(1, 0, 2).reshape(1, 1, B * LANE_ROWS, -1)
    for rk in ranks + refs:
        rk.append(rk.up(cat), T)
    p = [p[u] + adv[u] for u in range(B)]


for _ in range(2):  # warm the rings
    d5()
eq = []
for rnd in range(a.rounds):
    anchors = [int(x) for x in torch.randint(0, 900, (B,), generator=g)]
    T = build_tables(CFG, B, p, p, ranks[0].s.q_heads)
    blk = torch.full((B, LANE_ROWS), CFG.mask_id, dtype=torch.long)
    blk[:, 0] = torch.tensor(anchors)
    hid, hid_r = cmp.block(blk.reshape(-1), T)
    pr, pr_r = selector_lockstep(ranks, hid, anchors, K), selector_lockstep(refs, hid_r, anchors, K)
    eq.append(
        float((pr == pr_r).float().mean())
    )  # informational: random synthetic scores sit within the bf16 noise of each other, a real draft's top-1 gaps do not
    print(
        f"round {rnd}: layer PCC {[round(x, 5) for x in cmp.layer_pcc[-1]]} final {cmp.final_pcc[-1]:.5f} proposals equal (entries) {eq[-1]:.2f} {time.time() - t0:.0f}s",
        flush=True,
    )
    d5()
close_dev(dev)
s = cmp.summary()
ok = s["ok"] and len(cmp.layer_pcc) == a.rounds and len(s["layer_pcc_min"]) == CFG.layers
print(
    f"SUMMARY sim=1 ke_numref {a.fused} vs {a.ref} rounds={s['rounds']} layer_pcc_min={[round(x, 5) for x in s['layer_pcc_min']]} final_pcc_min={s['final_pcc_min']:.5f} proposals_equal_entries={sum(eq) / len(eq):.2f} {'PASS' if ok else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(0 if ok else 1)
