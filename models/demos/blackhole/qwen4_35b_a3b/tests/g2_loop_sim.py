# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G2 loop wiring on the ttsim simulator (or a chip): the REAL ``MtpWideModel.generate_wide`` on K-H's fake device (toy bigram target, ``test_mtp_wide_host.make_model``) with the REAL ``LockstepDrafter`` (tp 4 tiny fixture of
``draft_sim_check``, the v3 default ``FusedOpts``) in the loop through ``g2_run.DraftInLoop``: the tap slots are five [1, 1, 32, hidden] device tensors (``hc_taps`` form), proposals come back as the next round's drafts.
NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_wide_g2 && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run g2_loop -t 3000 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/g2_loop_sim.py [--ring prefill|cold|both] [--drafter lockstep|mesh]

Gates: the tokens are the plain greedy ids whatever the (random-weight) drafter proposes; the drafter's DLEN checks of ``Drafter.step`` (positions == DLEN on every round, prefill rounds included) hold; prefill ring: every prompt
position appended once, the lanes end at the model's final position; cold ring: the lanes start at the end of the prompt (``lo = P``) and the first draft has no taps. One SUMMARY line."""
import argparse
import importlib.util
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM
from models.demos.blackhole.qwen4_35b_a3b.tests.test_mtp_wide_host import greedy, make_model, prompts_of
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import LockstepDrafter
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft

spec = importlib.util.spec_from_file_location("g2_run", Path(__file__).parent / "perf" / "wide" / "g2_run.py")
g2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g2)

ap = argparse.ArgumentParser()
ap.add_argument("--ring", default="both", choices=("prefill", "cold", "both"))
ap.add_argument(
    "--drafter",
    default="lockstep",
    choices=("lockstep", "mesh"),
    help="mesh: K-E phase 3 MeshDrafter, the tp-4 ViewRank stand-in of the SPMD rank (same stages / merge code; the sim has one chip, no CCL)",
)
ap.add_argument("--prompt", type=int, default=20)
ap.add_argument("--new", type=int, default=16)
a = ap.parse_args()
CFG, B, W, tp = CFG_TP4, 4, 8, 4
t0 = time.time()
d = synth_draft(tempfile.mkdtemp(), CFG, seed=1, base_config=str(PROGRAM / "g0/draft/config.json"))
g = torch.Generator().manual_seed(2)
embed = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
head = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
raw = load_raw(d)
dev = open_dev()
per = CFG.vocab // tp
ranks = (
    []
    if a.drafter == "mesh"
    else [
        DraftFused(
            dev,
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
if a.drafter == "mesh":
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mesh import build_mesh_drafter

    drafter = build_mesh_drafter(dev, raw, CFG, embed, head, tp=tp, B=B, spmd=False, ks=(W - 1,))
else:
    drafter = LockstepDrafter(ranks)
slots = [
    ttnn.from_torch(
        (torch.randn(1, 1, 32, CFG.hidden, generator=g) * 0.7).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    for _ in range(CFG.ntaps)
]
bad = []
for ring in ("prefill", "cold") if a.ring == "both" else (a.ring,):
    m = make_model(B, W)
    m.taps = SimpleNamespace(slots=slots)
    loop = g2.DraftInLoop(m, drafter, W - 1, B, ring=ring).install()
    prompts = prompts_of(B, a.prompt, seed=3)
    res = m.generate_wide(prompts, a.new, draft_hook=loop.hook, on_round=loop.on_round)
    loop.uninstall()
    final = [len(p) + sum(r["adv"][u] for r in res.rounds) for u, p in enumerate(prompts)]
    ok_tok = res.tokens == [greedy(p, a.new) for p in prompts]
    if ring == "prefill":
        ok_ring = (drafter.dlen == final).all() and (drafter.lo == 0).all()
    else:
        ok_ring = (drafter.dlen == final).all() and (drafter.lo == a.prompt).all()
    s = g2.summarize(loop.rec, skip=1)
    print(
        f"ring={ring}: tokens_equal_greedy={ok_tok} dlen={drafter.dlen.tolist()} lo={drafter.lo.tolist()} final_pos={final} ring_ok={bool(ok_ring)} "
        f"prefill_rounds={loop.prefill_rounds} decode_rounds={len(loop.rec)} AL={s['al']} {time.time() - t0:.0f}s",
        flush=True,
    )
    if not (ok_tok and ok_ring):
        bad.append(ring)
close_dev(dev)
print(
    f"SUMMARY sim=1 g2_loop drafter={a.drafter} rings={a.ring} bad={bad} {'PASS' if not bad else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(1 if bad else 0)
