# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 2: ``ttnn/draft/drafter.py`` ``LockstepDrafter`` (the draft-in-the-loop interface: taps view, ring advance by ADV, K = 3 / 4 / 5 / 7 from the one W = 8 draft, cold lanes) against the
torch mirror on the ttsim simulator (or a chip). NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_drafter -t 3000 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/drafter_sim_check.py [--rounds N] [--tp 4]

tp 4 fixture of ``draft_sim_check`` (real head structure, hidden 512, 2 layers, ring 160), 4 lanes: lanes 0..2 start at position 0 (a first draft with ``taps=None``, then rounds with random ADV in 1..8, K cycling
through 3 / 4 / 5 / 7), lane 3 is a COLD lane that starts generating at position 40 with an empty ring (``lo = 40``); lane 2 dies for one round (adv 0, num_valid 0) and comes back. Per round the device
proposals are compared with ``mirror.propose`` on the device's own hidden (apples to apples: exact), the device hidden with the mirror's block (PCC), DLEN with the contract. One SUMMARY line."""

import argparse
import sys
import tempfile
import time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.draft_sim_check import CFG_TP4, PROGRAM, pcc
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import LANE_ROWS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dev import close_dev, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import LockstepDrafter, RoundIn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mirror import DraftMirror
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--tp", type=int, default=4)
    a = ap.parse_args(argv)
    CFG, B, tp, n = CFG_TP4, 4, a.tp, 400
    t0 = time.time()
    d = synth_draft(tempfile.mkdtemp(), CFG, seed=1, base_config=str(PROGRAM / "g0/draft/config.json"))
    g = torch.Generator().manual_seed(2)
    embed = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
    head = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
    ids = [torch.randint(0, 900, (n,), generator=g) for _ in range(B)]
    taps = [(torch.randn(CFG.ntaps, n, CFG.hidden, generator=g) * 0.7).to(torch.bfloat16) for _ in range(B)]
    raw = load_raw(d)
    mir = DraftMirror(
        raw,
        CFG,
        tp,
        embed,
        head,
        dt=torch.bfloat16,
        ar_mode="seq" if tp > 1 else "fp32",
        conv_exact=True,
        score_fp32=True,
    )
    mir.new_rings(B)
    dev = open_dev()
    per = CFG.vocab // tp
    ranks = [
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
    dr = LockstepDrafter(ranks)
    start = [0, 0, 0, 40]  # lane 3: cold start at position 40 (prefix-cache miss: no ring, ``lo`` = 40)
    for u in range(B):
        dr.start_lane(u, start[u])
        for rr in mir.rings:
            rr.p[u] = start[u]
    p = list(start)
    lo = list(start)
    rng = np.random.default_rng(5)
    res, bad = [], []
    ks = [7, 3, 5, 4, 7, 5]
    for rnd in range(a.rounds):
        k = ks[rnd % len(ks)]
        live = np.ones(B, bool)
        if rnd == 3:
            live[2] = False  # lane 2 dead for one round
        if rnd == 0:  # first draft after prefill: no taps, no append
            tap_dev, adv = None, np.zeros(B, np.int64)
            rows = None
        else:
            adv = np.where(live, rng.integers(1, 9, B), 0)
            rows = torch.zeros(CFG.ntaps, B * LANE_ROWS, CFG.hidden, dtype=torch.bfloat16)
            for u in range(B):
                for j in range(LANE_ROWS):
                    rows[:, j * B + u] = taps[u][:, p[u] + j] if live[u] else 0  # dead lane: dummies
            tap_dev = ttnn.from_torch(
                rows.reshape(CFG.ntaps, 1, B * LANE_ROWS, CFG.hidden),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            if (
                rnd % 2 == 0
            ):  # the five hc_taps slots [1, 1, 32, hidden] instead of the stacked tensor (K-H's WideOut.taps): one concat, the same result
                tap_dev = [
                    ttnn.from_torch(
                        rows[k].reshape(1, 1, B * LANE_ROWS, CFG.hidden),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    for k in range(CFG.ntaps)
                ]
        if rnd == 0:
            x_next = np.array([int(ids[u][p[u]]) for u in range(B)])
            pos = np.array(p)
        else:
            pos = np.array(p)
            x_next = np.array([int(ids[u][p[u] + int(adv[u])]) for u in range(B)])
        out = dr.step(tap_dev, RoundIn(pos, np.maximum(adv, 1), x_next, live), k)
        got, nv = out.read()
        # the mirror: append (verify rows, ADV; a dead lane advances 0) then block at the new anchors with the cold lane's lo
        if rows is not None:
            mir.append_all(rows, p, [int(x) for x in adv])
        p_new = [p[u] + int(adv[u]) for u in range(B)]
        hid_dev = ttnn.to_torch(dr.last_hid).reshape(B, LANE_ROWS, CFG.hidden)
        want = mir.propose(hid_dev, x_next.tolist(), k)
        eqf = float(
            (torch.as_tensor(got).long()[live] == want.long()[live]).float().mean()
        )  # a dead lane's proposals are dummies (num_valid 0)
        ok = (
            eqf >= 0.9
        )  # stock ttnn.topk breaks ties differently from the mirror's lower-id rule (the lower-id top-k op closes it): an exact bf16 tie flips one slot
        if not ok:
            print("  got", got.tolist(), "\n  want", want.tolist(), flush=True)
        hid_m = mir.block(x_next.tolist(), p_new, lo=lo)
        pc = pcc(hid_dev[live], hid_m[live])
        dl_ok = bool((dr.dlen == np.array(p_new)).all())
        nv_ok = bool((nv == np.where(live, k, 0)).all())
        res.append((rnd, k, round(eqf, 2), round(pc, 5), dl_ok, nv_ok))
        if not (ok and dl_ok and nv_ok and pc > 0.998):
            bad.append(res[-1])
        p = p_new
        print(
            f"round {rnd} k={k} live={live.astype(int).tolist()} adv={adv.tolist()} proposals_equal_frac={eqf:.2f} hidden_pcc={pc:.5f} dlen_ok={dl_ok} num_valid_ok={nv_ok} {time.time() - t0:.0f}s",
            flush=True,
        )
    close_dev(dev)
    print(
        f"SUMMARY sim=1 drafter rounds={len(res)} bad={len(bad)} {bad[:2]} {'PASS' if not bad else 'FAIL'} {time.time() - t0:.0f}s"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
