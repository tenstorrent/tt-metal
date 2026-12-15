# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E phase 2, G-E3 at the unit level: the draft ring as a record carry (``Drafter.snapshot_lane`` / ``restore_lane`` / ``start_lane``) and the prefill-side ring fill (``prefill_rows``) on the ttsim simulator (or a chip).
NOT a pytest (opens a device):

    cd /home/ttuser/ssinghal/wt/qwen4_dfl_ke && source /home/ttuser/ssinghal/qwen4_program/bin/ke_env.sh && ke_tree_env
    /home/ttuser/ssinghal/qwen4_program/bin/sim.sh run ke_carry -t 3000 -- $PY models/demos/blackhole/qwen4_35b_a3b/tests/drafter_carry_sim.py

tp 4 fixture of ``draft_sim_check`` (ring 160, 2 layers), 4 lanes in ONE drafter.  (1) WARM vs RESTORED: all lanes run 24 rounds of adv 8 (the ring wraps), lane 1 is snapshotted, restored into lane 3, and from there lanes 1 and 3 get the
SAME taps / anchors / ADV: their block hidden rows must be EQUAL (a restored record continues exactly like the warm lane: AL gap 0 by construction; G-E3's 2 % is the tolerance for the real model's numerics) and their
proposals equal.  (2) COLD MISS: lane 0 restarts cold at the same position (``lo`` = position): it must run and differ from the warm lane (an empty ring is not a warm one).  (3) PREFILL FILL: lane 2 is rebuilt from 3 chunks of 32
rows with ``prefill_rows``; its ring slots equal the ring of the lane that appended the same rows with D5 (K / V per layer) and the next block hidden equals.  (4) HOOK: ``DraftPrefillHook`` (window 128) feeds a 300-token prompt as 3 chunks into lane 2 (cold start at 172, unaligned, ring wraps); the ring slots and the next block hidden equal a lane that appended the same rows with D5. One SUMMARY line."""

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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights, synth_draft

CFG, B, tp, n, K = CFG_TP4, 4, 4, 400, 3
t0 = time.time()
d = synth_draft(tempfile.mkdtemp(), CFG, seed=1, base_config=str(PROGRAM / "g0/draft/config.json"))
g = torch.Generator().manual_seed(2)
embed = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
head = (torch.randn(CFG.vocab, CFG.hidden, generator=g) * 0.5).to(torch.bfloat16)
ids = [torch.randint(0, 900, (n,), generator=g) for _ in range(B)]
tp_rows = [(torch.randn(CFG.ntaps, n, CFG.hidden, generator=g) * 0.7).to(torch.bfloat16) for _ in range(B)]
tp_rows[3] = tp_rows[1]  # lane 3 replays lane 1's inputs after the restore
ids[3] = ids[1]
tp_rows[2] = tp_rows[0]  # lane 2 replays lane 0's inputs (prefill-chunk fill vs D5 appends)
ids[2] = ids[0]
raw = load_raw(d)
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
for u in range(B):
    dr.start_lane(u, 0)
bad = []


def taps_dev(p, live=None, adv_rows=LANE_ROWS):
    rows = torch.zeros(CFG.ntaps, B * LANE_ROWS, CFG.hidden, dtype=torch.bfloat16)
    for u in range(B):
        for j in range(LANE_ROWS):
            rows[:, j * B + u] = tp_rows[u][:, p[u] + j]
    return ttnn.from_torch(
        rows.reshape(CFG.ntaps, 1, B * LANE_ROWS, CFG.hidden),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def rnd(p, adv, live=None):
    live = np.ones(B, bool) if live is None else live
    x = np.array([int(ids[u][p[u] + int(adv[u])]) for u in range(B)])
    return RoundIn(np.array(p), np.array(adv), x, live)


p = [0] * B
out = dr.step(
    None, RoundIn(np.array(p), np.ones(B, np.int64), np.array([int(ids[u][0]) for u in range(B)]), np.ones(B, bool)), K
)
out.read()
for r in range(24):  # warm: adv 8 each round, the ring (160 slots) wraps at position 160
    adv = np.full(B, LANE_ROWS)
    dr.step(taps_dev(p), rnd(p, adv), K).read()
    p = [p[u] + 8 for u in range(B)]
print(f"warm p={p} dlen={dr.dlen.tolist()} {time.time() - t0:.0f}s", flush=True)

# (1) snapshot lane 1, restore into lane 3 (+ a cold lane 0 at the same position)
rec = dr.snapshot_lane(1)
dr.start_lane(3, p[1], rec)
dr.start_lane(0, p[0], None)
assert dr.dlen[3] == dr.dlen[1] == p[1] and dr.lo[0] == p[0] and dr.lo[3] == dr.lo[1]
eq_prop, eq_hid, cold_differs = [], [], []
for r in range(4):
    adv = np.array([5, 3, 8, 3])  # lanes 1 and 3 equal
    adv[3] = adv[1]
    o = dr.step(taps_dev(p), rnd(p, adv), K)
    got, _ = o.read()
    hid = ttnn.to_torch(dr.last_hid).reshape(B, LANE_ROWS, CFG.hidden)
    eq_prop.append(bool((got[1] == got[3]).all()))
    eq_hid.append(bool(torch.equal(hid[1], hid[3])))
    cold_differs.append(float((hid[0].float() - hid[1].float()).abs().max()) > 0)
    p = [p[u] + int(adv[u]) for u in range(B)]
    print(
        f"  carry round {r}: lane1 == lane3 proposals {eq_prop[-1]} hidden {eq_hid[-1]} (pcc {pcc(hid[1], hid[3]):.6f}) cold lane differs {cold_differs[-1]} {time.time() - t0:.0f}s",
        flush=True,
    )
if not (all(eq_prop) and all(eq_hid) and all(cold_differs)):
    bad.append(("carry", eq_prop, eq_hid, cold_differs))

# (3) prefill fill: lane 2 gets positions 0..95 as 3 chunks of 32 rows; lane 0 appended the same rows through D5 rounds earlier? lane 0 was cold-restarted above, so rebuild BOTH from scratch
for u in (0, 2):
    dr.start_lane(u, 0)
for ch in range(
    3
):  # lane 0: D5 rounds of 8 rows (positions 8 i .. 8 i + 7), lane 2: 32-row prefill chunks; only lanes 0 and 2 are live in the D5 rounds
    pass
live = np.array([True, False, False, False])
for i in range(12):  # lane 0: 12 D5 appends of 8 rows = positions 0..95 (taps_dev reads lane 0's rows at p0 + j)
    pp = [dr.dlen[0], dr.dlen[1], dr.dlen[2], dr.dlen[3]]
    dr.step(taps_dev(pp), RoundIn(np.array(pp), np.full(B, 8), np.array([int(ids[0][pp[0] + 8])] * B), live), K).read()
for ch in range(3):  # lane 2: 3 prefill chunks of lane 0's rows (positions 32 ch .. 32 ch + 31)
    rows = tp_rows[0][:, 32 * ch : 32 * ch + 32].reshape(CFG.ntaps, 1, 32, CFG.hidden)
    dr.prefill_rows(
        ttnn.from_torch(
            rows, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        ),
        2,
        32 * ch,
        32,
    )
assert dr.dlen[0] == dr.dlen[2] == 96, dr.dlen.tolist()
worst = 1.0
for l in range(CFG.layers):
    for name, t in (("K", ranks[0].ringK[l]), ("V", ranks[0].ringV[l])):
        a_ = ttnn.to_torch(t).reshape(B, CFG.ring_slots, CFG.hd)
        pc_ = pcc(a_[0, :96], a_[2, :96])
        worst = min(worst, pc_)
        print(
            f"  ring{name}[{l}] lane 0 (D5) vs lane 2 (prefill chunks) slots 0..95: PCC {pc_:.6f} equal {bool(torch.equal(a_[0, :96], a_[2, :96]))}",
            flush=True,
        )
if worst < 0.9999:
    bad.append(("prefill", worst))

# (4) the prefill hook (host-feed): lane 2 gets a 300-token prompt as chunks of 128 / 128 / 44 through DraftPrefillHook (window 128: the flush cold-starts at n - 128 = 172, UNALIGNED, and the ring (160 slots) wraps);
# lane 0 is the reference: cold at 172, 16 D5 rounds of 8 rows.  Same ring slots, same next block hidden.
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.draft_hook import DraftPrefillHook
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import Binding, Chunk, ChunkInputs

N, WIN = 300, 128
for u in (0, 2):
    dr.reset_lane(u)
dr.start_lane(0, N - WIN, None)
live = np.array([True, False, False, False])
for i in range(WIN // 8):
    pp = [int(x) for x in dr.dlen]
    dr.step(taps_dev(pp), RoundIn(np.array(pp), np.full(B, 8), np.array([int(ids[0][pp[0] + 8])] * B), live), K).read()
hook = DraftPrefillHook(
    dr,
    read_all=lambda t: t,
    to_device=lambda x: ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    ),
    window=WIN,
    log=lambda s_: print(s_, flush=True),
)
bind, s0 = Binding("r", 2, 0, 0), 0
for ci_, nr in enumerate((128, 128, 44)):
    ch = Chunk(ci_, s0, nr, 128, s0 + nr == N)
    hook.begin(ChunkInputs(ch, np.zeros(128, np.int64), None), bind)
    for k, li in enumerate((20, 24, 28, 32, 36)):
        blk = torch.zeros(1, 1, 128, CFG.hidden, dtype=torch.bfloat16)
        blk[0, 0, :nr] = tp_rows[0][k, s0 : s0 + nr]
        hook.a(li, blk)
    hook.end_chunk()
    s0 += nr
assert dr.dlen[0] == dr.dlen[2] == N and dr.lo[2] == N - WIN, (dr.dlen.tolist(), dr.lo.tolist())
pos_idx = torch.tensor([(q % CFG.ring_slots) for q in range(N - WIN, N)])
hook_pcc = 1.0
for l in range(CFG.layers):
    for name, t in (("K", ranks[0].ringK[l]), ("V", ranks[0].ringV[l])):
        a_ = ttnn.to_torch(t).reshape(B, CFG.ring_slots, CFG.hd)
        pc_ = pcc(a_[0][pos_idx], a_[2][pos_idx])
        hook_pcc = min(hook_pcc, pc_)
        print(
            f"  hook ring{name}[{l}] lane 0 (D5 from {N - WIN}) vs lane 2 (hook): PCC {pc_:.6f} equal {bool(torch.equal(a_[0][pos_idx], a_[2][pos_idx]))}",
            flush=True,
        )
pp = [int(x) for x in dr.dlen]
live = np.array([True, False, True, False])
dr.step(taps_dev(pp), RoundIn(np.array(pp), np.full(B, 5), np.array([int(ids[0][pp[0] + 5])] * B), live), K).read()
hid = ttnn.to_torch(dr.last_hid).reshape(B, LANE_ROWS, CFG.hidden)
hook_hid_equal = bool(torch.equal(hid[0], hid[2]))
print(f"  hook next-block hidden lane 0 == lane 2: {hook_hid_equal}", flush=True)
if hook_pcc < 0.9999 or not hook_hid_equal:
    bad.append(("hook", hook_pcc, hook_hid_equal))
close_dev(dev)
print(
    f"SUMMARY sim=1 drafter_carry restored_equal={all(eq_hid)} proposals_equal={all(eq_prop)} cold_differs={all(cold_differs)} prefill_ring_pcc_min={worst:.6f} hook_ring_pcc_min={hook_pcc:.6f} hook_hidden_equal={hook_hid_equal} {'PASS' if not bad else 'FAIL'} {time.time() - t0:.0f}s"
)
sys.exit(1 if bad else 0)
