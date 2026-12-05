# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Step-time / tok-s-user model of MTP (k=1 draft) from MEASURED per-op numbers (b6-mtp-plan). CPU, instant.

Anchor [M]: the slowest 40-layer chip slice at B=32, 1 row, replay-only = 15.80 ms (b2-moeblock 16.849 with front+R1, -0.43 QSA fast (b2-qsa),
-0.62..-0.67 HC bf8 (b5-model s8)), + 80 stock all-reduces (b0) + host 0.5 ms (b5-hostgap).  Every delta is one measured unit times a count.
Invariant: B x rows = 32 keeps every row-proportional op (HC, matmuls, MoE tokens, QSA live lanes, head) at the plain-B=32 cost, so only
GDN (state per user, serial rows), MoE (E[A] with correlated rows), the MTP layer + head and the verify bookkeeping differ.
tok/s/u = (1 + alpha) / step   (k = 1 draft per round, greedy verify: round = 1 verified token + the draft if accepted).
"""

import json
from pathlib import Path

# ---- measured units (us) -------------------------------------------------------------------------------------------------------------
ANCHOR = 15800.0  # [M] slowest slice replay-only, B=32 plain, front+R1+QSA fast+HC bf8
AR = 15.38  # [M] stock all_reduce 1x4 ring, [32,2048] bf16 (b0/ccl_p4_ring.jsonl); flat 1..32 rows; 64 rows UNMEASURED
AR_ONE_PHASE = 7.76  # [M]-derived bound of a custom one-phase AR (lever)
N_AR = 80
HOST = 500.0  # [M] b5-hostgap median wall - replay
GDN_ITEM = 13.1  # [M] b2-gdn: k.S 3 + delta 1.5 + update 5.6 + q.S 3 per (lane, head) item
GDN_PLAIN32 = 114.3  # [M] in-situ gdn_step, P3 + NoC write split (b4 150.1 - 35.8)
GDN_FRONT2 = 15.0  # [E +-10] extra front end of a 2nd row (conv input read, conv/silu, l2, gates) on the critical core
COPY_STATE_B16 = (
    2 * 8.39e6 / 455e3
)  # us: DRAM->DRAM copy of one layer's fp32 state at 16 users (read+write at 455 GB/s)
A32_R1, A16_R2, A32_R2 = 26.58, 25.02, 32.63  # [M] real-text busiest-chip active experts (mtp_routing.json)
A16_R1 = 19.51  # [M] real-text busiest-chip A for 16 tokens
A_UNI = {32: 44.8, 64: 59.0}
EXPERT_US = 3.97  # [M] b2-experts: moe_compute 29.2 us + 3.97 us / active expert (EP4)
QSA_LANE_PROP = 240.0  # [E] us per QSA layer that scale with LIVE lanes (sdpa 122 + score 37.5 + topk/mask/sel 23 + pool/ring 28 + tails 30)
MTP_HEAD_CHAIN = 52.7 + 287.9 + 44.1  # [M] b2-embhead: mixer P1 + LM head bf8 + greedy tail
MTP_FUSE = 50.0  # [E] embedding row 14.9 [M] + fc_embedding/fc_hidden stream 2 x ~10 + norms/add
MTP_QSA_LAYER_A41 = (
    505.7  # [M]-derived QSA layer (HC bf8, QSA fast, front, R1) at A=41 (b4 693.1 corrected by the merged levers)
)
VERIFY_BOOKKEEPING = 60.0  # [E] accept compare, per-user position/KV-slot update, draft select
ROUND_TRIP = {"m16": 2, "m32": 2}  # extra all-reduces of the MTP layer


def gdn_delta(users, rows, option):
    """us per GDN layer vs the plain B=32 kernel (GDN_PLAIN32)."""
    crit_items = 3 if users == 32 else 2
    base = GDN_PLAIN32 + (crit_items - 3) * GDN_ITEM  # compute-bound: critical-core items
    if rows == 1:
        return base - GDN_PLAIN32
    if option == "naive":  # existing kernel twice on `users` lanes + one state snapshot copy
        copy = COPY_STATE_B16 * (users / 16)
        return 2 * base + copy - GDN_PLAIN32
    if option == "serial":  # new kernel: 2 serial rows in-core, state read once, S1 and S2 both written (double slot)
        return base + crit_items * GDN_ITEM + GDN_FRONT2 - GDN_PLAIN32
    if option == "wy":  # new kernel: 2-row chunk (WY) form, +~3 us of extra row work per item + 8 us front end
        return base + crit_items * 3.0 + 8.0 - GDN_PLAIN32
    raise ValueError(option)


def step(users, rows, option, routing="real", levers=()):
    t = ANCHOR
    t += 30 * gdn_delta(users, rows, option)
    a = {(32, 1): A32_R1, (16, 2): A16_R2, (32, 2): A32_R2}[(users, rows)]
    ref = A32_R1
    if routing == "uniform":
        a, ref = A_UNI[users * rows], A_UNI[32]
    t += 40 * (a - ref) * EXPERT_US
    if users * rows == 64:  # 2 row tiles everywhere (B=32, 2 rows)
        t += 10 * QSA_LANE_PROP  # QSA live lanes double
        t += 0.20 * 2600 + 0.15 * 1900  # HC (M=64) +20 % of 2.6 ms, matmuls (M=64) +15 % of 1.9 ms  [E]
    n_ar = N_AR + 2
    ar = AR * (1.25 if users * rows == 64 else 1.0)  # 64-row AR unmeasured: +25 % assumed
    mtp_layer = MTP_QSA_LAYER_A41 - (41 - a) * EXPERT_US + (QSA_LANE_PROP if users * rows == 64 else 0)
    t += mtp_layer + MTP_FUSE + MTP_HEAD_CHAIN + VERIFY_BOOKKEEPING
    t_ar = n_ar * ar
    if "ar1" in levers:
        t_ar = n_ar * AR_ONE_PHASE
    if "head2" in levers:
        t -= 2 * 0.12e3  # two-stage LM head (TARGETS S6: -0.12 ms per head pass)
    return t + t_ar + HOST


def plain16():
    """Reference: plain B=16, 1 row (no MTP): GDN critical items 3 -> 2, E[A] for 16 tokens, QSA live lanes halve."""
    t = ANCHOR + 30 * gdn_delta(16, 1, None) + 40 * (A16_R1 - A32_R1) * EXPERT_US - 10 * 0.5 * QSA_LANE_PROP
    return t + N_AR * AR + HOST


def main():
    plain = ANCHOR + N_AR * AR + HOST
    out = {
        "plain_B32_step_us": plain,
        "plain_B32_tok_s_u": 1e6 / plain,
        "plain_B16_step_us": plain16(),
        "plain_B16_tok_s_u": 1e6 / plain16(),
    }
    rows = []
    for name, (u, r, opt, lev) in {
        "B16x2 naive (existing kernels, 2 calls + snapshot copy)": (16, 2, "naive", ()),
        "B16x2 serial-2-row GDN kernel (double slot)": (16, 2, "serial", ()),
        "B16x2 WY 2-row GDN kernel": (16, 2, "wy", ()),
        "B16x2 serial + custom AR + 2-stage head": (16, 2, "serial", ("ar1", "head2")),
        "B16x2 WY + custom AR + 2-stage head": (16, 2, "wy", ("ar1", "head2")),
        "B32x2 serial-2-row GDN kernel": (32, 2, "serial", ()),
        "B32x2 WY + custom AR + 2-stage head": (32, 2, "wy", ("ar1", "head2")),
    }.items():
        for routing in ("real", "uniform"):
            s = step(u, r, opt, routing, lev)
            rows.append(
                dict(
                    config=name,
                    routing=routing,
                    users=u,
                    step_us=s,
                    **{f"tok_s_u_a{a}": (1 + a) * 1e6 / s for a in (0.5, 0.7, 0.726, 0.794)},
                    total_tok_s_a0726=u * 1.726 * 1e6 / s,
                )
            )
    out["rows"] = rows
    Path("/home/ttuser/ssinghal/qwen4_program/b6/mtp_cost_model.json").write_text(json.dumps(out, indent=1))
    print(
        f"plain B=32: step {plain / 1e3:.2f} ms -> {1e6 / plain:.1f} tok/s/u ; plain B=16 (reference, no MTP): {plain16() / 1e3:.2f} ms -> {1e6 / plain16():.1f} tok/s/u, {16e6 / plain16():.0f} tok/s total"
    )
    print(
        f"{'config':58s} {'route':7s} {'step ms':>8s} {'a=.5':>6s} {'a=.7':>6s} {'a=.726':>7s} {'a=.794':>7s} {'tot tok/s':>9s}"
    )
    for r in rows:
        print(
            f"{r['config']:58s} {r['routing']:7s} {r['step_us'] / 1e3:8.2f} {r['tok_s_u_a0.5']:6.1f} {r['tok_s_u_a0.7']:6.1f} {r['tok_s_u_a0.726']:7.1f} {r['tok_s_u_a0.794']:7.1f} {r['total_tok_s_a0726']:9.0f}"
        )


if __name__ == "__main__":
    main()
