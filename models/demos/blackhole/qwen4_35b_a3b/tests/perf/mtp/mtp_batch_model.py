# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Batch-configurable step-time model: B users in {1..32} x rows r per user (1 plain, 2 = MTP k=1, 3 = MTP k=2).  CPU, instant.

Every term is a measured unit times a count (b6-mtp-plan); tags: [M] measured, [C] calculated from measured bytes/specs, [E] estimate.
step(B, r) = ANCHOR[M: slowest 40-layer slice, B=32 plain, replay-only 15.80 ms] + deltas for the row-dependent ops + 80 AR + host.
Row-dependent ops (everything else is weight-byte bound with M <= 32 rows: no change with B, the FLOOR):
  GDN      30 x t(L, r)   t(L) = 51.5 + 0.4 L + 15 ceil(L/13) us [M: b2-gdn fit, 8/16/24/32 lanes within 1 us]; extra rows per option [E]
  MoE      40 x 3.97 us x A(T)   A = real-text busiest-chip active experts of T = B r tokens [M: mtp_routing.json], 29.2 us fixed [M]
  QSA      10 x qsa(L)    L = live (user,row) lanes per DP pair = ceil(B r / 2); stock sparse_sdpa max(123.6, 7.0 L) [M @16, E else]
  tiles    T > 32 rows: +1 extra row tile everywhere (HC, matmuls, MoE front/R1)   [E]
  AR       80 x 15.38 us flat <= 32 rows [M]; > 32 rows UNMEASURED (+25 % per extra tile [E])
"""

import json
import math
from pathlib import Path

import mtp_cost_model as cm

PROG = Path("/home/ttuser/ssinghal/qwen4_program/b6")
ROUTE = json.loads((PROG / "mtp_routing.json").read_text())
SDPA16, QSA16 = 123.6, 263.0  # [M] b2-qsa: sparse_sdpa and the whole QSA chain at 16 live lanes (B=32 plain, one pair)
SDPA_PER_LANE = (
    7.0  # [C] 16 lanes x 2.1 MB = 33.6 MB in 123.6 us at the ~300 GB/s gather ceiling -> 2.1 MB / 300 GB/s per lane
)
QSA_REST_SLOPE = (
    3.0  # [E] us per layer per live lane above 16 (indexer score 33.9 us, topk, selection, pool, main_tail grow)
)
MOE_FIXED = 29.2
ITEM, FRONT_FIT = 15.0, 51.5
ALPHA_LOOP, A2 = (
    0.794,
    0.457,
)  # [M] decode-loop first-draft acceptance (288 users); [M] 2nd draft | 1st accepted (128 users, mtp_chain.json)
GDN_ROWS_EXTRA = {"serial": lambda items: items * cm.GDN_ITEM + cm.GDN_FRONT2, "wy": lambda items: items * 3.0 + 8.0}
EXTRA_TILE_NATIVE = (
    520 + 285 + 200
)  # [E] us per step per extra 32-row tile: HC +20 % of 2.6 ms, matmuls +15 % of 1.9 ms, front/R1 +5 us x 40
FILL_TOKEN0 = {
    1: 2.12,
    2: 1.70,
    4: 1.34,
    8: 0.95,
    16: 0.87,
    32: 0.0,
}  # [M] A(B+1 tokens) - A(B): dead rows all feed token 0 (today)


def A(B, r):
    return ROUTE[f"B{B}_r{r}"]["A_busiest"]


def gdn(L, r, opt):
    items = math.ceil(L / 13)
    t = FRONT_FIT + 0.4 * L + ITEM * items
    if r == 1:
        return t
    if (
        opt == "naive"
    ):  # r = 2 only: existing kernel twice + one fp32 state snapshot copy (2.3 us per user, b2-gdn 73.7 us at 32)
        return 2 * t + 2.303 * L
    return t + (r - 1) * GDN_ROWS_EXTRA[opt](items)


def qsa(L, sdpa_keysplit=False):
    sdpa = max(SDPA16 if not sdpa_keysplit else 35.0, SDPA_PER_LANE * L * (1.0 if not sdpa_keysplit else 0.65))
    rest = QSA16 - SDPA16 + (QSA_REST_SLOPE * (L - 16) if L > 16 else 0.3 * (L - 16))
    return sdpa + rest


# Levers [E] (new kernels), each: name -> (ms saved per step at B<=16 rows<=32, owner/size).  Applied only when asked.
LEVERS = {
    "ar1": "custom one-phase AR 15.38 -> 7.76 us [M-derived bound]",
    "head2": "two-stage LM head -0.12 ms per head pass [E, TARGETS S6]",
    "hcfuse": "HC read 30 -> 22 us, HC write absorbed in the AR boundary: -0.9 ms [E, TARGETS bar]",
    "qsa_p2": "QSA P2 fusion 263 -> ~175 us per layer: -0.88 ms [E, b2-qsa P2 plan]",
    "sdpa_ks": "key-split sparse_sdpa over all cores: 123.6 -> ~35 us at L<=4 .. ~80 us at 16 [E, b2-qsa P2 #1]",
    "gdn_p4": "GDN front/balance trims -10 us per layer: -0.3 ms [E]",
    "moe_fix": "trim moe_compute fixed 29.2 -> ~19 us per layer: -0.4 ms [E]",
}


def step(B, r, opt="serial", fill="dup", levers=(), tile="native"):
    T = B * r
    tiles = math.ceil(T / 32)
    L = math.ceil(T / 2)
    mt = r > 1  # MTP round: + MTP layer pass(es) + head chain(s) + verify
    t = cm.ANCHOR
    t += 30 * (gdn(B, r, opt) - gdn(32, 1, opt))
    a = A(B, r)
    if fill == "token0" and B < 32 and T <= 32:
        a += FILL_TOKEN0[B]
    t += 40 * cm.EXPERT_US * (a - cm.A32_R1)
    q = qsa(L, "sdpa_ks" in levers)
    t += 10 * (q - QSA16)
    t += (tiles - 1) * (EXTRA_TILE_NATIVE if tile == "native" else 3900)
    ar = cm.AR * (1 + 0.25 * (tiles - 1))
    n_ar = cm.N_AR
    if (
        mt
    ):  # MTP layer (QSA-type, A41 anchor [M-derived]) per pass; k=1: one pass on r*B rows; k=2: pass on 3B rows + chained pass on B rows
        passes = [(B, r)] + ([(B, 1)] if r == 3 else [])
        for pb, pr in passes:
            pa, pl = A(pb, pr), math.ceil(pb * pr / 2)
            t += cm.MTP_QSA_LAYER_A41 - (41 - pa) * cm.EXPERT_US - QSA16 + qsa(pl, "sdpa_ks" in levers)
            t += cm.MTP_FUSE + cm.MTP_HEAD_CHAIN
            n_ar += 2
        t += cm.VERIFY_BOOKKEEPING
    t_ar = n_ar * (cm.AR_ONE_PHASE if "ar1" in levers else ar)
    if "head2" in levers:
        t -= 0.12e3 * (1 + (1 + (r == 3)) * mt)
    if "hcfuse" in levers:
        t -= 900
    if "qsa_p2" in levers:
        t -= 10 * 88
    if "gdn_p4" in levers:
        t -= 30 * 10
    if "moe_fix" in levers:
        t -= 40 * 10
    return t + t_ar + cm.HOST


def toks(r, a1, a2=A2):
    return 1.0 if r == 1 else (1 + a1 if r == 2 else 1 + a1 + a1 * a2)


def roofline(B, r):
    """DRAM bytes per chip per step [C] (TARGETS s5 policy: HC bfp8, GDN state bf16, KV bfp8; real-text A) -> (GB, ms at 455 GB/s)."""
    T, L = B * r, math.ceil(B * r / 2)
    exp = 1.768e-3 * 40 * A(B, r)  # 1.768 MB per expert per layer = 3.168 GB / (44.8 x 40) [C, TARGETS s5]
    state = 0.503 * B / 32 + 0.019  # GDN state read+write once (serial / WY keep S0 in L1) + conv rings
    kv = (0.179 + 0.087) * L / 16
    mtp = (
        0.0 if r == 1 else 0.135 * (1 + (r == 3)) + (0.02 + 1.768e-3 * A(B, r)) * (1 + (r == 3))
    )  # LM head bfp8 + one decoder layer per pass
    gb = 0.602 + 0.449 + exp + state + kv + mtp
    return gb, gb / 0.455


def main():
    out, lines = [], []
    hdr = f"{'B':>3} {'mode':6s} {'rows':>4} {'stage':5s} {'step ms':>8} {'a=.6':>6} {'a=.726':>7} {'a=.794':>7} {'tot@.726':>8} {'step200':>8} {'roof ms':>8} {'roof t/s/u':>10}"
    lines.append(hdr)
    for B in (1, 2, 4, 8, 16, 32):
        for r, mode in ((1, "plain"), (2, "k=1"), (3, "k=2")):
            T = B * r
            for stage, lev, fill in (("A", (), "dup"), ("B", tuple(k for k in LEVERS), "dup")):
                s = step(B, r, "serial", fill, lev)
                f = lambda a: toks(r, a) * 1e6 / s
                gb, rm = roofline(B, r)
                rs = rm * 1e3 + 0.62e3 + cm.HOST + 460.0  # DRAM floor + custom AR 80 x 7.76 + host + 460 x 1 us launch
                need = toks(r, 0.726) * 1e3 / 200.0  # ms of step for 200 tok/s/u (a=.726; k=2 uses a2 .457)
                row = dict(
                    B=B,
                    mode=mode,
                    rows=T,
                    stage=stage,
                    step_ms=s / 1e3,
                    a06=f(0.6),
                    a0726=f(0.726),
                    a0794=f(0.794),
                    total_a0726=B * f(0.726),
                    step_for_200_ms=need,
                    roof_dram_ms=rm,
                    roof_step_ms=rs / 1e3,
                    roof_tok_s_u=toks(r, 0.726) * 1e6 / rs,
                    GB=gb,
                )
                out.append(row)
                lines.append(
                    f"{B:3d} {mode:6s} {T:4d} {stage:5s} {s / 1e3:8.2f} {row['a06']:6.1f} {row['a0726']:7.1f} {row['a0794']:7.1f} "
                    f"{row['total_a0726']:8.0f} {need:8.2f} {rs / 1e3:8.2f} {row['roof_tok_s_u']:10.1f}"
                )
    # floor decomposition at B=4 plain (stage A, today's kernels + B-aware lanes) [M-derived]
    B = 4
    rest = cm.ANCHOR - 30 * gdn(32, 1, "serial") - 40 * (MOE_FIXED + cm.EXPERT_US * cm.A32_R1) - 10 * QSA16
    floor = dict(
        rest_HC_dense_front_head_ple_us=rest,
        gdn_us=30 * gdn(B, 1, "serial"),
        moe_compute_us=40 * (MOE_FIXED + cm.EXPERT_US * A(B, 1)),
        qsa_us=10 * qsa(math.ceil(B / 2)),
        ar_us=cm.N_AR * cm.AR,
        host_us=cm.HOST,
    )
    floor["total_us"] = sum(floor.values())
    lines.append("")
    lines.append("B=4 plain floor decomposition (us): " + json.dumps({k: round(v) for k, v in floor.items()}))
    lines.append(
        f"[check] step(4,1,A) = {step(4, 1) :.0f} us ; token-0 fill penalty at B=4: {40 * cm.EXPERT_US * FILL_TOKEN0[4]:.0f} us"
    )
    sweep = {f"B{B}_r{r}": A(B, r) for B in (1, 2, 4, 8, 16, 32) for r in (1, 2, 3)}
    (PROG / "mtp_batch_model.json").write_text(
        json.dumps(dict(rows=out, floor_B4=floor, A=sweep, levers=LEVERS), indent=1)
    )
    txt = "\n".join(lines)
    (PROG / "mtp_batch_model.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
