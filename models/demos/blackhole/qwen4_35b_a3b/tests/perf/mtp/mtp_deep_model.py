# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Step model for DEEP speculation shapes (chain depth k, trees, spine) at B = 4 / 8 / 16 (b6-mtp-plan). CPU, instant.

Shape = widths per level (full tree: every node expanded) or spine (m candidates at level 1, then a chain from the rank-1 branch only).
Verify rows per user 1 + N (N draft nodes), T = B (1 + N) <= 32 (one tile; else flagged).  Terms (all per step, us; units as mtp_batch_model.py):
  GDN   30 x [fit(B P) + Drows x (13.1 ceil(B P / 13) + 15)]   P = leaf paths (each root-to-leaf path is a lane item that forks the root state:
        extra DRAM reads only; the root row is recomputed per path), Drows = serial draft rows of the deepest path     [fit M, rows E]
  MoE   40 x 3.97 x A(T)        A = real-text busiest chip: chain rows = consecutive positions (B{B}_r{r}), tree rows = independent tokens (B{T}_r1) [M]
  QSA   10 x qsa(ceil(T/2))     stock sparse_sdpa flat below 17 lanes/pair [M]
  draft D passes: pass 1 on all T verify rows (the origin row is picked by the accept index), pass l = 2..D on the expanding nodes of level l-1
        (B x n rows); each pass = QSA-type layer (505.7 us at A41 [M-derived]) + fuse 50 + draft head + 2 AR; head full 385 [M] or pruned [E]
  bookkeeping 60 + 10 (N-1) [E]; AR 80 x 15.38 + host 0.5 ms [M]
"""

import json
import math
import sys
from pathlib import Path

import mtp_batch_model as bm
import mtp_cost_model as cm

PROG = Path("/home/ttuser/ssinghal/qwen4_program/b6")
ROUTE = json.loads((PROG / "mtp_routing.json").read_text())
HEAD_FULL = cm.MTP_HEAD_CHAIN  # 52.7 mixer + 287.9 LM head bf8 + 44.1 tail [M]
PR_E = 0.992  # [M] E loss of the 16K pruned draft head: joint hit1 -1.35 pts, hit1&2 -0.4 pts of 0.71 / 0.27 (held-out users)
HEAD_PRUNED = {
    K: 52.7 + (288.0 * K / 248320 + 15.0) + 25.0 for K in (8192, 16384, 32768)
}  # [E] stream K/248320 of the head + 15 us ramp + small tail


def a_ind(T):
    pts = sorted(
        (int(k[1:].split("_")[0]), v["A_busiest"])
        for k, v in ROUTE.items()
        if k.endswith("_r1") and k[1:].split("_")[0].isdigit()
    )
    for (t0, a0), (t1, a1) in zip(pts, pts[1:]):
        if t0 <= T <= t1:
            return a0 + (a1 - a0) * (T - t0) / (t1 - t0) if t1 > t0 else a0
    return pts[-1][1]


def a_rows(B, r, chain):
    key = f"B{B}_r{r}"
    return ROUTE[key]["A_busiest"] if chain and key in ROUTE else a_ind(B * r)


def shape_info(name, spec):
    """-> dict(N, D, P, expand[l] (nodes expanded to make level l, l>=2), chain)."""
    if isinstance(spec, tuple):  # spine
        m, c = spec
        return dict(N=m + c, D=c + 1, P=m, expand=[1] * c, chain=False, paths=m)
    n, p, lv = 0, 1, []
    for w in spec:
        p *= w
        n += p
        lv.append(p)
    return dict(N=n, D=len(spec), P=lv[-1], expand=lv[:-1], chain=all(w == 1 for w in spec), paths=lv[-1])


def pass_us(B, rows_per_user, chain, head, levers, first=False):
    rows = B * rows_per_user
    a = a_rows(B, rows_per_user, chain) if rows_per_user in (1, 2, 3, 4, 5, 6, 7, 8) and chain else a_ind(rows)
    lanes = math.ceil(rows / 2)
    t = cm.MTP_QSA_LAYER_A41 - (41 - a) * cm.EXPERT_US - bm.QSA16 + bm.qsa(lanes, "sdpa_ks" in levers)
    return t + cm.MTP_FUSE + head + 2 * (cm.AR_ONE_PHASE if "ar1" in levers else cm.AR)


def step(B, spec, head=HEAD_FULL, levers=(), gdn="serial"):
    s = shape_info("", spec)
    N, D, P = s["N"], s["D"], s["P"]
    T = B * (1 + N)
    t = cm.ANCHOR
    lanes_g = B * P
    items = math.ceil(lanes_g / 13)
    extra = (
        D * (items * cm.GDN_ITEM + cm.GDN_FRONT2) if gdn == "serial" else D * (3.0 * items + 2.0) + 6.0
    )  # WY chunk form [E]
    t += 30 * (bm.FRONT_FIT + 0.4 * lanes_g + bm.ITEM * items + extra - bm.gdn(32, 1, "serial"))
    t += 40 * cm.EXPERT_US * (a_rows(B, 1 + N, s["chain"]) - cm.A32_R1)
    t += 10 * (bm.qsa(math.ceil(T / 2), "sdpa_ks" in levers) - bm.QSA16)
    # draft: pass 1 on all T rows, passes 2..D on the expanding nodes
    t += pass_us(B, 1 + N, s["chain"], head, levers, True)
    for e in s["expand"]:
        t += pass_us(B, e, s["chain"] and e == 1, head, levers)
    t += cm.VERIFY_BOOKKEEPING + 10 * max(N - 1, 0)
    n_ar = cm.N_AR + 2 * D
    t += n_ar * (cm.AR_ONE_PHASE if "ar1" in levers else cm.AR)
    if "head2" in levers:
        t -= 0.12e3 * (1 + D)
    if "hcfuse" in levers:
        t -= 900
    if "qsa_p2" in levers:
        t -= 880
    if "gdn_p4" in levers:
        t -= 300
    if "moe_fix" in levers:
        t -= 400
    return t + cm.HOST, T


def bytes_floor_us(B, rows_per_user, head_mb=135.0):
    """DRAM floor of one MTP pass: layer dense+HC 26.3 MB + fc 4.5 MB + A x 1.768 MB + draft head, at 455 GB/s [C]."""
    a = a_ind(B * rows_per_user)
    return (26.3 + 4.5 + 1.768 * a + head_mb) / 0.455


def main(workload=""):
    """workload "" = docs (mtp_deep.json); "gsm8k" = mtp_deep_gsm8k.json (GSM8K answer region, mtp_gsm8k_stats.py)."""
    sfx = f"_{workload}" if workload else ""
    st = json.loads((PROG / f"mtp_deep{sfx}.json").read_text())
    pr_e = (
        st.get("pruned16k_answer", {}).get("2", {}).get("PR_E", PR_E)
    )  # E loss of the 16K pruned head, measured per workload
    chain_E = {}
    for k in (1, 2, 3, 4, 5, 6, 7):
        chain_E[k] = (
            1 + sum(st["chain"][str(d)]["joint_tf"]["v"] for d in range(1, k + 1)),
            1 + sum(st["chain"][str(d)]["joint_loop"]["v"] for d in range(1, k + 1)),
        )
    shapes = {f"chain{k}": [1] * k for k in (1, 2, 3, 4, 5, 6, 7)}
    shapes.update(
        {
            "[2]": [2],
            "[3]": [3],
            "[4]": [4],
            "[2]+c2": (2, 2),
            "[2]+c4": (2, 4),
            "[3]+c2": (3, 2),
            "[4]+c3": (4, 3),
            "[2,2]": [2, 2],
            "[3,2]": [3, 2],
            "[2,2,2]": [2, 2, 2],
            "[4,2,1,1]": [4, 2, 1, 1],
        }
    )
    rows, lines = [], []
    lines.append(
        f"{'B':>2} {'shape':10s} {'N':>2} {'rows':>4} {'E_tf':>5} {'E_loop':>6} {'stepA':>6} {'t/s/u A':>7} {'stepB':>6} {'t/s/u B':>7} {'A+pr16k':>8} {'all+WY+pr':>9} {'step200(loop)':>8}"
    )
    for B in (4, 8, 16):
        for name, spec in shapes.items():
            info = shape_info(name, spec)
            if B * (1 + info["N"]) > 32:
                continue
            e_tf = st["trees"][name]["E"]
            e_loop = st["trees"][name]["E_loop"]
            sA, T = step(B, spec)
            sB, _ = step(B, spec, levers=tuple(bm.LEVERS))
            pA, _ = step(B, spec, head=HEAD_PRUNED[16384])
            pB, _ = step(B, spec, head=HEAD_PRUNED[16384], levers=tuple(bm.LEVERS), gdn="wy")
            e = e_loop
            r = dict(
                B=B,
                shape=name,
                N=info["N"],
                rows=T,
                E_tf=e_tf,
                E_loop=e_loop,
                stepA=sA / 1e3,
                A=e * 1e6 / sA,
                stepB=sB / 1e3,
                Bt=e * 1e6 / sB,
                prA=e * pr_e * 1e6 / pA,
                prB=e * pr_e * 1e6 / pB,
                stepC=pB / 1e3,
                need200=e / 0.2,
                A_tf=e_tf * 1e6 / sA,
                prB_tf=e_tf * 1e6 / pB,
            )
            rows.append(r)
            lines.append(
                f"{B:2d} {name:10s} {info['N']:2d} {T:4d} {e_tf:5.2f} {e_loop:6.2f} {sA / 1e3:6.2f} {r['A']:7.1f} {sB / 1e3:6.2f} {r['Bt']:7.1f} {r['prA']:8.1f} {r['prB']:8.1f} {r['need200']:8.2f}"
            )
    lines.append("")
    lines.append(
        "chain E[tokens/round] (tf, loop): " + json.dumps({k: [round(x, 3) for x in v] for k, v in chain_E.items()})
    )
    for B, r in ((4, 2), (4, 4), (8, 2), (16, 2)):
        lines.append(
            f"MTP pass DRAM floor B={B} rows/user={r}: full head {bytes_floor_us(B, r):.0f} us, pruned 16K {bytes_floor_us(B, r, 8.9):.0f} us [C]; measured-unit pass {pass_us(B, r, True, HEAD_FULL, ()):.0f} us / pruned {pass_us(B, r, True, HEAD_PRUNED[16384], ()):.0f} us"
        )
    lines.append("plain B: " + json.dumps({B: round(bm.step(B, 1) / 1e3, 2) for B in (4, 8, 16)}))
    lines.append(f"pruned-16K head E factor used: {pr_e:.4f}")
    (PROG / f"mtp_deep_model{sfx}.json").write_text(
        json.dumps(dict(rows=rows, chain_E=chain_E, head_pruned=HEAD_PRUNED), indent=1)
    )
    txt = "\n".join(lines)
    (PROG / f"mtp_deep_model{sfx}.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
