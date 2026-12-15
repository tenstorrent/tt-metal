# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A0c numerics ladder (HOST ONLY, torch, no device): operand precision of the chunked / WY GDN verify round, option by option, against the fp64 serial chain.

The chunked round (``test_gdn_rows_full_no_device.wy_round``) has two kinds of matrix products, and the matrix engine feeds both operands through registers that hold at most tf32 (10 mantissa bits):
  * ``mm``    = every product that touches the state or the rows: K S_0, Q S_0, the grams K K^T / Q K^T, the cumulative sum of ln g (a 0/1 matrix times ln g), the o term (Q K^T o E) U, the commit K^T diag(gamma) U;
  * ``solve`` = the (W x W) unit-lower-triangular solve: the Neumann products (I - L)(I + L^2)(I + L^4) and the application U = (I + L)^-1 R.
Operand options: ``tf32`` (one matmul pass, what ``gdn_step`` does today at HiFi4: operands cut to 10 mantissa bits, fp32 accumulate), ``bf16`` (7 bits: LoFi / bf16 CBs), ``fp32x3`` (three tf32 passes on a hi / lo split of each operand: hi hi + hi lo + lo hi, ~fp32),
and for the solve only ``sfpu`` (``triangle_solve_tile``: exact fp32 forward substitution on the SFPU, nothing is rounded).  Everything elementwise (exp, products, sums) is fp32 on the SFPU in every option.
The reference is the serial chain in fp64.  The baselines are the serial recurrence at the precision it runs at today (fp32 state, tf32 operands: ``B1``, the apples-to-apples one) and with exact fp32 operands (``B2``, the idealised one).
Every cell: ROUNDS rounds with the state carried across rounds (V2 rebuilds it from the records each round), a random accepted prefix n in 1..W per round, the worst over rounds and seeds of
S rel (max |dS| / max |S|, the carried state vs the fp64 chain over the accepted rows) and o rel (the accepted rows of the round's o).
``python chunk_numerics_ladder.py [--rounds 128] [--w 4,8] [--seeds 1,2] [--out FILE.json]``  (pin it: OMP_NUM_THREADS=2, nice, cores 12-15)."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO))
os.environ.setdefault("TT_METAL_MOCK_CLUSTER_DESC_PATH", "")  # the tests module imports gdn_step (host only)

OPERANDS = ("tf32", "bf16", "fp32x3")
SOLVES = ("tf32", "bf16", "fp32x3", "sfpu")


def tf32(x):
    """Round to nearest even to 10 mantissa bits (what the unpacker hands the matrix engine)."""
    b = x.contiguous().float().view(torch.int32)
    return ((b + 0xFFF + ((b >> 13) & 1)) & ~0x1FFF).view(torch.float32)


def bf16(x):
    return x.float().to(torch.bfloat16).to(torch.float32)


def mm(eq, a, b, mode):
    """einsum of two operands at the operand precision ``mode``; fp32 accumulate."""
    if mode == "exact" or mode == "sfpu":
        return torch.einsum(eq, a.float(), b.float())
    if mode == "tf32":
        return torch.einsum(eq, tf32(a), tf32(b))
    if mode == "bf16":
        return torch.einsum(eq, bf16(a), bf16(b))
    if mode == "fp32x3":
        ah, bh = tf32(a), tf32(b)
        al, bl = tf32(a.float() - ah), tf32(b.float() - bh)
        return torch.einsum(eq, ah, bh) + torch.einsum(eq, ah, bl) + torch.einsum(eq, al, bh)
    raise ValueError(mode)


def wy_round_q(s0, q, k, v, beta, log_g, n, op, solve):
    """The chunked round (same algebra as ``wy_round``, exponent clamped) with the operand precision of every matrix product chosen: returns (o [W, 8, DK], the state committed after ``n`` rows)."""
    w = k.shape[0]
    tri = torch.tril(torch.ones(w, w))
    cum = mm("ji,ih->jh", tri, log_g, op)  # cumulative sum of ln g as a matmul with the 0/1 lower-triangular matrix
    gam = (cum[:, None, :] - cum[None, :, :]).clamp(max=0).exp()
    low = torch.tril(torch.ones(w, w), diagonal=-1)[:, :, None]
    incl = tri[:, :, None]
    kk = mm("jhd,ihd->jih", k, k, op)
    qk = mm("jhd,ihd->jih", q, k, op)
    ks0 = mm("jhd,hde->jhe", k, s0, op)
    qs0 = mm("jhd,hde->jhe", q, s0, op)
    rhs = beta[:, :, None] * (v - cum.exp()[:, :, None] * ks0)
    lmat = (beta[:, None, :] * gam * kk * low).permute(2, 0, 1)  # [h, j, i]
    eye = torch.eye(w)
    if solve == "sfpu":
        u = torch.linalg.solve_triangular((eye + lmat), rhs.permute(1, 0, 2), upper=False, unitriangular=True).permute(
            1, 0, 2
        )
    else:
        inv, p = eye - lmat, lmat
        for _ in range(max(1, math.ceil(math.log2(w))) if w > 1 else 0):
            p = torch.stack([mm("ij,jk->ik", p[h], p[h], solve) for h in range(p.shape[0])])
            inv = torch.stack([mm("ij,jk->ik", inv[h], eye + p[h], solve) for h in range(p.shape[0])])
        u = mm("hji,ihe->jhe", inv, rhs, solve)
    o = cum.exp()[:, :, None] * qs0 + mm("jih,ihe->jhe", qk * incl * gam, u, op)
    wgt = (cum[n - 1][None, :] - cum[:n]).exp()
    s_n = cum[n - 1].exp()[:, None, None] * s0 + mm("ihd,ihe->hde", k[:n] * wgt[:, :, None], u[:n], op)
    return o, s_n


def serial_chain(s0, q, k, v, beta, log_g, mode, dtype=torch.float32):
    """The serial recurrence over the given rows (``mode``: 'exact' fp32/fp64 operands, 'tf32' device-like): returns (o rows, final state)."""
    t = {"exact": lambda x: x, "tf32": tf32}[mode]
    s, outs = s0.to(dtype), []
    for j in range(q.shape[0]):
        s = s * log_g[j].to(dtype).exp()[:, None, None]
        rem = (t(s).to(dtype) * t(k[j]).to(dtype)[:, :, None]).sum(-2)
        u = (v[j].to(dtype) - rem) * beta[j].to(dtype)[:, None]
        s = s + t(k[j]).to(dtype)[:, :, None] * t(u).to(dtype)[:, None, :]
        outs.append((t(s).to(dtype) * t(q[j]).to(dtype)[:, :, None]).sum(-2))
    return torch.stack(outs), s


def rel(a, b):
    return float((a.double() - b.double()).abs().max() / b.double().abs().max())


def run(rounds, ws, seeds, combos, log=print):
    from models.demos.blackhole.qwen4_35b_a3b.tests import test_gdn_rows_full_no_device as T

    result = {}
    for w in ws:
        # (op, solve) = None -> the serial baselines
        cells = {("serial", "fp64"): None, ("serial", "tf32"): None, ("serial", "exact"): None}
        cells.update({c: None for c in combos})
        worst = {c: [0.0, 0.0] for c in cells if c[0] != "serial" or c[1] != "fp64"}
        for seed in seeds:
            gen = torch.Generator().manual_seed(seed)
            s0 = T.make_inputs(seed)["state"][0].clone()
            st = {c: s0.clone() for c in worst}
            s64 = s0.double()
            for r in range(1, rounds + 1):
                q, k, v, z, beta, log_g = T.row_inputs(T.make_inputs(1000 * seed + r), w)
                n = int(torch.randint(1, w + 1, (1,), generator=gen))
                o64, s64 = serial_chain(s64, *(x[:n] for x in (q, k, v, beta, log_g)), "exact", torch.float64)
                for c in worst:
                    if c[0] == "serial":
                        o_c, st[c] = serial_chain(st[c], *(x[:n] for x in (q, k, v, beta, log_g)), c[1])
                        o_c = o_c[:n]
                    else:
                        o_all, st[c] = wy_round_q(st[c], q, k, v, beta, log_g, n, c[0], c[1])
                        o_c = o_all[:n]
                    worst[c][0] = max(worst[c][0], rel(o_c, o64))
                    worst[c][1] = max(worst[c][1], rel(st[c], s64))
        for c, (o_e, s_e) in worst.items():
            result[f"W{w}|{c[0]}|{c[1]}"] = {"o": o_e, "S": s_e}
        log(f"W={w} done ({rounds} rounds x {len(seeds)} seeds)")
    return result


# ---- the modelled cost of an operand set.  The census is that of the G-A0c stub's ``chunked_round`` (kernels/compute.cpp, counted per op class; W <= 4 uses 2 Neumann products, W > 4 uses 4):
# MM = matmul tiles (conv shift 36 fixed, ``mm`` group 63, ``solve`` group 6 / 8), CP = copy tiles, SF = SFPU ops, FP = FPU broadcast ops, TR = transposes, PK = packs.  Unit costs in us as in KA_DESIGN.md section 3
# (calibrated on the serial stub, [E]); the matmul unit by operand option is an ASSUMPTION (LoFi 1 phase, HiFi4 4 phases + fixed unpack / pack share; fp32x3 = 3 HiFi4 passes + the hi / lo split).
CENSUS = {
    "short": dict(MM=36 + 63 + 6, CP=43, SF=41, FP=15, TR=9, PK=106),
    "long": dict(MM=36 + 63 + 8, CP=44, SF=42, FP=15, TR=9, PK=108),
}
UNIT = dict(CP=0.075, SF=0.075, FP=0.075, TR=0.10, PK=0.08)
MM_US = {"tf32": 0.12, "bf16": 0.05, "fp32x3": 0.51}
N_MM, N_SOLVE = 63, {"short": 6, "long": 8}
TRI_AUX = {
    "short": 1.1,
    "long": 1.7,
}  # the Neumann products + their elementwise / pack steps that a SFPU solve replaces, net of its 4 copies (us); the 4 solves themselves cost 4 X, X UNMEASURED


def chunk_us(w, op, solve, tri_us=None):
    """Modelled per-round chunk-side compute (conv shifts + commit + verify) in us for W rows, operand set (op, solve)."""
    c = CENSUS["short" if w <= 4 else "long"]
    kind = "short" if w <= 4 else "long"
    base = 36 * MM_US["tf32"] + sum(UNIT[k] * c[k] for k in UNIT) + N_MM * MM_US[op]
    if (
        solve == "sfpu"
    ):  # the Neumann products + their aux steps (net of the 4 RHS copies) are replaced by 4 triangle_solve_tile calls of X us
        return None if tri_us is None else base + N_SOLVE[kind] * MM_US["tf32"] - TRI_AUX[kind] + 4 * tri_us
    return base + N_SOLVE[kind] * MM_US[solve]


def table(res, ws=(4, 5, 8)):
    """Markdown ladder: error vs fp64 (worst over rounds / seeds), the ratio to B1 (serial, tf32 operands: what runs today) and B2 (serial, exact fp32), the modelled us, the verdict."""
    rows = [
        "| operands (matmuls / solve) | "
        + " | ".join(f"W={w} o, S" for w in ws)
        + " | worst ratio vs B1 | vs B2 | chunk us (W=8) | within 2x of B1 |",
        "|---|" + "---|" * (len(ws) + 4),
    ]
    for w_ in (("serial", "tf32"), ("serial", "exact")):
        cells = [f"{res[f'W{w}|{w_[0]}|{w_[1]}']['o']:.1e}, {res[f'W{w}|{w_[0]}|{w_[1]}']['S']:.1e}" for w in ws]
        rows.append(
            f"| serial chain, {'tf32 operands (B1: today)' if w_[1] == 'tf32' else 'exact fp32 (B2)'} | "
            + " | ".join(cells)
            + " | - | - | - | - |"
        )
    verdicts = {}
    for op in OPERANDS:
        for so in SOLVES:
            cells, r1, r2 = [], 0.0, 0.0
            for w in ws:
                e = res[f"W{w}|{op}|{so}"]
                b1, b2 = res[f"W{w}|serial|tf32"], res[f"W{w}|serial|exact"]
                cells.append(f"{e['o']:.1e}, {e['S']:.1e}")
                r1 = max(r1, e["o"] / b1["o"], e["S"] / b1["S"])
                r2 = max(r2, e["o"] / b2["o"], e["S"] / b2["S"])
            us = chunk_us(8, op, so)
            ok = r1 <= 2.0
            verdicts[(op, so)] = (ok, us, r1, r2)
            rows.append(
                f"| {op} / {so} | "
                + " | ".join(cells)
                + f" | {r1:.3g}x | {r2:.3g}x | {'%.1f' % us if us is not None else '4 X + ' + '%.1f' % (chunk_us(8, op, 'tf32') - TRI_AUX['long'])} | {'yes' if ok else 'no'} |"
            )
    qualifying = {k: v for k, v in verdicts.items() if v[0]}
    best = min((k for k, v in qualifying.items() if v[1] is not None), key=lambda k: qualifying[k][1])
    rows.append("")
    rows.append(
        f"cheapest set within 2x of B1 (modelled): **{best[0]} matmuls / {best[1]} solve** = {qualifying[best][1]:.1f} us per round at W=8, {qualifying[best][2]:.2f}x B1, {qualifying[best][3]:.0f}x B2"
    )
    within_b2 = [k for k, v in verdicts.items() if v[3] <= 2.0]
    rows.append(
        "sets within 2x of B2 (exact fp32 serial): "
        + (
            ", ".join(f"{a}/{b}" for a, b in within_b2)
            if within_b2
            else "none (best fp32x3 / fp32x3 at %.1fx)" % min(v[3] for v in verdicts.values())
        )
    )
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=128)
    ap.add_argument("--w", default="4,8")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--table", default=None, help="print the markdown table of a result file (no run)")
    args = ap.parse_args()
    if args.table:
        print(table(json.loads(Path(args.table).read_text())))
        return
    combos = [(op, so) for op in OPERANDS for so in SOLVES]
    res = run(args.rounds, [int(x) for x in args.w.split(",")], [int(x) for x in args.seeds.split(",")], combos)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
