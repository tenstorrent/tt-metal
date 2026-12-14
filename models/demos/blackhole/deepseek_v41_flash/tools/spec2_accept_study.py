# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Expected accepted drafts per round for the speculative verification rules (tt/spec2_verify.py) at k = 3 / 5, from measured per-position acceptance.

1. Point-mass (argmax) drafts, the served DSpark drafter: the match rule (served), the token rule and the block rule have the same law of tau, so
   E[accepted] = sum_i prod_{j<=i} alpha_j for all three ([C], exact; tests/test_spec2_verify_cpu.py::test_pointmass_tau_law_identical).
2. Sampled drafts (counterfactual: the drafter draws X_i ~ q_i instead of argmax q_i): toy model calibrated per position so that the point-mass
   acceptance E[p(argmax q)] equals the measured alpha_j, for a grid of drafter-noise levels sigma. Laws over 32 candidates (the served law is a top-32
   truncation), target and drafter both with temperature 1 and top-p 0.95 (rel9 eval settings). [E]: the toy family decides the answer; the real
   p / q pairs come from the DSV41_SPEC2_DUMP measurement (tools/spec2_dump_eval.py).

Usage: python tools/spec2_accept_study.py [--mc 20000] [--seed 0]
"""

import argparse

import torch

from models.demos.blackhole.deepseek_v41_flash.tt import spec2_verify as sv

# per-position conditional acceptance alpha_j, rel9 0.28.0 final runs, sampled evals (temperature 1.0, top-p 0.95), vLLM SpecDecoding metric lines
# inside each eval window (tools: rel10/spec2/tools/accept_from_logs.py). alpha_4 is diluted by k=3 rounds in the vLLM counters (set to alpha_3);
# alpha_5 = r5 / r4 counts k=5 rounds only.
MEASURED = {
    "gsm8k_b8": [0.866, 0.848, 0.844, 0.844, 0.824],
    "gpqa_b8": [0.634, 0.629, 0.621, 0.621, 0.734],
    "tau3_b8": [0.800, 0.775, 0.770, 0.770, 0.870],
    "gsm8k_b16": [0.879, 0.858, 0.851, 0.851, 0.852],
    "gpqa_b16": [0.632, 0.629, 0.623, 0.623, 0.566],
}
V = 32
TOP_P = 0.95


def nucleus(z, top_p=TOP_P):
    p = torch.softmax(z, -1)
    if top_p >= 1.0:
        return p
    vals, order = torch.sort(p, -1, descending=True)
    keep = (torch.cumsum(vals, -1) - vals) < top_p
    vals = torch.where(keep, vals, torch.zeros_like(vals))
    out = torch.empty_like(p).scatter_(-1, order, vals)
    return out / out.sum(-1, keepdim=True)


def draw_pq(n, s0, sigma, g):
    """n positions: target logits z = s * N(0,1) (s log-normal around s0: a mix of peaked and flat positions), drafter logits z + sigma * N(0,1)."""
    s = s0 * torch.exp(0.8 * torch.randn(n, 1, generator=g))
    z = s * torch.randn(n, V, generator=g)
    zq = z + sigma * torch.randn(n, V, generator=g)
    return nucleus(z), nucleus(zq)


def pm_accept(p, q):
    return torch.gather(p, -1, q.argmax(-1, keepdim=True)).squeeze(-1)


def fit_s0(alpha, sigma, n, seed):
    lo, hi = 0.05, 60.0
    for _ in range(40):
        mid = (lo * hi) ** 0.5
        p, q = draw_pq(n, mid, sigma, torch.Generator().manual_seed(seed))
        if float(pm_accept(p, q).mean()) < alpha:
            lo = mid
        else:
            hi = mid
    return (lo * hi) ** 0.5


def e_len_pointmass(alpha, k):
    out, run = 0.0, 1.0
    for j in range(k):
        run *= alpha[j]
        out += run
    return out


def e_len_sampled(alpha, k, sigma, n, seed):
    """MC over positions and drafts; exact law of tau given the drafts. -> dict(rule: E[accepted]) plus per-position diagnostics."""
    g = torch.Generator().manual_seed(seed + 1)
    Ps, Qs, diag = [], [], []
    for j in range(k):
        s0 = fit_s0(alpha[j], sigma, n, seed + 100 + j)
        p, q = draw_pq(n, s0, sigma, g)
        Ps.append(p)
        Qs.append(q)
        diag.append(
            dict(
                pm=float(pm_accept(p, q).mean()),
                greedy=float((p.argmax(-1) == q.argmax(-1)).double().mean()),
                tok=float(torch.minimum(p, q).sum(-1).mean()),
                match=float((p * q).sum(-1).mean()),
            )
        )
    P = torch.stack(Ps + [Ps[-1]], dim=1)  # the bonus row does not enter the law of tau
    Q = torch.stack(Qs, dim=1)
    X = sv.sample_cat(Q, torch.rand(n, k, generator=g))
    ar = torch.arange(k + 1, dtype=P.dtype)
    res = {
        "match": float((sv.tau_law_match(P, X) * ar).sum(-1).mean()),
        "token": float((sv.tau_law_token(P, Q, X) * ar).sum(-1).mean()),
        "block": float((sv.tau_law_block(P, Q, X) * ar).sum(-1).mean()),
    }
    Qpm = torch.nn.functional.one_hot(Q.argmax(-1), V).to(P.dtype)
    Xpm = Q.argmax(-1)
    res["pm_toy"] = float((sv.tau_law_match(P, Xpm) * ar).sum(-1).mean())
    res["pm_block_toy"] = float((sv.tau_law_block(P, Qpm, Xpm) * ar).sum(-1).mean())
    return res, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigmas", default="0.25,0.5,1.0,1.5,2.0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    sig = [float(x) for x in a.sigmas.split(",")]
    print(
        "E[accepted drafts] per round (tokens per round = 1 + E[accepted]); point-mass = served rule = block rule on argmax drafts [C]"
    )
    print(
        "sampled-draft columns [E, toy]: drafter noise sigma; greedy = P(argmax p == argmax q) of the calibrated toy, tok1 = mean sum min(p,q) at position 1"
    )
    for name, alpha in MEASURED.items():
        for k in (3, 5):
            base = e_len_pointmass(alpha, k)
            print(f"\n{name} k={k}: point-mass {base:.3f} (tokens/round {1 + base:.3f})")
            print(
                "   sigma  greedy  pm1    tok1   | pm_toy  pmblk_toy | match_s  token_s  block_s | block_s/pm  block_s/token_s"
            )
            for s in sig:
                r, d = e_len_sampled(alpha, k, s, a.mc, a.seed)
                print(
                    f"   {s:4.2f}   {d[0]['greedy']:.3f}   {d[0]['pm']:.3f}  {d[0]['tok']:.3f}  |"
                    f" {r['pm_toy']:.3f}   {r['pm_block_toy']:.3f}     | {r['match']:.3f}    {r['token']:.3f}    {r['block']:.3f}   |"
                    f" {(1 + r['block']) / (1 + r['pm_toy']):.3f}       {(1 + r['block']) / (1 + r['token']):.3f}"
                )


if __name__ == "__main__":
    main()
