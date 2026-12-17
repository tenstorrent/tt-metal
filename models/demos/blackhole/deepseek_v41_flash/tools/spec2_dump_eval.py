# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Offline acceptance of the speculative verification rules from a DSV41_SPEC2_DUMP directory (tt/spec2_dump.py).

For every sampled, unforced verify row whose drafts X[1:] equal the previous draft pass of the same runner row:
  p_j      the served law at verify row j (top-32 bf16 candidates, the row's temperature / top_k / top_p; tt/spec2_verify.shared_sampler_law),
  q_{j+1}  the drafter law at draft position j+1 with the same processing over the drafter's top-32 (the law a sampled drafter would draw from).
Per position: pm = p_j(X_{j+1}) (served rule, argmax drafts; its mean must match the realized acceptance, a check of the dump), tok = sum min(p_j, q_{j+1})
(token rule, sampled drafts), match_s = sum p_j q_{j+1} (served rule fed sampled drafts). Per k: E[accepted] of the served rule (exact) and of the token /
block rules with sampled drafts, the latter with the laws frozen to the observed argmax path (the laws along a sampled path are not observed) [E].

Usage: python tools/spec2_dump_eval.py <dump_dir> [--mc 256] [--max-rows N] [--q-temp-scales 1.0,0.8,1.2]
"""

import argparse
import glob
import os

import torch

from models.demos.blackhole.deepseek_v41_flash.tt import spec2_verify as sv


def load(path):
    """-> {pid: records in round order} (sequence numbers are per process)."""
    by_pid = {}
    for f in sorted(glob.glob(os.path.join(path, "spec2_*.pt"))):
        pid = os.path.basename(f).split("_")[1]
        o = torch.load(f, weights_only=False)
        by_pid.setdefault(pid, []).extend([("v", r) for r in o["ver"]] + [("d", r) for r in o["dra"]])
    for recs in by_pid.values():
        recs.sort(key=lambda x: int(x[1]["seq"]))
    return by_pid


def union_laws(pv, pi, qv, qi, temp, top_k, top_p, q_temp_scale=1.0):
    """Candidate laws over the union of the two id sets -> (p [U], q [U], ids [U]). The drafter law is a free choice of a sampled drafter:
    ``q_temp_scale`` scales its temperature (a drafter that is over- or under-confident against the target)."""
    p = sv.shared_sampler_law(torch.as_tensor(pv), temp, top_p, top_k)
    q = sv.shared_sampler_law(torch.as_tensor(qv), temp * q_temp_scale, top_p, top_k)
    ids = torch.unique(torch.cat([torch.as_tensor(pi), torch.as_tensor(qi)]))
    pos = {int(t): n for n, t in enumerate(ids)}
    P = torch.zeros(len(ids), dtype=torch.float64)
    Q = torch.zeros(len(ids), dtype=torch.float64)
    for t, w in zip(pi, p):
        P[pos[int(t)]] += float(w)
    for t, w in zip(qi, q):
        Q[pos[int(t)]] += float(w)
    return P, Q, ids


def evaluate(path, mc=256, max_rows=None, seed=0, q_temp_scale=1.0):
    recs = [x for v in load(path).values() for x in [("reset", None)] + v]
    last = {}  # runner row -> (drafts [5], dv [5,32], di [5,32])
    g = torch.Generator().manual_seed(seed)
    pos_stats = {}  # j -> dict of sums
    per_k = {}  # k -> dict(rows, pm, token, block, match)
    rows_used = rows_seen = 0
    for kind, r in recs:
        if kind == "reset":
            last = {}
            continue
        if kind == "d":
            for b in range(r["d"].shape[0]):
                last[b] = (r["d"][b], r["dv"][b], r["di"][b])
            continue
        X, n = r["X"], r["X"].shape[1]
        k = n - 1
        for b in range(X.shape[0]):
            if r["temp"][b] <= 0 or r["force"][b] >= 0 or k == 0:
                continue
            rows_seen += 1
            if b not in last or not (last[b][0][:k] == X[b, 1:]).all():
                continue
            if max_rows and rows_used >= max_rows:
                break
            rows_used += 1
            d, dv, di = last[b]
            Ps, Qs, Xs = [], [], []
            for j in range(k):
                P, Q, ids = union_laws(
                    r["tv"][b, j],
                    r["ti"][b, j],
                    dv[j],
                    di[j],
                    float(r["temp"][b]),
                    int(r["top_k"][b]),
                    float(r["top_p"][b]),
                    q_temp_scale,
                )
                x = int(X[b, j + 1])
                hit = (ids == x).nonzero()
                pm = float(P[hit[0, 0]]) if hit.numel() else 0.0
                s = pos_stats.setdefault(
                    j + 1, dict(n=0, pm=0.0, tok=0.0, match=0.0, greedy=0.0, reached=0, pm_r=0.0, tok_r=0.0, acc_r=0.0)
                )
                s["n"] += 1
                s["pm"] += pm
                s["tok"] += float(torch.minimum(P, Q).sum())
                s["match"] += float((P * Q).sum())
                s["greedy"] += float(P.argmax() == Q.argmax())
                if int(r["m"][b]) >= j:
                    s["reached"] += 1
                    s["pm_r"] += pm
                    s["tok_r"] += float(torch.minimum(P, Q).sum())
                    s["acc_r"] += float(int(r["m"][b]) >= j + 1)
                Ps.append(P)
                Qs.append(Q)
                Xs.append(int(hit[0, 0]) if hit.numel() else -1)
            # E[accepted]: served rule exact; sampled-draft rules with the laws frozen to the observed path (pad the supports to one width)
            W = max(len(p) for p in Ps)
            pad = lambda t: torch.nn.functional.pad(t, (0, W - len(t)))
            P = torch.stack([pad(p) for p in Ps] + [pad(Ps[-1])]).unsqueeze(0)
            Q = torch.stack([pad(q) for q in Qs]).unsqueeze(0)
            pmv = torch.tensor([[float(P[0, j, Xs[j]]) if Xs[j] >= 0 else 0.0 for j in range(k)]], dtype=torch.float64)
            e_pm = float((sv._tau_from_accept(pmv) * torch.arange(k + 1)).sum())
            Pm, Qm = P.expand(mc, -1, -1), Q.expand(mc, -1, -1)
            Xd = sv.sample_cat(Qm, torch.rand(mc, k, generator=g, dtype=torch.float64))
            ar = torch.arange(k + 1, dtype=torch.float64)
            st = per_k.setdefault(k, dict(rows=0, pm=0.0, token=0.0, block=0.0, match=0.0))
            st["rows"] += 1
            st["pm"] += e_pm
            st["token"] += float((sv.tau_law_token(Pm, Qm, Xd) * ar).sum(-1).mean())
            st["block"] += float((sv.tau_law_block(Pm, Qm, Xd) * ar).sum(-1).mean())
            st["match"] += float((sv.tau_law_match(Pm, Xd) * ar).sum(-1).mean())
    return dict(rows_seen=rows_seen, rows_used=rows_used, pos=pos_stats, per_k=per_k)


def report(res):
    lines = [f"sampled unforced verify rows: {res['rows_seen']}, paired with their draft pass: {res['rows_used']}"]
    lines.append(
        "pos  n       pm(served)  tok(sampled)  match_s  greedy_agree | reached: n  pm(served)  realized  tok(sampled)"
    )
    for j in sorted(res["pos"]):
        s = res["pos"][j]
        n, nr = s["n"], max(s["reached"], 1)
        lines.append(
            f"{j:<4} {n:<7} {s['pm']/n:.4f}      {s['tok']/n:.4f}        {s['match']/n:.4f}   {s['greedy']/n:.4f}       |"
            f" {s['reached']} {s['pm_r']/nr:.4f} {s['acc_r']/nr:.4f} {s['tok_r']/nr:.4f}"
        )
    lines.append(
        "k  rows    E[acc] served(pm)  token(sampled)  block(sampled)  match(sampled)  block/served tokens-per-round"
    )
    for k in sorted(res["per_k"]):
        s = res["per_k"][k]
        n = s["rows"]
        lines.append(
            f"{k}  {n:<7} {s['pm']/n:.4f}             {s['token']/n:.4f}          {s['block']/n:.4f}          {s['match']/n:.4f}          {(1 + s['block']/n)/(1 + s['pm']/n):.4f}"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--mc", type=int, default=256)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--q-temp-scales", default="1.0", help="comma list: drafter-law temperature factors to compare")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    for f in [float(x) for x in a.q_temp_scales.split(",")]:
        print(f"== drafter law temperature x{f}")
        print(report(evaluate(a.path, a.mc, a.max_rows, q_temp_scale=f)))


if __name__ == "__main__":
    main()
