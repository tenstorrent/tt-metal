# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Statistics of the MTP draft acceptance from the files written by ``mtp_acceptance.py`` (CPU, seconds).

hit[u,i]   = draft(slot i) == main top-1 at position i+1           (greedy verify accepts the draft)
A1         = P(hit), teacher-forced (the MTP input token is the TRUE next token x[i+1])
A2         = P(hit | main top-1 at i == x[i+1])  = the case the decode loop is in (the fed token IS the main model's own pick)
CIs        : bootstrap over USERS (positions of one user are correlated), 4000 resamples; pos >= 8 (55 positions per user)
"""

import json
import sys
from pathlib import Path

import torch

OUT = Path("/home/ttuser/ssinghal/qwen4_program/b6/acc")
BATCHES = ["main"] + [f"docs{i}" for i in range(8)]
FIRST = 8


def load(prefix):
    return {b: torch.load(OUT / f"{prefix}_{b}.pt") for b in BATCHES if (OUT / f"{prefix}_{b}.pt").exists()}


def per_user(d, var="stream", key=None):
    """-> dict of [U, 55] float/bool tensors for one batch."""
    tok, mi = d["tokens"], d["main_ids"][..., 0]
    S = tok.shape[1]
    i = torch.arange(FIRST, S - 1)
    draft = d[key or f"mtp_ids_{var}"]
    draft = draft[..., 0] if draft.dim() == 3 else draft
    draft = draft[:, i]
    hit = draft == mi[:, i + 1]
    fed = mi[:, i] == tok[:, i + 1]
    ok = i < S - 2
    tn = torch.where(ok, i + 2, torch.full_like(i, S - 1))
    return dict(
        hit=hit.float(),
        fed=fed.float(),
        mtp_true=(draft == tok[:, tn]).float(),
        main_true=(mi[:, i + 1] == tok[:, tn]).float(),
        valid_true=ok.float().expand_as(hit.float()),
        pos=i.expand_as(hit),
    )


def cat(ds):
    return {k: torch.cat([d[k] for d in ds]) for k in ds[0]}


def ratio(num, den):
    return (num.sum() / den.sum()).item()


def boot(fn, u, n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    vals = torch.empty(n)
    for k in range(n):
        idx = torch.randint(0, u["hit"].shape[0], (u["hit"].shape[0],), generator=g)
        vals[k] = fn({kk: v[idx] for kk, v in u.items()})
    return torch.quantile(vals, torch.tensor([0.025, 0.975])).tolist()


def summarize(u, name):
    a1 = lambda x: ratio(x["hit"], torch.ones_like(x["hit"]))
    a2 = lambda x: ratio(x["hit"] * x["fed"], x["fed"])
    a3 = lambda x: ratio(x["hit"] * (1 - x["fed"]), 1 - x["fed"])
    r = dict(
        name=name,
        users=u["hit"].shape[0],
        positions=int(u["hit"].numel()),
        A1=a1(u),
        A1_ci=boot(a1, u),
        fed_agree=ratio(u["fed"], torch.ones_like(u["fed"])),
        A2=a2(u),
        A2_ci=boot(a2, u),
        A_notfed=a3(u),
        mtp_true=ratio(u["mtp_true"] * u["valid_true"], u["valid_true"]),
        main_true=ratio(u["main_true"] * u["valid_true"], u["valid_true"]),
    )
    for lo, hi in ((8, 16), (16, 32), (32, 63)):
        m = ((u["pos"] >= lo) & (u["pos"] < hi)).float()
        r[f"A1_pos{lo}-{hi - 1}"] = ratio(u["hit"] * m, m)
    return r


def sampling_lower_bound(d, var="stream"):
    """Exact speculative SAMPLING at T=1 (no top-k/top-p): E[accept] = sum_v min(p_main(v), q_mtp(v)); lower bound from the saved top-5 sets."""
    S = d["tokens"].shape[1]
    i = torch.arange(FIRST, S - 1)
    pm, im = d["main_lp"][:, i + 1].exp(), d["main_ids"][:, i + 1]  # [U,55,5]
    pq, iq = d[f"mtp_lp_{var}"][:, i].exp(), d[f"mtp_ids_{var}"][:, i]
    same = im.unsqueeze(-1) == iq.unsqueeze(-2)  # [U,55,5,5]
    return (torch.minimum(pm.unsqueeze(-1), pq.unsqueeze(-2)) * same).sum((-1, -2))  # [U,55]


def main():
    res = {}
    dev, orig, lim = load("acc_dev"), load("acc_orig"), load("acc_dev_lim")
    for var in ("stream", "global"):
        u = cat([per_user(d, var) for d in dev.values()])
        res[f"dev_{var}"] = summarize(u, f"device-format MTP, hidden_norm={var}")
        res[f"dev_{var}_per_batch"] = {
            b: ratio(*(lambda x: (x["hit"], torch.ones_like(x["hit"])))(per_user(d, var))) for b, d in dev.items()
        }
    sl = torch.cat([sampling_lower_bound(d) for d in dev.values()])
    res["sampling_T1_acceptance_lower_bound"] = dict(
        mean=sl.mean().item(), ci=boot(lambda x: x["hit"].mean().item(), dict(hit=sl))
    )
    res["main_vs_true_main_batch"] = ratio(
        *(lambda x: (x["main_true"] * x["valid_true"], x["valid_true"]))(per_user(dev["main"]))
    )
    # paired stream - global
    us, ug = cat([per_user(d, "stream") for d in dev.values()]), cat([per_user(d, "global") for d in dev.values()])
    diff = {k: v for k, v in us.items()}
    diff["hit"] = us["hit"] - ug["hit"]
    f = lambda x: x["hit"].mean().item()
    res["stream_minus_global"] = dict(diff=f(diff), ci=boot(f, diff), users=int(us["hit"].shape[0]))
    if orig:
        uo = cat([per_user(d, "stream") for d in orig.values()])
        res["orig_stream"] = summarize(
            uo, "original bf16 MTP weights, hidden_norm=stream (device main chain + device head)"
        )
        dq = dict(uo)
        dq["hit"] = us["hit"] - uo["hit"]
        res["dev_minus_orig_stream"] = dict(diff=f(dq), ci=boot(f, dq))
    if lim:
        for K in (16384, 32768, 65536):
            if all(f"mtp_top1_lim{K}_stream" in d for d in lim.values()):
                ul = cat([per_user(d, key=f"mtp_top1_lim{K}_stream") for d in lim.values()])
                res[f"vocab_lt_{K}"] = summarize(ul, f"draft argmax restricted to token ids < {K}")
    Path("/home/ttuser/ssinghal/qwen4_program/b6/mtp_acceptance.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict) and "A1" in v:
            print(
                f"{k:16s} users={v['users']} pos={v['positions']} A1={v['A1']:.4f} CI[{v['A1_ci'][0]:.4f},{v['A1_ci'][1]:.4f}] "
                f"fed_agree={v['fed_agree']:.3f} A2={v['A2']:.4f} CI[{v['A2_ci'][0]:.4f},{v['A2_ci'][1]:.4f}] notfed={v['A_notfed']:.4f} "
                f"mtp_vs_true={v['mtp_true']:.3f} main_vs_true={v['main_true']:.3f} pos8-15={v['A1_pos8-15']:.3f} 16-31={v['A1_pos16-31']:.3f} 32-62={v['A1_pos32-62']:.3f}"
            )
        else:
            print(k, v)


if __name__ == "__main__" and "--chain" not in sys.argv:
    main()


def chain_stats(var="stream", n=4000):
    """k = 2: P(2nd draft hit | decode-loop state).  Loop state at slot i = fed_i (x[i+1] is main's own pick) AND hit1_i (draft 1 accepted)
    AND fed_{i+1} (x[i+2] == draft 1, so the teacher-forced token the chained pass was fed IS the draft); 2nd draft hit = draft2(slot i)
    == main top-1 at i+2.  Pass 2 keeps the KV of slots <= i from pass 1 (main R) and chains only the new slot (exact for the loop).
    """
    files = [f for f in sorted(OUT.glob("acc_dev_chain_*.pt"))]
    rows = []
    for f in files:
        d = torch.load(f)
        tok, mi = d["tokens"], d["main_ids"][..., 0]
        S = tok.shape[1]
        i = torch.arange(FIRST, S - 3)
        d1 = d[f"mtp_ids_{var}"][..., 0][:, i]
        d2 = d[f"mtp2_ids_{var}"][..., 0][:, i]
        fed0, fed1 = mi[:, i] == tok[:, i + 1], mi[:, i + 1] == tok[:, i + 2]
        hit1, hit2 = d1 == mi[:, i + 1], d2 == mi[:, i + 2]
        rows.append(torch.stack([fed0, fed1, hit1, hit2], -1).float())
    x = torch.cat(rows)  # [U, P, 4]
    fed0, fed1, hit1, hit2 = x.unbind(-1)
    c = fed0 * hit1 * fed1

    def stat(w, h):
        return (w * h).sum() / w.sum()

    out = {
        "users": x.shape[0],
        "a1_loop": stat(fed0, hit1).item(),
        "a2_given_a1_loop": stat(c, hit2).item(),
        "n_cond": int(c.sum()),
    }
    out["a2_given_hit1_only"] = stat(hit1 * fed1, hit2).item()
    g = torch.Generator().manual_seed(0)
    bs = []
    for _ in range(n):
        idx = torch.randint(0, x.shape[0], (x.shape[0],), generator=g)
        f0, f1, h1, h2 = fed0[idx], fed1[idx], hit1[idx], hit2[idx]
        bs.append(torch.stack([stat(f0, h1), stat(f0 * h1 * f1, h2)]))
    bs = torch.stack(bs)
    out["a1_loop_ci"] = [bs[:, 0].quantile(0.025).item(), bs[:, 0].quantile(0.975).item()]
    out["a2_ci"] = [bs[:, 1].quantile(0.025).item(), bs[:, 1].quantile(0.975).item()]
    out["tokens_per_round_k2"] = 1 + out["a1_loop"] + out["a1_loop"] * out["a2_given_a1_loop"]
    return out


if __name__ == "__main__" and "--chain" in sys.argv:
    r = chain_stats()
    (OUT.parent / "mtp_chain.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
    sys.exit(0)
