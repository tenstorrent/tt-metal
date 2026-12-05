# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Deep speculation statistics (b6-mtp-plan, CPU, seconds): chain depth 1..7, tree coverage, pruned / bf4 draft heads, one-pass placeholder
drafts, host n-gram lookup.  Inputs: ``acc_dev_deep_<batch>.pt`` (mtp_acceptance.py --chain 7 --prune .. --bf4head), ``acc_dev_par_<batch>.pt``.

Slot i = (R_i, e_{i+1}); chain pass l at origin i predicts x[i+l+1], verified against the main top-1 at position i+l (``mi[i+l]``).
rank_l = rank of ``mi[i+l]`` in the top-5 of pass l (6 = outside).  TF-relaxed (the headline, n ~ 13k positions): pass l is fed the TRUE tokens, the
target is the main top-1 on the same true prefix.  Loop-faithful (n shrinks with depth): also require fed_j = (x[i+j+1] == mi[i+j]) for j < l, i.e.
every token the chain was fed IS the main model's own pick = the decode loop state.  CIs: bootstrap over users, 2000 resamples.
"""

import json
from pathlib import Path

import torch

OUT = Path("/home/ttuser/ssinghal/qwen4_program/b6")
ACC = OUT / "acc"
D, FIRST = 7, 8
NBOOT = 2000
TREES = {  # name -> (widths per level, chain length c after level 1 from the rank-1 branch only) ; None = full tree of the widths
    "chain1": [1],
    "chain2": [1, 1],
    "chain3": [1] * 3,
    "chain4": [1] * 4,
    "chain5": [1] * 5,
    "chain6": [1] * 6,
    "chain7": [1] * 7,
    "[2]": [2],
    "[3]": [3],
    "[4]": [4],
    "[2,2]": [2, 2],
    "[3,2]": [3, 2],
    "[2,2,2]": [2, 2, 2],
    "[4,2,1,1]": [4, 2, 1, 1],
}
SPINE = {
    "[2]+c2": (2, 2),
    "[2]+c4": (2, 4),
    "[3]+c2": (3, 2),
    "[3]+c4": (3, 4),
    "[4]+c3": (4, 3),
}  # m candidates, then chain from rank 1


def nodes(w):
    n, p = 0, 1
    for m in w:
        p *= m
        n += p
    return n


def load(prefix, batches):
    return [
        torch.load(ACC / f"acc_dev_{prefix}_{b}.pt") for b in batches if (ACC / f"acc_dev_{prefix}_{b}.pt").exists()
    ]


def ranks_fed(ds, key=lambda d, l: d["mtp_ids_stream"] if l == 1 else d[f"mtp{l}_ids_stream"]):
    R, F = [], []
    for d in ds:
        mi, tok = d["main_ids"][..., 0], d["tokens"]
        S = mi.shape[1]
        i = torch.arange(FIRST, S - D)
        rk = []
        for l in range(1, D + 1):
            top = key(d, l)[:, i, :]
            eq = top == mi[:, i + l].unsqueeze(-1)
            rk.append(
                torch.where(eq.any(-1), eq.float().argmax(-1) + 1, torch.full_like(eq[..., 0], 6, dtype=torch.long))
            )
        R.append(torch.stack(rk, -1))
        F.append(torch.stack([tok[:, i + j + 1] == mi[:, i + j] for j in range(D)], -1))
    return torch.cat(R), torch.cat(F)  # [U,P,D] long, [U,P,D] bool


def boot(fn, U, n=None, seed=0):
    n = n or NBOOT
    g = torch.Generator().manual_seed(seed)
    v = torch.stack([fn(torch.randint(0, U, (U,), generator=g)) for _ in range(n)])
    return [v.quantile(0.025).item(), v.quantile(0.975).item()]


def ratio_ci(num, den):
    """per-user sums [U] -> point + CI of sum(num)/sum(den)."""
    f = lambda idx: num[idx].sum() / den[idx].sum().clamp(min=1)
    return dict(v=f(torch.arange(num.shape[0])).item(), ci=boot(f, num.shape[0]), n=int(den.sum()))


def chain_stats(rk, fed, m=None):
    """m [U,P] 0/1 weight of the origin positions (None = all): e.g. the answer region of GSM8K."""
    hit = (rk == 1).float()
    m = torch.ones_like(hit[..., 0]) if m is None else m.float()
    out = {}
    for d in range(1, D + 1):
        joint = hit[..., :d].prod(-1)
        prev = hit[..., : d - 1].prod(-1) if d > 1 else torch.ones_like(joint)
        cond = fed[..., :d].float().prod(-1) * m  # decode-loop state: all d fed tokens are the main model's own picks
        out[d] = dict(
            a_tf=ratio_ci((joint * m).sum(1), (prev * m).sum(1)),
            joint_tf=ratio_ci((joint * m).sum(1), m.sum(1)),
            a_loop=ratio_ci((cond * joint).sum(1), (cond * prev).sum(1)),
            joint_loop=ratio_ci((cond * joint).sum(1), cond.sum(1)),
        )
    return out


def e_pair(ps, conds, U, m=None):
    """E[tokens] = 1 + sum_d P(path of depth d in tree [| decode-loop condition d]); returns TF value + CI and loop value + CI (bootstrap over users)."""
    m = torch.ones_like(ps[0]) if m is None else m.float()
    num = [(p * m).sum(1) for p in ps]
    num_l = [(c * p).sum(1) for p, c in zip(ps, conds)]  # conds already carry the position weight m
    den_l = [c.sum(1) for c in conds]
    den = m.sum(1)
    tf = lambda idx: 1 + sum(n[idx].sum() / den[idx].sum().clamp(min=1) for n in num)
    lp = lambda idx: 1 + sum(n[idx].sum() / d[idx].sum().clamp(min=1) for n, d in zip(num_l, den_l))
    al = torch.arange(U)
    return dict(
        E=tf(al).item(), ci=boot(tf, U), E_loop=lp(al).item(), ci_loop=boot(lp, U), n_loop_last=int(den_l[-1].sum())
    )


def tree_stats(rk, fed, m=None):
    out = {}
    U = rk.shape[0]
    m = torch.ones_like(rk[..., 0], dtype=torch.float) if m is None else m.float()
    cond = lambda d: fed[..., :d].float().prod(-1) * m
    for name, w in TREES.items():
        ps = [
            (torch.stack([(rk[..., l] <= w[l]).float() for l in range(d)], -1).prod(-1)) for d in range(1, len(w) + 1)
        ]
        out[name] = dict(N=nodes(w), depth=len(w), **e_pair(ps, [cond(d) for d in range(1, len(w) + 1)], U, m))
    for name, (m_, c) in SPINE.items():
        ps = [(rk[..., 0] <= m_).float()] + [(rk[..., : d + 1] == 1).float().prod(-1) for d in range(1, c + 1)]
        out[name] = dict(N=m_ + c, depth=c + 1, **e_pair(ps, [cond(d) for d in range(1, c + 2)], U, m))
    # per-level top-m coverage given the top-1 chain was right so far (m = 1..4), and given the path was covered by width-2 / 3 trees
    cov = {}
    for l in range(D):
        base = ((rk[..., :l] == 1).float().prod(-1) if l else torch.ones_like(m)) * m
        cov[l + 1] = {k: ratio_ci(((rk[..., l] <= k).float() * base).sum(1), base.sum(1))["v"] for k in (1, 2, 3, 4, 5)}
    out["coverage_given_top1_chain"] = cov
    covl = (
        {}
    )  # decode-loop state: also every fed token so far is the main model's own pick; the path so far was covered by a width-4 tree
    for l in range(D):
        base = (rk[..., :l] <= 4).float().prod(-1) * (fed[..., : l + 1].float().prod(-1)) if l else fed[..., 0].float()
        base = base * m
        covl[l + 1] = {k: ratio_ci(((rk[..., l] <= k).float() * base).sum(1), base.sum(1)) for k in (1, 2, 3, 4)}
    out["coverage_loop_given_path_in_top4"] = covl
    return out


def pruned_stats(ds):
    out = {}
    for K in (8192, 16384, 32768):
        for d in (1, 2, 3):
            num = torch.zeros(0)
            hs = []
            for dd in ds:
                mi = dd["main_ids"][..., 0]
                i = torch.arange(FIRST, mi.shape[1] - D)
                hs.append(((dd[f"pr{K}_p{d}_stream"][:, i]) == mi[:, i + d]).float())
            h = torch.cat(hs)
            out[f"K{K}_a{d}_tf"] = ratio_ci(h.sum(1), torch.ones_like(h).sum(1))
    # joint chain depth 1..3 with the pruned head vs the full head (held-out users)
    full = []
    for dd in ds:
        mi = dd["main_ids"][..., 0]
        i = torch.arange(FIRST, mi.shape[1] - D)
        full.append(
            torch.stack(
                [
                    (dd["mtp_ids_stream"] if l == 1 else dd[f"mtp{l}_ids_stream"])[:, i, 0] == mi[:, i + l]
                    for l in (1, 2, 3)
                ],
                -1,
            )
        )
    full = torch.cat(full).float()
    out["full_joint"] = {d: full[..., :d].prod(-1).mean().item() for d in (1, 2, 3)}
    for K in (8192, 16384, 32768):
        pr = torch.cat(
            [
                torch.stack(
                    [
                        dd[f"pr{K}_p{l}_stream"][:, torch.arange(FIRST, dd["main_ids"].shape[1] - D)]
                        == dd["main_ids"][..., 0][:, torch.arange(FIRST, dd["main_ids"].shape[1] - D) + l]
                        for l in (1, 2, 3)
                    ],
                    -1,
                )
                for dd in ds
            ]
        ).float()
        out[f"K{K}_joint"] = {d: pr[..., :d].prod(-1).mean().item() for d in (1, 2, 3)}
    if "mtp_ids_bf4_stream" in ds[0]:
        h = torch.cat(
            [
                (
                    dd["mtp_ids_bf4_stream"][:, torch.arange(FIRST, dd["main_ids"].shape[1] - D), 0]
                    == dd["main_ids"][..., 0][:, torch.arange(FIRST, dd["main_ids"].shape[1] - D) + 1]
                ).float()
                for dd in ds
            ]
        )
        out["bf4_head_a1_tf"] = ratio_ci(h.sum(1), torch.ones_like(h).sum(1))
    return out


def parallel_stats(ds):
    out = {}
    for pad in ("rep", "zero"):
        for j in (2, 3, 4):
            if f"par_{pad}{j}_ids_stream" not in ds[0]:
                continue
            h, h1 = [], []
            for dd in ds:
                mi = dd["main_ids"][..., 0]
                i = torch.arange(FIRST, mi.shape[1] - D)
                h.append((dd[f"par_{pad}{j}_ids_stream"][:, i, 0] == mi[:, i + j]).float())
                h1.append((dd["mtp_ids_stream"][:, i, 0] == mi[:, i + 1]).float())
            h, h1 = torch.cat(h), torch.cat(h1)
            out[f"{pad}_row{j}"] = dict(
                a_unconditional=ratio_ci(h.sum(1), torch.ones_like(h).sum(1)),
                a_given_hit1=ratio_ci((h * h1).sum(1), h1.sum(1)),
            )
    return out


def lookup_stats(ds, target="main"):
    """Host n-gram / prompt lookup: context x[0..i+1]; n-gram = last n tokens; most recent earlier occurrence; draft = the L tokens after it.
    accepted = longest prefix equal to the target (main top-1 mi[i+t], or the TRUE next tokens for 'true')."""
    res = {}
    for n in (2, 3):
        for L in (2, 3, 4, 5):
            found = acc = tot = 0
            for dd in ds:
                tok, mi = dd["tokens"].tolist(), dd["main_ids"][..., 0].tolist()
                for u in range(len(tok)):
                    x, S = tok[u], len(tok[u])
                    for i in range(FIRST, S - L - 1):
                        tot += 1
                        ctx = x[: i + 2]
                        key = ctx[-n:]
                        dr = None
                        for j in range(
                            len(ctx) - 2, n - 2, -1
                        ):  # end index of the most recent EARLIER occurrence of the n-gram
                            if ctx[j - n + 1 : j + 1] == key:
                                dr = ctx[j + 1 : j + 1 + L]
                                break
                        if dr is None:
                            continue
                        found += 1
                        a = 0
                        for t, tk in enumerate(dr, 1):
                            tgt = mi[u][i + t] if target == "main" else x[i + 1 + t]
                            if tk != tgt:
                                break
                            a += 1
                        acc += a
            res[f"n{n}_L{L}"] = dict(
                positions=tot,
                match_rate=found / tot,
                accepted_per_round=acc / tot,
                accepted_given_match=acc / max(found, 1),
            )
    return res


def lookup_long(ids):
    """n-gram lookup on ONE long token stream (code / prose from the repo), target = the TRUE next tokens (no main model on CPU: upper bound)."""
    res = {}
    idx = {}
    for n in (2, 3):
        pos = {}  # n-gram -> most recent end index so far
        stats = {L: [0, 0, 0] for L in (2, 3, 4, 5)}
        for e in range(n - 1, len(ids) - 7):  # e = index of the fed token x[i+1]; context ids[:e+1]
            key = tuple(ids[e - n + 1 : e + 1])
            j = pos.get(key)
            for L in stats:
                stats[L][0] += 1
                if j is not None:
                    dr, a = ids[j + 1 : j + 1 + L], 0
                    for t, tk in enumerate(dr):
                        if tk != ids[e + 1 + t]:
                            break
                        a += 1
                    stats[L][1] += 1
                    stats[L][2] += a
            pos[key] = e
        for L, (tot, f, a) in stats.items():
            res[f"n{n}_L{L}"] = dict(
                positions=tot, match_rate=f / tot, accepted_per_round=a / tot, accepted_given_match=a / max(f, 1)
            )
    return res


def main():
    ds = load("deep", ["main"] + [f"docs{i}" for i in range(8)])
    rk, fed = ranks_fed(ds)
    res = dict(users=rk.shape[0], positions=rk.shape[1], chain=chain_stats(rk, fed), trees=tree_stats(rk, fed))
    held = load("deep", [f"docs{i}" for i in range(4, 8)])
    res["pruned_heldout"] = pruned_stats(held)
    par = load("par", [f"docs{i}" for i in range(4, 8)])
    if par:
        res["parallel_placeholder"] = parallel_stats(par)
    allds = load("deep", ["main"] + [f"docs{i}" for i in range(8)])
    res["lookup_vs_main"] = lookup_stats(allds, "main")
    res["lookup_vs_true"] = lookup_stats(allds, "true")
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(
        str(
            next(
                Path.home().glob(
                    ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json"
                )
            )
        )
    )
    root = Path("/home/ttuser/ssinghal/main/tt-metal")
    samples = {
        "python": ["ttnn/ttnn/operations/core.py", "ttnn/ttnn/operations/binary.py", "ttnn/ttnn/operations/unary.py"],
        "cpp_kernel": ["ttnn/cpp/ttnn/operations/experimental/ccl/moe_compute/device/moe_expert_rows_select.cpp"],
        "markdown": ["README.md", "CONTRIBUTING.md"],
    }
    res["lookup_text"] = {}
    for name, files in samples.items():
        text = "\n".join((root / f).read_text(errors="ignore") for f in files if (root / f).exists())
        ids = tk.encode(text).ids
        if len(ids) > 200:
            res["lookup_text"][name] = dict(tokens=len(ids), **{k: v for k, v in lookup_long(ids).items()})
    (OUT / "mtp_deep.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("users", "positions")}))
    for d, v in res["chain"].items():
        print(
            f"chain d={d}: a_tf {v['a_tf']['v']:.3f} {v['a_tf']['ci'][0]:.3f}-{v['a_tf']['ci'][1]:.3f} joint_tf {v['joint_tf']['v']:.3f} | a_loop {v['a_loop']['v']:.3f} {v['a_loop']['ci'][0]:.3f}-{v['a_loop']['ci'][1]:.3f} n={v['a_loop']['n']} joint_loop {v['joint_loop']['v']:.3f}"
        )
    for k, v in res["trees"].items():
        if "N" in v:
            print(
                f"{k:12s} N={v['N']:2d} depth={v['depth']} E_tf={v['E']:.3f} {v['ci'][0]:.3f}-{v['ci'][1]:.3f}  E_loop={v['E_loop']:.3f} {v['ci_loop'][0]:.3f}-{v['ci_loop'][1]:.3f} n={v['n_loop_last']}"
            )
    print("coverage", json.dumps(res["trees"]["coverage_given_top1_chain"]))
    print("pruned", json.dumps(res["pruned_heldout"], default=float)[:1500])
    print("parallel", json.dumps(res.get("parallel_placeholder"), default=float)[:1500])
    print(
        "lookup main",
        {k: (round(v["match_rate"], 3), round(v["accepted_per_round"], 3)) for k, v in res["lookup_vs_main"].items()},
    )
    for nm, v in res["lookup_text"].items():
        print(
            "lookup text",
            nm,
            v["tokens"],
            {k: (round(x["match_rate"], 3), round(x["accepted_per_round"], 3)) for k, x in v.items() if k != "tokens"},
        )
    print(
        "lookup true",
        {k: (round(v["match_rate"], 3), round(v["accepted_per_round"], 3)) for k, v in res["lookup_vs_true"].items()},
    )


if __name__ == "__main__":
    main()
