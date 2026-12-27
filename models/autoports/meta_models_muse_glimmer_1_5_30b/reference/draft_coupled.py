# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Tokens per cycle when the drafter picks with the target's own random number (fp32 drafter and target features, CPU).

The device draws token t as the first of its candidates, sorted by weight, whose cumulated weight exceeds u(seed, t). u is known before the
target runs, so the walk can use it on the drafter's distribution: the best candidate if u is small, the second if it is larger, ...
A draft still counts only if it is the token the target draws, so texts do not change.

Result, 2026-12-27: no gain (reference/DRAFTER.md, Acceptance); not in the device program.

draft_coupled.py save [--ks 15 7 3 1]     candidates and selector scores at the starts draft_accept.py used -> work/ref/draft/couple/
draft_coupled.py report [--skip 300]      tokens per cycle: greedy walk, and the coupled one at several drafter temperatures

The texts are fixed, so u is drawn per position from the interval that gives the text's token (the same for all starts), --reps times.
"""

import argparse
import json

import draft_accept as A
import drafter as D
import model as ref
import torch
from safetensors.torch import load_file, save_file

OUT = A.WORK / "couple"


@torch.no_grad()
def save(a):
    T = json.loads((A.WORK / a.file).read_text())
    dr = D.Drafter(ref.Weights(), None)
    OUT.mkdir(exist_ok=True)
    for t in T:
        src, dst = A.WORK / a.tag / f"{t['name']}.safetensors", OUT / f"{t['name']}.safetensors"
        if dst.exists() or not src.exists():
            continue
        d = load_file(str(src))
        f = load_file(str(A.WORK / a.feats / f"{t['name']}.safetensors"))
        ids, ctx, res = f["ids"].long(), dr.context(f["feats"].float()), dict(starts=d["starts"], stretch=d["stretch"])
        for K in a.ks:
            c, x = [], []
            for s in d["starts"].split(32):
                cand, _, sc = dr.select(dr.block(ids[s], s, K + 1, ctx), ids[s], scaled=False)
                c.append(cand.int())
                x.append(sc.half())
            res[f"cand_{K}"], res[f"score_{K}"] = torch.cat(c), torch.cat(x)
            walk = D.walk(res[f"cand_{K}"].long(), res[f"score_{K}"].float())
            print(t["name"], K, "walks as saved before:", (walk == d[f"walk_raw_{K}"]).float().mean().item() if f"walk_raw_{K}" in d else "-", flush=True)
        save_file(res, str(dst))


def intervals(f):
    """[lo, hi) of u that gives each token of the text, of the target's sorted nucleus; a token outside it: a random u"""
    lp, ti, ids = f["top_lp"], f["top_id"].long(), f["ids"].long()
    q = lp.exp()
    q = q / q.sum(-1, keepdim=True)
    q = q * (q.cumsum(-1) - q < 0.95)
    q = q / q.sum(-1, keepdim=True)
    hi = q.cumsum(-1)
    hit = (ti[:-1] == ids[1:, None]) & (q[:-1] > 0)
    j = hit.int().argmax(-1, keepdim=True)
    h, w = hi[:-1].gather(-1, j)[:, 0], q[:-1].gather(-1, j)[:, 0]
    lost = ~hit.any(-1)
    lo, w = torch.where(lost, 0.0, h - w), torch.where(lost, 1.0, w)
    return torch.cat((torch.zeros(1), lo)), torch.cat((torch.ones(1), w))


def coupled(cand, score, u, temp, top_p):
    """The walk with the numbers u [S, K]: at temperature temp, inside the drafter's own nucleus."""
    S, K, _ = cand.shape
    prev, out = torch.zeros(S, dtype=torch.long), torch.empty(S, K, dtype=torch.long)
    r = torch.arange(S)
    for i in range(K):
        w, o = (score[r, i, prev] / temp).softmax(-1).sort(-1, descending=True)
        w = w * (w.cumsum(-1) - w < top_p)
        c = w.cumsum(-1) / w.sum(-1, keepdim=True)
        j = (u[:, i : i + 1] >= c).sum(-1).clamp(max=15)
        prev = o[r, j]
        out[:, i] = cand[r, i, prev]
    return out


@torch.no_grad()
def report(a):
    g = torch.Generator().manual_seed(0)
    texts = [t for t in json.loads((A.WORK / a.file).read_text()) if (OUT / f"{t['name']}.safetensors").exists()]
    rules = [("greedy", None, None)] + [(f"T {t} p {p}", t, p) for p in a.ps for t in a.temps]
    for src in a.src:
        got = {}  # (K, rule) -> unit -> [tokens, cycles]
        for t in texts:
            if t["src"] != src:
                continue
            d = load_file(str(OUT / f"{t['name']}.safetensors"))
            f = load_file(str(A.WORK / a.feats / f"{t['name']}.safetensors"))
            ids, (lo, w) = f["ids"].long(), intervals(f)
            first = t["model"].index(True) + a.skip
            m = d["starts"] >= first
            if not m.any():
                continue
            st = d["starts"][m]
            for K in a.ks:
                at = st[:, None] + torch.arange(1, K + 1)
                c, x = d[f"cand_{K}"][m].long(), d[f"score_{K}"][m].float()
                for name, temp, p in rules:
                    e = got.setdefault((K, name), {}).setdefault(t.get("unit") or t["name"], [0.0, 0.0])
                    for _ in range(a.reps if temp else 1):
                        u = (lo + w * torch.rand(len(ids), generator=g)).clamp(max=1 - 1e-6)
                        y = coupled(c, x, u[at], temp, p) if temp else D.walk(c, x)
                        tok, n = A.renewal((y == ids[at]).float(), d["stretch"][m], a.burn)
                        e[0] += tok
                        e[1] += n
        print(f"\n{src}: {len(next(iter(got.values()), {}))} prompts, tokens per cycle [95 % of the ratio to greedy over the prompts]")
        for K in a.ks:
            base = torch.tensor(list(got[K, "greedy"].values()), dtype=torch.float64)
            for name, *_ in rules:
                v = torch.tensor(list(got[K, name].values()), dtype=torch.float64)
                v = v / v[:, 1:] * base[:, 1:]  # the same weight of a prompt under every rule
                i = torch.randint(0, len(v), (2000, len(v)), generator=g)
                r = (v[i, 0].sum(1) / base[i, 0].sum(1)).quantile(torch.tensor([0.025, 0.975], dtype=torch.float64))
                print(f"K {K:2d} {name:16s} {v[:, 0].sum() / v[:, 1].sum():.3f}  x{v[:, 0].sum() / base[:, 0].sum():.3f} [{r[0]:.3f}, {r[1]:.3f}]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["save", "report"])
    p.add_argument("--file", default="texts.json")
    p.add_argument("--feats", default="fp32")
    p.add_argument("--tag", default="d_fp32")
    p.add_argument("--ks", type=int, nargs="+", default=[15, 7, 3, 1])
    p.add_argument("--src", nargs="+", default=["gpqa", "agent"])
    p.add_argument("--temps", type=float, nargs="+", default=[0.4, 0.6, 0.8, 1.0, 1.2])
    p.add_argument("--ps", type=float, nargs="+", default=[0.95])
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--burn", type=int, default=16)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    globals()[a.cmd](a)
