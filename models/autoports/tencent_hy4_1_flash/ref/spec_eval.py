# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Acceptance of the drafter on the texts spec_gen.py wrote, and the one-user speed it would give.

  python spec_eval.py draft [--step 1]   drafts 7 tokens at every step-th position of every text -> <work>/spec/drafts.pt
  python spec_eval.py report             acceptance, experts per window, tokens/s by draft length
"""
import argparse
import glob
import os

import numpy as np
import torch

from dfly import N, DFly, Hist
from hy_ref import HyRef
from spec_gen import OUT, TEMP, gumbel

LAYERS = 42
DSA = (0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41)


def draft(step):
    d, done = DFly(HyRef()), f"{OUT}/drafts.pt"
    out = torch.load(done, weights_only=False) if os.path.exists(done) else {}
    for f in sorted(glob.glob(f"{OUT}/*_*.pt")):
        s = torch.load(f)
        toks, name = torch.tensor(s["toks"]), s["name"]
        if (name, "plain") in out and out[name, "plain"]["T"] == len(toks) and out[name, "plain"]["step"] == step:
            continue
        anchors = torch.arange(s["n0"], len(toks) - N, step)
        hist = Hist(list(s["lat"]), list(s["krot"]), s["hidden"])
        true = toks[anchors[:, None] + torch.arange(1, N + 1)]
        noisy = lambda lg, pos: torch.stack([(r / TEMP + gumbel(s["seed"], int(p))).argmax() for r, p in zip(lg, pos)])
        hows = {"plain": None, "noise": noisy} if s["temp"] else {"plain": None}
        gots = {how: [] for how in hows}
        for a in anchors.split(32):
            h = d.hidden(hist, toks, a)
            base = torch.nn.functional.linear(h, d.head)
            for how, pick in hows.items():
                gots[how].append(d.chain(h, toks, a, pick, base=base))
        for how, got in gots.items():
            ok = torch.cat([g[0] for g in got]) == true
            out[name, how] = dict(ok=ok.numpy(), conf=torch.cat([g[1] for g in got]).numpy(), anchors=anchors.numpy(), n0=s["n0"], T=len(toks), taken=s["taken"], step=step)
            print(f"{name} {how}: {len(anchors)} positions, mean accepted {ok.long().cumprod(1).sum(1).float().mean():.2f}, in the run {np.mean(s['taken']):.2f}", flush=True)
            torch.save(out, f"{OUT}/drafts.pt")


# ---- time model, us ----------------------------------------------------------------------------------------------------
STEP, EXPERT = 130 * LAYERS + 400, 1.96  # one-user step today; one distinct expert
DRAFT = dict(fixed=5 * (88 + 12) + 10 + 193 + 15, slot=35)  # 5 dense layers + fusion + lm_head for all rows + argmax; logit correction per slot


def union(ids, n):
    W = np.sort(np.stack([ids[i : len(ids) + i - n + 1] for i in range(n)], 1).reshape(len(ids) - n + 1, -1), 1)
    return (np.diff(W, axis=1) != 0).sum(1) + 1


def experts():
    """[layers, n = 1..8]: distinct experts of n consecutive generated tokens, mean over the texts."""
    tot = []
    for f in sorted(glob.glob(f"{OUT}/*_*.pt")):
        s = torch.load(f)
        r = s["routes"][s["n0"] :].numpy()
        tot.append([[union(r[:, l], n).mean() for n in range(1, 9)] for l in range(1, LAYERS)])
    return np.array(tot)


def report():
    U = experts()
    m = U.mean((0, 1))
    print("distinct experts per layer, windows of 1..8 tokens:", " ".join(f"{x:.1f}" for x in m))
    print("  by layer, 8 tokens: min {:.0f} max {:.0f}; by text:".format(U.mean(0)[:, 7].min(), U.mean(0)[:, 7].max()), " ".join(f"{x:.0f}" for x in U.mean(1)[:, 7]))
    res = torch.load(f"{OUT}/drafts.pt", weights_only=False)

    def times(extra, host):  # us of a pass with k drafts: verify k + 1 tokens, draft k
        v = np.array([STEP + (LAYERS - 1) * EXPERT * (m[k] - 16) + LAYERS * extra * (k > 0) + (DRAFT["fixed"] + DRAFT["slot"] * k + host) * (k > 0) for k in range(N + 1)])
        return v

    cases = {"expected (+25 us per layer, no host gap)": times(25, 0), "floor (+0)": times(0, 0), "+25 us per layer, 1 ms host gap": times(25, 1000),
             "today's 16-row program (+70 us), 1 ms host gap": times(70, 1000)}  # fmt: skip
    for n, t in cases.items():
        print(f"pass time, ms, k = 0..7, {n}:", " ".join(f"{x / 1e3:.2f}" for x in t))
    groups = {"greedy": [k for k in res if "greedy" in k[0]], "0.9, drafts by argmax": [k for k in res if "t09" in k[0] and k[1] == "plain"],
              "0.9, drafts with the position's noise": [k for k in res if k[1] == "noise"]}  # fmt: skip
    for g, ks in groups.items():
        print(f"\n== temperature {g}")
        cum = {k: res[k]["ok"].astype(int).cumprod(1) for k in ks}
        for k in ks:
            c = cum[k]
            print(f"  {k[0]:20s} P(slot i accepted | before accepted)", " ".join(f"{c[:, i].sum() / max(1, (c[:, i - 1].sum() if i else len(c))):.2f}" for i in range(N)),
                  f" mean of 7: {c.sum(1).mean():.2f}")  # fmt: skip
        L = np.concatenate([c.sum(1) for c in cum.values()])
        print("  accepted 0..7 of 7, share of positions:", " ".join(f"{(L == i).mean():.3f}" for i in range(N + 1)))
        conf, ok = np.concatenate([res[k]["conf"] for k in ks]), np.concatenate([res[k]["ok"] for k in ks])
        alive = np.concatenate([np.ones((len(ok), 1), bool), ok.astype(int).cumprod(1)[:, :-1].astype(bool)], 1)
        b = np.digitize(conf[alive], [0.2, 0.4, 0.6, 0.8, 0.95])
        print("  confidence <.2 .4 .6 .8 .95 1: accepted share", " ".join(f"{ok[alive][b == i].mean() if (b == i).any() else 0:.2f}({(b == i).sum()})" for i in range(6)))

        def walk(k_of, t, stop=0, ks=ks):  # passes along every text, from several starts; k_of(text, position) -> draft length
            tok = us = 0
            for k in ks:
                c = cum[k].sum(1)
                for start in range(4):
                    i = start
                    while i < len(c):
                        n = k_of(k, i)
                        a = min(c[i], n)
                        tok, us, i = tok + a + 1, us + t[n] + stop * (n < N), i + a + 1
            return tok, us

        for name, t in cases.items():
            line = []
            for kk in range(N + 1):
                tok, us = walk(lambda *_: kk, t)
                line.append(f"{tok / us * 1e6:.0f}")
            # confidence: go on while the next draft still pays at the current rate (fixed point); the slot that ends it costs its time
            rate = max(map(float, line)) / 1e6
            for _ in range(4):
                def pol(k, i, rate=rate):
                    p, n = res[k]["conf"][i].cumprod(), 1  # the first draft is always verified
                    while n < N and p[n] > rate * (t[n + 1] - t[n]):
                        n += 1
                    return n
                tok, us = walk(pol, t, DRAFT["slot"])
                rate = tok / us
            print(f"  tokens/s, k = 0..7, {name}:", " ".join(line), f"| confidence: {rate * 1e6:.0f}")
        t = times(25, 0)
        for k in ks:
            each = [(lambda x: x[0] / x[1])(walk(lambda *_: kk, t, ks=[k])) * 1e6 for kk in range(N + 1)]
            per = (lambda x: x[0] / x[1])(walk(lambda *_: N, np.ones(8), ks=[k]))
            print(f"    {k[0]:20s} expected, k = 0..7:", " ".join(f"{x:.0f}" for x in each), f"| tokens per pass at 7: {per:.2f}")
        print("  tokens per pass, k = 1..7:", " ".join(f"{(lambda x: x[0] / x[1])(walk(lambda *_: kk, np.ones(8))):.2f}" for kk in range(1, N + 1)))
    print("\n== no drafter: drafts copied from the last earlier occurrence of the newest 3 (else 2) tokens")
    t0 = times(25, 0) - np.array([0] + [DRAFT["fixed"] + DRAFT["slot"] * k for k in range(1, N + 1)])
    for mode in ("greedy", "t09"):
        for cap in (3, 7):
            tok = us = 0
            for f in sorted(glob.glob(f"{OUT}/*_{mode}.pt")):
                s = torch.load(f)
                x, i = s["toks"], s["n0"]
                while i < len(x) - 1:
                    n = a = 0
                    for g in (3, 2):
                        at = [j for j in range(g - 1, i) if x[j - g + 1 : j + 1] == x[i - g + 1 : i + 1]]
                        if at:
                            n = min(cap, i - at[-1])
                            while a < n and i + 1 + a < len(x) and x[at[-1] + 1 + a] == x[i + 1 + a]:
                                a += 1
                            break
                    tok, us, i = tok + a + 1, us + t0[n], i + a + 1
            print(f"  {mode}, up to {cap} drafts: {tok / us * 1e6:.0f} tokens/s (none: {1e6 / t0[0]:.0f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["draft", "report"])
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    draft(a.step) if a.what == "draft" else report()
