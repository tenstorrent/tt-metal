# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Acceptance of the drafter on text the served model wrote (own_*), below and past 2048 tokens, at temperature 0.9.

  python spec_own.py state  [--texts ..] [--variant A]   one pass of the target with the device's weight formats (quant_sim) -> <work>/spec/own/<text>.pt:
                                                         what the drafter reads (latents, keys, selections, hidden) and the experts of every token
  python spec_own.py draft                               7 drafts at every position, bfp8 drafter; every fourth batch of 32 also fp32 -> <work>/spec/own/drafts.pt
  python spec_own.py report                              acceptance by slot and position, confidence head, experts of a pass

Noise. The device's token at position q is argmax(logits / T + g(seed, q)), g Gumbel. The texts' seeds are not in the log, so g is drawn from its
distribution GIVEN the token that is in the text: with M ~ Gumbel(logsumexp(l)), l = logits / T, the chosen token's sum is M and every other one's a Gumbel
around l_i cut off at M. Text and noise then have the joint distribution they have on the device, and the drafter may add the same noise.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import hy_ref
import quant_sim
from dfly import N, TARGET, DFly, Hist, hist_from_resid
from goldens import Golden
from spec_gen import OUT, TEMP

DIR = f"{OUT}/own"
TEXTS = "own_chem,own_quantum,own_phys,own_bio"


def state(texts, variant):
    ck, cfg = hy_ref.Checkpoint(), hy_ref.load_cfg()
    t0 = time.time()
    ref = hy_ref.HyRef(ck, cfg, tf=quant_sim.Quant(quant_sim.VARIANTS[variant]), log=lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True))
    seqs, keep = [], {}
    for t in texts:
        k = keep[t] = {"lat": [], "krot": [], "routes": {}}
        sq = hy_ref.Seq(Golden(t).tokens, cap=lambda l, n, x, k=k: k["routes"].__setitem__(l, x.short().clone()) if n == "top_ids" else None, stages=[l for l in range(cfg.L) if not cfg.dense[l] and not cfg.dsa[l]])
        sq.sel_last, sq.name = sq.T, t
        seqs.append(sq)

    def layer_in(l, sq):
        if l in TARGET:
            import dfly

            old, dfly.TARGET = dfly.TARGET, (l,)
            h = hist_from_resid(ref, lambda _: sq.x, None, sq.T)
            dfly.TARGET = old
            keep[sq.name]["lat"].append(h.lat[0].clone()), keep[sq.name]["krot"].append(h.krot[0].clone())

    fin = ref.run(seqs, on_layer_in=layer_in)
    os.makedirs(DIR, exist_ok=True)
    for sq, h in zip(seqs, fin):
        g, k = Golden(sq.name), keep[sq.name]
        pos = g.logit_positions()
        got = ref.logits(h[pos])
        kl = quant_sim.metrics.compare(g.logits(), got)[0]
        line, old = f"{sq.name}: KL to fp32 {np.mean(kl):.4f}", f"{g.dir}/quant_{variant}.npz"
        if os.path.exists(old):
            old = np.load(old)["kl"]
            line += f", that of quant_sim's own run {np.mean(old):.4f}, largest difference of a position {np.abs(kl - old).max():.1e}"
        print(line, flush=True)
        torch.save({"lat": k["lat"], "krot": k["krot"], "hidden": h.clone(), "sel": [torch.cat(sq.selected[l]) for l in TARGET], "routes": k["routes"], "variant": variant}, f"{DIR}/{sq.name}.pt")


def noise(logits, tok, rng):
    """Gumbel noise [n, V] given that argmax(logits / T + noise) = tok"""
    l = logits.double() / TEMP
    u = lambda *s: torch.from_numpy(rng.random(s)).clamp(1e-300, 1 - 1e-16)
    M = l.logsumexp(-1) - (-u(len(l)).log()).log()
    x = -(torch.exp(-M)[:, None] - u(*l.shape).log() * torch.exp(-l)).log()  # Gumbel around l, cut off at M
    x[torch.arange(len(l)), tok] = M
    return (x - l).float()


def draft(texts):
    ck = hy_ref.Checkpoint()
    out = torch.load(f"{DIR}/drafts.pt", weights_only=False) if os.path.exists(f"{DIR}/drafts.pt") else {}
    ref = hy_ref.HyRef(ck, hy_ref.load_cfg())
    d32, d8 = DFly(ref), DFly(ref)
    head8 = quant_sim.bfp(ck.raw("lm_head.weight").float(), 7)  # also the target's
    d8.head = head8
    for n, w in d8.p.items():
        if w.ndim == 2 and min(w.shape) >= 32 and w.shape[0] % 16 == 0:
            d8.p[n] = quant_sim.bfp(w, 7)
    for t in texts:
        g, s = Golden(t), torch.load(f"{DIR}/{t}.pt")
        toks, T, rng, t0 = torch.from_numpy(g.tokens).long(), len(g.tokens), np.random.default_rng(1), time.time()
        mm = torch.from_numpy(g.model_mask)
        anchors = torch.arange(8, T - N - 1)
        anchors = anchors[torch.stack([mm[anchors + i] for i in range(N + 1)]).all(0)]
        hist = Hist(s["lat"], s["krot"], s["hidden"], s["sel"])
        res = {}
        runs = torch.tensor_split(anchors, torch.from_numpy(np.flatnonzero(np.diff(anchors.numpy()) != 1) + 1))
        for b, a in enumerate(x for r in runs for x in r.split(32 if T < 8192 else 8)):
            rows = torch.arange(int(a[0]), int(a[-1]) + N)  # row q - 1 decides the token of position q
            z = noise(F.linear(s["hidden"][rows], head8), toks[rows + 1], rng)
            noisy = lambda lg, pos: (lg / TEMP + z[pos - 1 - int(a[0])]).argmax(-1)
            for w, d in (("fp32", d32), ("bfp8", d8))[b % 4 > 0 :]:  # fp32 only for every fourth batch, to compare
                h = d.hidden(hist, toks, a)
                base = F.linear(h, d.head)
                for how, pick in (("noise", noisy), ("argmax", None)):
                    if w == "bfp8" or how == "noise":
                        x, c = d.chain(h, toks, a, pick, base=base)
                        res.setdefault((w, how), []).append((x, c, a))
                if w == "bfp8":  # what any way to share randomness could reach in slot 0: the overlap of the two distributions
                    z0 = torch.cat((hy_ref.rms(h[:, 0], d.p["logit_correction.hidden_norm.weight"], d.c.eps), hy_ref.rms(d.emb[toks[a]].float(), d.p["logit_correction.embed_norm.weight"], d.c.eps)), -1)
                    y = F.silu(F.linear(z0, d.p["logit_correction.gate_proj.weight"])) * F.linear(z0, d.p["logit_correction.up_proj.weight"])
                    q = (base[:, 0] + F.linear(F.linear(y, d.p["logit_correction.down_proj.weight"]) * d.p["logit_correction.slot_scale"][0], d.p["logit_correction.out_proj.weight"])) / TEMP
                    p = F.linear(s["hidden"][a], head8) / TEMP
                    res.setdefault("overlap", []).append(torch.minimum(p.softmax(-1), q.softmax(-1)).sum(-1))
        for k, v in res.items():
            if k == "overlap":
                out[t, k] = torch.cat(v).numpy()
                continue
            x, c, a = (torch.cat(y) for y in zip(*v))
            out[t, k] = dict(ok=(x == toks[a[:, None] + torch.arange(1, N + 1)]).numpy(), conf=c.numpy(), anchors=a.numpy())
        n = out[t, ("bfp8", "noise")]["ok"].astype(int).cumprod(1).sum(1)
        print(f"{t}: {len(anchors)} positions, accepted of 7 below 2048 {n[anchors.numpy() < 2048].mean():.2f}, past {n[anchors.numpy() >= 2048].mean() if (anchors >= 2048).any() else 0:.2f}, {time.time() - t0:.0f}s", flush=True)
        torch.save(out, f"{DIR}/drafts.pt")


# ms of a verify pass with 1, 2, 4, 8 rows, each going on by itself (SPECULATIVE.md, commit b82f47fe6f0), and of the one-user step
PASS = {"below 2048": (7.80, 8.83, 10.55, 13.66), "past 2048": (7.97, 9.31, 11.88, 16.10)}
STEP, FIX, SLOT = 6.24, 0.718, 0.035  # the drafter: estimated from its bytes and operations, not measured
SAVE = 0.58  # ms of a pass that its next two steps should save (window rows on two K cores 0.33, histograms on two RISCs 0.25)


def spans(d):
    """runs of consecutive anchors: (first, last + 1) as indices"""
    cut = np.flatnonzero(np.diff(d["anchors"]) != 1) + 1
    return list(zip(np.r_[0, cut], np.r_[cut, len(d["anchors"])]))


def replay(ds, t, k_of, stop=0.0):
    """walks every run of positions from each of 8 starts -> tokens per ms, tokens per pass"""
    tok = ms = n = 0
    for d in ds:
        c = d["ok"].astype(int).cumprod(1).sum(1)
        for lo, hi in spans(d):
            for i in range(lo, min(lo + 8, hi)):
                while i < hi:
                    k = k_of(d, i)
                    a = min(c[i], k)
                    tok, ms, n, i = tok + a + 1, ms + t[k] + stop * (k < N), n + 1, i + a + 1
    return tok / ms, tok / n


def report(texts):
    res = torch.load(f"{DIR}/drafts.pt", weights_only=False)
    halves = {"below 2048": lambda a: a < 2048 - N, "past 2048": lambda a: a >= 2048} if texts != ["long32k"] else {"past 2048": lambda a: a >= 32000}
    cut = lambda d, f: {k: v[f(d["anchors"])] for k, v in d.items()}
    for name, f in halves.items():
        print(f"\n{name}")
        for key in (("fp32", "noise"), ("bfp8", "noise"), ("bfp8", "argmax")):
            for ts in [[t] for t in texts if len(texts) > 1] + [texts]:
                ds = [cut(res[t, key], f) for t in ts if (t, key) in res and f(res[t, key]["anchors"]).sum() >= 32]
                if not ds:
                    continue
                ok, conf = (np.concatenate([d[k] for d in ds]) for k in ("ok", "conf"))
                before = np.c_[np.ones(len(ok), bool), ok.astype(int).cumprod(1)[:, :-1] > 0]
                print(f"  {key[0]} {key[1]:6s} {'+'.join(ts) if len(ts) == 1 else 'all':12s} {len(ok):5d} positions; draft right if those before were:", " ".join(f"{ok[before[:, i], i].mean():.3f}" for i in range(N)), f"| {ok.cumprod(1).sum(1).mean():.2f} right in a row | confidence says", " ".join(f"{conf[before[:, i], i].mean():.3f}" for i in range(N)))
        ov = [res[t, "overlap"][f(res[t, ("bfp8", "noise")]["anchors"])] for t in texts]
        print(f"  slot 0, bound for any way to share the noise (overlap of the two distributions): {np.concatenate(ov).mean():.3f}")
        v = np.interp(np.arange(1, 9), [1, 2, 4, 8], PASS[name])
        for how in ("noise", "argmax"):
            for ts in [[t] for t in texts if len(texts) > 1 and how == "noise"] + [texts]:
                ds = [d for d in (cut(res[t, ("bfp8", how)], f) for t in ts) if len(d["ok"]) >= 32]
                for save in (0.0, SAVE) if len(ts) > 1 and how == "noise" else (0.0,):
                    for other in (0.0, 0.3, 0.9) if ds else ():
                        t = np.r_[STEP, [v[k] - save + FIX + SLOT * k + other for k in range(1, 8)]]
                        fix = [replay(ds, t, lambda *_: k) for k in range(1, 8)]
                        line = []
                        for cap in (3, 4, 7):
                            r, m = max(fix)
                            for _ in range(4):  # one draft more while its chance is worth its time at the rate reached: fixed point
                                def pick(d, i):
                                    p, k = d["conf"][i].cumprod(), 1
                                    while k < cap and p[k] > r * (t[k + 1] - t[k]):
                                        k += 1
                                    return k

                                r, m = replay(ds, t, pick, SLOT)
                            line.append(f"at most {cap}: {1e3 * r:.0f} = {r * STEP:.2f}x, {m:.2f} a pass")
                        print(f"  {how}, {ts[0] if len(ts) == 1 else 'all':12s} pass {-save:+.2f} ms, {other} ms more per pass: tokens/s by k = 1..7", " ".join(f"{1e3 * x:.0f}" for x, _ in fix), "| confidence head,", "; ".join(line))
    print("\ndistinct experts of 1, 2, 4, 8 consecutive tokens, mean of the sliding-window MoE layers:")
    for t in texts:
        s = torch.load(f"{DIR}/{t}.pt")
        mm = np.flatnonzero(Golden(t).model_mask)
        for name, f in halves.items():
            p = mm[f(mm)][:: 7]
            p = p[p + 8 < len(s["hidden"])]
            if len(p) < 32:
                continue
            out = []
            for n in (1, 2, 4, 8):
                c = []
                for r in s["routes"].values():
                    x = r.numpy()[p[:, None] + np.arange(n)].reshape(len(p), -1)
                    x.sort(1)
                    c.append(1 + (np.diff(x, axis=1) != 0).sum(1))
                out.append(np.mean(c))
            print(f"  {t} {name}:", " ".join(f"{x:.1f}" for x in out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["state", "draft", "report"])
    ap.add_argument("--texts", default=TEXTS)
    ap.add_argument("--variant", default="A")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--one", type=float, default=6.24, help="report: ms of the one-user step")
    a = ap.parse_args()
    STEP = a.one
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    if a.what == "state":
        state(a.texts.split(","), a.variant)
    elif a.what == "draft":
        draft(a.texts.split(","))
    else:
        report(a.texts.split(","))
