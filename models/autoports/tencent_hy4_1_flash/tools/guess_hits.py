"""How many of the 8 or 16 experts guessed for a layer (tt/kernels/u_guess.hpp) 16 users really need, on kept routes of the fp32 reference.

  python tools/guess_hits.py [--us 1.94] [--draws 6] [--steps 400]

Routes: the calibration sets' top_ids (work/calib_own: all expert layers, 6 replies of the served model and the 4 own_* texts;
work/calib_gen: layers 1-10, 32 long replies on 10 subjects). A user is a place in a text and goes on one token a step.
The ranking is the hub's, in its integers: s = s - s / 16 + 128 x users that chose the expert; best = highest score, the lower id first among equals.
It starts from zeros, as after a change of program. --us: time of the experts' item per expert read (measured slope)."""
import argparse
import json
import os

import numpy as np
from safetensors import safe_open

WORK = os.environ.get("HY41_WORK", "/home/ttuser/bringup-hy41-opus56/work")


def load(d):
    src = json.load(open(f"{WORK}/{d}/sources.json"))["sequences"]
    at = np.cumsum([0] + [s["T"] for s in src])
    layers = {}
    for l in range(1, 42):
        f = f"{WORK}/{d}/layer_{l:02d}.safetensors"
        if os.path.exists(f):
            with safe_open(f, "np") as f:
                layers[l] = f.get_tensor("top_ids").astype(np.int64)
            assert len(layers[l]) == at[-1]
    return src, at, layers


def goldens(texts=("reason", "code", "agentic", "mixed4k"), layers=(1, 2, 5, 11)):
    """the texts of the first table of DECODE16.md, 4 places in each"""
    ids = {l: [] for l in layers}
    for t in texts:
        for l in layers:
            with safe_open(f"{WORK}/goldens/{t}/stage_{l:02d}.safetensors", "np") as f:
                ids[l].append(f.get_tensor("top_ids").astype(np.int64))
    src = [dict(source=t, T=len(x), kind="golden") for t, x in zip(texts, ids[layers[0]])]
    return src, np.cumsum([0] + [s["T"] for s in src]), {l: np.concatenate(x) for l, x in ids.items()}


def run(ids, start, steps):
    """ids [tokens, 16], start [users] -> per step: experts read, hits of 8, hits of 16 (a guess with score 0 is none)"""
    s, out = np.zeros(512, np.int64), np.zeros((steps, 3), int)
    for t in range(steps):
        c = np.bincount(ids[start + t].reshape(-1), minlength=512)
        best = np.argsort(-s, kind="stable")[:16]
        hit = (c[best] > 0) & (s[best] > 0)
        out[t] = (c > 0).sum(), hit[:8].sum(), hit.sum()
        s = s - (s >> 4) + 128 * c
    assert s.max() < 65536
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--us", type=float, default=1.94)
    a.add_argument("--draws", type=int, default=6)
    a.add_argument("--steps", type=int, default=400)
    a = a.parse_args()
    rng = np.random.default_rng(0)
    own, gen = load("calib_own"), load("calib_gen")
    kinds = lambda *w: (lambda s: any(x in s["source"] for x in w))
    sets = [
        ("4 places in each of 4 golden texts", goldens(), lambda s: True, 4),
        ("16 places in 10 own texts", own, lambda s: True, 0),
        ("16 different texts, all subjects", gen, lambda s: s["T"] > 1800 and s["kind"] == "generated", 1),
        ("agent texts only (4 texts)", gen, kinds("_agent"), 0),
        ("science only (12 texts)", gen, kinds("_physics", "_chemistry", "_biology"), 0),
        ("one text, 16 places (agent)", gen, kinds("48_agent"), 0),
    ]
    print("| Users | layers | experts read | hits of 8 | hits of 16 | in the first 16 steps, of 8 / 16 | expected, ms a step of 41 layers: 8 / 16 |\n|---|---|---|---|---|---|---|")
    for name, (src, at, layers), want, each in sets:
        n = [i for i, s in enumerate(src) if want(s) and s["T"] > a.steps + 100]
        res = {}
        for _ in range(a.draws):
            if each:
                texts = np.repeat(rng.choice(n, 16 // each, replace=False), each)
            else:  # in proportion to length
                w = np.array([src[i]["T"] - a.steps for i in n], float)
                texts = rng.choice(n, 16, p=w / w.sum())
            start = np.array([at[i] + rng.integers(0, src[i]["T"] - a.steps) for i in texts])
            for l, ids in layers.items():
                res.setdefault(l, []).append(run(ids, start, a.steps))
        r = np.array([res[l] for l in sorted(res)], float)  # layers, draws, steps, 3
        late, early = r[:, :, 64:].mean((1, 2)), r[:, :, :16].mean((0, 1, 2))
        m = late.mean(0)
        print(f"| {name} | {min(res)}-{max(res)} | {m[0]:.1f} | {m[1]:.2f} ({m[1] / 8:.2f}) | {m[2]:.2f} ({m[2] / 16:.2f}) | {early[1]:.1f} / {early[2]:.1f} | {m[1] * a.us * 41 / 1e3:.2f} / {m[2] * a.us * 41 / 1e3:.2f} |")
        print("  per layer, experts:hits of 8:hits of 16  " + "  ".join(f"{l}={v[0]:.0f}:{v[1]:.1f}:{v[2]:.1f}" for l, v in zip(sorted(res), late)))
        d = r[:, :, 64:].mean((0, 2))
        print(f"  over the draws: hits of 8 {d[:, 1].min():.2f}-{d[:, 1].max():.2f}, of 16 {d[:, 2].min():.2f}-{d[:, 2].max():.2f}; experts {d[:, 0].min():.0f}-{d[:, 0].max():.0f}", flush=True)
