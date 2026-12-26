"""KL and top-1 of two runs of `test_step16.py .. texts` (HY41_SAVE=FILE.npz) on the same positions: python tools/paired_kl.py BEFORE AFTER

The difference after - before with a 95 % interval. Neighbouring positions are not independent, so the interval is over blocks of 64 scored positions of a text."""
import sys

import numpy as np

A, B = (np.load(v) for v in sys.argv[1:3])
names = [k[:-4] for k in A.files if k.endswith("_pos")]


def line(name, texts, keep=lambda p: np.ones(len(p), bool)):
    out = []
    for k, scale in (("kl", 1), ("top1", 100)):
        n, d, a, b = [], [], [], []
        for t in texts:
            p = A[t + "_pos"]
            assert (p == B[t + "_pos"]).all()
            x, y, m = (np.asarray(v, np.float64) * scale for v in (A[f"{t}_{k}"], B[f"{t}_{k}"], keep(p)))
            x, y = x[m > 0], y[m > 0]
            a.append(x), b.append(y)
            for i in range(0, len(x), 64):
                n.append(len(x[i : i + 64])), d.append((y - x)[i : i + 64].sum())
        n, d, a, b = np.array(n), np.array(d), np.concatenate(a), np.concatenate(b)
        if not len(n):
            return
        mean = d.sum() / n.sum()
        e = 1.96 * np.sqrt(((d - mean * n) ** 2).sum() * len(n) / max(len(n) - 1, 1)) / n.sum()
        if k == "top1":
            tail = f"; first token right after alone {int((b > a).sum())}, before alone {int((a > b).sum())}"
        out.append(f"{'KL' if k == 'kl' else 'top-1'} {a.mean():.5f} -> {b.mean():.5f}, {mean:+.5f} +- {e:.5f} ({mean - e:+.5f} to {mean + e:+.5f})")
    print(f"{name} ({len(a)} positions, {len(n)} blocks): " + "; ".join(out) + tail)


own = [n for n in names if n.startswith("own_")]
line("own_* together", own)
line("own_* from 2048 on", own, lambda p: p >= 2048)
for n in names:
    line(n, [n])
