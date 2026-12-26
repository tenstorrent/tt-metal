# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Does the device sampler's arithmetic draw from softmax(logits / T)? On the host, with fp32 logits of real positions (goldens).

  python sampler_check.py own_chem own_quantum --seeds 200 [--temperature 0.9] [--threads 6]

sampler.cpp repeats the kernel's operations; seeds are random 64-bit request seeds, positions those of the text, as served. Prints
- the noise over all 2^31 uniforms: largest error, mean and variance against the exact ones;
- excess: how much more surprising the draws are than exact sampling, mean of -log p(draw) minus the entropy, in nats, with its standard error;
- paired: the same between the kernel's draws and draws from the same hash with exact logarithms (only the arithmetic, almost no noise);
- chi-square of the draws' probability ranks, and the correlation between neighbouring positions.
"""
import argparse
import ctypes
import os
import subprocess
import time

import numpy as np
import torch

import metrics
from goldens import Golden

HERE = os.path.dirname(os.path.abspath(__file__))
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)


def lib(contract):
    so = f"/home/ttuser/bringup-hy41-opus56/work/own/sampler_{contract}.so"
    src = f"{HERE}/sampler.cpp"
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        os.makedirs(os.path.dirname(so), exist_ok=True)
        subprocess.run(["g++", "-std=c++20", "-O3", "-mprefer-vector-width=512", "-march=native", "-fopenmp", f"-ffp-contract={contract}", "-fno-math-errno", "-fno-trapping-math", "-shared", "-fPIC", src, "-o", so], check=True)
    L = ctypes.CDLL(so)
    L.draws.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_uint64] + [ctypes.c_void_p] * 3 + [ctypes.c_int]
    return L


def chi2(count, expect):
    """(statistic, degrees of freedom, z): neighbouring cells are pooled until each expects at least 10"""
    c, e, a, b = [], [], 0.0, 0.0
    for x, y in zip(count, expect):
        a, b = a + x, b + y
        if b >= 10:
            c.append(a), e.append(b)
            a = b = 0.0
    if e:
        c[-1] += a
        e[-1] += b
    c, e = np.array(c), np.array(e)
    s, k = float(((c - e) ** 2 / e).sum()), len(c) - 1
    return s, k, ((s / k) ** (1 / 3) - 1 + 2 / (9 * k)) / (2 / (9 * k)) ** 0.5  # Wilson-Hilferty


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="+")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--rng", type=int, default=1, help="number that the request seeds are drawn from")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--contract", default="off", choices=["off", "fast"])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    L, T, rng = lib(a.contract), a.temperature, np.random.default_rng(a.rng)
    r = np.zeros(6)
    L.all_noise(ptr(r), a.threads)
    print(f"noise: largest error {r[0]:.2e} at uniform {r[1] * 2**-31:.9f}; mean {r[2]:.7f} exact {r[4]:.7f}; variance {r[3] - r[2] ** 2:.7f} exact {r[5] - r[4] ** 2:.7f}")
    tot = np.zeros(5)
    ranks, lag = np.zeros((2, 4096)), []
    for t in a.texts:
        g = Golden(t)
        lg, pos = g.logits(), g.logit_positions()
        k, t0, sums = np.flatnonzero(metrics.target_mask(g.model_mask, pos)), time.time(), np.zeros(5)
        for i in range(0, len(k), 512):
            z = np.array(lg[k[i : i + 512]])
            at = (pos[k[i : i + 512]] + 1).astype(np.int64)
            lp = (torch.from_numpy(z).double() / T).log_softmax(-1)
            p = lp.exp()
            H = -(p * lp).sum(-1)
            sd = ((p * lp**2).sum(-1) - H**2).sqrt()
            order = p.argsort(-1, descending=True)
            rank = torch.empty_like(order).scatter_(1, order, torch.arange(p.shape[1]).expand_as(order))
            by_rank = p.gather(1, order).sum(0).numpy()
            ranks[1, :4095] += a.seeds * by_rank[:4095]
            ranks[1, 4095] += a.seeds * by_rank[4095:].sum()
            for _ in range(a.seeds):
                out, ref = np.zeros((2, len(z)), np.int32)
                L.draws(ptr(z), *z.shape, np.float32(1 / T), int(rng.integers(0, 2**63)), ptr(at), ptr(out), ptr(ref), a.threads)
                pick = lambda o: -lp.gather(1, torch.from_numpy(o.astype(np.int64))[:, None])[:, 0]
                d = pick(out) - H
                sums += [len(z), float(d.sum()), float((sd**2).sum()), float((pick(out) - pick(ref)).sum()), int((out != ref).sum())]
                np.add.at(ranks[0], np.minimum(rank.gather(1, torch.from_numpy(out.astype(np.int64))[:, None])[:, 0].numpy(), 4095), 1)
                u = (d / sd.clamp(min=1e-3)).numpy()
                ok = (sd[1:] > 0.1) & (sd[:-1] > 0.1)
                lag.append((float((u[1:] * u[:-1])[ok.numpy()].sum()), int(ok.sum())))
        tot += sums
        show(t, sums, time.time() - t0)
    show("all", tot)
    s, f, zc = chi2(*ranks)
    print(f"ranks of the draws: chi-square {s:.0f} for {f} degrees of freedom, z {zc:+.2f}")
    c, n = np.array(lag).sum(0)
    print(f"correlation of neighbouring positions {c / n:+.5f} +- {n**-0.5:.5f}")


def show(name, s, sec=None):
    n, d, v, pair, other = s
    print(f"{name:12s} draws {int(n):8d}  excess {d / n:+.5f} +- {v**0.5 / n:.5f}  z {d / v**0.5:+.2f}  paired {pair / n:+.1e}, other token {int(other)}"
          + (f"  {sec:.0f} s" if sec else ""), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
