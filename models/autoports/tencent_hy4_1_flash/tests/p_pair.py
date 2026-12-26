# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The KL to fp32 of two builds behind the same prefilled prompts, position by position (host only).

  python tests/p_pair.py TAG_A TAG_B [most]      files prefilled_<tag>own_*.npz that test_p_prompt.py leaves with P_TAG=<tag>

Prints per prompt and over all positions the mean of B - A with its 95 % interval: whole blocks of 64 neighbouring positions are drawn again with
replacement, 10,000 times, because neighbours are not independent. Passes if the upper end over all positions is at most `most` (0.001)."""
import glob, os, sys
import numpy as np

OWN = "/home/ttuser/bringup-hy41-opus56/work/own"


def interval(d, block=64, n=10000):
    """d: list of arrays, one per prompt; blocks never reach over two prompts -> (low, high)"""
    b = [x[i : i + block] for x in d for i in range(0, len(x), block)]
    s, k = np.array([x.sum() for x in b]), np.array([len(x) for x in b])
    at = np.random.default_rng(0).integers(0, len(b), (n, len(b)))
    return np.quantile(s[at].sum(1) / k[at].sum(1), [0.025, 0.975])


def main(a, b, most=0.001):
    names = [os.path.basename(f)[len("prefilled_" + a) :] for f in sorted(glob.glob(f"{OWN}/prefilled_{a}own_*.npz"))]
    d, ka, kb, ta, tb = [], [], [], [], []
    for x in names:
        with np.load(f"{OWN}/prefilled_{a}{x}") as p, np.load(f"{OWN}/prefilled_{b}{x}") as q:
            assert np.array_equal(p["at"], q["at"])
            d.append(q["kl"] - p["kl"])
            ka.append(p["kl"]), kb.append(q["kl"]), ta.append(p["top1"]), tb.append(q["top1"])
        lo, hi = interval(d[-1:])
        print(f"{x[:-4]}: KL {ka[-1].mean():.5f} -> {kb[-1].mean():.5f}, {d[-1].mean():+.5f} ({lo:+.5f} to {hi:+.5f}), top-1 {100 * ta[-1].mean():.2f} -> {100 * tb[-1].mean():.2f}, n {len(d[-1])}")
    assert d, "no files"
    lo, hi = interval(d)
    j = np.concatenate
    print(f"all: KL {j(ka).mean():.5f} -> {j(kb).mean():.5f}, {j(d).mean():+.5f} ({lo:+.5f} to {hi:+.5f}), top-1 {100 * j(ta).mean():.2f} -> {100 * j(tb).mean():.2f}, n {len(j(d))}; at most {most}: {'PASS' if hi <= most else 'FAIL'}")
    return int(hi > most)  # the exit code; a numpy bool would always give 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3], *map(float, sys.argv[3:4])))
