# SPDX-License-Identifier: Apache-2.0
"""Condition and round a positive tanh approximation for the expert SFPU."""

import numpy as np


def fit(n):
    # The target activation is 256*tanh(max(x, 0)/16)^2.
    x = np.linspace(1e-8, 9, 4096)
    y = (x / 9) ** 2
    target = np.tanh(x) / x
    matrix = np.stack([y**i for i in range(1, n + 1)], axis=1)
    system = np.concatenate([matrix / target[:, None], -matrix], axis=1)
    denom = np.ones_like(target)
    for _ in range(10):
        pq = np.linalg.lstsq(system / denom[:, None], (1 - 1 / target) / denom, rcond=None)[0]
        denom = 1 + matrix @ pq[n:]
        assert denom.min() > 0
    return [np.r_[1.0, v / 81.0 ** np.arange(1, n + 1)].astype("f") for v in np.split(pq, 2)]


def simulate(x, p, q):
    # Approximate FMA using one cast per multiply-add. Device reciprocal
    # approximation and refinement still require hardware comparisons.
    y = np.clip(x, 0, 9).astype("f") ** 2

    def evaluate(coeff):
        r = coeff[-1]
        for a in coeff[-2::-1]:
            r = (r * y.astype("d") + a).astype("f")
        return r

    v = np.clip(x, 0, 9).astype("f") * (evaluate(p) / evaluate(q))
    return np.minimum(v, 1) ** 2 * 256


def bf(x):
    u = x.astype("f").view("u4")
    return (u + 32767 + ((u >> 16) & 1)) >> 16


if __name__ == "__main__":
    x = np.concatenate((np.geomspace(1e-6, 0.1, 30001), np.linspace(0.1, 12, 1200001)))
    truth = np.tanh(x) ** 2 * 256
    for degree in range(2, 8):
        p, q = fit(degree)
        result = simulate(x, p, q)
        diff = bf(truth) != bf(result)
        print(degree, "worst relative", np.max(abs(result / truth - 1)), "BF16 changes", diff.sum(), "of", len(x))
        print(p.tolist(), q.tolist())
