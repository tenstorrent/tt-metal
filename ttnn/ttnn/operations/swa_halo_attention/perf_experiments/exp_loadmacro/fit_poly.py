# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: minimax (relative error) coefficients for exp(f) on the reduced range |f| <= ln2/2, in the Horner form
the SFPU body evaluates: P(f) = 1 + f * (1 + f * (c2 + f * (c3 + ...))) (c0 = c1 = 1 so the last two steps use the
fixed 1.0 constant register). Prints fp32 coefficients and the emulated fp32 (fused-MAD) max relative error of the
whole variant (x = fl(scale * s); j = rne(x log2e); f = fma(j, -ln2, x); y = P(f) * 2^j) vs fp64 exp(scale * s).
Not a device test; the device bench (bench_exp.py) measures the real numbers."""
import numpy as np
from scipy.optimize import linprog

L = np.log(2.0) / 2 * 1.0005
JUFFA6 = [1.37805939e-3, 8.37312452e-3, 4.16695364e-2, 1.66664720e-1, 4.99999851e-1]  # c6..c2


def fit(deg):
    f = np.linspace(-L, L, 4001)
    ef = np.exp(f)
    ks = list(range(2, deg + 1))
    # variables: c_k (k=2..deg), t ; minimize t ; |(1 + f + sum c_k f^k - e^f) / e^f| <= t
    A = np.stack([f**k / ef for k in ks], 1)
    b = (ef - 1 - f) / ef
    n = len(ks)
    A_ub = np.vstack([np.hstack([A, -np.ones((len(f), 1))]), np.hstack([-A, -np.ones((len(f), 1))])])
    b_ub = np.concatenate([b, -b])
    c = np.zeros(n + 1)
    c[-1] = 1
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (n + 1), method="highs")
    coef = res.x[:n][::-1]  # highest first
    return [float(np.float32(v)) for v in coef], res.x[-1]


def f32(v):
    return np.float32(v)


def fma32(a, b, c):
    return np.float32(np.float64(a) * np.float64(b) + np.float64(c))


def emulate(s, scale, coefs, two_part=False):
    x = f32(f32(s) * f32(scale))
    j = np.float32(np.rint(np.float64(f32(x * f32(1.4426950408889634)))))
    j = np.clip(j, -127, 127)
    if two_part:
        ff = fma32(j, f32(-6.93145752e-1), x)
        ff = fma32(j, f32(-1.42860677e-6), ff)
    else:
        ff = fma32(j, f32(-np.log(2.0)), x)
    ff = np.maximum(ff, np.float32(-1.0))
    r = np.full_like(ff, f32(coefs[0]))
    for c in coefs[1:]:
        r = fma32(r, ff, f32(c))
    r = fma32(r, ff, f32(1.0))
    r = fma32(r, ff, f32(1.0))
    p = np.where(j + 127 > 0, np.ldexp(np.float64(1.0), (j).astype(np.int64)), 0.0)
    return np.float32(np.float64(r) * p)


if __name__ == "__main__":
    scale = np.float32(192**-0.5)
    rng = np.random.default_rng(0)
    s = np.concatenate([-rng.uniform(0, 88 / scale, 200000), -np.logspace(-8, 1, 20000) / scale, [0.0]]).astype(
        np.float32
    )
    ref = np.exp(np.float64(s) * np.float64(scale))
    ok = ref > 1.2e-38
    for name, coefs, tp in [("juffa6_1cw", JUFFA6, False), ("juffa6_2cw", JUFFA6, True)] + [
        (f"minimax{d}_1cw", fit(d)[0], False) for d in (5, 4, 3)
    ]:
        y = emulate(s, scale, coefs, tp)
        rel = np.abs(np.float64(y[ok]) - ref[ok]) / ref[ok]
        big = ref > 1e-6
        relb = np.abs(np.float64(y[big]) - ref[big]) / ref[big]
        print(
            f"{name:14s} coefs={['%.9e' % c for c in coefs]}  max_rel(all normal)={rel.max():.3e} "
            f"({rel.max() / 2**-24:.1f} half-ulp)  max_rel(res>1e-6)={relb.max():.3e}"
        )
    for d in (5, 4, 3):
        print(d, "poly-only minimax rel err", fit(d)[1])
