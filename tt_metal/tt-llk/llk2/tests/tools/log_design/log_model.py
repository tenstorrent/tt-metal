"""Design of the llk2 log: fit, then evaluate in the bit-exact SFPU MAD model and measure ULP like the harness."""
import sys

import mpmath as mp
import numpy as np

from sfpu_model import b2f, f2b, mad

C1 = 0x3F3504F3  # bits of sqrt(2)/2
LO, HI = float(b2f(C1)) - 1.0, float(b2f(C1)) * 2 - 1.0  # f range: m in [sqrt2/2, sqrt2)
mp.mp.dps = 40


def q_exact(f):
    f = mp.mpf(f)
    if abs(f) < mp.mpf("1e-30"):
        return mp.mpf(-0.5)
    return (mp.log1p(f) - f) / (f * f)


def fit(deg, weight="rel", iters=30, lo=LO, hi=HI, fn=q_exact):
    """Minimax-ish (Lawson IRLS) polynomial for fn on [lo, hi]."""
    n = 4000
    xs = np.array([0.5 * (lo + hi) + 0.5 * (hi - lo) * np.cos(np.pi * (k + 0.5) / n) for k in range(n)])
    ys = np.array([float(fn(x)) for x in xs])
    V = np.vander(xs, deg + 1, increasing=True)
    if weight == "rel":
        s = 1.0 / np.abs(ys)
    else:
        s = weight(xs, ys)
    w = np.ones(n)
    for _ in range(iters):
        A = V * (s * np.sqrt(w))[:, None]
        c, *_ = np.linalg.lstsq(A, ys * s * np.sqrt(w), rcond=None)
        err = np.abs((V @ c - ys) * s)
        w = w * err
        w /= w.sum()
    return c, err.max()


def horner(f_bits, coeffs_bits):
    acc = np.full(f_bits.shape, coeffs_bits[-1], dtype=np.uint32)
    for cb in coeffs_bits[-2::-1]:
        acc = mad(acc, f_bits, np.uint32(cb))
    return acc


LN2 = f2b(np.float32(np.log(2.0)))
ONE = f2b(np.float32(1.0))
NEG1 = f2b(np.float32(-1.0))
ZERO = np.uint32(0)


def reduce(xb):
    t = (xb.astype(np.int64) - C1).astype(np.int32)
    q = t >> 23  # arithmetic
    m = (xb.astype(np.int64) - (q.astype(np.int64) << 23)).astype(np.uint32)
    return q, m


def log_fp32(xb, qc):
    """qc: fp32 bit patterns of Q's coefficients c0..cn."""
    q, m = reduce(xb)
    f = mad(m, ONE, NEG1)
    ef = f2b(q.astype(np.float32))
    f2 = mad(f, f, ZERO)
    Q = horner(f, qc)
    r = mad(f2, Q, f)
    y = mad(ef, np.uint32(LN2), r)
    return y


def ulp_rank(b, bits=32):
    b = b.astype(np.int64)
    if bits == 32:
        mag = b & 0x7FFFFFFF
        rank = np.maximum(mag - (2**23 - 1), 0)
        return np.where(b & 0x80000000, -rank, rank)
    mag = b & 0x7FFF
    rank = np.maximum(mag - (2**7 - 1), 0)
    return np.where(b & 0x8000, -rank, rank)


def rne_bf16(b32):
    b = b32.astype(np.uint64)
    lsb = (b >> 16) & 1
    r = (b + 0x7FFF + lsb) >> 16
    return r.astype(np.uint32)


def trunc_bf16(b32):
    return (b32 >> 16).astype(np.uint32)


def golden_bits(x, out):
    g = np.log(x.astype(np.float64))
    if out == "fp32":
        return f2b(g.astype(np.float32))
    # fp64 -> bf16 RNE: via fp32 first is double rounding; do it properly
    g32 = g.astype(np.float32)
    # correct double rounding: compute bf16 nearest from fp64 directly
    import torch

    return torch.tensor(g).to(torch.bfloat16).view(torch.int16).numpy().astype(np.uint16).astype(np.uint32)


def inputs(fmt):
    if fmt == "bf16":
        hi = np.arange(0x0080, 0x7F80, dtype=np.uint32)  # positive normal bf16
        return hi << 16
    # fp32: one sample per bf16 cell, offset by golden ratio fraction (like the sweep), plus edges
    hi = np.arange(0x0080, 0x7F80, dtype=np.uint64)
    frac = (np.arange(len(hi)) * 0.6180339887498949) % 1.0
    lo = (frac * 65536).astype(np.uint64)
    xb = ((hi << 16) | lo).astype(np.uint32)
    rng = np.random.default_rng(5)
    near1 = f2b((1.0 + rng.uniform(-0.3, 0.42, 200000)).astype(np.float32))
    edges = f2b(np.float32([1.0, 2.0, 0.5, 1.4142135, 0.70710677, 0.7071068, 1.4142137]))
    return np.concatenate([xb, near1, edges])


def measure(yb, xb, infmt, outfmt, store="rne"):
    x = b2f(xb)
    if outfmt == "fp32":
        g = golden_bits(x, "fp32")
        d = np.abs(ulp_rank(g) - ulp_rank(yb))
    else:
        g = golden_bits(x, "bf16")
        r = rne_bf16(yb) if store == "rne" else trunc_bf16(yb)
        d = np.abs(ulp_rank(g, 16) - ulp_rank(r, 16))
    return d


if __name__ == "__main__":
    deg = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    c, e = fit(deg)
    print("deg", deg, "fit rel err", e)
    qc = [int(f2b(np.float32(v))) for v in c]
    print("coeffs", [float(b2f(np.uint32(b))) for b in qc])
    for infmt in ("bf16", "fp32"):
        xb = inputs(infmt)
        y = log_fp32(xb, qc)
        for outfmt in ("fp32", "bf16"):
            d = measure(y, xb, infmt, outfmt)
            print(f"{infmt}->{outfmt}: max {d.max()} mean {d.mean():.4f} n>0 {np.count_nonzero(d)} of {len(d)}")
