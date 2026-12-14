"""Coefficients of Q(f) = (ln(1+f) - f) / f^2 on [sqrt2/2 - 1, sqrt2 - 1]: the high ones rounded to fp16 (one SFPLOADI
each), the low ones refit (Lawson minimax on the relative error of Q) after each rounding. Then the ULP model."""
import sys, numpy as np, torch
from log_model import q_exact, LO, HI, log_fp32, f2b, b2f, ulp_rank, rne_bf16

N = 3000
xs = np.array([0.5 * (LO + HI) + 0.5 * (HI - LO) * np.cos(np.pi * (k + 0.5) / N) for k in range(N)])
ys = np.array([float(q_exact(x)) for x in xs])

def lawson(cols, target, s, iters=60):
    w = np.ones(len(target)) / len(target)
    for _ in range(iters):
        A = cols * (s * np.sqrt(w))[:, None]
        c, *_ = np.linalg.lstsq(A, target * s * np.sqrt(w), rcond=None)
        err = np.abs((cols @ c - target) * s)
        w = w * err; w /= w.sum()
    return c, err.max()

def fit_fixed(deg, fixed):
    V = np.vander(xs, deg + 1, increasing=True)
    free = [k for k in range(deg + 1) if k not in fixed]
    target = ys - sum(v * xs**k for k, v in fixed.items())
    c, e = lawson(V[:, free], target, 1.0 / np.abs(ys))
    out = dict(fixed); out.update(zip(free, c))
    return [out[k] for k in range(deg + 1)], e

def to16(v, kind):
    return float(torch.tensor(v, dtype=torch.float32).to(torch.float16 if kind == "fp16" else torch.bfloat16).float())

def design(deg, n16, kind="fp16", c0_half=False):
    fixed = {0: -0.5} if c0_half else {}
    for k in range(deg, deg - n16, -1):
        c, e = fit_fixed(deg, fixed)
        fixed[k] = to16(c[k], kind)
    c, e = fit_fixed(deg, fixed)
    return [float(np.float32(v)) for v in c], e

if __name__ == "__main__":
    deg, n16 = int(sys.argv[1]), int(sys.argv[2]); c0h = len(sys.argv) > 3
    c, e = design(deg, n16, c0_half=c0h)
    print("deg", deg, "fp16 high", n16, "c0=-0.5" if c0h else "", "fit rel %.2e" % e)
    print("coeffs", [repr(v) for v in c])
    qc = [int(f2b(np.float32(v))) for v in c]
