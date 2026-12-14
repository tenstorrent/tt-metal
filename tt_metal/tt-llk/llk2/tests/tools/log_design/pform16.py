"""16-bit Dest log, P(m') form: bit-exact model, fit and check (trunc store, every positive normal bf16)."""
import numpy as np, mpmath as mp
from sfpu_model import b2f, f2b, mad
from log_model import measure, inputs

SPLIT = 0x3F320000
SPLITP = (SPLIT + 0x80000000) & 0xFFFFFFFF  # split + 2^31
LN2 = int(f2b(np.float32(np.log(2.0))))
xb = inputs("bf16")

def cast_sm(q):  # SFPCAST sign-magnitude -> fp32 (q >= 0, small): exact
    return f2b(q.astype(np.float32))

def model(xb, b3, b2, b1, A0):
    t = (xb.astype(np.int64) - SPLITP) & 0xFFFFFFFF
    qp = (t >> 23).astype(np.uint32)                     # logical
    mp_ = ((xb.astype(np.int64) - (qp.astype(np.int64) << 23)) & 0xFFFFFFFF).astype(np.uint32)  # = -m
    qf = cast_sm(qp)
    w = mad(qf, np.uint32(LN2), np.uint32(A0))
    p = mad(np.full(xb.shape, b3, np.uint32), mp_, np.uint32(b2))
    p = mad(p, mp_, np.uint32(b1))
    return mad(p, mp_, w)

def fit_cubic(c0, c1):
    """the f-form cubic f + f^2 (c0 + c1 f), f = m - 1 = -m' - 1, as a polynomial in m'"""
    # f = -(m'+1): r = f + c0 f^2 + c1 f^3 ; expand in m'
    P = np.polynomial.Polynomial
    f = P([-1.0, -1.0])
    r = f + c0 * f**2 + c1 * f**3
    return r.coef  # a0, a1, a2, a3 in m'

def build(c0, c1):
    a0, a1, a2, a3 = fit_cubic(c0, c1)
    b3, b2, b1 = [int(f2b(np.float32(v))) for v in (a3, a2, a1)]
    # P2(m'=-1) as the hardware computes it; A0 so that w(q=0) = -P2(-1)*(-1) -> y(1) = 0 exactly
    one = np.array([f2b(np.float32(-1.0))], np.uint32)
    p = mad(np.full(1, b3, np.uint32), one, np.uint32(b2)); p = mad(p, one, np.uint32(b1))
    target = -float(b2f(p)[0]) * -1.0   # need w(q=0) = -(p * m') = p
    # w(q=0) = fl(256*LN2 + A0): search A0 near target - 256 LN2
    base = np.float32(target) - np.float32(256) * b2f(np.uint32(LN2))
    A0b = int(f2b(np.float32(base)))
    q0 = np.full(1, f2b(np.float32(256.0)), np.uint32)
    for d in range(-64, 65):
        cand = np.uint32(A0b + d)
        w = mad(q0, np.uint32(LN2), cand)
        y = mad(p, one, w)
        if int(y[0]) == 0:
            return b3, b2, b1, int(cand)
    return None

if __name__ == "__main__":
    import itertools
    res = []
    for c0 in np.arange(-0.5205, -0.5175, 0.00025):
        for c1 in np.arange(0.322, 0.334, 0.0005):
            r = build(c0, c1)
            if r is None: continue
            y = model(xb, *r)
            d = measure(y, xb, "bf16", "bf16", store="trunc")
            res.append((int(d.max()), int(np.count_nonzero(d)), c0, c1, r))
    res.sort(key=lambda z: (z[0], z[1]))
    for z in res[:5]: print(z[:4], [hex(v) for v in z[4]])
    print("n", len(res), "n_ok", sum(1 for z in res if z[0] <= 1))
