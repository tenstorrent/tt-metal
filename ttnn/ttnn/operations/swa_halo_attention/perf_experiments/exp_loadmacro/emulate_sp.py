"""Host emulation of the exp_loadmacro variants' arithmetic (bit-faithful fp32 fused MAD where the SFPU fuses).
j6: the op's current exp. half: same, but the f^2 step is MUL then ADDI 0.5 (c4 := 0.5 exactly), optionally refit."""
import numpy as np
from scipy.optimize import linprog

f32 = np.float32
SCALE = f32(192**-0.5)
L = f32(np.float64(SCALE) * 1.4426950408889634)
NLN2 = f32(-np.log(2.0))
R0 = f32(1.37805939e-3)
J6 = [f32(8.37312452e-3), f32(4.16695364e-2), f32(1.66664720e-1), f32(4.99999851e-1)]


def fma32(a, b, c):
    return f32(np.float64(a) * np.float64(b) + np.float64(c))


def front(s):
    x = f32(f32(s) * SCALE)
    t = f32(f32(s) * L)
    j = np.clip(np.rint(np.float64(t)), -127, 127)
    f = fma32(j, NLN2, x)
    f = np.maximum(f, NLN2)
    p2 = np.where(j + 127 > 0, np.ldexp(1.0, j.astype(np.int64)), 0.0)
    return f, p2


def j6(s, c=J6, r0=R0):
    f, p2 = front(s)
    r = np.full_like(f, r0)
    for k in c:
        r = fma32(r, f, k)
    r = fma32(r, f, f32(1))
    r = fma32(r, f, f32(1))
    return f32(np.float64(r) * p2)


def half(s, c=J6[:3], r0=R0):
    f, p2 = front(s)
    r = np.full_like(f, r0)
    for k in c:
        r = fma32(r, f, k)
    r = f32(np.float64(r) * np.float64(f))  # MUL
    r = f32(np.float64(r) + 0.5)  # ADDI 0.5
    r = fma32(r, f, f32(1))
    r = fma32(r, f, f32(1))
    return f32(np.float64(r) * p2)


def fit_fixed_half(r0=R0):
    """minimax rel err of 1 + f + 0.5 f^2 + c3 f^3 + c4 f^4 + c5 f^5 + r0 f^6 over |f| <= ln2/2 (+margin)"""
    Lr = np.log(2.0) / 2 * 1.0005
    f = np.linspace(-Lr, Lr, 8001)
    ef = np.exp(f)
    A = np.stack([f**k / ef for k in (3, 4, 5)], 1)
    b = (ef - 1 - f - 0.5 * f**2 - np.float64(r0) * f**6) / ef
    A_ub = np.vstack([np.hstack([A, -np.ones((len(f), 1))]), np.hstack([-A, -np.ones((len(f), 1))])])
    res = linprog([0, 0, 0, 1], A_ub=A_ub, b_ub=np.concatenate([b, -b]), bounds=[(None, None)] * 4, method="highs")
    c3, c4, c5 = res.x[:3]
    return [f32(c5), f32(c4), f32(c3)], res.x[3]


def stats(name, s, y):
    ref = np.exp(np.float64(s) * np.float64(SCALE))
    xs = np.float64(f32(s) * SCALE)
    refx = np.exp(xs)
    out = {}
    for tag, r in (("true", ref), ("fp32arg", refx)):
        m = r > 1e-6
        out[tag] = (np.abs(np.float64(y[m]) - r[m]) / r[m]).max()
    m = refx > 1e-6
    out["mean"] = ((np.float64(y[m]) - refx[m]) / refx[m]).mean()
    print(
        f"{name:12s} maxrel_true>1e-6 {out['true']:.3e}  maxrel_fp32arg>1e-6 {out['fp32arg']:.3e}  mean {out['mean']:.2e}"
    )


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    s = np.concatenate([-rng.uniform(0, 30 / SCALE, 400000), -np.logspace(-8, 1.2, 50000) / SCALE, [0.0]]).astype(f32)
    stats("j6", s, j6(s))
    stats("half_juffa", s, half(s))
    c, e = fit_fixed_half()
    print("refit (c5,c4,c3)", [f"{float(v):.9e} 0x{v.view(np.uint32):08X}" for v in c], "poly err", e)
    stats("half_refit", s, half(s, c))
    # fp16-representable R0 check
    print("R0 fp16 exact:", np.float16(R0) == R0, float(np.float16(R0)), float(R0))


def bf16_candidates(v):
    u = np.array([v], f32).view(np.uint32)[0]
    lo = np.array([u & 0xFFFF0000], np.uint32).view(f32)[0]
    hi = np.array([(u & 0xFFFF0000) + 0x10000], np.uint32).view(f32)[0]
    return lo, hi


def j6_muli(s, lb):
    """t = fl(a * bf16 L) (SFPMULI); the rest as j6"""
    x = f32(f32(s) * SCALE)
    t = f32(np.float64(f32(s)) * np.float64(lb))
    j = np.clip(np.rint(np.float64(t)), -127, 127)
    f = fma32(j, NLN2, x)
    f = np.maximum(f, NLN2)
    p2 = np.where(j + 127 > 0, np.ldexp(1.0, j.astype(np.int64)), 0.0)
    r = np.full_like(f, R0)
    for k in J6:
        r = fma32(r, f, k)
    r = fma32(r, f, f32(1))
    r = fma32(r, f, f32(1))
    return f32(np.float64(r) * p2), np.abs(f).max()


if __name__ == "__main__":
    s2 = np.concatenate([s, -rng.uniform(0, 88.7 / SCALE, 400000).astype(f32)])
    for lb in bf16_candidates(L):
        y, fm = j6_muli(s, lb)
        print(f"muli L~{float(lb):.7f} (0x{np.array([lb]).view(np.uint32)[0] >> 16:04X}) max|f| {fm:.4f}", end=" ")
        stats("", s, y)
        y2, fm2 = j6_muli(s2, lb)
        print("   wide range max|f|", fm2)
