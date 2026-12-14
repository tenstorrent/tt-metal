"""32-bit Dest log, split 0x3F350000 (one SFPLOADI): refit Q of degree 7 (c0, c1 FP32, c2.. fp16) and check."""
import sys, numpy as np, torch
import log_model as L
SPLIT = int(sys.argv[3], 16) if len(sys.argv) > 3 else 0x3F350000
L.C1 = SPLIT
s = float(L.b2f(np.uint32(SPLIT)))
L.LO, L.HI = s - 1.0, 2 * s - 1.0
import refit
refit.xs = np.array([0.5 * (L.LO + L.HI) + 0.5 * (L.HI - L.LO) * np.cos(np.pi * (k + 0.5) / refit.N) for k in range(refit.N)])
refit.ys = np.array([float(L.q_exact(x)) for x in refit.xs])
import eval_coeffs as E
deg, n16 = int(sys.argv[1]), int(sys.argv[2])
c, e = refit.design(deg, n16)
print(deg, n16, hex(SPLIT), "fit %.2e" % e, [repr(float(v)) for v in c])
for l in E.report(c): print("  ", l)
