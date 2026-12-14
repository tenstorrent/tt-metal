import sys, numpy as np, torch
import log_model as L
L.C1 = 0x3F350000
import eval_coeffs as E
C = [-0.4999999403953552, 0.3333381712436676, -0.25001582503318787, 0.19970703125, -0.165771484375, 0.148193359375, -0.1422119140625, 0.089111328125]
if len(sys.argv) > 1: C = [float(v) for v in sys.argv[1:]]
qc = [int(L.f2b(np.float32(x))) for x in C]
h = np.arange(0x0400, 0x7C00, dtype=np.uint16)
xb = torch.tensor(h.view(np.float16).astype(np.float32)).numpy().view(np.uint32)
y = L.log_fp32(xb, qc)
d = np.abs(L.ulp_rank(E.gold(xb, False)) - L.ulp_rank(y))
print("fp16 inputs: max", d.max(), "n>1", np.count_nonzero(d > 1))
for i in np.argsort(-d)[:5]: print(hex(h[i]), float(L.b2f(xb[i])), d[i])
