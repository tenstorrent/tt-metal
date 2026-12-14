import numpy as np, torch, itertools
import log_model as L
L.C1 = 0x3F350000
import eval_coeffs as E
C = [-0.4999999403953552, 0.3333381712436676, -0.25001582503318787, 0.19970703125, -0.165771484375, 0.148193359375, -0.1422119140625, 0.089111328125]
qc0 = [int(L.f2b(np.float32(x))) for x in C]
h = np.arange(0x0400, 0x7C00, dtype=np.uint16)
fp16 = torch.tensor(h.view(np.float16).astype(np.float32)).numpy().view(np.uint32)
sets = {"fp16": fp16, "bf16": E.bf, "sweep32": E.sweep32}
golds = {k: L.ulp_rank(E.gold(v, False)) for k, v in sets.items()}
def score(qc, keys=sets):
    out = {}
    for k in keys:
        d = np.abs(golds[k] - L.ulp_rank(L.log_fp32(sets[k], qc)))
        out[k] = (int(d.max()), int(np.count_nonzero(d > 1)), float(d.mean()))
    return out
print(score(qc0))
best = []
for d0, d1, d2 in itertools.product(range(-2, 3), range(-12, 13, 2), range(-40, 41, 8)):
    qc = list(qc0); qc[0] += d0; qc[1] += d1; qc[2] += d2
    s = score(qc)
    if all(v[0] <= 1 for v in s.values()):
        best.append((sum(v[2] for v in s.values()), d0, d1, d2, s))
best.sort()
for b in best[:8]: print(b)
print(len(best))
gr = L.ulp_rank(E.gold(E.rnd, False))
for b in best[:12]:
    qc = list(qc0); qc[0] += b[1]; qc[1] += b[2]; qc[2] += b[3]
    d = np.abs(gr - L.ulp_rank(L.log_fp32(E.rnd, qc)))
    print(b[1:4], "rand max", d.max(), "n>1", np.count_nonzero(d > 1), [repr(float(L.b2f(np.uint32(v)))) for v in qc[:3]])
