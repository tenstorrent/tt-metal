import sys, numpy as np, torch
from refit import design
from eval_coeffs import bf, rnd, gold, pack_bf16
from log_model import log_fp32, f2b, b2f, ulp_rank, rne_bf16
for deg, n16 in ((2, 0), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3), (3, 4)):
    c, e = design(deg, n16); qc = [int(f2b(np.float32(x))) for x in c]
    y = log_fp32(bf, qc)
    d = np.abs(ulp_rank(gold(bf, True), 16) - ulp_rank(rne_bf16(y), 16))
    dt = np.abs(ulp_rank(gold(bf, True), 16) - ulp_rank(y >> 16, 16))
    yr = b2f(log_fp32(rnd, qc)).astype(np.float64); t = np.log(b2f(rnd).astype(np.float64))
    rel = (np.abs(yr - t) / np.abs(t)).max()
    print(deg, n16, "fit %.2e" % e, "bf16 RNE max", d.max(), "n", np.count_nonzero(d), "trunc max", dt.max(), "| fp32 rel %.2e" % rel, c)
