# compare.py <ref.pt> <other.pt>: PCC / equality of p1d_attn layer-test dumps (out, window regions / tails, snapshots, feeds)
import sys

import torch

a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
for k in sorted(set(a) | set(b)):
    if k not in a or k not in b:
        print(f"{k}: only in {'ref' if k in a else 'other'}")
        continue
    x, y = a[k], b[k]
    if x.shape != y.shape:
        print(f"{k}: shape {tuple(x.shape)} vs {tuple(y.shape)}")
        continue
    eq = torch.equal(x, y)
    xf, yf = x.double().flatten(), y.double().flatten()
    pcc = float(torch.corrcoef(torch.stack([xf, yf]))[0, 1]) if xf.std() > 0 and yf.std() > 0 else float("nan")
    print(f"{k}: shape {tuple(x.shape)} bit_identical {eq} pcc {pcc:.7f} max_abs {float((xf - yf).abs().max()):.4g}")
