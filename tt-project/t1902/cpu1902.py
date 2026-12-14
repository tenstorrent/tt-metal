"""Task 1902, CPU only: the one layer where the two shapes first differ (pre_block.proj, Linear 2048 -> 32).

Reads the saved device tensors of job 260 (p.norm3 and p.proj of both arms) and the layer's weights taken from the
safetensors on the box, runs x @ W.T + b in float64 and float32, and says which arm is nearer at the differing values.
Usage: cpu1902.py <dir with t/A, t/B, w>
"""
import json
import sys

import numpy as np
import torch

D = sys.argv[1]
ld = lambda p: torch.load(f"{D}/{p}", map_location="cpu")
an3, ap = ld("t/A/115-p.norm3.pt"), ld("t/A/116-p.proj.pt")
bn3, bp = ld("t/B/093-p.norm3.pt"), ld("t/B/094-p.proj.pt")
w = ld("w/pre_block_proj.pt")
W, b = w["pre_block.proj.weight"], w["pre_block.proj.bias"]


def sq(t):
    return t.reshape(-1, t.shape[-1]).float()


def bf16_exact(t):
    bits = t.numpy().view(np.uint32)
    return int(((bits & 0xFFFF) == 0).sum())


for ch in ("ch1", "ch0"):
    xa, xb = sq(an3[ch])[:76], sq(bn3[ch])
    pa, pb = sq(ap[ch])[:76], sq(bp[ch])
    r64 = (xb.double() @ W.double().T + b.double())
    r32 = (xb @ W.T + b)
    ea, eb, e32 = (pa.double() - r64).abs(), (pb.double() - r64).abs(), (r32.double() - r64).abs()
    row = {
        "kind": "cpu", "ch": ch, "input_rows_equal": bool(torch.equal(xa, xb)), "values": pa.numel(),
        "a_vs_b_differing": int((pa != pb).sum()),
        "err_to_fp64": {
            "A_fixed_604": {"max": float(ea.max()), "mean": float(ea.mean()), "over_1e-3": int((ea > 1e-3).sum())},
            "B_own_76": {"max": float(eb.max()), "mean": float(eb.mean()), "over_1e-3": int((eb > 1e-3).sum())},
            "torch_fp32": {"max": float(e32.max()), "mean": float(e32.mean())},
        },
        "bf16_exact_values": {"A": bf16_exact(pa), "B": bf16_exact(pb), "torch_fp32": bf16_exact(r32)},
        "A_equals_torch_fp32": int((pa == r32).sum()), "B_equals_torch_fp32": int((pb == r32).sum()),
    }
    print(json.dumps(row))
    for r, c in (pa != pb).nonzero().tolist():
        print(json.dumps({
            "kind": "cpu_value", "ch": ch, "row": r, "col": c, "A": float(pa[r, c]), "B": float(pb[r, c]),
            "fp64": float(r64[r, c]), "fp32": float(r32[r, c]), "A_err": float(ea[r, c]), "B_err": float(eb[r, c]),
            "nearer": "A" if ea[r, c] < eb[r, c] else "B" if eb[r, c] < ea[r, c] else "tie",
            "A_hex": pa[r, c].item().hex(), "B_hex": pb[r, c].item().hex(),
        }))
    # where are the largest errors of each arm, and is the error tied to a column
    for name, e in (("A", ea), ("B", eb)):
        top = torch.topk(e.flatten(), 6)
        print(json.dumps({"kind": "cpu_top", "ch": ch, "arm": name,
                          "top": [[int(i) // e.shape[1], int(i) % e.shape[1], round(float(v), 6)] for v, i in zip(top.values, top.indices)],
                          "cols_with_err_over_1e-3": sorted(set((e > 1e-3).nonzero()[:, 1].tolist()))[:40]}))
