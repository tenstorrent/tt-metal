"""Task 1902, CPU only, second read of pre_block.proj: on which grid do the device values sit, and which rounding
of the inputs reproduces them. Usage: cpu1902b.py <dir with t/A, t/B, w>"""
import json
import sys

import numpy as np
import torch

D = sys.argv[1]
ld = lambda p: torch.load(f"{D}/{p}", map_location="cpu")
sq = lambda t: t.reshape(-1, t.shape[-1]).float()
an3, ap = ld("t/A/115-p.norm3.pt"), ld("t/A/116-p.proj.pt")
bn3, bp = ld("t/B/093-p.norm3.pt"), ld("t/B/094-p.proj.pt")
w = ld("w/pre_block_proj.pt")
W, b = w["pre_block.proj.weight"], w["pre_block.proj.bias"]


def tz(t):
    """histogram of trailing zero bits of the 23-bit mantissa (23 = mantissa all zero)"""
    m = t.contiguous().numpy().view(np.uint32) & 0x7FFFFF
    out = np.full(m.shape, 23)
    for k in range(22, -1, -1):
        out[(m & ((1 << (k + 1)) - 1) != 0) & (m & ((1 << k) - 1) == 0)] = k
    h = np.bincount(out.flatten(), minlength=24)
    return {"min": int(out.min()), "hist": {str(i): int(c) for i, c in enumerate(h) if c}}


for ch in ("ch1", "ch0"):
    xa, xb, pa, pb = sq(an3[ch])[:76], sq(bn3[ch]), sq(ap[ch])[:76], sq(bp[ch])
    print(json.dumps({"kind": "grid", "ch": ch, "p.norm3": tz(xb), "p.proj_A": tz(pa), "p.proj_B": tz(pb),
                      "p.norm3_tail_A": tz(sq(an3[ch])[76:])}))
    q = {"f32": lambda t: t, "f16": lambda t: t.half().float(), "bf16": lambda t: t.to(torch.bfloat16).float()}
    for xn, xq in q.items():
        for wn, wq in q.items():
            r = xq(xb).double() @ wq(W).double().T + b.double()
            for on, oq in q.items():
                ro = oq(r.float())
                print(json.dumps({"kind": "emul", "ch": ch, "x": xn, "w": wn, "out": on,
                                  "eq_A": int((ro == pa).sum()), "eq_B": int((ro == pb).sum()), "of": pa.numel(),
                                  "max_to_A": round(float((ro - pa).abs().max()), 6),
                                  "mean_to_A": round(float((ro - pa).abs().mean()), 7),
                                  "mean_to_B": round(float((ro - pb).abs().mean()), 7)}))
