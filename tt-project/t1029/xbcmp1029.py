"""t1029: one block's output of the torch reference from two hosts (ref1029.py REF_SUB files: every 16th token).

python xbcmp1029.py <exabox sub.pt> <blx04 sub.pt>  ->  one JSON line; exit 0 when they are the same computation
(PCC >= 0.99999 and max abs difference <= 2% of the output's rms: thread count and attention row chunks differ
between the hosts, so fp32 sums differ in their last bits), 1 when not.
"""
import json
import sys

import torch

a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2])
x, y = a["sub"].double().flatten(), b["sub"].double().flatten()
out = {"block": a["block"], "same_block": a["block"] == b["block"] and tuple(a["shape"]) == tuple(b["shape"])}
if out["same_block"] and x.numel() == y.numel():
    d = (x - y).abs()
    rms = y.pow(2).mean().sqrt().item()
    out.update(
        elements=x.numel(),
        max_abs=d.max().item(),
        mean_abs=d.mean().item(),
        rms_blx04=rms,
        rms_exabox=x.pow(2).mean().sqrt().item(),
        max_abs_over_rms=d.max().item() / rms,
        pcc=torch.corrcoef(torch.stack([x, y]))[0, 1].item(),
    )
    out["same"] = out["pcc"] >= 0.99999 and out["max_abs_over_rms"] <= 0.02
else:
    out["same"] = False
print(json.dumps(out))
sys.exit(0 if out["same"] else 1)
