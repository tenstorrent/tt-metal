#!/usr/bin/env python3
"""rule1876.py TABLE.json: apply RULE.txt of task 1876 to a table of cmpsub1876.py (video rows, ratio = ours / ctl)."""
import json
import re
import sys

doc = json.load(open(sys.argv[1]))
pts = doc["points"]
blocks = sorted(k for k in pts if re.fullmatch(r"block\d\d", k) and "ours_over_bf16" in pts[k].get("video", {}))
ratio = {k: pts[k]["video"]["ours_over_bf16"] for k in blocks}
b0 = pts.get("block00", {}).get("video", {})
fed = b0.get("fed_over_bf16")
b0_ratio, b0_arm = (fed, "fed arm") if fed is not None else (b0.get("ours_over_bf16"), "same noise arm")
first30 = [k for k in blocks if int(k[5:]) <= 29]
ge2 = [k for k in first30 if ratio[k] >= 2.0]
le13 = [k for k in blocks if ratio[k] <= 1.3]
out = {
    "table": sys.argv[1],
    "blocks_with_all_three_arms": len(blocks), "last_block": blocks[-1] if blocks else None,
    "block0_arm": b0_arm, "block0_ratio": b0_ratio,
    "block0_fed_vs_fp32_pct": b0.get("fed_vs_fp32", {}).get("rel"), "block0_ours_vs_fp32_pct": b0.get("ours_vs_fp32", {}).get("rel"),
    "block0_bf16_vs_fp32_pct": b0.get("bf16_vs_fp32", {}).get("rel"),
    "blocks_0_29_read": len(first30), "blocks_0_29_ratio_ge_2": len(ge2),
    "all_blocks_ratio_le_1.3": len(le13),
    "ratio_min": min(ratio.values()) if ratio else None, "ratio_max": max(ratio.values()) if ratio else None,
    "ratio_by_block": {k: round(v, 2) for k, v in ratio.items()},
}
same = b0_ratio is not None and b0_ratio > 2.0 and len(ge2) > 15  # more than half of the 30 blocks 0..29
not_same = b0_ratio is not None and b0_ratio <= 1.3 and len(blocks) > 0 and len(le13) >= 0.8 * len(blocks)
if same:
    verdict = "same as Flash"
elif not_same:
    verdict = "not the same"
else:
    verdict = "unclear"
out["verdict"] = verdict
out["verdict_final"] = bool(same or (len(first30) == 30 and len(blocks) == 50))
print(json.dumps(out))
