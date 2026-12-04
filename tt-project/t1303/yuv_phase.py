"""Task 1303: from the lossless rows (yuv_steps.jsonl), how much the last 3 frame pairs move beside the 12
pairs before them, and the same 3 pairs after each inner 17-frame seam, one line a distinct clip.
Usage: python -I yuv_phase.py <yuv_steps.jsonl>
"""
import json
import sys

import numpy as np

seen = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    st = np.array(r["steps"])
    key = (r["frames"], tuple(round(x, 4) for x in r["last4"]), round(r["median"], 4))
    if key in seen:
        seen[key]["also"].append(r["label"])
        continue
    n = r["frames"]
    end = float(st[-3:].mean() / st[-16:-4].mean())
    inner = []
    for k in range(17, n - 10, 17):  # frames k+1..k+4 sit where the last 4 frames sit in the last part
        if k - 13 < 0:
            continue
        inner.append(float(st[k + 1 : k + 4].mean() / st[k - 12 : k].mean()))
    seen[key] = {"label": r["label"], "also": [], "frames": n, "last4": r["last4"], "median": r["median"],
                 "ratio": min(r["last4"]) / r["median"], "end": end, "inner": float(np.median(inner)),
                 "inner_min": float(min(inner)), "frozen": r["frozen"], "low": r["under_bar_elsewhere"]}
for v in seen.values():
    print(f"{v['label']:44s} {v['frames']:3d} " + " ".join(f"{x:.3f}" for x in v["last4"]) +
          f" med {v['median']:.3f} min/med {v['ratio']:.2f} end {v['end']:.2f} inner {v['inner']:.2f} (min {v['inner_min']:.2f})"
          f" {'FROZEN' if v['frozen'] else 'not'} low {v['low']} also {len(v['also'])}")
ends = [v["end"] for v in seen.values()]
print("clips", len(seen), "end median", round(float(np.median(ends)), 2), "inner median",
      round(float(np.median([v["inner"] for v in seen.values()])), 2), "smallest min/med",
      round(min(v["ratio"] for v in seen.values()), 3))
