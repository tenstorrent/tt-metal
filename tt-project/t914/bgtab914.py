#!/usr/bin/env python3
"""t914: background-stability rows (tt-project/t990/bgstab.py) per arm and cell, the arm against the default decode
of the same latents. Reads /home/smarton/fasth3/data/t914/bg/rows.jsonl (label <arm>_<cell>_s<n>); prints per clip
the default's and the arm's swim_mean (px a frame) and their ratio, and per cell the mean and worst ratio beside
the default's own spread over the cell's seeds (max / min of its swim_mean). Writes bg/bgtab.json. Model-free."""
import json, re, sys

B = "/home/smarton/fasth3/data/t914/bg"
rows = {}
for line in open(f"{B}/rows.jsonl"):
    r = json.loads(line)
    m = re.fullmatch(r"(o32|lofi|both)_(eros10|eros6|hf10|hf6)_s(\d+)", r["label"])
    if m and r.get("valid"):
        rows[(m.group(1), m.group(2), int(m.group(3)))] = r
out = []
for arm in ("o32", "lofi", "both"):
    for cell in ("eros10", "eros6", "hf10", "hf6"):
        seeds = sorted(s for (a, c, s) in rows if a == arm and c == cell)
        if not seeds:
            continue
        d = [rows[(arm, cell, s)]["dense"] for s in seeds]
        a = [rows[(arm, cell, s)]["arm"] for s in seeds]
        ratio = [y["swim_mean"] / x["swim_mean"] for x, y in zip(d, a)]
        p95 = [y["swim_p95"] / x["swim_p95"] for x, y in zip(d, a)]
        row = {"arm": arm, "cell": cell, "seeds": seeds, "default_swim": [x["swim_mean"] for x in d],
               "arm_swim": [y["swim_mean"] for y in a], "ratio": [round(x, 3) for x in ratio],
               "ratio_mean": round(sum(ratio) / len(ratio), 3), "ratio_worst": round(max(ratio), 3),
               "p95_ratio_worst": round(max(p95), 3), "cam_px": [x["cam_px"] for x in d],
               "stride": sorted({x["stride"] for x in d + a}),
               "default_spread": round(max(x["swim_mean"] for x in d) / min(x["swim_mean"] for x in d), 2),
               # outside: a seed of the arm swims more than the default's highest seed of the cell, by more than
               # the tool's own re-encode noise (1% at 12 frames apart, 8% at 4)
               "above_default_seeds": [round(y["swim_mean"], 4) for y in a
                                       if y["swim_mean"] > max(x["swim_mean"] for x in d) * (1.01 if y["stride"] == 12 else 1.08)]}
        out.append(row)
        print(f"{arm:5} {cell:7} default {row['default_swim']} arm {row['arm_swim']} ratio {row['ratio']} mean {row['ratio_mean']} "
              f"worst {row['ratio_worst']} p95 worst {row['p95_ratio_worst']} cam {row['cam_px']} stride {row['stride']} "
              f"default spread {row['default_spread']}x above every default seed: {row['above_default_seeds'] or 'none'}")
json.dump(out, open(f"{B}/bgtab.json", "w"), indent=1)
