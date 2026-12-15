# Task 1927: the rows table and RULE.txt judged on it. Reads <clips>/measures.jsonl (rows1927.py),
# <clips>/first_frames.jsonl (detail = share of the start picture's Laplacian variance at frame 0) and
# <clips>/export.log (the kernel check); writes <clips>/table.json and prints the table as text.
# Second-generation rows of task 1923 (arm a, seeds 42 and 44, re-exported frames) are set beside from its hand-off.
#   table1927.py <clips folder>
import json
import os
import sys

D = sys.argv[1]
SEEDS = (42, 43, 44)
VARS = (("u00", "none"), ("u25", "unsharp 0.25"), ("k25", "kernel 0.25"), ("k15", "kernel 0.15"), ("k10", "kernel 0.10"))
MEAS = (("S", "S wall"), ("F", "F"), ("F23", "F23"), ("S_knit", "knit"), ("S_mouth", "mouth"), ("detail", "detail"))
# task 1923, second generation, arm a, seeds 42 / 44: wall S, F, knit S, detail at frame 0
G2 = {
    "none": ((0.100, 0.111), (0.061, 0.069), (0.960, 0.741), (0.801, 0.819)),
    "unsharp 0.25": ((0.134, 0.155), (0.0695, 0.079), (1.131, 0.885), (1.049, 1.075)),
    "unsharp 0.10": ((0.134, 0.149), (0.069, 0.079), (1.037, 0.805), (0.893, 0.915)),
    "kernel 0.25": ((0.0975, 0.117), (0.061, 0.070), (1.125, 0.882), (1.012, 1.036)),
    "kernel 0.10": ((0.101, 0.111), (0.061, 0.069), (1.019, 0.794), (0.844, 0.863)),
}

rows = {}
for line in open(os.path.join(D, "measures.jsonl")):
    r = json.loads(line)
    rows[(r["arm"], r["seed"], r["variant"])] = r
for line in open(os.path.join(D, "first_frames.jsonl")):
    r = json.loads(line)
    a, s, v = os.path.basename(r["clip"])[:-4].split("-")
    rows[(a, int(s[1:]), v)]["detail"] = r["soft"]["0"]
assert len(rows) == 30, len(rows)

table, text = {}, []
for arm, what in (("a", "a: 3 small + 1 full, Euler (fast as served)"), ("b", "b: 3 small + 1 full, LCM in both stages")):
    text.append(f"arm {what}; the card's recipe is 8 small + 3 full with its refine sampler and no export sharpen")
    text.append("export filter after hqdn3d | " + " | ".join(f"{n} 42/43/44 (mean)" for _, n in MEAS))
    for v, name in VARS:
        cells = []
        for k, _ in MEAS:
            x = [rows[(arm, s, v)][k] for s in SEEDS]
            table.setdefault(arm, {}).setdefault(v, {})[k] = [round(t, 4) for t in x] + [round(sum(x) / 3, 4)]
            cells.append("/".join(f"{t:.3f}" for t in x) + f" ({sum(x) / 3:.3f})")
        text.append(f"{name} | " + " | ".join(cells))
    text.append("")

verdict = {}
for arm in ("a", "b"):
    t = table[arm]
    ctl = [t["u25"]["S"][i] > 1.10 * t["u00"]["S"][i] for i in range(3)]
    verdict[arm] = {"control_u25_over_1.10x_none": ctl, "control_holds": all(ctl), "S_ratio_u25": [round(t["u25"]["S"][i] / t["u00"]["S"][i], 3) for i in range(3)]}
    for v in ("k25", "k15", "k10"):
        s_ok = [t[v]["S"][i] <= 1.10 * t["u00"]["S"][i] for i in range(3)]
        d_ok = [t[v]["detail"][i] >= t["u00"]["detail"][i] for i in range(3)]
        f_up = [SEEDS[i] for i in range(3) if t[v]["F"][i] > 1.03 * t["u00"]["F"][i]]
        miss = [f"seed {SEEDS[i]}: " + ", ".join(n for n, ok in (("wall S", s_ok[i]), ("detail", d_ok[i])) if not ok) for i in range(3) if not (s_ok[i] and d_ok[i])]
        verdict[arm][v] = {
            "S_ratio": [round(t[v]["S"][i] / t["u00"]["S"][i], 3) for i in range(3)],
            "detail_minus_none": [round(t[v]["detail"][i] - t["u00"]["detail"][i], 3) for i in range(3)],
            "F_ratio": [round(t[v]["F"][i] / t["u00"]["F"][i], 3) for i in range(3)],
            "F_over_3pct_on_seeds": f_up,
            "confirms": (not miss) if all(ctl) else None,
            "misses": miss,
        }
        text.append(f"rule, arm {arm}, {v}: " + ("no verdict (the control does not hold)" if not all(ctl) else "confirms" if not miss else "not confirmed: " + "; ".join(miss)) + f"; S x none {verdict[arm][v]['S_ratio']}, detail - none {verdict[arm][v]['detail_minus_none']}, F x none {verdict[arm][v]['F_ratio']}")
    text.append(f"control, arm {arm}: unsharp 0.25 wall S x none {verdict[arm]['S_ratio_u25']}: " + ("holds" if all(ctl) else "does not hold"))

kcheck = None
for line in open(os.path.join(D, "export.log")):
    if line.startswith("T1927 KCHECK "):
        kcheck = json.loads(line[len("T1927 KCHECK ") :])
text.append("")
text.append("task 1923, second generation (arm a, seeds 42 / 44): filter | S wall | F | knit | detail")
for n, (s, f, k, d) in G2.items():
    text.append(f"{n} | {s[0]:.3f} / {s[1]:.3f} | {f[0]:.3f} / {f[1]:.3f} | {k[0]:.3f} / {k[1]:.3f} | {d[0]:.3f} / {d[1]:.3f}")
if kcheck:
    text.append("")
    text.append(f"kernel check (frame {kcheck['frame']} of {kcheck['clip']}, after hqdn3d, interior pixels):")
    for v, r in kcheck["rows"].items():
        text.append(f"{v}: " + json.dumps({k: x for k, x in r.items() if k not in ("weights", "filter")}))
out = {"table": table, "verdict": verdict, "kcheck": kcheck, "g2_task1923": G2, "text": text}
with open(os.path.join(D, "table.json.tmp"), "w") as f:
    json.dump(out, f, indent=1)
os.replace(os.path.join(D, "table.json.tmp"), os.path.join(D, "table.json"))
print("\n".join(text))
