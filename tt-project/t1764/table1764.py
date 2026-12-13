#!/usr/bin/env python3
"""task 1764: the v1.2-against-v1.3 detail and hiss tables from the DETAIL and HISS lines of a reads log
(detail1764.py's own table print stopped on a format error on the lane; the per-clip lines are whole).
Usage: table1764.py <reads log> [frames, default 8,24,120]"""
import json
import sys

import numpy as np

FR = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "8,24,120").split(",")]
det, his = {}, {}
for ln in open(sys.argv[1]):
    if ln.startswith("DETAIL "):
        r = json.loads(ln[7:])
        det[r["clip"]] = {int(k): v for k, v in r["f"].items()}
    elif ln.startswith("HISS "):
        r = json.loads(ln[5:])
        his[r["clip"]] = r

print("HISS clip | above 8 kHz %% v1.3 v1.2 | above 4 kHz %% v1.3 v1.2 | rms dBFS v1.3 v1.2 | peak dBFS v1.3 v1.2")
for n in sorted(his):
    if "v13" not in n or n.replace("v13", "v12") not in his:
        continue
    a, b = his[n], his[n.replace("v13", "v12")]
    print("HISS %s | %.2f %.2f | %.2f %.2f | %.1f %.1f | %.1f %.1f" % (
        n.split("-", 2)[-1], a["hf_above8k_pct"], b["hf_above8k_pct"], a["hf_above4k_pct"], b["hf_above4k_pct"],
        a["rms_dbfs"], b["rms_dbfs"], a["peak_dbfs"], b["peak_dbfs"]))

print("TABLE clip window | contrast v1.3 v1.2 | measure: v1.3 raw, v1.2 raw, v1.2/v1.3 raw %% | v1.3 matched, "
      "v1.2 matched, v1.2/v1.3 matched %%   (mean of frames %s; ratios to the start picture's window)" % FR)
agg = {}
for n in sorted(det):
    t = n.replace("v13", "v12")
    if "v13" not in n or t not in det:
        continue
    r3, r2 = det[n], det[t]
    fs = [i for i in FR if i in r3 and i in r2]
    for k in ("subject", "still", "frame"):
        def mean(r, m):
            return float(np.mean([r[i][k][m] for i in fs]))
        line = "TABLE %s %-7s | c %.3f %.3f |" % (n.split("-", 2)[-1], k, mean(r3, "c"), mean(r2, "c"))
        for m in ("hair", "edge", "lap"):
            x3, x2, m3, m2 = mean(r3, m), mean(r2, m), mean(r3, m + "_m"), mean(r2, m + "_m")
            line += " %s: %.2f %.2f %+.0f%% | %.2f %.2f %+.0f%% |" % (m, x3, x2, (x2 / x3 - 1) * 100, m3, m2,
                                                                      (m2 / m3 - 1) * 100)
            agg.setdefault((k, m), []).append(((x2 / x3 - 1) * 100, (m2 / m3 - 1) * 100))
        print(line)
        for i in fs:
            print("TABLEF %s %-7s f%-3d c %.3f %.3f dL %+.1f %+.1f | hair %.2f %.2f %+.0f%% | hair_m %.2f %.2f %+.0f%% | "
                  "edge %.2f %.2f %+.0f%% | edge_m %.2f %.2f %+.0f%%" % (
                      n.split("-", 2)[-1], k, i, r3[i][k]["c"], r2[i][k]["c"], r3[i][k]["dL"], r2[i][k]["dL"],
                      r3[i][k]["hair"], r2[i][k]["hair"], (r2[i][k]["hair"] / r3[i][k]["hair"] - 1) * 100,
                      r3[i][k]["hair_m"], r2[i][k]["hair_m"], (r2[i][k]["hair_m"] / r3[i][k]["hair_m"] - 1) * 100,
                      r3[i][k]["edge"], r2[i][k]["edge"], (r2[i][k]["edge"] / r3[i][k]["edge"] - 1) * 100,
                      r3[i][k]["edge_m"], r2[i][k]["edge_m"], (r2[i][k]["edge_m"] / r3[i][k]["edge_m"] - 1) * 100))
for (k, m), v in sorted(agg.items()):
    raw, mat = [x[0] for x in v], [x[1] for x in v]
    print("ALL %-7s %-4s v1.2/v1.3 raw %+.0f%% (%+.0f to %+.0f) | matched %+.0f%% (%+.0f to %+.0f) | clips %d" % (
        k, m, np.mean(raw), min(raw), max(raw), np.mean(mat), min(mat), max(mat), len(v)))
