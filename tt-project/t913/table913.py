#!/usr/bin/env python3
"""t913: per-arm table from arms.jsonl. Median of the timed rows (wall and each profile part, ms), the saving against
`off`, and the frames comparison (identical, max abs difference, PSNR and differing share from the histogram).
Usage: table913.py <arms.jsonl>"""
import json
import math
import statistics
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
base = {}
for c, a in sorted({(r["chunks"], r["arm"]) for r in rows}, key=lambda k: (k[0], k[1] != "off", k[1])):
    mine = [r for r in rows if (r["chunks"], r["arm"]) == (c, a)]
    timed = [r for r in mine if r.get("timed")]
    parts = {"wall": [r["wall"] for r in timed]}
    for r in timed:
        for k, v in r.get("profile", {}).items():
            parts.setdefault(k, []).append(v)
    med = {k: round(1000 * statistics.median(v), 1) for k, v in parts.items() if v}
    if a == "off":
        base[c] = med
    out = {"chunks": c, "arm": a, "timed": len(timed), "ms": med}
    if c in base and a != "off":
        out["saved_ms"] = {k: round(base[c][k] - v, 1) for k, v in med.items() if k in base[c]}
    cmp = next((r for r in reversed(mine) if "identical" in r), None)
    if cmp:
        out.update(identical=cmp["identical"], maxdiff=cmp["maxdiff"])
        hist = cmp.get("diffhist")
        if hist:
            n = sum(hist)
            mse = sum(d * d * k for d, k in enumerate(hist)) / n
            out["psnr_db"] = round(10 * math.log10(255**2 / mse), 2) if mse else "inf"
            out["differing_share"] = round(1 - hist[0] / n, 6)
    out["load1"] = [r.get("load1") for r in timed]
    out["commit"] = sorted({str(r.get("commit")) for r in mine})
    print(json.dumps(out))
