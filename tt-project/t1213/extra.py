#!/usr/bin/env python3
"""extra.py: reading aids added AFTER the result (not in RULE.txt, not judged), from work/cad.jsonl.
per group of 8 (n = 8g+1..8g+8): which place in the group has the smallest change, and how often the last two places
(n mod 8 = 7 and 0) are both under the group's median; eta2(p): share of the variance of log d (minus its running
mean over 9 frames) explained by n mod p, for p = 6..10 (a period-8 cadence makes eta2(8) stand out)."""
import json
import numpy as np
rows = [json.loads(l[4:]) for l in open("work/cad.jsonl")]
print("%-16s %-6s %-6s %-22s %-18s %s" % ("clip", "R", "0.8xm", "smallest place counts", "last two under med", "eta2 p=6..10"))
for r in rows:
    if r["name"].endswith(".x264"):
        continue
    d = np.array(r["d"]); n = np.arange(1, len(d) + 1)
    g = len(d) // 8
    blk = d[:g * 8].reshape(g, 8)                       # columns: n mod 8 = 1,2,...,7,0
    amin = np.bincount(blk.argmin(1), minlength=8)      # place 0..7 = n mod 8 of 1..7,0
    med = np.median(blk, 1, keepdims=True)
    last2 = int(((blk[:, 6:] < med).all(1)).sum())
    ld = np.log(np.maximum(d, 1e-3))
    run = np.array([ld[max(0, i - 4):i + 5].mean() for i in range(len(ld))])
    x = ld - run
    eta = []
    for p in range(6, 11):
        m = np.array([x[n % p == k].mean() for k in range(p)])
        eta.append(1 - ((x - m[n % p]) ** 2).sum() / ((x - x.mean()) ** 2).sum())
    print("%-16s %-6.3f %-6.3f %-22s %-18s %s" % (r["name"], r["R"], 0.8 * min(r["R7"], r["R9"]), " ".join(str(int(c)) for c in amin),
          "%d of %d" % (last2, g), " ".join("%.2f" % e for e in eta)))
print("smallest place counts: places are n mod 8 = 1 2 3 4 5 6 7 0")
