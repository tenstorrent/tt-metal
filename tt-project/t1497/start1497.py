"""Task 1497: when each chip starts and ends each attention program, on a per-chip time line built from
the forward's first program (ns of each program plus the gaps before it, gaps in cycles at the rate of the
row before). The chips' first-program starts are taken as one moment (not measured): only the change of the
offsets along the forward is a finding.
Usage: start1497.py <ops.csv> <first op id of the forward> [programs a forward=1125]"""
import sys
import numpy as np
import pandas as pd

csv, first = sys.argv[1], int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1125
d = pd.read_csv(csv, usecols=[0, 1, 4, 5, 6])
d.columns = ["dev", "g", "c0", "c1", "ns"]
d = d[(d.g >= first) & (d.g < first + n)].sort_values(["dev", "g"]).copy()
d["rate"] = (d.c1 - d.c0) / d.ns
d["gap_ns"] = ((d.c0 - d.groupby("dev").c1.shift(1)) / d.groupby("dev").rate.shift(1)).fillna(0)
d["t0"] = d.groupby("dev").apply(lambda x: (x.ns + x.gap_ns).cumsum() - x.ns).reset_index(level=0, drop=True) / 1e6
d["t1"] = d.t0 + d.ns / 1e6
med = d.groupby("g").ns.median()
att = list(med[med > 15e6].index)
ROWS = [[0, 1, 2, 3, 27, 26, 25, 24], [4, 5, 6, 7, 31, 30, 29, 28], [12, 13, 14, 15, 23, 22, 21, 20], [8, 9, 10, 11, 19, 18, 17, 16]]
col = {c: i for r in ROWS for i, c in enumerate(r)}
d["col"] = d.dev.map(col)
a = d[d.g.isin(att)]
print("forward end on the time line, ms: min %.2f max %.2f over chips" % (d.groupby("dev").t1.max().min(), d.groupby("dev").t1.max().max()))
s0 = a.pivot(index="g", columns="dev", values="t0")
s1 = a.pivot(index="g", columns="dev", values="t1")
E = [3, 7, 11, 15, 16, 20, 24, 28]
O = [c for c in s0.columns if c not in E]
print("block: start of the 8 minus start of the 24 (ms) | end of the 8 minus end of the 24 | start chips 15,20 minus the other 6 of the 8 | end 15,20 minus the other 6")
for k in [0, 1, 2, 3, 4, 6, 9, 14, 23, 34, 46]:
    g = att[k]
    S = [15, 20]; R = [c for c in E if c not in S]
    print("%2d: %6.2f | %6.2f | %6.2f | %6.2f" % (k + 1, s0.loc[g, E].mean() - s0.loc[g, O].mean(), s1.loc[g, E].mean() - s1.loc[g, O].mean(),
          s0.loc[g, S].mean() - s0.loc[g, R].mean(), s1.loc[g, S].mean() - s1.loc[g, R].mean()))
m0 = (s0.sub(s0[O].mean(axis=1), axis=0)).iloc[5:].mean()
m1 = (s1.sub(s1[O].mean(axis=1), axis=0)).iloc[5:].mean()
bc0 = m0.groupby(col).mean().round(2).tolist(); bc1 = m1.groupby(col).mean().round(2).tolist()
print("blocks 6-47, mean offset to the 24's mean, by column 0-7: start", bc0, "| end", bc1)
print("same by chip, start:", {int(c): round(float(v), 2) for c, v in m0.items() if c in E})
print("same by chip, end:  ", {int(c): round(float(v), 2) for c, v in m1.items() if c in E})
