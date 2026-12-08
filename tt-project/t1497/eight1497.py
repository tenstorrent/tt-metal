"""Task 1497: where the 24 chips' extra attention time sits (read of a finished job's ops CSV).
Usage: eight1497.py <ops.csv> <first op id of the forward> [programs a forward=1125]"""
import sys
import pandas as pd

csv, first = sys.argv[1], int(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1125
d = pd.read_csv(csv)
d.columns = ["dev", "g", "ex", "cores", "c0", "c1", "ns", "dm", "pmin", "pmax", "pavg", "f2l", "br", "nc", "t0", "t1", "t2", "e0", "e1"]
d = d[(d.g >= first) & (d.g < first + n)].sort_values(["dev", "g"]).copy()
d["gap_before"] = d.c0 - d.groupby("dev").c1.shift(1)
d["gap_after"] = d.groupby("dev").c0.shift(-1) - d.c1
d["cyc"] = d.c1 - d.c0
med = d.groupby("g").ns.median()
att = med[med > 15e6].index
print("attention programs:", len(att), "cores:", sorted(d[d.g.isin(att)].cores.unique()))
E = [3, 7, 11, 15, 16, 20, 24, 28]
a = d[d.g.isin(att)]
nxt = d[d.g.isin(att + 1)]
prv = d[d.g.isin(att - 1)]
cols = ["ns", "pmin", "pmax", "pavg", "f2l", "br", "nc", "t0", "t1", "t2"]
s = a.groupby("dev")[cols].sum() / 1e6
s["cyc_M"] = a.groupby("dev").cyc.sum() / 1e6
s["gapb_M"] = a.groupby("dev").gap_before.sum() / 1e6
s["gapa_M"] = a.groupby("dev").gap_after.sum() / 1e6
s["next_ms"] = nxt.groupby("dev").ns.sum() / 1e6
s["prev_ms"] = prv.groupby("dev").ns.sum() / 1e6
s["prev_cyc_M"] = prv.groupby("dev").cyc.sum() / 1e6
s["rate"] = s.cyc_M / s.ns * 1e3
for c in ["br", "nc", "t0"]:
    s[c + "_cyc_M"] = s[c] * s.rate / 1e3
pd.set_option("display.width", 250)
g8, g24 = s[s.index.isin(E)], s[~s.index.isin(E)]
out = pd.DataFrame({"8 mean": g8.mean(), "8 min": g8.min(), "8 max": g8.max(), "24 mean": g24.mean(), "24 min": g24.min(), "24 max": g24.max()})
print(out.round(1).to_string())
# per program: are the 8 chips' cycle counts equal across chips, and how do the 24 vary
pc = a.pivot(index="g", columns="dev", values="cyc") / 1e6
print("per program M cycles: 8 chips mean %.2f, spread over chips (max-min) mean %.3f; 24 chips mean %.2f, spread mean %.2f"
      % (pc[E].values.mean(), (pc[E].max(axis=1) - pc[E].min(axis=1)).mean(),
         pc.drop(columns=E).values.mean(), (pc.drop(columns=E).max(axis=1) - pc.drop(columns=E).min(axis=1)).mean()))
x = (pc.drop(columns=E).mean(axis=1) / pc[E].mean(axis=1) - 1) * 100
print("24 over 8, %% by program: min %.1f p50 %.1f max %.1f; first 5: %s; last 5: %s" % (x.min(), x.median(), x.max(), x.head(5).round(1).tolist(), x.tail(5).round(1).tolist()))
print("names of prev/next op ids relative to attention: prev cores", sorted(prv.cores.unique()), "next cores", sorted(nxt.cores.unique()))
