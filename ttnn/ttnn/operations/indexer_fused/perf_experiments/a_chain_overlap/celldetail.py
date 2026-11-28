"""All zones / markers of one cell on one chip (chip-local clock, us from that chip's first kernel start).
usage: celldetail.py csv call pcie_slot cell"""
import sys
import pandas as pd

MHZ = 1350.0
df = pd.read_csv(sys.argv[1], skiprows=1, low_memory=False)
df.columns = [c.strip() for c in df.columns]
for c in ("zone name", "type", "RISC processor type"):
    df[c] = df[c].astype(str).str.strip()
T = "time[cycles since reset]"
ci, dv, cell = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
d = df[df["PCIe slot"] == dv]
traced = sorted(d[d["trace id counter"].notna()]["run host ID"].unique())
runs = [r for r in traced if (d["run host ID"] == r).sum() > 100]
x = d[d["run host ID"] == runs[ci]]
t0 = x[x["zone name"].str.endswith("-KERNEL") & (x["type"] == "ZONE_START")][T].min()
ts = x[x["type"] == "TS_DATA"]
p = ts[ts["zone name"].isin(["x_post", "x_land"])]
xy = None
for v, cx, cy in zip(p["data"].astype("int64"), p["core_x"], p["core_y"]):
    if v >> 16 == cell:
        xy = (cx, cy)
c = x[(x["core_x"] == xy[0]) & (x["core_y"] == xy[1])]
ev = []
for (n, r), g in c[c["type"].isin(["ZONE_START", "ZONE_END"])].groupby(["zone name", "RISC processor type"]):
    st = g[g["type"] == "ZONE_START"][T].to_numpy()
    en = g[g["type"] == "ZONE_END"][T].to_numpy()
    for a, b in zip(st, en):
        ev.append(((a - t0) / MHZ, f"{r:8} {n:14} {(a - t0) / MHZ:7.2f} - {(b - t0) / MHZ:7.2f}"))
for n, v, t, r in zip(
    c[c["type"] == "TS_DATA"]["zone name"],
    c[c["type"] == "TS_DATA"]["data"],
    c[c["type"] == "TS_DATA"][T],
    c[c["type"] == "TS_DATA"]["RISC processor type"],
):
    v = int(v)
    ev.append(((t - t0) / MHZ, f"{r:8} {n:14} {(t - t0) / MHZ:7.2f}  part {(v >> 8) & 0xff} dir {v & 0xff}"))
print(f"cell {cell} at {xy}")
for _, s in sorted(ev):
    print(s)
