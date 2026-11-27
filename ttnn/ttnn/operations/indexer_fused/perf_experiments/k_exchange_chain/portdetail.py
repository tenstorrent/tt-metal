"""Per-port event detail of one chip (raw chip clock, us from the chip's first kernel start): writer posts of the
cells the port serves, port-reader pulls, port-sender sends. usage: portdetail.py csv call pcie_slot"""
import sys
import pandas as pd

MHZ = 1350.0
AH = 7
df = pd.read_csv(sys.argv[1], skiprows=1, low_memory=False)
df.columns = [c.strip() for c in df.columns]
for c in ("zone name", "type", "RISC processor type"):
    df[c] = df[c].astype(str).str.strip()
T = "time[cycles since reset]"
ci, dv = int(sys.argv[2]), int(sys.argv[3])
d = df[df["PCIe slot"] == dv]
traced = sorted(d[d["trace id counter"].notna()]["run host ID"].unique())
runs = [r for r in traced if (d["run host ID"] == r).sum() > 100]
x = d[d["run host ID"] == runs[ci]]
t0 = x[x["zone name"].str.endswith("-KERNEL") & (x["type"] == "ZONE_START")][T].min()
us = lambda t: (t - t0) / MHZ
ts = x[x["type"] == "TS_DATA"]


def cell_of(xx, yy):
    lx = xx - 1 if xx <= 7 else xx - 3
    return (lx - 8) * AH + (yy - 3)


ev = []
for v, t in zip(ts[ts["zone name"] == "x_post"]["data"], ts[ts["zone name"] == "x_post"][T]):
    v = int(v)
    ev.append((us(t), f"post c{v >> 16} {'kw'[(v >> 8) & 1]}{'FB'[v & 1]}", "W"))
for name in ("x_pull", "x_send"):
    s = ts[ts["zone name"] == name]
    for v, t, px in zip(s["data"], s[T], s["core_x"]):
        v = int(v)
        c = cell_of((v >> 40) & 0xFF, (v >> 32) & 0xFF)
        extra = f"{'kw'[(v & 0xFFFFFFFF) <= 4096]}" if name == "x_send" else f"k{v & 0xFF}"
        ev.append((us(t), f"{name[2:]} c{c} {extra}", f"P{px}"))
z = x[x["zone name"].isin(["p_pull", "p_pkt"])]
for (n, px), g in z.groupby(["zone name", "core_x"]):
    st = g[g["type"] == "ZONE_START"][T].to_numpy()
    en = g[g["type"] == "ZONE_END"][T].to_numpy()
    for a, b in zip(st, en):
        ev.append((us(a), f"{n} [{us(a):.2f}-{us(b):.2f}]", f"P{px}"))
for t, s, w in sorted(ev):
    if t < 14:
        print(f"{t:7.2f} {w:4} {s}")
