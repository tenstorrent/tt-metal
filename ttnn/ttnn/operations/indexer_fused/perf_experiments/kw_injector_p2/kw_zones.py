"""Per-round [wk | wp] injector zones (KWP_ZONES) + A-side zones of one traced call, per chip.

usage: python3 kw_zones.py <profile_log_device.csv> [call index, default 2]"""
import sys

import pandas as pd

path = sys.argv[1]
call = int(sys.argv[2]) if len(sys.argv) > 2 else 2
df = pd.read_csv(path, skiprows=1, low_memory=False)
df.columns = [c.strip() for c in df.columns]
df["zone name"] = df["zone name"].str.strip()
df["type"] = df["type"].str.strip()
MHZ = 1350.0
for dev, d in df.groupby("PCIe slot"):
    traced = sorted(d[d["trace id counter"].notna()]["run host ID"].unique())
    runs = [r for r in traced if (d["run host ID"] == r).sum() > 100]
    x = d[d["run host ID"] == runs[call]]
    k = x[x["zone name"].str.endswith("-KERNEL")]
    t0 = k[k["type"] == "ZONE_START"]["time[cycles since reset]"].min()
    tend = k[k["type"] == "ZONE_END"]["time[cycles since reset]"].max()
    akmm = x[(x["zone name"] == "a_kmm") & (x["type"] == "ZONE_END")]["time[cycles since reset]"]
    awmm = x[(x["zone name"] == "a_wmm") & (x["type"] == "ZONE_END")]["time[cycles since reset]"]
    print(
        f"dev{dev} span {(tend - t0) / MHZ:.2f} a_kmm_end_max {(akmm.max() - t0) / MHZ:.2f} a_wmm_end_max {(awmm.max() - t0) / MHZ:.2f}"
    )
    zz = x[x["zone name"].str.startswith(("kw_", "inj_"))]
    for (cx, cy), z in zz.groupby(["core_x", "core_y"]):
        seq = []
        stack = {}
        for _, r in z.sort_values("time[cycles since reset]").iterrows():
            n, t = r["zone name"], (r["time[cycles since reset]"] - t0) / MHZ
            if r["type"] == "ZONE_START":
                stack[n] = t
            elif n in stack:
                seq.append((stack.pop(n), t, n))
        seq.sort()
        line = " ".join(f"{n[3:] if n.startswith('kw_') else n}[{s:.2f}+{e - s:.2f}]" for s, e, n in seq)
        print(f"   sender ({cx},{cy}): {line}")
    rows = []
    for (zn, cx, cy), g in x[x["zone name"].isin(["kr_slot", "kr_rcv", "kr_hid"])].groupby(
        ["zone name", "core_x", "core_y"]
    ):
        s = g[g["type"] == "ZONE_START"]["time[cycles since reset]"].to_numpy()
        e = g[g["type"] == "ZONE_END"]["time[cycles since reset]"].to_numpy()
        for i in range(min(len(s), len(e))):
            rows.append((zn, cx, cy, i, (s[i] - t0) / MHZ, (e[i] - t0) / MHZ))
    if rows:
        r = pd.DataFrame(rows, columns=["z", "x", "y", "round", "s", "e"])
        out = []
        for i in sorted(r["round"].unique()):
            q = r[r["round"] == i]
            parts = [f"r{i}"]
            rc = q[q["z"] == "kr_rcv"]
            if len(rc):
                parts.append(f"ack<={rc['s'].max():.2f} land<={rc['e'].max():.2f}")
            h = q[q["z"] == "kr_hid"]
            if len(h):
                parts.append(f"hid<={h['e'].max():.2f}")
            out.append(" ".join(parts))
        print("   recv: " + " | ".join(out))
