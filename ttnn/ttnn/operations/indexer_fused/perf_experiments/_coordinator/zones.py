"""Per-chip zone summary of one traced indexer_fused call from generated/profiler/.logs/profile_log_device.csv.

usage: python3 zones.py [call index among the traced calls, default 2] [csv]
Times in us relative to the device's first kernel start of that call (FREQ 1350 MHz)."""
import sys

import pandas as pd

call = int(sys.argv[1]) if len(sys.argv) > 1 else 2
path = sys.argv[2] if len(sys.argv) > 2 else "generated/profiler/.logs/profile_log_device.csv"
df = pd.read_csv(path, skiprows=1, low_memory=False)
df.columns = [c.strip() for c in df.columns]
df["zone name"] = df["zone name"].str.strip()
df["type"] = df["type"].str.strip()
MHZ = 1350.0
for dev, d in df.groupby("PCIe slot"):
    traced = sorted(d[d["trace id counter"].notna()]["run host ID"].unique())
    runs = [r for r in traced if (d["run host ID"] == r).sum() > 100]
    run = runs[call]
    x = d[d["run host ID"] == run]
    kstart = x[x["zone name"].str.endswith("-KERNEL") & (x["type"] == "ZONE_START")]["time[cycles since reset]"]
    kend = x[x["zone name"].str.endswith("-KERNEL") & (x["type"] == "ZONE_END")]["time[cycles since reset]"]
    t0 = kstart.min()
    print(f"== device {dev} run {run}: kernel span {(kend.max() - t0) / MHZ:.2f} us, t0 {t0}")
    rows = []
    for (zone, cx, cy, risc), z in x.groupby(["zone name", "core_x", "core_y", "RISC processor type"]):
        if zone.endswith("-FW"):
            continue
        s = z[z["type"] == "ZONE_START"]["time[cycles since reset]"].to_numpy()
        e = z[z["type"] == "ZONE_END"]["time[cycles since reset]"].to_numpy()
        n = min(len(s), len(e))
        for i in range(n):
            rows.append((zone, risc, cx, cy, (s[i] - t0) / MHZ, (e[i] - t0) / MHZ))
    r = pd.DataFrame(rows, columns=["zone", "risc", "x", "y", "start", "end"])
    r["dur"] = r["end"] - r["start"]
    g = r.groupby(["zone", "risc"]).agg(
        n=("dur", "size"),
        start_min=("start", "min"),
        start_max=("start", "max"),
        end_min=("end", "min"),
        end_med=("end", "median"),
        end_max=("end", "max"),
        dur_med=("dur", "median"),
        dur_max=("dur", "max"),
    )
    print(g.sort_values("end_max").round(2).to_string())
