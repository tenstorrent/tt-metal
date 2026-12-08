"""Compact summary of a --profile run of test_spf.py: whole-op ns (max over chips per call; median over calls 1..),
and per-phase compute zone ns per block (median core over the slowest chip's worker cores, TRISC_1 = math, summed
over the core's blocks / 3 blocks). usage: python3 summarize.py <report_dir> [label]"""
import sys, glob
import pandas as pd

rep = sys.argv[1]
label = sys.argv[2] if len(sys.argv) > 2 else ""
ops = pd.read_csv(glob.glob(f"{rep}/ops_perf_results*.csv")[0])
ops = ops[ops["OP CODE"].str.contains("Generic")].reset_index(drop=True)
ndev = ops["DEVICE ID"].nunique()
ops["call"] = ops.index // ndev
mx = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].max()
dev = pd.read_csv(f"{rep}/profile_log_device.csv", skiprows=1, skipinitialspace=True)
dev.columns = [c.strip() for c in dev.columns]
runs = sorted(dev["run host ID"].unique())
rows = []
for rid in runs[1:]:
    d = dev[(dev["run host ID"] == rid) & (dev["zone name"].str.startswith("C-"))]
    s = d[d["type"] == "ZONE_START"].copy()
    e = d[d["type"] == "ZONE_END"].copy()
    key = ["PCIe slot", "core_x", "core_y", "RISC processor type", "zone name"]
    s["n"] = s.groupby(key).cumcount()
    e["n"] = e.groupby(key).cumcount()
    z = s.merge(e, on=key + ["n"], suffixes=("_s", "_e"))
    z["ns"] = (z["time[cycles since reset]_e"] - z["time[cycles since reset]_s"]) / 1.35
    z = z[z["RISC processor type"].isin(["TRISC_0", "TRISC_1", "TRISC_2"])]
    pc = z.groupby(["PCIe slot", "zone name", "RISC processor type", "core_x", "core_y"])["ns"].sum().reset_index()
    cnt = (
        z[(z["zone name"] == "C-BLOCK") & (z["RISC processor type"] == "TRISC_1")]
        .groupby(["PCIe slot", "core_x", "core_y"])
        .size()
    )
    nb = cnt.max()
    full = set(cnt[cnt == nb].index)
    pc = pc[[k in full for k in zip(pc["PCIe slot"], pc["core_x"], pc["core_y"])]]
    agg = pc.groupby(["zone name", "RISC processor type"])["ns"].median() / nb  # median 3-block core, per block
    rows.append(agg)
a = pd.concat(rows, axis=1).median(axis=1).unstack()
print(f"[{label}] whole-op max-over-chips per call: {mx.tolist()}  median(calls 1..) = {mx.iloc[1:].median():.0f} ns")
print(f"[{label}] per-block zone ns (median over the 3-block cores, median over calls 1..):")
print(a.round(0).to_string())
