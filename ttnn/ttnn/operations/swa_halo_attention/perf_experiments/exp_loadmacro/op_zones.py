"""usage: op_zones.py <report_dir> <comma variant order> <calls per variant>
The last len(order)*calls calls of the run are the perf calls (test_op_exp.py::test_perf). Per call: whole-op max over
chips, and the math-thread (TRISC_1) C-EXP zone: mean ns per zone instance and the max over cores of its per-core sum
(the critical cores run 3 blocks), plus SWA-COMPUTE max. Per variant: median over calls 2..n (call 1 = program load)."""
import glob
import sys

import pandas as pd

rep, order, n = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
ops = pd.read_csv(glob.glob(f"{rep}/ops_perf_results*.csv")[0])
ops = ops[ops["OP CODE"].str.contains("Generic", na=False)].reset_index(drop=True)
nd = ops["DEVICE ID"].nunique()
ops["call"] = ops.index // nd
mx = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].max().tolist()
dev = pd.read_csv(f"{rep}/profile_log_device.csv", skiprows=1, skipinitialspace=True)
dev.columns = [c.strip() for c in dev.columns]
dev["call"] = dev["run host ID"] // 1024  # run host ID = call * 1024 + device
runs = sorted(dev["call"].unique())
tot = len(order) * n
mx, runs = mx[-tot:], runs[-tot:]
key = ["PCIe slot", "core_x", "core_y", "RISC processor type", "zone name"]
rows = []
for ci, rid in enumerate(runs):
    d = dev[(dev["call"] == rid) & (dev["RISC processor type"] == "TRISC_1")]
    s = d[d["type"] == "ZONE_START"].copy()
    e = d[d["type"] == "ZONE_END"].copy()
    s["n"] = s.groupby(key).cumcount()
    e["n"] = e.groupby(key).cumcount()
    z = s.merge(e, on=key + ["n"], suffixes=("_s", "_e"))
    z["ns"] = (z["time[cycles since reset]_e"] - z["time[cycles since reset]_s"]) / 1.35
    ex = z[z["zone name"] == "C-EXP"]
    per_core = ex.groupby(["PCIe slot", "core_x", "core_y"])["ns"].sum()
    comp = z[z["zone name"] == "SWA-COMPUTE"].groupby(["PCIe slot", "core_x", "core_y"])["ns"].max()
    rows.append((ci, order[ci // n], ci % n, mx[ci], ex["ns"].mean(), ex["ns"].max(), per_core.max(), comp.max()))
df = pd.DataFrame(
    rows, columns=["call", "v", "i", "op_max", "cexp_mean", "cexp_max", "cexp_core_sum_max", "compute_max"]
)
print(df.round(0).to_string(index=False))
print("\nper variant, median of calls 2..n:")
print(
    df[df["i"] > 0]
    .groupby("v", sort=False)[["op_max", "cexp_mean", "cexp_max", "cexp_core_sum_max", "compute_max"]]
    .median()
    .round(0)
    .to_string()
)
