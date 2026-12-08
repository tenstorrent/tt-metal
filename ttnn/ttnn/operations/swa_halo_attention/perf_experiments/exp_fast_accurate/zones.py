"""Per-call zone summary from a --profile report of test_op_exp.py::test_perf (device-only CSV, no OP CODE column).
usage: python3 zones.py <report_dir> <comma variant order> <calls per variant> [leading calls, default 1]
Prints per call: whole-op max / median over chips, and on the slowest chip the TRISC_1 (math) C-EXP zone: mean ns per
zone instance (one per [hb x 6] block) and the max over cores of the per-core summed C-EXP and SWA-COMPUTE."""
import sys, glob
import pandas as pd

rep, order, n = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
OFF = int(sys.argv[4]) if len(sys.argv) > 4 else 1  # leading calls before the first variant (measured: 1)
ops = pd.read_csv(glob.glob(f"{rep}/ops_perf_results*.csv")[0])
ops["call"] = (ops["GLOBAL CALL COUNT"] - 1) // 1024
mx = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].max()
md = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].median()
dev = pd.read_csv(f"{rep}/profile_log_device.csv", skiprows=1, skipinitialspace=True)
dev.columns = [c.strip() for c in dev.columns]
dev["call"] = (dev["run host ID"] - 1) // 1024
runs = sorted(dev["call"].unique())
FREQ = 1.35
key = ["PCIe slot", "core_x", "core_y", "RISC processor type", "zone name"]
rows = []
for ci, rid in enumerate(runs):
    d = dev[(dev["call"] == rid) & (dev["RISC processor type"] == "TRISC_1")]
    s = d[d["type"] == "ZONE_START"].copy()
    e = d[d["type"] == "ZONE_END"].copy()
    s["n"] = s.groupby(key).cumcount()
    e["n"] = e.groupby(key).cumcount()
    z = s.merge(e, on=key + ["n"], suffixes=("_s", "_e"))
    z["ns"] = (z["time[cycles since reset]_e"] - z["time[cycles since reset]_s"]) / FREQ
    ex = z[z["zone name"] == "C-EXP"]
    per_core = ex.groupby(["PCIe slot", "core_x", "core_y"])["ns"].sum()
    comp = z[z["zone name"] == "SWA-COMPUTE"].groupby(["PCIe slot", "core_x", "core_y"])["ns"].sum()
    k = (ci - OFF) // n
    v = order[k] if 0 <= k < len(order) and ci >= OFF else "?"
    rows.append((ci, v, mx.iloc[ci], md.iloc[ci], ex["ns"].mean(), ex["ns"].median(), per_core.max(), comp.max()))
print(
    "call variant op_max_ns op_median_chip_ns cexp_mean_per_block cexp_median_per_block cexp_core_sum_max compute_max"
)
for r in rows:
    print(" ".join(f"{x:.0f}" if isinstance(x, float) else str(x) for x in r))
df = pd.DataFrame(rows, columns=["call", "v", "mx", "md", "cexp", "cexpmed", "cexpsum", "comp"])
df = df[(df["v"] != "?") & ((df["call"] - OFF) % n != 0)]  # drop each variant's first call (program load)
print("\nper variant (calls 1..): median of op max, median of median chip, C-EXP per block, compute max")
print(df.groupby("v", sort=False)[["mx", "md", "cexp", "cexpmed", "cexpsum", "comp"]].median().round(0).to_string())
