"""sink_in_dead_col: per-variant analysis of a --profile run of test_sink_in_dead_col.py::test_perf.
usage: python3 analyze_sidc.py <report_dir> <variant order comma list> <calls per variant>
Prints per variant: DEVICE KERNEL DURATION (max over chips) per call + median, and math-thread (TRISC_1) zone
stats on the slowest chip of the variant's median call: per-instance median ns of C-BLOCK and its stages, and the
per-core summed SWA-COMPUTE."""
import sys, glob
import pandas as pd

rep, order, n = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
ops = pd.read_csv(glob.glob(f"{rep}/ops_perf_results*.csv")[0])
ops = ops[ops["OP CODE"].str.contains("Generic")].reset_index(drop=True)
ndev = ops["DEVICE ID"].nunique()
ops["call"] = ops.index // ndev
mx = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].max().tolist()
assert len(mx) == n * len(order), (len(mx), n, order)

dev = pd.read_csv(f"{rep}/profile_log_device.csv", skiprows=1, skipinitialspace=True)
dev.columns = [c.strip() for c in dev.columns]
FREQ = 1.35
runs = sorted(dev["run host ID"].unique())
STAGES = ["C-BLOCK", "C-QK", "C-MASK", "C-MAX", "C-EXP", "C-SUM", "C-ZERO", "C-PV", "C-NORM"]
for vi, v in enumerate(order):
    calls = mx[vi * n : (vi + 1) * n]
    meas = calls[1:]  # call 0 of each variant = first dispatch of new binaries (chip start skew), excluded
    med = sorted(meas)[len(meas) // 2]
    print(f"\n=== {v}: device kernel ns (max over chips) per call {calls}  median(calls 1..) {med}")
    if len(runs) != len(mx) * ndev:
        print("  (zone runs != calls; skipping zones)", len(runs))
        continue
    ci = vi * n + 1 + meas.index(med)
    d = dev[dev["run host ID"].isin(runs[ci * ndev : (ci + 1) * ndev])]
    d = d[d["RISC processor type"] == "TRISC_1"]
    st = d[d["type"] == "ZONE_START"].copy()
    en = d[d["type"] == "ZONE_END"].copy()
    key = ["PCIe slot", "core_x", "core_y", "zone name"]
    st["k"] = st.groupby(key).cumcount()
    en["k"] = en.groupby(key).cumcount()
    z = st.merge(en, on=key + ["k"], suffixes=("_s", "_e"))
    z["ns"] = (z["time[cycles since reset]_e"] - z["time[cycles since reset]_s"]) / FREQ
    comp = z[z["zone name"] == "SWA-COMPUTE"]
    slow = comp.groupby("PCIe slot")["ns"].max().idxmax()
    zz = z[z["PCIe slot"] == slow]
    row = []
    for s in STAGES:
        q = zz[zz["zone name"] == s]["ns"]
        if len(q):
            row.append(f"{s}={q.median():.0f}")
    print(f"  slowest chip {slow}: per-instance median ns: " + "  ".join(row))
    c = zz[zz["zone name"] == "SWA-COMPUTE"]["ns"]
    print(f"  SWA-COMPUTE per core: median {c.median():.0f} max {c.max():.0f}")
