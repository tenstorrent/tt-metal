"""Coordinator analysis of a --profile run of the swa_halo_attention perf harness.
usage: python3 analyze.py <report_dir> [call_index(-1 = last)]
Prints (1) per-call max-over-chips DEVICE KERNEL DURATION, (2) per-zone stats over worker cores of the chosen call
(duration distribution per RISC), on the slowest chip."""
import sys, glob
import pandas as pd

rep = sys.argv[1]
call = int(sys.argv[2]) if len(sys.argv) > 2 else -1
ops = pd.read_csv(glob.glob(f"{rep}/ops_perf_results*.csv")[0])
ops = ops[ops["OP CODE"].str.contains("Generic")]
ndev = ops["DEVICE ID"].nunique()
ops = ops.reset_index(drop=True)
ops["call"] = ops.index // ndev
mx = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].max()
md = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].median()
print("per-call max over chips (ns):", mx.tolist())
print("per-call median chip (ns):  ", md.tolist())
m = mx.iloc[1:] if len(mx) > 1 else mx
print(f"median of max (calls 1..): {m.median():.0f}   median of median-chip: {md.iloc[1:].median():.0f}")

dev = pd.read_csv(f"{rep}/profile_log_device.csv", skiprows=1, skipinitialspace=True)
dev.columns = [c.strip() for c in dev.columns]
FREQ = 1.35
# choose a run: "run host ID" is per device, so pick the call-th run of every device
parts = []
for slot, dd in dev.groupby("PCIe slot"):
    rids = sorted(dd["run host ID"].unique())
    parts.append(dd[dd["run host ID"] == rids[call]])
d = pd.concat(parts)
rid = call
starts = d[d["type"] == "ZONE_START"].copy()
ends = d[d["type"] == "ZONE_END"].copy()
key = ["PCIe slot", "core_x", "core_y", "RISC processor type", "zone name"]
starts["n"] = starts.groupby(key).cumcount()
ends["n"] = ends.groupby(key).cumcount()
z = starts.merge(ends, on=key + ["n"], suffixes=("_s", "_e"))
z["ns"] = (z["time[cycles since reset]_e"] - z["time[cycles since reset]_s"]) / FREQ
# per device kernel span
t0 = z.groupby("PCIe slot")["time[cycles since reset]_s"].min()
z["start_ns"] = (z["time[cycles since reset]_s"] - z["PCIe slot"].map(t0)) / FREQ
z["end_ns"] = (z["time[cycles since reset]_e"] - z["PCIe slot"].map(t0)) / FREQ
span = z.groupby("PCIe slot")["end_ns"].max()
print("\nrun", rid, "per-chip span from first zone start (ns):", span.round(0).to_dict())
slow = span.idxmax()
zz = z[(z["PCIe slot"] == slow)]
agg = zz.groupby(["zone name", "RISC processor type"]).agg(
    n=("ns", "size"),
    sum_mean=("ns", lambda s: s.sum() / max(1, zz.loc[s.index].groupby(["core_x", "core_y"]).ngroups)),
    max_one=("ns", "max"),
    med_one=("ns", "median"),
)
# per-core totals
pc = zz.groupby(["zone name", "RISC processor type", "core_x", "core_y"])["ns"].sum().reset_index()
pa = pc.groupby(["zone name", "RISC processor type"])["ns"].agg(["count", "min", "median", "max"]).round(0)
pd.set_option("display.width", 250)
print(f"\nslowest chip slot {slow}: per-core summed zone ns (count cores, min/median/max over cores)")
print(pa.to_string())

if len(sys.argv) > 3:
    # timeline of the N slowest worker cores (by SWA-COMPUTE end)
    n = int(sys.argv[3])
    comp = zz[(zz["zone name"] == "SWA-COMPUTE") & (zz["RISC processor type"] == "TRISC_1")].sort_values("end_ns")
    picks = list(comp.tail(n)[["core_x", "core_y"]].itertuples(index=False)) + list(
        comp.head(1)[["core_x", "core_y"]].itertuples(index=False)
    )
    for cx, cy in picks:
        print(f"\n== core ({cx},{cy}) timeline (us from chip first zone) ==")
        t = zz[(zz.core_x == cx) & (zz.core_y == cy) & (~zz["zone name"].str.contains("FW|KERNEL"))]
        t = t[t["RISC processor type"].isin(["NCRISC", "TRISC_0", "TRISC_1", "BRISC"])]
        for _, r in t.sort_values("start_ns").iterrows():
            print(
                f"  {r['RISC processor type']:8s} {r['zone name']:14s} {r.start_ns/1e3:8.1f} -> {r.end_ns/1e3:8.1f}  ({r.ns/1e3:6.1f})"
            )
