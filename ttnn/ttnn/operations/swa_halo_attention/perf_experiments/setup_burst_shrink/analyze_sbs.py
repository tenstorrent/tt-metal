"""usage: analyze_sbs.py <report_dir> [call_index=2]
(1) per chunk: median over measured calls of the max-over-chips DEVICE KERNEL DURATION (test_sbs_perf protocol);
(2) for the chosen call (default 2 = the focus chunk's 2nd measured call), on the slowest chip: the distribution over
worker cores (us from the chip's first zone start) of R-SETUP end, the first R-ROWS end (leaders / followers), the
first C-QK start, SWA-COMPUTE end, and R-CONST-COL0 / R-CONST time."""
import glob
import sys

import numpy as np
import pandas as pd

CHUNKS = [(1, 5120, 10240), (1, 0, 5120), (0, 1280, 6400), (1, 5120, 9120)]
CALLS = 4
rep = sys.argv[1]
call = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ops = pd.read_csv(glob.glob(f"{rep}/ops_perf_results*.csv")[0])
ops = ops[ops["OP CODE"].str.contains("Generic")].reset_index(drop=True)
ndev = ops["DEVICE ID"].nunique()
ops["call"] = ops.index // ndev
mx = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].max().tolist()
per = CALLS + 1
for k, ch in enumerate(CHUNKS):
    seg = mx[k * per : (k + 1) * per]
    if len(seg) < per:
        break
    print(ch, "calls", seg, "median of max", float(np.median(seg[1:])))

dev = pd.read_csv(f"{rep}/profile_log_device.csv", skiprows=1, skipinitialspace=True)
dev.columns = [c.strip() for c in dev.columns]
FREQ = 1.35
parts = []
for slot, dd in dev.groupby("PCIe slot"):
    rids = sorted(dd["run host ID"].unique())
    if call < len(rids):
        parts.append(dd[dd["run host ID"] == rids[call]])
d = pd.concat(parts)
key = ["PCIe slot", "core_x", "core_y", "RISC processor type", "zone name"]
st = d[d["type"] == "ZONE_START"].copy()
en = d[d["type"] == "ZONE_END"].copy()
st["n"] = st.groupby(key).cumcount()
en["n"] = en.groupby(key).cumcount()
z = st.merge(en, on=key + ["n"], suffixes=("_s", "_e"))
t0 = z.groupby("PCIe slot")["time[cycles since reset]_s"].min()
z["s"] = (z["time[cycles since reset]_s"] - z["PCIe slot"].map(t0)) / FREQ / 1e3
z["e"] = (z["time[cycles since reset]_e"] - z["PCIe slot"].map(t0)) / FREQ / 1e3
span = z.groupby("PCIe slot")["e"].max()
slow = span.idxmax()
print(f"\ncall {call}: per-chip span (us)", span.round(1).to_dict(), "slowest", slow)
zz = z[z["PCIe slot"] == slow]


def first(name, risc, col):
    q = zz[(zz["zone name"] == name) & (zz["RISC processor type"] == risc)]
    return q.sort_values("s").groupby(["core_x", "core_y"])[col].first()


def total(name, risc):
    q = zz[(zz["zone name"] == name) & (zz["RISC processor type"] == risc)]
    return q.assign(ns=q.e - q.s).groupby(["core_x", "core_y"])["ns"].sum()


def show(label, s):
    if len(s) == 0:
        print(f"  {label:28s} (none)")
        return
    q = np.percentile(s.values, [0, 10, 50, 90, 100])
    print(
        f"  {label:28s} n={len(s):3d}  min {q[0]:6.1f}  p10 {q[1]:6.1f}  med {q[2]:6.1f}  p90 {q[3]:6.1f}  max {q[4]:6.1f}"
    )


setup_end = first("R-SETUP", "NCRISC", "e")
rows_end = first("R-ROWS", "NCRISC", "e")
wait_rows = first("R-WAIT-ROWS", "NCRISC", "s")
followers = set(wait_rows.index)
lead = rows_end[[i not in followers for i in rows_end.index]]
foll = rows_end[[i in followers for i in rows_end.index]]
show("R-SETUP end", setup_end)
show("R-SETUP dur", total("R-SETUP", "NCRISC"))
show("first R-ROWS end (leaders)", lead)
show("first R-ROWS end (followers)", foll)
show("R-CONST-COL0 dur", total("R-CONST-COL0", "NCRISC"))
show("R-CONST dur", total("R-CONST", "NCRISC"))
show("first C-QK start (TRISC_1)", first("C-QK", "TRISC_1", "s"))
show("SWA-COMPUTE end (TRISC_1)", first("SWA-COMPUTE", "TRISC_1", "e"))
for nm, risc in [("SWA-RING_READER", "NCRISC")]:
    show(nm + " start", first(nm, risc, "s"))

show("first C-MASK start (QK done)", first("C-MASK", "TRISC_1", "s"))
nblk = zz[(zz["zone name"] == "C-MASK") & (zz["RISC processor type"] == "TRISC_1")].groupby(["core_x", "core_y"]).size()
tab = pd.DataFrame(
    {
        "blocks": nblk,
        "setup_end": setup_end,
        "rows_end": rows_end,
        "lead": [i not in followers for i in rows_end.index],
        "qk_done": first("C-MASK", "TRISC_1", "s"),
        "end": first("SWA-COMPUTE", "TRISC_1", "e"),
    }
).sort_values("end")
if len(sys.argv) > 3:
    pd.set_option("display.width", 200)
    print(tab.round(1).tail(int(sys.argv[3])).to_string())
for b, g in tab.groupby("blocks"):
    print(
        f"  blocks={b}: n={len(g)} end max {g.end.max():.1f}; qk_done max {g.qk_done.max():.1f}; end-qk_done med {(g.end-g.qk_done).median():.1f}"
    )
