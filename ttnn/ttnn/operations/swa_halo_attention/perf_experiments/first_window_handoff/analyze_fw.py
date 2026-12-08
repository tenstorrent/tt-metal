"""first_window_handoff: analyze a --profile run of test_fw.py::test_perf.
usage: python3 analyze_fw.py <report_dir> <variant1,...> [n_chunks]   (variants in the order they ran)
Per variant (and chunk): per-call max-over-chips DEVICE KERNEL DURATION, median of the measured calls (call 0 of each
chunk excluded); for the median call's slowest chip: first-QK start (TRISC_0 first C-BLOCK) per worker core, by role
(leader = has an R-ISLEAD zone) x block count (number of C-QK zones), and the slowest core's compute end."""
import glob
import os
import sys

import pandas as pd

FREQ = 1.35
rep = sys.argv[1]
names = sys.argv[2].split(",")
nch = int(sys.argv[3]) if len(sys.argv) > 3 else 1
ops = pd.read_csv(glob.glob(f"{rep}/ops_perf_results*.csv")[0])
ops = ops[ops["OP CODE"].str.contains("Generic")].reset_index(drop=True)
ndev = ops["DEVICE ID"].nunique()
ops["call"] = ops.index // ndev
ncalls = ops["call"].nunique()
per = ncalls // (len(names) * nch)
assert per * len(names) * nch == ncalls, (ncalls, names, nch)
mx = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].max()
dev = pd.read_csv(f"{rep}/profile_log_device.csv", skiprows=1, skipinitialspace=True)
dev.columns = [c.strip() for c in dev.columns]


def zones(rid):
    d = dev[dev["run host ID"] == rid]
    st = d[d["type"] == "ZONE_START"].copy()
    en = d[d["type"] == "ZONE_END"].copy()
    key = ["PCIe slot", "core_x", "core_y", "RISC processor type", "zone name"]
    st["n"] = st.groupby(key).cumcount()
    en["n"] = en.groupby(key).cumcount()
    z = st.merge(en, on=key + ["n"], suffixes=("_s", "_e"))
    t0 = z.groupby("PCIe slot")["time[cycles since reset]_s"].min()
    z["s"] = (z["time[cycles since reset]_s"] - z["PCIe slot"].map(t0)) / FREQ / 1e3
    z["e"] = (z["time[cycles since reset]_e"] - z["PCIe slot"].map(t0)) / FREQ / 1e3
    return z


for vi, name in enumerate(names):
    for ck in range(nch):
        base = (vi * nch + ck) * per
        calls = list(range(base, base + per))
        m = mx.loc[calls].tolist()
        meas = sorted(m[1:])
        med = float(pd.Series(meas).median())
        order = sorted(range(1, per), key=lambda i: m[i])
        ci = calls[order[len(order) // 2]]
        oc = ops[ops["call"] == ci]
        rid = int(oc.loc[oc["DEVICE KERNEL DURATION [ns]"].idxmax(), "GLOBAL CALL COUNT"])
        z = zones(rid)
        if z.empty:
            print(f"=== {name} chunk#{ck}: calls {m} median {med:.0f} (no zones for rid {rid})")
            continue
        slow = z.groupby("PCIe slot")["e"].max().idxmax()
        zz = z[z["PCIe slot"] == slow]
        nc = zz[zz["RISC processor type"] == "NCRISC"]
        lead = set(map(tuple, nc[nc["zone name"] == "R-ISLEAD"][["core_x", "core_y"]].values))
        qk = zz[(zz["RISC processor type"] == "TRISC_1") & (zz["zone name"] == "C-QK")]
        # first QK start = the unpacker's first C-BLOCK start (TRISC_0 opens it after its K / q waits; the math
        # thread's C-QK zone opens before the data is there)
        blk = zz[(zz["RISC processor type"] == "TRISC_0") & (zz["zone name"] == "C-BLOCK")]
        qk0 = blk.groupby(["core_x", "core_y"])["s"].min()
        nb = qk.groupby(["core_x", "core_y"]).size()
        cend = zz[(zz["RISC processor type"] == "TRISC_1") & (zz["zone name"] == "SWA-COMPUTE")].set_index(
            ["core_x", "core_y"]
        )["e"]
        print(f"=== {name} chunk#{ck}: per-call max {m}  MEDIAN {med:.0f}  (zones: call {ci}, chip {slow})")
        for role in ("L", "F"):
            for b in sorted(nb.unique()):
                cs = [c for c in qk0.index if ((c in lead) == (role == "L")) and nb[c] == b]
                if not cs:
                    continue
                q = qk0.loc[cs]
                e = cend.reindex(cs)
                print(
                    f"   {role} {b}blk n={len(cs):3d} firstQK min {q.min():5.1f} med {q.median():5.1f} "
                    f"max {q.max():5.1f} | compute end med {e.median():6.1f} max {e.max():6.1f}"
                )
        h = nc[nc["zone name"] == "R-WAIT-HALO"]
        if len(h):
            print(
                f"   R-WAIT-HALO n={len(h)} end min {h.e.min():.1f} max {h.e.max():.1f}; R-WAIT-RING end max "
                f"{nc[nc['zone name'] == 'R-WAIT-RING'].e.max():.1f}"
            )
        w = cend.idxmax()
        if os.environ.get("FW_TIMELINE") == "lead":  # the leader with the latest first QK instead
            lq = qk0[[c for c in qk0.index if c in lead]]
            w = lq.idxmax()
            print(f"   (timeline of leader {w}, first QK {lq.max():.1f})")
        if os.environ.get("FW_TIMELINE"):
            t = zz[(zz.core_x == w[0]) & (zz.core_y == w[1]) & (~zz["zone name"].str.contains("FW|KERNEL"))]
            t = t[t["RISC processor type"].isin(["NCRISC", "TRISC_0", "BRISC"])]
            for _, r in t.sort_values("s").iterrows():
                if r.e - r.s > 0.3 or r["RISC processor type"] != "TRISC_0":
                    print(
                        f"      {r['RISC processor type']:8s} {r['zone name']:14s} {r.s:7.1f} -> {r.e:7.1f} ({r.e - r.s:5.1f})"
                    )
        print(
            f"   slowest core {w} {'L' if w in lead else 'F'} {nb.get(w, 0)}blk end {cend.max():.1f} "
            f"firstQK {qk0.get(w, float('nan')):.1f}"
        )
