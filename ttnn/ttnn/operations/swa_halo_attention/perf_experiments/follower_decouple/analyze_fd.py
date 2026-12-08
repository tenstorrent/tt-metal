"""follower_decouple: analyze a --profile run of test_fd.py::test_perf (several variants in one session).
usage: python3 analyze_fd.py <report_dir> <variant1,variant2,...>   (the variants in the order they ran)
Per variant: per-call max-over-chips DEVICE KERNEL DURATION, median of calls 1..N; then, for the variant's median
call, on its slowest chip: per-role (leader / follower) first-window ready time (end of the first R-ROWS[-V] zone),
first C-BLOCK start (TRISC_0), and the slowest worker core's first-QK start and its R-WAIT-ROWS."""
import glob
import sys

import pandas as pd

FREQ = 1.35  # GHz, Blackhole AICLK
rep = sys.argv[1]
names = sys.argv[2].split(",")
ops = pd.read_csv(glob.glob(f"{rep}/ops_perf_results*.csv")[0])
ops = ops[ops["OP CODE"].str.contains("Generic")].reset_index(drop=True)
ndev = ops["DEVICE ID"].nunique()
ops["call"] = ops.index // ndev
ncalls = ops["call"].nunique()
per = ncalls // len(names)
assert per * len(names) == ncalls, (ncalls, names)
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
    calls = list(range(vi * per, (vi + 1) * per))
    m = mx.loc[calls].tolist()
    meas = m[1:]
    med = float(pd.Series(meas).median())
    # median measured call
    order = sorted(range(1, per), key=lambda i: m[i])
    ci = calls[order[len(order) // 2]]
    oc = ops[ops["call"] == ci]
    rid = int(oc.loc[oc["DEVICE KERNEL DURATION [ns]"].idxmax(), "GLOBAL CALL COUNT"])  # slowest chip's run
    z = zones(rid)
    span = z.groupby("PCIe slot")["e"].max()
    slow = span.idxmax()
    zz = z[z["PCIe slot"] == slow]
    nc = zz[zz["RISC processor type"] == "NCRISC"]
    fol = set(map(tuple, nc[nc["zone name"] == "R-FOLLOWER"][["core_x", "core_y"]].values))
    comp = zz[(zz["RISC processor type"] == "TRISC_1") & (zz["zone name"] == "C-QK")]
    # first compute block start: TRISC_0 (unpack) C-BLOCK opens after its K / q waits
    blk = zz[(zz["RISC processor type"] == "TRISC_0") & (zz["zone name"] == "C-BLOCK")]
    qk0 = blk.groupby(["core_x", "core_y"])["s"].min()
    cend = zz[(zz["RISC processor type"] == "TRISC_1") & (zz["zone name"] == "SWA-COMPUTE")].set_index(
        ["core_x", "core_y"]
    )["e"]
    rows = nc[nc["zone name"] == "R-ROWS"]
    rows0 = rows.groupby(["core_x", "core_y"])["e"].min()
    wait = nc[nc["zone name"] == "R-WAIT-ROWS"].groupby(["core_x", "core_y"])["e"]
    print(f"\n=== {name}: per-call max (ns) {m}  median calls 1..: {med:.0f}  (zones from call {ci}, chip {slow})")
    for role, sel in (("leader", lambda c: c not in fol), ("follower", lambda c: c in fol)):
        cs = [c for c in qk0.index if sel(c)]
        if not cs:
            continue
        q = qk0.loc[cs]
        r = rows0.reindex(cs)
        print(
            f"  {role:8s} n={len(cs):3d} first R-ROWS end us: mean {r.mean():6.1f} max {r.max():6.1f} | "
            f"first block start us: mean {q.mean():6.1f} max {q.max():6.1f}"
        )
    worst = cend.idxmax()
    wz = nc[(nc.core_x == worst[0]) & (nc.core_y == worst[1])]
    w_wait = wz[wz["zone name"] == "R-WAIT-ROWS"].sort_values("s")
    first_wait = (w_wait.iloc[0]["e"] - w_wait.iloc[0]["s"]) if len(w_wait) else 0.0
    nb = len(comp[(comp.core_x == worst[0]) & (comp.core_y == worst[1])])
    print(
        f"  slowest core {worst} ({'follower' if worst in fol else 'leader'}, {nb} qt): compute end {cend.max():.1f} us, "
        f"first block start {qk0.loc[worst]:.1f} us, first R-WAIT-ROWS {first_wait:.1f} us, "
        f"first R-ROWS end {rows0.get(worst, float('nan')):.1f} us"
    )
    # the 3-query-tile cores (critical): latest first-QK start
    nq = comp.groupby(["core_x", "core_y"]).size()
    c3 = nq[nq == nq.max()].index
    q3 = qk0.loc[c3]
    print(
        f"  {nq.max()}-qt cores: first block start mean {q3.mean():.1f} max {q3.max():.1f} us "
        f"(argmax {q3.idxmax()} {'F' if q3.idxmax() in fol else 'L'}); R-SETUP max "
        f"{nc[nc['zone name']=='R-SETUP']['e'].max():.1f} us"
    )
