"""Per-run summary of the startup_critical_first bake-off reports: per-call max-over-chips and median-chip DEVICE
KERNEL DURATION, median over the measured calls (call 0 = compile call excluded; the last call is the correctness-
gated one, whose host readback before it skews the chips' launch, excluded when the report has 6 calls and was
taken with the gated harness).
usage: python3 summarize.py <report_dir> [<report_dir> ...]   (a dir name containing 'ungated' keeps the last call)"""
import glob
import sys

import pandas as pd

for rep in sys.argv[1:]:
    ops = pd.read_csv(glob.glob(f"{rep}/ops_perf_results*.csv")[0])
    ops = ops[ops["OP CODE"].str.contains("Generic")].reset_index(drop=True)
    ndev = ops["DEVICE ID"].nunique()
    ops["call"] = ops.index // ndev
    mx = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].max()
    md = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].median()
    last = len(mx) if "ungated" in rep else len(mx) - 1
    sel = slice(1, last)
    print(
        f"{rep.rstrip('/').split('/')[-1]:>12}: max/call {[round(x/1e3,1) for x in mx.iloc[sel]]}  "
        f"median-of-max {mx.iloc[sel].median()/1e3:.1f} us  median-chip {md.iloc[sel].median()/1e3:.1f} us"
    )
