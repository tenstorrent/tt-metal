"""usage: chunk_summary.py <report_dir>: median over measured calls of the max over chips, per chunk."""
import glob
import sys

import pandas as pd

from test_chunk_perf import CALLS, CHUNKS

ops = pd.read_csv(glob.glob(f"{sys.argv[1]}/ops_perf_results*.csv")[0])
ops = ops[ops["OP CODE"].str.contains("Generic")].reset_index(drop=True)
ndev = ops["DEVICE ID"].nunique()
ops["call"] = ops.index // ndev
mx = ops.groupby("call")["DEVICE KERNEL DURATION [ns]"].max().tolist()
per = CALLS + 1
for k, ch in enumerate(CHUNKS):
    m = sorted(mx[k * per + 1 : (k + 1) * per])
    print(
        ch,
        "calls",
        mx[k * per : (k + 1) * per],
        "median of max",
        m[len(m) // 2] if len(m) % 2 else (m[len(m) // 2 - 1] + m[len(m) // 2]) / 2,
    )
