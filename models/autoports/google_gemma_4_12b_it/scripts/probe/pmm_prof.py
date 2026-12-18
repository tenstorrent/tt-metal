# Device kernel time per call of tt/pmm.py and the ttnn matmul, from a tracy run of pmm_probe.py.
# Usage: python pmm_prof.py <tracy output folder>
import glob
import os
import sys

import pandas as pd

p = sorted(glob.glob(os.path.join(sys.argv[1], "reports", "*", "ops_perf_results_*.csv")))[-1]
d = pd.read_csv(p, low_memory=False)
d = d[d["DEVICE KERNEL DURATION [ns]"].notna()]
d = d[d["OP CODE"].astype(str).str.contains("Matmul|Generic", regex=True)]
for op, g in d.groupby("OP CODE", sort=False):
    us = g["DEVICE KERNEL DURATION [ns]"].astype(float) / 1e3
    print(f"{op}: n={len(us)} median {us.median():.1f} us, min {us.min():.1f}")
