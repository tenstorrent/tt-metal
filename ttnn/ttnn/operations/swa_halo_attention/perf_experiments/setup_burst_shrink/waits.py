"""usage: waits.py <report_dir> <call>: on the slowest chip, end times (us) of R-WAIT-RING / R-WAIT-HALO per core and
the ring / fabric kernels' zone spans."""
import sys
import pandas as pd

sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(open(__file__.replace("waits.py", "analyze_sbs.py")).read().split("def first")[0])
for nm in ["R-WAIT-RING", "R-WAIT-HALO"]:
    q = zz[zz["zone name"] == nm]
    print(
        nm,
        "n",
        len(q),
        "start min/max",
        round(q.s.min(), 1),
        round(q.s.max(), 1),
        "end min/med/max",
        round(q.e.min(), 1),
        round(q.e.median(), 1),
        round(q.e.max(), 1),
    )
for nm in ["SWA-RING_READER", "SWA-RING_WRITER", "SWA-FABRIC", "RR-BCAST"]:
    q = zz[zz["zone name"] == nm]
    print(nm, q[["core_x", "core_y", "RISC processor type", "s", "e"]].round(1).to_string(index=False, header=False))
