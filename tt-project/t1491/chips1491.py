"""Task 1491: chip spread of the buckets of one profiled Flash forward.

usage: chips1491.py <ops.csv> <split.ids.csv> <first op id of the forward> [--fwd N more forwards before it]

Reads the streaming profiler's ops CSV and the j -> bucket map split1491.py wrote. Per chip: ms a bucket, the
chip's clock rate (cycles per ns of its kernel rows) and, for the attention op, the per-core min / avg / max.
Prints the spread and how much of it the clock rate explains.
"""
import sys

import numpy as np
import pandas as pd


def main():
    csv, ids, lo = sys.argv[1], sys.argv[2], int(sys.argv[3])
    n = 1125
    b = pd.read_csv(ids, usecols=["j", "bucket", "op"])
    short = {}
    for name in b.bucket.unique():
        short[name] = name.split(" (")[0].split(":")[0][:22]
    b["bk"] = b.bucket.map(short)
    df = pd.read_csv(csv, usecols=[0, 1, 3, 4, 5, 6, 8, 9, 10])
    df.columns = ["dev", "g", "cores", "c0", "c1", "ns", "cmin", "cmax", "cavg"]
    d = df[(df.g >= lo) & (df.g < lo + n)].copy()
    d["j"] = d.g - lo
    d = d.merge(b, on="j")
    print(f"forward ids [{lo}, {lo + n}): rows {len(d)}, chips {d.dev.nunique()}")
    per = d.pivot_table(index="dev", columns="bk", values="ns", aggfunc="sum") / 1e6
    per["all"] = per.sum(axis=1)
    cyc = d.assign(cy=d.c1 - d.c0).groupby("dev")[["cy", "ns"]].sum()
    per["rate"] = cyc.cy / cyc.ns
    s = d[d.op == "ring_joint_scaled_dot_product_attention"]
    sc = s.assign(cy=s.c1 - s.c0).groupby("dev")[["cy", "ns", "cmin", "cmax", "cavg"]].sum()
    per["sdpa_rate"] = sc.cy / sc.ns
    per["sdpa_Mcyc"] = sc.cy / 1e6
    print("\nper bucket over chips: mean, min, max ms; max/min; corr with 1/rate of the chip's own rows in the bucket")
    for bk in [c for c in per.columns if c not in ("rate", "sdpa_rate", "sdpa_Mcyc")]:
        x = per[bk]
        if bk == "all":
            r = per.rate
        else:
            q = d[d.bk == bk]
            q = q.assign(cy=q.c1 - q.c0).groupby("dev")[["cy", "ns"]].sum()
            r = q.cy / q.ns
        cyc_ms = x * r
        print(f"  {bk:24s} mean {x.mean():8.1f} min {x.min():8.1f} max {x.max():8.1f} ratio {x.max() / x.min():5.2f}"
              f" | rate {r.mean():.3f} ({r.min():.3f}-{r.max():.3f}) corr(ms, 1/rate) {np.corrcoef(x, 1 / r)[0, 1]:+.2f}"
              f" | cycles spread max/min {cyc_ms.max() / cyc_ms.min():5.2f}")
    att = [c for c in per.columns if c.startswith("attention")][0]
    to_out = [c for c in per.columns if c.startswith("to_out")][0]
    for nm, col, f in [("attention ms", att, "{:7.0f}"), ("attention rate cyc/ns", "sdpa_rate", "{:7.3f}"),
                       ("attention M cycles", "sdpa_Mcyc", "{:7.0f}"), ("to_out ms", to_out, "{:7.0f}"),
                       ("all buckets ms", "all", "{:7.0f}")]:
        print(f"\n{nm} by device id (8 a line):")
        v = per[col].sort_index().values
        for i in range(0, len(v), 8):
            print("  " + " ".join(f.format(x) for x in v[i:i + 8]))
    print("\nattention op, per-core kernel time summed over the 47 programs (mean over chips; ms):")
    print(f"  program span {sc.ns.mean() / 1e6:.1f} | per-core min {sc.cmin.mean() / 1e6:.1f} avg {sc.cavg.mean() / 1e6:.1f}"
          f" max {sc.cmax.mean() / 1e6:.1f} | avg/span {sc.cavg.sum() / sc.ns.sum():.3f} | cores {s.cores.median():.0f}")
    pp = s.groupby("j").ns.agg(["mean", "min", "max"]) / 1e6
    print(f"  per program (47 blocks): mean {pp['mean'].mean():.2f} ms; block means {pp['mean'].min():.2f}-{pp['mean'].max():.2f};"
          f" chip min {pp['min'].min():.2f} max {pp['max'].max():.2f}")
    # the slowest chip of each program: is it always the same chip?
    slow = s.loc[s.groupby("j").ns.idxmax()].dev.value_counts().head(4)
    fast = s.loc[s.groupby("j").ns.idxmin()].dev.value_counts().head(4)
    print(f"  slowest chip of a program (dev: programs) {dict(slow)}; fastest {dict(fast)}")
    # lockstep check: the pace of a program is its slowest chip; a chip that ends early waits in the next gather
    mx = s.groupby("j").ns.max().sum() / 1e6
    mn = s.groupby("j").ns.min().sum() / 1e6
    print(f"  sum over the 47 programs of the slowest chip {mx:.1f} ms, of the fastest chip {mn:.1f} ms")
    cy = (sc.cy / 1e6).sort_values()
    print("  attention M cycles, sorted (dev: M cycles @ rate, per-core avg/span): " + " ".join(
        f"{k}:{v:.1f}@{per.sdpa_rate[k]:.3f},{sc.cavg[k] / sc.ns[k]:.3f}" for k, v in cy.items()))
    for bk in per.columns:
        if bk in ("rate", "sdpa_rate", "sdpa_Mcyc", "all"):
            continue
        q = d[d.bk == bk].groupby("j").ns
        print(f"  {bk:24s} sum of slowest chip a program {q.max().sum() / 1e6:8.1f} | of fastest {q.min().sum() / 1e6:8.1f} ms")
    # to_out: which op carries the spread
    t = d[d.bk == to_out.split(' ')[0][:22]] if False else d[d.bk == to_out]
    tt = t.groupby(["op", "dev"]).ns.sum().unstack(0) / 1e6
    print("\nto_out by op over chips (ms a forward): " + "; ".join(
        f"{op} mean {tt[op].mean():.1f} min {tt[op].min():.1f} max {tt[op].max():.1f}" for op in tt.columns))


if __name__ == "__main__":
    main()
