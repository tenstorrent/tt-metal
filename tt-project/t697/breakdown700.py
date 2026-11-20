#!/usr/bin/env python3
"""t700: per-program detail for the steady denoise steps and the VAE of job 702's ops CSV.

Usage: python3 -I breakdown700.py <ops.csv> <gen_seed0.json> <names.pkl>
Per program (op name + program hash): calls, kernel ms per call (mean / fastest / slowest device), cores,
per-core average over the op's duration, first-to-last kernel start, and the per-RISC spans. Prints summaries only.
"""
import json
import sys

import pandas as pd

pd.set_option("display.width", 320, "display.max_colwidth", 150, "display.max_rows", 200)
C = {
    "DEVICE ID": "dev",
    "GLOBAL CALL COUNT": "gcc",
    "CORE COUNT": "cores",
    "DEVICE KERNEL DURATION [ns]": "dur",
    "DEVICE KERNEL DURATION PER CORE AVG [ns]": "core_avg",
    "DEVICE KERNEL DURATION PER CORE MIN [ns]": "core_min",
    "DEVICE KERNEL FIRST TO LAST START [ns]": "f2l",
    "DEVICE BRISC KERNEL DURATION [ns]": "brisc",
    "DEVICE NCRISC KERNEL DURATION [ns]": "ncrisc",
    "DEVICE TRISC0 KERNEL DURATION [ns]": "trisc0",
    "DEVICE TRISC1 KERNEL DURATION [ns]": "trisc1",
    "DEVICE ERISC0 KERNEL DURATION [ns]": "erisc0",
}


def table(df, names, a, b, title, div, top):
    d = df[(df.gcc >= a) & (df.gcc < b)]
    agg = {k: "sum" for k in ("dur", "core_avg", "core_min", "f2l", "brisc", "ncrisc", "trisc0", "trisc1", "erisc0")}
    agg["cores"] = "max"
    d = d.groupby(["dev", "gcc"], as_index=False).agg(agg)
    g = d.groupby("gcc").agg(
        mean=("dur", "mean"), lo=("dur", "min"), hi=("dur", "max"), cores=("cores", "mean"), core_avg=("core_avg", "mean"),
        core_min=("core_min", "mean"), f2l=("f2l", "mean"), brisc=("brisc", "mean"), ncrisc=("ncrisc", "mean"),
        trisc0=("trisc0", "mean"), trisc1=("trisc1", "mean"), erisc0=("erisc0", "mean"),
    )
    g = g.join(names[["name", "hash", "inputs"]])
    p = g.groupby(["name", "hash"]).agg(
        calls=("mean", "size"), total_s=("mean", "sum"), ms=("mean", "mean"), lo_ms=("lo", "mean"), hi_ms=("hi", "mean"),
        cores=("cores", "mean"), core_avg_ms=("core_avg", "mean"), core_min_ms=("core_min", "mean"), f2l_ms=("f2l", "mean"),
        brisc=("brisc", "mean"), ncrisc=("ncrisc", "mean"), trisc0=("trisc0", "mean"), trisc1=("trisc1", "mean"),
        erisc0=("erisc0", "mean"), inputs=("inputs", "first"),
    )
    p["calls"] /= div
    p["total_s"] /= 1e9 * div
    for c in ("ms", "lo_ms", "hi_ms", "core_avg_ms", "core_min_ms", "f2l_ms", "brisc", "ncrisc", "trisc0", "trisc1", "erisc0"):
        p[c] /= 1e6
    p["inputs"] = p["inputs"].str.slice(0, 95)
    p = p.sort_values("total_s", ascending=False).head(top).reset_index()
    p["name"] = p["name"].str.slice(0, 30)
    p["hash"] = p["hash"].astype(str).str.slice(0, 6)
    print(f"\n== {title}: top {top} programs, per-call ms (RISC columns are spans, ms) ==")
    print(p.round(3).to_string(index=False))
    return g


def main(ops_csv, gen_json, names_pkl):
    df = pd.read_csv(ops_csv)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=C)
    gen = json.load(open(gen_json))
    names = pd.read_pickle(names_pkl).set_index("gcc")
    steps = {s["step"]: (s["op0"], s["op1"]) for s in gen["steps"]}
    g = table(df, names, steps[2][0], steps[4][1], "steady denoise step (mean of steps 2-4)", 3, 12)
    v = gen["sections"]["vae"]
    table(df, names, v["op0"], v["op1"], "VAE decode", 1, 16)
    e = gen["sections"]["encoder"]
    table(df, names, e["op0"], e["op1"], "encoder", 1, 5)
    # does a device that ends ring attention early wait inside the next gather? spread of SDPA vs SDPA..to_out
    d = df[(df.gcc >= steps[2][0]) & (df.gcc < steps[2][1])].groupby(["dev", "gcc"], as_index=False).dur.sum()
    d = d.join(names[["name"]], on="gcc")
    sd = d[d.name == "RingJointSDPADeviceOperation"].groupby("dev").dur.sum() / 1e9
    ag = d[d.name == "AllGatherMinimalMatmulAsyncOp"].groupby("dev").dur.sum() / 1e9
    both = sd + ag
    print("\n== step 2, per-device sums (s): min / mean / max over the 32 devices ==")
    for label, s in (("ring SDPA", sd), ("all-gather matmul", ag), ("both", both)):
        print(f"{label:18s} {s.min():.4f} {s.mean():.4f} {s.max():.4f}")
    print("corr(ring SDPA, all-gather matmul) over devices: %.3f" % sd.corr(ag))
    print("ring SDPA per device (s):", " ".join(f"{x:.3f}" for x in sd.sort_index().values))
    print("all-gather mm per device (s):", " ".join(f"{x:.3f}" for x in ag.sort_index().values))


if __name__ == "__main__":
    main(*sys.argv[1:4])
