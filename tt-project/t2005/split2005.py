#!/usr/bin/env python3
"""split2005.py <prof.json> <ops.csv> [--unprofiled-s S] [--out FILE]

Task 2005: chip time per op group of one timed H3 VAE decode (es10 = web default 8+3, fl10 = stream 3+1 clips of
drive2005.py), from the streaming profiler's ops CSV (one row per device and op id) and the op-id records of prof1637.py
(op names by id range, 'ranges' = the ids of unpatchify, stitch_column, stitch_row and read_canvas in each decode,
'decs' = the op-id range and wall time of each decode).
Chip time of a group = the mean over the devices of the sum of DEVICE KERNEL DURATION of its ops. Span = first kernel
start to last kernel end on a device, busy = the union of its kernel intervals (cycles), gap = span - busy.
Buckets of a timed decode: the small ops (those a fold could remove: unpatchify, stitch_column, stitch_row and the
read_canvas ops mesh_partition, clamp, typecast, to_layout), the decoder ops by name, the idle gaps, and the profiler's
own overhead (profiled wall minus span, and the profiled wall minus the unprofiled wall --unprofiled-s).
Run through fasth3-cpu with the tree's python and -I.
"""
import argparse
import collections
import json

import numpy as np
import pandas as pd

COLS = {
    "DEVICE ID": "dev",
    "GLOBAL CALL COUNT": "g",
    "DEVICE KERNEL START CYCLE": "c0",
    "DEVICE KERNEL END CYCLE": "c1",
    "DEVICE KERNEL DURATION [ns]": "ns",
}
SMALL = ("unpatchify", "stitch_column", "stitch_row", "read_canvas")


def load(path):
    hdr = [h.strip() for h in open(path).readline().rstrip("\n").split(",")]
    idx = sorted(hdr.index(k) for k in COLS)
    df = pd.read_csv(path, header=0, usecols=idx)
    df.columns = [COLS[hdr[i]] for i in idx]
    return df


def union(c0, c1):
    o = np.argsort(c0, kind="stable")
    c0, c1 = c0[o], c1[o]
    m = np.maximum.accumulate(c1)
    idx = np.flatnonzero(np.r_[True, c0[1:] > m[:-1]])
    ends = np.r_[m[idx[1:] - 1], m[-1]]
    return float((ends - c0[idx]).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prof")
    ap.add_argument("csv")
    ap.add_argument("--unprofiled-s", type=float, default=0.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    J = json.load(open(a.prof))
    df = load(a.csv)
    ndev = df.dev.nunique()
    out = [
        f"csv rows {len(df)}, devices {ndev}, op ids {df.g.min()}..{df.g.max()} ({df.g.nunique()} distinct); decodes {len(J['decs'])}"
    ]
    ops = [r for r in J["recs"] if r[0] == "o"]
    sdpa = [r[3] for r in ops if r[1].endswith("scaled_dot_product_attention")]
    best = max((df[df.g.isin([g + s for g in sdpa])].ns.sum(), s) for s in (0, 1))
    shift = best[1]
    out.append(
        f"csv id = hook id + {shift} (kernel time under the attention ops: {best[0] / 1e6:.0f} ms summed over devices)"
    )
    ns_by_g = df.groupby("g").ns.sum() / ndev  # mean over the devices, ns
    rows = []
    for d in J["decs"]:
        lo, hi = d["op0"], d["op1"]
        if d["timed"] is False:
            continue
        have = df[(df.g >= lo + shift) & (df.g < hi + shift)]
        full = have.groupby("g").dev.nunique()
        cover = f"{have.g.nunique()}/{hi - lo} ids, {int((full == ndev).sum())} on every device"
        small = {}  # id -> group name
        for nm, i0, i1 in J["ranges"]:
            if i0 >= lo and i1 <= hi:
                for g in range(i0, i1):
                    small[g] = nm
        buckets = collections.Counter()
        for r in ops:
            _k, name, _o, i0, i1, _dep, _s = r
            for g in range(max(i0, lo), min(i1, hi)):
                t = ns_by_g.get(g + shift, 0.0) / 1e9
                op = name.split(".")[-1]
                if g in small:
                    buckets[f"small: {small[g]} | {op}"] += t
                elif op in ("typecast", "all_gather", "mesh_partition", "clamp", "clip", "to_layout"):
                    buckets[f"outside the ranges: {op}"] += t
                else:
                    buckets[f"decoder: {op}"] += t
        chip = float(have.ns.sum() / ndev / 1e9)
        spans, busys = [], []
        for _dev, h in have.groupby("dev"):
            spans.append((h.c1.max() - h.c0.min()))
            busys.append(union(h.c0.values, h.c1.values))
        # cycle counts run at AICLK (1350 MHz in the job): a span in cycles over the clock is seconds
        rows.append((d, cover, chip, buckets, np.mean(spans), np.mean(busys)))
    for d, cover, chip, b, span, busy in rows:
        out.append(
            f"\n== {d['cell']} decode {d['i']}: profiled wall {d['wall_s']:.3f} s, rows {cover}, chip time (sum of kernel durations, mean of devices) {chip:.4f} s"
        )
        out.append(
            f"   span {span / 1.35e9:.4f} s and busy {busy / 1.35e9:.4f} s at 1350 MHz (cycles); gap {(span - busy) / 1.35e9:.4f} s"
        )
        sm = sum(v for k, v in b.items() if k.startswith("small"))
        out.append(f"   small ops (fold candidates): {sm:.4f} s")
        for k, v in sorted(b.items(), key=lambda kv: -kv[1])[:30]:
            out.append(f"   {v:.4f} s  {k}")
        out.append(
            f"   profiler overhead: wall {d['wall_s']:.3f} - span {span / 1.35e9:.3f} = {d['wall_s'] - span / 1.35e9:.3f} s"
            + (
                f"; profiled wall - unprofiled wall {a.unprofiled_s:.3f} = {d['wall_s'] - a.unprofiled_s:.3f} s"
                if a.unprofiled_s
                else ""
            )
        )
    txt = "\n".join(out)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
