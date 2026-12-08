#!/usr/bin/env python3
"""split1491.py <prof.json> <ops.csv> [--unprofiled-ms N] [--top N] [--out PREFIX] [--shift S]

Task 1491: what one Flash forward is made of. Inputs: the streaming profiler's ops CSV of one job (one row per
device and op id; written at mesh close) and the op-id records of prof1491.py (which tt_dit module and which ttnn op
enqueued each op id, and the op id at each DenoiseStep mark). Every forward advances the op id by the same count, so
forward k is the id range [op id at the end of step k-1, op id at the end of step k); forward 1 is the last such
count of ids of step 1 (after its set-up and compile ops). The host FIFOs keep only the newest profiler frames, so
only the last forwards have every row: a forward is used when it has a row for every (id, device) the fullest forward
has and its core count is within 0.1% of the largest. Per id: the median over the used forwards of the mean over the
devices of DEVICE KERNEL DURATION, and of the fastest and slowest device. Per device and forward: span (first kernel
start to last kernel end, from the cycle columns), busy (the union of the kernel intervals) and gap (span - busy: the
device waits for dispatch or the host). Buckets are named by the module path and op that hold them. Run through
fasth3-cpu with the tree's python and -I.
"""
import argparse
import collections
import json
import re
import sys

import numpy as np
import pandas as pd

WANT = {
    "DEVICE ID": "dev",
    "GLOBAL CALL COUNT": "g",
    "EXECUTION": "e",
    "CORE COUNT": "cores",
    "DEVICE KERNEL START CYCLE": "c0",
    "DEVICE KERNEL END CYCLE": "c1",
    "DEVICE KERNEL DURATION [ns]": "ns",
    "DEVICE KERNEL DURATION PER CORE AVG [ns]": "avg",
}

RULES = [  # (bucket, regex on "path | op", lower case); first match wins
    ("attention SDPA op (ring matmuls, softmax, ring gather)", r"\| ring_joint_scaled_dot_product_attention"),
    ("to_qkv (gather + matmul)", r"to_qkv"),
    ("to_out (gather + matmul)", r"to_out"),
    ("ff1 (gather + matmul)", r"transformerblock/colparallellinear \| "),
    ("ff2 (matmul + reduce-scatter)", r"transformerblock \| minimal_matmul_strided_reduce_scatter"),
    ("norms (norm1, norm2, norm_q, norm_k, norm_out)", r"rmsnorm"),
    ("heads split and join", r"\| (nlp_create_qkv_heads|concatenate_heads)"),
    ("scale, shift and gate matmuls of the blocks (12 a block)", r"\| matmul$"),
    ("in and out: projections, embeddings, AdaLN-out, sampler step", r"."),
]


def load(path):
    hdr = [h.strip() for h in open(path).readline().rstrip("\n").split(",")]
    if "GLOBAL CALL COUNT" not in hdr:
        sys.exit(f"no header in {path}")
    idx = sorted(hdr.index(k) for k in WANT)
    df = pd.read_csv(path, header=0, usecols=idx)
    df.columns = [WANT[hdr[i]] for i in idx]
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
    ap.add_argument("--unprofiled-ms", type=float, default=0.0)
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--out", default="")
    ap.add_argument("--shift", type=int, default=-1)
    a = ap.parse_args()
    J = json.load(open(a.prof))
    names = J["names"]
    df = load(a.csv)
    ndev = df.dev.nunique()
    lines = []

    def P(s=""):
        lines.append(s)

    P(f"csv rows {len(df)}, devices {ndev}, op ids {df.g.nunique()}, id range {df.g.min()}..{df.g.max()}, "
      f"executions 0..{df.e.max()}; hook records {len(J['recs'])}, op id at dump {J.get('opid')}")
    st = sorted((m["step"], m["opid"], m["pt"]) for m in J["marks"] if m.get("kind") == "DenoiseStep")
    if len(st) < 2:
        P("fewer than 2 DenoiseStep marks: no forward range")
        print("\n".join(lines))
        return 3
    n = st[1][1] - st[0][1]
    P(f"DenoiseStep marks: op ids {[s[1] for s in st]}; ids a forward {n}"
      + ("" if all(st[i + 1][1] - st[i][1] == n for i in range(len(st) - 1)) else " (NOT the same for every step)"))
    fw = {1: (st[0][1] - n, st[0][1], None)}
    for i in range(1, len(st)):
        fw[st[i][0]] = (st[i - 1][1], st[i][1], (st[i][2] - st[i - 1][2]) * 1e3)

    # op id -> module stack and op name (the innermost op record that holds the id)
    recs = sorted(J["recs"], key=lambda r: r[6])
    kids = collections.Counter(p for p, nm in names.values() if str(nm).isdigit())

    def lab(oid, cls):
        nm = names.get(str(oid))
        if not nm:
            return cls
        s = str(nm[1])
        return f"{'*' if s.isdigit() and kids[nm[0]] > 4 else s}:{cls}"

    def named(lo, hi):
        path, op, width = collections.defaultdict(list), {}, {}
        for k, nm, oid, i0, i1, d, _s in recs:
            if i1 <= lo or i0 >= hi:
                continue
            for g in range(max(i0, lo), min(i1, hi)):
                if k == "m":
                    path[g].append((d, lab(oid, nm)))
                elif g not in width or i1 - i0 < width[g]:
                    op[g], width[g] = nm.split(".")[-1], i1 - i0
        return ["/".join(x for _, x in sorted(path[g])) + " | " + op.get(g, "?") for g in range(lo, hi)]

    kl = max(fw)
    key = named(fw[kl][0], fw[kl][1])
    same = {k: sum(x == y for x, y in zip(named(fw[k][0], fw[k][1]), key)) for k in fw if k != kl}
    P(f"module path and op of each id from forward {kl}; same name at the same offset in the other forwards: {same}")
    att = [j for j, s in enumerate(key) if "ring_joint" in s]
    best = None
    for s in (0, 1):
        t = df[df.g.isin([fw[kl][0] + s + j for j in att])].ns.sum() / ndev / 1e6
        P(f"shift {s} (csv id = hook id + {s}): {t:.1f} ms under the {len(att)} attention ops of forward {kl}")
        if a.shift in (-1, s) and (best is None or t > best[0] or a.shift == s):
            best = (t, s)
    shift = best[1]

    # The cycle counters of a chip do not run at one rate (job 030: 1.35 per ns at a forward's first ops, 1.10-1.21
    # later in it), so times are the CSV's ns columns; cycles only order the kernels of a chip and size its gaps,
    # converted at that chip's rate over the forward (sum of kernel cycles / sum of kernel ns).
    def chip(x):
        cyc, ns = float((x.c1 - x.c0).sum()), float(x.ns.sum())
        u, rate = union(x.c0.to_numpy(), x.c1.to_numpy()), cyc / ns
        over = (cyc - u) / rate / 1e6
        return pd.Series({"busy": ns / 1e6 - over, "gap": (float(x.c1.max() - x.c0.min()) - u) / rate / 1e6, "over": over, "rate": rate})

    stat, sub = {}, {}
    for k, (lo, hi, wall) in sorted(fw.items()):
        d = df[(df.g >= lo + shift) & (df.g < hi + shift)]
        sub[k] = d
        per = pd.DataFrame([chip(x) for _, x in d.groupby("dev")]) if len(d) else pd.DataFrame(columns=["busy", "gap", "over", "rate"])
        per["span"] = per.busy + per.gap
        o = d.sort_values("g")
        o = o.assign(q=(10 * (o.g - lo - shift) // n))
        rq = o.groupby("q").apply(lambda x: float((x.c1 - x.c0).sum()) / max(float(x.ns.sum()), 1.0))
        stat[k] = dict(rows=len(d), pairs=len(d.drop_duplicates(["g", "dev"])), cores=int(d.cores.sum()), wall=wall,
                       ms=d.ns.sum() / ndev / 1e6, span=per.span.mean(), span_max=per.span.max(), busy=per.busy.mean(),
                       gap=per.gap.mean(), over=per.over.mean(), rate=[round(per.rate.min(), 4), round(per.rate.mean(), 4), round(per.rate.max(), 4)],
                       rate_by_tenth=[round(v, 3) for v in rq.tolist()])
    mp, mc = max(s["pairs"] for s in stat.values()), max(s["cores"] for s in stat.values())
    used = [k for k, s in stat.items() if s["pairs"] == mp and s["cores"] >= 0.999 * mc and k > 1]
    P(f"Forwards (ms; device times are means over the {ndev} devices):")
    P("  fwd   rows  (id,dev)     cores  op time  span  slowest span  busy   gap  overlap   wall  wall-span  used")
    for k, s in sorted(stat.items()):
        wl = f"{s['wall']:7.1f} {s['wall'] - s['span']:8.1f}" if s["wall"] else "      -        -"
        P(f"  {k:3d} {s['rows']:6d} {s['pairs']:8d} {s['cores']:9d} {s['ms']:8.1f} {s['span']:7.1f} {s['span_max']:9.1f} "
          f"{s['busy']:7.1f} {s['gap']:5.1f} {s['over']:7.1f} {wl}   {'yes' if k in used else 'no'}")
    if not used:
        P("no complete forward after the first: nothing to split")
        print("\n".join(lines))
        return 4

    cols = []
    for k in used:
        d = sub[k].assign(j=sub[k].g - fw[k][0] - shift)
        gd = d.groupby(["j", "dev"]).agg(ns=("ns", "sum"), avg=("avg", "sum"), cores=("cores", "max"))
        cols.append(gd.groupby("j").agg(mean=("ns", "mean"), max=("ns", "max"), min=("ns", "min"), avg=("avg", "mean"),
                                        cores=("cores", "mean"), devs=("ns", "size")))
    pg = pd.concat(cols).groupby(level=0).median().reindex(range(n)).fillna(0.0)
    rows = []
    for j, r in pg.iterrows():
        b = next(nm for nm, rx in RULES if re.search(rx, key[j].lower()))
        p, o = key[j].split(" | ")
        rows.append((j, p, o, b, r["mean"] / 1e6, r["max"] / 1e6, r["min"] / 1e6, r["avg"] / 1e6, r["cores"], r["devs"]))
    t = pd.DataFrame(rows, columns=["j", "path", "op", "bucket", "mean", "max", "min", "avg", "cores", "devs"])
    P(f"used forwards {used}; ids of a forward with no device row: {int((t.devs == 0).sum())}, on fewer than "
      f"{ndev} devices: {int(((t.devs > 0) & (t.devs < ndev)).sum())}")

    P()
    P(f"top {a.top} (module path, op) by ms a forward [programs, ms mean chip, ms slowest chip, ms a program, cores a chip]:")
    d = t.groupby(["path", "op"]).agg(n=("j", "size"), mean=("mean", "sum"), max=("max", "sum"), cores=("cores", "mean"))
    for (p, o), r in d.sort_values("mean", ascending=False).head(a.top).iterrows():
        P(f"  {int(r.n):4d} {r['mean']:8.1f} {r['max']:8.1f} {r['mean'] / r.n:7.2f} {r.cores:5.0f}  "
          f"{p.replace('MiniMaxH3Transformer3DModel', 'model').replace('MiniMaxH3TransformerBlock', 'block')[-70:]} | {o}")

    busy = float(t["mean"].sum())
    sm = {x: float(np.median([stat[k][x] for k in used])) for x in ("span", "span_max", "busy", "gap", "over", "wall")}
    P()
    P("BUCKETS, ms a forward (profiled run): programs, mean chip, share of the wall, fastest chip, slowest chip, per-core mean")
    bk = t.groupby("bucket").agg(n=("j", "size"), mean=("mean", "sum"), min=("min", "sum"), max=("max", "sum"), avg=("avg", "sum"))
    bk = bk.sort_values("mean", ascending=False)
    for b, r in bk.iterrows():
        P(f"  {b:58s} {int(r.n):5d} {r['mean']:8.1f} {100 * r['mean'] / sm['wall']:5.1f}% {r['min']:8.1f} {r['max']:8.1f} {r['avg']:8.1f}")
    gap, outside = sm["gap"], sm["wall"] - sm["span"]
    over = sm["wall"] - a.unprofiled_ms if a.unprofiled_ms else float("nan")
    P(f"  {'sum of the op buckets (kernel time, mean chip)':58s} {len(t):5d} {busy:8.1f} {100 * busy / sm['wall']:5.1f}%")
    P(f"  {'kernels that overlap on a chip (sum - union)':58s}       {-sm['over']:8.1f}")
    P(f"  {'device gaps between kernels (span - union, mean chip)':58s}       {gap:8.1f} {100 * gap / sm['wall']:5.1f}%")
    P(f"  {'host outside the device span (wall - span, mean chip)':58s}       {outside:8.1f} {100 * outside / sm['wall']:5.1f}%")
    P(f"  {'= wall of one profiled forward (DenoiseStep marks)':58s}       {sm['wall']:8.1f}")
    P(f"  {'profiler overhead (profiled - unprofiled wall)':58s}       {over:8.1f}")
    P(f"  {'unprofiled forward':58s}       {a.unprofiled_ms:8.1f}")
    P(f"  device span of one forward: mean chip {sm['span']:.1f}, slowest chip {sm['span_max']:.1f}")
    kk = used[-1]
    P(f"cycles per ns of the chips' counters, forward {kk}: slowest chip {stat[kk]['rate'][0]}, mean {stat[kk]['rate'][1]}, "
      f"fastest {stat[kk]['rate'][2]}; by tenth of the forward's ids, all chips: {stat[kk]['rate_by_tenth']}")
    res = {"csv": a.csv, "ids": n, "shift": shift, "ndev": ndev, "used": used, "forwards": stat,
           "buckets": {b: [int(r.n), round(r["mean"], 2), round(r["min"], 2), round(r["max"], 2)] for b, r in bk.iterrows()},
           "busy_ms": round(busy, 2), "gap_ms": round(gap, 2), "outside_ms": round(outside, 2), "wall_ms": round(sm["wall"], 2),
           "overlap_ms": round(sm["over"], 2), "span_ms": round(sm["span"], 2),
           "span_max_ms": round(sm["span_max"], 2), "unprofiled_ms": a.unprofiled_ms, "overhead_ms": round(over, 2)}
    if a.out:
        t.to_csv(a.out + ".ids.csv", index=False)
        json.dump(res, open(a.out + ".json", "w"), indent=1)
        open(a.out + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
