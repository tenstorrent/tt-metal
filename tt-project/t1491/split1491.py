#!/usr/bin/env python3
"""split1491.py <prof.json> <ops.csv> [--unprofiled-ms N] [--nexec N] [--top N] [--out PREFIX]

Task 1491: what one Flash forward is made of. Inputs: the streaming profiler's ops CSV of one job (one row per
device, op id and execution; written at mesh close) and the op-id records of prof1491.py (which tt_dit module and
which ttnn op enqueued each op id). A traced forward repeats the capture-time op ids at every replay, so the ids
with more than one execution are the traced programs; the group of ids with the largest device time is taken as the
transformer forward. Per id: the median over the replays (execution >= 1) of the mean over the devices of DEVICE
KERNEL DURATION, and of the slowest device. Per device and replay: span (first kernel start to last kernel end, from
the cycle columns), busy (sum of the op durations) and gap (span - busy: the device waits for dispatch or the host).
Buckets are named by the module path and op that hold them. Run through fasth3-cpu.
"""
import argparse
import collections
import json
import re
import sys

import pandas as pd

WANT = {
    "DEVICE ID": "dev",
    "GLOBAL CALL COUNT": "g",
    "EXECUTION": "e",
    "DEVICE KERNEL START CYCLE": "c0",
    "DEVICE KERNEL END CYCLE": "c1",
    "DEVICE KERNEL DURATION [ns]": "ns",
}

RULES = [  # (bucket, regex on "path | op", lower case); first match wins
    ("attention SDPA op (ring matmuls + softmax + ring gather)", r"\| .*(ring_joint|scaled_dot_product|sdpa)"),
    ("to_qkv", r"to_qkv|to_q:|to_k:|to_v:|qkv"),
    ("to_out", r"to_out"),
    ("ff1", r"ff1|net\.0|\bff\b.*(proj|linear_?1|fc1|up)|ff_up|fc1"),
    ("ff2", r"ff2|net\.2|\bff\b.*(linear_?2|fc2|down)|ff_down|fc2"),
    ("norms", r"\| .*norm|norm[^/]*$"),
    ("all-gather / CCL outside the attention op", r"\| .*(all_gather|reduce_scatter|mesh_partition|ccl)"),
    ("adds, scales and other elementwise", r"\| .*\.(add|subtract|multiply|mul|addcmul|div|neg|sum)\b"),
]


def load(path):
    skip = 0
    with open(path) as f:
        for line in f:
            if "GLOBAL CALL COUNT" in line:
                hdr = [h.strip() for h in line.rstrip("\n").split(",")]
                break
            skip += 1
        else:
            sys.exit(f"no header in {path}")
    idx = sorted(hdr.index(k) for k in WANT if k in hdr)
    df = pd.read_csv(path, header=None, skiprows=skip + 1, usecols=idx)
    df.columns = [WANT[hdr[i]] for i in idx]
    if "e" not in df:
        df = df.sort_values("c0")
        df["e"] = df.groupby(["dev", "g"]).cumcount()
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prof")
    ap.add_argument("csv")
    ap.add_argument("--unprofiled-ms", type=float, default=0.0)
    ap.add_argument("--nexec", type=int, default=0)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--out", default="")
    ap.add_argument("--shift", type=int, default=-1)
    a = ap.parse_args()
    J = json.load(open(a.prof))
    names, marks = J["names"], J["marks"]
    df = load(a.csv)
    ndev = df.dev.nunique()
    lines = []

    def P(s=""):
        lines.append(s)

    P(f"csv rows {len(df)}, devices {ndev}, op ids {df.g.nunique()}, id range {df.g.min()}..{df.g.max()}, "
      f"executions 0..{df.e.max()}; hook records {len(J['recs'])}, op id at dump {J.get('opid')}")
    per_g = df.groupby("g").agg(nex=("e", "max"), ns=("ns", "mean"))
    per_g["nex"] += 1
    gs = per_g.reset_index().groupby("nex").agg(ids=("g", "size"), lo=("g", "min"), hi=("g", "max"), ms=("ns", "sum"))
    gs["ms"] = gs["ms"] / 1e6
    P("ids by number of executions (ms = sum of the mean-chip durations of one execution):")
    for v, r in gs.iterrows():
        P(f"  executions {int(v):3d}: {int(r.ids):6d} ids, range {int(r.lo)}..{int(r.hi)}, {r.ms:9.1f} ms")
    cand = gs[gs.index > 1]
    if cand.empty:
        P("no id ran more than once: no trace replay in this CSV")
        print("\n".join(lines))
        return 3
    v = a.nexec or int(cand.ms.idxmax())
    ids = per_g.index[per_g.nex == v]
    sub = df[df.g.isin(ids) & ((df.e >= 1) | (v < 3))].copy()
    gmin, gmax = int(ids.min()), int(ids.max())
    P(f"forward group: executions {v}, {len(ids)} ids {gmin}..{gmax}; replays used: {sorted(sub.e.unique())}")

    ge = sub.groupby(["g", "e"]).ns.agg(["mean", "max", "min", "count"])
    short = int((ge["count"] < ndev).sum())
    full = int((ge["count"] == ndev).sum())
    P(f"(id, replay) pairs: {len(ge)}; on all {ndev} devices: {full}; on fewer: {short} "
      f"(device counts seen: {sorted(ge['count'].unique())[:8]})")
    pg = ge.groupby("g").median()

    # device span, busy and gap per replay
    w = sub[sub.ns > 0]
    cpn = float(((w.c1 - w.c0) / w.ns).median())
    sub["b"] = sub.c1 - sub.c0
    de = sub.groupby(["dev", "e"]).agg(c0=("c0", "min"), c1=("c1", "max"), b=("b", "sum"), ns=("ns", "sum"), n=("g", "size"))
    de["span"] = (de.c1 - de.c0) / cpn / 1e6
    de["busy"] = de.b / cpn / 1e6
    de["gap"] = de.span - de.busy
    P(f"cycles per ns {cpn:.4f}; per replay over the devices (ms): span mean / slowest, busy mean, gap mean, ops per device")
    pe = de.groupby("e").agg(span=("span", "mean"), span_max=("span", "max"), busy=("busy", "mean"), gap=("gap", "mean"), n=("n", "mean"))
    for e, r in pe.iterrows():
        P(f"  replay {int(e):2d}: span {r.span:8.1f} / {r.span_max:8.1f}, busy {r.busy:8.1f}, gap {r.gap:7.1f}, ops {r.n:.0f}")
    med = pe.median()

    # op id -> module stack and op name
    recs = sorted(J["recs"], key=lambda r: r[6])
    kids = collections.Counter(p for p, n in names.values() if str(n).isdigit())

    def lab(oid, cls, collapse):
        n = names.get(str(oid))
        if not n:
            return cls
        nm = str(n[1])
        if collapse and nm.isdigit() and kids[n[0]] > 4:
            nm = "*"
        return f"{nm}:{cls}"

    def build(shift):
        raw, col, op = collections.defaultdict(list), collections.defaultdict(list), {}
        for k, nm, oid, i0, i1, _d, _s in recs:
            lo, hi = max(i0 + shift, gmin), min(i1 + shift, gmax + 1)
            if lo >= hi:
                continue
            if k == "m":
                lr, lc = lab(oid, nm, False), lab(oid, nm, True)
                for g in range(lo, hi):
                    raw[g].append(lr)
                    col[g].append(lc)
            else:
                for g in range(lo, hi):
                    op[g] = nm
        return raw, col, op

    best = None
    for s in (0, 1):
        raw, col, op = build(s)
        t = collections.Counter()
        for g, r in pg.iterrows():
            t[op.get(int(g), "?")] += r["mean"]
        top = t.most_common(3)
        cov = sum(1 for g in ids if int(g) in op)
        att = sum(x for n, x in t.items() if re.search(r"ring_joint|scaled_dot|sdpa|attention", n.lower()))
        P(f"shift {s}: ids with an op record {cov}/{len(ids)}; time under attention-named ops {att / 1e6:.1f} ms; "
          f"top ops: " + ", ".join(f"{n.split('.')[-1]} {x / 1e6:.0f} ms" for n, x in top))
        if a.shift in (-1, s) and (best is None or att > best[0] or a.shift == s):
            best = (att, s, raw, col, op)
    _att, shift, raw, col, op = best
    P(f"used: op ids of a call are [before + {shift}, after + {shift})")

    rows = []
    for g, r in pg.iterrows():
        g = int(g)
        o = op.get(g, "?")
        key = ("/".join(raw.get(g, [])) + " | " + o).lower()
        b = next((n for n, rx in RULES if re.search(rx, key)), "other: " + o.split(".")[-1])
        rows.append((g, "/".join(col.get(g, [])), o, b, r["mean"] / 1e6, r["max"] / 1e6, r["min"] / 1e6))
    t = pd.DataFrame(rows, columns=["g", "path", "op", "bucket", "mean", "max", "min"])

    P()
    P(f"top {a.top} (module path, op) by mean-chip ms a forward [programs a forward, ms mean chip, ms slowest chip]:")
    d = t.groupby(["path", "op"]).agg(n=("g", "size"), mean=("mean", "sum"), max=("max", "sum")).sort_values("mean", ascending=False)
    for (p, o), r in d.head(a.top).iterrows():
        P(f"  {int(r.n):5d} {r['mean']:8.1f} {r['max']:8.1f}  {p[-110:]} | {o.split('.')[-1]}")

    P()
    P("BUCKETS, ms a forward (profiled run): programs, mean chip, fastest chip, slowest chip")
    bk = t.groupby("bucket").agg(n=("g", "size"), mean=("mean", "sum"), min=("min", "sum"), max=("max", "sum")).sort_values("mean", ascending=False)
    for b, r in bk.iterrows():
        P(f"  {b:58s} {int(r.n):5d} {r['mean']:8.1f} {r['min']:8.1f} {r['max']:8.1f}")
    busy = float(t["mean"].sum())
    P(f"  {'sum of the op buckets (device busy, mean chip)':58s} {len(t):5d} {busy:8.1f}")
    P(f"  {'device gaps between ops (span - busy, mean chip)':58s}       {med.gap:8.1f}")
    P(f"  {'device span of one forward (mean chip / slowest chip)':58s}       {med.span:8.1f} {med.span_max:8.1f}")

    # wall time of the forwards from the driver's marks
    steps = collections.defaultdict(list)
    for m in marks:
        if m.get("kind") in ("DenoiseStep", "SectionStart", "SectionEnd"):
            steps[m["clip"]].append((m["pt"], m.get("kind"), m.get("step"), m.get("name")))
    wall = []
    for clip, ev in steps.items():
        prev, out = None, []
        for pt, kind, step, name in ev:
            if kind == "SectionStart" and name == "denoising":
                prev = pt
            if kind == "DenoiseStep" and prev is not None:
                out.append(round(pt - prev, 3))
                prev = pt
        P(f"wall s per forward, {clip}: {out}")
        wall.append(out)
    res = {"csv": a.csv, "nexec": v, "ids": len(ids), "shift": shift, "ndev": ndev, "short_pairs": short,
           "buckets": {b: [int(r.n), round(r["mean"], 2), round(r["min"], 2), round(r["max"], 2)] for b, r in bk.iterrows()},
           "busy_ms": round(busy, 2), "gap_ms": round(float(med.gap), 2), "span_ms": round(float(med.span), 2),
           "span_max_ms": round(float(med.span_max), 2), "wall": wall, "unprofiled_ms": a.unprofiled_ms}
    if a.out:
        t.to_csv(a.out + ".ids.csv", index=False)
        json.dump(res, open(a.out + ".json", "w"), indent=1)
        open(a.out + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
