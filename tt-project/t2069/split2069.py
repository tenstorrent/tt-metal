#!/usr/bin/env python3
"""split2069.py <prof.json> <ops.csv> [--unprofiled-ms N | --unprofiled-json CLIP.json ...] [--first-forward N] [--top N] [--out PREFIX] [--shift S]

Task 2069: the time split of one late forward of the sparse-attention Flash clip. A copy of
tt-project/t1675/split1675.py; changed:
- RULES: seven buckets (attention compute, to_qkv/to_out, mlp ff1+ff2, communication, norms, tile padding/layout,
  rest), first match wins, on the label "module path | op" in lower case (path: the module stack joined by "/", each
  module "attribute:Class" or "Class"; op: the last part of the ttnn op's python name, e.g. sparse_ring_sdpa).
- the shift search finds the attention ops by "ring_joint" or "sparse_ring_sdpa" (ttnn.transformer.sparse_ring_sdpa).
- the clip has 6 DenoiseStep marks: forwards 1-2 are the coarse stage, forward 3 carries set-up, 4-6 are the steady
  late forwards. The ids a forward are the last forward's count; a forward is used only if it is >= --first-forward
  (default 4), has that many ids and is complete in the CSV (the profiler FIFO keeps only the newest 2-3 forwards).
- --unprofiled-json also reads drive2069.py's clip jsons (step_gaps) and uses forwards >= --first-forward only.
- a SPLIT table and, last, one line "SPLIT {json}": forwards used, per bucket ms a forward (mean over the used
  forwards, mean chip = the forward's kernel ns over all chips / chips), calls (op ids) a forward and ms a call, their
  sum, the wall of one profiled forward (marks, mean over the used forwards), the unprofiled forward, the profiler
  overhead (profiled - unprofiled wall), the residue (wall - sum of the buckets), and the fastest and slowest chip of
  attention compute and communication.
What follows is task 1675's text.

split1675.py (task 1675: split1637.py with the step marks of the dumped clip only) <prof.json> <ops.csv> [--unprofiled-ms N | --unprofiled-json CLIP.json ...] [--top N] [--out PREFIX] [--shift S]

Task 1637: what one Flash forward is made of, with the linears, the norms and the rest split finer. A copy of
tt-project/t1491/split1491.py: its text, tables, buckets and row names stay; added are
- ZONES: per bucket and per sub-row (module path and op; the norms by name; "in and out" by where the op sits in the
  forward: prologue = in the model before its first block, epilogue = in the model after its last block, sampler step =
  after the model's last op, step set-up = before its first), for one forward and the mean over the chips: the kernel
  time, the per-core min, avg and max kernel time, first-to-last kernel start, and the BRISC, NCRISC, TRISC0, TRISC1,
  TRISC2 kernel times (the CSV's columns, summed over the row's programs), then the fastest and the slowest chip (one
  chip's own sum over the row's programs; the BUCKETS table adds each program's fastest chip instead).
- SECTIONS: the same columns for the whole prologue, the blocks, the epilogue and the sampler step.
- --unprofiled-json: the unprofiled forward read from the result jsons of timed clips (drive1637.py, `step_t`): the
  mean of forwards 2.. of every clip; a clip's first forward is shown apart and joins the mean only if it is not slower.
What follows is task 1491's text (its prof1491.py is prof1637.py here).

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
MORE = {  # task 1637: the finer columns (an older CSV without one of them: that column reads nan)
    "DEVICE KERNEL DURATION PER CORE MIN [ns]": "cmin",
    "DEVICE KERNEL DURATION PER CORE MAX [ns]": "cmax",
    "DEVICE KERNEL FIRST TO LAST START [ns]": "f2l",
    "DEVICE BRISC KERNEL DURATION [ns]": "br",
    "DEVICE NCRISC KERNEL DURATION [ns]": "nc",
    "DEVICE TRISC0 KERNEL DURATION [ns]": "t0",
    "DEVICE TRISC1 KERNEL DURATION [ns]": "t1",
    "DEVICE TRISC2 KERNEL DURATION [ns]": "t2",
}
FINE = ["avg", "cmin", "cmax", "f2l", "br", "nc", "t0", "t1", "t2"]

# Task 2069: (bucket, regex on the label "path | op" in lower case); first match wins. A label, e.g.
# "minimaxh3transformer3dmodel/minimaxh3transformerblock/attn:minimaxh3attention/to_qkv:colparallellinear | all_gather_minimal_matmul_async";
# in task 1675, ff1 was "...transformerblock/colparallellinear | all_gather_minimal_matmul_async" and ff2
# "...transformerblock | minimal_matmul_strided_reduce_scatter_async". The blocks' scale/shift/gate "| matmul" go to rest.
RULES = [
    (
        "attention compute",
        r"\| (sparse_ring_sdpa|(exp_)?ring_joint_scaled_dot_product_attention|scaled_dot_product_attention|generic_op)$",
    ),
    ("to_qkv/to_out", r"to_qkv|to_out"),
    (
        "mlp ff1+ff2",
        r"transformerblock/(ff\w*:)?colparallellinear \| |transformerblock \| minimal_matmul_strided_reduce_scatter|feedforward",
    ),
    ("communication", r"\| (all_gather_async|all_gather|reduce_scatter\w*|mesh_partition)$"),
    ("norms", r"rmsnorm"),
    (
        "tile padding/layout",
        r"\| (embedding|slice_write|to_layout|typecast|slice|reshape|pad|nlp_create_qkv_heads|concatenate_heads)$",
    ),
    ("rest", r"."),
]


def load(path):
    hdr = [h.strip() for h in open(path).readline().rstrip("\n").split(",")]
    if "GLOBAL CALL COUNT" not in hdr:
        sys.exit(f"no header in {path}")
    both = {**WANT, **MORE}
    idx = sorted(hdr.index(k) for k in both if k in hdr)
    df = pd.read_csv(path, header=0, usecols=idx)
    df.columns = [both[hdr[i]] for i in idx]
    for c in MORE.values():
        if c not in df.columns:
            df[c] = np.nan
    return df


def unprofiled(paths, ff=2):
    """(ms of one unprofiled forward, the lines that say where it comes from) from result jsons of timed clips.
    Task 2069: also drive2069.py's jsons (step_gaps, s, forwards 2..); only forwards >= ff are used."""
    out, rest, first = [], [], []
    for p in paths:
        r = json.load(open(p))
        st = [float(x) for x in r.get("step_t") or []]
        if len(st) >= 3:
            d = [(b - a) * 1e3 for a, b in zip(st, st[1:])]
            f0 = r.get("marks", {}).get("denoising:start")
            f1 = (st[0] - f0) * 1e3 if f0 is not None and ff <= 1 else float("nan")
        else:
            d, f1 = [float(x) * 1e3 for x in r.get("step_gaps") or []], float("nan")
        d = d[max(ff, 2) - 2 :]
        if not d:
            out.append(f"  {p}: {len(st)} step times, no step gaps of forwards >= {ff}, not used")
            continue
        rest += d
        first.append(f1)
        out.append(
            f"  {r.get('clip') or r.get('name')}: rung {r.get('bucket')}, forwards {max(ff, 2)}.. {' '.join(f'{x:.1f}' for x in d)} ms, first forward "
            f"(from the section's start) {f1:.1f} ms, host load {(r.get('host') or {}).get('load1', float('nan')):.1f}, "
            f"first clip of its kind in the process: {r.get('first_of_kind_in_process')}, job {r.get('job')}"
        )
    if not rest:
        return 0.0, out + ["  no timed clip with step times: no unprofiled forward"]
    m = float(np.mean(rest))
    use = rest + [x for x in first if x == x and x <= 1.02 * m]
    ms = float(np.mean(use))
    f = float(np.nanmean(first)) if any(x == x for x in first) else float("nan")
    out.append(
        f"  unprofiled forward: {ms:.1f} ms = mean of {len(use)} forwards of {len(first)} clips (forwards {max(ff, 2)}..: {m:.1f} ms, "
        f"min {min(rest):.1f}, max {max(rest):.1f}; first forwards: {f:.1f} ms, {'in' if len(use) > len(rest) else 'not in'} the mean)"
    )
    return ms, out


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
    ap.add_argument("--unprofiled-json", nargs="*", default=[])
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--out", default="")
    ap.add_argument("--shift", type=int, default=-1)
    ap.add_argument("--first-forward", type=int, default=4, help="task 2069: use no forward before this one (1-based)")
    a = ap.parse_args()
    J = json.load(open(a.prof))
    names = J["names"]
    df = load(a.csv)
    ndev = df.dev.nunique()
    lines = []

    def P(s=""):
        lines.append(s)

    if a.unprofiled_json:
        a.unprofiled_ms, said = unprofiled(a.unprofiled_json, a.first_forward)
        P("Unprofiled forward, from the timed clips' result jsons:")
        for x in said:
            P(x)

    P(
        f"csv rows {len(df)}, devices {ndev}, op ids {df.g.nunique()}, id range {df.g.min()}..{df.g.max()}, "
        f"executions 0..{df.e.max()}; hook records {len(J['recs'])}, op id at dump {J.get('opid')}"
    )
    st = sorted(
        (m["step"], m["opid"], m["pt"])
        for m in J["marks"]
        if m.get("kind") == "DenoiseStep" and m.get("clip") == J.get("clip")
    )  # task 1675: this clip's marks only
    if len(st) < 2:
        P("fewer than 2 DenoiseStep marks: no forward range")
        print("\n".join(lines))
        return 3
    lens = [st[i + 1][1] - st[i][1] for i in range(len(st) - 1)]
    n = lens[-1]  # task 2069: the last forward's count (forwards 1-2 are the coarse stage, forward 3 carries set-up)
    P(
        f"DenoiseStep marks: op ids {[s[1] for s in st]}; ids a forward {n} (the last forward's)"
        + ("" if all(x == n for x in lens) else f" (NOT the same for every step: forwards 2.. {lens})")
    )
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
    att = [j for j, s in enumerate(key) if "ring_joint" in s or "sparse_ring_sdpa" in s]  # task 2069: the sparse op too
    if not att:
        P(
            "NO attention op (ring_joint, sparse_ring_sdpa) in the last forward: the shift search below has nothing to weigh"
        )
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
        return pd.Series(
            {
                "busy": ns / 1e6 - over,
                "gap": (float(x.c1.max() - x.c0.min()) - u) / rate / 1e6,
                "over": over,
                "rate": rate,
            }
        )

    stat, sub = {}, {}
    for k, (lo, hi, wall) in sorted(fw.items()):
        d = df[(df.g >= lo + shift) & (df.g < hi + shift)]
        sub[k] = d
        per = (
            pd.DataFrame([chip(x) for _, x in d.groupby("dev")])
            if len(d)
            else pd.DataFrame(columns=["busy", "gap", "over", "rate"])
        )
        per["span"] = per.busy + per.gap
        o = d.sort_values("g")
        o = o.assign(q=(10 * (o.g - lo - shift) // n))
        rq = o.groupby("q").apply(lambda x: float((x.c1 - x.c0).sum()) / max(float(x.ns.sum()), 1.0))
        stat[k] = dict(
            rows=len(d),
            pairs=len(d.drop_duplicates(["g", "dev"])),
            cores=int(d.cores.sum()),
            wall=wall,
            ms=d.ns.sum() / ndev / 1e6,
            span=per.span.mean(),
            span_max=per.span.max(),
            busy=per.busy.mean(),
            gap=per.gap.mean(),
            over=per.over.mean(),
            rate=[round(per.rate.min(), 4), round(per.rate.mean(), 4), round(per.rate.max(), 4)],
            rate_by_tenth=[round(v, 3) for v in rq.tolist()],
        )
    # task 2069: only forwards >= --first-forward with the last forward's id count; complete = as full as the fullest of them
    cand = [k for k in stat if k >= a.first_forward and k > 1 and fw[k][1] - fw[k][0] == n]
    mp = max((stat[k]["pairs"] for k in cand), default=0)
    mc = max((stat[k]["cores"] for k in cand), default=0)
    used = [k for k in cand if mp > 0 and stat[k]["pairs"] == mp and stat[k]["cores"] >= 0.999 * mc]
    P(f"Forwards (ms; device times are means over the {ndev} devices):")
    P("  fwd   rows  (id,dev)     cores  op time  span  slowest span  busy   gap  overlap   wall  wall-span  used")
    for k, s in sorted(stat.items()):
        wl = f"{s['wall']:7.1f} {s['wall'] - s['span']:8.1f}" if s["wall"] else "      -        -"
        P(
            f"  {k:3d} {s['rows']:6d} {s['pairs']:8d} {s['cores']:9d} {s['ms']:8.1f} {s['span']:7.1f} {s['span_max']:9.1f} "
            f"{s['busy']:7.1f} {s['gap']:5.1f} {s['over']:7.1f} {wl}   {'yes' if k in used else 'no'}"
        )
    P(
        f"forwards used: {used} (of the forwards >= {a.first_forward} with {n} ids: {cand}; a used one has {mp} (id, device) "
        f"rows, {n * ndev} if every id ran on every chip)"
    )
    if not used:
        P(f"no complete forward >= {a.first_forward}: nothing to split")
        print("\n".join(lines))
        return 4

    cols = []
    for k in used:
        d = sub[k].assign(j=sub[k].g - fw[k][0] - shift)
        gd = d.groupby(["j", "dev"]).agg(ns=("ns", "sum"), avg=("avg", "sum"), cores=("cores", "max"))
        cols.append(
            gd.groupby("j").agg(
                mean=("ns", "mean"),
                max=("ns", "max"),
                min=("ns", "min"),
                avg=("avg", "mean"),
                cores=("cores", "mean"),
                devs=("ns", "size"),
            )
        )
    pg = pd.concat(cols).groupby(level=0).median().reindex(range(n)).fillna(0.0)
    rows = []
    for j, r in pg.iterrows():
        b = next(nm for nm, rx in RULES if re.search(rx, key[j].lower()))
        p, o = key[j].split(" | ")
        rows.append(
            (j, p, o, b, r["mean"] / 1e6, r["max"] / 1e6, r["min"] / 1e6, r["avg"] / 1e6, r["cores"], r["devs"])
        )
    t = pd.DataFrame(rows, columns=["j", "path", "op", "bucket", "mean", "max", "min", "avg", "cores", "devs"])
    P(
        f"used forwards {used}; ids of a forward with no device row: {int((t.devs == 0).sum())}, on fewer than "
        f"{ndev} devices: {int(((t.devs > 0) & (t.devs < ndev)).sum())}"
    )

    P()
    P(
        f"top {a.top} (module path, op) by ms a forward [programs, ms mean chip, ms slowest chip, ms a program, cores a chip]:"
    )
    d = t.groupby(["path", "op"]).agg(
        n=("j", "size"), mean=("mean", "sum"), max=("max", "sum"), cores=("cores", "mean")
    )
    for (p, o), r in d.sort_values("mean", ascending=False).head(a.top).iterrows():
        P(
            f"  {int(r.n):4d} {r['mean']:8.1f} {r['max']:8.1f} {r['mean'] / r.n:7.2f} {r.cores:5.0f}  "
            f"{p.replace('MiniMaxH3Transformer3DModel', 'model').replace('MiniMaxH3TransformerBlock', 'block')[-70:]} | {o}"
        )

    busy = float(t["mean"].sum())
    sm = {x: float(np.median([stat[k][x] for k in used])) for x in ("span", "span_max", "busy", "gap", "over", "wall")}
    P()
    P(
        "BUCKETS, ms a forward (profiled run): programs, mean chip, share of the wall, fastest chip, slowest chip, per-core mean"
    )
    bk = t.groupby("bucket").agg(
        n=("j", "size"), mean=("mean", "sum"), min=("min", "sum"), max=("max", "sum"), avg=("avg", "sum")
    )
    bk = bk.sort_values("mean", ascending=False)
    for b, r in bk.iterrows():
        P(
            f"  {b:58s} {int(r.n):5d} {r['mean']:8.1f} {100 * r['mean'] / sm['wall']:5.1f}% {r['min']:8.1f} {r['max']:8.1f} {r['avg']:8.1f}"
        )
    gap, outside = sm["gap"], sm["wall"] - sm["span"]
    over = sm["wall"] - a.unprofiled_ms if a.unprofiled_ms else float("nan")
    P(
        f"  {'sum of the op buckets (kernel time, mean chip)':58s} {len(t):5d} {busy:8.1f} {100 * busy / sm['wall']:5.1f}%"
    )
    P(f"  {'kernels that overlap on a chip (sum - union)':58s}       {-sm['over']:8.1f}")
    P(
        f"  {'device gaps between kernels (span - union, mean chip)':58s}       {gap:8.1f} {100 * gap / sm['wall']:5.1f}%"
    )
    P(
        f"  {'host outside the device span (wall - span, mean chip)':58s}       {outside:8.1f} {100 * outside / sm['wall']:5.1f}%"
    )
    P(f"  {'= wall of one profiled forward (DenoiseStep marks)':58s}       {sm['wall']:8.1f}")
    P(f"  {'profiler overhead (profiled - unprofiled wall)':58s}       {over:8.1f}")
    P(f"  {'unprofiled forward':58s}       {a.unprofiled_ms:8.1f}")
    P(f"  device span of one forward: mean chip {sm['span']:.1f}, slowest chip {sm['span_max']:.1f}")
    kk = used[-1]
    P(
        f"cycles per ns of the chips' counters, forward {kk}: slowest chip {stat[kk]['rate'][0]}, mean {stat[kk]['rate'][1]}, "
        f"fastest {stat[kk]['rate'][2]}; by tenth of the forward's ids, all chips: {stat[kk]['rate_by_tenth']}"
    )

    # ---- task 1637: the finer columns of each id, where the id sits in the forward, and the two tables of them
    fine = []
    for k in used:
        d = sub[k].assign(j=sub[k].g - fw[k][0] - shift)
        fine.append(d.groupby(["j", "dev"])[FINE[1:]].sum().groupby("j").mean())
    fg = pd.concat(fine).groupby(level=0).median().reindex(range(n)).fillna(0.0) / 1e6
    for c in FINE[1:]:
        t[c] = fg[c].to_numpy() if df[c].notna().any() else np.nan
    blk = [j for j, p in enumerate(t.path) if "transformerblock" in p.lower()]
    root = t.path[blk[0]].split("/")[0] if blk else None
    mod = [j for j, p in enumerate(t.path) if p.split("/")[0] == root]

    def where(j, p):
        if not blk:
            return "?"
        if p.split("/")[0] != root:
            return (
                "step set-up (before the model)"
                if j < mod[0]
                else "sampler step (after the model)"
                if j > mod[-1]
                else "outside the model, between its ops"
            )
        if "transformerblock" in p.lower():
            return "blocks"
        return (
            "prologue (model, before block 1)"
            if j < blk[0]
            else "epilogue (model, after the last block)"
            if j > blk[-1]
            else "model, between the blocks"
        )

    def short(p):
        return p.replace("MiniMaxH3Transformer3DModel", "model").replace("MiniMaxH3TransformerBlock", "block")

    t["where"] = [where(j, p) for j, p in zip(t.j, t.path)]
    t["sub"] = [f"{short(p)} | {o}" for p, o in zip(t.path, t.op)]

    def chips(
        label,
    ):  # label per id -> ms of the fastest and of the slowest chip (a chip's own sum over the label's ids)
        got = []
        for k in used:
            d = sub[k]
            lab = (d.g - fw[k][0] - shift).map(label).rename("lab")
            got.append((d.groupby([lab, d.dev]).ns.sum() / 1e6).groupby(level=0).agg(lo="min", hi="max"))
        return pd.concat(got).groupby(level=0).median()

    def table(by):  # rows of `by` (a list of columns of t): the sums of the fine columns, and the chips
        g = t.groupby(by).agg(
            n=("j", "size"),
            first=("j", "min"),
            mean=("mean", "sum"),
            cores=("cores", "mean"),
            **{c: (c, lambda x: x.sum(min_count=1)) for c in FINE},
        )
        lab = t[by].astype(str).agg(" @@ ".join, axis=1)
        ch = chips(dict(zip(t.j, lab)))
        g["lab"] = [" @@ ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in g.index]
        return g.join(ch, on="lab")

    HEAD = (
        "programs, kernel, per-core min, per-core avg, per-core max, first-to-last start, BRISC, NCRISC, TRISC0, "
        "TRISC1, TRISC2, fastest chip, slowest chip, cores a chip"
    )

    def row(label, r, ind=0):
        label = " " * ind + (label if len(label) + ind <= 70 else ".." + label[-(68 - ind) :])
        return (
            f"  {label:70s} {int(r.n):5d} {r['mean']:8.2f} {r.cmin:8.2f} {r['avg']:8.2f} {r.cmax:8.2f} {r.f2l:6.2f} "
            f"{r.br:8.2f} {r.nc:8.2f} {r.t0:8.2f} {r.t1:8.2f} {r.t2:8.2f} {r.lo:8.2f} {r.hi:8.2f} {r.cores:5.0f}"
        )

    zb, zs, zw = table(["bucket"]), table(["bucket", "sub"]), table(["bucket", "where"])
    zws = table(["bucket", "where", "sub"])
    last = RULES[-1][0]
    P()
    P(f"ZONES, ms a forward (profiled run), mean over the {ndev} chips, a row is the sum of its programs:")
    P(f"  {HEAD}")
    for b, r in zb.sort_values("mean", ascending=False).iterrows():
        P(row(b, r))
        if b == last:  # in and out: by where the op sits in the forward, then by module path and op
            for (_, w), rw in zw.loc[[b]].sort_values("first").iterrows():
                P(row(w, rw, 2))
                for (_, _, sb), rs in (
                    zws.loc[[b]].xs(w, level="where", drop_level=False).sort_values("mean", ascending=False).iterrows()
                ):
                    P(row(sb, rs, 4))
        elif len(zs.loc[[b]]) > 1:
            for (_, sb), rs in zs.loc[[b]].sort_values("mean", ascending=False).iterrows():
                P(row(sb, rs, 2))
    sw, swb = table(["where"]), table(["where", "bucket"])
    P()
    P("SECTIONS of one forward, in their order (same columns); under a section that is not the blocks, its buckets:")
    for w, r in sw.sort_values("first").iterrows():
        P(row(w, r))
        if w != "blocks":
            for (_, b), rb in swb.loc[[w]].sort_values("mean", ascending=False).iterrows():
                P(row(b, rb, 2))
    P(
        "  per-RISC and per-core columns are the CSV's own (a program's value on a chip: the longest kernel of that RISC, "
        "and the cores' min, avg and max of their kernel time), averaged over the chips and added over the row's programs"
    )

    def plain(g):
        return {
            r.lab: {
                c: (None if r[c] != r[c] else round(float(r[c]), 3)) for c in ["n", "mean", *FINE, "lo", "hi", "cores"]
            }
            for _, r in g.iterrows()
        }

    res = {
        "csv": a.csv,
        "ids": n,
        "shift": shift,
        "ndev": ndev,
        "used": used,
        "forwards": stat,
        "zones": plain(zb),
        "zone_rows": plain(zs),
        "in_out": plain(zws[zws.index.get_level_values(0) == last]),
        "sections": plain(sw),
        "section_buckets": plain(swb),
        "buckets": {
            b: [int(r.n), round(r["mean"], 2), round(r["min"], 2), round(r["max"], 2)] for b, r in bk.iterrows()
        },
        "busy_ms": round(busy, 2),
        "gap_ms": round(gap, 2),
        "outside_ms": round(outside, 2),
        "wall_ms": round(sm["wall"], 2),
        "overlap_ms": round(sm["over"], 2),
        "span_ms": round(sm["span"], 2),
        "span_max_ms": round(sm["span_max"], 2),
        "unprofiled_ms": a.unprofiled_ms,
        "overhead_ms": round(over, 2),
    }
    # Per chip: the rate of its counter and its own sum of each bucket and section, to read what a chip-to-chip skew
    # follows (a gather waits for the slowest chip's last op: a chip that is early there shows the wait as op time).
    cb = []
    for k in used:
        d, j = sub[k], sub[k].g - fw[k][0] - shift
        x = pd.concat(
            [
                (d.groupby([d.dev, j.map(dict(zip(t.j, t[c])))]).ns.sum() / 1e6).unstack(fill_value=0.0)
                for c in ("bucket", "where")
            ],
            axis=1,
        )
        x["rate"] = d.groupby("dev").apply(lambda v: float((v.c1 - v.c0).sum()) / float(v.ns.sum()))
        cb.append(x)
    cb = pd.concat(cb).groupby(level=0).median().sort_values("rate")
    P()
    P(
        f"CHIPS, ms a forward of a chip's own ops, the {len(cb)} chips ordered by their counter's rate (cycles per ns, "
        f"{cb.rate.iloc[0]:.4f} to {cb.rate.iloc[-1]:.4f}):"
    )
    P(
        "  Pearson r with the rate, slowest-rate chip, mean of the 4 slowest, mean of all, mean of the 4 fastest, fastest-rate chip"
    )
    for c in [c for c in cb.columns if c != "rate"]:
        v = cb[c]
        P(
            f"  {str(c)[:58]:58s} {np.corrcoef(cb.rate, v)[0, 1]:+6.2f} {v.iloc[0]:9.2f} {v.iloc[:4].mean():9.2f} {v.mean():9.2f} {v.iloc[-4:].mean():9.2f} {v.iloc[-1]:9.2f}"
        )

    # ---- task 2069: per bucket, the mean over the used forwards of a forward's kernel ms (all chips' ns / chips), its
    # op ids with a device row (calls), ms a call; the fastest and slowest chip are ZONES' (a chip's own sum, median).
    def r2(x, k=2):
        return None if x is None or x != x else round(float(x), k)

    bn = [nm for nm, _ in RULES]
    bmap = dict(zip(t.j, t.bucket))
    msf, clf = {}, {}
    for k in used:
        d = sub[k]
        b = (d.g - fw[k][0] - shift).map(bmap).rename("b")
        msf[k] = (d.groupby(b).ns.sum() / ndev / 1e6).reindex(bn, fill_value=0.0)
        clf[k] = d.groupby(b).g.nunique().reindex(bn, fill_value=0)
    msf, clf = pd.DataFrame(msf).mean(axis=1), pd.DataFrame(clf).mean(axis=1)
    wall = float(np.mean([stat[k]["wall"] for k in used]))
    tot = float(msf.sum())
    unp = a.unprofiled_ms or None
    ovh = wall - unp if unp else None
    lohi = {b: (zb.loc[b, "lo"], zb.loc[b, "hi"]) if b in zb.index else (float("nan"), float("nan")) for b in bn}
    spl = {
        "forwards_used": used,
        "first_forward": a.first_forward,
        "ids_a_forward": n,
        "buckets": {
            b: {
                "ms_a_forward": r2(msf[b]),
                "calls_a_forward": r2(clf[b], 1),
                "ms_a_call": r2(msf[b] / clf[b], 4) if clf[b] else None,
            }
            for b in bn
        },
        "sum_ms": r2(tot),
        "wall_ms": r2(wall),
        "unprofiled_ms": r2(unp),
        "overhead_ms": r2(ovh),
        "residue_ms": r2(wall - tot),
        "chips": {
            b: {"fastest_ms": r2(lohi[b][0]), "slowest_ms": r2(lohi[b][1])}
            for b in ("attention compute", "communication")
        },
    }
    res["split"] = spl
    P()
    P(
        f"SPLIT of one forward, forwards {used} (>= {a.first_forward}), mean over them, mean chip; fastest and slowest chip: "
        f"a chip's own sum of the bucket"
    )
    P(
        f"  {'bucket':24s} {'ms a fwd':>9s} {'share':>6s} {'calls':>7s} {'ms a call':>9s} {'fastest':>8s} {'slowest':>8s}"
    )
    for b in bn:
        mc_ = msf[b] / clf[b] if clf[b] else float("nan")
        P(
            f"  {b:24s} {msf[b]:9.1f} {100 * msf[b] / wall:5.1f}% {clf[b]:7.1f} {mc_:9.3f} {lohi[b][0]:8.1f} {lohi[b][1]:8.1f}"
        )
    P(f"  {'sum of the buckets':24s} {tot:9.1f} {100 * tot / wall:5.1f}%")
    P(
        f"  {'residue (wall - sum)':24s} {wall - tot:9.1f} {100 * (wall - tot) / wall:5.1f}%  (device gaps, overlap, host outside the span)"
    )
    P(f"  {'wall, profiled (marks)':24s} {wall:9.1f}")
    P(f"  {'unprofiled forward':24s} {unp if unp else float('nan'):9.1f}")
    P(f"  {'profiler overhead':24s} {ovh if ovh is not None else float('nan'):9.1f}  (profiled - unprofiled wall)")
    P("SPLIT " + json.dumps(spl))
    if a.out:
        t.to_csv(a.out + ".ids.csv", index=False)
        cb.to_csv(a.out + ".chips.csv")
        json.dump(res, open(a.out + ".json", "w"), indent=1)
        open(a.out + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
