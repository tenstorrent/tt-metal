#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Compare LLK perf arms to the perf-claim-judge report standard.

An arm is a directory with two or more CI runs of one commit:
    <arm>/run<k>/**/<module>.post.csv
This is the layout `perf_bisect.py measure --work-dir` writes.

    judge_compare.py ARM_BASE ARM_1 [ARM_2 ...] [--claimed QUERY] [--json OUT]

With more than two arms it compares each arm with the one before it (a stack,
layer by layer) and then the first with the last (the whole change).

For each module, marker and run type it gives: points, geomean ratio new/old
with a bootstrap 95 % CI, median, p10, p90, and the points the gate rule calls
better or worse. Each arm also gets its noise floor: the points where its own
runs disagree under the same rule. A change smaller than the noise floor is
not a result.

--claimed takes a pandas query over the config columns (for example
"tile_cnt >= 8"). The configs it selects are the ones the PR claims; the
others are held out. A gain only in the claimed configs is REAL-NARROW.
"""

import argparse
import glob
import json
import pathlib
import sys

import numpy as np
import pandas as pd

THRESHOLD = 0.02
MIN_CYCLES = 30.0
BOOT = 2000


def load_arm(arm):
    """Return {module: (median frame, per-run frame, key columns)}."""
    out = {}
    files = glob.glob(f"{arm}/run*/**/*.post.csv", recursive=True)
    by_mod = {}
    for f in files:
        rel = pathlib.Path(f).relative_to(arm)
        by_mod.setdefault(pathlib.Path(f).name[: -len(".post.csv")], []).append(
            (rel.parts[0], f)
        )
    for mod, items in by_mod.items():
        frames = []
        for run, f in items:
            d = pd.read_csv(f)
            d["run"] = run
            frames.append(d)
        d = pd.concat(frames, ignore_index=True)
        vals = [c for c in d.columns if c.startswith(("mean(", "TEXT_SIZE("))]
        keys = [c for c in d.columns if c not in vals and c != "run"]
        per_run = d.groupby(keys + ["run"], dropna=False)[vals].median().reset_index()
        med = per_run.groupby(keys, dropna=False)[vals].median().reset_index()
        out[mod] = (med, per_run, keys)
    return out


def fires(old, new):
    r = new / old
    return (abs(r - 1) > THRESHOLD) & (abs(new - old) > MIN_CYCLES)


def noise_floor(arm_data, mod, marker, rt):
    if mod not in arm_data:
        return None
    _, per_run, keys = arm_data[mod]
    col = f"mean({rt})"
    if col not in per_run:
        return None
    d = per_run[per_run.marker == marker]
    runs = sorted(d.run.unique())
    if len(runs) < 2:
        return None
    k = [x for x in keys]
    a = d[d.run == runs[0]][k + [col]]
    b = d[d.run == runs[1]][k + [col]]
    m = a.merge(b, on=k, suffixes=("_a", "_b")).dropna()
    if m.empty:
        return None
    return dict(n=len(m), fires=int(fires(m[col + "_a"], m[col + "_b"]).sum()))


def stats(old, new, rng):
    r = (new / old).to_numpy()
    lr = np.log(r)
    idx = rng.integers(0, len(lr), size=(BOOT, len(lr)))
    boot = np.exp(lr[idx].mean(axis=1))
    f = fires(old, new).to_numpy()
    return dict(
        n=int(len(r)),
        geo=float(np.exp(lr.mean())),
        ci_lo=float(np.quantile(boot, 0.025)),
        ci_hi=float(np.quantile(boot, 0.975)),
        med=float(np.median(r)),
        p10=float(np.quantile(r, 0.1)),
        p90=float(np.quantile(r, 0.9)),
        better=int(((r < 1) & f).sum()),
        worse=int(((r > 1) & f).sum()),
    )


def compare(A, B, claimed, rng):
    rows = []
    for mod in sorted(set(A) & set(B)):
        ma, _, ka = A[mod]
        mb, _, kb = B[mod]
        k = [x for x in ka if x in kb]
        m = ma.merge(mb, on=k, suffixes=("_o", "_n"))
        for marker in sorted(m.marker.dropna().unique()):
            mm = m[m.marker == marker]
            for col in [c for c in ma.columns if c.startswith("mean(")]:
                rt = col[5:-1]
                if col + "_o" not in mm or col + "_n" not in mm:
                    continue
                pair = mm[[*k, col + "_o", col + "_n"]].dropna()
                pair = pair[(pair[col + "_o"] > 0) & (pair[col + "_n"] > 0)]
                if pair.empty:
                    continue
                groups = {"all": pair}
                if claimed:
                    sel = pair.query(claimed)
                    groups["claimed"] = sel
                    groups["held_out"] = pair.drop(sel.index)
                for g, p in groups.items():
                    if p.empty:
                        continue
                    s = stats(p[col + "_o"], p[col + "_n"], rng)
                    s.update(module=mod, marker=marker, run_type=rt, group=g)
                    ts = f"TEXT_SIZE({rt})"
                    if ts + "_o" in mm and ts + "_n" in mm:
                        t = mm.loc[p.index, [ts + "_o", ts + "_n"]].dropna()
                        if not t.empty:
                            s["text_bytes"] = float(
                                (t[ts + "_n"] - t[ts + "_o"]).median()
                            )
                    rows.append(s)
    return rows


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("arms", nargs="+", help="arm directories, base first")
    ap.add_argument("--claimed", help="pandas query that selects the claimed configs")
    ap.add_argument(
        "--marker", action="append", help="only these markers (default all)"
    )
    ap.add_argument(
        "--run-type", action="append", help="only these run types (default all)"
    )
    ap.add_argument("--json", help="write all rows here")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if len(a.arms) < 2:
        sys.exit("need two arms or more")
    rng = np.random.default_rng(a.seed)
    data = [load_arm(x) for x in a.arms]
    names = [pathlib.Path(x).name for x in a.arms]
    pairs = [(i - 1, i) for i in range(1, len(a.arms))]
    if len(a.arms) > 2:
        pairs.append((0, len(a.arms) - 1))
    out = []
    for i, j in pairs:
        for s in compare(data[i], data[j], a.claimed, rng):
            if a.marker and s["marker"] not in a.marker:
                continue
            if a.run_type and s["run_type"] not in a.run_type:
                continue
            s.update(old=names[i], new=names[j])
            s["noise_old"] = noise_floor(
                data[i], s["module"], s["marker"], s["run_type"]
            )
            s["noise_new"] = noise_floor(
                data[j], s["module"], s["marker"], s["run_type"]
            )
            out.append(s)
    print(
        "| old → new | module | marker | run type | group | n | geomean [95 % CI] | median | p10 | p90 | better | worse | noise fires old/new | text Δ B |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in out:
        no = s["noise_old"]["fires"] if s["noise_old"] else "–"
        nn = s["noise_new"]["fires"] if s["noise_new"] else "–"
        print(
            f"| {s['old'][:11]} → {s['new'][:11]} | {s['module']} | {s['marker']} | {s['run_type']} | {s['group']} | {s['n']} "
            f"| {s['geo']:.3f} [{s['ci_lo']:.3f}, {s['ci_hi']:.3f}] | {s['med']:.3f} | {s['p10']:.3f} | {s['p90']:.3f} "
            f"| {s['better']} | {s['worse']} | {no}/{nn} | {s.get('text_bytes', float('nan')):+.0f} |"
        )
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
