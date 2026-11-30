#!/usr/bin/env python3
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# EXPERIMENT: would a reduced node list flag the same merge-gate runs as the full suite?
#
#   replay.py --map map_blackhole.jsonl.gz --report <run>/perf_gate_report.regressions.csv ... \
#       --set full=full.txt --set cover=S.txt
#
# map: {"nodeid", "sweep"} per test (ttsim_coverage.py "P" lines). Each regressed gate point maps to every
# node id whose module and sweep values match it; a set "flags" a run when at least one regressed point
# maps into it. Points that match no node id today (renamed tests) are counted as unmapped.

import argparse
import collections
import gzip
import json
import sys

import pandas as pd

META = {
    "marker",
    "run_type",
    "current",
    "baseline",
    "delta_pct",
    "delta_cycles",
    "test_module",
    "speed_of_light",
}


def norm(v):
    if v is None:
        return None
    s = str(v)
    if s in ("", "nan", "None", "NaN"):
        return None
    try:
        return repr(float(s))
    except ValueError:
        return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", required=True)
    p.add_argument("--report", nargs="+", required=True)
    p.add_argument("--set", action="append", required=True, help="name=nodes.txt")
    a = p.parse_args()

    index = collections.defaultdict(list)
    for line in gzip.open(a.map, "rt"):
        r = json.loads(line)
        sw = {
            k: norm(v)
            for k, v in r["sweep"].items()
            if k not in META and norm(v) is not None
        }
        index[r["nodeid"].split(".py::")[0]].append((sw, r["nodeid"]))
    sets = {}
    for s in a.set:
        name, _, path = s.partition("=")
        sets[name] = {l.strip() for l in open(path) if l.strip()}

    exact_index = collections.defaultdict(list)
    for module, cands in index.items():
        for sw, n in cands:
            exact_index[(module, frozenset(sw.items()))].append(n)
    cache = {}

    def nodes_for(row):
        want = {
            k: norm(v)
            for k, v in row.items()
            if k not in META and not k.startswith("TEXT_SIZE") and norm(v) is not None
        }
        key = (row["test_module"], frozenset(want.items()))
        if key not in cache:
            cache[key] = exact_index.get(key) or loose(row["test_module"], want)
        return cache[key]

    def loose(module, want):
        cands = index[module]
        return [
            n
            for sw, n in cands
            if all(sw[k] == v for k, v in want.items() if k in sw)
            and all(want.get(k) == v for k, v in sw.items() if k in want)
        ]

    for report in a.report:
        df = pd.read_csv(report, low_memory=False)
        out = {"report": report, "points": len(df), "unmapped": 0}
        hits = collections.Counter()
        modules = collections.defaultdict(set)
        for _, row in df.iterrows():
            ns = nodes_for(row.to_dict())
            if not ns:
                out["unmapped"] += 1
                continue
            for name, s in sets.items():
                if any(n in s for n in ns):
                    hits[name] += 1
                    modules[name].add(row["test_module"])
        for name in sets:
            out[name] = hits[name]
            out[name + "_modules"] = sorted(modules[name])
        print(json.dumps(out))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
