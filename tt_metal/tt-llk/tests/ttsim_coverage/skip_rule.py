#!/usr/bin/env python3
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# Merge-gate skip rule from ttsim coverage, written into ../python_tests/helpers/perf_merge_gate_skip.py.
#
#   skip_rule.py --arch blackhole items.jsonl.gz full_nodes.txt
#
# Per test function, drop parameter values one at a time, each time the one that removes the most tests,
# while the remaining tests still keep every coverage item of the function (analyze.py items, plus
# select_cover.py --sizes total size items). full_nodes.txt: every merge-gate node id (pytest --collect-only -q).

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

from select_cover import add_size_items

MODULE = Path(__file__).parent.parent / "python_tests/helpers/perf_merge_gate_skip.py"
sys.path.insert(0, str(MODULE.parent))
from perf_merge_gate_skip import SKIP, test_id_params  # noqa: E402


def rule_for(rows, masks):
    """rows: [params] of every test of one function; masks: {row index: coverage bitmask}."""
    universe = 0
    for m in masks.values():
        universe |= m
    axes = sorted({k for p in rows for k in p})
    allowed = {k: {p.get(k) for p in rows} for k in axes}
    cur = sorted(masks)

    def covers(members):
        acc = 0
        for i in members:
            acc |= masks[i]
            if acc == universe:
                return True
        return acc == universe

    while True:
        best = None
        for k in axes:
            for v in sorted(allowed[k], key=str) if len(allowed[k]) > 1 else ():
                members = [i for i in cur if rows[i].get(k) != v]
                if (best is None or len(members) < len(best[2])) and covers(members):
                    best = (k, v, members)
        if best is None:
            break
        k, v, cur = best
        allowed[k].discard(v)
    return {
        k: sorted({p.get(k) for p in rows} - allowed[k], key=str)
        for k in axes
        if len(allowed[k]) < len({p.get(k) for p in rows})
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--arch", required=True)
    a.add_argument("items")
    a.add_argument("full")
    a = a.parse_args()

    tests, code = {}, {}
    with gzip.open(a.items, "rt") as f:
        for line in f:
            r = json.loads(line)
            tests[r["node"]] = {i for i in r["items"] if i[0] in "EISCO"}
            funcs = {
                x.split("@")[0]
                for i in r["items"]
                if i[0] == "E"
                for x in i.split("|")[2:]
            }
            code[r["node"]] = hash(tuple(sorted(funcs)))
    add_size_items(tests, code, "total")

    by_function = collections.defaultdict(list)
    for node in (l.strip() for l in open(a.full)):
        if node:
            file_function, _, test_id = node.partition("[")
            by_function[file_function.rsplit("/", 1)[-1]].append((node, test_id[:-1]))

    skip, kept, total = {}, 0, 0
    for key, nodes in sorted(by_function.items()):
        function = key.split("::")[1]
        rows = [test_id_params(function, test_id) for _, test_id in nodes]
        index = {}
        masks = {}
        for i, (node, _) in enumerate(nodes):
            if node in tests:
                masks[i] = 0
                for item in tests[node]:
                    masks[i] |= 1 << index.setdefault(item, len(index))
        rule = rule_for(rows, masks) if masks else {}
        n = sum(all(p.get(k) not in v for k, v in rule.items()) for p in rows)
        print(f"{key}: {len(rows)} -> {n}", flush=True)
        kept, total = kept + n, total + len(rows)
        if rule:
            skip[key] = rule
    print(f"{a.arch}: {total} -> {kept} tests")

    SKIP[a.arch] = skip
    text = MODULE.read_text()
    MODULE.write_text(
        text[: text.index("\nSKIP = ") + 1]
        + "SKIP = "
        + json.dumps(dict(sorted(SKIP.items())), indent=4)
        + "\n"
    )


if __name__ == "__main__":
    main()
