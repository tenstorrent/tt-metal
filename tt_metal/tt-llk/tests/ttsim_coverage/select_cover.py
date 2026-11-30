#!/usr/bin/env python3
# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

# EXPERIMENT: smallest test set that keeps every coverage item of analyze.py's output.
#
#   select_cover.py items.jsonl.gz --kinds EISC --out nodes.txt     greedy set cover (lazy, cost 1 per test)
#   select_cover.py items.jsonl.gz --eval other_nodes.txt           share of the universe another list covers

import argparse
import gzip
import heapq
import json
import math
import re
from collections import defaultdict

PARAM_SPLIT = re.compile(r"-(?=[A-Za-z_][A-Za-z0-9_.]*:)")


def numeric_params(node):
    """key -> size of every parameter whose value is only integers (a dim list counts as their product)."""
    out = {}
    inner = node.partition("[")[2].rstrip("]")
    for part in PARAM_SPLIT.split(inner):
        key, sep, value = part.partition(":")
        if not sep or re.search(r"[A-Za-z]", value):
            continue
        ints = [int(x) for x in re.findall(r"\d+", value)]
        if ints:
            out[key] = math.prod(ints)
    return out


def add_size_items(tests, code, mode):
    """Z items: per code path (module + code class), the tests at the min and max of each numeric axis
    (mode "each") or of the product of all of them (mode "total")."""
    by_class = defaultdict(list)
    for node in tests:
        by_class[(node.split("[")[0], code[node])].append(node)
    for (module, _), nodes in by_class.items():
        params = {n: numeric_params(n) for n in nodes}
        if mode != "each":
            params = {n: {"total": math.prod(p.values())} for n, p in params.items()}
        for key in {k for p in params.values() for k in p}:
            vals = [p[key] for p in params.values() if key in p]
            for bound in {max(vals)} if mode == "max" else {min(vals), max(vals)}:
                for n in nodes:
                    if params[n].get(key) == bound:
                        tests[n].add(f"Z|{module}|{hash(tuple(nodes))}|{key}={bound}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("items")
    p.add_argument(
        "--kinds", default="EISCO", help="item kinds to cover (first letter)"
    )
    p.add_argument("--out")
    p.add_argument("--eval")
    p.add_argument(
        "--sizes",
        choices=["each", "total", "max"],
        help="also keep the smallest and largest numeric parameters per code path",
    )
    p.add_argument(
        "--size-class",
        choices=["edges", "funcs"],
        default="funcs",
        help="code path = identical edge set, or identical set of executed functions",
    )
    a = p.parse_args()

    tests = {}
    code = {}
    with gzip.open(a.items, "rt") as f:
        for line in f:
            r = json.loads(line)
            tests[r["node"]] = {i for i in r["items"] if i[0] in a.kinds}
            e = [i for i in r["items"] if i[0] == "E"]
            if a.size_class == "funcs":
                e = sorted({f.split("@")[0] for i in e for f in i.split("|")[2:]})
            code[r["node"]] = hash(tuple(e))
    if a.sizes:
        add_size_items(tests, code, a.sizes)
    universe = set().union(*tests.values())

    def by_kind(items):
        k = defaultdict(int)
        for i in items:
            k[i[0]] += 1
        return dict(sorted(k.items()))

    print(f"{len(tests)} tests, universe {len(universe)} {by_kind(universe)}")

    if a.eval:
        nodes = [l.strip() for l in open(a.eval) if l.strip()]
        known = [n for n in nodes if n in tests]
        got = set().union(*(tests[n] for n in known)) if known else set()
        u, g = by_kind(universe), by_kind(got)
        print(
            f"eval: {len(nodes)} nodes, {len(known)} with coverage, covers {len(got)}/{len(universe)}"
        )
        for k in u:
            print(f"  {k}: {g.get(k, 0)}/{u[k]} ({100 * g.get(k, 0) / u[k]:.1f} %)")
        missing = universe - got
        for i in sorted(missing)[:40]:
            print("  missing:", i)
        return

    # Lazy greedy: a test's gain only shrinks, so a stale heap top is re-scored before use.
    left = set(universe)
    heap = [(-len(s), n) for n, s in tests.items()]
    heapq.heapify(heap)
    chosen = []
    while left and heap:
        neg, n = heapq.heappop(heap)
        gain = len(tests[n] & left)
        if gain == 0:
            continue
        if heap and gain < -heap[0][0]:
            heapq.heappush(heap, (-gain, n))
            continue
        chosen.append(n)
        left -= tests[n]
    print(
        f"selected {len(chosen)} of {len(tests)} tests ({100 * len(chosen) / len(tests):.1f} %)"
    )
    per_file = defaultdict(lambda: [0, 0])
    for n in tests:
        per_file[n.split("::")[0]][0] += 1
    for n in chosen:
        per_file[n.split("::")[0]][1] += 1
    for f, (t, c) in sorted(per_file.items(), key=lambda kv: -kv[1][0]):
        print(f"  {f}: {t} -> {c}")
    if a.out:
        with open(a.out, "w") as f:
            f.write("".join(n + "\n" for n in chosen))


if __name__ == "__main__":
    main()
