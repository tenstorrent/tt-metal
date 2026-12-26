#!/usr/bin/env python3
"""Run one cost-balanced shard of a gtest binary.

gtest's own sharding deals tests round-robin, so a few long tests can pile onto one shard.
This reads GTEST_TOTAL_SHARDS/GTEST_SHARD_INDEX, deals whole suites (or the single tests of
a large suite) longest first by the costs file, and runs the binary on its share.

Usage: gtest_cost_shard.py COSTS_JSON BINARY [ARGS...]
"""

import heapq
import json
import os
import subprocess
import sys
from collections import defaultdict


def list_tests(binary, env):
    out = subprocess.run([binary, "--gtest_list_tests"], env=env, check=True, capture_output=True, text=True).stdout
    tests, suite = [], None
    for line in out.splitlines():
        name = line.split("#")[0].strip()
        if line.startswith("  ") and suite and name:
            tests.append(suite + name)
        elif not line.startswith(" ") and name.endswith("."):
            suite = name
    return tests


def shard_filters(tests, costs, total):
    def cost(test):
        suite = test.split(".")[0]
        return costs["tests"].get(test, costs["suites"].get(suite, costs["default_ms"]))

    suites = defaultdict(list)
    for test in tests:
        suites[test.split(".")[0]].append(test)
    # A suite small enough goes whole, as one "Suite.*" pattern, which keeps the filter short.
    limit = sum(map(cost, tests)) / total / 8
    units = []
    for suite, members in suites.items():
        suite_cost = sum(map(cost, members))
        if suite_cost <= limit:
            units.append((suite_cost, suite + ".*"))
        else:
            units.extend((cost(test), test) for test in members)

    loads = [(0, index) for index in range(total)]
    shards = [[] for _ in range(total)]
    for unit_cost, pattern in sorted(units, key=lambda unit: (-unit[0], unit[1])):
        load, index = heapq.heappop(loads)
        shards[index].append(pattern)
        heapq.heappush(loads, (load + unit_cost, index))
    return [":".join(shard) for shard in shards]


def main():
    costs_path, binary, *args = sys.argv[1:]
    total = int(os.environ.get("GTEST_TOTAL_SHARDS", "1"))
    index = int(os.environ.get("GTEST_SHARD_INDEX", "0"))
    env = {k: v for k, v in os.environ.items() if k not in ("GTEST_TOTAL_SHARDS", "GTEST_SHARD_INDEX")}
    if total > 1:
        tests = list_tests(binary, env)
        if not tests:
            sys.exit(f"{binary} --gtest_list_tests listed no tests")
        with open(costs_path) as f:
            costs = json.load(f)
        args = [f"--gtest_filter={shard_filters(tests, costs, total)[index]}", *args]
    os.execvpe(binary, [binary, *args], env)


if __name__ == "__main__":
    main()
