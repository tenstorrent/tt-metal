# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Validate raw fixture counts and summarize the projection and history sweeps."""

import argparse
import json
import math
from pathlib import Path

POPULATIONS = {"short": ("matched", 553, 436, 579), "agent_first": ("generated", 1066, 67, 1066)}


def entry(data, size):
    overall = data["overall"]
    buckets = list(data["buckets"].values())
    if overall["n"] != size or sum(bucket["n"] for bucket in buckets) != size:
        raise ValueError("Wrong overall or bucket population")
    for item in [overall, *buckets]:
        if not all(math.isfinite(item[key]) for key in ("top1", "kl_mean", "kl_p95")):
            raise ValueError("Nonfinite score")
        correct = item["n"] * item["top1"]
        if not 0 <= item["top1"] <= 1 or abs(correct - round(correct)) > 1e-6:
            raise ValueError("Invalid top-1 count")
    for key in ("kl_mean", "top1"):
        total = sum(b[key] * b["n"] for b in buckets)
        if not math.isclose(total, size * overall[key], abs_tol=1e-9):
            raise ValueError(f"Inconsistent {key} aggregate")
    return f'{overall["kl_mean"]:.5g} / {overall["kl_p95"]:.5g} / {100 * overall["top1"]:.2f}'


def summarize(dataset, data):
    group, full, subset, length = POPULATIONS[dataset]
    changed, count = data["changed"], data["count"]
    if len(changed) != 48 or sum(changed) != count or not all(0 <= n <= length for n in changed):
        raise ValueError("Inconsistent per-visit route counts")
    first = data["first"]
    if len(first) != min(4, count) or first != sorted(first):
        raise ValueError("Incorrect number or order of first changes")
    if first and (
        first[0][0] != next(i for i, n in enumerate(changed) if n)
        or not all(0 <= v < 48 and changed[v] and 0 <= t < length for v, t in first)
    ):
        raise ValueError("Inconsistent first change")
    location = f" at {first[0][0]},{first[0][1]}" if first else ""
    return [entry(data, full), entry(data[group], subset), f"{count}{location}"]


def read(lines):
    tests = {}
    current = None
    finished = False
    for line in lines:
        if line.startswith("start case "):
            current = line.split()[2]
            if current in tests or finished:
                raise ValueError("Unexpected repeated case")
            tests[current] = {}
        elif line.startswith("matrix complete "):
            finished = True
        elif line.startswith("matrix "):
            _, name, dataset, raw = line.split(" ", 3)
            if current != name or finished or dataset in tests[name]:
                raise ValueError("Case order or duplicate fixture")
            tests[name][dataset] = summarize(dataset, json.loads(raw))
    if not tests or not finished or any(set(fixtures) != set(POPULATIONS) for fixtures in tests.values()):
        raise ValueError("Missing case, fixture or completion record")
    return tests


def report(tests):
    print("| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |")
    print("|---|---|---|---|---|---|---|")
    for name, fixtures in tests.items():
        items = [cell for key in POPULATIONS for cell in fixtures[key]]
        print("| " + " | ".join([name, *items]) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    with ap.parse_args().log.open() as stream:
        report(read(stream))
