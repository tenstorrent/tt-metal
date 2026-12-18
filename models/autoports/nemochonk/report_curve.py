# SPDX-License-Identifier: Apache-2.0
"""Attribute the growth of cold T1048576 cost to the measured stages at each prefix.

Run on a tt.bench_prompt job directory with --progress 16384 --parts
--trials 1. A synchronized run times each program, while the uninterrupted
run synchronizes at progress boundaries. Both must cover every interval.
"""

import argparse
import ast
import json
import math
import statistics
from pathlib import Path

from .floors import DSA, prefill

LENGTH = 1 << 20
STEP = 1 << 14
BAND = 8 * STEP
STAGES = "IM-*E"


def read(path):
    cold, profile = {0: 0.0}, {0: dict.fromkeys(STAGES, 0.0)}
    for line in (path / "output.log").read_text().splitlines():
        tokens = line.split()
        if line.startswith("prefix ") or line.startswith(f"prompt {LENGTH} trial "):
            end = int(tokens[1])
            assert end == len(cold) * STEP
            cold[end] = float(tokens[5] if end == LENGTH else tokens[2])
        elif line.startswith("profiled "):
            end = int(tokens[1])
            assert end == len(profile) * STEP and line.endswith("})")
            profile[end] = ast.literal_eval(line[line.index("{") : -1])
    row = json.loads((path / f"prompt_{LENGTH}.json").read_text())
    assert row["trials"] == [cold[LENGTH]] == [row["seconds"]]
    for k in STAGES:
        assert math.isclose(profile[LENGTH][k], row["synchronized_s"][k], abs_tol=1e-8)
    assert all(
        cold[i + STEP] > cold[i] and all(profile[i + STEP][k] > profile[i][k] for k in STAGES)
        for i in range(0, LENGTH, STEP)
    )
    return cold, profile


def fit(profile, key):
    # Exclude the native short-context kernel. Scale to microseconds
    # per layer per token, with x in units of a million-token context.
    x = [(t + STEP / 2) / LENGTH for t in range(32768, LENGTH, STEP)]
    y = [(profile[t + STEP][key] - profile[t][key]) * 1e6 / (DSA * STEP) for t in range(32768, LENGTH, STEP)]
    slope, intercept = statistics.linear_regression(x, y)
    r2 = statistics.correlation(x, y) ** 2
    modeled = sum(t * slope for t in x) * STEP * DSA / 1e6
    return intercept, slope, r2, modeled


def report(job, base):
    cold, profile = read(job)
    previous, prior = read(base)
    print(f"### Million-token prompt {job.name} versus {base.name}\n")
    print(
        "Each row is an independent difference between cumulative timestamps. Wall and DSA are from separate passes. Durations in seconds.\n"
    )
    print("| End position | Previous wall | Wall | Previous DSA | DSA | DSA FPU floor | DSA utilization | MoE | GDP |")
    print("|" + "---:|" * 9)
    last = 0
    for end in range(BAND, LENGTH + 1, BAND):
        work = prefill(end, index_shards=4)
        dsa = sum(work[k] for k in ("DSA query/output", "DSA key/value", "indexer", "indexer scores", "attention"))
        t = profile[end]
        s = profile[end - BAND]
        duration = t["*"] - s["*"]
        old = prior[end]["*"] - prior[end - BAND]["*"]
        wall = cold[end] - cold[end - BAND]
        prev = previous[end] - previous[end - BAND]
        print(
            f"| {end} | {prev:.3f} | {wall:.3f} | {old:.3f} | {duration:.3f} | {dsa-last:.3f} | {(dsa-last)/duration:.2%} | {t['E']-s['E']:.3f} | {t['M']-s['M']:.3f} |"
        )
        last = dsa
    print()
    for name, rows in [("Previous", prior), ("Current", profile)]:
        offset, slope, r2, cost = fit(rows, "*")
        print(
            f"{name} DSA fit after 32768 with x = midpoint / {LENGTH} gives {offset:.3f} + {slope:.3f}x µs/token/layer, R² {r2:.4f}. Fitted growth accounts for {cost:.2f} s. Reducing the slope 10% would save {0.1*cost:.2f} s."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    report(args.job, args.base)
