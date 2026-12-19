# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Audit the two ordered path_precision comparisons before reporting layer errors."""

import argparse
import json
import math
from pathlib import Path

from .precision_report import POPULATIONS, entry


def read(lines):
    data = {}
    current = None
    for line in lines:
        if line.startswith("route drift "):
            _, _, name, count, raw = line.split(" ", 4)
            if current or name in data or name not in POPULATIONS:
                raise ValueError("Repeated or incomplete fixture")
            current = name
            rows = []
            sizes = POPULATIONS[name]
            first = json.loads(raw)
            if len(first) != min(5, int(count)) or first != sorted(first):
                raise ValueError("Malformed first mismatches")
            exact, decoders, scores = False, [], None
        elif line.startswith("layer error "):
            _, _, name, v, changes, units, rest = line.split(" ", 6)
            if name != current or int(v) != len(rows) or units != "ppm":
                raise ValueError("Missing layer or out of order")
            raw, peak = rest.split(" peak ")
            residual, gain, output, out_gain = json.loads(raw)
            worst = float(peak) * 1e6
            if not all(math.isfinite(x) for x in (residual, gain, output, out_gain, worst)):
                raise ValueError("Nonfinite state")
            if not 0 <= int(changes) <= sizes[3] or min(residual, output) < 0 or worst + 0.051 < output:
                raise ValueError("Invalid error or count")
            rows.append((int(changes), residual, output, worst))
        elif line.startswith("score "):
            _, name, raw = line.split(" ", 2)
            if name != current or scores is not None:
                raise ValueError("Unexpected score record")
            scores = entry(json.loads(raw), sizes[1])
        elif line.startswith("all routes and logits exact "):
            if not current or int(line.split()[-1]) != sizes[3]:
                raise ValueError("Unexpected number of checked chunks")
            exact = True
        elif line.startswith("decoder "):
            _, batch, pos, step, unit = line.split()
            if not current or int(pos) != (sizes[3] - 16) // 128 * 128 or unit != "ms" or not float(step) > 0:
                raise ValueError("Missing or incorrect decode fork")
            decoders.append(int(batch))
        elif line.startswith("all independent branches exact "):
            if line.split()[-1] != current or not scores or not exact or decoders != [1, 16]:
                raise ValueError("Missing score or replay record")
            if len(rows) != 48 or sum(r[0] for r in rows) != int(count):
                raise ValueError("Missing visits or inconsistent route totals")
            if first and first[0][0] != next(v for v, row in enumerate(rows) if row[0]):
                raise ValueError("First changed expert set inconsistent with layer counts")
            data[current] = (rows, scores)
            current = None
        elif line.startswith(("Traceback", "RuntimeError:", "AssertionError:")):
            raise ValueError("Run failed")
    if current or data.keys() != POPULATIONS.keys():
        raise ValueError("Expected complete reasoning and SWE fixtures")
    return data


def report(data):
    print("Each row gives changed top-eight expert sets, median relative attention residual error, median relative")
    print("layer output error and largest relative layer output error. Errors are parts per million against FP32.")
    print("The reasoning and SWE prompts have 579 and 1066 input positions respectively. Visits start at zero.")
    print()
    for name, (_, score) in data.items():
        print(f"- {name} mean KL / p95 KL / top-1 percent {score}")
    print()
    print("| Visit | Sets | Residual | Output | Peak | SWE sets | SWE residual | SWE output | SWE peak |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v, (short, agent) in enumerate(zip(data["short"][0], data["agent_first"][0], strict=True)):
        values = [f"{n} | {r:.3f} | {out:.3f} | {worst:.1f}" for n, r, out, worst in (short, agent)]
        print(f"| {v} | " + " | ".join(values) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path)
    with ap.parse_args().log.open() as stream:
        report(read(stream))
