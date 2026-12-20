# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Audit adapter accuracy by population and absolute position from tests.accuracy logs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .precision_report import entry

# Absolute start of the first 128-position bucket and the live counts in it and following buckets.
# Only masked-in suffix targets count. Long controls predict the same text as the short suffix.
LONG = (1, 128, 128, 127, 52)
POPULATIONS = {
    "short": (0, (128, 128, 128, 117, 52), (11, 128, 128, 117, 52)),
    "long": (32768 - 128, LONG, LONG),
    "long131k": (131072 - 128, LONG, LONG),
    "long512k": (524288 - 128, LONG, LONG),
    "agent_first": (0, (128,) * 8 + (42,), (25, 42)),
    "agent10k": (10368, (126, 128, 128, 128, 2), (126, 128, 128, 128, 2)),
    "agent32k": (33536, (54, 128, 128, 128, 74), (54, 128, 128, 128, 74)),
    # Recorded ARC-1 tails. Each window predicts the last 512 model tokens.
    "agent_arc_cap1": (33920, (102, 128, 128, 128, 26), (102, 128, 128, 128, 26)),
    "agent_arc_cap2": (32768, (4, 128, 128, 128, 124), (4, 128, 128, 128, 124)),
    "agent_arc_wrong": (28160, (127, 128, 128, 128, 1), (127, 128, 128, 128, 1)),
    "agent_arc_pass": (17408, (64, 128, 128, 128, 64), (64, 128, 128, 128, 64)),
}


def check_population(name, kind, data):
    start, full, chosen = POPULATIONS[name]
    if kind == "scores":
        counts = full
    elif kind == ("generated" if name.startswith("agent") else "matched"):
        counts = chosen
    else:
        raise ValueError(f"Wrong population for {name}")
    left = start + 128 * (len(full) - len(counts))
    expected = {f"{left + i * 128}-{left + i * 128 + 127}": n for i, n in enumerate(counts)}
    if {k: b["n"] for k, b in data["buckets"].items()} != expected:
        raise ValueError(f"Incorrect absolute buckets in {name} {kind}")
    entry(data, sum(counts))


def read(lines, datasets):
    records = {}
    resumed = Counter()
    for line in lines:
        parts = line.strip().split(maxsplit=2)
        if len(parts) != 3 or parts[0] not in POPULATIONS:
            continue
        name, kind, payload = parts
        if kind == "resume":
            if not payload.startswith("final max 0.0 prefill vs decode 0.0 resumed top "):
                raise ValueError(f"Nonidentical replay for {name}")
            resumed[name] += 1
        elif kind in ("scores", "matched", "generated"):
            data = json.loads(payload)
            check_population(name, kind, data)
            item = records.setdefault(name, {})
            if kind in item:
                raise ValueError(f"Duplicate {name} {kind}")
            item[kind] = data
    if not records or set(records) != set(datasets) or resumed != Counter(datasets):
        raise ValueError("Expected each dataset and its exact replay once")
    for name, groups in records.items():
        if len(groups) != 2:
            raise ValueError(f"Incomplete scores for {name}")
        if POPULATIONS[name][1] == POPULATIONS[name][2] and groups["scores"] != groups.get(
            "generated", groups.get("matched")
        ):
            raise ValueError(f"Identical populations disagree for {name}")
    return records


def report(records):
    def emit(name, kind, span, data):
        return (
            f'| {name} | {kind} | {span} | {data["n"]} | {data["kl_mean"]:.7g} | '
            f'{data["kl_p95"]:.7g} | {100 * data["top1"]:.2f}% |'
        )

    header = "| Fixture | Population | Positions | Count | Mean KL | p95 KL | Top-1 |"
    divider = "|---|---|---|---:|---:|---:|---:|"
    overall, buckets = [], []
    for name, groups in records.items():
        for kind, data in groups.items():
            if kind == "scores" and POPULATIONS[name][1] == POPULATIONS[name][2]:
                continue
            label = "all scored" if kind == "scores" else kind
            overall.append(emit(name, label, "all", data["overall"]))
            buckets.extend(emit(name, label, span, item) for span, item in data["buckets"].items())
    return "\n".join([header, divider, *overall, "", header, divider, *buckets])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--datasets", nargs="+", required=True, choices=POPULATIONS)
    args = parser.parse_args()
    with args.log.open() as f:
        print(report(read(f, args.datasets)))


if __name__ == "__main__":
    main()
