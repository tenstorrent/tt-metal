# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Read RA.1_rows_wd4.json on stdin. Optionally pass RA.3_rows_wd4.json for repeat validation."""

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass

from models.demos.deepseek_v3_d_p.analysis.dsv41.wd4 import match

MOE = {"moe_head", "sparse_dispatch_2d", "routed_experts_combine", "moe_tail"}


@dataclass
class Summary:
    calls: int = 0
    measured_ms: float = 0
    model_ms: float = 0
    predicted_ms: float = 0
    absolute_ms: float = 0
    fpu_ms: float = 0
    dram_ms: float = 0
    fabric_ms: float = 0


def summarize(records: dict, prefix: int, scale: dict[str, float]) -> dict[str, Summary]:
    """Overlapping groups. Sum absolute error before any aggregation."""
    if prefix not in (131072, 1024000):
        raise ValueError("expected a WD.4 steady history")
    matched, _ = match(records[f"4x2k|steady|{prefix}"], prefix)
    groups = defaultdict(Summary)
    for role, key, work, ms in matched:
        cost = work.bounds()
        model = cost.ideal_ns / 1e6
        prediction = model * scale[key]
        labels = ["op/" + key, "role/" + role, "matched"]
        if key in MOE:
            labels.append("MoE")
        for label in labels:
            row = groups[label]
            row.calls += 1
            row.measured_ms += ms
            row.model_ms += model
            row.predicted_ms += prediction
            row.absolute_ms += abs(prediction - ms)
            row.fpu_ms += cost.fpu_ns / 1e6
            row.dram_ms += cost.dram_ns / 1e6
            row.fabric_ms += cost.fabric_ns / 1e6
    return dict(groups)


def factors(records: dict, prefix: int = 131072) -> dict[str, float]:
    """Historical measured / model ratio of sums by reference call key, matched calls only."""
    rows = summarize(records, prefix, defaultdict(lambda: 1.0))
    return {
        label.removeprefix("op/"): row.measured_ms / row.model_ms
        for label, row in rows.items()
        if label.startswith("op/")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repeat", nargs="?", type=argparse.FileType("r"))
    args = parser.parse_args()
    primary = json.load(sys.stdin)
    short = factors(primary)
    cases = [("RA.1", primary, prefix, short) for prefix in (131072, 1024000)]
    if args.repeat:
        repeat = json.load(args.repeat)
        cases.extend(("RA.3", repeat, prefix, short) for prefix in (131072, 1024000))
        cases.append(("RA.3 (deep fit)", repeat, 1024000, factors(primary, 1024000)))
    for source, records, prefix, scale in cases:
        print(source, prefix, "ms")
        print("group calls measured model residual ratio predicted error absolute FPU DRAM fabric")
        for label, row in sorted(summarize(records, prefix, scale).items()):
            values = (
                row.measured_ms,
                row.model_ms,
                row.measured_ms - row.model_ms,
                row.measured_ms / row.model_ms,
                row.predicted_ms,
                row.predicted_ms - row.measured_ms,
                row.absolute_ms,
                row.fpu_ms,
                row.dram_ms,
                row.fabric_ms,
            )
            print(label, row.calls, *(f"{value:.4f}" for value in values))
