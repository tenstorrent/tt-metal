# SPDX-License-Identifier: Apache-2.0
"""Price weight reuse on full-length goldens with the 128-row sum deadlines.

This is an optimistic three-lane model. It charges every active lane the
same average time per group, with no cost to reorder records. Weight reuse
can save all the DRAM time of a repeat (upper bound), or only the exposed
fraction from the earlier hot-weight microbenchmark. The sorted option
optimistically assigns every occurrence of each expert to one lane.
"""

import argparse
import statistics as stats
from collections import Counter
from pathlib import Path

import torch

GROUP_US = (9573 - 1800) / 1517
WEIGHT_US = 2 * 8 * 96 * 1088 / 512000
EXPOSED_US = 507 / 852


def tiles(routes):
    counts = Counter()
    panels = []
    for block in routes.split(128):
        panel = []
        for x in block.flatten().tolist():
            if counts[x] % 32 == 0:
                panel.append(int(x))
            counts[x] += 1
        panels.append(panel)
    assert sum(map(len, panels)) == sum((count + 31) // 32 for count in counts.values())
    return panels


def schedule(panels, width, cost, delay):
    used = saved = 0
    ready = []
    for i in range(0, len(panels), width):
        window = panels[i : i + width]
        groups = sum(window, [])
        used += len(groups)
        if width:
            saved += len(groups) - len(set(groups))
        ready.extend([used * GROUP_US - saved * cost] * len(window))
    tail = 0
    for r in ready:
        tail = max(r, tail) + delay
    return saved, tail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    stats_by_layer = []
    for path in sorted(a.folder.glob("layer_*.pt")):
        gold = torch.load(path, mmap=True, weights_only=True)
        if "expert_ids" in gold:
            data = gold["expert_ids"]
            assert data.shape == (4096, 10) and data.min() >= 0 and data.max() < 512
            stats_by_layer.append(tiles(data))
    assert len(stats_by_layer) == 28
    print("layers", len(stats_by_layer), "mean groups", stats.mean(sum(map(len, x)) for x in stats_by_layer))
    for delay in [100, 140, 170, 185]:
        print("sum panel us", delay)
        for size in [1, 2, 4, 8, 16, 32]:
            series = []
            for rows in stats_by_layer:
                base = schedule(rows, 1, 0, delay)[1]
                saved, target = schedule(rows, size, EXPOSED_US, delay)
                upper = schedule(rows, size, WEIGHT_US, delay)[1]
                series.append((saved, base - target, base - upper))
            print(
                "window",
                size,
                "repeats, estimated gain us, full read credit gain us",
                *[round(stats.mean(x), 2) for x in zip(*series)],
            )


if __name__ == "__main__":
    main()
