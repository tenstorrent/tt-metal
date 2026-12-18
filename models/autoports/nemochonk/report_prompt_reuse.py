# SPDX-License-Identifier: Apache-2.0
"""Estimate expert tile reuse on full 4096-token CPU routes and measured panel deadlines.

The schedule intentionally favors reuse. It charges no time for stitching the queues,
balancing the three lanes, invalidating a cached tile, or interrupting a lane mid-pair.
"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

PANEL = 256
ROWS = 4096
# Measured marginal cost per group from weight suppression in 1797588221.
EXPOSED_US = (4503.58 - 4373.83) / 852
DRAM_US = 2 * 768 * 1024 * (17 / 16) / 512000


def groups(ids):
    """For each panel, the sequence of tile openings on the planner."""
    counts = Counter()
    result = []
    assert ids.shape == (ROWS, 10)
    for panel in ids.split(PANEL):
        new = []
        for expert in panel.flatten().tolist():
            if not counts[expert] % 32:
                new.append(expert)
            counts[expert] += 1
        result.append(new)
    assert sum(map(len, result)) == sum((v + 31) // 32 for v in counts.values())
    return result


def schedule(sequence, width):
    # Queue tiles together per expert within each window. A panel can start
    # as soon as the tiles containing its own records have completed.
    positions = []
    loaded = reused = 0
    for first in range(0, len(sequence), width):
        records = {}
        window = sequence[first : first + width]
        for p, panel in enumerate(window):
            for expert in panel:
                records.setdefault(expert, []).append(p)
        deadlines = [None] * len(window)
        for tiles in records.values():
            for j, panel in enumerate(tiles):
                loaded += j == 0
                reused += j > 0
                deadlines[panel] = (loaded + reused, reused)
        for deadline in deadlines:
            if deadline is not None:
                positions.append(max(positions[-1] if positions else (0, 0), deadline))
            else:
                positions.append(positions[-1])
    return positions


def timing(log):
    # Last variant for each layer must be the T4096 balance 5, 64-row expansion trial.
    result = {}
    active = {}
    for line in log.read_text().splitlines():
        if line.startswith("balance "):
            balance = line.split()[-1]
        if line.startswith("expand rows "):
            expand = line.split()[-1]
        if line.startswith(("windows 4096 sum ", "windows 4096 receive ")):
            fields = line.split()
            active[fields[2]] = list(map(float, fields[3:]))
        if line.startswith("fused prompt MoE 4096") and balance == "5" and expand == "64":
            assert all(len(active[k]) == ROWS // PANEL for k in ("sum", "receive"))
            result[len(result)] = active
            active = {}
    assert len(result) == 2
    return dict(zip((5, 27), result.values()))


def estimate(sequence, sample, width, price):
    # Preserve observed token-dependent scatter and service costs. Apply
    # differential delay relative to the original order at each boundary.
    control = schedule(sequence, 1)
    since_first = sample["sum"][-1] - sample["sum"][0]
    group_us = since_first / (control[-1][0] - control[0][0])
    candidate = schedule(sequence, width)
    observed = sample["receive"]
    stall = max(
        (
            ready + (count - base) * group_us - hits * price - (observed[i - 1] if i else observed[0])
            for i, (ready, (base, _), (count, hits)) in enumerate(zip(sample["sum"], control, candidate))
        ),
        default=0,
    )
    return round(group_us, 3), round(max(0, stall), 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("log", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    schedules = {}
    for path in sorted(args.goldens.glob("layer_*.pt")):
        data = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        if "expert_ids" in data:
            schedules[int(path.stem[-2:])] = groups(data["expert_ids"])
    assert len(schedules) == 28
    controls = timing(args.log)
    for width in [1, 2, 4, 8, 16]:
        totals = [schedule(seq, width)[-1] for seq in schedules.values()]
        ngroups, savings = map(mean, zip(*totals))
        delays = [estimate(schedules[layer], sample, width, EXPOSED_US) for layer, sample in controls.items()]
        print(
            f"window {width*PANEL} groups {ngroups:.2f} reused {savings:.2f} "
            f"DRAM {savings*DRAM_US:.2f} us marginal {savings*EXPOSED_US:.2f} us "
            f"(us/group, modeled stall us) L5,27 {delays}"
        )


if __name__ == "__main__":
    main()
