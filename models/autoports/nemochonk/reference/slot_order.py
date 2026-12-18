# SPDX-License-Identifier: Apache-2.0
"""Estimate expert reloads eliminated by reordering into the same physical weight slot."""

import argparse
import statistics
from collections import defaultdict, deque
from pathlib import Path

import torch

from .group_order import EXPOSED_US, GROUP_US, WEIGHT_US, tiles


def assign(sequence, lookahead, balance=5, tail=0):
    # assignment.hpp visits one extra group on lane 0 after every 5 rounds.
    # The two 96-tile slots alternate independently on each lane.
    queues = defaultdict(deque)
    for i, expert in enumerate(sequence):
        queues[expert].append(i)
    last = [[None, None] for lane in range(3)]
    slot = [0] * 3
    seen = bytearray(len(sequence))
    first = hits = 0
    for i in range(len(sequence)):
        lane = (i % (3 * balance + 1)) % 3 if balance else i % 3
        s = slot[lane]
        old = last[lane][s]
        repeated = queues[old]
        # Limit how far a displaced earliest-deadline group can fall behind.
        ahead = min(lookahead, max(0, len(sequence) - tail - first))
        if repeated and repeated[0] <= first + ahead and i - first <= ahead // 2:
            pick = repeated[0]
        else:
            pick = first
        expert = sequence[pick]
        assert pick == queues[expert].popleft() and not seen[pick]
        seen[pick] = 1
        if pick == first:
            while first < len(sequence) and seen[first]:
                first += 1
        hits += int(expert == old)
        last[lane][s] = expert
        slot[lane] ^= 1
        yield pick, first, hits
    assert all(seen)


def simulate(panels, delay, limit, tail):
    groups = sum(panels, [])
    marks = []
    required = 0
    for panel in panels:
        required += len(panel)
        marks.append(required)
    done = 0
    times = [0] * 3
    for i, (_, first, hits) in enumerate(assign(groups, limit, tail=tail)):
        while done < len(marks) and marks[done] <= first:
            for j, cost in enumerate((0, EXPOSED_US, WEIGHT_US)):
                times[j] = max(times[j], (i + 1) * GROUP_US - hits * cost) + delay
            done += 1
    assert done == len(panels)
    return hits, *times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--delay", type=float, default=170)
    args = parser.parse_args()
    layers = []
    for path in sorted(args.folder.glob("layer_*.pt")):
        gold = torch.load(path, weights_only=True, mmap=True)
        if "expert_ids" in gold:
            ids = gold["expert_ids"]
            assert ids.shape == (4096, 10)
            layers.append(tiles(ids))
    assert len(layers) == 28
    print("lookahead, protected tail, additional hits, extra release delay, gain at 0.595 and 3.264 us/hit")
    base = [simulate(p, args.delay, 0, 0) for p in layers]
    for limit in (0, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536):
        for tail in (0, 192, 384):
            cand = [simulate(p, args.delay, limit, tail) for p in layers]
            delta = [statistics.mean(a[j] - b[j] for a, b in zip(base, cand, strict=True)) for j in range(4)]
            print(limit, tail, round(-delta[0], 1), round(-delta[1], 1), round(delta[2], 1), round(delta[3], 1))


if __name__ == "__main__":
    main()
