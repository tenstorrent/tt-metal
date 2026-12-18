# SPDX-License-Identifier: Apache-2.0
"""Bound savings from caching BFP8_B tiles on a real routed batch."""

import argparse
import statistics
from collections import Counter

import torch


def reads(sequence, capacity, ahead, window):
    following = {}
    next_gap = {}
    for i in reversed(range(len(sequence))):
        expert = sequence[i]
        next_gap[i] = following.get(expert, 9999) - i
        following[expert] = i
    active = {}
    free = list(range(capacity))
    release = {}
    misses = 0
    for i, expert in enumerate(sequence):
        if i in release:
            free.append(release.pop(i))
        slot = active.pop(expert, None)
        if slot is None:
            misses += 1
            if not free or next_gap[i] > window:
                continue
            slot = free.pop()
        if next_gap[i] <= window:
            active[expert] = slot
        else:
            release[i + ahead] = slot
    return misses


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    for path in args.paths:
        routes = torch.load(path, weights_only=True, map_location="cpu")
        steps, layers, batch, k = routes.shape
        assert k == 10 and layers == 28
        rows = routes.flatten(2).flatten(0, 1).tolist()
        baseline = batch * k
        print(path, steps, batch, "loads", baseline, "distinct", statistics.mean(len(Counter(row)) for row in rows))
        for ahead in (3, 4):
            for window in (40, 64, 96, 160):
                avg = [statistics.mean(reads(row, slots - ahead, ahead, window) for row in rows) for slots in (13, 17)]
                us = (baseline - statistics.mean(avg)) * 2 * 768 * 1024 * 17 / 16 / 512000
                print(
                    ahead, window, [round(x, 2) for x in avg], f"DRAM saving {us:.2f} us/layer {us*28/1000:.3f} ms/step"
                )


if __name__ == "__main__":
    main()
