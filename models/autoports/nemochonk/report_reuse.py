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


def farthest(sequence, slots, ahead):
    """Return the positions that fetch a stripe in reuse.hpp's farthest mode.

    A last use holds its slot until the corresponding unpack credit retires.
    Otherwise evict only a retired stripe, breaking ties by last use and ID.
    """
    assert slots > ahead > 0
    after = {}
    future = [None] * len(sequence)
    for i in reversed(range(len(sequence))):
        e = sequence[i]
        future[i] = after.get(e)
        after[e] = i
    active = {}
    retire = set()
    misses = []
    for i, e in enumerate(sequence):
        retire.discard(i)
        if e not in active:
            misses.append(i)
            if len(retire) + len(active) == slots:
                _, _, drop = max(item for item in active.values() if item[1] <= i)
                del active[drop]
        if future[i] is None:
            active.pop(e, None)
            retire.add(i + ahead)
        else:
            active[e] = (future[i], i + ahead, e)
        assert len(retire) + len(active) <= slots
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
        if batch == 16:
            distinct = statistics.mean(len(set(r)) for r in rows)
            for ahead in (3, 4, 6):
                counts = [statistics.mean(len(farthest(r, slots, ahead)) for r in rows) for slots in (19, 22, 24)]
                repeated = (counts[0] + (counts[1] + counts[2]) / 2) / 2 - distinct
                wasted = 28 * repeated * 2 * 768 * 1024 * 17 / 16 / 512e6
                print("farthest", ahead, [round(n, 3) for n in counts], f"reread cost {wasted:.4f} ms/step")
        for ahead in (3, 4):
            for window in (40, 64, 96, 160):
                avg = [statistics.mean(reads(row, slots - ahead, ahead, window) for row in rows) for slots in (13, 17)]
                us = (baseline - statistics.mean(avg)) * 2 * 768 * 1024 * 17 / 16 / 512000
                print(
                    ahead, window, [round(x, 2) for x in avg], f"DRAM saving {us:.2f} us/layer {us*28/1000:.3f} ms/step"
                )


if __name__ == "__main__":
    main()
