# SPDX-License-Identifier: Apache-2.0
"""Bound alternative long-context pruning policies on saved indexer inputs.

The model approximates the scores in fp32, truncates up to 31 keys per
partition, and excludes current-window rows. Reports workload, not latency.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

TOP = 2048
RESERVE = 96
LIMIT = 4064


def best(x, k):
    if len(x) < k:
        return x
    return np.partition(x, len(x) - k)[-k:]


def guarded(shards, bits):
    xs = np.concatenate([best(s, TOP) for s in shards])
    if len(xs) < TOP + RESERVE:
        return 0
    key = int(best(xs, TOP + RESERVE)[0])
    # Simulate only finite normal inputs. Current 5-bit bins clamp
    # to a 32-exponent window on either side of zero.
    high = key >> 18
    if bits == 5:
        base = 11872 if key >= 2**31 else 3488
        lo = (min(high, base + 1023) << 18) if high > base else key & (1 << 31)
    else:
        lo = key & (-1 << (23 - bits))
    return max(0, lo - 8193)


class Shard:
    def __init__(self, x):
        self.keys = x
        self.kept = x[:0]
        self.cutoff = 0
        self.stats = np.zeros(6, dtype=np.int64)

    def compact(self):
        x = self.kept
        top = best(x, TOP)
        edge = int(top[0])
        coarse = edge & (-1 << 21)
        above = x >= coarse
        self.stats[2] += 1
        if above.sum() + 1024 > len(x) or not coarse:
            self.stats[3] += 1
            self.stats[4] += int(((x >> 21) == (edge >> 21)).sum())
            self.stats[5] += int(((x >> 21) == (edge >> 21)).all())
            self.kept = top
            self.cutoff = edge
        else:
            self.kept = x[above]
            self.cutoff = coarse - 1

    def ingest(self, lo, end, cutoff):
        if cutoff > self.cutoff:
            self.cutoff = cutoff
            self.kept = self.kept[self.kept > cutoff]
        while lo < end:
            data = self.keys[lo:end]
            passed = np.flatnonzero(data > self.cutoff)
            cap = LIMIT - len(self.kept)
            emit = lo + (int(passed[cap]) | 31) + 1 if len(passed) > cap else end
            accepted = passed[passed < emit - lo]
            self.stats[0] += len(accepted)
            mask = (data[: emit - lo] > self.cutoff).reshape(-1, 2, 2, 8)
            self.stats[1] += mask.any((1, 3)).sum()
            self.kept = np.concatenate((self.kept, data[accepted]))
            lo = emit
            if len(self.kept) > LIMIT and lo < len(self.keys):
                self.compact()


def simulate(data):
    length = data.shape[1]
    assert length > 131072 and length % 32 == 0
    oracle = guarded(data, 23)
    target = np.sort(best(data.ravel(), TOP))
    for name, bits, tail, blocks in (
        ("base", 5, 0, 0),
        ("fine", 8, 0, 0),
        ("pilot", 5, 5, 1),
        ("finepilot", 8, 5, 1),
        ("twice", 5, 5, 2),
        ("thrice", 5, 5, 3),
        ("four", 5, 5, 4),
        ("strided", 5, 0, 1),
        ("ideal", 23, 0, 0),
    ):
        shards = [Shard(x) for x in data]
        if tail:
            sample = [data[-2, -TOP * blocks :], data[-1, -TOP * blocks * tail :]]
        elif blocks:
            sample = data.reshape(6, -1, 32)[:, :: (length // TOP)].reshape(6, -1)[:, :TOP]
        else:
            sample = []
        threshold = oracle if name == "ideal" else guarded(sample, bits) if len(sample) else 0
        for lo, end in zip((0, 2048, 8192, 32768, 131072), (2048, 8192, 32768, 131072, length)):
            assert threshold <= int(target[0])
            for s in shards:
                s.ingest(lo, end, threshold)
            if end < length and (end != 2048 or not len(sample)):
                threshold = max(threshold, guarded([s.kept for s in shards], bits))
        winners = np.sort(best(np.concatenate([s.kept for s in shards]), TOP))
        assert np.array_equal(winners, target)
        yield name, np.stack([s.stats for s in shards])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--rows", type=int, default=32)
    args = p.parse_args()
    assert args.rows % 8 == 0 and 8 <= args.rows <= 512
    torch.set_num_threads(3)
    all_stats = {}
    for path in sorted(args.capture.glob("capture_*.pt")):
        c = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        width = c["prefix"] // 192 * 32
        k = c["keys"][: 6 * width].float()
        for i in range(0, args.rows, 8):
            q = c["iq"][i : i + 8].float()
            mix = c["mix"][i : i + 8].float()
            score = (q.reshape(32, 128) @ k.T).relu_().reshape(8, 4, -1)
            score = (score * mix[:, :, None]).sum(1).view(8, 6, width).numpy()
            values = score.view(np.uint32)
            keys = np.where(score >= 0, values ^ np.uint32(1 << 31), ~values)
            for row in keys:
                for name, stats in simulate(row):
                    all_stats.setdefault(name, []).append(stats)
        print("verified", c["layer"], args.rows, flush=True)
    for name, parts in all_stats.items():
        # Four rows per data mover. The most loaded worker determines
        # a synchronization point for every eight-query cluster.
        sums = np.stack(parts).reshape(-1, 2, 4, 6, 6).sum(2)
        heavy = sums.max((1, 2))
        print(name, "peak means", heavy.mean(0).round(1), "p95", np.quantile(heavy, 0.95, axis=0).round(1))


if __name__ == "__main__":
    main()
