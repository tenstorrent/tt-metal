# SPDX-License-Identifier: Apache-2.0
"""Study a causal two-stage sparse scan using conservative block maxima."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .compactions import TOP, Shard, best, guarded


def estimate(x, group, bits, full):
    n, shards, k = x.shape
    maxima = x.reshape(n, shards, -1, group).max(-1)
    lo = ~np.uint32((1 << (23 - bits)) - 1)
    lower = maxima & lo
    high = maxima | ~lo
    visits = []
    work = []
    for row, sample, bound in zip(x, lower, high):
        threshold = guarded(row if full else sample, 23)
        pages = bound > threshold
        assert np.all(row.reshape(shards, -1, group)[~pages] <= threshold)
        visits.append(pages.reshape(shards, k // 32, -1).any(-1))
        pieces = [Shard(s) for s in row]
        for s in pieces:
            s.ingest(0, k, threshold)
        target = np.sort(best(row.ravel(), TOP))
        winners = np.sort(best(np.concatenate([s.kept for s in pieces]), TOP))
        assert np.array_equal(target, winners)
        work.append([s.stats[:4] for s in pieces])
    union = np.stack(visits).any(0).mean(-1)
    counts = np.array(work).reshape(2, 4, shards, 4).sum(1)
    return [union.mean(), union.max(), *counts.max((0, 1))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--rows", type=int, default=32)
    args = p.parse_args()
    torch.set_num_threads(2)
    results = {}
    for path in sorted(args.capture.glob("capture_*.pt")):
        c = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        k = (c["prefix"] // 192) * 32
        keys = c["keys"][: 6 * k].float()
        for i in range(0, args.rows, 8):
            q = c["iq"][i : i + 8].float()
            w = c["mix"][i : i + 8].float()
            values = ((q.reshape(32, 128) @ keys.T).relu_().view(8, 4, 6, k) * w[:, :, None, None]).sum(1).numpy()
            v = values.view(np.uint32)
            x = np.where(values < 0, ~v, v ^ np.uint32(1 << 31))
            for group, bits in ((32, 7), (32, 5), (16, 7), (8, 7), (32, 23)):
                stats = estimate(x, group, bits, bits == 23)
                results.setdefault((group, bits), []).append(stats)
        print("verified layer", c["layer"], flush=True)
    for key, rows in results.items():
        print(key, "mean", np.mean(rows, 0).round(4), "p95", np.quantile(rows, 0.95, axis=0).round(4))


if __name__ == "__main__":
    main()
