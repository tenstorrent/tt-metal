# SPDX-License-Identifier: Apache-2.0
"""Test pilot histogram widths against full top-k on causal score captures."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .compactions import TOP, Shard, best, guarded


def cost(row, n, target, spread):
    # The actual last shard can have up to 31 padded keys. Use aligned
    # disjoint historical blocks, excluding the new query window.
    width = row.shape[1]
    if spread:
        sample = [s[-n:] for s in row]
    else:
        sample = [row[-2, -n:], row[-1, -5 * n :]]
    threshold = guarded(sample, 5)
    assert threshold <= target[0]
    states = [Shard(s) for s in row]
    for lo, end in zip((0, 8192, 32768, 131072), (8192, 32768, 131072, width)):
        for shard in states:
            shard.ingest(lo, end, threshold)
        if end < width:
            threshold = max(threshold, guarded([s.kept for s in states], 5))
    assert np.array_equal(np.sort(best(np.concatenate([s.kept for s in states]), TOP)), target)
    return np.stack([s.stats for s in states])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--rows", type=int, default=32)
    a = p.parse_args()
    assert 8 <= a.rows <= 512 and a.rows % 8 == 0
    torch.set_num_threads(2)
    results = {}
    for path in sorted(a.capture.glob("capture_*.pt")):
        c = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        width = c["prefix"] // 192 * 32
        assert width > 131072
        keys = c["keys"][: 6 * width].float()
        for i in range(0, a.rows, 8):
            q = c["iq"][i : i + 8].float()
            mix = c["mix"][i : i + 8].float()
            logits = (q.view(32, 128) @ keys.T).relu_().view(8, 4, -1)
            score = (logits * mix[:, :, None]).sum(1).view(8, 6, width).numpy()
            bits = score.view(np.uint32)
            rows = np.where(score >= 0, bits ^ np.uint32(1 << 31), ~bits)
            for row in rows:
                target = np.sort(best(row.flatten(), TOP))
                for k, spread in (
                    (8192, False),
                    (8192, True),
                    (12288, False),
                    (16384, False),
                    (20480, False),
                    (24576, False),
                    (width // 160 * 32, False),
                ):
                    assert k < 65536 and k % 32 == 0 and width >= 5 * k
                    results.setdefault((k, spread), []).append(cost(row, k, target, spread))
        print("verified", c["layer"], a.rows, flush=True)
    for mode, stats in results.items():
        s = np.array(stats).reshape(-1, 2, 4, 6, 6).sum(2)
        peak = s.max((1, 2))
        print(mode, "mean", peak.mean(0).round(2), "p95", np.quantile(peak, 0.95, axis=0).round(2))
    assert results


if __name__ == "__main__":
    main()
