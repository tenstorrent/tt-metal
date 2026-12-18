# SPDX-License-Identifier: Apache-2.0
"""Price cross-window expert grouping from saved, disjoint TT prompt routes."""

import argparse
from pathlib import Path

import torch


def counts(ids):
    assert ids.ndim == 3 and ids.shape[1:] == (28, 10) and ids.min() >= 0 and ids.max() < 512
    index = ids.transpose(0, 1).reshape(28, -1).long()
    return torch.zeros(28, 512, dtype=torch.long).scatter_add_(1, index, torch.ones_like(index))


def groups(n):
    return ((n + 31) // 32).sum(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--routed-us", type=float, required=True, help="Measured exposed time of one grouped expert tile")
    args = p.parse_args()
    torch.set_num_threads(1)
    data = [torch.load(args.directory / f"suffix_{pos}_4096.pt", weights_only=True) for pos in (4096, 32768)]
    assert all(t.shape == (4096, 28, 10) for t in data)
    print("rows,mean_groups,groups_per_4k,saved_dram_ms,saved_routed_ms,max_groups,max_lane_plan_bytes")
    for rows in (4096, 4608, 5120, 6144, 8192):
        trials = []
        for left, right in [data, data[::-1]]:
            combined = torch.cat([left, right[: rows - 4096]])
            trials.append(groups(counts(combined)))
        observed = torch.cat(trials).float().mean().item()
        if rows == 4096:
            base = observed
        scaled = observed * 4096 / rows
        saved = (base - scaled) * 28
        capacity = (10 * rows + 31 * 512) // 32
        # 16-bit record, 32 IDs. Header holds a count and one watermark per 128 rows.
        lane = (capacity + 2) // 3
        size = ((lane * 68 + 2 * (1 + rows // 128) + 63) // 64) * 64
        print(
            f"{rows},{observed:.2f},{scaled:.2f},{saved*2*8*96*896/512e6:.3f},"
            f"{saved*args.routed_us/1000:.3f},{capacity},{size}"
        )


if __name__ == "__main__":
    main()
