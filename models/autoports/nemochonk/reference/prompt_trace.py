# SPDX-License-Identifier: Apache-2.0
"""Reproduce the contiguous 4K fp32 trace and count expert tiles on CPU."""

import argparse
import statistics
from pathlib import Path

import fp32
import torch


def occupancy(experts, chunk):
    # A new 32-row matmul group starts at each expert's first occurrence
    # and every 32 assignments thereafter. Each chunk gets its own plan.
    return sum(int(((x.flatten().bincount(minlength=512) + 31) // 32).sum()) for x in experts.split(chunk))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=fp32.LOCAL / "fp4096")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--source", type=Path, default=fp32.LOCAL / "gold_32768")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.generate:
        source = torch.load(args.source / "tokens.pt", weights_only=True)
        data = {k: source[k][:4096].clone() for k in ("input_ids", "score_mask")}
        assert len(data["input_ids"]) == 4096
        # This diagnostic scores every position in the final window.
        # It does not replace the independent long or model-written samples.
        data["score_mask"].fill_(True)
        fp32.generate(fp32.Checkpoint(fp32.snapshot_path()), data, args.folder, 3584, layers=True)
    samples = []
    print("layer unique T4096 T2048 T512 T128 first128")
    for path in sorted(args.folder.glob("layer_*.pt")):
        layer = torch.load(path, mmap=True, weights_only=True)
        if "expert_ids" not in layer:
            continue
        ids = layer["expert_ids"]
        assert ids.shape == (4096, 10) and 0 <= ids.min() and ids.max() < 512
        row = [ids.unique().numel(), *[occupancy(ids, k) for k in (4096, 2048, 512, 128)], occupancy(ids[:128], 128)]
        print(path.stem, *row)
        samples.append(row)
    assert len(samples) == 28
    print("mean", *map(statistics.mean, zip(*samples)))


if __name__ == "__main__":
    main()
