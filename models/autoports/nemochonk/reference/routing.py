# SPDX-License-Identifier: Apache-2.0
"""Isolate BF16 rounding on fp32 inputs before comparing top-ten sets."""

import argparse
import collections
from pathlib import Path

import torch

from .fp32 import Checkpoint, rms, snapshot_path


@torch.inference_mode()
def compare(path):
    ckpt = Checkpoint(snapshot_path())
    counts = collections.Counter()
    failed = collections.defaultdict(list)
    swaps = collections.Counter()
    total = 0
    for file in sorted(path.glob("layer_*.pt")):
        g = torch.load(file, mmap=True, weights_only=True, map_location="cpu")
        if "expert_ids" not in g:
            continue
        layer = int(file.stem[-2:])

        def w(k):
            return ckpt(f"layers.{layer}." + k)

        gate = w("gate.weight")
        gamma = w("shortcut_moe_pre_norm.weight")
        mix = w("shortcut_moe_reader.read_logit").sigmoid()[None, :, None]
        bias = w("router_biases")
        ids = g["expert_ids"].sort(-1).values
        total += len(ids)
        assert torch.equal(gate, gate.bfloat16().float())
        for mode in range(8):
            x = g["input"]
            if mode & 1:
                x = x.bfloat16().float()
            summed = (x * mix).sum(1)
            if mode & 2:
                summed = summed.bfloat16().float()
            shortcut = rms(summed, gamma)
            if mode & 4:
                shortcut = shortcut.bfloat16().float()
            score = (shortcut @ gate.T).sigmoid() + bias
            chosen = score.topk(10).indices
            miss = ~(chosen[:, :, None] == ids[:, None, :]).any(-1)
            counts[mode] += int(miss.any(-1).sum())
            swaps[mode] += int(miss.sum())
            failed[mode].extend((layer, p) for p in [0, 17, 235, 511] if miss[p].any())
    for mode in range(8):
        print(
            f"flags={mode:03b} rows={total} sets_changed={counts[mode]} swaps={swaps[mode]} checkpoints={failed[mode]}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goldens", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    compare(args.goldens)
