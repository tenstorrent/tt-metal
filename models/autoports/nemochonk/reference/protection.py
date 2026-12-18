# SPDX-License-Identifier: Apache-2.0
"""Estimate isolated shared FFN error on a fixed CPU layer trace. No next-token labels."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import fp32
from .bfp import rounded
from .neuron_order import neuron_order


def residual_error(sample, index, ckpt, order):
    def w(name):
        return ckpt(f"layers.{index}." + name)

    up, down = w("shared_experts.w1.weight"), w("shared_experts.w2.weight")
    rows = neuron_order(up, down, order)
    W = rounded(up[rows])
    assert torch.equal(rounded(W.bfloat16().float()), W)
    x = F.linear(sample["ffn_input"], W)
    shared = F.linear((16 * torch.tanh(x / 16)).relu().square(), down[:, rows])
    output = fp32.write(sample["post_attention"], sample["routed_output"] + shared, w, "ffn")
    delta = output - sample["output"]
    return (delta.norm() / sample["output"].norm()).item()


def rank(errors, fraction=0.80):
    assert errors and 0 < fraction <= 1
    ordered = sorted(errors, key=lambda i: (-errors[i], i))
    energy = sum(value**2 for value in errors.values())
    covered = 0
    for n, i in enumerate(ordered, 1):
        covered += errors[i] ** 2
        if covered >= energy * fraction or n == len(errors):
            return ordered[:n], covered / energy, energy


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    ckpt = fp32.Checkpoint(fp32.snapshot_path())
    errors = {"original": {}, "norm": {}}
    start = time.monotonic()
    for path in sorted(a.folder.glob("layer_*.pt")):
        sample = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        if "shared_output" not in sample:
            continue
        i = int(path.stem[-2:])
        for order in errors:
            errors[order][i] = residual_error(sample, i, ckpt, order)
        print(i, *(round(group[i], 9) for group in errors.values()), round(time.monotonic() - start, 2), flush=True)
    for order, group in errors.items():
        assert len(group) == 28
        layers, cover, energy = rank(group)
        print(order, "protect", layers, "coverage", cover, "total", energy, "floor_us", 5.76 * len(layers))


if __name__ == "__main__":
    main()
