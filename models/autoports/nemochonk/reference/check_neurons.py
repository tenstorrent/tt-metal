# SPDX-License-Identifier: Apache-2.0
"""Check W1 face packing against fixed fp32 shared-expert inputs and full-model logits."""
import argparse
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from bfp import rounded
from fp32 import Checkpoint, generate, snapshot_path, write
from neuron_order import fine_round, neuron_order
from score import compare

MODES = ("original", "norm", "amax", "weighted", "relative", "fine", "norm_fine")


def key(mode):
    return "original" if mode == "fine" else mode.removesuffix("_fine")


def pack(weight, mode):
    if mode.endswith("fine"):
        packed = fine_round(weight)
        assert torch.equal(rounded(packed.bfloat16().float()), packed)
        return packed
    return rounded(weight)


class Permuted(Checkpoint):
    def __init__(self, path, mode):
        super().__init__(path)
        self.mode = mode

    def __call__(self, name):
        weight = super().__call__(name)
        if name.endswith(".shared_experts.w1.weight"):
            down = super().__call__(name.replace(".w1.", ".w2."))
            order = neuron_order(weight, down, key(self.mode))
            return pack(weight[order], self.mode)[order.argsort()]
        return weight


def effects(index, g, ckpt):
    def w(name):
        return ckpt(f"layers.{index}.{name}")

    up = w("shared_experts.w1.weight")
    down = w("shared_experts.w2.weight")
    for mode in MODES:
        order = neuron_order(up, down, key(mode))
        assert torch.equal(order.sort().values, torch.arange(up.size(0)))
        assert torch.equal(order // 1024, torch.arange(up.size(0)) // 1024)
        x = F.linear(g["ffn_input"], pack(up[order], mode))
        act = (16 * torch.tanh(x / 16)).relu().square()
        change = F.linear(act, down[:, order]) - g["shared_output"]
        residual = write(g["post_attention"], g["ffn_output"] + change, w, "ffn")
        yield mode, float(change.norm() / g["ffn_output"].norm()), float(
            (residual - g["output"]).norm() / g["output"].norm()
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--full", choices=MODES)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.full:
        if not args.out:
            p.error("Choose an unused output directory")
        data = torch.load(args.goldens / "tokens.pt", weights_only=True)
        generate(Permuted(snapshot_path(), args.full), data, args.out, 0, layers=False)
        print(compare(args.goldens, args.out / "logits.pt"))
        return
    ckpt = Checkpoint(snapshot_path())
    total = defaultdict(float)
    for path in sorted(args.goldens.glob("layer_*.pt")):
        g = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if "shared_output" not in g:
            continue
        i = int(path.stem[-2:])
        for mode, update, residual in effects(i, g, ckpt):
            print(i, mode, update, residual, flush=True)
            total[mode] += residual**2
    for mode in MODES:
        print("relative SSE", mode, total[mode] / total["original"])


if __name__ == "__main__":
    main()
