# SPDX-License-Identifier: Apache-2.0
"""Isolate BFP8_B quantization errors in each of the shared expert reader's three matrices."""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from fp32 import Checkpoint, generate, snapshot_path, write
from precision import rounded
from score import compare


class Reduced(Checkpoint):
    def __init__(self, path, mode):
        super().__init__(path)
        self.mode = mode

    def __call__(self, name):
        weight = super().__call__(name)
        if name.endswith(".shared_experts.w1.weight"):
            return rounded(weight)
        if self.mode != "w1" and name.endswith(".shared_experts.w2.weight"):
            return rounded(weight)
        if self.mode == "all" and name.endswith(".routed_expert_up_proj.weight"):
            return rounded(weight)
        return weight


def effects(index, g, ckpt):
    def w(name):
        return ckpt(f"layers.{index}.{name}")

    def act(weights):
        x = F.linear(g["ffn_input"], weights)
        return (16 * torch.tanh(x / 16)).relu().square()

    up = w("shared_experts.w1.weight")
    down = w("shared_experts.w2.weight")
    expand = w("routed_expert_up_proj.weight")
    latent = g["routed_output"]
    # Expansion has 3072 outputs over 768 inputs. The pre-expansion
    # latent is not a golden. Recover it using the full-rank map.
    rhs = expand.T @ latent.T
    z = torch.linalg.solve(expand.T @ expand, rhs).T.contiguous()
    assert float((F.linear(z, expand) - latent).norm() / latent.norm()) < 1e-4
    a = act(up)
    b = act(rounded(up))
    lo = rounded(down)
    e = F.linear(z, rounded(expand)) - latent
    for label, change in [
        ("w1", F.linear(b, down) - g["shared_output"]),
        ("w2", F.linear(a, lo) - g["shared_output"]),
        ("expand", e),
        ("shared", F.linear(b, lo) - g["shared_output"]),
        ("all", F.linear(b, lo) - g["shared_output"] + e),
    ]:
        residual = write(g["post_attention"], g["ffn_output"] + change, w, "ffn")
        yield label, float(change.norm() / g["ffn_output"].norm()), float(
            (residual - g["output"]).norm() / g["output"].norm()
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument("--full", choices=("w1", "shared", "all"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    if args.full:
        if not args.out:
            p.error("Choose an unused output directory")
        data = torch.load(args.goldens / "tokens.pt", weights_only=True)
        generate(Reduced(snapshot_path(), args.full), data, args.out, 0, layers=False)
        print(compare(args.goldens, args.out / "logits.pt"))
        return
    ckpt = Checkpoint(snapshot_path())
    for path in sorted(args.goldens.glob("layer_*.pt")):
        g = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if "shared_output" not in g:
            continue
        i = int(path.stem[-2:])
        for label, update, residual in effects(i, g, ckpt):
            print(i, label, update, residual, flush=True)


if __name__ == "__main__":
    main()
