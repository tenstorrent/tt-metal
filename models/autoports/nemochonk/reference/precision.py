# SPDX-License-Identifier: Apache-2.0
"""Estimate sensitivity to BFP8_B GDP weights without altering the fp32 baseline."""

import argparse
import json

import torch
from fp32 import LOCAL, Checkpoint, generate, snapshot_path
from score import compare
from value_columns import VALUE_SLOTS


def rounded(weight):
    # The streamed matrix is transposed. Each face row shares one exponent
    # across 16 output channels for a single input channel. The seven-bit
    # magnitude is rounded to nearest even and saturated at 127.
    group = weight.view(-1, 16, weight.shape[-1])
    exponent = torch.frexp(group.abs().amax(1, keepdim=True))[1]
    step = torch.exp2(exponent.float() - 7)
    return (group / step).round_().clamp_(-127, 127).mul_(step).flatten(0, 1)


class Approximate(Checkpoint):
    up = ("wq.weight", "wk.weight", "wv.weight", "w_beta.weight", "w_decay.weight", "wo_gate.weight")

    def __init__(self, path, first, both, protect_v=False):
        super().__init__(path)
        self.first, self.both = first, both
        self.protect_v = protect_v
        self.layer, self.weights = None, {}

    def __call__(self, name):
        parts = name.split(".", 3)
        original = super().__call__
        if len(parts) != 4 or parts[0] != "layers" or parts[2] != "attention":
            return original(name)
        index, key = int(parts[1]), parts[3]
        if index < self.first or self.config["hybrid_layer_pattern"][index] != "M":
            return original(name)
        if self.both and key == "wo.weight":
            return rounded(original(name))
        if key not in self.up:
            return original(name)
        if index != self.layer:
            # Gate, beta and decay columns share the final groups of each
            # 784-wide head. Quantize them jointly before splitting them.
            prefix = f"layers.{index}.attention."
            weights = [original(prefix + k).reshape(24, -1, 3072) for k in self.up]
            packed = torch.nn.functional.pad(torch.cat(weights, 1), (0, 0, 0, 12))
            q = rounded(packed).view(24, 784, 3072)
            if self.protect_v:
                # Keep the same complete worker stripes as the device.
                full = packed.view(4, -1, 3072)
                estimate = q.view_as(full)
                for bank, slot in enumerate(VALUE_SLOTS):
                    start = (bank * 4 + slot) * 160
                    estimate[:, start : start + 160] = full[:, start : start + 160]
            parts = q[:, :772].split([w.shape[1] for w in weights], dim=1)
            self.weights = {k: value.flatten(0, 1) for k, value in zip(self.up, parts)}
            self.layer = index
        return self.weights[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--both", action="store_true", help="also approximate wo")
    parser.add_argument("--protect-v", action="store_true", help="preserve one V-heavy worker per DRAM bank")
    parser.add_argument("--first", type=int, default=0, help="first mixer eligible for BFP8_B")
    parser.add_argument("--threads", type=int, default=2, choices=range(1, 11))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    ckpt = Approximate(snapshot_path(), args.first, args.both, args.protect_v)
    data = torch.load(LOCAL / "short" / "tokens.pt", weights_only=True)
    dst = LOCAL / f"bfp8_{'both' if args.both else 'up'}_{args.first}{'_v' if args.protect_v else ''}"
    generate(ckpt, data, dst, 0, layers=False)
    print(json.dumps(compare(LOCAL / "short", dst / "logits.pt")))


if __name__ == "__main__":
    main()
