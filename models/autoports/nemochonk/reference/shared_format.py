# SPDX-License-Identifier: Apache-2.0
"""Measure sensitivity of non-routed FFNs to three independently rounded transfers.

Keep all other decisions and the residual input fixed at their FP32 values.
This estimates the contribution of local rounding. Use actual served runs
to capture upstream errors, routing changes and hardware rounding.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from boundary import round_residual
from fp32 import Checkpoint, snapshot_path, write

TRIALS = ((7, 7, 7), (7, 10, 7), (10, 7, 7), (7, 7, 10), (7, 10, 10), (10, 10, 10), (23, 23, 23))


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def selection(folder):
    p = read(folder / "logits.pt")["positions"]
    mask = read(folder / "tokens.pt")["score_mask"]
    live = p[mask[p]]
    if len(live) < 64:
        raise ValueError(f"Need at least 64 scorable positions in {folder}")
    return live[torch.linspace(0, len(live) - 1, 64).round().long()]


def trial(ckpt, layer, roots):
    shared = ckpt.config["hybrid_layer_pattern"][layer + 1] == "E"
    name = "shared_experts" if shared else "ffn.ffn"
    index = layer if shared else layer + 1

    def w(k):
        return ckpt(f"layers.{index}.{k}")

    up, down = w(name + ".w1.weight"), w(name + ".w2.weight")
    records = [read(path / f"layer_{layer:02d}.pt") for path in roots]

    def gather(field):
        return torch.cat([r[field][p] for r, p in zip(records, roots.values(), strict=True)])

    x = gather("ffn_input")
    post, target = gather("post_attention"), gather("output")
    routed = gather("routed_output") if shared else 0.0
    result = {}
    products = {}
    hidden = {}
    for a, b, c in TRIALS:
        if a not in hidden:
            h = torch.nn.functional.linear(round_residual(x, a), up)
            hidden[a] = (h / 16).tanh().mul_(16).relu_().square_()
        if (a, b) not in products:
            h = round_residual(hidden[a], b)
            products[a, b] = torch.stack(
                [torch.nn.functional.linear(part, wt) for part, wt in zip(h.chunk(4, 1), down.chunk(4, 1), strict=True)]
            )
        update = round_residual(products[a, b], c).sum(dim=0)
        y = write(post, routed + update, w, "ffn")
        error = (y - target).flatten(1).norm(dim=1) / target.flatten(1).norm(dim=1)
        if not torch.isfinite(error).all() or (a == 23 and error.max() > 1e-4):
            raise ValueError(f"Bad full-precision TP reconstruction or nonfinite estimate at {layer}")
        result[f"{a}/{b}/{c}"] = [v.square().mean().sqrt().item() for v in error.split(64)]
    return dict(index=layer, kind=name, errors=result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path, nargs="+")
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ckpt = Checkpoint(snapshot_path(), pread=True)
    roots = {d: selection(d) for d in args.teacher}
    print(json.dumps({"teachers": [d.name for d in roots]}), flush=True)
    pattern = ckpt.config["hybrid_layer_pattern"]
    for i, kind in enumerate(pattern[:-1]):
        if kind in "M*" and pattern[i + 1] in "-E":
            row = trial(ckpt, i, roots)
            print(json.dumps(dict(seconds=time.monotonic() - start, **row)), flush=True)


if __name__ == "__main__":
    main()
