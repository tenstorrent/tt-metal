# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate late expert product error on fixed suffix inputs, without device access."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig

from .face_alignment import errors, exponent, truncate


def split(x, width, bits, clipped):
    group = x.reshape(x.shape[0], -1, width)
    step = torch.exp2((exponent(group).amax(-1, keepdim=True) - bits).float().clamp_min(-120))
    q = (group / step).round()
    if clipped:
        upper = (2 << bits) - 1
        q.clamp_(-upper, upper)
    return (q * step).view_as(x)


def estimate(norm, w):
    truth = norm @ w.T
    weight = w.contiguous().view(len(w), -1, 8)
    e = exponent(weight)
    high = truncate(weight, e, 4)
    parts = e, high, weight - high
    x = norm.view(len(norm), -1, 8)

    def measure(*upper):
        low = x - sum(upper)
        last = low.bfloat16().float()
        err = (last - low).flatten(1) @ w.T
        for term in (*upper, last):
            assert torch.equal(term, term.bfloat16().float())
            err += errors(term, parts).sum(0)
        return float(err.norm() / truth.norm()) * 1e6

    result = {}
    for width in (8, 16):
        for bits in (3, 4):
            for clip in (False, True):
                result[f"k{width}b{bits}" + ("c" if clip else "")] = measure(split(x, width, bits, clip))
    hi = split(x, 8, 1, False)
    result["three"] = measure(hi, split(x - hi, 8, 3, False))
    return result


@torch.inference_mode()
def run(args):
    weights = json.loads((args.weights / "model.safetensors.index.json").read_text())["weight_map"]
    config = AutoConfig.from_pretrained(args.weights, local_files_only=True)

    def load(i, name):
        key = f"backbone.layers.{i}.{name}"
        with safe_open(args.weights / weights[key], framework="pt") as f:
            return f.get_tensor(key).float()

    for i, kind in enumerate(config.layers_block_type):
        if kind != "moe" or i in (1, 3, 6, 8):
            continue
        x = torch.load(args.capture / f"residual-{i-1}.pt", mmap=True, weights_only=True)[::113].float()
        assert x.shape == (10, 2688)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * load(i, "norm.weight")
        logits = torch.nn.functional.linear(x, load(i, "mixer.gate.weight"))
        route = logits.sigmoid() + load(i, "mixer.gate.e_score_correction_bias")
        expert = route.topk(6).indices.flatten().bincount().argmax().item()
        up = load(i, f"mixer.experts.{expert}.up_proj.weight")[::23]
        print(json.dumps(dict(layer=i, expert=expert, ppm=estimate(x, up))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("capture", type=Path)
    torch.set_num_threads(1)
    run(p.parse_args())
