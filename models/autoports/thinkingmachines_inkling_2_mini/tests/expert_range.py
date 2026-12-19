# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Bound lossless scaling of expert and router inputs using the loaded checkpoint."""

import math
import os
from time import monotonic

import torch
from safetensors.torch import load_file

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.moe.scaled import scaled_artifact


def range_bits(t):
    flat = t.view(-1)
    lower = torch.inf
    upper = 0
    count = 0
    for v in flat.split(8 << 20):
        mag = v.abs()
        positive = mag != 0
        upper = max(upper, float(mag.max()))
        lower = min(lower, float(mag.masked_fill_(~positive, torch.inf).min()))
        count += int(positive.sum(dtype=torch.int32))
    assert 0 < lower <= upper < torch.inf and count > 0
    lo = math.ceil(-14 - math.log2(lower))
    hi = math.floor(math.log2(65504 / upper))
    return lower, upper, lo, hi, count


def run():
    start = monotonic()
    ckpt = Checkpoint(CHECKPOINT)
    stats = {key: [] for key in ("w13", "w2", "router")}
    input_bounds = []
    for layer in range(24):
        path = scaled_artifact(ckpt, layer)
        assert path is not None
        params = load_file(path)
        router = ckpt.tensor(f"layers.{layer}.mlp.gate.weight")
        assert torch.equal(router, router.bfloat16().float())
        params["router"] = router.bfloat16()
        gain = ckpt.tensor(f"layers.{layer}.mlp_norm.weight")
        bound = float(gain.abs().max()) * math.sqrt(2304)
        input_bounds.append(bound)
        for key in stats:
            stats[key].append(range_bits(params[key]))
        print(
            "layer",
            layer,
            "bound",
            round(bound, 4),
            {k: v[-1] for k, v in stats.items()},
            "elapsed",
            round(monotonic() - start, 2),
            flush=True,
        )
    for k, v in stats.items():
        lo = max(t[2] for t in v)
        hi = min(t[3] for t in v)
        print("range", k, min(t[0] for t in v), max(t[1] for t in v), lo, hi, sum(t[4] for t in v))
    print("input", max(input_bounds), "safe exponent", math.floor(math.log2(65504 / max(input_bounds))), flush=True)


if __name__ == "__main__":
    assert os.getenv("INKLING_LOCAL")
    torch.set_num_threads(4)
    run()
