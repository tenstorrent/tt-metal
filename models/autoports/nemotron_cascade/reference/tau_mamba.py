# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Start FP32 suffixes at a measured Mamba layer and vary its intermediate tensors."""

import argparse
import time
from pathlib import Path

import torch

from .controls import observe
from .goldens import Checkpoint
from .streaming import streamed_block
from .tau_intervene import compare
from .tau_layers import ssd_round


def variants(layer, x, actual):
    """All paths share the same full-prompt incoming device residual."""
    assert layer.block_type == "linear_attention"
    z, u, b, c, dt = actual["projected"].float().split((1024, 1024, 256, 256, 32), 2)
    packed = torch.cat([v.flatten(1) for v in (z, u, b, c, dt[:, :, :16])], 1)
    states = {"before": streamed_block(layer, x.clone())}
    for name in ("norm", "projection", "both"):
        states[name] = observe(layer, "linear_attention", name, x.clone())
    states["rounded_scan"] = ssd_round(layer, x.clone())
    with layer.mixer.in_proj.register_forward_hook(lambda m, a, out: packed.reshape_as(out)):
        states["projected"] = streamed_block(layer, x.clone())
        states["projected_scan"] = ssd_round(layer, x.clone())
    states["mixed"] = x + layer.mixer.out_proj(actual["mixed"].float().flatten(1))
    states["after"] = actual["residual"].clone()
    return states


@torch.inference_mode()
def run(args):
    def load(name):
        return torch.load(args.directory / name, map_location="cpu", weights_only=True, mmap=True)

    start = time.monotonic()
    model = Checkpoint(args.weights)
    name = f"tau-{args.index:04d}-native"
    ref = load(f"tau-input/{name}.pt")["logits"][0]
    tt = load(f"tau-head-mixed/{name}-cold.pt")[0]
    data = load(f"{name}-layers.pt")
    assert 0 < args.layer < len(data)
    for i in range(args.layer, len(data)):
        layer = model.block(i)
        if i == args.layer:
            states = variants(layer, data[i - 1]["residual"], data[i])
        else:
            for key in states:
                states[key] = streamed_block(layer, states[key])
        print(i, layer.block_type, f"elapsed={time.monotonic()-start:.2f}s", flush=True)
        del layer
    logits = model.logits(torch.stack([x[-1] for x in states.values()]))
    compare(args.index, states, logits, ref, tt)
    print(f"Elapsed {time.monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--index", type=int, default=10)
    parser.add_argument("--layer", type=int, default=11)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args)
