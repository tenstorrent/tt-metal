# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Prepare Flash routed weights one expert at a time outside the device lock."""

import argparse
from pathlib import Path

import torch

from .checkpoint import PrefillCheckpoint

EXPERTS = 384
HIDDEN = 5120
INNER = 2304
SHAPES = {"gate_up": (HIDDEN, 2 * INNER), "down": (INNER, HIDDEN)}


def _view(path, shape, *, write=False):
    size = EXPERTS * shape[0] * shape[1]
    if not write and path.stat().st_size != 2 * size:
        raise ValueError(f"Invalid expert cache length for {path}")
    return torch.from_file(str(path), shared=write, size=size, dtype=torch.bfloat16).view(EXPERTS, *shape)


def pack_experts(checkpoint: PrefillCheckpoint, cache: Path, layer: int):
    """Use a separate cache directory per checkpoint. One writer owns each layer."""
    if not 0 <= layer < 20:
        raise ValueError("Expected a full Flash block")
    target = cache / f"experts_{layer:02d}"
    if target.exists():
        for key in SHAPES:
            load_experts(cache, layer, key)
        return
    tmp = target.with_suffix(".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    arrays = {key: _view(tmp / key, shape, write=True) for key, shape in SHAPES.items()}
    for i in range(EXPERTS):
        prefix = f"layers.{layer}.ffn.experts.{i}."
        keys = [prefix + f"w{j}.weight" for j in (1, 2, 3)]
        tensors = checkpoint.load(*keys)
        gate, down, up = (tensors[k].T for k in keys)
        arrays["gate_up"][i, :, :INNER].copy_(gate)
        arrays["gate_up"][i, :, INNER:].copy_(up)
        arrays["down"][i].copy_(down)
        if (i + 1) % 32 == 0:
            print(f"Flash block {layer}: packed {i+1}/{EXPERTS} experts", flush=True)
    del arrays
    tmp.rename(target)


def load_experts(cache: Path, layer: int, key: str):
    return _view(cache / f"experts_{layer:02d}" / key, SHAPES[key]).unsqueeze(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("layers", type=int, nargs="+")
    args = parser.parse_args()
    checkpoint = PrefillCheckpoint(args.checkpoint)
    for layer in args.layers:
        pack_experts(checkpoint, args.cache, layer)
