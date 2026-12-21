# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Prepare Flash routed weights one expert at a time outside the device lock."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from .identity import EXPERTS, HIDDEN, INNER, FlashCheckpoint, PackedArtifact
from .schedule import KV_HEAD

SHAPES = {"gate_up": (HIDDEN, 2 * INNER), "down": (INNER, HIDDEN)}


def _view(path, shape, *, write=False):
    size = EXPERTS * shape[0] * shape[1]
    if not write and path.stat().st_size != 2 * size:
        raise ValueError(f"Invalid expert cache length for {path}")
    return torch.from_file(str(path), shared=write, size=size, dtype=torch.bfloat16).view(EXPERTS, *shape)


def expert_artifact(checkpoint: FlashCheckpoint, cache: Path, layer: int, key: str) -> PackedArtifact:
    if not 0 <= layer < KV_HEAD:
        raise ValueError("Expected a full Flash block")
    # Bump when FP4 decoding, transposition or gate/up concatenation changes.
    return PackedArtifact(
        cache / f"experts_{layer:02d}" / key, checkpoint.identity, layer, f"bf16-{key}-v1", (EXPERTS, *SHAPES[key]), 2
    )


def _projections(checkpoint, layer, i):
    prefix = f"layers.{layer}.ffn.experts.{i}."
    keys = [prefix + f"w{j}.weight" for j in (1, 2, 3)]
    tensors = checkpoint.load(*keys)
    gate, down, up = (tensors[k].T for k in keys)
    if gate.shape != (HIDDEN, INNER) or up.shape != gate.shape or down.shape != (INNER, HIDDEN):
        raise ValueError(f"Invalid expert geometry for {prefix}")
    return gate, down, up


def pack_experts(checkpoint: FlashCheckpoint, cache: Path, layer: int, *, adopt: Path | None = None):
    """One writer owns each layer. Unfinished experts are always overwritten in full."""
    artifacts = {key: expert_artifact(checkpoint, cache, layer, key) for key in SHAPES}
    target = artifacts["down"].path.parent
    if target.exists():
        for artifact in artifacts.values():
            artifact.verify()
        return
    tmp = target.with_suffix(".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    if adopt is not None:
        for key in SHAPES:
            (tmp / key).symlink_to((adopt / target.name / key).resolve(strict=True))
    elif any((tmp / key).is_symlink() for key in SHAPES):
        raise ValueError("Cannot pack into an unfinished adoption")
    arrays = {key: _view(tmp / key, shape, write=adopt is None) for key, shape in SHAPES.items()}
    for i in range(EXPERTS) if adopt is None else (0, EXPERTS // 2, EXPERTS - 1):
        gate, down, up = _projections(checkpoint, layer, i)
        for actual, expected in (
            (arrays["gate_up"][i, :, :INNER], gate),
            (arrays["gate_up"][i, :, INNER:], up),
            (arrays["down"][i], down),
        ):
            if adopt is None:
                actual.copy_(expected)
            elif not torch.equal(actual, expected.bfloat16()):
                raise ValueError(f"Expert sample mismatch at layer {layer}, expert {i}")
        if (i + 1) % 32 == 0:
            print(f"Flash block {layer}: checked expert {i+1}/{EXPERTS}", flush=True)
    del arrays
    for key in SHAPES:
        replace(artifacts[key], path=tmp / key).publish()
    tmp.rename(target)


def load_experts(checkpoint: FlashCheckpoint, cache: Path, layer: int, key: str):
    path = expert_artifact(checkpoint, cache, layer, key).verify()
    return _view(path, SHAPES[key]).unsqueeze(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("layers", type=int, nargs="+")
    args = parser.parse_args()
    checkpoint = FlashCheckpoint(args.checkpoint)
    for layer in args.layers:
        pack_experts(checkpoint, args.cache, layer)
