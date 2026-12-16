# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.v4.dsv41_rope import rotated_tail
from models.demos.deepseek_v3_d_p.tt.v4.rope import TtV41RoPE


def _check(device, rope: TtV41RoPE, x: torch.Tensor, expected: torch.Tensor, *, inverse: bool) -> None:
    op = rope.inverse if inverse else rope.forward
    data = ttnn.from_torch(x, device=device, layout=ttnn.TILE_LAYOUT)
    actual = ttnn.to_torch(op(data))
    assert torch.equal(actual, ttnn.to_torch(op(data)))
    assert torch.equal(actual[..., :-64], x[..., :-64])
    # Bound each pair relative to its own magnitude, even if one coordinate nearly cancels.
    error = (actual[..., -64:].float() - expected).unflatten(-1, (32, 2)).norm(dim=-1)
    magnitude = expected.unflatten(-1, (32, 2)).norm(dim=-1)
    peak = (error / magnitude.clamp_min(1e-30)).max().item()
    print(f"{inverse=} {peak=}")
    # Blackhole d14185cbfeb, run device-1797450861, maxima across both rotation directions.
    # Synthetic plain / YaRN (6144 pairs each) peaked at 0.01264 / 0.01163. Frozen chunk 10
    # layers 0 / 2 (327680 pairs each) peaked at 0.01498 / 0.01480 including BF16 reconstruction.
    assert peak < 0.02


@pytest.mark.parametrize("compressed,width", [(False, 512), (True, 128)])
def test_rope(device, compressed: bool, width: int) -> None:
    # Include resets, a compression stride, and the last supported position.
    positions = torch.tensor([0, 1, 96, 65535, 65536, 1048575, 0, 2] + list(range(51200, 51248, 2)))
    scaling = dict(rope_type="yarn", factor=16, beta_fast=32, beta_slow=1, original_max_position_embeddings=65536)
    rope = TtV41RoPE(device, positions, theta=160000 if compressed else 10000, scaling=scaling if compressed else None)
    x = torch.randn(1, 3, len(positions), width, generator=torch.Generator().manual_seed(41)).bfloat16()
    for inverse in (False, True):
        _check(device, rope, x, rotated_tail(x, positions, compressed, inverse), inverse=inverse)


@pytest.mark.parametrize("layer", [0, 2])
def test_rope_frozen_kv(device, layer: int) -> None:
    """Use post-rotation KV taps as inverse inputs and recover forward inputs independently."""
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    manifest = json.loads((chunk.parent / "manifest.json").read_text())
    config = json.loads((Path(os.environ["DSV41_HF"]) / "config.json").read_text())["text_config"]
    with safe_open(chunk / f"layer_{layer:02}.safetensors", framework="pt") as tensors:
        kv = tensors.get_tensor("kv").bfloat16()[None, None]
    start = int(chunk.name.removeprefix("chunk_")) * manifest["chunk"]
    positions = start + torch.arange(kv.shape[-2])
    compressed = bool(config["compress_ratios"][layer])
    rope = TtV41RoPE(
        device,
        positions,
        theta=config["compress_rope_theta" if compressed else "rope_theta"],
        scaling=config["rope_scaling"] if compressed else None,
    )
    tail = rotated_tail(kv, positions, compressed, inverse=True)
    _check(device, rope, kv, tail, inverse=True)
    unrotated = torch.cat((kv[..., :-64], tail.bfloat16()), dim=-1)
    _check(device, rope, unrotated, kv[..., -64:].float(), inverse=False)
