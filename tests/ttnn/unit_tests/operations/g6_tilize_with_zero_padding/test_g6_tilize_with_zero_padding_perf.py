# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf-variant harness (Refinement 1): one call per (shape, knob variant), bit-exact checked.

Run under `scripts/run_safe_pytest.sh --profile --no-py-zones` and read one CSV row per test in
test order. Plain runs double as a knob-correctness check.
"""

import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding
import ttnn.operations.g6_tilize_with_zero_padding.g6_tilize_with_zero_padding_program_descriptor as pd


def _ref(x):
    *lead, h, w = x.shape
    hp, wp = -(-h // 32) * 32, -(-w // 32) * 32
    out = torch.zeros(tuple(lead) + (hp, wp), dtype=x.dtype)
    out[..., :h, :w] = x
    return out


VARIANTS = [{}]
_env = os.environ.get("G6_PERF_VARIANTS")
if _env:
    VARIANTS = eval(_env)  # list of knob dicts, e.g. '[{}, {"SUB_BLOCKS": 2}]'

SHAPES = [(1, 1, 1000, 512)]
_envs = os.environ.get("G6_PERF_SHAPES")
if _envs:
    SHAPES = eval(_envs)


@pytest.mark.parametrize("knobs", VARIANTS, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_perf_variant(device, shape, knobs, monkeypatch):
    for k, v in knobs.items():
        monkeypatch.setattr(pd, k, v)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    got = ttnn.to_torch(g6_tilize_with_zero_padding(tt_in))
    assert torch.equal(got.view(torch.int16), _ref(x).view(torch.int16))


@pytest.mark.skipif(not os.environ.get("G6_PERF_BOUND"), reason="bound reference only on request")
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=str)
def test_copy_bound(device, layout):
    """Reference DRAM->DRAM copy of the same bytes (measured achievable bound, not a gate)."""
    x = torch.randn((1, 1, 1024, 512), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    y = ttnn.clone(tt_in, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert torch.equal(ttnn.to_torch(y), x)
