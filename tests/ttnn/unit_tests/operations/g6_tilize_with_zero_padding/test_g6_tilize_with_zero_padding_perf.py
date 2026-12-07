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


# --- Refinement 3: A/B against stock ttnn.tilize_with_zero_padding, per call form ---------------
# Run with G6_PERF_AB=1 under --profile: each case launches stock AB_LAUNCHES times, then the op
# AB_LAUNCHES times; read the CSV rows in order (stock rows carry stock's op code, ours GenericOp).


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _shard(layout, grid, shape):
    return ttnn.MemoryConfig(layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


_HS, _WS, _BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
AB_LAUNCHES = 11
AB_CASES = {
    "c1": ((1, 1, 1000, 512), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    "c2": ((1, 1, 100, 256), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    "c3": ((1, 1, 33, 64), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    "row50304": ((1, 1, 1, 50304), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    "w7104": ((1, 1, 100, 7104), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    "b3_315x384": ((3, 1, 315, 384), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    "wtail_17x32x1094": ((17, 32, 1094), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    "wtail_fp32_17x32x1094": ((17, 32, 1094), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG, {}),
    "wtail_1000x1000": ((1000, 1000), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    "uint32_98x1024": ((98, 1024), ttnn.uint32, ttnn.DRAM_MEMORY_CONFIG, {}),
    "uint16_2x3x33x40": ((2, 3, 33, 40), ttnn.uint16, ttnn.DRAM_MEMORY_CONFIG, {}),
    "fp32_10x10": ((10, 10), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG, {}),
    "fp32_30": ((30,), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG, {}),
    "bf16_to_bfp8": ((1, 1, 1000, 512), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {"output_dtype": ttnn.bfloat8_b}),
    "fp32_to_bf16": ((1, 1, 1000, 512), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG, {"output_dtype": ttnn.bfloat16}),
    "l1_40x70": ((1, 1, 40, 70), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG, {}),
    "hs_2x3x64x96": ((2, 3, 64, 96), ttnn.bfloat16, _shard(_HS, _crs(0, 0, 3, 2), (32, 96)), {}),
    "hs_1024x512": ((1, 1, 1024, 512), ttnn.bfloat16, _shard(_HS, _crs(0, 0, 7, 3), (32, 512)), {}),
    "ws_64x128": ((1, 1, 64, 128), ttnn.bfloat16, _shard(_WS, _crs(0, 0, 3, 0), (64, 32)), {}),
    "ws_256x1024": ((1, 1, 256, 1024), ttnn.bfloat16, _shard(_WS, _crs(0, 0, 7, 0), (256, 128)), {}),
    "bs_1024x512": ((1, 1, 1024, 512), ttnn.bfloat16, _shard(_BS, _crs(0, 0, 7, 7), (128, 64)), {}),
    "dram_to_bs": (
        (1, 1, 1024, 512),
        ttnn.bfloat16,
        ttnn.DRAM_MEMORY_CONFIG,
        {"memory_config": _shard(_BS, _crs(0, 0, 7, 7), (128, 64))},
    ),
    "subgrid": ((3, 1, 315, 384), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {"sub_core_grids": _crs(1, 1, 2, 3)}),
}


@pytest.mark.skipif(not os.environ.get("G6_PERF_AB"), reason="A/B vs stock only on request")
@pytest.mark.parametrize("case", list(AB_CASES), ids=str)
def test_ab_vs_stock(device, case):
    shape, dtype, mc, kwargs = AB_CASES[case]
    torch.manual_seed(0)
    x = torch.randint(0, 1000, shape, dtype=torch.int32) if dtype in (ttnn.uint32, ttnn.uint16) else torch.randn(shape)
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    kwargs = dict(kwargs, use_multicore=True)
    for _ in range(AB_LAUNCHES):
        ref = ttnn.tilize_with_zero_padding(tt_in, **kwargs)
    for _ in range(AB_LAUNCHES):
        got = g6_tilize_with_zero_padding(tt_in, **kwargs)
    if os.environ.get("G6_PERF_ABLATION"):  # a stubbed kernel (ablation profiling) is wrong on purpose
        return
    assert torch.equal(ref.cpu().to_torch_with_padded_shape(), got.cpu().to_torch_with_padded_shape())
