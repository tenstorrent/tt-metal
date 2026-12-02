# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
# Deterministic debug cases for gen_avg_pool2d (R1 bring-up). DO NOT DELETE.
import pytest
import torch
import torch.nn.functional as F
import ttnn

from ttnn.operations.gen_avg_pool2d import gen_avg_pool2d


def _ref(x, k, s, p, ceil_mode=False, cip=True, div=None):
    return F.avg_pool2d(
        x.permute(0, 3, 1, 2), k, s, p, ceil_mode=ceil_mode, count_include_pad=cip, divisor_override=div
    ).permute(0, 2, 3, 1)


@pytest.mark.parametrize(
    "shape,k,s,p",
    [
        ((1, 2, 4, 32), (1, 2), (1, 2), (0, 0)),  # one row per output, kW=2 disjoint -> R1, no H fold
        ((1, 4, 4, 32), (2, 2), (2, 2), (0, 0)),  # disjoint 2x2: open + finalize
        ((1, 6, 4, 32), (3, 1), (1, 1), (0, 0)),  # H overlap: rotate path
        ((1, 8, 8, 32), (3, 3), (2, 2), (1, 1)),  # padded overlap
        ((1, 2, 6, 32), (1, 3), (1, 1), (0, 0)),  # odd kW=3 W-sum alone (copy + pair)
        ((1, 2, 8, 32), (1, 2), (1, 2), (0, 1)),  # W padding zero-fill, phases, kW even
    ],
    ids=["w_only", "disjoint2x2", "h_overlap", "pad_overlap", "w_odd3", "w_pad"],
)
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm", "tile"])
def test_debug_monotonic(device, shape, k, s, p, layout):
    N, H, W, C = shape
    x = (torch.arange(N * H * W).reshape(N, H, W, 1).float() + 1.0).expand(N, H, W, C).contiguous()
    x = x.to(torch.bfloat16).float()
    exp = _ref(x, k, s, p)
    tin = ttnn.from_torch(
        x.reshape(1, 1, N * H * W, C),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = gen_avg_pool2d(tin, N, H, W, C, list(k), list(s), list(p))
    got = ttnn.to_torch(out).float().reshape(exp.shape)
    print("got[...,0]", got[..., 0])
    print("exp[...,0]", exp[..., 0])
    assert torch.allclose(got, exp, rtol=0.02, atol=0.05), f"max diff {(got - exp).abs().max()}"


@pytest.mark.parametrize(
    "shape,k,s,p",
    [
        ((1, 7, 7, 32), (3, 3), (2, 2), (1, 1)),  # ceil overhang -> SEPARABLE scale, small
        ((1, 64, 64, 64), (3, 3), (2, 2), (1, 1)),  # acceptance multi_tile_3x3s2_ceil
        ((1, 8, 64, 32), (3, 3), (2, 2), (1, 1)),  # two tile-rows per image row
    ],
    ids=["ceil_small", "ceil_64", "ceil_wide"],
)
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["rm", "tile"])
def test_debug_ceil(device, shape, k, s, p, layout):
    N, H, W, C = shape
    torch.manual_seed(0)
    x = torch.randn(shape).to(torch.bfloat16).float()
    exp = _ref(x, k, s, p, ceil_mode=True)
    tin = ttnn.from_torch(
        x.reshape(1, 1, N * H * W, C),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out = gen_avg_pool2d(tin, N, H, W, C, list(k), list(s), list(p), True)
    got = ttnn.to_torch(out).float().reshape(exp.shape)
    assert torch.allclose(got, exp, rtol=0.02, atol=0.02), f"max diff {(got - exp).abs().max()}"
