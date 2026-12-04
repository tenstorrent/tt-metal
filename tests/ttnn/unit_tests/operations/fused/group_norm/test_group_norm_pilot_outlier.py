# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A shift pilot far from its group's mean, on bf16 input.

The moments are shifted by one sample per group, k = x[pilot row, the group's first channel], and var = Q2/n - mean'^2
cancels by (var + mean'^2) / var, mean' = mean - k. Conv outputs put image row 0 (a border pixel) tens of std away
from the group mean. Here every group is N(0, 1) with one outlier of `sigma` std at the group's first channel, either
at image row 0 (the sharded pilot row) or at the interleaved pilot row (row 0 of the middle tile row), or at an
ordinary row as a control. The reference is GroupNorm in fp64 of the bf16-quantized input; the bar is a multiple of
the bf16 output's own rounding floor (the fp64 reference rounded to bf16), and every element must stay within a small
absolute error (a group whose variance cancels to the wrong value is off by whole units).

When the outlier is the pilot itself, pass 1's x + (-k) and x * (x - k) still round by ~2^-11 * |x - k| on the FPU,
so the bar there is looser (PILOT_HIT_FACTOR, ~3x the floor measured at 100 std); everywhere else the result sits at
the floor.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import EPS

pytestmark = pytest.mark.use_module_device

BF16 = ttnn.bfloat16
TILE = ttnn.TILE_LAYOUT
C, G = 256, 32
FLOOR_FACTOR = 2.0
PILOT_HIT_FACTOR = 4.0
MAX_ABS = 2.0


def _input(HW, row, sigma):
    torch.manual_seed(0)
    x = torch.randn(1, 1, HW, C)
    cg = C // G
    for g in range(G):
        x[0, 0, row, g * cg] = sigma * (1 if g % 2 else -1)
    return x.to(torch.bfloat16).float()


def _reference(x, gamma, beta):
    HW = x.shape[2]
    out = torch.nn.functional.group_norm(
        x.double().reshape(1, HW, C).permute(0, 2, 1), G, weight=gamma.double(), bias=beta.double(), eps=EPS
    )
    return out.permute(0, 2, 1).reshape(x.shape)


def _rel_rms(actual, expected):
    d = actual.double() - expected.double()
    return (d.pow(2).mean().sqrt() / expected.double().pow(2).mean().sqrt()).item()


def _memory_config(kind, HW):
    if kind == "dram":
        return ttnn.DRAM_MEMORY_CONFIG
    if kind == "height":
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 7))})
        spec = ttnn.ShardSpec(grid, (HW // 8, C), ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 1))})
    spec = ttnn.ShardSpec(grid, (HW // 2, C // 4), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)


@pytest.mark.parametrize("sigma", [25.0, 100.0])
@pytest.mark.parametrize("where", ["row0", "pilot_mid", "other"])
@pytest.mark.parametrize("HW", [256, 4096])
@pytest.mark.parametrize("kind", ["dram", "height", "block"])
def test_pilot_outlier_bf16(device, kind, HW, where, sigma):
    row = {"row0": 0, "pilot_mid": 32 * (HW // 64), "other": HW // 2 + 3}[where]
    pilot_row = 0 if kind != "dram" else 32 * (HW // 64)
    factor = PILOT_HIT_FACTOR if row == pilot_row else FLOOR_FACTOR
    x = _input(HW, row, sigma)
    torch.manual_seed(1)
    gamma = torch.rand(C) + 0.5
    beta = torch.rand(C) - 0.5
    gamma_q, beta_q = gamma.to(torch.bfloat16).float(), beta.to(torch.bfloat16).float()
    mem = _memory_config(kind, HW)
    x_tt = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if kind != "dram":
        x_tt = ttnn.to_memory_config(x_tt, mem)
    aff = dict(dtype=BF16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w_tt = ttnn.from_torch(gamma_q.reshape(1, 1, 1, C), **aff)
    b_tt = ttnn.from_torch(beta_q.reshape(1, 1, 1, C), **aff)
    out = ttnn.group_norm(x_tt, G, weight=w_tt, bias=b_tt, epsilon=EPS, memory_config=mem)
    out = ttnn.to_torch(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)).float()
    ref = _reference(x, gamma_q, beta_q)
    floor = _rel_rms(ref.to(torch.bfloat16).float(), ref)
    err = _rel_rms(out, ref)
    max_abs = (out.double() - ref).abs().max().item()
    print(f"\nrel RMS {err:.5f} (floor {floor:.5f}), max abs {max_abs:.4f}")
    assert err <= factor * floor, f"rel RMS {err:.5f} > {factor} x bf16 floor {floor:.5f}"
    assert max_abs <= MAX_ABS, f"max abs error {max_abs:.4f} > {MAX_ABS}"
