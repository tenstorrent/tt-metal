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


def _check_against_floor(device, kind, HW, x, factor):
    """Runs bf16 group_norm with random gamma / beta on `x` and checks rel RMS <= factor x the bf16 rounding floor and
    the max abs error."""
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


@pytest.mark.parametrize("sigma", [25.0, 100.0])
@pytest.mark.parametrize("where", ["row0", "pilot_mid", "other"])
@pytest.mark.parametrize("HW", [256, 4096])
@pytest.mark.parametrize("kind", ["dram", "height", "block"])
def test_pilot_outlier_bf16(device, kind, HW, where, sigma):
    row = {"row0": 0, "pilot_mid": 32 * (HW // 64), "other": HW // 2 + 3}[where]
    pilot_row = 0 if kind != "dram" else 32 * (HW // 64)
    factor = PILOT_HIT_FACTOR if row == pilot_row else FLOOR_FACTOR
    _check_against_floor(device, kind, HW, _input(HW, row, sigma), factor)


@pytest.mark.parametrize("kind", ["dram", "height", "block"])
def test_pilot_median_with_tied_samples_bf16(device, kind):
    """The pilot is the median of the group's first, middle and last channel at the pilot row. With the first two
    equal and the last an outlier below them, the median is the tied value, so the result stays at the floor."""
    HW = 4096
    pilot_row = 0 if kind != "dram" else 32 * (HW // 64)
    torch.manual_seed(0)
    x = torch.randn(1, 1, HW, C)
    cg = C // G
    for g in range(G):
        x[0, 0, pilot_row, g * cg] = 0.25
        x[0, 0, pilot_row, g * cg + cg // 2] = 0.25
        x[0, 0, pilot_row, g * cg + cg - 1] = -100.0
    _check_against_floor(device, kind, HW, x.to(torch.bfloat16).float(), FLOOR_FACTOR)


# A non-zero-mean group: Q accumulates x * (x - k), so an error in x - k is weighted by x, which a zero-mean group
# averages away and a mean-1 group does not. With the pilot 36 std out, Q2 / n ~ var + mean'^2 cancels by ~1300, so the
# variance is checked directly (the device's per-group rstd, from a least-squares fit of its output on the
# reference's) against the fp64 reference; PCC stays ~0.9999 even when the variance is 30% off. The elements other
# than the outlier must also stay close in absolute terms. Both bounds are about 2x the worst cell on Blackhole
# (variance 0.49%, max abs 0.024).
NZ_VAR_ERR = 0.01
NZ_MAX_ABS = 0.05


def _nonzero_mean_input(HW, row, mean, std, z):
    torch.manual_seed(0)
    x = mean + std * torch.randn(1, 1, HW, C)
    cg = C // G
    for g in range(G):
        x[0, 0, row, g * cg] = mean + z * std
    return x.to(torch.bfloat16).float()


@pytest.mark.parametrize("mean, std, z", [(1.0, 0.2, 36.0), (1.0, 0.2, -36.0), (3.0, 0.1, -36.0)])
@pytest.mark.parametrize("kind", ["dram", "height", "block"])
def test_pilot_outlier_nonzero_mean_bf16(device, kind, mean, std, z):
    HW = 256
    row = 0 if kind != "dram" else 32 * (HW // 64)
    x = _nonzero_mean_input(HW, row, mean, std, z)
    mem = _memory_config(kind, HW)
    x_tt = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if kind != "dram":
        x_tt = ttnn.to_memory_config(x_tt, mem)
    out = ttnn.group_norm(x_tt, G, epsilon=EPS, memory_config=mem)
    out = ttnn.to_torch(ttnn.to_memory_config(out, ttnn.DRAM_MEMORY_CONFIG)).double()
    ref = _reference(x, torch.ones(C), torch.zeros(C))
    cg = C // G
    yo = out.reshape(HW, G, cg).permute(1, 0, 2).reshape(G, -1)
    yr = ref.reshape(HW, G, cg).permute(1, 0, 2).reshape(G, -1)
    # y_dev ~ (rstd_dev / rstd_ref) * y_ref + c per group -> var_dev / var_ref = (rstd_ref / rstd_dev)^2
    yr_c = yr - yr.mean(dim=1, keepdim=True)
    ratio = (yr_c * (yo - yo.mean(dim=1, keepdim=True))).sum(dim=1) / yr_c.pow(2).sum(dim=1)
    var_err = (1.0 / ratio.pow(2) - 1.0).abs().max().item()
    outlier = torch.zeros(HW, C, dtype=torch.bool)
    outlier[row, ::cg] = True
    max_abs = (out.reshape(HW, C) - ref.reshape(HW, C)).abs()[~outlier].max().item()
    print(f"\nmax |var err| {100 * var_err:.3f}%, max abs (non-outlier) {max_abs:.4f}")
    assert var_err <= NZ_VAR_ERR, f"variance error {100 * var_err:.3f}% > {100 * NZ_VAR_ERR}%"
    assert max_abs <= NZ_MAX_ABS, f"max abs error {max_abs:.4f} > {NZ_MAX_ABS}"
