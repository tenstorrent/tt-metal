# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Float32 input far from zero: the pilot shift k must be the full Float32 sample.

The SFPU shift forms x - k in fp32. A constant group then shifts to exactly 0, so its output is beta (0 without
gamma / beta) and finite at any magnitude; a k carrying fewer mantissa bits than the input leaves every element a
nonzero d of ~2^-10 |x|, which the normalize amplifies by rstd = eps^-1/2 and whose Sigma d^2 overflows fp32 for
|x| past ~1e20. A large offset with unit-scale noise exercises the same shift with a nonzero variance.

Reference: GroupNorm in fp64 of the Float32 input. Every case asserts the planner picked the SFPU shift, so it cannot
drift onto the FPU-shift fallback (bf16 k, x on srcA as tf32), which does not meet these bars.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    EPS,
    group_norm_plan,
    shard_memory_config,
)

pytestmark = pytest.mark.use_module_device

F32, BF16 = ttnn.float32, ttnn.bfloat16
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# Constant-group output vs beta: the shift is exact, so only beta's own trip through the FPU (bf16 beta: exact) is left.
CONST_ATOL = 1e-5
# Offset + noise: relative RMS vs the fp64 reference (the SFPU-shift path measures ~1e-3 at mean 0).
NOISE_REL_RMS = 0.002

# (inputs, layout): inputs as in group_norm_test_utils.
# fmt: off
CASES = [
    pytest.param(((1, 1, 32, 64), 1), TILE, id="dram_tile_32x64_g1"),
    pytest.param(((1, 1, 32, 64), 2), TILE, id="dram_tile_32x64_g2"),
    pytest.param(((1, 1, 32, 64), 2), RM, id="dram_rm_32x64_g2"),
    # Several cores per image: the shifted partials of every core combine at the root.
    pytest.param(((1, 1, 512, 768), 32), TILE, id="dram_tile_512x768_g32", marks=pytest.mark.merge_gate),
    # HEIGHT_SHARDED, 4 cores; RM normalizes through the untilizing pack.
    pytest.param(((1, 1, 512, 128), 16, (4, 1), "HS"), TILE, id="hs_tile_512x128_g16_4"),
    pytest.param(((1, 1, 512, 128), 16, (4, 1), "HS"), RM, id="hs_rm_512x128_g16_4"),
    # BLOCK_SHARDED, 2x2 cores.
    pytest.param(((1, 1, 512, 128), 16, (2, 2), "BS"), TILE, id="bs_tile_512x128_g16_2x2"),
]
# fmt: on

CONSTANTS = [1e6, 3e6, 1e10, 1e30, 1e38, -1e38, 1e-37, -1e-37]


def _reference(x, G, gamma, beta):
    """GroupNorm in fp64 of an (N, 1, HW, C) channels-last tensor."""
    out = torch.nn.functional.group_norm(
        x.double().squeeze(1).permute(0, 2, 1),
        G,
        weight=None if gamma is None else gamma.double(),
        bias=None if beta is None else beta.double(),
        eps=EPS,
    )
    return out.permute(0, 2, 1).unsqueeze(1)


def _group_constants(shape, G, value):
    """Every group constant: group g holds value * (1 - 0.5 * g / G), so groups differ without overflowing |value|."""
    C = shape[-1]
    per_channel = torch.tensor([value * (1.0 - 0.5 * (c // (C // G)) / G) for c in range(C)], dtype=torch.float64)
    return per_channel.float().expand(shape).contiguous()


def _run(device, inputs, layout, x, affine):
    shape, G = inputs[0], inputs[1]
    C = shape[-1]
    if len(inputs) > 2:
        mem = shard_memory_config(inputs, layout=layout, dtype=F32, device=device)
    else:
        mem = ttnn.DRAM_MEMORY_CONFIG
    gamma = beta = tg = tb = None
    if affine:
        torch.manual_seed(1)
        gamma = torch.randn(C).to(torch.bfloat16).float()
        beta = torch.randn(C).to(torch.bfloat16).float()
        tg = ttnn.from_torch(
            gamma.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        tb = ttnn.from_torch(
            beta.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    x_tt = ttnn.from_torch(x, dtype=F32, layout=layout, device=device, memory_config=mem)
    plan = group_norm_plan(x_tt, G, weight=tg, bias=tb, epsilon=EPS, inplace=False)
    assert plan["sfpu_shift"], f"Float32 input must plan the SFPU shift: {plan}"
    out = ttnn.group_norm(x_tt, G, weight=tg, bias=tb, epsilon=EPS)
    return ttnn.to_torch(out).float().reshape(shape), gamma, beta


@pytest.mark.parametrize("affine", [True, False], ids=["affine", "plain"])
@pytest.mark.parametrize("value", CONSTANTS, ids=[f"c{v:g}" for v in CONSTANTS])
@pytest.mark.parametrize("inputs, layout", CASES)
def test_fp32_constant_group(device, inputs, layout, value, affine):
    shape, G = inputs[0], inputs[1]
    x = _group_constants(shape, G, value)
    out, _, beta = _run(device, inputs, layout, x, affine)
    assert torch.isfinite(out).all(), f"non-finite output: max |y| = {out.abs().nan_to_num(posinf=0).max().item()}"
    expected = beta.expand(shape) if affine else torch.zeros(shape)
    err = (out - expected).abs().max().item()
    assert err <= CONST_ATOL, f"constant group {value:g}: max |y - {'beta' if affine else '0'}| = {err:.3g}"


@pytest.mark.parametrize("affine", [True, False], ids=["affine", "plain"])
@pytest.mark.parametrize("inputs, layout", CASES)
def test_fp32_large_offset_noise(device, inputs, layout, affine):
    shape, G = inputs[0], inputs[1]
    torch.manual_seed(0)
    x = (1e6 + 8.0 * torch.randn(shape, dtype=torch.float64)).float()
    out, gamma, beta = _run(device, inputs, layout, x, affine)
    expected = _reference(x, G, gamma, beta)
    assert torch.isfinite(out).all(), "non-finite output"
    d = out.double() - expected
    rel_rms = (d.pow(2).mean().sqrt() / expected.std()).item()
    assert rel_rms <= NOISE_REL_RMS, f"rel-RMS {rel_rms:.4g} > {NOISE_REL_RMS}"
