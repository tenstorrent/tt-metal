# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Numerically stable variance at large mean on the C % 32 != 0 path.

Input N(mean, 1); the reference is GroupNorm in fp64 of the quantized input itself, so input quantization is not part
of the op's error. The bar is stability itself: the relative RMS error at mean m stays within 1.5x the op's own error at
mean 0 on the same shape and seed.
"""

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import EPS

pytestmark = pytest.mark.use_module_device

BF16 = ttnn.bfloat16
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _rel_rms(actual, expected):
    d = actual.double() - expected.double()
    return (d.pow(2).mean().sqrt() / expected.double().std()).item()


def _reference(x, G, gamma, beta):
    out = torch.nn.functional.group_norm(
        x.double().squeeze(1).permute(0, 2, 1), G, weight=gamma.double(), bias=beta.double(), eps=EPS
    )
    return out.permute(0, 2, 1).unsqueeze(1)


def _run(device, x, G, gamma, beta):
    C = x.shape[-1]
    tg = ttnn.from_torch(gamma.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    tb = ttnn.from_torch(beta.reshape(1, 1, 1, C), dtype=BF16, layout=RM, device=device, memory_config=DRAM)
    x_tt = ttnn.from_torch(x, dtype=BF16, layout=TILE, device=device, memory_config=DRAM)
    out = ttnn.group_norm(x_tt, G, weight=tg, bias=tb, epsilon=EPS)
    return ttnn.to_torch(out).float()


# C % 32 != 0 exercises the COL_MASK lane select after the shift correction.
@pytest.mark.parametrize("mean", [10.0, 100.0, 1000.0], ids=lambda m: f"mean{m:g}")
def test_large_mean_c_non_aligned_flat(device, mean):
    shape, G = (1, 1, 512, 200), 8  # C % 32 = 8, 25 channels per group
    C = shape[-1]
    torch.manual_seed(1)
    gamma = torch.randn(C).to(torch.bfloat16)
    beta = torch.randn(C).to(torch.bfloat16)
    errs = {}
    for m in (0.0, mean):
        torch.manual_seed(0)
        x = (torch.randn(shape) + m).to(torch.bfloat16)
        out = _run(device, x, G, gamma, beta)
        errs[m] = _rel_rms(out, _reference(x, G, gamma, beta))
    print(f"\nc_non_aligned 512x200 G8: rel RMS mean 0 {errs[0.0]:.5f}, mean {mean:g} {errs[mean]:.5f}")
    assert errs[mean] <= 1.5 * errs[0.0], f"mean {mean:g}: {errs[mean]:.5f} > 1.5 x mean-0 {errs[0.0]:.5f}"
