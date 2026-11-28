# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for g6_embedding (a pure gather + bit-exact tilize).

The op computes nothing, so the expected result is bit equality with F.embedding. Recorded per
shape: PCC (comp_pcc), max/mean abs error (comp_allclose), relative RMS (RMS error / std of the
reference, as eval/metrics.check_output), max ULP distance on the bf16 bit patterns, the count of
bit-mismatched elements, and the got/true ratio spread (scale-bug detector).
"""

import pytest
import torch
import torch.nn.functional as F

import ttnn
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.g6_embedding import g6_embedding

CASES = [
    pytest.param((1, 1), (248320, 1280), id="1x1_qwen1280"),
    pytest.param((1, 77), (262144, 64), id="1x77_qwen64"),
    pytest.param((1, 512), (131072, 2560), id="1x512_flux2560"),
    pytest.param((16, 1024), (248320, 1280), id="16x1024_qwen1280"),
]


def _ulp_distance(a, b):
    """Max distance between bf16 values in units in the last place (monotone int mapping)."""

    def ordered(x):
        i = x.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -32768 - i, i)

    return int((ordered(a) - ordered(b)).abs().max().item())


@pytest.mark.parametrize("index_shape, weight_shape", CASES)
def test_precision_baseline(device, index_shape, weight_shape):
    gen = torch.Generator().manual_seed(7)
    weight = torch.randn(weight_shape, generator=gen, dtype=torch.bfloat16)
    index = torch.randint(0, weight_shape[0], index_shape, generator=gen, dtype=torch.int32)
    tt_w = ttnn.from_torch(weight, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_i = ttnn.from_torch(index, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    try:
        got = ttnn.to_torch(g6_embedding(tt_i, tt_w, layout=ttnn.TILE_LAYOUT))
    finally:
        ttnn.deallocate(tt_w)
    want = F.embedding(index.to(torch.int64), weight)

    _, pcc = comp_pcc(want, got, 0.9999)
    _, allclose_msg = comp_allclose(want, got)
    diff = (got.float() - want.float()).abs()
    std = want.float().std().item()
    rel_rms = (diff.pow(2).mean().sqrt().item() / std) if std > 0 else 0.0
    mismatches = int((got.view(torch.int16) != want.view(torch.int16)).sum().item())
    ulp = _ulp_distance(got, want)
    nz = want.float() != 0
    ratio = got.float()[nz] / want.float()[nz]
    print(
        f"\nBASELINE {index_shape} x {weight_shape}: pcc={pcc} max_abs={diff.max().item():.3e} "
        f"mean_abs={diff.mean().item():.3e} rel_rms={rel_rms:.3e} max_ulp={ulp} bit_mismatches={mismatches} "
        f"ratio_median={ratio.median().item():.6f} ratio_p5..p95={torch.quantile(ratio[:100000], 0.05).item():.6f}"
        f"..{torch.quantile(ratio[:100000], 0.95).item():.6f} ({allclose_msg})"
    )
    assert mismatches == 0 and ulp == 0
    assert float(pcc) >= 0.9999 or got.numel() <= 1
