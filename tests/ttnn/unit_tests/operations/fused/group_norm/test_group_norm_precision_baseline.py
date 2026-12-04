# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Precision baseline for ttnn.group_norm (bf16, DRAM interleaved, weight + bias bf16 RM).

Per shape it records PCC (comp_pcc), max abs error (comp_allclose), mean abs error, relative RMS error
(RMS error / std(reference)) and the got/true ratio spread (median and p5..p95 of actual/expected over finite,
non-tiny reference elements). A tight ratio cluster around a constant != 1.0 is the signature of a uniform
scale/structural bug; a broad spread centred on 1.0 is ordinary rounding noise.

Gates: PCC and relative RMS together against TOLERANCES[bf16] (the large shapes against LARGE_SHAPE_TOLERANCE).

The offset-heavy rows (per-group mean 5 / 10, std 1) check the shifted-moment statistics through the DRAM path.
"""

import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import comp_allclose, comp_pcc

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    LARGE_SHAPE_TOLERANCE,
    TOLERANCES,
    create_ttnn_input_tensor,
    torch_group_norm,
)

pytestmark = pytest.mark.use_module_device

BF16_TOL = TOLERANCES[ttnn.bfloat16]

# (shape, num_groups, layout, eps, offset, tolerance)
CASES = [
    pytest.param((1, 1, 32, 32), 1, ttnn.TILE_LAYOUT, 1e-5, 0.0, BF16_TOL, id="small_1tile"),
    pytest.param((2, 1, 512, 256), 8, ttnn.TILE_LAYOUT, 1e-5, 0.0, BF16_TOL, id="batched_cg32"),
    pytest.param((1, 1, 1024, 640), 32, ttnn.ROW_MAJOR_LAYOUT, 1e-5, 0.0, BF16_TOL, id="medium_cg20_rm"),
    pytest.param((1, 1, 16384, 1152), 32, ttnn.TILE_LAYOUT, 1e-5, 0.0, LARGE_SHAPE_TOLERANCE, id="large_refiner_cg36"),
    pytest.param((1, 1, 65536, 128), 32, ttnn.TILE_LAYOUT, 1e-6, 0.0, LARGE_SHAPE_TOLERANCE, id="large_vae_cg4"),
    pytest.param((1, 1, 1024, 1280), 32, ttnn.TILE_LAYOUT, 1e-5, 5.0, BF16_TOL, id="offset_mean5"),
    # mean / std = 10: one-pass E[x^2] - mean^2 would cancel here and amplify the TF32 truncation of x^2 / the channel
    # sums in SrcA; the per-group pilot shift (sum (x-k)^2 - (sum (x-k))^2 / n) keeps the cancellation scaled with var.
    pytest.param((1, 1, 1024, 1280), 32, ttnn.TILE_LAYOUT, 1e-5, 10.0, BF16_TOL, id="offset_mean10"),
]


def _metrics(actual, expected):
    a = actual.to(torch.float32).flatten()
    e = expected.to(torch.float32).flatten()
    _, pcc = comp_pcc(e, a)
    _, allclose_msg = comp_allclose(e, a)
    max_abs = float(allclose_msg.split("Max ATOL Delta: ")[1].split(",")[0])
    diff = a - e
    mean_abs = diff.abs().mean().item()
    rel_rms = (diff.pow(2).mean().sqrt() / e.std()).item()
    # Ratio over elements whose reference is not near zero (|e| > 0.1 std), so bf16 output rounding of
    # near-zero values does not dominate the spread. torch.quantile caps its input size: sample a prefix.
    keep = torch.isfinite(e) & (e.abs() > 0.1 * e.std())
    r = (a[keep] / e[keep])[: 1 << 22].to(torch.float64)
    q = torch.quantile(r, torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))
    return dict(
        pcc=float(pcc),
        max_abs=max_abs,
        mean_abs=mean_abs,
        rel_rms=rel_rms,
        r_p5=q[0].item(),
        r_med=q[1].item(),
        r_p95=q[2].item(),
    )


@pytest.mark.parametrize("shape, num_groups, layout, eps, offset, tolerance", CASES)
def test_precision_baseline(device, shape, num_groups, layout, eps, offset, tolerance):
    torch.manual_seed(0)
    C = shape[-1]
    x = (torch.randn(shape, dtype=torch.float32) + offset).to(torch.bfloat16)
    gamma = torch.randn((1, 1, 1, C), dtype=torch.float32).to(torch.bfloat16)
    beta = torch.randn((1, 1, 1, C), dtype=torch.float32).to(torch.bfloat16)
    expected = torch_group_norm(x, num_groups, gamma=gamma, beta=beta, eps=eps)

    tt_x = create_ttnn_input_tensor(x, device, dtype=ttnn.bfloat16, layout=layout)
    tt_g = create_ttnn_input_tensor(gamma, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    tt_b = create_ttnn_input_tensor(beta, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    out = ttnn.group_norm(tt_x, num_groups, weight=tt_g, bias=tt_b, epsilon=eps)
    actual = ttnn.to_torch(out)

    m = _metrics(actual, expected)
    print(
        f"\nPRECISION shape={shape} G={num_groups} layout={layout} offset={offset} "
        f"pcc={m['pcc']:.6f} max_abs={m['max_abs']:.4f} mean_abs={m['mean_abs']:.5f} "
        f"rel_rms={m['rel_rms']:.5f} ratio[p5,med,p95]=[{m['r_p5']:.4f},{m['r_med']:.4f},{m['r_p95']:.4f}]"
    )
    pcc_min, rms_max = tolerance
    assert m["pcc"] >= pcc_min, f"PCC {m['pcc']:.6f} < {pcc_min}"
    assert m["rel_rms"] <= rms_max, f"relative RMS {m['rel_rms']:.5f} > {rms_max}"
