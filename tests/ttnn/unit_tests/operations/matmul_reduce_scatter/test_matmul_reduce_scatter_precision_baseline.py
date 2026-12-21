# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its one supported shape (kimi_k3_kda_o_proj_ring: A (1,1,640,3072)
bf16, W (3072,7168) bf8b, HiFi3 + fp32_dest_acc_en, 1x4 ring). Only this shape is in SUPPORTED, so the three rows are
three input distributions on it. Per row and per chip: PCC, max abs, mean abs, relative RMS against the fp32 torch
reference of the device-quantized inputs, and the got / true ratio (median and spread) to tell a scale bug from
rounding. Thresholds: helpers.TOLERANCES[bfloat8_b]."""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from models.common.metrics import comp_allclose, compute_pcc
from tests.ttnn.unit_tests.operations.matmul_reduce_scatter.test_matmul_reduce_scatter import (
    A_SHAPE, G, K, W_SHAPE, _call, _outputs, _reference, _run,
)

MESH = pytest.mark.parametrize(
    "mesh_shape,fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)], ids=["1x4-torus_xy"]
)


def _inputs(kind):
    torch.manual_seed(42)
    if kind == "randn":
        a = torch.randn((1, G, *A_SHAPE))
        w = torch.randn((1, G, *W_SHAPE)) * K**-0.5
    elif kind == "randn_chip_scaled":  # chips' partials at 1x, 2x, 0.5x, 4x: the sum is dominated by some chips
        scale = torch.tensor([1.0, 2.0, 0.5, 4.0]).view(1, G, 1, 1, 1, 1)
        a = torch.randn((1, G, *A_SHAPE)) * scale
        w = torch.randn((1, G, *W_SHAPE)) * K**-0.5
    else:  # uniform [-1, 1), with a positive bias (partials do not cancel)
        a = torch.rand((1, G, *A_SHAPE)) * 2 - 1 + 0.1
        w = (torch.rand((1, G, *W_SHAPE)) * 2 - 1) * K**-0.5 + 0.004
    return a.to(torch.bfloat16), quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)


@MESH
@pytest.mark.parametrize("kind", ["randn", "randn_chip_scaled", "uniform_biased"])
def test_precision_baseline(kind, mesh_device, mesh_shape, fabric_config):
    a, w = _inputs(kind)
    expected = _reference(a, w)
    outs = _outputs(_run(*_call(mesh_device, a, w)))
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    for p, actual in enumerate(outs):
        e = expected[0, p].float()
        pcc = compute_pcc(actual, e)
        _, allclose_msg = comp_allclose(actual, e)
        diff = (actual - e).abs()
        rms = ((actual - e) ** 2).mean().sqrt().item() / (e**2).mean().sqrt().item()
        mask = e.abs() > e.abs().mean()
        ratio = actual[mask] / e[mask]
        print(
            f"PRECISION {kind} chip {p}: pcc {float(pcc):.6f} max_abs {diff.max().item():.4f} "
            f"mean_abs {diff.mean().item():.5f} rel_rms {rms:.5f} ratio median {ratio.median().item():.5f} "
            f"spread(p5-p95) {torch.quantile(ratio[:100000], 0.05).item():.4f}..{torch.quantile(ratio[:100000], 0.95).item():.4f} | {allclose_msg}"
        )
        assert float(pcc) >= pcc_t and rms <= rms_t, f"{kind} chip {p}: pcc {float(pcc)}, rel rms {rms}"
