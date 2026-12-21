# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its one supported call (kimi_k31_o_proj: 640x3072x7168 per chip,
bfloat8_b A and W, Ring G=4 along cluster_axis 1, 2 links, scatter_dim -1, HiFi2, fp32 DEST, bf16 DRAM output).

Only one shape is supported, so the three rows are three input distributions on that shape. Per row and per chip:
PCC, max abs, mean abs, relative RMS (comp_pcc / comp_allclose), and the got/true ratio's median and spread. Run with
-s to print the table (verification_report.md quotes it)."""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 3072, 7168, 4


def _data(kind):
    torch.manual_seed(42)
    if kind == "randn":
        a = torch.randn((1, G, 1, 1, M, K))
        w = torch.randn((1, G, K, N)) * K**-0.5
    elif kind == "uniform":
        a = torch.rand((1, G, 1, 1, M, K)) * 2 - 1
        w = (torch.rand((1, G, K, N)) * 2 - 1) * (3.0 / K) ** 0.5
    else:  # "wide_range": per-chip activation scales 1/8 .. 8, so the chips' partials differ in magnitude
        scales = torch.tensor([0.125, 1.0, 8.0, 2.0]).reshape(1, G, 1, 1, 1, 1)
        a = torch.randn((1, G, 1, 1, M, K)) * scales
        w = torch.randn((1, G, K, N)) * K**-0.5
    a = quantize_like_device(a.to(torch.bfloat16), ttnn.bfloat8_b)
    w = quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)
    return a, w


@pytest.mark.parametrize("kind", ["randn", "uniform", "wide_range"])
@pytest.mark.parametrize("mesh_shape,fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, kind):
    a_s, w_s = _data(kind)
    total = torch.matmul(a_s.float(), w_s.float().reshape(1, G, 1, 1, K, N)).sum(dim=1)[0]  # (1, 1, M, N)
    a = create_ttnn_input_tensor(a_s, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    w = create_ttnn_input_tensor(w_s, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        a,
        w,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True
        ),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    for p, t in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(t).float().reshape(M, N // G)
        want = total[..., p * (N // G) : (p + 1) * (N // G)].reshape(M, N // G)
        _, pcc = comp_pcc(want, got)
        _, allclose_msg = comp_allclose(want, got)
        err = (got - want).abs()
        rms = (torch.sqrt(torch.mean((got - want) ** 2)) / torch.sqrt(torch.mean(want**2))).item()
        big = want.abs() > want.abs().median()
        ratio = got[big] / want[big]
        print(
            f"PRECISION kind={kind} chip={p} pcc={pcc:.6f} max_abs={err.max().item():.5f} "
            f"mean_abs={err.mean().item():.6f} rel_rms={rms:.5f} ratio_median={ratio.median().item():.5f} "
            f"ratio_p01={ratio.quantile(0.01).item():.4f} ratio_p99={ratio.quantile(0.99).item():.4f} | {allclose_msg}"
        )
        assert pcc >= pcc_t and rms <= rms_t, (kind, p, pcc, rms)
