# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for matmul_reduce_scatter on the run's one case (glm53_dense_ffn_down_packed2), with the exact
production settings: A (1, 1, 1280, 3072) bf16, W (3072, 6144) bf8_b, 1x4 Ring, num_links=2, scatter_dim=-1, HiFi2,
fp32_dest_acc_en=True, DRAM output.

Three input distributions stand in for the "3 shapes" (the run has exactly one shape): unit randn (the golden
data), activations scaled x3 with W scaled /3 (same product, other operand rounding), and uniform activations with a
heavy-tailed W (outliers). Per chip: PCC (ttnn.comparison.comp_pcc), max abs, mean abs, relative RMS, max relative, and the median and spread of
got / true on large-magnitude outputs (a scale bug shows as a ratio off 1 with a high PCC). The gate is the golden
tolerance for bf8_b weights.
"""

import pytest
import torch
import ttnn
from ttnn.comparison import comp_pcc

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 1280, 3072, 6144, 4


def _inputs(kind):
    torch.manual_seed(1234)
    if kind == "randn":
        a = torch.randn(1, G, 1, 1, M, K)
        w = torch.randn(1, G, K, N) * K**-0.5
    elif kind == "scaled":
        a = torch.randn(1, G, 1, 1, M, K) * 3
        w = torch.randn(1, G, K, N) * K**-0.5 / 3
    else:  # uniform activations, heavy-tailed weights
        a = torch.rand(1, G, 1, 1, M, K) * 2 - 1
        w = torch.distributions.StudentT(3.0).sample((1, G, K, N)) * K**-0.5
    a = a.to(torch.bfloat16)
    w = quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)
    return a, w


@pytest.mark.parametrize("kind", ["randn", "scaled", "uniform_heavy_w"])
@pytest.mark.parametrize("mesh_shape", [(1, 4)])
@pytest.mark.parametrize("fabric_config", [ttnn.FabricConfig.FABRIC_2D_TORUS_XY])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, kind):
    a_s, w_s = _inputs(kind)
    a = create_ttnn_input_tensor(a_s, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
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
    total = torch.matmul(a_s.double(), w_s.double().reshape(1, G, 1, 1, K, N)).sum(dim=1)[0]  # (1, 1, M, N)
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for p, dev in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(dev).double()
        want = torch.chunk(total, G, dim=-1)[p]
        _, pcc = comp_pcc(want.float(), got.float())
        diff = (got - want).abs()
        max_rel = float((diff / want.abs().clamp_min(1e-3)).max())
        rel_rms = float((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt())
        big = want.abs() > want.abs().quantile(0.9)
        ratio = (got[big] / want[big]).float()
        print(
            f"PRECISION kind={kind} chip={p} pcc={float(pcc):.6f} max_abs={float(diff.max()):.4e} "
            f"mean_abs={float(diff.mean()):.4e} rel_rms={rel_rms:.5f} ratio_median={float(ratio.median()):.5f} "
            f"ratio_p01_p99=({float(ratio.quantile(0.01)):.4f},{float(ratio.quantile(0.99)):.4f}) max_rel={max_rel:.3e}"
        )
        assert float(pcc) >= pcc_min and rel_rms <= rms_max, f"chip {p}: pcc {pcc}, rel rms {rel_rms}"
