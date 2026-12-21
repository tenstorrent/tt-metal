# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for matmul_reduce_scatter: the perf case (2560 x 8448 x 7168) and the same layer at 640 and
1280 tokens per chip, every chip with distinct randn data (W randn * K^-1/2, bf8_b), HiFi2 + fp32_dest_acc_en, DRAM
output, Ring, 2 links. Reports per device PCC (comp_pcc), max / mean abs error, relative RMS, and the got / true
ratio's median and spread (|true| > its RMS) — the last says whether a high-PCC, high-RMS result is a scale bug.
Gated on helpers.TOLERANCES[bfloat8_b] (the golden suite's limits), worst device decides.
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from eval.golden_tests.matmul_reduce_scatter.helpers import (
    TOLERANCES, create_ttnn_input_tensor, pytorch_matmul_reduce_scatter, quantize_like_device,
)
from ttnn.comparison import comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

K, N = 8448, 7168
COMPUTE = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


@pytest.mark.parametrize("mesh_shape,fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)])
@pytest.mark.parametrize("M", [2560, 1280, 640], ids=["M2560_perf_case", "M1280", "M640"])
def test_precision_baseline(M, mesh_shape, fabric_config, mesh_device):
    rows, cols = tuple(mesh_device.shape)
    torch.manual_seed(42)
    a = torch.randn((rows, cols, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    w = quantize_like_device(w, ttnn.bfloat8_b)
    expected = pytorch_matmul_reduce_scatter(a, w, 1, -1)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-1, topology=ttnn.Topology.Ring, num_links=2,
                                compute_kernel_config=COMPUTE, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pcc_tol, rms_tol = TOLERANCES[ttnn.bfloat8_b]
    worst_pcc, worst_rms = 1.0, 0.0
    for p, t in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(t).float()
        true = expected[0, p].float()
        _, pcc = comp_pcc(true, got, pcc_tol)
        err = (got - true).abs()
        rms = ((got - true) ** 2).mean().sqrt().item() / (true**2).mean().sqrt().item()
        sel = true.abs() > (true**2).mean().sqrt()
        ratio = got[sel] / true[sel]
        print(
            f"M={M} device {p}: pcc {pcc:.6f} max_abs {err.max().item():.4e} mean_abs {err.mean().item():.4e} "
            f"rel_rms {rms:.4e} ratio median {ratio.median().item():.5f} "
            f"spread [{ratio.quantile(0.01).item():.4f}, {ratio.quantile(0.99).item():.4f}]"
        )
        worst_pcc, worst_rms = min(worst_pcc, pcc), max(worst_rms, rms)
    assert worst_pcc >= pcc_tol and worst_rms <= rms_tol, (worst_pcc, worst_rms)
