# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its one supported shape (deepseek_v3_o_proj per chip: A (1,1,640,4096)
bf8b, W (4096,7168) bf8b, 1x4 ring, HiFi2 + fp32 DEST, bf16 DRAM output). The scope has a single shape, so the three
rows vary the data instead: the golden recipe (randn, W scaled by K^-1/2), uniform data, and 4x larger activations.

Per row and per chip: PCC (ttnn.comparison.comp_pcc), max / mean absolute error, relative RMS, comp_allclose details,
and the median and spread of got / true over elements with |true| above its median (a scale bug shows as a ratio far
from 1 with a high PCC). The worst chip is gated by helpers.TOLERANCES[bfloat8_b] = (0.998, 0.03).

Run with -s to see the table.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.matmul_reduce_scatter.helpers import (
    TOLERANCES,
    create_ttnn_input_tensor,
    pytorch_matmul_reduce_scatter,
    quantize_like_device,
)
from models.common.metrics import comp_allclose
from ttnn.comparison import comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 4096, 7168, 4
A_SHAPE, W_SHAPE = (1, 1, M, K), (K, N)


def _data(kind, rows, cols):
    torch.manual_seed({"randn": 0, "uniform": 1, "randn_x4": 2}[kind])
    if kind == "uniform":
        a = torch.rand((rows, cols, *A_SHAPE)) * 2 - 1
        w = (torch.rand((rows, cols, *W_SHAPE)) * 2 - 1) * K**-0.5
    else:
        a = torch.randn((rows, cols, *A_SHAPE)) * (4.0 if kind == "randn_x4" else 1.0)
        w = torch.randn((rows, cols, *W_SHAPE)) * K**-0.5
    a = quantize_like_device(a.to(torch.bfloat16), ttnn.bfloat8_b)
    w = quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)
    return a, w


@pytest.mark.parametrize("kind", ["randn", "uniform", "randn_x4"])
@pytest.mark.parametrize("fabric_config", [pytest.param(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, id="torus_xy")])
@pytest.mark.parametrize("mesh_shape", [pytest.param((1, 4), id="1x4")])
def test_precision_baseline(mesh_shape, fabric_config, kind, mesh_device):
    rows, cols = tuple(mesh_device.shape)
    a, w = _data(kind, rows, cols)
    expected = pytorch_matmul_reduce_scatter(a, w, 1, -1).to(torch.float32)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True
        ),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    worst_pcc, worst_rms = 1.0, 0.0
    for c, t in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(t).to(torch.float32)
        ref = expected[0, c]
        _, pcc = comp_pcc(ref, got, pcc_min)
        err = got - ref
        rel_rms = (err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        big = ref.abs() > ref.abs().median()
        ratio = got[big] / ref[big]
        q = torch.quantile(ratio[:100000], torch.tensor([0.05, 0.5, 0.95]))
        _, allclose = comp_allclose(got, ref, rtol=0.03, atol=0.03 * ref.abs().mean().item())
        print(
            f"\n[{kind}] chip {c}: pcc {pcc:.6f}  max_abs {err.abs().max().item():.4f}  mean_abs "
            f"{err.abs().mean().item():.5f}  rel_rms {rel_rms:.5f}  got/true median {q[1].item():.4f} "
            f"(5-95%: {q[0].item():.4f}..{q[2].item():.4f})  |ref| rms {ref.pow(2).mean().sqrt().item():.3f}  "
            f"allclose: {allclose}"
        )
        worst_pcc, worst_rms = min(worst_pcc, pcc), max(worst_rms, rel_rms)
    assert worst_pcc >= pcc_min, f"worst chip PCC {worst_pcc} < {pcc_min}"
    assert worst_rms <= rms_max, f"worst chip relative RMS {worst_rms} > {rms_max}"
