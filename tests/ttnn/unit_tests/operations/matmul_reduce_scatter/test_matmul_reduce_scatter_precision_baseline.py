# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its production call (deepseek_v3_q_a_proj: A (1, 1, 640, 1792) bf16,
W (1792, 1536) bf8_b, 1x4 ring, Ring, 2 links, scatter_dim -1, HiFi2 + fp32 DEST, DRAM output).

Three input distributions of that one shape (the run has one shape): randn (the golden suite's), uniform in [-1, 1]
and randn with per-chip scales 1..8 (partials of different magnitude in the ring sum). Per distribution and the worst
chip: PCC, max abs, mean abs, relative RMS, and the got/true ratio median and spread (a scale bug shows as a ratio
off 1 at high PCC). Gated on helpers.TOLERANCES[bfloat8_b] (PCC >= 0.998, rel RMS <= 0.03); run with -s for the table.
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

M, K, N = 640, 1792, 1536


def _inputs(mesh_device, dist):
    torch.manual_seed(42)
    rows, cols = tuple(mesh_device.shape)
    if dist == "randn":
        a = torch.randn((rows, cols, 1, 1, M, K))
    elif dist == "uniform":
        a = torch.rand((rows, cols, 1, 1, M, K)) * 2 - 1
    else:  # per-chip scales 1, 2, 4, 8 along the ring
        a = torch.randn((rows, cols, 1, 1, M, K)) * torch.tensor([2.0**c for c in range(cols)]).view(1, cols, 1, 1, 1, 1)
    w = torch.randn((rows, cols, K, N)) * K**-0.5
    a = a.to(torch.bfloat16)
    w = quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)
    return a, w


@pytest.mark.parametrize("dist", ["randn", "uniform", "chip_scaled"])
@pytest.mark.parametrize("fabric_config", [ttnn.FabricConfig.FABRIC_2D_TORUS_XY])
@pytest.mark.parametrize("mesh_shape", [(1, 4)])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, dist):
    a, w = _inputs(mesh_device, dist)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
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
    expected = pytorch_matmul_reduce_scatter(a.float(), w.float(), 1, -1)
    cols = tuple(mesh_device.shape)[1]
    pcc_target, rms_target = TOLERANCES[ttnn.bfloat8_b]
    worst = None
    for idx, dev in enumerate(ttnn.get_device_tensors(out)):
        r, c = divmod(idx, cols)
        got = ttnn.to_torch(dev).float()
        want = expected[r, c].float()
        _, pcc = comp_pcc(want, got, pcc_target)
        _, allclose = comp_allclose(got, want)
        diff = (got - want).abs()
        rel_rms = ((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt()).item()
        mask = want.abs() > want.abs().median()
        ratio = got[mask] / want[mask]
        row = dict(chip=(r, c), pcc=float(pcc), max_abs=diff.max().item(), mean_abs=diff.mean().item(),
                   rel_rms=rel_rms, ratio_median=ratio.median().item(),
                   ratio_spread=(ratio.quantile(0.95) - ratio.quantile(0.05)).item(), allclose=allclose)
        print(f"[{dist}] chip {row['chip']}: PCC {row['pcc']:.6f} max_abs {row['max_abs']:.4f} "
              f"mean_abs {row['mean_abs']:.5f} rel_rms {row['rel_rms']:.5f} ratio median {row['ratio_median']:.5f} "
              f"spread(p5-p95) {row['ratio_spread']:.5f} | {allclose}")
        if worst is None or row["pcc"] < worst["pcc"]:
            worst = row
    assert worst["pcc"] >= pcc_target, worst
    assert max(r for r in [worst["rel_rms"]]) <= rms_target, worst
    assert abs(worst["ratio_median"] - 1.0) < 0.01, worst
