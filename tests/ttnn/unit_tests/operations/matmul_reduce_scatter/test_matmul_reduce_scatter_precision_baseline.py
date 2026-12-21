# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for matmul_reduce_scatter on its one supported call (kimi_k31_qkv_a_rows; HiFi3, fp32 DEST).

The op supports exactly one shape, so the three baseline cases are three input distributions on it (the golden
suite's randn with W * K^-1/2; a larger-magnitude activation; an all-positive activation that makes the partial
sums grow with every hop). Per device and output: PCC, max / mean abs error, relative RMS (comp_pcc /
comp_allclose), and the median and spread of got / true where |true| is not tiny. Gated on helpers.TOLERANCES
for bfloat8_b weights; the metrics are printed for verification_report.md."""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, pytorch_matmul_reduce_scatter
from models.common.metrics import comp_allclose
from ttnn.comparison import comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, SPLIT = 640, 1792, 2112, 1536
DISTS = {
    "randn": lambda shape: torch.randn(shape),
    "randn_x4": lambda shape: 4 * torch.randn(shape),
    "positive": lambda shape: torch.rand(shape),
}


@pytest.mark.parametrize("dist", list(DISTS))
@pytest.mark.parametrize("mesh_shape, fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, dist):
    torch.manual_seed(42)
    rows, cols = tuple(mesh_device.shape)
    a_s = DISTS[dist]((rows, cols, 1, 1, M, K)).to(torch.bfloat16)
    w_s = quantize_like_device((torch.randn((rows, cols, K, N)) * K**-0.5).to(torch.bfloat16), ttnn.bfloat8_b)
    expected = pytorch_matmul_reduce_scatter(a_s.float(), w_s.float(), cluster_axis=1, scatter_dim=-2)
    a = create_ttnn_input_tensor(a_s, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    w = create_ttnn_input_tensor(w_s, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    lo, hi = matmul_reduce_scatter(
        a, w, cluster_axis=1, scatter_dim=-2, topology=ttnn.Topology.Ring, num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True),
        memory_config=ttnn.L1_MEMORY_CONFIG, split_width=SPLIT, split_memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    worst = None
    for idx, (dl, dh) in enumerate(zip(ttnn.get_device_tensors(lo), ttnn.get_device_tensors(hi))):
        got = torch.cat([ttnn.to_torch(dl), ttnn.to_torch(dh)], dim=-1).to(torch.float64)
        want = expected[0, idx].to(torch.float64)
        _, pcc = comp_pcc(want, got)
        _, allclose_msg = comp_allclose(got, want)
        err = got - want
        rel_rms = (err.pow(2).mean().sqrt() / want.pow(2).mean().sqrt()).item()
        big = want.abs() > 0.1 * want.abs().mean()
        ratio = (got[big] / want[big])
        q = torch.quantile(ratio.float(), torch.tensor([0.05, 0.5, 0.95]))
        print(f"PRECISION dist={dist} device={idx} pcc={pcc:.6f} max_abs={err.abs().max().item():.4g} "
              f"mean_abs={err.abs().mean().item():.4g} rel_rms={rel_rms:.5f} ratio_p50={q[1].item():.5f} "
              f"ratio_p5_p95=({q[0].item():.4f},{q[2].item():.4f}) [{allclose_msg}]")
        if worst is None or pcc < worst[0]:
            worst = (pcc, rel_rms)
        assert pcc >= pcc_t and rel_rms <= rms_t, f"device {idx}: pcc {pcc} rel_rms {rel_rms}"
