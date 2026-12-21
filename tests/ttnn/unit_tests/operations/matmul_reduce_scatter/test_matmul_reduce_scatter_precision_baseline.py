# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its one supported call (kimi_k27_dflash_fc: per chip A (1, 1, 640,
1792) bf16, W (1792, 7168) bf8b, 1x4 ring, scatter_dim -1, 2 links, HiFi2 + fp32 DEST, DRAM output) over three data
distributions (one supported shape, so the three cases vary the data instead):

- randn: unit-scale partials (the golden suite's data);
- randn_x8: activations x8 (larger magnitudes, same relative error expected);
- uniform_pos: A, W uniform in [0, 1) (W / sqrt(K)): no cancellation, every partial positive, so a scale bug shows
  as a got / true ratio away from 1. Its outputs are ~42 +- 0.44: the bf16 output spacing (0.25 at 42) alone caps
  PCC near 0.987 whatever the op does, so this case is gated on relative RMS and the ratio, not on PCC.

Per case and per chip: PCC (comp_pcc), max abs, mean abs (comp_allclose), relative RMS, and the median and 5-95%
spread of got / true over the larger half of the values. Gated on the golden thresholds (helpers.TOLERANCES).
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
from tests.tt_eager.python_api_testing.sweep_tests.comparison_funcs import comp_allclose, comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N = 640, 1792, 7168
PIN = ((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
CASES = ["randn", "randn_x8", "uniform_pos"]


def _data(case, rows, cols):
    torch.manual_seed(42)
    if case == "uniform_pos":
        a = torch.rand((rows, cols, 1, 1, M, K))
        w = torch.rand((rows, cols, K, N)) * K**-0.5
    else:
        a = torch.randn((rows, cols, 1, 1, M, K)) * (8.0 if case == "randn_x8" else 1.0)
        w = torch.randn((rows, cols, K, N)) * K**-0.5
    return a.to(torch.bfloat16), quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)


@pytest.mark.parametrize("mesh_shape,fabric_config", [PIN])
@pytest.mark.parametrize("case", CASES)
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, case):
    rows, cols = tuple(mesh_device.shape)
    a, w = _data(case, rows, cols)
    expected = pytorch_matmul_reduce_scatter(a, w, 1, -1)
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
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for idx, dev in enumerate(ttnn.get_device_tensors(out)):
        r, p = divmod(idx, cols)
        got = ttnn.to_torch(dev).to(torch.float64)
        want = expected[r, p].to(torch.float64)
        _, pcc_msg = comp_pcc(want, got, pcc_min)
        _, allclose = comp_allclose(want, got)
        pcc = torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1].item()
        rel_rms = ((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt()).item()
        mask = want.abs() > want.abs().median()
        ratio = (got[mask] / want[mask]).flatten().float()
        q = torch.quantile(ratio[: 1 << 20], torch.tensor([0.05, 0.5, 0.95]))
        print(
            f"PRECISION case={case} chip=({r},{p}) pcc={pcc:.6f} rel_rms={rel_rms:.4e} "
            f"ratio_median={q[1].item():.5f} ratio_p5_p95=({q[0].item():.5f},{q[2].item():.5f}) {allclose}"
        )
        assert rel_rms <= rms_max and abs(q[1].item() - 1) < 1e-2, (case, r, p, pcc, rel_rms, q[1].item())
        if case != "uniform_pos":
            assert pcc >= pcc_min, (case, r, p, pcc_msg)
