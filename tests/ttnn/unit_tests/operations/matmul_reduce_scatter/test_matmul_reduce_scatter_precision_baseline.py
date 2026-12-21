# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its one supported call (glm53_dense_ffn_down: A (1,1,640,3072) bf16,
W (3072,6144) bf8_b, 1x4 ring, scatter_dim=-1, HiFi2 + fp32_dest_acc_en, bf16 DRAM output).

The op supports exactly one shape, so the three cases vary the data instead: unit-scale randn (the golden data),
a large-magnitude randn, and a positive-mean uniform input (every partial the same sign: a dropped, doubled or
mis-scaled partial shows as a got/true ratio away from 1). Per device: PCC (comp_pcc), max / mean abs error
(comp_allclose), relative RMS (RMS error / reference RMS) and the got/true ratio median and p5-p95 spread.
Gated on the golden tolerance (helpers.TOLERANCES[bfloat8_b]: PCC >= 0.998, relative RMS <= 0.03). The positive-mean
case is gated on relative RMS and the ratio median only: its reference is ~1.0 everywhere with a tiny spread, so the
bf16 output rounding alone (2^-8 at 1.0) is comparable to the signal's variance and PCC is not a meaningful measure.
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, pytorch_matmul_reduce_scatter
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N = 640, 3072, 6144


def _data(kind, rows, cols):
    torch.manual_seed(42)
    if kind == "randn":
        a = torch.randn((rows, cols, 1, 1, M, K))
        w = torch.randn((rows, cols, K, N)) * K**-0.5
    elif kind == "randn_x16":
        a = torch.randn((rows, cols, 1, 1, M, K)) * 16.0
        w = torch.randn((rows, cols, K, N)) * K**-0.5 * 4.0
    else:  # uniform_pos: positive mean, every partial the same sign
        a = torch.rand((rows, cols, 1, 1, M, K))
        w = torch.rand((rows, cols, K, N)) * K**-1.0
    return a.to(torch.bfloat16), quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)


@pytest.mark.parametrize("mesh_shape, fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)])
@pytest.mark.parametrize("kind", ["randn", "randn_x16", "uniform_pos"])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, kind):
    rows, cols = tuple(mesh_device.shape)
    a, w = _data(kind, rows, cols)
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
    expected = pytorch_matmul_reduce_scatter(a, w, cluster_axis=1, scatter_dim=-1).float()
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for i, t in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(t).float()
        want = expected[i // cols, i % cols]
        _, pcc = comp_pcc(want, got, pcc_min)
        _, allclose_msg = comp_allclose(want, got)
        err = got - want
        rel_rms = (err.pow(2).mean().sqrt() / want.pow(2).mean().sqrt()).item()
        mask = want.abs() > 1e-3 * want.abs().max()
        ratio = (got[mask] / want[mask]).flatten()
        q = torch.quantile(ratio[torch.randperm(ratio.numel())[:1_000_000]], torch.tensor([0.05, 0.5, 0.95]))
        print(
            f"PRECISION {kind} dev{i}: pcc {pcc:.6f} max_abs {err.abs().max().item():.5f} "
            f"mean_abs {err.abs().mean().item():.6f} rel_rms {rel_rms:.5f} "
            f"ratio p50 {q[1].item():.5f} p5-p95 [{q[0].item():.5f}, {q[2].item():.5f}] | {allclose_msg}"
        )
        assert rel_rms <= rms_max, f"{kind} dev{i}: rel_rms {rel_rms}"
        assert abs(q[1].item() - 1.0) < 0.01, f"{kind} dev{i}: got/true median {q[1].item()} (scale bug)"
        if kind != "uniform_pos":
            assert pcc >= pcc_min, f"{kind} dev{i}: pcc {pcc}"
