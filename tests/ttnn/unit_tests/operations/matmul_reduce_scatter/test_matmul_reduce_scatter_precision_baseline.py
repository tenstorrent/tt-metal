# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its one production call (glm53_qkv_a_rows), exact settings:
HiFi2, fp32_dest_acc_en=True, split_width=2048, lo in L1, hi in DRAM, 1x4 FABRIC_2D_TORUS_XY ring, 2 links.

One shape is supported, so the three cases vary the data instead: the golden distribution (randn A, W ~ K^-1/2),
an offset distribution (A ~ U(0, 2): large partials of one sign, where cancellation hides nothing) and a wide
per-chip dynamic range (chip g scaled by 4^g, so one chip's partial dominates the sum). Per chip and case: PCC
(comp_pcc), max / mean abs error (comp_allclose's deltas), relative RMS, and the median and spread of got / true
(a scale or missing-partial bug shows there even when the PCC is high). Gates: the op's tolerances
(helpers.TOLERANCES[bfloat8_b]) — PCC on the golden distribution, relative RMS on all three — and |median ratio - 1|
< 1%; the printed table is the baseline record."""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, quantize_like_device
from models.common.metrics import comp_allclose
from ttnn.comparison import comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G, SPLIT = 640, 1536, 2624, 4, 2048


def _data(kind):
    torch.manual_seed(42)
    w = torch.randn((1, G, K, N)) * K**-0.5
    if kind == "randn":
        a = torch.randn((1, G, 1, 1, M, K))
    elif kind == "offset":
        a = torch.rand((1, G, 1, 1, M, K)) * 2.0
        w = w + 0.5 * K**-0.5
    else:  # wide: chip g's partial scaled by 4^g
        a = torch.randn((1, G, 1, 1, M, K)) * (4.0 ** torch.arange(G)).view(1, G, 1, 1, 1, 1)
    return a.to(torch.bfloat16), quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)


@pytest.mark.parametrize("kind", ["randn", "offset", "wide"])
@pytest.mark.parametrize("mesh_shape", [(1, 4)])
@pytest.mark.parametrize("fabric_config", [ttnn.FabricConfig.FABRIC_2D_TORUS_XY])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, kind):
    a, w = _data(kind)
    total = sum(a[0, g, 0, 0].float() @ w[0, g].float() for g in range(G))
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    lo, hi = matmul_reduce_scatter(
        ta, tw, cluster_axis=1, scatter_dim=-2, topology=ttnn.Topology.Ring, num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True),
        memory_config=ttnn.L1_MEMORY_CONFIG, split_width=SPLIT, split_memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    rows = M // G
    for p in range(G):
        got = torch.cat([ttnn.to_torch(ttnn.get_device_tensors(lo)[p]),
                         ttnn.to_torch(ttnn.get_device_tensors(hi)[p])], dim=-1)[0, 0].float()
        want = total[p * rows:(p + 1) * rows]
        _, pcc = comp_pcc(want, got, pcc_min)
        _, allclose = comp_allclose(want, got)
        err = (got - want).double()
        rms = float(err.pow(2).mean().sqrt() / want.double().pow(2).mean().sqrt())
        big = want.abs() > want.abs().median()
        ratio = (got[big] / want[big]).double()
        print(f"PRECISION {kind:6s} chip {p}: pcc {float(pcc):.6f} rel_rms {rms:.5f} max_abs {err.abs().max():.4f} "
              f"mean_abs {err.abs().mean():.5f} ratio med {ratio.median():.5f} p1 {ratio.quantile(0.01):.4f} "
              f"p99 {ratio.quantile(0.99):.4f} | {allclose}")
        # PCC is the golden metric for the golden distribution; on the off-distribution cases (a large common mean,
        # or one chip dominating) it measures the residual variance, so those are gated on RMS and the ratio only
        if kind == "randn":
            assert float(pcc) >= pcc_min, (kind, p, float(pcc))
        assert rms <= rms_max, (kind, p, rms)
        assert abs(float(ratio.median()) - 1.0) < 0.01, (kind, p, float(ratio.median()))
