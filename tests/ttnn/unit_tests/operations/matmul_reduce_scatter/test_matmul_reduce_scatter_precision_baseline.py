# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for matmul_reduce_scatter on its production case (glm53_dense_ffn_down_packed4, HiFi2, fp32 DEST,
DRAM output), every chip scored against the fp32 torch reference.

This run supports one shape, so the three rows vary the data instead of the shape:
  randn       per-chip randn A, W randn * K^-1/2 (the golden suite's data)
  offset      A = randn + 1.0: every partial has a large common component, the ring sums nearly-equal magnitudes
  scaled      per-chip magnitudes 1, 2, 4, 8 (device p's A scaled by 2^p): the sum is dominated by the last chips
Printed per row: PCC (comp_pcc), max abs, mean abs, relative RMS, and the median / spread (p05-p95) of got / true over
elements with |true| above its median. Gated on the golden tolerance for a bf8b weight.
"""

import pytest
import torch
import ttnn

from ttnn.comparison import comp_pcc
from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 2560, 3072, 6144, 4
PLACEMENT = dict(mesh_shape=(1, 4), fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)


def _inputs(kind):
    torch.manual_seed(42)
    a = torch.randn((1, G, 1, 1, M, K), dtype=torch.float32)
    if kind == "offset":
        a = a + 1.0
    elif kind == "scaled":
        a = a * torch.tensor([2.0**p for p in range(G)]).reshape(1, G, 1, 1, 1, 1)
    w = torch.randn((1, G, K, N), dtype=torch.float32) * K**-0.5
    return a.to(torch.bfloat16), quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)


@pytest.mark.parametrize("mesh_shape,fabric_config", [tuple(PLACEMENT.values())])
@pytest.mark.parametrize("kind", ["randn", "offset", "scaled"])
def test_precision_baseline(kind, mesh_shape, fabric_config, mesh_device):
    a, w = _inputs(kind)
    total = torch.matmul(a.float(), w.float().reshape(1, G, 1, 1, K, N)).sum(dim=1)[0]  # (1, 1, M, N)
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
    pcc_target, rms_target = TOLERANCES[ttnn.bfloat8_b]
    for p, dev in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(dev).double()
        want = torch.chunk(total, G, dim=-1)[p].double()
        _, pcc = comp_pcc(want, got)
        err = (got - want).abs()
        rel_rms = (torch.sqrt(torch.mean((got - want) ** 2)) / torch.sqrt(torch.mean(want**2))).item()
        big = want.abs() > want.abs().median()
        ratio = (got[big] / want[big]).flatten()
        q = torch.quantile(ratio.float(), torch.tensor([0.05, 0.5, 0.95]))
        print(
            f"PRECISION kind={kind} chip={p} pcc={pcc:.6f} max_abs={err.max().item():.4e} "
            f"mean_abs={err.mean().item():.4e} rel_rms={rel_rms:.4e} ratio_median={q[1].item():.5f} "
            f"ratio_p05_p95=({q[0].item():.5f}, {q[2].item():.5f})"
        )
        assert pcc >= pcc_target and rel_rms <= rms_target, f"{kind} chip {p}: pcc {pcc:.5f} rms {rel_rms:.5f}"
