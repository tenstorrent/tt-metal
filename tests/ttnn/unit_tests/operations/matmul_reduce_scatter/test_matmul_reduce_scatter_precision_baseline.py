# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its one supported shape (glm53_o_proj, per chip A 640x4096 bf8b,
W 4096x6144 bf8b, Ring 1x4, HiFi2 + fp32 DEST, bf16 output). SUPPORTED holds a single shape, so the three cases vary
the data instead of the shape:

  randn        A randn, W randn K^-1/2 (the golden suite's distribution)
  scaled       per-device magnitudes 1..2 and a +0.5 offset on A (partials of different scale per chip)
  positive     A, W uniform [0, 1) K^-1/2: every partial positive, the ring sum 4x one partial (accumulation scale)

Per case and chip: PCC (ttnn.comparison.comp_pcc), max / mean absolute error, relative RMS, and the median and
spread (10th-90th percentile) of got / true where |true| is large (a scale bug shows as a ratio away from 1 with a
high PCC). Gated on helpers.TOLERANCES[bfloat8_b] for the zero-mean cases. The positive case is gated on relative RMS
only: every output is ~64 +- 0.44 while bf16's step there is 0.5, so even the exact result rounded to bf16 has PCC
0.970 (the cap printed), and the partial sums relayed in bf16 (allowed by the op contract) round again at 16 / 32 / 48
(measured PCC 0.950, relative RMS 0.003).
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
from ttnn.comparison import comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 4096, 6144, 4


def _inputs(case):
    torch.manual_seed(42)
    if case == "randn":
        a = torch.randn((1, G, 1, 1, M, K))
        w = torch.randn((1, G, K, N)) * K**-0.5
    elif case == "scaled":
        scale = torch.linspace(1.0, 2.0, G).view(1, G, 1, 1, 1, 1)
        a = (torch.randn((1, G, 1, 1, M, K)) + 0.5) * scale
        w = torch.randn((1, G, K, N)) * K**-0.5
    else:
        a = torch.rand((1, G, 1, 1, M, K))
        w = torch.rand((1, G, K, N)) * K**-0.5
    a = quantize_like_device(a.to(torch.bfloat16), ttnn.bfloat8_b)
    w = quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)
    return a, w


@pytest.mark.parametrize("mesh_shape,fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)])
@pytest.mark.parametrize("case", ["randn", "scaled", "positive"])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, case):
    a, w = _inputs(case)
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
    )
    expected = pytorch_matmul_reduce_scatter(a.float(), w.float(), 1, -1)
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for p, dev in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(dev).float().reshape(M, N // G)
        exp = expected[0, p].reshape(M, N // G).float()
        _, pcc = comp_pcc(exp, got, pcc_min)
        _, pcc_cap = comp_pcc(exp, exp.to(torch.bfloat16).float(), pcc_min)  # the best a bf16 output can do
        err = (got - exp).abs()
        rms = float((got - exp).pow(2).mean().sqrt() / exp.pow(2).mean().sqrt())
        big = exp.abs() > exp.abs().median()
        ratio = (got[big] / exp[big]).double()
        q = torch.quantile(ratio[: 1 << 20], torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
        print(
            f"PRECISION {case:8s} chip {p}: pcc {pcc:.6f} max_abs {err.max():.4e} mean_abs {err.mean():.4e} "
            f"rel_rms {rms:.5f} ratio p10/p50/p90 {q[0]:.5f}/{q[1]:.5f}/{q[2]:.5f} (bf16-output pcc cap {pcc_cap:.6f})"
        )
        assert rms <= rms_max, f"{case} chip {p}: rel rms {rms}"
        if case != "positive":
            assert pcc >= pcc_min, f"{case} chip {p}: pcc {pcc}"
