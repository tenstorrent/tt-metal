# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its one supported case (kimi_k31_q_a_proj_rows: 640x1792x1536,
bf16 x bf8b, HiFi2 + fp32 DEST, rows scattered over a 1x4 ring, output bf16 in L1), over three input distributions.

Per distribution and chip: PCC, max / mean abs error, relative RMS (error RMS / reference RMS), and the got/true
ratio's median and spread (p05..p95) over elements with |true| above the reference's median magnitude. Gated on
helpers.TOLERANCES[bfloat8_b]; the table is printed (-s) for verification_report.md.
"""

import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose, comp_pcc

from eval.golden_tests.matmul_reduce_scatter.helpers import (
    TOLERANCES,
    create_ttnn_input_tensor,
    pytorch_matmul_reduce_scatter,
    quantize_like_device,
)
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 1792, 1536, 4
CONFIG = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _data(kind, rows, cols):
    torch.manual_seed(42)
    if kind == "randn":
        a = torch.randn((rows, cols, 1, 1, M, K))
        w = torch.randn((rows, cols, K, N)) * K**-0.5
    elif kind == "uniform":
        a = torch.rand((rows, cols, 1, 1, M, K)) * 2 - 1
        w = (torch.rand((rows, cols, K, N)) * 2 - 1) * (3.0 / K) ** 0.5
    else:  # "offset": positive-mean activations, large partials that partly cancel across chips
        a = torch.randn((rows, cols, 1, 1, M, K)) + 1.0
        w = torch.randn((rows, cols, K, N)) * K**-0.5
    return a.bfloat16(), w.bfloat16()


@pytest.mark.parametrize("mesh_shape", [(1, 4)])
@pytest.mark.parametrize("fabric_config", [ttnn.FabricConfig.FABRIC_2D_TORUS_XY])
@pytest.mark.parametrize("kind", ["randn", "uniform", "offset"])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, kind):
    rows, cols = tuple(mesh_device.shape)
    a, w = _data(kind, rows, cols)
    a = quantize_like_device(a, ttnn.bfloat16)
    w = quantize_like_device(w, ttnn.bfloat8_b)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    expected = pytorch_matmul_reduce_scatter(a.float(), w.float(), 1, -2)  # fp32 reference, not rounded to bf16
    out = matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-2, topology=ttnn.Topology.Ring, num_links=2,
                                compute_kernel_config=CONFIG, memory_config=ttnn.L1_MEMORY_CONFIG)
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    worst = None
    for idx, dev in enumerate(ttnn.get_device_tensors(out)):
        r, c = divmod(idx, cols)
        got = ttnn.to_torch(dev).double()
        true = expected[r, c].double()
        _, pcc = comp_pcc(true, got)
        _, allclose_msg = comp_allclose(true, got)
        err = got - true
        rel_rms = (err.pow(2).mean().sqrt() / true.pow(2).mean().sqrt()).item()
        mask = true.abs() > true.abs().median()
        ratio = (got[mask] / true[mask]).flatten()
        q = torch.quantile(ratio.float(), torch.tensor([0.05, 0.5, 0.95]))
        print(f"PRECISION {kind:8s} chip {c}: pcc {float(pcc):.6f} max_abs {err.abs().max().item():.4e} "
              f"mean_abs {err.abs().mean().item():.4e} rel_rms {rel_rms:.4e} ratio median {q[1].item():.5f} "
              f"p05..p95 {q[0].item():.5f}..{q[2].item():.5f} | {allclose_msg}")
        if worst is None or float(pcc) < worst[0]:
            worst = (float(pcc), rel_rms)
        assert float(pcc) >= pcc_t and rel_rms <= rms_t, f"chip {c}: pcc {pcc} rel_rms {rel_rms}"
