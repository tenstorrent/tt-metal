# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline for matmul_reduce_scatter on the one supported production call (mimo_v26_flash_mlp_down):
per chip, PCC, max / mean abs error, relative RMS, and the median and spread of got / true, against an fp32 torch
reference of the bf16 / bf8b-quantized inputs. The shape is pinned by the task (one LOOSE_CASES entry), so the three
rows vary the data instead: the golden distribution (randn, W * K^-1/2), a uniform one, and a heavy-tailed one
(randn^3 activations: a few large entries dominate each dot product). Gated on the op's own tolerances
(eval/golden_tests/matmul_reduce_scatter/helpers.TOLERANCES[bfloat8_b])."""

import pytest
import torch
import ttnn
from loguru import logger

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from models.common.metrics import comp_allclose
from ttnn.comparison import comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 4096, 4096, 4
MESH = (1, 4)
FABRIC = ttnn.FabricConfig.FABRIC_2D_TORUS_XY


def _inputs(kind):
    torch.manual_seed(42)
    if kind == "randn":
        a = torch.randn((1, G, 1, 1, M, K))
        w = torch.randn((1, G, K, N)) * K**-0.5
    elif kind == "uniform":
        a = torch.rand((1, G, 1, 1, M, K)) * 2 - 1
        w = (torch.rand((1, G, K, N)) * 2 - 1) * (3.0 / K) ** 0.5
    else:  # heavy-tailed activations
        a = torch.randn((1, G, 1, 1, M, K)) ** 3 / 15**0.5
        w = torch.randn((1, G, K, N)) * K**-0.5
    return a.to(torch.bfloat16), quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)


@pytest.mark.parametrize("kind", ["randn", "uniform", "heavy_tail"])
@pytest.mark.parametrize("mesh_shape,fabric_config", [(MESH, FABRIC)])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, kind):
    a, w = _inputs(kind)
    total = sum(a[0, g].float() @ w[0, g].float() for g in range(G))
    out = matmul_reduce_scatter(
        create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT),
        cluster_axis=1,
        scatter_dim=-2,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4,
                                                           fp32_dest_acc_en=True),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for p, dev in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(dev).double()
        ref = torch.chunk(total, G, dim=-2)[p].double()
        _, pcc = comp_pcc(ref, got, pcc_min)
        _, allclose = comp_allclose(got, ref)
        err = got - ref
        rel_rms = float(err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        big = ref.abs() > ref.abs().median()
        ratio = (got[big] / ref[big]).float()
        logger.info(
            f"PRECISION {kind} chip {p}: pcc {float(pcc):.6f} max_abs {float(err.abs().max()):.4e} "
            f"mean_abs {float(err.abs().mean()):.4e} rel_rms {rel_rms:.4e} ratio median "
            f"{float(ratio.median()):.5f} p1-p99 [{float(ratio.quantile(0.01)):.4f}, {float(ratio.quantile(0.99)):.4f}] "
            f"| {allclose}"
        )
        assert float(pcc) >= pcc_min and rel_rms <= rms_max, (kind, p, float(pcc), rel_rms)
