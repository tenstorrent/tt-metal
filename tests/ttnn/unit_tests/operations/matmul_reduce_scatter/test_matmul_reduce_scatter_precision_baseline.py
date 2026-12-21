# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on its production call (mimo_v26_flash_o_proj).

The op supports exactly one shape (SUPPORTED = TARGET's singletons; a larger K or M does not fit the per-core L1 of
this design), so the three cases vary the data, not the shape: the golden distribution (randn, W scaled K^-1/2),
large-magnitude activations with an offset (exercises the bf16 partials on the wire and the fp32 adds), and a
uniform distribution with a different seed. Output, placement and compute settings are the production call's:
BF16 TILE DRAM, Ring, num_links=2, HiFi4, fp32_dest_acc_en=True.

Each case reports, worst chip first: PCC (comp_pcc), max / mean absolute error, relative RMS (comp_allclose for the
deltas), and the got / true ratio median and spread. Gate: helpers.TOLERANCES[bfloat8_b] on every chip.
"""

import pytest
import torch
import ttnn
from loguru import logger

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from models.common.metrics import comp_allclose
from ttnn.comparison import comp_pcc
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 2048, 4096, 4
MESH = (1, 4)
FABRIC = ttnn.FabricConfig.FABRIC_2D_TORUS_XY


def _inputs(kind):
    if kind == "golden_randn":
        torch.manual_seed(42)
        a = torch.randn((1, G, 1, 1, M, K))
        w = torch.randn((1, G, K, N)) * K**-0.5
    elif kind == "large_offset":
        torch.manual_seed(7)
        a = torch.randn((1, G, 1, 1, M, K)) * 8.0 + 2.0
        w = torch.randn((1, G, K, N)) * K**-0.5
    elif kind == "uniform":
        torch.manual_seed(1234)
        a = torch.rand((1, G, 1, 1, M, K)) * 2.0 - 1.0
        w = (torch.rand((1, G, K, N)) * 2.0 - 1.0) * (3.0 / K) ** 0.5
    else:
        raise ValueError(kind)
    return a.to(torch.bfloat16), quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)


@pytest.mark.parametrize("mesh_shape,fabric_config", [(MESH, FABRIC)])
@pytest.mark.parametrize("kind", ["golden_randn", "large_offset", "uniform"])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, kind):
    a, w = _inputs(kind)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=-2,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        ),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    partial = torch.matmul(a.double(), w.double().reshape(1, G, 1, 1, K, N))
    total = partial.sum(dim=1)[0]  # (1, 1, M, N)
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    rows = []
    for p, t in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(t).double()
        want = torch.chunk(total, G, dim=-2)[p]
        _, pcc = comp_pcc(want.float(), got.float(), pcc_t)
        _, deltas = comp_allclose(got.float(), want.float())
        err = (got - want).abs()
        rel_rms = ((got - want) ** 2).mean().sqrt().item() / (want**2).mean().sqrt().item()
        big = want.abs() > want.abs().median()
        ratio = (got[big] / want[big]).flatten()
        rows.append((pcc, p, err.max().item(), err.mean().item(), rel_rms, ratio.median().item(), ratio.std().item(), deltas))
    rows.sort()
    for pcc, p, mx, mean, rr, rmed, rstd, deltas in rows:
        logger.info(
            f"PRECISION {kind} chip {p}: pcc={pcc:.6f} max_abs={mx:.5f} mean_abs={mean:.6f} rel_rms={rr:.6f} "
            f"got/true median={rmed:.5f} spread={rstd:.5f} ({deltas})"
        )
    worst_pcc = rows[0][0]
    worst_rms = max(r[4] for r in rows)
    assert worst_pcc >= pcc_t and worst_rms <= rms_t, f"{kind}: pcc {worst_pcc} rel_rms {worst_rms}"
