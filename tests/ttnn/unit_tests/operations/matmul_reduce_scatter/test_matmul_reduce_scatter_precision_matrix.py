# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Precision matrix for matmul_reduce_scatter (Refinement 1: bfloat8_b activations next to bfloat16).

Axes (full cross product): activation dtype (every SUPPORTED["dtype"]: bf16, bf8b; weights bf8b, the only
weight_dtype) x math fidelity (HiFi4, HiFi3, HiFi2 -- every fidelity a production case uses -- and LoFi) x input
distribution (uniform, normal) x shapes (8: both scatter dims, small to production size, every shared-operand regime:
A resident / A partly resident / A streamed). Run on the perf placement (1x4 ring, FABRIC_2D_TORUS_XY, 2 links).

fp32_dest_acc_en is not an axis: the op forces fp32 DEST (a precision floor the prompt allows; a caller's False is
promoted), so a False column would measure the same program. Non-tile-aligned shapes are not in SUPPORTED.

Data: A from the distribution (quantized like the device for bf8b, so the op is scored and not the input format);
W randn * K^-1/2 quantized to bf8b (every partial unit scale); fp32 reference. Every device is measured, the WORST
device reported and gated: HiFi4 / HiFi3 / HiFi2 at the op's own helpers.TOLERANCES (PCC and relative RMS, the
golden suite's gate for every fidelity it runs), LoFi at eval.metrics.LOWER_FIDELITY_PCC (PCC only; RMS printed).
Every metric is printed for every case (one PRECISION_MATRIX line); precision_matrix_results.md holds the table.
"""

from __future__ import annotations

import re

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests._ccl.topology import resolve_pinned_mesh
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, pytorch_matmul_reduce_scatter
from eval.metrics import LOWER_FIDELITY_PCC, compute_metrics_torch
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.ccl import Topology
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

CLUSTER_AXIS = 1
RING_MESH = (1, 4)
RING_FABRIC = ttnn.FabricConfig.FABRIC_2D_TORUS_XY
WEIGHT_DTYPE = ttnn.bfloat8_b
MF = ttnn.MathFidelity

# (id, M, K, N, scatter_dim)
SHAPES = [
    ("256x512x1024_sd2", 256, 512, 1024, -2),
    ("256x512x1024_sd1", 256, 512, 1024, -1),
    ("128x4096x512_sd1_longk", 128, 4096, 512, -1),
    ("640x1536x2048_sd2_q_a_rows", 640, 1536, 2048, -2),
    ("640x1792x1536_sd1_q_a", 640, 1792, 1536, -1),
    ("640x2048x4096_sd2_mimo_o", 640, 2048, 4096, -2),
    ("640x3072x7168_sd1_kimi_o", 640, 3072, 7168, -1),
    ("640x4096x7168_sd1_deepseek_o", 640, 4096, 7168, -1),
]


def _ring_available():
    resolved, _ = resolve_pinned_mesh(RING_MESH, Topology.Ring, CLUSTER_AXIS, RING_FABRIC)
    return resolved is not None and tuple(resolved) == RING_MESH


def _max_abs(actual, expected):
    _, details = comp_allclose(expected, actual)
    return float(re.search(r"Max ATOL Delta: ([0-9.eE+-]+|nan|inf)", details).group(1))


@pytest.mark.skipif(not _ring_available(), reason="no 4-chip ring with a wrap link on this cluster")
@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config", [RING_FABRIC])
@pytest.mark.parametrize("distribution", [pytest.param("rand", id="uniform"), pytest.param("randn", id="normal")])
@pytest.mark.parametrize(
    "math_fidelity",
    [
        pytest.param(MF.HiFi4, id="HiFi4"),
        pytest.param(MF.HiFi3, id="HiFi3"),
        pytest.param(MF.HiFi2, id="HiFi2"),
        pytest.param(MF.LoFi, id="LoFi"),
    ],
)
@pytest.mark.parametrize("dtype", [pytest.param(ttnn.bfloat16, id="bf16"), pytest.param(ttnn.bfloat8_b, id="bfp8")])
@pytest.mark.parametrize("label,M,K,N,scatter_dim", SHAPES, ids=[s[0] for s in SHAPES])
def test_matmul_reduce_scatter_precision_matrix(
    label, M, K, N, scatter_dim, dtype, math_fidelity, distribution, mesh_shape, fabric_config, mesh_device
):
    rows, cols = tuple(mesh_device.shape)
    torch.manual_seed(0)
    gen = torch.rand if distribution == "rand" else torch.randn
    a = gen((rows, cols, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    a = quantize_like_device(a, dtype)
    w = (torch.randn((rows, cols, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    w = quantize_like_device(w, WEIGHT_DTYPE)
    expected = pytorch_matmul_reduce_scatter(a.float(), w.float(), CLUSTER_AXIS, scatter_dim)

    tt_a = create_ttnn_input_tensor(a, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tt_w = create_ttnn_input_tensor(w, mesh_device, dtype=WEIGHT_DTYPE, layout=ttnn.TILE_LAYOUT)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=math_fidelity, fp32_dest_acc_en=True)
    out = matmul_reduce_scatter(
        tt_a,
        tt_w,
        cluster_axis=CLUSTER_AXIS,
        scatter_dim=scatter_dim,
        topology=Topology.Ring,
        num_links=2,
        compute_kernel_config=cfg,
    )

    lofi = math_fidelity == MF.LoFi
    pcc_target, rms_target = (LOWER_FIDELITY_PCC, None) if lofi else TOLERANCES[WEIGHT_DTYPE]
    worst = None
    for idx, t in enumerate(ttnn.get_device_tensors(out)):
        r, c = divmod(idx, cols)
        actual = ttnn.to_torch(t).float()
        want = expected[r, c].float()
        _, pcc = comp_pcc(want, actual, pcc_target)
        m = compute_metrics_torch(actual, want, readback_dtype=torch.bfloat16)
        abs_err = (actual - want).abs().flatten()
        sample = abs_err[torch.randperm(abs_err.numel(), generator=torch.Generator().manual_seed(0))[:1_000_000]]
        row = dict(
            device=idx,
            pcc=float(pcc),
            rel_rms=m.rms,
            max_abs=_max_abs(actual, want),
            median_abs=sample.median().item(),
            p99_abs=torch.quantile(sample, 0.99).item(),
            ulp_p99=m.ulp_p99,
        )
        if worst is None or (row["pcc"], -row["rel_rms"]) < (worst["pcc"], -worst["rel_rms"]):
            worst = row
    print(
        f"\nPRECISION_MATRIX {label} {'bf16' if dtype == ttnn.bfloat16 else 'bfp8'} "
        f"{str(math_fidelity).split('.')[-1]} {distribution} worst device {worst['device']}: "
        f"pcc={worst['pcc']:.6f} rel_rms={worst['rel_rms']:.5f} max_abs={worst['max_abs']:.4f} "
        f"median_abs={worst['median_abs']:.5f} p99_abs={worst['p99_abs']:.5f} ulp_p99={worst['ulp_p99']:.1f}"
    )
    assert worst["pcc"] >= pcc_target, worst
    if rms_target is not None:
        assert worst["rel_rms"] <= rms_target, worst
