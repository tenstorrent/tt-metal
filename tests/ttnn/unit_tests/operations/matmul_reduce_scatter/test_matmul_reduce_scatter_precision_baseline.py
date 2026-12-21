# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Precision baseline for matmul_reduce_scatter (verifier, Phase 0 SUPPORTED: bf16 activation, bf8b weight).

Four production shapes on the perf placement (1x4 ring, FABRIC_2D_TORUS_XY, 2 links), each at its case's fidelity,
with the golden suite's data (per-device randn A in bf16; W randn * K^-1/2 quantized to bf8b, so every partial and the
group sum are unit scale; fp32 reference). Every device is measured; the WORST device is reported and gated.

Measured: PCC (comp_pcc), max abs error (comp_allclose), mean abs error, relative RMS (RMS error / std of the
reference, as eval/metrics.py check_output), ULP p99 at bf16, and the got/true ratio r = actual / expected over the
elements with |expected| >= 0.1 std (median, p5, p95): a tight cluster of r around a constant != 1 is a scale bug, a
spread centred on 1 is rounding noise. Gate: helpers.TOLERANCES[bfloat8_b] (PCC >= 0.998, rel RMS <= 0.03).

Results go to stdout (one PRECISION line per shape) for verification_report.md.
"""

from __future__ import annotations

import re

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests._ccl.topology import resolve_pinned_mesh
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, pytorch_matmul_reduce_scatter
from eval.metrics import compute_metrics_torch
from models.common.utility_functions import comp_allclose, comp_pcc
from ttnn.operations.ccl import Topology
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

CLUSTER_AXIS = 1
RING_MESH = (1, 4)
RING_FABRIC = ttnn.FabricConfig.FABRIC_2D_TORUS_XY
WEIGHT_DTYPE = ttnn.bfloat8_b
HIFI2, HIFI4 = ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4

# (label, M, K, N, scatter_dim, fidelity): small (latency), the main perf case, rows scattered at HiFi4, largest K
SHAPES = [
    ("deepseek_v3_q_a_proj", 640, 1792, 1536, -1, HIFI2),
    ("kimi_k27_dflash_fc", 640, 1792, 7168, -1, HIFI2),
    ("mimo_v26_flash_o_proj", 640, 2048, 4096, -2, HIFI4),
    ("kimi_k3_dense_ffn_down_ring", 640, 8448, 7168, -1, HIFI2),
]


def _ring_available():
    resolved, _ = resolve_pinned_mesh(RING_MESH, Topology.Ring, CLUSTER_AXIS, RING_FABRIC)
    return resolved is not None and tuple(resolved) == RING_MESH


def _ratio_spread(actual, expected):
    a, e = actual.flatten().double(), expected.flatten().double()
    keep = torch.isfinite(a) & (e.abs() >= 0.1 * e.std())
    r = a[keep] / e[keep]
    q = torch.quantile(
        r[torch.randperm(r.numel(), generator=torch.Generator().manual_seed(0))[:1_000_000]],
        torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64),
    )
    return q[1].item(), q[0].item(), q[2].item()


def _max_abs(actual, expected):
    _, details = comp_allclose(expected, actual)
    return float(re.search(r"Max ATOL Delta: ([0-9.eE+-]+|nan|inf)", details).group(1))


@pytest.mark.skipif(not _ring_available(), reason="no 4-chip ring with a wrap link on this cluster")
@pytest.mark.parametrize("mesh_shape", [RING_MESH])
@pytest.mark.parametrize("fabric_config", [RING_FABRIC])
@pytest.mark.parametrize("label,M,K,N,scatter_dim,fidelity", SHAPES, ids=[s[0] for s in SHAPES])
def test_precision_baseline(label, M, K, N, scatter_dim, fidelity, mesh_shape, fabric_config, mesh_device):
    rows, cols = tuple(mesh_device.shape)
    torch.manual_seed(0)
    a = torch.randn((rows, cols, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    w = quantize_like_device(w, WEIGHT_DTYPE)
    expected = pytorch_matmul_reduce_scatter(a.float(), w.float(), CLUSTER_AXIS, scatter_dim)

    tt_a = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tt_w = create_ttnn_input_tensor(w, mesh_device, dtype=WEIGHT_DTYPE, layout=ttnn.TILE_LAYOUT)
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True)
    out = matmul_reduce_scatter(
        tt_a,
        tt_w,
        cluster_axis=CLUSTER_AXIS,
        scatter_dim=scatter_dim,
        topology=Topology.Ring,
        num_links=2,
        compute_kernel_config=cfg,
    )

    pcc_target, rms_target = TOLERANCES[WEIGHT_DTYPE]
    worst = None
    for idx, t in enumerate(ttnn.get_device_tensors(out)):
        r, c = divmod(idx, cols)
        actual = ttnn.to_torch(t).float()
        want = expected[r, c].float()
        _, pcc = comp_pcc(want, actual, pcc_target)
        m = compute_metrics_torch(actual, want, readback_dtype=torch.bfloat16)
        row = dict(
            device=idx,
            pcc=float(pcc),
            max_abs=_max_abs(actual, want),
            mean_abs=(actual - want).abs().mean().item(),
            rel_rms=m.rms,
            ulp_p99=m.ulp_p99,
            ratio=_ratio_spread(actual, want),
        )
        if worst is None or (row["pcc"], -row["rel_rms"]) < (worst["pcc"], -worst["rel_rms"]):
            worst = row
    med, p5, p95 = worst["ratio"]
    print(
        f"\nPRECISION {label} {M}x{K}x{N} sd{scatter_dim} {str(fidelity).split('.')[-1]} worst device "
        f"{worst['device']}: pcc={worst['pcc']:.6f} max_abs={worst['max_abs']:.4f} mean_abs={worst['mean_abs']:.5f} "
        f"rel_rms={worst['rel_rms']:.5f} ulp_p99={worst['ulp_p99']:.1f} ratio median={med:.4f} p5={p5:.4f} "
        f"p95={p95:.4f}"
    )
    assert worst["pcc"] >= pcc_target and worst["rel_rms"] <= rms_target, worst
