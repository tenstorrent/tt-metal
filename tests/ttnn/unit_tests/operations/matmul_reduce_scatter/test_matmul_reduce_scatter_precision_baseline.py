# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Precision baseline of matmul_reduce_scatter on the production call (kimi_k3_dense_ffn_down_ring: per chip A
(1, 1, 640, 8448) bf16, W (8448, 7168) bf8b, Ring, scatter_dim=-1, num_links=2, HiFi2, fp32 DEST, DRAM output) over
three input distributions. Prints, per distribution and worst chip: PCC, max / mean abs error, relative RMS and the
got / true ratio (median and 5-95% spread over elements with |true| > 0.5), and gates on helpers.TOLERANCES.
The reference sums the bf8b-quantized inputs in fp32 (the input format is not the op's error)."""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, device_scales, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from models.common.metrics import comp_allclose
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 8448, 7168, 4
PCC_MIN, RMS_MAX = TOLERANCES[ttnn.bfloat8_b]


def _inputs(kind):
    torch.manual_seed(42)
    a = torch.randn((1, G, 1, 1, M, K))
    w = torch.randn((1, G, K, N)) * K**-0.5
    if kind == "chip_scaled":  # distinct magnitude per chip (the golden suite's device_scales)
        s = device_scales(1, G).view(1, G)
        a = a * s.view(1, G, 1, 1, 1, 1)
    elif kind == "shifted":  # positive-mean activations: a large common component plus noise
        a = a * 0.25 + 1.0
    return a.to(torch.bfloat16), quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)


def _metrics(got, want):
    g, t = got.double().flatten(), want.double().flatten()
    gc, tc = g - g.mean(), t - t.mean()
    pcc = float((gc * tc).sum() / (gc.norm() * tc.norm()))
    err = (g - t).abs()
    rms = float(((g - t) ** 2).mean().sqrt() / (t**2).mean().sqrt())
    big = t.abs() > 0.5
    ratio = (g[big] / t[big]) if big.any() else torch.ones(1, dtype=torch.float64)
    q = torch.quantile(ratio[:1_000_000], torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))
    return dict(pcc=pcc, max_abs=float(err.max()), mean_abs=float(err.mean()), rel_rms=rms,
                ratio_p05=float(q[0]), ratio_med=float(q[1]), ratio_p95=float(q[2]))


@pytest.mark.parametrize("mesh_shape", [(1, 4)])
@pytest.mark.parametrize("fabric_config", [ttnn.FabricConfig.FABRIC_2D_TORUS_XY])
@pytest.mark.parametrize("kind", ["randn", "chip_scaled", "shifted"])
def test_precision_baseline(mesh_device, mesh_shape, fabric_config, kind):
    a, w = _inputs(kind)
    out = matmul_reduce_scatter(
        create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT),
        create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT),
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2,
                                                           fp32_dest_acc_en=True),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    total = sum(a[0, g].float() @ w[0, g].float() for g in range(G))
    worst = None
    for p, dev in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(dev).float()
        want = torch.chunk(total, G, dim=-1)[p]
        m = _metrics(got, want)
        _, allclose = comp_allclose(got, want)
        print(f"PRECISION kind={kind} chip={p} " + " ".join(f"{k}={v:.6g}" for k, v in m.items()) + f" | {allclose}")
        if worst is None or m["pcc"] < worst["pcc"]:
            worst = m
    assert worst["pcc"] >= PCC_MIN and worst["rel_rms"] <= RMS_MAX, worst
