# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter (frozen after the design commit: fix the op, never this file).

1. Accuracy vs a PyTorch reference (PCC + relative RMS from the golden suite's helpers.TOLERANCES) over shapes
   that cover a single-tile slice, multi-tile, non-square, rank 2 / 3 / 4, both scatter dims, 1 and 2 links,
   bf16 and bf8b weights, both mesh axes.
2. BIT-EXACTNESS vs stock (the model's hard requirement): the Mistral-5-Flash cases with output_dtype=float32
   must equal ttnn.linear(fp32, HiFi4, fp32 DEST) + ttnn.reduce_scatter(Linear) with 0 differing elements on every
   chip; with the default bfloat16 output they must equal ttnn.typecast(stock, bfloat16).
3. Every partial counted exactly once (per-device constant inputs).
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, pytorch_matmul_reduce_scatter
from eval.metrics import check_output  # noqa: F401  (shared accuracy check, used via _pcc_rms below)
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

LINE_1x4 = ((1, 4), ttnn.FabricConfig.FABRIC_2D)
LINE_4x1 = ((4, 1), ttnn.FabricConfig.FABRIC_2D)
HIFI4 = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)


def _stacked(mesh_device, shape, seed, scale=1.0):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    return torch.randn((rows, cols, *shape), dtype=torch.float32) * scale


def _per_device(t):
    return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]


def _pcc_rms(actual, expected):
    a, e = actual.flatten().double(), expected.flatten().double()
    pcc = torch.corrcoef(torch.stack([a, e]))[0, 1].item() if e.std() > 0 else float(torch.allclose(a, e))
    rms = ((a - e).pow(2).mean().sqrt() / e.pow(2).mean().sqrt().clamp_min(1e-30)).item()
    return pcc, rms


def _inputs(mesh_device, a_shape, w_shape, weight_dtype, seed):
    a = _stacked(mesh_device, a_shape, seed).to(torch.bfloat16)
    w = _stacked(mesh_device, w_shape, seed + 1, scale=w_shape[0] ** -0.5).to(torch.bfloat16)
    w = quantize_like_device(w, weight_dtype)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT)
    return a, w, ta, tw


ACCURACY_CASES = [
    # (mesh, a_shape, w_shape, cluster_axis, scatter_dim, num_links, weight_dtype)
    (LINE_1x4, (1, 1, 32, 32), (32, 128), 1, -1, 1, ttnn.bfloat16),  # single-tile slices
    (LINE_1x4, (1, 1, 128, 256), (256, 512), 1, -2, 2, ttnn.bfloat8_b),  # multi-tile, rows scattered
    (LINE_1x4, (1, 1, 640, 2048), (2048, 7168), 1, -1, 2, ttnn.bfloat8_b),  # non-square, Kimi o_proj
    (LINE_1x4, (1, 256, 512), (512, 384), 1, -2, 1, ttnn.bfloat16),  # rank 3
    (LINE_1x4, (128, 96), (96, 1024), 1, -1, 2, ttnn.bfloat8_b),  # rank 2
    (LINE_4x1, (1, 1, 640, 1536), (1536, 2048), 0, -1, 2, ttnn.bfloat8_b),  # mesh column
]


@pytest.mark.parametrize(
    "mesh_device,a_shape,w_shape,cluster_axis,scatter_dim,num_links,weight_dtype",
    ACCURACY_CASES,
    indirect=["mesh_device"],
)
def test_accuracy(mesh_device, a_shape, w_shape, cluster_axis, scatter_dim, num_links, weight_dtype):
    a, w, ta, tw = _inputs(mesh_device, a_shape, w_shape, weight_dtype, seed=42)
    out = matmul_reduce_scatter(ta, tw, cluster_axis=cluster_axis, scatter_dim=scatter_dim, num_links=num_links)
    expected = pytorch_matmul_reduce_scatter(a, w, cluster_axis, scatter_dim).float()
    rows, cols = tuple(mesh_device.shape)
    got = _per_device(out)
    pcc_t, rms_t = TOLERANCES[weight_dtype]
    for i, g in enumerate(got):
        e = expected[i // cols, i % cols]
        assert list(g.shape) == list(e.shape), (g.shape, e.shape)
        assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
        pcc, rms = _pcc_rms(g, e)
        assert pcc >= pcc_t and rms <= rms_t, f"device {i}: pcc {pcc:.6f} rms {rms:.5f}"


def _stock(ta, tw, mesh_device):
    cfg = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
    )
    part = ttnn.linear(ta, tw, dtype=ttnn.float32, compute_kernel_config=cfg)
    return ttnn.reduce_scatter(part, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)


EXACT_CASES = [
    ((1, 1, 640, 1792), (1792, 5632), 42),  # Mistral-5-Flash shared-expert down proj (perf focus)
    ((1, 1, 640, 640), (640, 5632), 42),  # GDP attention o_proj
    ((1, 1, 640, 1792), (1792, 5632), 7),
    ((1, 1, 640, 640), (640, 5632), 1234),
]


@pytest.mark.parametrize("mesh_device", [LINE_1x4], indirect=True)
@pytest.mark.parametrize("a_shape,w_shape,seed", EXACT_CASES)
def test_bit_exact_vs_stock(mesh_device, a_shape, w_shape, seed):
    _, _, ta, tw = _inputs(mesh_device, a_shape, w_shape, ttnn.bfloat8_b, seed)
    ref = _per_device(_stock(ta, tw, mesh_device))
    out32 = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Linear,
        num_links=2,
        compute_kernel_config=HIFI4,
        output_dtype=ttnn.float32,
    )
    assert out32.dtype == ttnn.float32
    for i, (g, r) in enumerate(zip(_per_device(out32), ref)):
        assert g.shape == r.shape
        diff = int((g.view(torch.int32) != r.view(torch.int32)).sum())
        assert diff == 0, f"fp32 output, device {i}: {diff} of {r.numel()} elements differ from stock"
    out16 = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Linear,
        num_links=2,
        compute_kernel_config=HIFI4,
    )
    ref16 = [r.to(torch.bfloat16) for r in ref]  # round-to-nearest-even, as ttnn.typecast
    for i, (g, r) in enumerate(zip(_per_device(out16), ref16)):
        diff = int((g.to(torch.bfloat16).view(torch.int16) != r.view(torch.int16)).sum())
        assert diff == 0, f"bf16 output, device {i}: {diff} of {r.numel()} elements differ from typecast(stock)"


@pytest.mark.parametrize("mesh_device", [LINE_1x4], indirect=True)
@pytest.mark.parametrize("scatter_dim", [-1, -2])
def test_each_partial_once(mesh_device, scatter_dim):
    """Device g holds A = 1 and W = 2^g / K: the sum must be exactly sum_g 2^g everywhere."""
    rows, cols = tuple(mesh_device.shape)
    M, K, N = 256, 128, 512
    a = torch.ones((rows, cols, 1, 1, M, K), dtype=torch.bfloat16)
    w = torch.stack([torch.stack([torch.full((K, N), 2.0**c / K) for c in range(cols)]) for _ in range(rows)])
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w.to(torch.bfloat16), mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=scatter_dim, num_links=2)
    want = float(sum(2.0**c for c in range(cols)))
    for i, g in enumerate(_per_device(out)):
        assert torch.all(g == want), f"device {i}: values {g.unique()[:8].tolist()} != {want}"
