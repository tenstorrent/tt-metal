# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter: the one production call this run supports, glm53_o_proj.

Per chip p of a 1x4 Blackhole ring (FABRIC_2D_TORUS_XY): A_p (1, 1, 640, 4096) bf8b, W_p (4096, 6144) bf8b; chip p
gets columns [1536 p, 1536 (p + 1)) of sum_g A_g @ W_g, bf16 TILE in DRAM. Ring, cluster_axis 1, num_links 2,
HiFi2 + fp32 DEST.

- test_randn: randn data, PCC / relative RMS against the fp32 torch reference (helpers.TOLERANCES[bfloat8_b]).
- test_device_constants: per-device constants that make every chip's contribution a distinct power of two, every
  value exact in bf8b / bf16 / fp32, so the result is compared exactly: a missing or doubled partial, or a block
  written to the wrong chip or columns, changes the value.
- test_repeated_calls: three calls in a row with different data (the per-call fence and the counter re-arm).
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
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 4096, 6144, 4
MESH = pytest.mark.parametrize(
    "mesh_shape,fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)], ids=["1x4_torus_xy"]
)


def _call(mesh_device, a_stacked, w_stacked):
    ta = create_ttnn_input_tensor(a_stacked, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w_stacked, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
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
    assert list(out.shape) == [1, 1, M, N // G], out.shape
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    return [ttnn.to_torch(t).to(torch.float32).reshape(M, N // G) for t in ttnn.get_device_tensors(out)]


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def _rel_rms(got, exp):
    return float(((got - exp).double().pow(2).mean().sqrt()) / exp.double().pow(2).mean().sqrt())


def _randn_inputs(seed):
    torch.manual_seed(seed)
    a = torch.randn((1, G, 1, 1, M, K)).reshape(1, G, 1, 1, M, K).to(torch.bfloat16)
    w = (torch.randn((1, G, K, N)) * K**-0.5).to(torch.bfloat16)
    a = quantize_like_device(a, ttnn.bfloat8_b)
    w = quantize_like_device(w, ttnn.bfloat8_b)
    return a, w


def _check_randn(outs, a, w):
    expected = pytorch_matmul_reduce_scatter(a.float(), w.float(), 1, -1)  # (1, G, 1, 1, M, N/G)
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for p, got in enumerate(outs):
        exp = expected[0, p].reshape(M, N // G).float()
        pcc, rms = _pcc(got, exp), _rel_rms(got, exp)
        assert pcc >= pcc_min and rms <= rms_max, f"chip {p}: pcc {pcc:.6f} (>= {pcc_min}), rel rms {rms:.5f} (<= {rms_max})"


@MESH
def test_randn(mesh_device, mesh_shape, fabric_config):
    a, w = _randn_inputs(42)
    _check_randn(_call(mesh_device, a, w), a, w)


@MESH
def test_device_constants(mesh_device, mesh_shape, fabric_config):
    # A_p[m, k] = g(m) in {1, 2} by tile row; W_p[k, n] = 2^(p - 12) f(n), f in 1..8 by tile column. Partial p is
    # 2^p g(m) f(n) exactly (4096 equal terms), the sum 15 g(m) f(n) <= 240: exact in bf16, and any chip counted
    # zero or two times, or any column block misplaced, changes it.
    g = ((torch.arange(M) // 32) % 2 + 1).float()
    f = ((torch.arange(N) // 32) % 8 + 1).float()
    a = torch.stack([g.view(M, 1).expand(M, K) for _ in range(G)]).reshape(1, G, 1, 1, M, K).to(torch.bfloat16)
    w = torch.stack([(2.0 ** (p - 12)) * f.view(1, N).expand(K, N) for p in range(G)]).reshape(1, G, K, N)
    w = w.to(torch.bfloat16)
    outs = _call(mesh_device, a, w)
    full = 15.0 * g.view(M, 1) * f.view(1, N)
    for p, got in enumerate(outs):
        exp = full[:, p * (N // G) : (p + 1) * (N // G)]
        bad = (got != exp).sum().item()
        assert bad == 0, (
            f"chip {p}: {bad} mismatching values; first got {got[got != exp][:4].tolist()} "
            f"expected {exp[got != exp][:4].tolist()}"
        )


@MESH
def test_repeated_calls(mesh_device, mesh_shape, fabric_config):
    for seed in (7, 8, 9):
        a, w = _randn_inputs(seed)
        _check_randn(_call(mesh_device, a, w), a, w)
