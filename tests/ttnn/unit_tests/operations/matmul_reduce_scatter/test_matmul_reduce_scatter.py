# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter — the one production call kimi_k3_dense_ffn_down_packed4_ring.

Per chip p of a 1x4 ring (FABRIC_2D_TORUS_XY): A_p (1, 1, 2560, 8448) bf16, W_p (8448, 7168) bf8_b, both TILE DRAM
interleaved; out_p = (sum_g A_g @ W_g)[..., p * 1792:(p + 1) * 1792], bf16 TILE DRAM. cluster_axis=1, scatter_dim=-1,
Ring, num_links=2, HiFi2, fp32_dest_acc_en=True.

- test_random: distinct randn data per chip, PCC / relative RMS per device against the fp32 torch reference
  (helpers.TOLERANCES[bfloat8_b]); the worst device decides.
- test_exact_contributions: per-device constants and row / column encodings, so every element is an exact small
  integer: a dropped or doubled partial, a block on the wrong chip, or rows / columns out of place mismatch exactly.
- test_repeat_deterministic: the same call three times is bit-identical (no stale arrivals or counters across calls).

FROZEN after the design commit: fix the op, never this test.
"""

from __future__ import annotations

import pytest
import torch
import ttnn

from eval.golden_tests.matmul_reduce_scatter.helpers import (
    TOLERANCES, check_output, create_ttnn_input_tensor, pytorch_matmul_reduce_scatter, quantize_like_device,
)
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N = 2560, 8448, 7168
A_SHAPE, W_SHAPE = (1, 1, M, K), (K, N)
CLUSTER_AXIS, SCATTER_DIM = 1, -1
MESH = dict(mesh_shape=(1, 4), fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
COMPUTE = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)

pytestmark = pytest.mark.parametrize(
    "mesh_shape,fabric_config", [(MESH["mesh_shape"], MESH["fabric_config"])], ids=["ring1x4_torus_xy"]
)


def _call(mesh_device, a, w):
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=CLUSTER_AXIS,
        scatter_dim=SCATTER_DIM,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=COMPUTE,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return out, (ta, tw)


def _per_device(out, cols):
    for idx, t in enumerate(ttnn.get_device_tensors(out)):
        yield divmod(idx, cols), ttnn.to_torch(t).to(torch.float32)


def _random_inputs(mesh_device):
    rows, cols = tuple(mesh_device.shape)
    torch.manual_seed(42)
    a = torch.randn((rows, cols, *A_SHAPE), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, *W_SHAPE), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    return a, quantize_like_device(w, ttnn.bfloat8_b)


def test_random(mesh_shape, fabric_config, mesh_device):
    assert tuple(mesh_device.shape) == tuple(mesh_shape)
    a, w = _random_inputs(mesh_device)
    expected = pytorch_matmul_reduce_scatter(a, w, CLUSTER_AXIS, SCATTER_DIM)
    out, _ = _call(mesh_device, a, w)
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    pcc, rms = TOLERANCES[ttnn.bfloat8_b]
    check_output(out, expected, shape=[1, 1, M, N // 4], dtype=ttnn.bfloat16, weight_dtype=ttnn.bfloat8_b,
                 expected_layout=ttnn.TILE_LAYOUT, pcc_target=pcc, rms_target=rms)


def test_exact_contributions(mesh_shape, fabric_config, mesh_device):
    """A_g[m, k] = rank_g (1..4) for k < 32 and a one-hot at K column 32 + j(m), j(m) = (m // 32) % 16.
    W[k, n] = c(n) = 1 + (n // 32) % 3 + 4 * (n // (N / 4)) for k < 32 (block index and tile column encoded),
    W[32 + j, n] = 32 (j + 1). A chip's partial is 32 (rank_g c(n) + j(m) + 1); any partial sum over a subset S of
    chips is 32 (c sum_S rank + |S| (j + 1)) <= 32 * 214: exact in bf16 (the wire format), and W is exact in bf8_b
    (constant along every 16-element row group). Each chip's rank must appear exactly once in the final sum."""
    rows, cols = tuple(mesh_device.shape)
    a = torch.zeros((rows, cols, *A_SHAPE), dtype=torch.float32)
    ranks = torch.arange(1, rows * cols + 1, dtype=torch.float32).reshape(rows, cols, 1, 1, 1, 1)
    a[..., :32] = ranks
    m = torch.arange(M)
    a[..., m, 32 + (m // 32) % 16] = 1.0
    a = a.to(torch.bfloat16)
    n = torch.arange(N)
    c_n = 1 + (n // 32) % 3 + 4 * (n // (N // 4))
    w1 = torch.zeros(W_SHAPE, dtype=torch.float32)
    w1[:32, :] = c_n.to(torch.float32).reshape(1, N)
    w1[32:48, :] = (32.0 * torch.arange(1, 17, dtype=torch.float32)).reshape(16, 1)
    w = w1.reshape(1, 1, *W_SHAPE).expand(rows, cols, *W_SHAPE).contiguous().to(torch.bfloat16)
    assert torch.equal(quantize_like_device(w[:1, :1], ttnn.bfloat8_b).float(), w[:1, :1].float())
    expected = pytorch_matmul_reduce_scatter(a, w, CLUSTER_AXIS, SCATTER_DIM)
    out, _ = _call(mesh_device, a, w)
    for (r, c), actual in _per_device(out, cols):
        assert list(actual.shape) == [1, 1, M, N // 4]
        bad = (actual != expected[r, c].float()).sum().item()
        assert bad == 0, f"device ({r},{c}): {bad}/{actual.numel()} elements differ from the exact group sum"


def test_repeat_deterministic(mesh_shape, fabric_config, mesh_device):
    a, w = _random_inputs(mesh_device)
    cols = tuple(mesh_device.shape)[1]
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)

    def call():
        return matmul_reduce_scatter(ta, tw, cluster_axis=CLUSTER_AXIS, scatter_dim=SCATTER_DIM,
                                     topology=ttnn.Topology.Ring, num_links=2, compute_kernel_config=COMPUTE)

    first = dict(_per_device(call(), cols))
    outs = [call() for _ in range(3)]  # back to back, no host sync in between
    for out in outs:
        for rc, actual in _per_device(out, cols):
            assert torch.equal(actual, first[rc]), f"device {rc}: output differs between identical calls"
