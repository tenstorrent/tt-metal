# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production case, kimi_k31_q_a_proj_rows.

Per chip p of a 1x4 Blackhole ring (FABRIC_2D_TORUS_XY): A_p (1, 1, 640, 1792) bf16, W_p (1792, 1536) bf8b, both
TILE DRAM interleaved with distinct data per chip; chip p receives rows [160 p, 160 (p+1)) of sum_g A_g @ W_g as a
(1, 1, 160, 1536) bf16 TILE tensor in L1 (interleaved). cluster_axis=1, Ring, num_links=2, HiFi2 + fp32 DEST.

Frozen once committed: fix the op, never this test.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.matmul_reduce_scatter.helpers import (
    TOLERANCES,
    check_output,
    create_ttnn_input_tensor,
    pytorch_matmul_reduce_scatter,
    quantize_like_device,
)
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 1792, 1536, 4
MESH = pytest.mark.parametrize("mesh_shape", [(1, 4)])
FABRIC = pytest.mark.parametrize("fabric_config", [ttnn.FabricConfig.FABRIC_2D_TORUS_XY])
CONFIG = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _call(a, w):
    return matmul_reduce_scatter(
        a,
        w,
        cluster_axis=1,
        scatter_dim=-2,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=CONFIG,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )


def _inputs(mesh_device, a_stacked, w_stacked):
    a_stacked = quantize_like_device(a_stacked, ttnn.bfloat16)
    w_stacked = quantize_like_device(w_stacked, ttnn.bfloat8_b)
    ta = create_ttnn_input_tensor(a_stacked, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w_stacked, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return a_stacked, w_stacked, ta, tw


def _check(out, expected, mesh_device):
    assert out.memory_config().buffer_type == ttnn.BufferType.L1
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    pcc, rms = TOLERANCES[ttnn.bfloat8_b]
    check_output(
        out,
        expected,
        shape=[1, 1, M // G, N],
        dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        expected_layout=ttnn.TILE_LAYOUT,
        pcc_target=pcc,
        rms_target=rms,
    )


@MESH
@FABRIC
@pytest.mark.parametrize("seed", [42, 1234])
def test_matmul_reduce_scatter_random(mesh_device, mesh_shape, fabric_config, seed):
    """Distinct randn data per chip (W scaled by K^-1/2 so every partial is unit scale)."""
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    a = torch.randn((rows, cols, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    a, w, ta, tw = _inputs(mesh_device, a, w)
    expected = pytorch_matmul_reduce_scatter(a, w, 1, -2)
    _check(_call(ta, tw), expected, mesh_device)


@MESH
@FABRIC
def test_matmul_reduce_scatter_each_partial_once(mesh_device, mesh_shape, fabric_config):
    """Per-device constants: A_p = 2^p * (1 + row block q); W_p = 2^-8 * (1 + column tile parity) on the first 256
    K rows, 0 below, so every column of W_p sums to a power of two.

    Every partial 2^p (1 + q) (1 or 2) and every relay sum is a small integer, exact in bf16; the group sum is
    15 (1 + q) (1 or 2). A missing or doubled partial, or a block delivered to the wrong chip, changes the bits.
    """
    rows, cols = tuple(mesh_device.shape)
    a = torch.zeros((rows, cols, 1, 1, M, K), dtype=torch.float32)
    w = torch.zeros((rows, cols, K, N), dtype=torch.float32)
    row_block = (torch.arange(M) // (M // G)).to(torch.float32)
    col_par = ((torch.arange(N) // 32) % 2).to(torch.float32)
    for r in range(rows):
        for c in range(cols):
            a[r, c, 0, 0] = (2.0**c) * (1.0 + row_block)[:, None].expand(M, K)
            w[r, c, :256] = (2.0**-8) * (1.0 + col_par)[None, :].expand(256, N)
    a, w = a.to(torch.bfloat16), w.to(torch.bfloat16)
    a, w, ta, tw = _inputs(mesh_device, a, w)
    expected = pytorch_matmul_reduce_scatter(a, w, 1, -2)
    out = _call(ta, tw)
    _check(out, expected, mesh_device)
    for idx, dev in enumerate(ttnn.get_device_tensors(out)):
        r, c = divmod(idx, cols)
        got = ttnn.to_torch(dev).to(torch.float32)
        want = expected[r, c].to(torch.float32)
        assert torch.equal(got, want), f"device ({r},{c}): max |diff| {float((got - want).abs().max())}"


@MESH
@FABRIC
def test_matmul_reduce_scatter_repeated_calls(mesh_device, mesh_shape, fabric_config):
    """Back-to-back calls with no host synchronization in between (program cache, the ready fence and the
    arrival counters re-arming), on fresh data each call."""
    rows, cols = tuple(mesh_device.shape)
    outs = []
    for i in range(3):
        torch.manual_seed(100 + i)
        a = torch.randn((rows, cols, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
        w = (torch.randn((rows, cols, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
        a, w, ta, tw = _inputs(mesh_device, a, w)
        outs.append((_call(ta, tw), pytorch_matmul_reduce_scatter(a, w, 1, -2)))
    for out, expected in outs:
        _check(out, expected, mesh_device)
