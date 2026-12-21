# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on the one production call it supports, kimi_k27_dflash_fc:
per chip A (1, 1, 640, 1792) bf16, W (1792, 7168) bf8b, a 1x4 ring (cluster_axis 1), scatter_dim -1, Ring,
2 links, HiFi2 + fp32 DEST, output (1, 1, 640, 1792) bf16 DRAM interleaved, FABRIC_2D_TORUS_XY.

- test_dflash_fc_randn: distinct randn data per chip against the fp32 torch reference, PCC and relative RMS
  from helpers.TOLERANCES (worst chip decides), called twice with fresh data (program cache, counters re-armed).
- test_dflash_fc_device_constants: per-chip constants A_g = 2^g / 1024 and W_g[k, n] = 2^((n // 32) % 4): every
  value on the way is exact in bf16 / bf8b, so each chip's output must equal 1792 * 15 / 1024 * 2^((n // 32) % 4)
  exactly; a missing or doubled contribution of chip g shifts it by 1792 * 2^g / 1024 * ..., a wrong column
  block changes the power of two pattern.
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

M, K, N = 640, 1792, 7168
A_SHAPE, W_SHAPE = (1, 1, M, K), (K, N)
PIN = dict(mesh_shape=(1, 4), fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)
CALL = dict(
    cluster_axis=1,
    scatter_dim=-1,
    topology=ttnn.Topology.Ring,
    num_links=2,
    compute_kernel_config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True),
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)


def _run(mesh_device, a, w):
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(ta, tw, **CALL)
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    return out


@pytest.mark.parametrize("mesh_shape,fabric_config", [(PIN["mesh_shape"], PIN["fabric_config"])])
def test_dflash_fc_randn(mesh_device, mesh_shape, fabric_config):
    torch.manual_seed(42)
    rows, cols = tuple(mesh_device.shape)
    assert (rows, cols) == mesh_shape
    for call in range(2):
        a = torch.randn((rows, cols, *A_SHAPE), dtype=torch.float32).to(torch.bfloat16)
        w = (torch.randn((rows, cols, *W_SHAPE), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
        w = quantize_like_device(w, ttnn.bfloat8_b)
        expected = pytorch_matmul_reduce_scatter(a, w, 1, -1)
        out = _run(mesh_device, a, w)
        check_output(out, expected, shape=[1, 1, M, N // cols], dtype=ttnn.bfloat16, weight_dtype=ttnn.bfloat8_b,
                     expected_layout=ttnn.TILE_LAYOUT)
    pcc, rms = TOLERANCES[ttnn.bfloat8_b]
    assert pcc >= 0.998 and rms <= 0.03  # the original thresholds, unchanged


@pytest.mark.parametrize("mesh_shape,fabric_config", [(PIN["mesh_shape"], PIN["fabric_config"])])
def test_dflash_fc_device_constants(mesh_device, mesh_shape, fabric_config):
    rows, cols = tuple(mesh_device.shape)
    a = torch.empty((rows, cols, *A_SHAPE), dtype=torch.bfloat16)
    w = torch.empty((rows, cols, *W_SHAPE), dtype=torch.bfloat16)
    pattern = 2.0 ** ((torch.arange(N) // 32) % 4)  # per output column tile: 1, 2, 4, 8
    for r in range(rows):
        for c in range(cols):
            a[r, c] = 2.0**c / 1024
            w[r, c] = pattern.expand(K, N)
    out = _run(mesh_device, a, w)
    for idx, dev in enumerate(ttnn.get_device_tensors(out)):
        r, p = divmod(idx, cols)
        got = ttnn.to_torch(dev).to(torch.float64)
        cols_p = slice(p * N // cols, (p + 1) * N // cols)
        want = (K * sum(2.0**g for g in range(cols)) / 1024 * pattern[cols_p].to(torch.float64)).expand(1, 1, M, -1)
        bad = (got != want).sum().item()
        assert bad == 0, (
            f"chip ({r},{p}): {bad} of {got.numel()} values differ; first got "
            f"{got.flatten()[(got != want).flatten().nonzero()[0]].item()} want "
            f"{want.flatten()[(got != want).flatten().nonzero()[0]].item()}"
        )
