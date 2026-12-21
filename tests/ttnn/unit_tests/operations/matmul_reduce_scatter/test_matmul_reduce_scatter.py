# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production call, deepseek_v3_q_a_proj:
per chip A (1, 1, 640, 1792) bf16, W (1792, 1536) bf8_b, a 1x4 ring along cluster_axis 1 opened with
FABRIC_2D_TORUS_XY (production payload), Ring, 2 links, scatter_dim -1, HiFi2 + fp32 DEST, DRAM output.

- random: distinct randn data per chip, checked per chip against the fp32 reference with the op's tolerances.
- constants: per-chip constants chosen so every partial, every relay sum and the output are exact in bf16 / bf8_b; the
  output of chip p must equal 420 * 2**p exactly. A missing, doubled or misplaced partial gives a different value.
- repeat: three calls with fresh tensors (new addresses) and a repeated call on the same tensors; the cross-chip
  counters must be re-armed by every call.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.matmul_reduce_scatter.helpers import (
    check_output,
    create_ttnn_input_tensor,
    pytorch_matmul_reduce_scatter,
    quantize_like_device,
)
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N = 640, 1792, 1536
CLUSTER_AXIS = 1
SCATTER_DIM = -1
MESH = [(1, 4)]
FABRIC = [ttnn.FabricConfig.FABRIC_2D_TORUS_XY]


def _config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _call(a, w):
    return matmul_reduce_scatter(
        a,
        w,
        cluster_axis=CLUSTER_AXIS,
        scatter_dim=SCATTER_DIM,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=_config(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _random_inputs(mesh_device, seed):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    a = torch.randn((rows, cols, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    w = quantize_like_device(w, ttnn.bfloat8_b)
    return a, w


def _to_device(mesh_device, a, w):
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ta, tw


def _per_chip(out):
    return [ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(out)]


def _check_random(mesh_device, out, a, w):
    expected = pytorch_matmul_reduce_scatter(a, w, CLUSTER_AXIS, SCATTER_DIM)
    rows, cols = tuple(mesh_device.shape)
    assert list(out.shape) == [1, 1, M, N // cols], out.shape
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    # Every chip scored on its own against helpers.TOLERANCES[bfloat8_b] (PCC >= 0.998, rel RMS <= 0.03); the worst
    # chip decides.
    check_output(
        out,
        expected,
        shape=[1, 1, M, N // cols],
        dtype=ttnn.bfloat16,
        weight_dtype=ttnn.bfloat8_b,
        expected_layout=ttnn.TILE_LAYOUT,
    )


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_random(mesh_device, mesh_shape, fabric_config):
    a, w = _random_inputs(mesh_device, 42)
    ta, tw = _to_device(mesh_device, a, w)
    out = _call(ta, tw)
    _check_random(mesh_device, out, a, w)


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_per_device_constants(mesh_device, mesh_shape, fabric_config):
    """A_g = 2**g everywhere; W[k, n] = 2**(n // (N/G)) / 64. Chip p's block: sum_g 2**g * K/64 * 2**p = 420 * 2**p,
    every intermediate (28 * subset sums of {1, 2, 4, 8}, times 2**p) exact in bf16."""
    rows, cols = tuple(mesh_device.shape)
    g = cols
    a = torch.empty((rows, cols, 1, 1, M, K), dtype=torch.bfloat16)
    for c in range(cols):
        a[:, c] = float(2**c)
    col_scale = torch.tensor([2.0 ** (n // (N // g)) / 64.0 for n in range(N)], dtype=torch.float32)
    w = col_scale.view(1, 1, 1, N).expand(rows, cols, K, N).to(torch.bfloat16).contiguous()
    ta, tw = _to_device(mesh_device, a, w)
    out = _call(ta, tw)
    got = _per_chip(out)
    total = sum(2**c for c in range(cols)) * K / 64.0
    for idx, actual in enumerate(got):
        r, c = divmod(idx, cols)
        want = total * 2**c
        bad = (actual != want).sum().item()
        assert bad == 0, (
            f"chip ({r},{c}): {bad} of {actual.numel()} values differ from {want}; "
            f"distinct values {torch.unique(actual)[:8].tolist()}"
        )


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_repeat(mesh_device, mesh_shape, fabric_config):
    for seed in (1, 2, 3):
        a, w = _random_inputs(mesh_device, seed)
        ta, tw = _to_device(mesh_device, a, w)
        out = _call(ta, tw)
        _check_random(mesh_device, out, a, w)
    out2 = _call(ta, tw)  # same tensors again (program cache hit, same addresses)
    _check_random(mesh_device, out2, a, w)
