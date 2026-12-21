# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production call, deepseek_v3_o_proj:
per chip A (1, 1, 640, 4096) bf8b and W (4096, 7168) bf8b on a 1x4 Blackhole ring (FABRIC_2D_TORUS_XY),
cluster_axis=1, scatter_dim=-1, Ring, num_links=2, HiFi2 + fp32 DEST, bf16 DRAM output (1, 1, 640, 1792).

The run's scope is this single case (task prompt: "Use the same case for acceptance, verification and
optimization"), so the shapes do not vary; the data patterns do:
  - random data (golden-suite recipe), PCC / relative RMS against helpers.TOLERANCES[bfloat8_b];
  - per-device constants (chip p contributes 2^p): every partial summed exactly once, bit-exact;
  - a row / column pattern on top of the constants: every col-pair lands on the right chip and column, bit-exact;
  - repeated calls with new inputs and outputs (program cache hit, patched addresses): each matches its reference,
    and identical calls are bit-identical;
  - refusals outside SUPPORTED.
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
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 4096, 7168, 4
A_SHAPE, W_SHAPE = (1, 1, M, K), (K, N)
OUT_SHAPE = [1, 1, M, N // G]

MESH = [pytest.param((1, 4), id="1x4")]
FABRIC = [pytest.param(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, id="torus_xy")]


def _config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _call(mesh_device, a_stacked, w_stacked):
    ta = create_ttnn_input_tensor(a_stacked, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w_stacked, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=_config(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _per_device(out):
    return [ttnn.to_torch(t).to(torch.float32) for t in ttnn.get_device_tensors(out)]


def _random_inputs(mesh_device, seed):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    a = torch.randn((rows, cols, *A_SHAPE), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, *W_SHAPE), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    return quantize_like_device(a, ttnn.bfloat8_b), quantize_like_device(w, ttnn.bfloat8_b)


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_random(mesh_shape, fabric_config, mesh_device):
    """Random data per chip: every chip's quarter within the bf8b-weight tolerance (the worst chip decides)."""
    assert tuple(mesh_device.shape) == mesh_shape
    a, w = _random_inputs(mesh_device, seed=42)
    expected = pytorch_matmul_reduce_scatter(a, w, 1, -1)
    out = _call(mesh_device, a, w)
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    check_output(out, expected, shape=OUT_SHAPE, dtype=ttnn.bfloat16, weight_dtype=ttnn.bfloat8_b,
                 expected_layout=ttnn.TILE_LAYOUT)
    pcc, rms = TOLERANCES[ttnn.bfloat8_b]
    assert pcc == 0.998 and rms == 0.03  # the original thresholds


def _constant_inputs(mesh_device):
    """A = 1 on K columns 0..31 (0 elsewhere); W on chip p = 2^p * v(n) on K rows 0..31, v(n) = 1 + (n // 2) % 8,
    times a(m) = 1 + (m // 2) % 2 folded into A. Every output element is 32 * 15 * v(n) * a(m) <= 7680: exact in
    bf16, and a missing / doubled chip (any subset sum of 1, 2, 4, 8 other than 15) or a col-pair or row-pair on the
    wrong place changes it."""
    rows, cols = tuple(mesh_device.shape)
    a = torch.zeros((rows, cols, *A_SHAPE), dtype=torch.float32)
    am = 1.0 + (torch.arange(M) // 2 % 2).to(torch.float32)
    a[..., :, :32] = am.reshape(M, 1)
    w = torch.zeros((rows, cols, *W_SHAPE), dtype=torch.float32)
    vn = 1.0 + (torch.arange(N) // 2 % 8).to(torch.float32)
    for c in range(cols):
        w[:, c, :32, :] = (2.0**c) * vn
    return a.to(torch.bfloat16), w.to(torch.bfloat16)


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_per_device_constants(mesh_shape, fabric_config, mesh_device):
    """Every chip's partial is in the sum exactly once and every tile is where it belongs: bit-exact."""
    a, w = _constant_inputs(mesh_device)
    assert torch.equal(quantize_like_device(a, ttnn.bfloat8_b), a)
    assert torch.equal(quantize_like_device(w, ttnn.bfloat8_b), w)
    expected = pytorch_matmul_reduce_scatter(a, w, 1, -1).to(torch.float32)
    for c, actual in enumerate(_per_device(_call(mesh_device, a, w))):
        assert list(actual.shape) == OUT_SHAPE
        bad = (actual != expected[0, c]).sum().item()
        if bad:
            diff = (actual - expected[0, c]).abs().reshape(M // 32, 32, -1, 32).amax(dim=(1, 3))
            tiles = [tuple(x) for x in torch.nonzero(diff).tolist()[:8]]
            raise AssertionError(f"chip {c}: {bad}/{actual.numel()} elements differ; first wrong tiles {tiles}")


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_repeated_calls(mesh_shape, fabric_config, mesh_device):
    """Calls with new inputs and new outputs reuse the cached program with patched addresses; each matches its own
    reference, and an identical call is bit-identical (no stale landing data or counters between calls)."""
    a1, w1 = _random_inputs(mesh_device, seed=7)
    a2, w2 = _random_inputs(mesh_device, seed=8)
    first = _per_device(_call(mesh_device, a1, w1))
    second = _call(mesh_device, a2, w2)
    check_output(second, pytorch_matmul_reduce_scatter(a2, w2, 1, -1), shape=OUT_SHAPE, dtype=ttnn.bfloat16,
                 weight_dtype=ttnn.bfloat8_b, expected_layout=ttnn.TILE_LAYOUT)
    for _ in range(2):
        again = _per_device(_call(mesh_device, a1, w1))
        for c, (x, y) in enumerate(zip(first, again)):
            assert torch.equal(x, y), f"chip {c}: output differs between identical calls"


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_refuses_outside_supported(mesh_shape, fabric_config, mesh_device):
    """Cells outside SUPPORTED are support refusals, raised before any device work."""
    rows, cols = tuple(mesh_device.shape)
    a = torch.zeros((rows, cols, *A_SHAPE), dtype=torch.bfloat16)
    w = torch.zeros((rows, cols, *W_SHAPE), dtype=torch.bfloat16)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    for kwargs in (
        dict(scatter_dim=-2, topology=ttnn.Topology.Ring, num_links=2),
        dict(scatter_dim=-1, topology=ttnn.Topology.Linear, num_links=2),
        dict(scatter_dim=-1, topology=ttnn.Topology.Ring, num_links=1),
    ):
        with pytest.raises(UnsupportedAxisValue):
            matmul_reduce_scatter(ta, tw, cluster_axis=1, **kwargs)
