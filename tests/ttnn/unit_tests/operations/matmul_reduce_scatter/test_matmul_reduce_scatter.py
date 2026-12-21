# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter: the production call mimo_v26_flash_mlp_down on the 1x4 ring.

Per chip p: A_p (1, 1, 640, 4096) bf16, W_p (4096, 4096) bf8b, both TILE DRAM interleaved; chip p receives rows
[160 p, 160 p + 160) of sum_g A_g @ W_g, bf16 TILE (1, 1, 160, 4096) in DRAM. Ring, cluster_axis=1, num_links=2,
HiFi4 + fp32_dest_acc_en, FABRIC_2D_TORUS_XY with the production 14 KiB + 64 B payload.

1. random data (PCC / relative RMS against the fp32 torch reference, the op's own tolerances);
2. per-device constants that make the sum exact: every chip's partial counted exactly once, and every row block
   landing on its owner;
3. repeated calls with fresh tensors (program-cache hit: every address patched).
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import check_per_device, create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 4096, 4096, 4
MESH = (1, 4)
FABRIC = ttnn.FabricConfig.FABRIC_2D_TORUS_XY
CASE = dict(mesh_shape=MESH, fabric_config=FABRIC)


def _config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)


def _reference(a, w):
    """a: (1, G, 1, 1, M, K), w: (1, G, K, N) stacked -> (1, G, 1, 1, M/G, N): chip p keeps row block p of the sum."""
    total = sum(a[0, g].float() @ w[0, g].float() for g in range(G))
    return torch.stack([torch.chunk(total, G, dim=-2)[p] for p in range(G)]).unsqueeze(0)


def _call(mesh_device, a, w):
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=-2,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=_config(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    return out


def _random_inputs(seed):
    torch.manual_seed(seed)
    a = torch.randn((1, G, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((1, G, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    return a, quantize_like_device(w, ttnn.bfloat8_b)


def _check(out, expected):
    pcc, rms = TOLERANCES[ttnn.bfloat8_b]
    check_per_device(out, expected, shape=[1, 1, M // G, N], dtype=ttnn.bfloat16, expected_layout=ttnn.TILE_LAYOUT,
                     pcc_target=pcc, rms_target=rms)


@pytest.mark.parametrize("mesh_shape,fabric_config", [(MESH, FABRIC)])
def test_matmul_reduce_scatter_random(mesh_device, mesh_shape, fabric_config):
    a, w = _random_inputs(42)
    _check(_call(mesh_device, a, w), _reference(a, w))


@pytest.mark.parametrize("mesh_shape,fabric_config", [(MESH, FABRIC)])
def test_matmul_reduce_scatter_exactly_once(mesh_device, mesh_shape, fabric_config):
    """Chip g's A rows of block r hold (r + 1) * 2^g / 64, its W holds 2^-12: chip p's output is exactly
    (p + 1) * 15 / 64 everywhere. A missing (or doubled) partial of chip g shifts it by (p + 1) * 2^g / 64, a
    block landing on the wrong chip changes the (p + 1) factor."""
    a = torch.zeros((1, G, 1, 1, M, K), dtype=torch.float32)
    for g in range(G):
        for r in range(G):
            a[0, g, 0, 0, r * (M // G):(r + 1) * (M // G), :] = (r + 1) * 2.0**g / 64
    w = torch.full((1, G, K, N), 2.0**-12, dtype=torch.float32)
    out = _call(mesh_device, a.to(torch.bfloat16), w.to(torch.bfloat16))
    for p, dev in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(dev).float()
        want = torch.full((1, 1, M // G, N), (p + 1) * 15 / 64)
        assert torch.equal(got, want), f"chip {p}: got values {torch.unique(got)[:8].tolist()}, want {(p + 1) * 15 / 64}"


@pytest.mark.parametrize("mesh_shape,fabric_config", [(MESH, FABRIC)])
def test_matmul_reduce_scatter_repeated(mesh_device, mesh_shape, fabric_config):
    """Three calls back to back with fresh inputs: the cached program must take every call's addresses."""
    for seed in (7, 8, 9):
        a, w = _random_inputs(seed)
        _check(_call(mesh_device, a, w), _reference(a, w))
