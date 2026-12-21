# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production call, kimi_k31_qkv_a_rows.

Per chip p of a 1x4 ring (cluster_axis=1, Ring, 2 links, FABRIC_2D_TORUS_XY): A_p (1,1,640,1792) bf16 and
W_p (1792,2112) bf8_b, distinct per chip. P = sum_g A_g @ W_g; chip p gets rows 160p..160p+159 split at column 1536
into (1,1,160,1536) bf16 in L1 and (1,1,160,576) bf16 in DRAM. HiFi3, fp32_dest_acc_en.

- test_random: torch.randn data against a pure-torch fp32 reference, PCC and relative RMS per device
  (helpers.TOLERANCES[bfloat8_b]); the worst device decides.
- test_per_device_constants: A_g = 2^-8 and W_g = 2^g, so chip g's partial is exactly 7 * 2^g everywhere and the
  sum is exactly 105; a missing or doubled contribution of any chip changes every value (exact check).
- test_repeated_calls: three calls with fresh data through the program cache (addresses patched per call, global
  semaphores re-armed by the op itself).
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import check_per_device, create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, pytorch_matmul_reduce_scatter
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 1792, 2112, 4
SPLIT = 1536
CASE = pytest.mark.parametrize(
    "mesh_shape, fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)], ids=["ring1x4_torus_xy"]
)


def _config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True)


def _call(a, w):
    return matmul_reduce_scatter(
        a,
        w,
        cluster_axis=1,
        scatter_dim=-2,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=_config(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
        split_width=SPLIT,
        split_memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _inputs(mesh_device, a_stacked, w_stacked):
    a = create_ttnn_input_tensor(a_stacked, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    w = create_ttnn_input_tensor(w_stacked, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return a, w


def _check(out, expected):
    lo, hi = out
    pcc, rms = TOLERANCES[ttnn.bfloat8_b]
    assert lo.memory_config().buffer_type == ttnn.BufferType.L1
    assert hi.memory_config().buffer_type == ttnn.BufferType.DRAM
    check_per_device(lo, expected[..., :SPLIT], shape=[1, 1, M // G, SPLIT], dtype=ttnn.bfloat16,
                     expected_layout=ttnn.TILE_LAYOUT, pcc_target=pcc, rms_target=rms)
    check_per_device(hi, expected[..., SPLIT:], shape=[1, 1, M // G, N - SPLIT], dtype=ttnn.bfloat16,
                     expected_layout=ttnn.TILE_LAYOUT, pcc_target=pcc, rms_target=rms)


def _random(mesh_device, seed):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    a = torch.randn((rows, cols, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    w = quantize_like_device(w, ttnn.bfloat8_b)
    return a, w


@CASE
def test_random(mesh_device, mesh_shape, fabric_config):
    a_s, w_s = _random(mesh_device, 42)
    expected = pytorch_matmul_reduce_scatter(a_s, w_s, cluster_axis=1, scatter_dim=-2)
    a, w = _inputs(mesh_device, a_s, w_s)
    _check(_call(a, w), expected)


@CASE
def test_per_device_constants(mesh_device, mesh_shape, fabric_config):
    rows, cols = tuple(mesh_device.shape)
    a_s = torch.full((rows, cols, 1, 1, M, K), 2.0**-8, dtype=torch.bfloat16)
    w_s = torch.stack(
        [torch.stack([torch.full((K, N), 2.0**g, dtype=torch.bfloat16) for g in range(cols)]) for _ in range(rows)]
    )
    a, w = _inputs(mesh_device, a_s, w_s)
    lo, hi = _call(a, w)
    want = float(sum(7 * 2**g for g in range(cols)))  # 105: every chip's partial exactly once
    for name, t, width in (("lo", lo, SPLIT), ("hi", hi, N - SPLIT)):
        for idx, dev in enumerate(ttnn.get_device_tensors(t)):
            got = ttnn.to_torch(dev).to(torch.float32)
            assert list(got.shape) == [1, 1, M // G, width], f"{name} device {idx}: shape {list(got.shape)}"
            bad = (got != want).sum().item()
            assert bad == 0, (
                f"{name} device {idx}: {bad} values differ from {want} (unique {torch.unique(got)[:8].tolist()})"
            )


@CASE
def test_repeated_calls(mesh_device, mesh_shape, fabric_config):
    for seed in (1, 2, 3):
        a_s, w_s = _random(mesh_device, seed)
        expected = pytorch_matmul_reduce_scatter(a_s, w_s, cluster_axis=1, scatter_dim=-2)
        a, w = _inputs(mesh_device, a_s, w_s)
        _check(_call(a, w), expected)
