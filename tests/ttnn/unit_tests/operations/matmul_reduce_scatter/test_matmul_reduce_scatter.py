# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production call, glm53_dense_ffn_down.

Per chip p of a 1x4 Blackhole ring: A_p (1, 1, 640, 3072) bf16, W_p (3072, 6144) bf8_b, both TILE DRAM interleaved;
out_p = (sum_g A_g @ W_g)[..., 1536 p : 1536 (p + 1)], bf16 TILE DRAM interleaved. Ring, cluster_axis=1, num_links=2,
HiFi2 + fp32_dest_acc_en.
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, pytorch_matmul_reduce_scatter
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N = 640, 3072, 6144
MESH = pytest.mark.parametrize(
    "mesh_shape, fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)], ids=["1x4_torus_xy"]
)


def _config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _run(mesh_device, a, w):
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=_config(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return ta, tw, out


def _per_device(out, mesh_device):
    """[(r, c) -> torch tensor] of the op's per-device output, checking shape / dtype / layout / placement."""
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    rows, cols = tuple(mesh_device.shape)
    shards = ttnn.get_device_tensors(out)
    result = {}
    for i, t in enumerate(shards):
        got = ttnn.to_torch(t)
        assert tuple(got.shape) == (1, 1, M, N // cols), tuple(got.shape)
        result[(i // cols, i % cols)] = got.float()
    return result


def _pcc_rms(got, want):
    got, want = got.flatten().double(), want.flatten().double()
    pcc = torch.corrcoef(torch.stack([got, want]))[0, 1].item()
    rms = (torch.sqrt(torch.mean((got - want) ** 2)) / torch.sqrt(torch.mean(want**2))).item()
    return pcc, rms


def _randn_case(mesh_device, seed):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    a = torch.randn((rows, cols, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    w = quantize_like_device(w, ttnn.bfloat8_b)
    return a, w


def _check_close(out, a, w, mesh_device):
    expected = pytorch_matmul_reduce_scatter(a, w, cluster_axis=1, scatter_dim=-1).float()
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    got = _per_device(out, mesh_device)
    for (r, c), t in got.items():
        pcc, rms = _pcc_rms(t, expected[r, c])
        assert pcc >= pcc_min and rms <= rms_max, f"device ({r},{c}): pcc {pcc:.6f} rel_rms {rms:.5f}"
    return got


@MESH
def test_glm53_dense_ffn_down(mesh_device, mesh_shape, fabric_config):
    """The production call on randn data: every chip's quarter within the bf8_b tolerance (PCC and relative RMS)."""
    a, w = _randn_case(mesh_device, 42)
    _, _, out = _run(mesh_device, a, w)
    _check_close(out, a, w, mesh_device)


@MESH
def test_every_partial_exactly_once(mesh_device, mesh_shape, fabric_config):
    """Per-device constants: A_g = row factor r(m) in {1, 2}, W_g = c_g * col factor f(n) * 2^-12 with c_g = 1, 2, 4, 8.
    Every partial and every sum is exact in bf16, so the output must equal 0.75 * r * f * (1 + 2 + 4 + 8) exactly:
    a missing, doubled or misplaced partial changes it."""
    rows, cols = tuple(mesh_device.shape)
    r_fac = 1.0 + ((torch.arange(M) // 32) % 2).float()  # by tile-row
    f_fac = 1.0 + ((torch.arange(N) // 32) % 4).float()  # by tile-column
    a = torch.empty((rows, cols, 1, 1, M, K))
    w = torch.empty((rows, cols, K, N))
    c_g = [1.0, 2.0, 4.0, 8.0]
    for r in range(rows):
        for c in range(cols):
            a[r, c] = r_fac[:, None].expand(M, K)
            w[r, c] = (c_g[c] * 2.0**-12) * f_fac[None, :].expand(K, N)
    a, w = a.to(torch.bfloat16), w.to(torch.bfloat16)
    _, _, out = _run(mesh_device, a, w)
    got = _per_device(out, mesh_device)
    total = 0.75 * sum(c_g)
    for (r, c), t in got.items():
        want = total * r_fac[:, None] * f_fac[None, c * (N // cols) : (c + 1) * (N // cols)]
        diff = (t[0, 0] - want).abs()
        assert torch.equal(t[0, 0], want), f"device ({r},{c}): max |diff| {diff.max().item()} at {diff.argmax().item()}"


@MESH
def test_repeated_calls(mesh_device, mesh_shape, fabric_config):
    """Three calls on the same inputs: every call correct and bit-identical (counters and the ready fence re-arm)."""
    a, w = _randn_case(mesh_device, 7)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    outs = [
        matmul_reduce_scatter(
            ta,
            tw,
            cluster_axis=1,
            scatter_dim=-1,
            topology=ttnn.Topology.Ring,
            num_links=2,
            compute_kernel_config=_config(),
        )
        for _ in range(3)
    ]
    first = _check_close(outs[0], a, w, mesh_device)
    for out in outs[1:]:
        got = _per_device(out, mesh_device)
        for key, t in got.items():
            assert torch.equal(t, first[key]), f"device {key}: call differs from the first"
