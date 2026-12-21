# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter: the production call kimi_k3_dense_ffn_down_ring.

Per chip p of a 1x4 ring (cluster_axis=1): A_p (1, 1, 640, 8448) bf16, W_p (8448, 7168) bf8b, distinct data per
chip; out_p = columns [p*1792, (p+1)*1792) of sum_g A_g @ W_g, bf16 TILE DRAM. Ring, scatter_dim=-1, num_links=2,
HiFi2 with fp32 DEST, FABRIC_2D_TORUS_XY with the production 14 KiB + 64 B payload (the shared mesh fixture).
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import check_per_device, create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N = 640, 8448, 7168
G = 4
CLUSTER_AXIS = 1
MESH = {"mesh_shape": [(1, 4)], "fabric_config": [ttnn.FabricConfig.FABRIC_2D_TORUS_XY]}
PCC, RMS = TOLERANCES[ttnn.bfloat8_b]


def _config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _reference(a, w):
    """Stacked (1, G, 1, 1, M, K) / (1, G, K, N) -> stacked (1, G, 1, 1, M, N/G): chip p keeps column block p."""
    total = sum(a[0, g].float() @ w[0, g].float() for g in range(G))
    return torch.stack([torch.chunk(total, G, dim=-1)[p] for p in range(G)]).unsqueeze(0)


def _run(mesh_device, a, w):
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = matmul_reduce_scatter(
        ta,
        tw,
        cluster_axis=CLUSTER_AXIS,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=_config(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    return out


def _randn_inputs(seed):
    torch.manual_seed(seed)
    a = torch.randn((1, G, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((1, G, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    return a, quantize_like_device(w, ttnn.bfloat8_b)


@pytest.mark.parametrize("mesh_shape", MESH["mesh_shape"])
@pytest.mark.parametrize("fabric_config", MESH["fabric_config"])
def test_matmul_reduce_scatter_randn(mesh_device, mesh_shape, fabric_config):
    a, w = _randn_inputs(42)
    out = _run(mesh_device, a, w)
    check_per_device(out, _reference(a, w), shape=[1, 1, M, N // G], dtype=ttnn.bfloat16,
                     expected_layout=ttnn.TILE_LAYOUT, pcc_target=PCC, rms_target=RMS)


@pytest.mark.parametrize("mesh_shape", MESH["mesh_shape"])
@pytest.mark.parametrize("fabric_config", MESH["fabric_config"])
def test_matmul_reduce_scatter_each_chip_once(mesh_device, mesh_shape, fabric_config):
    """Per-device constants: chip g contributes exactly 2^g * row(m) * col_g(n) (A nonzero only in K column 0), so a
    missing or duplicated partial, or a block landing at the wrong columns, changes the exact integer result. Every
    intermediate sum is an integer <= 240: exact in bf16, so the output must equal the reference bit for bit."""
    torch.manual_seed(42)
    a = torch.zeros((1, G, 1, 1, M, K), dtype=torch.float32)
    rows = 1.0 + (torch.arange(M) // 32 % 2).float()  # 1 or 2, alternating per tile row
    w = torch.randn((1, G, K, N), dtype=torch.float32) * K**-0.5
    for g in range(G):
        a[0, g, 0, 0, :, 0] = (2.0**g) * rows
        w[0, g, 0, :] = ((torch.arange(N) // 32 + g) % 8 + 1).float()  # 1..8, per tile column, chip-dependent
    a = a.to(torch.bfloat16)
    w = quantize_like_device(w.to(torch.bfloat16), ttnn.bfloat8_b)
    assert torch.equal(w[0, :, 0, :].float(), ((torch.arange(N) // 32).view(1, N) + torch.arange(G).view(G, 1)) % 8 + 1.0)
    out = _run(mesh_device, a, w)
    expected = _reference(a, w)
    for p, dev in enumerate(ttnn.get_device_tensors(out)):
        got = ttnn.to_torch(dev).float().reshape(M, N // G)
        want = expected[0, p].reshape(M, N // G)
        bad = (got != want).sum().item()
        assert bad == 0, f"chip {p}: {bad} mismatches; first got {got[got != want][:4].tolist()} want {want[got != want][:4].tolist()}"


@pytest.mark.parametrize("mesh_shape", MESH["mesh_shape"])
@pytest.mark.parametrize("fabric_config", MESH["fabric_config"])
def test_matmul_reduce_scatter_repeated_calls(mesh_device, mesh_shape, fabric_config):
    """Back-to-back calls with new inputs and new outputs (program-cache hits patch every address; the op's counters,
    mailboxes and ready fence must be back at their initial state after each call)."""
    inputs = [_randn_inputs(seed) for seed in (7, 8, 7)]
    outs = [_run(mesh_device, a, w) for a, w in inputs]
    for (a, w), out in zip(inputs, outs):
        check_per_device(out, _reference(a, w), shape=[1, 1, M, N // G], dtype=ttnn.bfloat16,
                         expected_layout=ttnn.TILE_LAYOUT, pcc_target=PCC, rms_target=RMS)
