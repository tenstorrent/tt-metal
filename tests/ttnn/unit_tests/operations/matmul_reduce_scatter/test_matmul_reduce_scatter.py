# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production call, mimo_v26_flash_o_proj.

Per chip p of a 1x4 ring (cluster_axis=1): A_p (1, 1, 640, 2048) bf16, W_p (2048, 4096) bf8b, both TILE DRAM
interleaved, distinct per chip. P = sum_g A_g @ W_g; chip p returns rows [160p, 160(p+1)) of P, bf16 TILE DRAM.
Ring, num_links=2, HiFi4, fp32_dest_acc_en=True, FABRIC_2D_TORUS_XY with the production 14 KiB + 64 B payload.

* test_random: randn data, every chip checked on its own against the fp32 torch reference (PCC / relative RMS from
  eval/golden_tests/matmul_reduce_scatter/helpers.TOLERANCES for a bfloat8_b weight).
* test_device_constants: per-chip constants chosen so every value is exact; the output must equal the sum of every
  chip's partial exactly once, in the right block (a missed or doubled chip, or a wrong block, changes it).
* test_repeated_calls: three back-to-back calls with fresh data (fence and semaphore re-arm between calls).
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 2048, 4096, 4
MESH = (1, 4)
FABRIC = ttnn.FabricConfig.FABRIC_2D_TORUS_XY
PLACEMENT = dict(mesh_shape=[MESH], fabric_config=[FABRIC])


def _config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)


def _call(a, w):
    return matmul_reduce_scatter(
        a,
        w,
        cluster_axis=1,
        scatter_dim=-2,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=_config(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _reference(a_stacked, w_stacked):
    """(1, G, 1, 1, M/G, N): chip p's block of the fp32 group sum."""
    partial = torch.matmul(a_stacked.float(), w_stacked.float().reshape(1, G, 1, 1, K, N))
    total = partial.sum(dim=1)  # (1, 1, 1, M, N)
    return torch.stack([torch.chunk(total[0], G, dim=-2)[p] for p in range(G)]).unsqueeze(0)


def _device_outputs(out):
    assert list(out.shape) == [1, 1, M // G, N], out.shape
    assert out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    tensors = ttnn.get_device_tensors(out)
    assert len(tensors) == G
    return [ttnn.to_torch(t).float() for t in tensors]


def _pcc_rel_rms(actual, expected):
    a, e = actual.double().flatten(), expected.double().flatten()
    ac, ec = a - a.mean(), e - e.mean()
    pcc = ((ac * ec).sum() / (ac.norm() * ec.norm())).item()
    rms = ((a - e) ** 2).mean().sqrt().item() / max((e**2).mean().sqrt().item(), 1e-30)
    return pcc, rms


def _make_inputs(mesh_device, seed):
    torch.manual_seed(seed)
    a = torch.randn((1, G, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((1, G, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    w = quantize_like_device(w, ttnn.bfloat8_b)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return a, w, ta, tw


def _check_random(out, a, w):
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    expected = _reference(a, w)
    for p, actual in enumerate(_device_outputs(out)):
        assert torch.isfinite(actual).all(), f"chip {p}: non-finite output"
        pcc, rms = _pcc_rel_rms(actual, expected[0, p])
        assert pcc >= pcc_t and rms <= rms_t, f"chip {p}: pcc={pcc:.6f} (>= {pcc_t}) rel_rms={rms:.6f} (<= {rms_t})"


@pytest.mark.parametrize("mesh_shape,fabric_config", [(MESH, FABRIC)])
def test_random(mesh_device, mesh_shape, fabric_config):
    a, w, ta, tw = _make_inputs(mesh_device, seed=42)
    _check_random(_call(ta, tw), a, w)


@pytest.mark.parametrize("mesh_shape,fabric_config", [(MESH, FABRIC)])
def test_device_constants(mesh_device, mesh_shape, fabric_config):
    # A_g[m, k] = (m // 160 + 1): the row block's number; W_g[k, n] = 2^g * 2^-11 * (n // 1024 + 1).
    # Partial_g[m, n] = (m // 160 + 1) * 2^g * (n // 1024 + 1) exactly; the sum over g has the factor 1+2+4+8 = 15,
    # so chip p must read 15 * (p + 1) * (n // 1024 + 1) everywhere (<= 240, exact in bf16).
    rows = (torch.arange(M) // (M // G) + 1).float()
    cols = (torch.arange(N) // 1024 + 1).float()
    a = rows.view(1, 1, 1, 1, M, 1).expand(1, G, 1, 1, M, K).to(torch.bfloat16).contiguous()
    w = torch.stack([(2.0**g) * 2.0**-11 * cols.view(1, N).expand(K, N) for g in range(G)]).unsqueeze(0)
    w = w.to(torch.bfloat16).contiguous()
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    outs = _device_outputs(_call(ta, tw))
    for p, actual in enumerate(outs):
        want = (15.0 * (p + 1) * cols).view(1, 1, 1, N).expand(1, 1, M // G, N)
        bad = (actual != want).sum().item()
        assert bad == 0, (
            f"chip {p}: {bad} of {actual.numel()} values differ from the exact sum; "
            f"got {sorted(set(actual.flatten().tolist()))[:8]}, want {sorted(set(want.flatten().tolist()))}"
        )


@pytest.mark.parametrize("mesh_shape,fabric_config", [(MESH, FABRIC)])
def test_repeated_calls(mesh_device, mesh_shape, fabric_config):
    for i in range(3):
        a, w, ta, tw = _make_inputs(mesh_device, seed=100 + i)
        _check_random(_call(ta, tw), a, w)
