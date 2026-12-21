# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter: the one production call of this run, glm53_dense_ffn_down_packed2.

Per chip p of a 1x4 Blackhole ring (FABRIC_2D_TORUS_XY, production router payload): A_p (1, 1, 1280, 3072) bf16,
W_p (3072, 6144) bf8_b, both TILE DRAM interleaved with distinct data per chip. Chip p receives columns
[1536 p, 1536 (p + 1)) of sum_g A_g @ W_g as a (1, 1, 1280, 1536) bf16 TILE DRAM tensor. The call pins
cluster_axis=1, scatter_dim=-1, topology=Ring, num_links=2, HiFi2 with fp32_dest_acc_en=True.

The run has exactly one case (INPUTS is empty), so every check below is on this shape:
  - test_random:      per-device randn (W scaled by K^-1/2), every chip within the golden tolerance (PCC, rel RMS)
  - test_constants:   per-device constants: every chip's partial counted exactly once, in the right block (exact)
  - test_repeat:      repeated calls (fence, counters and flags re-armed) are bit-identical; new inputs are used
Frozen after the design commit: fix the op, never this file.
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N = 1280, 3072, 6144
G = 4
A_SHAPE = (1, 1, M, K)
W_SHAPE = (K, N)
OUT_SHAPE = (1, 1, M, N // G)

PLACEMENT = dict(mesh_shape=[(1, 4)], fabric_config=[ttnn.FabricConfig.FABRIC_2D_TORUS_XY])


def _config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _call(a, w):
    return matmul_reduce_scatter(
        a,
        w,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=_config(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _reference(a_stacked, w_stacked):
    """Pure torch: fp32 partials, summed over the ring (mesh axis 1), chip p keeps column block p."""
    partial = torch.matmul(a_stacked.float(), w_stacked.float().reshape(1, G, 1, 1, K, N))
    total = partial.sum(dim=1)  # (1, 1, 1, M, N)
    return [torch.chunk(total[0], G, dim=-1)[p] for p in range(G)]  # each (1, 1, M, N/G)


def _to_mesh(a_stacked, w_stacked, mesh_device):
    a = create_ttnn_input_tensor(a_stacked, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    w = create_ttnn_input_tensor(w_stacked, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return a, w


def _per_device(out):
    devs = ttnn.get_device_tensors(out)
    assert len(devs) == G
    got = []
    for t in devs:
        assert tuple(t.shape) == OUT_SHAPE, tuple(t.shape)
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT
        mc = t.memory_config()
        assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        got.append(ttnn.to_torch(t).float())
    return got


def _pcc(x, y):
    x, y = x.flatten().double(), y.flatten().double()
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()))


def _rel_rms(x, y):
    return float((x.double() - y.double()).pow(2).mean().sqrt() / y.double().pow(2).mean().sqrt())


def _random_inputs(seed):
    torch.manual_seed(seed)
    a = torch.randn((1, G, *A_SHAPE), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((1, G, *W_SHAPE), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    return a, quantize_like_device(w, ttnn.bfloat8_b)


@pytest.mark.parametrize("mesh_shape", PLACEMENT["mesh_shape"])
@pytest.mark.parametrize("fabric_config", PLACEMENT["fabric_config"])
def test_random(mesh_device, mesh_shape, fabric_config):
    a_s, w_s = _random_inputs(42)
    a, w = _to_mesh(a_s, w_s, mesh_device)
    want = _reference(a_s, w_s)
    got = _per_device(_call(a, w))
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for p in range(G):
        pcc, rms = _pcc(got[p], want[p]), _rel_rms(got[p], want[p])
        assert pcc >= pcc_min and rms <= rms_max, f"chip {p}: pcc {pcc:.6f} (>= {pcc_min}), rel rms {rms:.5f} (<= {rms_max})"


@pytest.mark.parametrize("mesh_shape", PLACEMENT["mesh_shape"])
@pytest.mark.parametrize("fabric_config", PLACEMENT["fabric_config"])
def test_constants(mesh_device, mesh_shape, fabric_config):
    """A_p = 1, W_p[:, n] = 2^(p - 12) (1 + n // (N/G)): partial p of block b is 0.75 * 2^p * (1 + b), every
    value exact in bf16 / bf8_b. Chip q must hold 0.75 * 15 * (1 + q) everywhere: a missing or doubled chip
    partial changes the 15, a wrong block changes the (1 + q)."""
    a_s = torch.ones((1, G, *A_SHAPE), dtype=torch.bfloat16)
    block = 1.0 + (torch.arange(N) // (N // G)).float()
    w_s = torch.stack([(2.0 ** (p - 12)) * block.expand(K, N) for p in range(G)]).reshape(1, G, K, N)
    w_s = w_s.to(torch.bfloat16)
    a, w = _to_mesh(a_s, w_s, mesh_device)
    got = _per_device(_call(a, w))
    for q in range(G):
        want = 0.75 * 15 * (1 + q)
        bad = (got[q] != want).sum().item()
        assert bad == 0, (
            f"chip {q}: {bad} of {got[q].numel()} values differ from {want}; "
            f"distinct values {torch.unique(got[q])[:8].tolist()}"
        )


@pytest.mark.parametrize("mesh_shape", PLACEMENT["mesh_shape"])
@pytest.mark.parametrize("fabric_config", PLACEMENT["fabric_config"])
def test_repeat(mesh_device, mesh_shape, fabric_config):
    a_s, w_s = _random_inputs(7)
    a, w = _to_mesh(a_s, w_s, mesh_device)
    first = _per_device(_call(a, w))
    for _ in range(3):
        again = _per_device(_call(a, w))
        for p in range(G):
            assert torch.equal(again[p], first[p]), f"chip {p}: a repeated call is not bit-identical"
    # New inputs at new addresses: the op must read them, not a cached copy.
    a2_s, w2_s = _random_inputs(8)
    a2, w2 = _to_mesh(a2_s, w2_s, mesh_device)
    want = _reference(a2_s, w2_s)
    got = _per_device(_call(a2, w2))
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for p in range(G):
        pcc, rms = _pcc(got[p], want[p]), _rel_rms(got[p], want[p])
        assert pcc >= pcc_min and rms <= rms_max, f"chip {p}: pcc {pcc:.6f}, rel rms {rms:.5f}"
