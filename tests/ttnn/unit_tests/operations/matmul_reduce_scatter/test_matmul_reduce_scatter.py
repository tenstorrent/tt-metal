# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production call, glm53_q_a_proj_rows:
per chip A (1,1,640,1536) bf16 @ W (1536,2048) bf8b, SUM over a 1x4 ring (cluster_axis=1, Ring, 2 links,
FABRIC_2D_TORUS_XY), scatter_dim=-2, output (1,1,160,2048) bf16 TILE L1 interleaved, HiFi2 + fp32 DEST.

FROZEN after the design commit: fix the op, never this test.
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations._op_contract import UnsupportedAxisValue
from ttnn.operations.matmul_reduce_scatter import INPUT_TAGGERS, matmul_reduce_scatter

M, K, N, G = 640, 1536, 2048, 4
MESH = [(1, 4)]
FABRIC = [ttnn.FabricConfig.FABRIC_2D_TORUS_XY]
CKC = dict(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _call(a, w, **kw):
    kwargs = dict(
        cluster_axis=1,
        scatter_dim=-2,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(**CKC),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    kwargs.update(kw)
    return matmul_reduce_scatter(a, w, **kwargs)


def _reference(a_stacked, w_stacked):
    """Pure torch: chip p keeps rows block p of sum_g A_g @ W_g (fp32)."""
    partial = torch.matmul(a_stacked.float(), w_stacked.float().reshape(1, G, 1, 1, K, N))  # (1, G, 1, 1, M, N)
    total = partial.sum(dim=1)  # (1, 1, 1, M, N)
    return [torch.chunk(total[0], G, dim=-2)[p] for p in range(G)]  # each (1, 1, M/G, N)


def _per_device(out):
    return [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(out)]


def _pcc(x, y):
    x, y = x.flatten().double(), y.flatten().double()
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x.norm() * y.norm()))


def _rel_rms(got, want):
    return float(((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt()))


def _check_contract(out):
    assert list(out.shape) == [1, 1, M // G, N]
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.L1
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _randn_inputs(mesh_device, seed):
    torch.manual_seed(seed)
    a = torch.randn((1, G, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((1, G, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    w = quantize_like_device(w, ttnn.bfloat8_b)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return a, w, ta, tw


def _check_randn(out, a, w):
    _check_contract(out)
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    want = _reference(a, w)
    for p, got in enumerate(_per_device(out)):
        pcc, rms = _pcc(got, want[p]), _rel_rms(got, want[p])
        assert pcc >= pcc_min and rms <= rms_max, f"device {p}: pcc {pcc:.6f} (>= {pcc_min}), rel_rms {rms:.5f} (<= {rms_max})"


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_glm53_q_a_proj_rows_randn(mesh_device, mesh_shape, fabric_config):
    """The production call on distinct randn data per chip, every chip scored on its own."""
    a, w, ta, tw = _randn_inputs(mesh_device, seed=42)
    _check_randn(_call(ta, tw), a, w)


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_per_device_constants_each_partial_once(mesh_device, mesh_shape, fabric_config):
    """Per-device constants: A_g = alpha_g * (1 + row block), W_g = 2^-10, so chip g's partial of block p is
    alpha_g (1 + p) K 2^-10 = 1.5 alpha_g (1 + p), alpha_g = 1 + g/4. Every value (and every partial sum on the
    ring) is exact in bf16, so the output of block p must equal 1.5 (1 + p) sum_g alpha_g exactly; a missing or
    doubled partial moves it by >= 1.5."""
    alphas = [1.0 + g / 4.0 for g in range(G)]
    a = torch.empty((1, G, 1, 1, M, K), dtype=torch.float32)
    for g in range(G):
        for p in range(G):
            a[0, g, 0, 0, p * (M // G) : (p + 1) * (M // G), :] = alphas[g] * (1 + p)
    a = a.to(torch.bfloat16)
    w = torch.full((1, G, K, N), 2.0**-10, dtype=torch.float32).to(torch.bfloat16)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = _call(ta, tw)
    _check_contract(out)
    for p, got in enumerate(_per_device(out)):
        expected = 1.5 * (1 + p) * sum(alphas)
        err = (got - expected).abs().max().item()
        assert err < 0.07, f"device {p}: expected {expected} everywhere, max abs err {err} (got {got.flatten()[:4]})"


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_repeated_calls(mesh_device, mesh_shape, fabric_config):
    """Three back-to-back calls with different data, no host synchronization between them: the cached program, the
    ready fence and the global semaphores must leave the next call correct."""
    runs = []
    for seed in (1, 2, 3):
        a, w, ta, tw = _randn_inputs(mesh_device, seed=seed)
        runs.append((a, w, _call(ta, tw)))
    for a, w, out in runs:
        _check_randn(out, a, w)


@pytest.mark.parametrize("fabric_config", FABRIC)
@pytest.mark.parametrize("mesh_shape", MESH)
def test_refusals(mesh_device, mesh_shape, fabric_config):
    """Cells outside the single supported cell are support refusals; a request the cluster cannot do is a ValueError."""
    _, _, ta, tw = _randn_inputs(mesh_device, seed=7)
    with pytest.raises(UnsupportedAxisValue):
        _call(ta, tw, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    with pytest.raises(UnsupportedAxisValue):
        _call(ta, tw, scatter_dim=-1)
    with pytest.raises(UnsupportedAxisValue):
        _call(ta, tw, topology=ttnn.Topology.Linear)
    with pytest.raises(UnsupportedAxisValue):
        _call(ta, tw, num_links=1)
    with pytest.raises(UnsupportedAxisValue):
        _call(ta, tw, split_width=1024)


def test_alignment_tagger():
    tag = INPUT_TAGGERS["alignment"]
    assert list(INPUT_TAGGERS) == ["alignment"]
    assert tag(((1, 1, 640, 1536), (1536, 2048)), {}) == "tile_aligned"
    assert tag(((1, 1, 640, 1530), (1530, 2048)), {}) == "non_aligned"
    assert tag(((1, 1, 630, 1536), (1536, 2048)), {}) == "non_aligned"
    assert tag(((1, 1, 640, 1536), (1536, 2040)), {}) == "non_aligned"
