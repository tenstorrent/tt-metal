# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production call, kimi_k3_kda_o_proj_ring:
per chip A (1, 1, 640, 3072) bf16, W (3072, 7168) bf8b, 1x4 ring along cluster_axis=1, scatter_dim=-1, Ring,
num_links=2, HiFi3 + fp32_dest_acc_en, FABRIC_2D_TORUS_XY with the production payload. Frozen once committed."""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 3072, 7168, 4
A_SHAPE, W_SHAPE = (1, 1, M, K), (K, N)
MESH = pytest.mark.parametrize(
    "mesh_shape,fabric_config", [((1, 4), ttnn.FabricConfig.FABRIC_2D_TORUS_XY)], ids=["1x4-torus_xy"]
)


def _config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True)


def _call(mesh_device, a, w):
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ta, tw


def _run(ta, tw):
    return matmul_reduce_scatter(
        ta, tw, cluster_axis=1, scatter_dim=-1, topology=ttnn.Topology.Ring, num_links=2,
        compute_kernel_config=_config(), memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _reference(a, w):
    """a (1, G, 1, 1, M, K), w (1, G, K, N) stacked per chip -> (1, G, 1, 1, M, N/G): chip p's columns of the sum."""
    total = sum(a[0, g, 0, 0].float() @ w[0, g].float() for g in range(G))
    return torch.stack([torch.chunk(total, G, dim=-1)[p] for p in range(G)]).reshape(1, G, 1, 1, M, N // G)


def _outputs(out):
    tensors = ttnn.get_device_tensors(out)
    assert len(tensors) == G
    return [ttnn.to_torch(t).float() for t in tensors]


def _pcc_rms(actual, expected):
    a, e = actual.flatten().double(), expected.flatten().double()
    pcc = torch.corrcoef(torch.stack([a, e]))[0, 1].item()
    rms = ((a - e) ** 2).mean().sqrt().item() / (e**2).mean().sqrt().item()
    return pcc, rms


def _random_inputs(mesh_device, seed):
    torch.manual_seed(seed)
    a = torch.randn((1, G, *A_SHAPE), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((1, G, *W_SHAPE), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    return a, quantize_like_device(w, ttnn.bfloat8_b)


@MESH
def test_random(mesh_shape, fabric_config, mesh_device):
    """Distinct randn data per chip; every chip's block of the sum within the bf8b-weight tolerance."""
    a, w = _random_inputs(mesh_device, 42)
    expected = _reference(a, w)
    out = _run(*_call(mesh_device, a, w))
    assert list(out.shape) == [1, 1, M, N // G] and out.dtype == ttnn.bfloat16 and out.layout == ttnn.TILE_LAYOUT
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    for p, actual in enumerate(_outputs(out)):
        pcc, rms = _pcc_rms(actual, expected[0, p])
        assert pcc >= pcc_t and rms <= rms_t, f"chip {p}: pcc {pcc:.5f} (>= {pcc_t}), rel rms {rms:.5f} (<= {rms_t})"


@MESH
def test_per_device_constants(mesh_device, mesh_shape, fabric_config):
    """Chip p: A = u(m) on the first 32 K columns (0 elsewhere), W = (p + 1) v(n) on the first 32 K rows, with a tile-row
    code u = 1 + (m // 32) % 4 and a tile-column code v = 1 + (n // 32) % 8. Every partial is 32 (p + 1) u v, the sum
    320 u v; all partial sums on the way are exact in bf16, so a dropped, doubled or misplaced partial or block is an
    exact mismatch."""
    m = torch.arange(M)
    n = torch.arange(N)
    u = (1 + (m // 32) % 4).float()
    v = (1 + (n // 32) % 8).float()
    a = torch.zeros((1, G, *A_SHAPE))
    a[..., :32] = u.view(M, 1)
    w = torch.zeros((1, G, *W_SHAPE))
    for p in range(G):
        w[0, p, :32, :] = (p + 1) * v.view(1, N)
    a, w = a.to(torch.bfloat16), w.to(torch.bfloat16)
    expected = _reference(a, w)
    assert torch.equal(expected[0, 0], (320 * u.view(M, 1) * v[: N // G].view(1, N // G)).view(1, 1, M, N // G))
    out = _run(*_call(mesh_device, a, w))
    for p, actual in enumerate(_outputs(out)):
        bad = (actual != expected[0, p]).sum().item()
        assert bad == 0, f"chip {p}: {bad}/{actual.numel()} elements differ from the exact group sum"


@MESH
def test_repeated_calls(mesh_device, mesh_shape, fabric_config):
    """Back-to-back calls (program cache hit, new output address each time, no host sync between them) are correct
    and bit-identical; then a call on fresh inputs is still correct."""
    a, w = _random_inputs(mesh_device, 7)
    ta, tw = _call(mesh_device, a, w)
    outs = [_run(ta, tw) for _ in range(4)]
    first = _outputs(outs[0])
    for out in outs[1:]:
        for p, actual in enumerate(_outputs(out)):
            assert torch.equal(actual, first[p]), f"chip {p}: output differs between identical calls"
    expected = _reference(a, w)
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    for p, actual in enumerate(first):
        pcc, rms = _pcc_rms(actual, expected[0, p])
        assert pcc >= pcc_t and rms <= rms_t, f"chip {p}: pcc {pcc:.5f}, rel rms {rms:.5f}"
    a2, w2 = _random_inputs(mesh_device, 8)
    out2 = _run(*_call(mesh_device, a2, w2))
    expected2 = _reference(a2, w2)
    for p, actual in enumerate(_outputs(out2)):
        pcc, rms = _pcc_rms(actual, expected2[0, p])
        assert pcc >= pcc_t and rms <= rms_t, f"chip {p} (fresh inputs): pcc {pcc:.5f}, rel rms {rms:.5f}"


@MESH
def test_refusals(mesh_device, mesh_shape, fabric_config):
    """Cells outside SUPPORTED are support refusals (NotImplementedError); caller errors are ValueError."""
    a = torch.zeros((1, G, *A_SHAPE), dtype=torch.bfloat16)
    w = torch.zeros((1, G, *W_SHAPE), dtype=torch.bfloat16)
    ta, tw = _call(mesh_device, a, w)
    with pytest.raises(NotImplementedError):
        matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-2, topology=ttnn.Topology.Ring, num_links=2)
    with pytest.raises(NotImplementedError):
        matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-1, topology=ttnn.Topology.Linear, num_links=2)
    with pytest.raises(NotImplementedError):
        matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-1, topology=ttnn.Topology.Ring, num_links=1)
    with pytest.raises(NotImplementedError):
        matmul_reduce_scatter(ta, tw, cluster_axis=1, scatter_dim=-1, topology=ttnn.Topology.Ring, num_links=2,
                              split_width=1024)
