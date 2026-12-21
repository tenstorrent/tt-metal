# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production case, glm53_dense_ffn_down_packed4.

Per chip p of a 1x4 ring (FABRIC_2D_TORUS_XY, production payload): A_p (1, 1, 2560, 3072) bf16, W_p (3072, 6144)
bf8b, both distinct per chip; chip p must hold column block p of sum_g A_g @ W_g, (1, 1, 2560, 1536) bf16 in DRAM.

- test_random: randn data (W scaled by K^-1/2), PCC / relative RMS against the fp32 torch reference with the
  golden suite's tolerance for a bf8b weight, on every chip (the worst chip decides); called twice to check that
  repeated calls (ready fence, counter re-arm) give the same result.
- test_per_device_constants: A_p = 2^p everywhere, W = 2^-12: each chip's partial is 0.75 * 2^p, the ring sum is
  0.75 * 15 = 11.25 exactly. Any partial missing or counted twice changes every element by a power of two.
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 2560, 3072, 6144, 4
PLACEMENT = dict(mesh_shape=(1, 4), fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)


def _call(a, w):
    return matmul_reduce_scatter(
        a,
        w,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True
        ),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _reference(a_stacked, w_stacked):
    """(1, G, 1, 1, M, N/G): device p keeps column block p of the fp32 sum of every chip's partial."""
    partial = torch.matmul(a_stacked.float(), w_stacked.float().reshape(1, G, 1, 1, K, N))
    total = partial.sum(dim=1, keepdim=True)
    return torch.stack([torch.chunk(total[0, 0], G, dim=-1)[p] for p in range(G)]).unsqueeze(0)


def _per_device(out):
    tensors = ttnn.get_device_tensors(out)
    assert len(tensors) == G
    return [ttnn.to_torch(t).float() for t in tensors]


def _check_contract(out):
    assert list(out.shape) == [1, 1, M, N // G], out.shape
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _pcc_rel_rms(actual, expected):
    a, e = actual.double().flatten(), expected.double().flatten()
    pcc = torch.corrcoef(torch.stack([a, e]))[0, 1].item()
    rms = (torch.sqrt(torch.mean((a - e) ** 2)) / torch.sqrt(torch.mean(e**2))).item()
    return pcc, rms


@pytest.mark.parametrize("mesh_shape,fabric_config", [tuple(PLACEMENT.values())])
def test_random(mesh_shape, fabric_config, mesh_device):
    torch.manual_seed(42)
    a = torch.randn((1, G, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((1, G, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    w = quantize_like_device(w, ttnn.bfloat8_b)
    expected = _reference(a, w)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    pcc_target, rms_target = TOLERANCES[ttnn.bfloat8_b]
    first = None
    for call in range(2):
        out = _call(ta, tw)
        _check_contract(out)
        got = _per_device(out)
        for p in range(G):
            pcc, rms = _pcc_rel_rms(got[p], expected[0, p])
            assert not torch.isnan(got[p]).any() and not torch.isinf(got[p]).any(), f"chip {p}: nan/inf"
            assert pcc >= pcc_target and rms <= rms_target, f"call {call} chip {p}: pcc {pcc:.5f} rms {rms:.5f}"
        if first is None:
            first = got
        else:
            for p in range(G):
                assert torch.equal(first[p], got[p]), f"chip {p}: repeated call changed the result"


@pytest.mark.parametrize("mesh_shape,fabric_config", [tuple(PLACEMENT.values())])
def test_per_device_constants(mesh_shape, fabric_config, mesh_device):
    a = torch.stack([torch.full((1, 1, M, K), float(2**p)) for p in range(G)]).unsqueeze(0).to(torch.bfloat16)
    w = torch.full((1, G, K, N), 2.0**-12).to(torch.bfloat16)
    ta = create_ttnn_input_tensor(a, mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    out = _call(ta, tw)
    _check_contract(out)
    want = 0.75 * sum(2**p for p in range(G))
    for p, got in enumerate(_per_device(out)):
        bad = (got != want).sum().item()
        assert bad == 0, f"chip {p}: {bad} elements differ from {want} (e.g. {got[got != want][:4].tolist()})"
