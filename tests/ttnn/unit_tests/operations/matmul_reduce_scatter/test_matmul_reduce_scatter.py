# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter on its one production call, glm53_qkv_a_rows.

Per chip p of a 1x4 Blackhole ring (FABRIC_2D_TORUS_XY, cluster_axis=1, Ring, 2 links): A_p (1, 1, 640, 1536) bf16,
W_p (1536, 2624) bf8_b, both TILE DRAM interleaved with distinct data per chip. Chip p receives rows block p of
sum_g A_g @ W_g, split at 2048 columns into (1, 1, 160, 2048) L1 and (1, 1, 160, 576) DRAM, bf16 TILE.
HiFi2, fp32_dest_acc_en=True.

- test_case_random: randn data, PCC / relative RMS against the fp32 torch reference (helpers.TOLERANCES), three
  calls in a row (program cache, fences and counters re-armed between calls).
- test_case_each_partial_once: per-device constants chosen so every partial, every row block and every column
  parity is exactly representable: a missing or doubled partial, a wrong block or a wrong column changes the
  exact result.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, quantize_like_device
from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter

M, K, N, G = 640, 1536, 2624, 4
SPLIT = 2048
CASE = dict(mesh_shape=(1, 4), fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY)


def _compute_config():
    return ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _call(a, w):
    return matmul_reduce_scatter(
        a,
        w,
        cluster_axis=1,
        scatter_dim=-2,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=_compute_config(),
        memory_config=ttnn.L1_MEMORY_CONFIG,
        split_width=SPLIT,
        split_memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _reference(a, w):
    """a: (1, G, 1, 1, M, K), w: (1, G, K, N) stacked per chip -> (G, M/G, N) fp32: chip p's block of the sum."""
    total = sum(a[0, g, 0, 0].float() @ w[0, g].float() for g in range(G))
    return torch.stack([total[p * (M // G) : (p + 1) * (M // G)] for p in range(G)])


def _pcc_rms(actual, expected):
    a, e = actual.flatten().double(), expected.flatten().double()
    ac, ec = a - a.mean(), e - e.mean()
    pcc = float((ac * ec).sum() / (ac.norm() * ec.norm()))
    rms = float(((a - e) ** 2).mean().sqrt() / (e**2).mean().sqrt())
    return pcc, rms


def _check_outputs(out, expected, *, exact=False):
    assert isinstance(out, (tuple, list)) and len(out) == 2, f"expected (lo, hi), got {type(out)}"
    lo, hi = out
    for t, width, buf in ((lo, SPLIT, ttnn.BufferType.L1), (hi, N - SPLIT, ttnn.BufferType.DRAM)):
        assert list(t.shape) == [1, 1, M // G, width], list(t.shape)
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT
        mc = t.memory_config()
        assert mc.buffer_type == buf and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, mc
    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    for p in range(G):
        got = torch.cat(
            [ttnn.to_torch(ttnn.get_device_tensors(lo)[p]), ttnn.to_torch(ttnn.get_device_tensors(hi)[p])], dim=-1
        )[0, 0].float()
        want = expected[p]
        if exact:
            bad = (got != want).nonzero()
            assert bad.numel() == 0, (
                f"chip {p}: {bad.shape[0]} wrong values, first at {bad[0].tolist()}: "
                f"got {got[tuple(bad[0])].item()} want {want[tuple(bad[0])].item()}"
            )
        else:
            assert torch.isfinite(got).all(), f"chip {p}: non-finite output"
            pcc, rms = _pcc_rms(got, want)
            assert pcc >= pcc_min and rms <= rms_max, f"chip {p}: pcc {pcc:.6f} (>= {pcc_min}), rel rms {rms:.5f} (<= {rms_max})"


def _to_mesh(stacked, mesh_device, dtype):
    return create_ttnn_input_tensor(stacked, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)


@pytest.mark.parametrize("mesh_shape", [CASE["mesh_shape"]])
@pytest.mark.parametrize("fabric_config", [CASE["fabric_config"]])
def test_case_random(mesh_device, mesh_shape, fabric_config):
    torch.manual_seed(42)
    a = torch.randn((1, G, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = quantize_like_device((torch.randn((1, G, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16), ttnn.bfloat8_b)
    expected = _reference(a, w)
    ta, tw = _to_mesh(a, mesh_device, ttnn.bfloat16), _to_mesh(w, mesh_device, ttnn.bfloat8_b)
    for _ in range(3):
        _check_outputs(_call(ta, tw), expected)


@pytest.mark.parametrize("mesh_shape", [CASE["mesh_shape"]])
@pytest.mark.parametrize("fabric_config", [CASE["fabric_config"]])
def test_case_each_partial_once(mesh_device, mesh_shape, fabric_config):
    # Chip g: A_g[m, k] = 1 + m // 160 (its row block, 1..4); W_g[k, n] = c_g 2^-11 (1 + (n // 32) % 2), c_g = 2^g.
    # partial_g[m, n] = (1 + m//160) * 0.75 c_g * w(n); the sum over g has c = 15 only if each partial counts once.
    rb = (1 + torch.arange(M) // (M // G)).float().view(M, 1).expand(M, K)
    wn = (1 + (torch.arange(N) // 32) % 2).float().view(1, N).expand(K, N)
    a = torch.stack([rb for _ in range(G)]).view(1, G, 1, 1, M, K).to(torch.bfloat16)
    w = torch.stack([(2.0**g) * 2.0**-11 * wn for g in range(G)]).view(1, G, K, N).to(torch.bfloat16)
    expected = _reference(a, w)
    assert expected[1, 0, 0].item() == 2 * 11.25 and expected[1, 0, 32].item() == 2 * 22.5
    ta, tw = _to_mesh(a, mesh_device, ttnn.bfloat16), _to_mesh(w, mesh_device, ttnn.bfloat8_b)
    for _ in range(2):
        _check_outputs(_call(ta, tw), expected, exact=True)
