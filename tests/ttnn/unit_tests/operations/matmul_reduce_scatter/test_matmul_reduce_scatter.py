# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test of matmul_reduce_scatter: the one production call kimi_k31_o_proj.

Per chip p of a Blackhole Galaxy 1x4 row (cluster_axis=1, Ring, 2 links, FABRIC_2D_TORUS_XY, 14 KiB + 64 B payload):
A_p (1, 1, 640, 3072) bfloat8_b, W_p (3072, 7168) bfloat8_b, both TILE DRAM interleaved with distinct data per chip;
out_p = columns [p*1792, (p+1)*1792) of sum_g A_g @ W_g, bfloat16 TILE DRAM (1, 1, 640, 1792); HiFi2, fp32 DEST.

The task pins one case for acceptance, verification and optimization, so every device test runs this exact call:
  - random data (W scaled by K^-1/2), every chip scored on its own against helpers.TOLERANCES[bfloat8_b];
  - per-device constants: every group member's partial must be in the sum exactly once (checked bit-exactly);
  - repeated calls: bit-identical, and correct again on freshly allocated tensors (patched addresses).
The registry checks (alignment tagger, refusals) need no device.
"""

import pytest
import torch
import ttnn

from eval.golden_tests._ccl.helpers import create_ttnn_input_tensor, quantize_like_device
from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.matmul_reduce_scatter import INPUT_TAGGERS, check_axes, matmul_reduce_scatter

M, K, N, G = 640, 3072, 7168, 4
CASE = dict(
    mesh_shape=(1, 4),
    fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
)
COMPUTE = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi2, fp32_dest_acc_en=True)


def _call(a, w, **kw):
    return matmul_reduce_scatter(
        a,
        w,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        compute_kernel_config=COMPUTE,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        **kw,
    )


def _reference(a_stacked, w_stacked):
    """Stacked (1, G, 1, 1, M, K) x (1, G, K, N) -> stacked (1, G, 1, 1, M, N / G), fp32."""
    partial = torch.matmul(a_stacked.float(), w_stacked.float().reshape(1, G, 1, 1, K, N))
    total = partial.sum(dim=1, keepdim=True)
    return torch.stack([torch.chunk(total[0, 0], G, dim=-1)[p] for p in range(G)]).unsqueeze(0)


def _per_device(out):
    tensors = ttnn.get_device_tensors(out)
    assert len(tensors) == G
    return [ttnn.to_torch(t).float() for t in tensors]


def _pcc_rel_rms(actual, expected):
    a, e = actual.double().flatten(), expected.double().flatten()
    pcc = torch.corrcoef(torch.stack([a, e]))[0, 1].item()
    rms = (torch.sqrt(torch.mean((a - e) ** 2)) / torch.sqrt(torch.mean(e**2))).item()
    return pcc, rms


def _check_contract(out):
    assert list(out.shape) == [1, 1, M, N // G]
    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.TILE_LAYOUT
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _inputs(mesh_device, a_stacked, w_stacked):
    a = create_ttnn_input_tensor(a_stacked, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    w = create_ttnn_input_tensor(w_stacked, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return a, w


def _random_stacked():
    torch.manual_seed(42)
    a = torch.randn((1, G, 1, 1, M, K), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((1, G, K, N), dtype=torch.float32) * K**-0.5).to(torch.bfloat16)
    return quantize_like_device(a, ttnn.bfloat8_b), quantize_like_device(w, ttnn.bfloat8_b)


@pytest.mark.parametrize("mesh_shape,fabric_config", [(CASE["mesh_shape"], CASE["fabric_config"])])
def test_random(mesh_device, mesh_shape, fabric_config):
    a_s, w_s = _random_stacked()
    expected = _reference(a_s, w_s)
    a, w = _inputs(mesh_device, a_s, w_s)
    out = _call(a, w)
    _check_contract(out)
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    for p, got in enumerate(_per_device(out)):
        pcc, rms = _pcc_rel_rms(got.reshape(M, N // G), expected[0, p].reshape(M, N // G))
        assert pcc >= pcc_t and rms <= rms_t, f"chip {p}: pcc {pcc:.6f} (>= {pcc_t}), rel rms {rms:.5f} (<= {rms_t})"


@pytest.mark.parametrize("mesh_shape,fabric_config", [(CASE["mesh_shape"], CASE["fabric_config"])])
def test_per_device_constants(mesh_device, mesh_shape, fabric_config):
    """A_g = 2^g everywhere, W[:, n] = 2^-11 * 2^((n // 32) % 2 + 2 (n // 1792)): every partial and every partial sum
    on the way is exact in bf16 (<= 7 significant bits), so out_p is exactly 1.5 * 15 * 2^(...) per column. A missing
    or doubled chip changes the factor 15 = 1 + 2 + 4 + 8; a misplaced tile or block changes the power of two."""
    a_s = torch.stack([torch.full((1, 1, M, K), float(2**g)) for g in range(G)]).unsqueeze(0)
    n = torch.arange(N)
    col = torch.pow(2.0, ((n // 32) % 2 + 2 * (n // (N // G))).float()) * 2.0**-11
    w_s = col.expand(K, N).unsqueeze(0).unsqueeze(0).expand(1, G, K, N).contiguous()
    expected = _reference(a_s, w_s)
    a, w = _inputs(mesh_device, a_s.to(torch.bfloat16), w_s.to(torch.bfloat16))
    out = _call(a, w)
    _check_contract(out)
    for p, got in enumerate(_per_device(out)):
        want = expected[0, p].reshape(M, N // G)
        got = got.reshape(M, N // G)
        bad = (got != want).nonzero()
        assert bad.numel() == 0, (
            f"chip {p}: {bad.shape[0]} wrong elements, first at {bad[0].tolist()}: "
            f"got {got[tuple(bad[0])].item()} want {want[tuple(bad[0])].item()}"
        )


@pytest.mark.parametrize("mesh_shape,fabric_config", [(CASE["mesh_shape"], CASE["fabric_config"])])
def test_repeat_and_new_addresses(mesh_device, mesh_shape, fabric_config):
    a_s, w_s = _random_stacked()
    expected = _reference(a_s, w_s)
    a, w = _inputs(mesh_device, a_s, w_s)
    first = _per_device(_call(a, w))
    second = _per_device(_call(a, w))
    for p in range(G):
        assert torch.equal(first[p], second[p]), f"chip {p}: repeated call is not bit-identical"
    # new tensors at new addresses (a spacer keeps the allocator from reusing the old ones)
    spacer = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 64, 2048]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    a2, w2 = _inputs(mesh_device, a_s, w_s)
    third = _per_device(_call(a2, w2))
    pcc_t, rms_t = TOLERANCES[ttnn.bfloat8_b]
    for p in range(G):
        pcc, rms = _pcc_rel_rms(third[p].reshape(M, N // G), expected[0, p].reshape(M, N // G))
        assert pcc >= pcc_t and rms <= rms_t, f"chip {p} (new addresses): pcc {pcc:.6f}, rel rms {rms:.5f}"
    ttnn.deallocate(spacer)


def _axes(**over):
    axes = dict(
        dtype=ttnn.bfloat8_b,
        weight_dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        cluster_axis=1,
        scatter_dim=-1,
        topology=ttnn.Topology.Ring,
        num_links=2,
        output_split="none",
        output_buffer_type=ttnn.BufferType.DRAM,
        split_buffer_type="none",
        alignment="tile_aligned",
    )
    axes.update(over)
    return axes


def test_registry_alignment_tagger():
    assert list(INPUT_TAGGERS) == ["alignment"]
    tag = INPUT_TAGGERS["alignment"]
    assert tag(((1, 1, 640, 3072), (3072, 7168)), {}) == "tile_aligned"
    assert tag(((1, 1, 650, 3072), (3072, 7168)), {}) == "non_aligned"
    assert tag(((1, 1, 640, 3070), (3070, 7168)), {}) == "non_aligned"
    assert tag(((1, 1, 640, 3072), (3072, 7000)), {}) == "non_aligned"


@pytest.mark.parametrize(
    "over",
    [
        dict(dtype=ttnn.bfloat16),
        dict(scatter_dim=-2),
        dict(topology=ttnn.Topology.Linear),
        dict(num_links=1),
        dict(cluster_axis=0),
        dict(output_split="split", split_buffer_type=ttnn.BufferType.DRAM),
        dict(output_buffer_type=ttnn.BufferType.L1),
        dict(alignment="non_aligned"),
    ],
)
def test_registry_refusals(over):
    check_axes(_axes())  # the one supported cell passes (validate() builds these axes from the call)
    with pytest.raises((UnsupportedAxisValue, ExcludedCell)):
        check_axes(_axes(**over))
