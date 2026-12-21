# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for matmul_reduce_scatter (frozen once committed: fix the op, never this test).

Every device of the TP group (cluster_axis=1) holds its own A (..., M, K) and W (K, N); the op returns block p of
sum_g A_g @ W_g on group position p. Checked per device against an fp32 torch reference with the suite's
tolerances (helpers.TOLERANCES, keyed by the weight dtype): PCC and relative RMS. The mesh comes from the dir-wide
conftest (the fixture opens the fabric config for the test's topology / cluster_axis parameters).
"""

import pytest
import torch
import ttnn

from eval.golden_tests.matmul_reduce_scatter.helpers import TOLERANCES, create_ttnn_input_tensor
from ttnn.operations.matmul_reduce_scatter import matmul_reduce_scatter


def _pcc_rel_rms(actual, expected):
    a = actual.double().flatten()
    e = expected.double().flatten()
    rms = torch.sqrt(torch.mean((a - e) ** 2)) / torch.sqrt(torch.mean(e**2)).clamp_min(1e-30)
    a0, e0 = a - a.mean(), e - e.mean()
    pcc = (a0 * e0).sum() / torch.sqrt((a0**2).sum() * (e0**2).sum()).clamp_min(1e-30)
    return float(pcc), float(rms)


def _reference(a, w, scatter_dim, g):
    """a: (R, C, ..., M, K), w: (R, C, K, N) -> list over group position of the expected (..., M/G, N) / (..., M, N/G)."""
    partial = torch.matmul(a.float(), w.float().reshape(*w.shape[:2], *([1] * (a.dim() - 4)), *w.shape[2:]))
    total = partial.sum(dim=1)  # cluster_axis = 1: sum over mesh columns
    return [torch.chunk(total[0], g, dim=scatter_dim)[p] for p in range(g)]


# (A shape, W shape, scatter_dim, activation dtype, topology, output placement, split_width)
CASES = [
    # smallest: one tile row per device block (scatter -2), ring, rank 2 A
    ((128, 64), (64, 128), -2, ttnn.bfloat16, ttnn.Topology.Ring, "dram", None),
    # multi-tile, columns scattered, bfloat8_b activations, line
    ((1, 1, 256, 512), (512, 768), -1, ttnn.bfloat8_b, ttnn.Topology.Linear, "dram", None),
    # non-square production-like shape (glm53 q_a rows), rows scattered into L1, ring
    ((1, 1, 640, 1536), (1536, 2048), -2, ttnn.bfloat16, ttnn.Topology.Ring, "l1", None),
    # rank-3 A, columns scattered, ring, deep K
    ((1, 384, 2048), (2048, 1024), -1, ttnn.bfloat16, ttnn.Topology.Ring, "dram", None),
    # [q_a | kv_a] split call: rows scattered, first output in L1, second in DRAM
    ((1, 1, 640, 1792), (1792, 2112), -2, ttnn.bfloat16, ttnn.Topology.Ring, "l1", 1536),
]


def _ids(case):
    a, w, sd, dt, topo, place, split = case
    return (f"A{'x'.join(map(str, a))}-W{'x'.join(map(str, w))}-sd{sd}-{str(dt).split('.')[-1]}-"
            f"{str(topo).split('.')[-1]}-{place}" + (f"-split{split}" if split else ""))


@pytest.mark.parametrize("cluster_axis", [1])
@pytest.mark.parametrize(
    "a_shape,w_shape,scatter_dim,dtype,topology,placement,split_width", CASES, ids=[_ids(c) for c in CASES]
)
def test_matmul_reduce_scatter(a_shape, w_shape, scatter_dim, dtype, topology, placement, split_width, cluster_axis,
                               mesh_device):
    torch.manual_seed(42)
    rows, cols = tuple(mesh_device.shape)
    g = cols
    a = torch.randn((rows, cols, *a_shape), dtype=torch.float32).to(torch.bfloat16)
    w = (torch.randn((rows, cols, *w_shape), dtype=torch.float32) * w_shape[0] ** -0.5).to(torch.bfloat16)

    ta = create_ttnn_input_tensor(a, mesh_device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    tw = create_ttnn_input_tensor(w, mesh_device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    # Score the op, not the input format: the reference uses the device's quantized inputs.
    a_q = torch.stack([torch.stack(
        [ttnn.to_torch(t) for t in ttnn.get_device_tensors(ta)][r * cols:(r + 1) * cols]) for r in range(rows)])
    w_q = torch.stack([torch.stack(
        [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tw)][r * cols:(r + 1) * cols]) for r in range(rows)])
    a_q = a_q.reshape(rows, cols, *a_shape)
    w_q = w_q.reshape(rows, cols, *w_shape)
    expected = _reference(a_q, w_q, scatter_dim, g)

    mem = ttnn.L1_MEMORY_CONFIG if placement == "l1" else ttnn.DRAM_MEMORY_CONFIG
    kwargs = dict(cluster_axis=cluster_axis, scatter_dim=scatter_dim, topology=topology, num_links=2,
                  memory_config=mem)
    if split_width is not None:
        kwargs.update(split_width=split_width, split_memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = matmul_reduce_scatter(ta, tw, **kwargs)

    pcc_min, rms_max = TOLERANCES[ttnn.bfloat8_b]
    outs = list(out) if split_width is not None else [out]
    if split_width is not None:
        assert len(outs) == 2
        parts = [(outs[0], slice(0, split_width), mem.buffer_type),
                 (outs[1], slice(split_width, None), ttnn.BufferType.DRAM)]
    else:
        parts = [(outs[0], slice(None), mem.buffer_type)]
    for tensor, cols_slice, buffer_type in parts:
        assert tensor.dtype == ttnn.bfloat16
        assert tensor.layout == ttnn.TILE_LAYOUT
        assert tensor.memory_config().buffer_type == buffer_type
        assert tensor.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        for idx, dev in enumerate(ttnn.get_device_tensors(tensor)):
            p = idx % cols
            want = expected[p][..., cols_slice]
            got = ttnn.to_torch(dev).float()
            assert list(got.shape) == list(want.shape), (got.shape, want.shape)
            assert not torch.isnan(got).any() and not torch.isinf(got).any()
            pcc, rms = _pcc_rel_rms(got, want)
            assert pcc >= pcc_min and rms <= rms_max, f"device {idx}: pcc {pcc:.5f} rel_rms {rms:.4f}"
