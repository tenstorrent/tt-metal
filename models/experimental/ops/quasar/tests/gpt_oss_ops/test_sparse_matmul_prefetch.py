# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Expert ``sparse_matmul`` over the tensor prefetcher, on two compute nodes.

Same switch the e2e demo reads (``PREFETCH_WITH_SPARSE_MATMUL=1``): the weight is a grouped
receiver-contiguous expert stack and the mask selects which experts the prefetcher sends.
Two nodes fit a three-cluster device; the third cluster stays idle.
"""

import pytest
import torch

import ttnn
from models.experimental.ops.quasar.gpt_oss.tt import prefetch
from models.experimental.ops.quasar.gpt_oss.utils.general_utils import get_compute_grid_size
from models.experimental.ops.quasar.tests.gpt_oss_ops import graph_case as G

_E = 4
_M = 32
_K = 64
_N = 64
_ACTIVE = (0, 2)


@pytest.fixture
def prefetch_cleanup():
    yield
    prefetch.stop()


def _require_two_node_prefetcher(device):
    if not ttnn.experimental.is_tensor_prefetcher_supported(device):
        pytest.skip("tensor prefetcher is not available on this device")
    grid = get_compute_grid_size(device)
    if grid.x < 2 and grid.y < 2:
        pytest.skip(f"prefetch needs two compute nodes; grid is {grid.x}x{grid.y}")


def _mask(active):
    mask = torch.zeros(1, 1, 1, _E)
    mask[..., list(active)] = 1.0
    return mask


def _pcc(got, expected) -> float:
    got = got.float().reshape(-1)
    expected = expected.float().reshape(-1)
    got = got - got.mean()
    expected = expected - expected.mean()
    denom = torch.linalg.vector_norm(got) * torch.linalg.vector_norm(expected)
    if float(denom) == 0.0:
        return 1.0 if torch.allclose(got, expected) else 0.0
    return float(torch.dot(got, expected) / denom)


def _program_config():
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(2, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=1,
        per_core_N=1,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )


def _run(device, activation, weight, active, is_input_a_sparse):
    sparsity = ttnn.from_torch(
        _mask(active),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return prefetch.sparse_matmul(
        activation,
        weight,
        sparsity=sparsity,
        nnz=None,
        is_input_a_sparse=is_input_a_sparse,
        program_config=_program_config(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )


def _check(tt_out, expected_rows):
    got = ttnn.to_torch(tt_out).float().reshape(-1, _M, _N)
    assert got.shape[0] == _E
    for slot, expected in expected_rows:
        assert _pcc(got[slot], expected) > 0.99, f"expert {slot} PCC failed"
    for slot in set(range(_E)) - {slot for slot, _ in expected_rows}:
        assert torch.count_nonzero(got[slot]) == 0, f"masked expert {slot} was not zero"


@G.with_default_mesh()
def test_sparse_matmul_prefetch_gate(ttnn_mesh_device, monkeypatch, prefetch_cleanup):
    """Gate/up: one activation against the experts the mask selects."""
    _require_two_node_prefetcher(ttnn_mesh_device)
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    torch.manual_seed(0)
    pt_act = torch.randn(1, 1, _M, _K)
    pt_weight = torch.randn(1, _E, _K, _N)
    activation = ttnn.from_torch(
        pt_act, device=ttnn_mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    weight = ttnn.from_torch(
        pt_weight, device=ttnn_mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    output = _run(ttnn_mesh_device, activation, weight, _ACTIVE, is_input_a_sparse=False)
    expected = [(e, pt_act[0, 0].float() @ pt_weight[0, e].float()) for e in _ACTIVE]
    _check(output, expected)


@G.with_default_mesh()
def test_sparse_matmul_prefetch_down(ttnn_mesh_device, monkeypatch, prefetch_cleanup):
    """Down projection: activation and weight are both sparse over the expert axis."""
    _require_two_node_prefetcher(ttnn_mesh_device)
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    torch.manual_seed(1)
    pt_act = torch.randn(1, _E, _M, _K)
    pt_weight = torch.randn(1, _E, _K, _N)
    activation = ttnn.from_torch(
        pt_act, device=ttnn_mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    weight = ttnn.from_torch(
        pt_weight, device=ttnn_mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    output = _run(ttnn_mesh_device, activation, weight, _ACTIVE, is_input_a_sparse=True)
    expected = [(e, pt_act[0, e].float() @ pt_weight[0, e].float()) for e in _ACTIVE]
    _check(output, expected)
