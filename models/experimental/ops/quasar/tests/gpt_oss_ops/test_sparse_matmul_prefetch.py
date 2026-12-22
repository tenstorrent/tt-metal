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
        pt_act,
        device=ttnn_mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    weight = ttnn.from_torch(
        pt_weight,
        device=ttnn_mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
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
        pt_act,
        device=ttnn_mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    weight = ttnn.from_torch(
        pt_weight,
        device=ttnn_mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output = _run(ttnn_mesh_device, activation, weight, _ACTIVE, is_input_a_sparse=True)
    expected = [(e, pt_act[0, e].float() @ pt_weight[0, e].float()) for e in _ACTIVE]
    _check(output, expected)


_GROUPS = 4


def _prefill_config(per_core_m):
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(2, 1),
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=per_core_m,
        out_block_w=1,
        per_core_M=per_core_m,
        per_core_N=1,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )


def _device(torch_tensor, device, layout, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(torch_tensor, device=device, dtype=ttnn.bfloat16, layout=layout, memory_config=memory_config)


@G.with_default_mesh()
def test_sparse_matmul_prefetch_gate_prefill_groups(ttnn_mesh_device, monkeypatch, prefetch_cleanup):
    """Prefill gate/up: input A holds several token groups, each with its own mask row and a static nnz.

    This is the e2e prefill shape that failed with "outer_batch == 1". The mask rows differ per group so
    a group that read the wrong row would fail.
    """
    _require_two_node_prefetcher(ttnn_mesh_device)
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    torch.manual_seed(3)
    group_active = [(0, 2), (1, 3), (0, 1), (2, 3)]
    pt_act = torch.randn(1, _GROUPS, _M, _K)
    pt_weight = torch.randn(1, _E, _K, _N)
    mask = torch.zeros(1, 1, _GROUPS, _E)
    for g, active in enumerate(group_active):
        mask[0, 0, g, list(active)] = 1.0
    activation = _device(pt_act, ttnn_mesh_device, ttnn.TILE_LAYOUT)
    weight = _device(pt_weight, ttnn_mesh_device, ttnn.TILE_LAYOUT)
    sparsity = _device(mask, ttnn_mesh_device, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    output = prefetch.sparse_matmul(
        activation,
        weight,
        sparsity=sparsity,
        nnz=2 * _GROUPS,
        program_config=_program_config(),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    # [1, groups, 1, experts, M, N], the layout the prefill code transposes.
    assert tuple(output.shape) == (1, _GROUPS, 1, _E, _M, _N)
    got = ttnn.to_torch(output).float().reshape(_GROUPS, _E, _M, _N)
    for g, active in enumerate(group_active):
        for e in range(_E):
            if e in active:
                expected = pt_act[0, g].float() @ pt_weight[0, e].float()
                assert _pcc(got[g, e], expected) > 0.99, f"group {g} expert {e} PCC failed"
            else:
                assert torch.count_nonzero(got[g, e]) == 0, f"group {g} masked expert {e} was not zero"


@G.with_default_mesh()
def test_sparse_matmul_prefetch_down_prefill(ttnn_mesh_device, monkeypatch, prefetch_cleanup):
    """Prefill down: a multi-tile M with the one-row mask and a static nnz."""
    _require_two_node_prefetcher(ttnn_mesh_device)
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    torch.manual_seed(4)
    m = 4 * _M
    pt_act = torch.randn(1, _E, m, _K)
    pt_weight = torch.randn(1, _E, _K, _N)
    activation = _device(pt_act, ttnn_mesh_device, ttnn.TILE_LAYOUT)
    weight = _device(pt_weight, ttnn_mesh_device, ttnn.TILE_LAYOUT)
    sparsity = _device(_mask(_ACTIVE), ttnn_mesh_device, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    output = prefetch.sparse_matmul(
        activation,
        weight,
        sparsity=sparsity,
        nnz=len(_ACTIVE),
        is_input_a_sparse=True,
        program_config=_prefill_config(per_core_m=4),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    got = ttnn.to_torch(output).float().reshape(_E, m, _N)
    for e in range(_E):
        if e in _ACTIVE:
            assert _pcc(got[e], pt_act[0, e].float() @ pt_weight[0, e].float()) > 0.99, f"expert {e} PCC failed"
        else:
            assert torch.count_nonzero(got[e]) == 0, f"masked expert {e} was not zero"


@G.with_default_mesh()
def test_sparse_matmul_prefetch_down_prefill_row_chunks(ttnn_mesh_device, monkeypatch, prefetch_cleanup):
    """Prefill down with the output block too big for L1: A runs in row chunks that share the mask and nnz.

    The chunk size is forced to one tile row, so the 4 tile rows of A make 4 ops whose outputs are joined.
    """
    _require_two_node_prefetcher(ttnn_mesh_device)
    monkeypatch.setenv("PREFETCH_WITH_SPARSE_MATMUL", "1")
    monkeypatch.setattr(prefetch, "_sparse_chunk_tiles", lambda *args: 1)
    torch.manual_seed(5)
    m = 4 * _M
    pt_act = torch.randn(1, _E, m, _K)
    pt_weight = torch.randn(1, _E, _K, _N)
    activation = _device(pt_act, ttnn_mesh_device, ttnn.TILE_LAYOUT)
    weight = _device(pt_weight, ttnn_mesh_device, ttnn.TILE_LAYOUT)
    sparsity = _device(_mask(_ACTIVE), ttnn_mesh_device, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    output = prefetch.sparse_matmul(
        activation,
        weight,
        sparsity=sparsity,
        nnz=len(_ACTIVE),
        is_input_a_sparse=True,
        program_config=_prefill_config(per_core_m=4),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
    )
    got = ttnn.to_torch(output).float().reshape(_E, m, _N)
    for e in range(_E):
        if e in _ACTIVE:
            assert _pcc(got[e], pt_act[0, e].float() @ pt_weight[0, e].float()) > 0.99, f"expert {e} PCC failed"
        else:
            assert torch.count_nonzero(got[e]) == 0, f"masked expert {e} was not zero"


def test_sparse_matmul_prefetch_uneven_nnz_is_refused(expect_error):
    """A static nnz that cannot split over the groups is an error, not a guess."""
    with expect_error(ValueError, "does not split evenly"):
        prefetch._split_nnz(7, 4)
