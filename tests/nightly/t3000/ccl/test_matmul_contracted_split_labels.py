# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Labels of a matmul whose operands are split on the contracted dim K (row-parallel tensor parallelism), checked
through the collective that finishes the sum (#35362).

x [1, 1, M, K] is split on K along mesh axis 1; the weight is split on N along mesh axis 0 and on K along mesh axis 1.
Each device holds a partial sum. No placement describes a partial sum yet (#62347), so matmul labels mesh axis 1 with
a placeholder (x's Shard(3)) and mesh axis 0 with the weight's N Shard renumbered to the output's last dim. The
collective along axis 1 overwrites the placeholder (all_reduce: Replicate, reduce_scatter: Shard{dim}), so composing
its result by its label alone must give x @ w. Before matmul labelled this case itself, a weight spelled dims=(3, 2)
came out [Replicate, Shard(3)]: the default label dropped the weight's N Shard, and the composed result lost the rows'
pieces of N.

Mesh: 2x4, the T3K's (run by t3k_ttnn_ccl_tests in the T3000 sanity tests, via run_t3000_ccl_tests). The labels
depend only on having two mesh axes of more than one device, the K axis (inner) and the axis that keeps the weight's N
Shard, not on their sizes.
"""

import math

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

FABRIC_1D = [{"fabric_config": ttnn.FabricConfig.FABRIC_1D}]

REPLICATE = "PlacementReplicate()"


def SHARD(dim):
    return f"PlacementShard({dim})"


# (weight rank, weight's N dim, weight's K dim, matmul's label): the #35362 repro's spelling, the same weight spelled
# from the front, and a 4-D weight spelled from the front, whose N Shard names the same output dim as the placeholder.
WEIGHTS = [
    (2, -1, -2, [SHARD(-1), SHARD(3)]),
    (2, 1, 0, [SHARD(3), SHARD(3)]),
    (4, 3, 2, [SHARD(3), SHARD(3)]),
]
WEIGHT_IDS = ["2d_negative", "2d_positive", "4d_positive"]


def _placements(tensor):
    return [repr(placement) for placement in tensor.tensor_topology().placements()]


def _compose_axis(parts, placement):
    if isinstance(placement, ttnn.PlacementShard):
        return torch.cat(parts, dim=placement.dim)
    for index, part in enumerate(parts[1:], start=1):
        # A ring reduction may sum in a different order on each device: equal up to bfloat16 rounding.
        assert torch.allclose(
            part.float(), parts[0].float(), rtol=2e-2, atol=2e-1
        ), f"Replicate axis claims the same values but part {index} differs"
    return parts[0]


def _compose_by_label(tensor):
    """The full tensor the label says the per-device tensors make up, row-major over the distribution shape."""
    shards = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(tensor)]
    dist_shape = tuple(int(d) for d in tensor.tensor_topology().distribution_shape())
    placements = list(tensor.tensor_topology().placements())
    assert len(shards) == math.prod(dist_shape), f"{len(shards)} shards for distribution shape {dist_shape}"

    def compose(parts, shape, placements_):
        if len(shape) == 1:
            return _compose_axis(parts, placements_[0])
        stride = math.prod(shape[1:])
        blocks = [compose(parts[i * stride : (i + 1) * stride], shape[1:], placements_[1:]) for i in range(shape[0])]
        return _compose_axis(blocks, placements_[0])

    return compose(shards, dist_shape, placements)


def _from_torch(tensor, mesh_device, placements):
    return ttnn.from_torch(
        tensor,
        device=mesh_device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.create_mesh_mapper(mesh_device, ttnn.MeshMapperConfig(placements)),
    )


def _row_parallel_matmul(mesh_device, w_rank, n_dim, k_dim):
    rows, cols = tuple(mesh_device.shape)
    m, k, n = 32, 64 * cols, 32 * rows * cols  # per device after reduce_scatter: a whole tile of N
    x = torch.randn(1, 1, m, k)
    w = torch.randn(k, n) if w_rank == 2 else torch.randn(1, 1, k, n)
    tt_x = _from_torch(x, mesh_device, [ttnn.PlacementReplicate(), ttnn.PlacementShard(3)])
    tt_w = _from_torch(w, mesh_device, [ttnn.PlacementShard(n_dim), ttnn.PlacementShard(k_dim)])
    return x @ w, ttnn.matmul(tt_x, tt_w)


@pytest.mark.parametrize("device_params", FABRIC_1D, indirect=True)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True, ids=["2x4"])
@pytest.mark.parametrize("w_rank, n_dim, k_dim, expected", WEIGHTS, ids=WEIGHT_IDS)
def test_all_reduce_of_row_parallel_matmul_composes(mesh_device, w_rank, n_dim, k_dim, expected):
    """all_reduce along the K axis replaces the placeholder with Replicate; the N Shard on axis 0 stays."""
    torch.manual_seed(0)
    expected_product, tt_out = _row_parallel_matmul(mesh_device, w_rank, n_dim, k_dim)
    assert _placements(tt_out) == expected

    reduced = ttnn.all_reduce(
        tt_out, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ttnn.Topology.Linear
    )

    assert _placements(reduced) == [expected[0], REPLICATE]
    assert_with_pcc(expected_product, _compose_by_label(reduced), 0.999)


@pytest.mark.parametrize("device_params", FABRIC_1D, indirect=True)
@pytest.mark.parametrize("mesh_device", [(2, 4)], indirect=True, ids=["2x4"])
@pytest.mark.parametrize("w_rank, n_dim, k_dim, expected", WEIGHTS, ids=WEIGHT_IDS)
def test_reduce_scatter_of_row_parallel_matmul_composes(mesh_device, w_rank, n_dim, k_dim, expected):
    """reduce_scatter of N along the K axis: each row's piece of N is split again across the row, which is row-major
    hierarchical sharding of N, the collapsed {rows * cols}, [Shard(3)]."""
    torch.manual_seed(0)
    expected_product, tt_out = _row_parallel_matmul(mesh_device, w_rank, n_dim, k_dim)
    assert _placements(tt_out) == expected

    scattered = ttnn.reduce_scatter(tt_out, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear)

    assert_with_pcc(expected_product, _compose_by_label(scattered), 0.999)
