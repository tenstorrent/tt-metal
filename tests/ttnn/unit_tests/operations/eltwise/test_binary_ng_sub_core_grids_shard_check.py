# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Native L1 binary ops require the worker grid to cover all input and output shard cores."""

import pytest
import ttnn
import torch

from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc

pytestmark = pytest.mark.requires_grid_size((8, 7))

SHAPE = [1, 1, 32, 256]
SHARD_SHAPE = [32, 64]


def width_sharded_config():
    shard_spec = ttnn.ShardSpec(grid(0, 0, 3, 0), SHARD_SHAPE, ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec)


def sharded_pair(device):
    """One sharded input and its torch twin, plus a matching second operand."""
    torch.manual_seed(0)
    torch_a = torch.rand(SHAPE, dtype=torch.bfloat16)
    torch.manual_seed(1)
    torch_b = torch.rand(SHAPE, dtype=torch.bfloat16)

    memory_config = width_sharded_config()

    def to_dev(t):
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=memory_config,
        )

    return torch_a, torch_b, to_dev(torch_a), to_dev(torch_b)


def grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def torch_ref(ttnn_op):
    torch.manual_seed(0)
    torch_a = torch.rand(SHAPE, dtype=torch.bfloat16)
    torch.manual_seed(1)
    torch_b = torch.rand(SHAPE, dtype=torch.bfloat16)
    return torch.add(torch_a, torch_b) if ttnn_op is ttnn.add else torch.mul(torch_a, torch_b)


@pytest.mark.parametrize(
    "sub_core_grids",
    [
        # Overlaps the shard grid (0,0)-(3,0) but drops core (0,0): silent wrong values.
        grid(1, 0, 4, 0),
        # Disjoint from the shard grid: the whole output is wrong.
        grid(1, 1, 4, 4),
    ],
    ids=["overlaps_missing_a_shard_core", "disjoint"],
)
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.multiply], ids=["add", "multiply"])
def test_binary_ng_sub_core_grids_must_contain_shard_cores(ttnn_op, sub_core_grids, device, expect_error):
    torch_a, _, a, b = sharded_pair(device)
    assert a.memory_config().shard_spec is not None, "test setup must produce a legacy 2-D shard spec"

    with expect_error(RuntimeError, "must contain all shard cores"):
        ttnn_op(a, b, sub_core_grids=sub_core_grids)


@pytest.mark.parametrize("output_arg", ["memory_config", "output_tensor"])
@pytest.mark.parametrize(
    "ttnn_op, torch_op", [(ttnn.add, torch.add), (ttnn.multiply, torch.mul)], ids=["add", "multiply"]
)
def test_binary_ng_sub_core_grids_must_contain_output_shard_cores(ttnn_op, torch_op, output_arg, device, expect_error):
    values = torch.arange(SHAPE[-2] * SHAPE[-1]).reshape(SHAPE)
    torch_a = values.remainder(7).to(torch.bfloat16)
    torch_b = values.remainder(5).add(1).to(torch.bfloat16)

    def to_dev(t, memory_config):
        return ttnn.from_torch(
            t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
        )

    # L1 interleaved inputs take the native path with this output config.
    a = to_dev(torch_a, ttnn.L1_MEMORY_CONFIG)
    b = to_dev(torch_b, ttnn.L1_MEMORY_CONFIG)
    memory_config = width_sharded_config()
    if output_arg == "memory_config":
        kwargs = {"memory_config": memory_config}
        output_name = "the output memory config"
    else:
        kwargs = {"output_tensor": to_dev(torch.zeros_like(torch_a), memory_config)}
        output_name = "the output tensor"

    with expect_error(RuntimeError, f"must contain all shard cores of {output_name}"):
        ttnn_op(a, b, sub_core_grids=grid(1, 0, 4, 0), **kwargs)

    out = ttnn_op(a, b, sub_core_grids=grid(0, 0, 3, 0), **kwargs)
    assert torch.equal(ttnn.to_torch(out), torch_op(torch_a, torch_b))


def test_binary_ng_sub_core_grids_uneven_output_shards_accept_any_grid(device):
    # 8 tile columns in shards of 3: an uneven output is written through the TensorAccessor, from any worker core.
    values = torch.arange(SHAPE[-2] * SHAPE[-1]).reshape(SHAPE)
    torch_a = values.remainder(7).to(torch.bfloat16)
    torch_b = values.remainder(5).add(1).to(torch.bfloat16)
    a, b = (
        ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
        for t in (torch_a, torch_b)
    )
    shard_spec = ttnn.ShardSpec(grid(0, 0, 2, 0), [32, 96], ttnn.ShardOrientation.ROW_MAJOR)
    memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec)

    out = ttnn.add(a, b, memory_config=memory_config, sub_core_grids=grid(1, 0, 3, 0))

    assert torch.equal(ttnn.to_torch(out), torch_a + torch_b)


@pytest.mark.parametrize(
    "sub_core_grids",
    [
        # A superset of the shard grid, the shard grid itself, and no grid at all all keep the result.
        None,
        grid(0, 0, 7, 0),
        grid(0, 0, 3, 0),
        grid(0, 0, 7, 6),
    ],
    ids=["no_grid", "superset", "equal_to_shard_grid", "whole_grid"],
)
@pytest.mark.parametrize("ttnn_op", [ttnn.add, ttnn.multiply], ids=["add", "multiply"])
def test_binary_ng_sub_core_grids_containing_shard_cores_stay_exact(ttnn_op, sub_core_grids, device):
    torch_a, _, a, b = sharded_pair(device)

    # Sibling with no grid: the grid must not move a single value.
    ref = ttnn_op(a, b)

    kwargs = {} if sub_core_grids is None else {"sub_core_grids": sub_core_grids}
    out = ttnn_op(a, b, **kwargs)

    # A binary op defaults its output memory config to the input's sharded one, so only compare it
    # against the sibling rather than asserting a layout the caller never asked for.
    assert out.memory_config() == ref.memory_config()
    assert_equal(ttnn.to_torch(ref), ttnn.to_torch(out))
    assert_with_pcc(torch_ref(ttnn_op), ttnn.to_torch(out))


@pytest.mark.parametrize(
    "sub_core_grids",
    [
        None,
        grid(0, 0, 7, 0),
        grid(0, 0, 3, 0),
    ],
    ids=["no_grid", "superset", "equal_to_shard_grid"],
)
def test_binary_ng_interleaved_output_stays_interleaved(sub_core_grids, device):
    # With an explicit interleaved output the layout really must come back interleaved, and the grid
    # must not move a single value.
    torch.manual_seed(0)
    torch_a = torch.rand(SHAPE, dtype=torch.bfloat16)
    torch.manual_seed(1)
    torch_b = torch.rand(SHAPE, dtype=torch.bfloat16)
    a = ttnn.from_torch(torch_a, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    b = ttnn.from_torch(torch_b, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    assert not a.is_sharded()

    ref = ttnn.add(a, b, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    kwargs = {} if sub_core_grids is None else {"sub_core_grids": sub_core_grids}
    out = ttnn.add(a, b, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs)

    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert_equal(ttnn.to_torch(ref), ttnn.to_torch(out))
    assert_with_pcc(torch_a + torch_b, ttnn.to_torch(out))
