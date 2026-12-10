# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import re

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.data_movement.docstring_support import (
    UnreadableDocstring,
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_sharded_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input

EXPERTS, NON_ZERO = 128, 32


def _routing_weights(dtype):
    """[1, EXPERTS] float64 weights: NON_ZERO of them non-zero, over the whole range of ``dtype``, and +0.0 for the
    others. Also returns the torch dtype that ``ttnn.from_torch`` takes for ``dtype``."""
    values = full_range_input((1, EXPERTS), dtype)
    wide = values.to(torch.float64)  # holds every value of these dtypes exactly
    candidates = wide[0].nonzero().flatten()  # -0.0 counts as zero here, so no kept weight is -0.0
    # The first candidates are +-inf and NaN, or the integer extremes; the others spread up to the last one.
    spread = torch.linspace(3, len(candidates) - 1, NON_ZERO - 3).round().long()
    kept = torch.cat([candidates[:3], candidates[spread]])
    weights = torch.zeros_like(wide)
    weights[0, kept] = wide[0, kept]
    return weights, values.dtype


def _check(output, expected, dtype, memory_config):
    assert output.dtype == dtype
    assert output.layout == ttnn.ROW_MAJOR_LAYOUT
    assert output.memory_config() == memory_config
    assert_exact(expected, ttnn.to_torch(output))


@pytest.mark.parametrize("output_buffer_type", docstring_interleaved_buffer_type_params(ttnn.moe_routing_remap))
@pytest.mark.parametrize("input_buffer_type", docstring_interleaved_buffer_type_params(ttnn.moe_routing_remap))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.moe_routing_remap))
def test_moe_routing_remap_docstring_supported_inputs(dtype, layout, input_buffer_type, output_buffer_type, device):
    """Runs every dtype, layout and interleaved buffer type the ttnn.moe_routing_remap docstring lists, for the input
    and the output, on a single device. There, expert_parallel_size is 1 along either cluster_axis, and the output
    equals the input. Runs the default memory configuration, a given one, and a preallocated output. The non-zero
    weights cover the whole range of the dtype, and are compared exactly."""
    check_readable(dtype, layout, input_buffer_type, output_buffer_type)
    input_memory_config = interleaved_memory_config(input_buffer_type)
    output_memory_config = interleaved_memory_config(output_buffer_type)

    expected, torch_dtype = _routing_weights(dtype)
    routing_weights = ttnn.from_torch(
        expected.to(torch_dtype), dtype=dtype, layout=layout, device=device, memory_config=input_memory_config
    )

    # By default the output takes the memory configuration of the input.
    output = ttnn.moe_routing_remap(
        routing_weights, non_zero_weight_size=NON_ZERO, expert_parallel_size=1, cluster_axis=0
    )
    _check(output, expected, dtype, input_memory_config)

    # A given memory_config sets the output's. The single device is also the only one along cluster_axis 1.
    output = ttnn.moe_routing_remap(
        routing_weights,
        non_zero_weight_size=NON_ZERO,
        expert_parallel_size=1,
        cluster_axis=1,
        memory_config=output_memory_config,
    )
    _check(output, expected, dtype, output_memory_config)

    # A preallocated output starts with values that differ from the expected output everywhere.
    preallocated = ttnn.from_torch(
        torch.where(expected == 1, 2, 1).to(torch_dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=output_memory_config,
    )
    output = ttnn.moe_routing_remap(
        routing_weights,
        non_zero_weight_size=NON_ZERO,
        expert_parallel_size=1,
        cluster_axis=0,
        memory_config=output_memory_config,
        optional_output_tensor=preallocated,
    )
    _check(preallocated, expected, dtype, output_memory_config)
    _check(output, expected, dtype, output_memory_config)


def _one_shard_memory_config(memory_layout, buffer_type):
    """A single shard, on core (0, 0) or DRAM bank 0, that holds the whole [1, EXPERTS] row."""
    check_readable(memory_layout, buffer_type)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    return ttnn.MemoryConfig(
        memory_layout, buffer_type, ttnn.ShardSpec(grid, (1, EXPERTS), ttnn.ShardOrientation.ROW_MAJOR)
    )


@pytest.mark.parametrize("memory_layout, buffer_type", docstring_sharded_params(ttnn.moe_routing_remap, "Sharded"))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.moe_routing_remap))
def test_moe_routing_remap_docstring_sharded_inputs(dtype, layout, memory_layout, buffer_type, device):
    """Runs every shard layout and buffer type the ttnn.moe_routing_remap docstring lists, with every dtype and layout
    it lists, on a single device: a sharded input, with its default output and with an interleaved memory_config, and
    an interleaved input with a sharded memory_config and a sharded preallocated output. The interleaved tensors use the
    same buffer type. The non-zero weights cover the whole range of the dtype, and are compared exactly."""
    check_readable(dtype, layout, memory_layout, buffer_type)
    sharded = _one_shard_memory_config(memory_layout, buffer_type)
    interleaved = interleaved_memory_config(buffer_type)
    expected, torch_dtype = _routing_weights(dtype)

    sharded_weights = ttnn.from_torch(
        expected.to(torch_dtype), dtype=dtype, layout=layout, device=device, memory_config=sharded
    )
    sharded = sharded_weights.memory_config()
    # By default the output takes the sharded memory configuration of the input.
    output = ttnn.moe_routing_remap(
        sharded_weights, non_zero_weight_size=NON_ZERO, expert_parallel_size=1, cluster_axis=0
    )
    _check(output, expected, dtype, sharded)
    output = ttnn.moe_routing_remap(
        sharded_weights,
        non_zero_weight_size=NON_ZERO,
        expert_parallel_size=1,
        cluster_axis=1,
        memory_config=interleaved,
    )
    _check(output, expected, dtype, interleaved)

    interleaved_weights = ttnn.from_torch(
        expected.to(torch_dtype), dtype=dtype, layout=layout, device=device, memory_config=interleaved
    )
    output = ttnn.moe_routing_remap(
        interleaved_weights,
        non_zero_weight_size=NON_ZERO,
        expert_parallel_size=1,
        cluster_axis=0,
        memory_config=sharded,
    )
    _check(output, expected, dtype, sharded)
    # A preallocated output starts with values that differ from the expected output everywhere.
    preallocated = ttnn.from_torch(
        torch.where(expected == 1, 2, 1).to(torch_dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=sharded,
    )
    output = ttnn.moe_routing_remap(
        interleaved_weights,
        non_zero_weight_size=NON_ZERO,
        expert_parallel_size=1,
        cluster_axis=0,
        memory_config=sharded,
        optional_output_tensor=preallocated,
    )
    _check(preallocated, expected, dtype, sharded)
    _check(output, expected, dtype, sharded)


def _docstring_most_experts():
    """The largest number of experts the ttnn.moe_routing_remap docstring allows."""
    match = re.search(r"``experts`` at most (\d+)", " ".join(ttnn.moe_routing_remap.__doc__.split()))
    if not match:
        return UnreadableDocstring("no '``experts`` at most <n>' in the ttnn.moe_routing_remap docstring")
    return int(match.group(1))


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.moe_routing_remap))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.moe_routing_remap))
def test_moe_routing_remap_docstring_most_experts(dtype, layout, buffer_type, device):
    """Runs the largest number of experts the ttnn.moe_routing_remap docstring allows, with non-zero weights at the
    first and the last experts, for every dtype, layout and interleaved buffer type it lists."""
    experts = _docstring_most_experts()
    check_readable(dtype, layout, buffer_type, experts)
    memory_config = interleaved_memory_config(buffer_type)
    expected = torch.zeros((1, experts), dtype=torch.float64)
    expected[0, [0, 1, experts // 2, experts - 2, experts - 1]] = torch.tensor([5, 4, 3, 2, 1], dtype=torch.float64)
    torch_dtype = full_range_input((8,), dtype).dtype
    routing_weights = ttnn.from_torch(
        expected.to(torch_dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )

    output = ttnn.moe_routing_remap(routing_weights, non_zero_weight_size=5, expert_parallel_size=1, cluster_axis=0)

    _check(output, expected, dtype, memory_config)


@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.moe_routing_remap))
def test_moe_routing_remap_docstring_negative_zero_weights(dtype, layout, device):
    """The ttnn.moe_routing_remap docstring allows -0.0 for the zero weights: they count as zero, so the same weights
    are kept, and the output holds 0 at their experts."""
    check_readable(dtype, layout)
    expected, torch_dtype = _routing_weights(dtype)
    weights = torch.where(expected == 0, torch.tensor(-0.0, dtype=torch.float64), expected)
    assert weights[expected == 0].signbit().all()
    routing_weights = ttnn.from_torch(weights.to(torch_dtype), dtype=dtype, layout=layout, device=device)

    output = ttnn.moe_routing_remap(
        routing_weights, non_zero_weight_size=NON_ZERO, expert_parallel_size=1, cluster_axis=0
    )

    _check(output, expected, dtype, routing_weights.memory_config())


def test_moe_routing_remap_rejects_more_than_65536_experts(device, expect_error):
    """The ttnn.moe_routing_remap docstring allows at most 65536 experts; 65537 raises instead of wrapping the expert
    index."""
    weights = torch.zeros(1, 65537)
    weights[0, :8] = 1
    routing_weights = ttnn.from_torch(weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "must be at most 65536"):
        ttnn.moe_routing_remap(routing_weights, 8, 1, 0)


@pytest.mark.parametrize(
    "memory_layout",
    [ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.TensorMemoryLayout.BLOCK_SHARDED],
    ids=["WIDTH", "BLOCK"],
)
def test_moe_routing_remap_rejects_a_row_split_over_shards(memory_layout, device, expect_error):
    """The ttnn.moe_routing_remap docstring lists only height sharding, where one shard holds the whole row: a
    ``memory_config`` and a ``routing_weights_tensor`` whose shards split the row raise."""
    weights = torch.zeros(1, 64)
    weights[0, :8] = 1
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    split = ttnn.MemoryConfig(
        memory_layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, (1, 32), ttnn.ShardOrientation.ROW_MAJOR)
    )
    routing_weights = ttnn.from_torch(weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "must hold the row of 64 experts in one page"):
        ttnn.moe_routing_remap(routing_weights, 8, 1, 0, memory_config=split)

    split_weights = ttnn.from_torch(
        weights, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=split
    )
    with expect_error(RuntimeError, "must hold its row of 64 experts in one page"):
        ttnn.moe_routing_remap(split_weights, 8, 1, 0)
