# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import pytest

import torch

import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc, assert_equal
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_exact,
    full_range_input,
    height_sharded_l1_config,
    int8_with_min_value,
)
from tt_py_test_utils_common.utility_functions import is_watcher_enabled, is_n300

torch.manual_seed(0)


def random_torch_tensor(dtype, shape):
    if dtype == ttnn.uint16:
        return torch.randint(0, 100, shape).to(torch.int16)
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    if dtype == ttnn.uint32:
        return torch.randint(0, 2**31, shape, dtype=torch.int32)
    return torch.rand(shape).bfloat16().float()


@pytest.mark.parametrize(
    "concat_spec",
    [
        ([[1, 1, 4, 4], [1, 1, 4, 4]], -1),
        ([[96], [96]], 0),  # 1D tiled tensors
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32])
def test_tiled_concat(device, concat_spec, dtype):
    shapes, dim = concat_spec
    torch_input_tensors = [random_torch_tensor(dtype, shape) for shape in shapes]
    torch_output_tensor = torch.concat(torch_input_tensors, dim=dim)

    input_tensors = [
        ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)
        for torch_input_tensor in torch_input_tensors
    ]

    output = ttnn.concat(input_tensors, dim=dim)
    output = ttnn.to_torch(output)

    assert_equal(torch_output_tensor, output)


# Width concat of tile-layout tensors whose last dim is not tile-aligned.
# These route through the native tiled-unaligned concat (untilize -> row assembly -> retilize
# streamed in 32-row bands), which must drop each input's width padding, zero-fill the
# output's, and stay bit-exact -- with no row-major intermediates or DRAM staging.
@pytest.mark.parametrize(
    "shapes",
    [
        [[96, 100], [96, 60], [96, 7]],  # unequal unaligned widths
        [[32, 5], [32, 5], [32, 5]],  # output narrower than one tile
        [[32, 31], [32, 33]],  # unaligned inputs, tile-aligned output (31 + 33 = 64)
        [[64, 100], [64, 64], [64, 100]],  # mix of unaligned and aligned inputs
        [[50, 100], [50, 100]],  # height not tile-aligned either
        [[2, 3, 64, 100], [2, 3, 64, 100]],  # rank 4
        [[1, 7, 100], [1, 7, 100]],  # rank 3, tiny height
        [[2500, 100]] * 5,  # tall, many inputs, uneven core split
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_tiled_concat_unaligned_width(device, shapes, dtype):
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch_input_tensors = [torch.rand(shape, dtype=torch_dtype) for shape in shapes]
    torch_output_tensor = torch.concat(torch_input_tensors, dim=-1)

    input_tensors = [
        ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
        for torch_input_tensor in torch_input_tensors
    ]

    output = ttnn.concat(input_tensors, dim=-1, memory_config=ttnn.L1_MEMORY_CONFIG)
    output = ttnn.to_torch(output)

    assert_equal(torch_output_tensor, output)


def test_tiled_concat_unaligned_width_program_cache(device):
    shapes = [[64, 100], [64, 60]]
    entries_after_first = None
    live_tensors = []
    for iteration in range(2):
        torch_inputs = [torch.rand(shape, dtype=torch.bfloat16) for shape in shapes]
        inputs = [
            ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
            for x in torch_inputs
        ]
        live_tensors.extend(inputs)

        output = ttnn.concat(inputs, dim=-1, memory_config=ttnn.L1_MEMORY_CONFIG)
        assert_equal(torch.concat(torch_inputs, dim=-1), ttnn.to_torch(output))

        if iteration == 0:
            entries_after_first = device.num_program_cache_entries()
        else:
            assert (
                device.num_program_cache_entries() == entries_after_first
            ), "second invocation must reuse the cached program"


@pytest.mark.parametrize(
    "shapes, dtype",
    [
        ([[64, 100], [64, 100]], ttnn.int32),
        ([[32, 33]] * 40, ttnn.bfloat16),  # above the native path's input-count cap
    ],
)
def test_tiled_concat_unaligned_width_fallback(device, shapes, dtype):
    torch_input_tensors = [random_torch_tensor(dtype, shape) for shape in shapes]
    torch_output_tensor = torch.concat(torch_input_tensors, dim=-1)

    input_tensors = [
        ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)
        for torch_input_tensor in torch_input_tensors
    ]

    output = ttnn.concat(input_tensors, dim=-1)
    output = ttnn.to_torch(output)

    assert_equal(torch_output_tensor, output)


@pytest.mark.parametrize("height", [20, 32])
@pytest.mark.parametrize("width", [4, 32])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32])
def test_concat(device, height, width, dim, dtype):
    torch_input_tensor_a = random_torch_tensor(dtype, (height, width))
    torch_input_tensor_b = random_torch_tensor(dtype, (height, width))
    torch_output_tensor = torch.concat([torch_input_tensor_a, torch_input_tensor_b], dim=dim)

    input_tensor_a = ttnn.from_torch(torch_input_tensor_a, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)
    input_tensor_b = ttnn.from_torch(torch_input_tensor_b, layout=ttnn.TILE_LAYOUT, device=device, dtype=dtype)

    output = ttnn.concat([input_tensor_a, input_tensor_b], dim=dim)
    output = ttnn.to_torch(output)

    assert_equal(torch_output_tensor, output)


def test_concat_size_switches(device):
    def to_tt(t, device):
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    # 1) decode-shape concat — caches a program
    a = torch.rand(1, 1, 1, 64, dtype=torch.bfloat16)
    tt_a = to_tt(a, device)
    ttnn.concat([tt_a, tt_a], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    # 2) prefill-shape concat — CRASH on this one
    b = torch.rand(1, 4, 64, 64, dtype=torch.bfloat16)
    c = torch.rand(1, 4, 64, 64, dtype=torch.bfloat16)
    tt_b, tt_c = to_tt(b, device), to_tt(c, device)
    ttnn.concat([tt_b, tt_c], dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize(
    "inputs, output_shard_shape, shard_grid, strategy, layout, cache_mode",
    (
        (
            [((1, 1, 160, 32), (80, 32)), ((1, 1, 160, 32), (80, 32))],
            (80, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ROW_MAJOR_LAYOUT,
            False,
        ),
        (
            [((1, 1, 160, 32), (80, 32)), ((1, 1, 160, 16), (80, 16))],
            (80, 48),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ROW_MAJOR_LAYOUT,
            False,
        ),
        (
            [((1, 1, 25600, 64), (512, 64)), ((1, 1, 25600, 64), (512, 64))],
            (512, 128),
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 5)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 6), ttnn.CoreCoord(1, 6)),
                }
            ),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ROW_MAJOR_LAYOUT,
            False,
        ),
        pytest.param(
            [((1, 1, 25600, 64), (512, 64)), ((1, 1, 25600, 64), (512, 64))],
            (512, 128),
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 5)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 6), ttnn.CoreCoord(1, 6)),
                }
            ),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ROW_MAJOR_LAYOUT,
            True,
        ),
        (
            [((1, 1, 16, 16), (8, 16)), ((1, 1, 16, 16), (8, 16)), ((1, 1, 16, 16), (8, 16))],
            (8, 48),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ROW_MAJOR_LAYOUT,
            False,
        ),
        (
            [((1, 1, 16, 16), (8, 16)), ((1, 1, 16, 16), (8, 16)), ((1, 1, 16, 16), (8, 16))],
            (8, 48),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ROW_MAJOR_LAYOUT,
            True,
        ),
        (
            [((1, 1, 8, 64), (8, 16)), ((1, 1, 7, 64), (7, 16)), ((1, 1, 23, 64), (23, 16))],
            (38, 16),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.ShardStrategy.WIDTH,
            ttnn.ROW_MAJOR_LAYOUT,
            False,
        ),
        (
            [((1, 1, 8, 64), (8, 16)), ((1, 1, 7, 64), (7, 16)), ((1, 1, 23, 64), (23, 16))],
            (38, 16),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
            ttnn.ShardStrategy.WIDTH,
            ttnn.ROW_MAJOR_LAYOUT,
            True,
        ),
        (
            [((1, 1, 256, 96), (64, 96)), ((1, 1, 256, 64), (64, 64)), ((1, 1, 256, 32), (64, 32))],
            (64, 192),
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1)),
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(2, 0)),
                }
            ),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.TILE_LAYOUT,
            False,
        ),
        (
            [((1, 1, 32, 512), (32, 64)), ((1, 1, 64, 512), (64, 64)), ((1, 1, 96, 512), (96, 64))],
            (192, 64),
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3)),
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(2, 1)),
                }
            ),
            ttnn.ShardStrategy.WIDTH,
            ttnn.TILE_LAYOUT,
            False,
        ),
        # Regression test for HEIGHT_SHARDED concat hang (unet decoder_2 op 32)
        (
            [((1, 1, 4096, 256), (64, 256)), ((1, 1, 4096, 256), (64, 256))],
            (64, 512),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))}),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.TILE_LAYOUT,
            False,
        ),
    ),
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32])
def test_sharded_concat(device, inputs, output_shard_shape, shard_grid, strategy, layout, cache_mode, dtype):
    if not cache_mode:
        device.disable_and_clear_program_cache()

    dim = 2 if strategy == ttnn.ShardStrategy.WIDTH else 3

    def _gen_inputs(input_specs):
        input_tensors = []
        for input_spec in input_specs:
            shape, shard_shape = input_spec
            input_sharded_memory_config = ttnn.create_sharded_memory_config(
                shard_shape,
                core_grid=shard_grid,
                strategy=strategy,
                use_height_and_width_as_shard_shape=True,
            )
            torch_input_tensor = random_torch_tensor(dtype, shape)
            input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device, dtype=dtype)
            input_tensor = ttnn.to_memory_config(input_tensor, input_sharded_memory_config)
            input_tensors.append((torch_input_tensor, input_tensor))
        return input_tensors

    output_sharded_memory_config = ttnn.create_sharded_memory_config(
        output_shard_shape,
        core_grid=shard_grid,
        strategy=strategy,
        use_height_and_width_as_shard_shape=True,
    )

    input_tensors = _gen_inputs(inputs)
    torch_output_tensor = torch.concat([torch_tensor for torch_tensor, _ in input_tensors], dim=dim)
    output = ttnn.concat([tensor for _, tensor in input_tensors], dim=dim, memory_config=output_sharded_memory_config)
    output = ttnn.to_torch(output)
    assert_equal(torch_output_tensor, output)

    # If cache mode is enabled, run the second set of input tensors to verify buffers are updated when cache hits.
    if not cache_mode:
        return

    input_tensors_2 = _gen_inputs(inputs)
    torch_output_tensor_2 = torch.concat([torch_tensor for torch_tensor, _ in input_tensors_2], dim=dim)
    output_2 = ttnn.concat(
        [tensor for _, tensor in input_tensors_2], dim=dim, memory_config=output_sharded_memory_config
    )
    output_2 = ttnn.to_torch(output_2)
    assert_equal(torch_output_tensor_2, output_2)


@pytest.mark.parametrize("dim", [3])
@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.bfloat8_b])
@pytest.mark.parametrize(
    "input_shapes, output_shape, core_grid, layout",
    (
        (((1, 1, 1, 32), (1, 1, 1, 32)), (1, 1, 1, 64), ttnn.CoreGrid(x=1, y=1), ttnn.ROW_MAJOR_LAYOUT),
        (((1, 1, 1, 32), (1, 1, 1, 64)), (1, 1, 1, 96), ttnn.CoreGrid(x=1, y=1), ttnn.ROW_MAJOR_LAYOUT),
        (((1, 1, 1, 64), (1, 1, 1, 32)), (1, 1, 1, 96), ttnn.CoreGrid(x=1, y=1), ttnn.ROW_MAJOR_LAYOUT),
        (((1, 1, 1024, 64), (1, 1, 1024, 32)), (1, 1, 1024, 96), ttnn.CoreGrid(x=4, y=1), ttnn.ROW_MAJOR_LAYOUT),
        (((1, 1, 256, 64), (1, 1, 256, 128)), (1, 1, 256, 192), ttnn.CoreGrid(x=8, y=1), ttnn.ROW_MAJOR_LAYOUT),
        (((1, 1, 32, 32), (1, 1, 32, 32)), (1, 1, 32, 64), ttnn.CoreGrid(x=1, y=1), ttnn.TILE_LAYOUT),
        (((1, 1, 32, 64), (1, 1, 32, 64)), (1, 1, 32, 128), ttnn.CoreGrid(x=1, y=1), ttnn.TILE_LAYOUT),
        (((1, 1, 256, 64), (1, 1, 256, 128)), (1, 1, 256, 192), ttnn.CoreGrid(x=8, y=1), ttnn.TILE_LAYOUT),
        (((1, 1, 512, 64), (1, 1, 512, 128)), (1, 1, 512, 192), ttnn.CoreGrid(x=8, y=1), ttnn.TILE_LAYOUT),
        (((1, 1, 512, 128), (1, 1, 512, 64)), (1, 1, 512, 192), ttnn.CoreGrid(x=8, y=1), ttnn.TILE_LAYOUT),
    ),
)
def test_sharded_concat_with_groups(device, input_shapes, output_shape, dim, groups, dtype, core_grid, layout):
    # Test failing with watcher enabled on N300 only
    if (
        is_watcher_enabled()
        and is_n300()
        and input_shapes == ((1, 1, 512, 128), (1, 1, 512, 64))
        and output_shape == (1, 1, 512, 192)
        and core_grid == ttnn.CoreGrid(x=8, y=1)
        and layout == ttnn.TILE_LAYOUT
        and dtype == ttnn.int32
        and groups == 1
        and dim == 3
    ):
        pytest.skip("Test is hanging with watcher enabled github issue #29557")

    torch_input_tensors = [random_torch_tensor(dtype, shapes) for idx, shapes in enumerate(input_shapes)]

    if dtype == ttnn.bfloat8_b and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("Cannot use bfloat8 with RM layout")

    if layout == ttnn.TILE_LAYOUT and (input_shapes[0][-1] // groups < 16 or input_shapes[1][-1] // groups < 16):
        pytest.xfail("Group size < 16 is currently not supported for tiled inputs")

    expected = ttnn.concat.golden_function(torch_input_tensors, dim, groups)

    sharded_memory_configs = [
        ttnn.create_sharded_memory_config(
            x.shape, core_grid, ttnn.ShardStrategy.HEIGHT, ttnn.ShardOrientation.ROW_MAJOR
        )
        for x in torch_input_tensors
    ]
    ttnn_input_tensors = [
        ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
        for x, memory_config in zip(torch_input_tensors, sharded_memory_configs)
    ]

    output_memory_config = ttnn.create_sharded_memory_config(output_shape, core_grid, ttnn.ShardStrategy.HEIGHT)
    z = ttnn.concat(
        [ttnn_input_tensors[0], ttnn_input_tensors[1]], dim=dim, memory_config=output_memory_config, groups=groups
    )

    actual = ttnn.to_torch(z)
    if dtype == ttnn.bfloat8_b:
        assert_with_pcc(expected, actual, 0.99)
    else:
        assert_equal(expected, actual)


@pytest.mark.parametrize(
    "inputs, output_shard_shape, shard_grid, strategy, layout",
    (
        (
            # width concat, HEIGHT_SHARDED
            [((1, 1, 64, 32), (32, 32)), ((1, 1, 64, 32), (32, 32))],
            (32, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.TILE_LAYOUT,
        ),
        (
            # height concat, WIDTH_SHARDED
            [((1, 1, 32, 64), (32, 32)), ((1, 1, 32, 64), (32, 32))],
            (64, 32),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
            ttnn.ShardStrategy.WIDTH,
            ttnn.TILE_LAYOUT,
        ),
        (
            # width concat, HEIGHT_SHARDED, row-major: RM height-sharded pages span the full
            # tensor width, so these flow through the generic factory natively
            [((1, 1, 32, 32), (16, 32)), ((1, 1, 32, 32), (16, 32))],
            (16, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
            ttnn.ShardStrategy.HEIGHT,
            ttnn.ROW_MAJOR_LAYOUT,
        ),
        (
            # height concat, WIDTH_SHARDED, row-major: a width-sharded RM output pages by
            # shard width, so this must be staged through an interleaved result
            [((1, 1, 32, 64), (32, 32)), ((1, 1, 32, 64), (32, 32))],
            (64, 32),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
            ttnn.ShardStrategy.WIDTH,
            ttnn.ROW_MAJOR_LAYOUT,
        ),
    ),
)
@pytest.mark.parametrize(
    "input_buffer_types",
    [
        (ttnn.BufferType.DRAM, ttnn.BufferType.DRAM),
        (ttnn.BufferType.L1, ttnn.BufferType.DRAM),
        (ttnn.BufferType.DRAM, ttnn.BufferType.L1),
        (ttnn.BufferType.L1, ttnn.BufferType.L1),
    ],
    ids=["dram_dram", "l1_dram", "dram_l1", "l1_l1"],
)
@pytest.mark.parametrize("output_is_sharded", [False, True])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_dram_sharded_concat(
    device, inputs, output_shard_shape, shard_grid, strategy, layout, input_buffer_types, output_is_sharded, dtype
):
    if all(buffer_type == ttnn.BufferType.L1 for buffer_type in input_buffer_types) and not output_is_sharded:
        pytest.skip("No DRAM sharding on either side; covered by test_sharded_concat")

    dim = 2 if strategy == ttnn.ShardStrategy.WIDTH else 3

    def shard_config(shard_shape, buffer_type):
        tensor_memory_layout = (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED
            if strategy == ttnn.ShardStrategy.HEIGHT
            else ttnn.TensorMemoryLayout.WIDTH_SHARDED
        )
        shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(tensor_memory_layout, buffer_type, shard_spec)

    assert len(inputs) == len(input_buffer_types)
    input_tensors = []
    for (shape, shard_shape), buffer_type in zip(inputs, input_buffer_types):
        torch_input_tensor = random_torch_tensor(dtype, shape)
        input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device, dtype=dtype)
        input_tensor = ttnn.to_memory_config(input_tensor, shard_config(shard_shape, buffer_type))
        input_tensors.append((torch_input_tensor, input_tensor))

    torch_output_tensor = torch.concat([t for t, _ in input_tensors], dim=dim)

    if output_is_sharded:
        output_memory_config = shard_config(output_shard_shape, ttnn.BufferType.DRAM)
    else:
        output_memory_config = ttnn.DRAM_MEMORY_CONFIG

    output = ttnn.concat([tensor for _, tensor in input_tensors], dim=dim, memory_config=output_memory_config)
    assert output.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert output.memory_config().is_sharded() == output_is_sharded
    output = ttnn.to_torch(output)
    assert_equal(torch_output_tensor, output)


@pytest.mark.parametrize("groups", [2, 4])
@pytest.mark.parametrize(
    "shape, shard_shape, memory_layout, layout",
    (
        ((1, 1, 64, 64), (32, 64), ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.TILE_LAYOUT),
        ((1, 1, 32, 64), (32, 32), ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.ROW_MAJOR_LAYOUT),
    ),
    ids=["tile_height_sharded", "rm_width_sharded"],
)
def test_dram_sharded_concat_groups_rejected(device, expect_error, groups, shape, shard_shape, memory_layout, layout):
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    dram_config = ttnn.MemoryConfig(
        memory_layout,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )

    input_tensors = []
    for _ in range(2):
        torch_input_tensor = random_torch_tensor(ttnn.bfloat16, shape)
        input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device, dtype=ttnn.bfloat16)
        input_tensors.append(ttnn.to_memory_config(input_tensor, dram_config))

    with expect_error(RuntimeError, "Groups > 1 is not supported for DRAM-sharded concat"):
        ttnn.concat(input_tensors, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG, groups=groups)


@pytest.mark.parametrize("dim", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32])
def test_concat_5d(device, dim, dtype):
    torch_input_tensor = random_torch_tensor(dtype, (1, 1, 1, 1, 2))
    torch_result = torch.cat([torch_input_tensor, torch_input_tensor], dim=dim)

    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, dtype=dtype)
    ttnn_result = ttnn.concat([ttnn_input_tensor, ttnn_input_tensor], dim=dim)
    ttnn_result = ttnn.to_torch(ttnn_result)
    assert_equal(torch_result, ttnn_result)


@pytest.mark.parametrize(
    "core_grid, hw, channels1, channels2, shard_height",
    (
        (
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1)),
                }
            ),
            96,
            64,
            32,
            64,
        ),
    ),
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32])
def test_concat_sharded_pad(device, core_grid, hw, channels1, channels2, shard_height, dtype):
    shape1 = [1, 1, hw, channels1]
    shape2 = [1, 1, hw, channels2]

    shape1_shard_shape = (shard_height, channels1)
    shape1_shard_spec = ttnn.ShardSpec(core_grid, shape1_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    shape1_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shape1_shard_spec
    )
    torch_input_tensor1 = random_torch_tensor(dtype, shape1)
    ttnn_input_tensor1 = ttnn.from_torch(torch_input_tensor1, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn_input_tensor1 = ttnn.to_device(ttnn_input_tensor1, device, memory_config=shape1_memory_config)

    shape2_shard_shape = (shard_height, channels2)
    shape2_shard_spec = ttnn.ShardSpec(core_grid, shape2_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    shape2_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shape2_shard_spec
    )
    torch_input_tensor2 = random_torch_tensor(dtype, shape2)
    ttnn_input_tensor2 = ttnn.from_torch(torch_input_tensor2, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn_input_tensor2 = ttnn.to_device(ttnn_input_tensor2, device, memory_config=shape2_memory_config)

    output_shard_shape = (shard_height, channels1 + channels2)
    output_shard_spec = ttnn.ShardSpec(core_grid, output_shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    output_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, output_shard_spec
    )

    actual = ttnn.concat(
        [ttnn_input_tensor1, ttnn_input_tensor2],
        dim=-1,
        memory_config=output_memory_config,
    )
    expected = torch.concat([torch_input_tensor1, torch_input_tensor2], dim=-1)
    assert_equal(expected, ttnn.to_torch(actual))


@pytest.mark.parametrize("input_shapes", [(32, 96), (31, 95), (1023, 1023), (64, 31), (127, 32), (7, 1), (1, 1)])
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_concat_1d(device, layout, dim, input_shapes):
    a = torch.randn(input_shapes[0], dtype=torch.bfloat16)
    b = torch.randn(input_shapes[1], dtype=torch.bfloat16)
    torch_output_tensor = torch.concat([a, b], dim=dim)

    in1 = ttnn.from_torch(a, dtype=ttnn.bfloat16, device=device, layout=layout)
    in2 = ttnn.from_torch(b, dtype=ttnn.bfloat16, device=device, layout=layout)

    output = ttnn.concat([in1, in2], dim=dim)
    output = ttnn.to_torch(output)

    assert_equal(torch_output_tensor, output)


TWO_CORE_GRID = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})


@pytest.mark.parametrize(
    "num_inputs, shapes, dim, layout, sub_core_grids",
    [
        # 47 is the most inputs one concat kernel takes; 48 is the first count that is batched.
        (47, [(1,)], 0, ttnn.TILE_LAYOUT, None),
        (48, [(1,)], 0, ttnn.TILE_LAYOUT, None),
        (100, [(1,)], 0, ttnn.TILE_LAYOUT, None),
        # Row-major reader. Split over the full grid, cores start mid-block and cross input boundaries.
        (33, [(1, 1, 8, 64)], 2, ttnn.ROW_MAJOR_LAYOUT, None),
        (119, [(1, 1, 8, 64)], 2, ttnn.ROW_MAJOR_LAYOUT, None),
        # Each core reads more than one output block, so it wraps from the last input back to the first
        # after starting mid-block. Inputs cycle through the shapes, so they have different page counts.
        (33, [(1, 131, 32, 32), (1, 131, 64, 32), (1, 131, 96, 32)], 2, ttnn.TILE_LAYOUT, None),
        (33, [(1, 131, 1, 64), (1, 131, 2, 64), (1, 131, 3, 64)], 2, ttnn.ROW_MAJOR_LAYOUT, None),
        (33, [(1, 7, 32, 32), (1, 7, 64, 32), (1, 7, 96, 32)], 2, ttnn.TILE_LAYOUT, TWO_CORE_GRID),
        (33, [(1, 7, 1, 64), (1, 7, 2, 64), (1, 7, 3, 64)], 2, ttnn.ROW_MAJOR_LAYOUT, TWO_CORE_GRID),
        # Every other input is empty along dim, so the reader has to step past 0-page blocks.
        (33, [(1, 1, 8, 64), (1, 1, 0, 64)], 2, ttnn.ROW_MAJOR_LAYOUT, None),
    ],
)
def test_concat_many_inputs(device, num_inputs, shapes, dim, layout, sub_core_grids):
    """
    Regression test for concat with many interleaved inputs.
    TILE: hung at 48+ inputs with ETH dispatch on N300; fixed by commit 85d11279d27 (re-calculated batch size).
    TILE and ROW_MAJOR: above 32 inputs the readers' per-input stack frame overwrote TLS on Quasar
    (abort at 33-36 inputs, hang at 40+), #59906.
    Every input is distinct, so a reader that reads the wrong input or page shows up as a mismatch.
    """
    torch_inputs = [
        torch.rand(shapes[i % len(shapes)], dtype=torch.float32).to(torch.bfloat16) for i in range(num_inputs)
    ]
    torch_expected = torch.concat(torch_inputs, dim=dim)

    input_tensors = []
    for torch_input in torch_inputs:
        input_tensor = ttnn.from_torch(
            torch_input,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if layout == ttnn.TILE_LAYOUT:
            tiled_tensor = ttnn.to_layout(input_tensor, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(input_tensor)
            input_tensor = tiled_tensor
        input_tensors.append(input_tensor)

    output_tensor = ttnn.concat(
        input_tensors, dim=dim, memory_config=ttnn.DRAM_MEMORY_CONFIG, sub_core_grids=sub_core_grids
    )
    for input_tensor in input_tensors:
        ttnn.deallocate(input_tensor)

    output_host = ttnn.to_torch(output_tensor)
    assert_equal(torch_expected, output_host)


@pytest.mark.parametrize(
    "input_shapes,dim",
    [
        (((1, 1, 32, 1024), (1, 1, 32, 1024)), 3),
        (((1, 1, 32, 64), (1, 1, 32, 96)), 3),
        (((1, 1, 64, 32), (1, 1, 64, 64)), 3),
        (((1, 1, 128, 128), (1, 1, 128, 256)), 3),
        (((1, 1, 256, 512), (1, 1, 256, 256)), 3),
        (((1, 1, 32, 1024), (1, 1, 32, 1024)), 0),
        (((1, 1, 32, 64), (1, 1, 32, 64)), 0),
    ],
)
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "sub_core_grids",
    [
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))}),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(4, 7))}),
    ],
)
@pytest.mark.parametrize(
    "memory_config",
    [
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    ],
)
def test_concat_sub_core_grids(device, layout, dim, input_shapes, sub_core_grids, memory_config):
    shape_a, shape_b = input_shapes
    a = torch.randn(shape_a, dtype=torch.bfloat16)
    b = torch.randn(shape_b, dtype=torch.bfloat16)
    torch_output_tensor = torch.concat([a, b], dim=dim)

    # Create input tensors with interleaved memory config
    in1 = ttnn.from_torch(a, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=memory_config)
    in2 = ttnn.from_torch(b, dtype=ttnn.bfloat16, device=device, layout=layout, memory_config=memory_config)

    # Run concat with sub_core_grids
    output = ttnn.concat([in1, in2], dim=dim, memory_config=memory_config, sub_core_grids=sub_core_grids)
    output = ttnn.to_torch(output)

    assert_equal(torch_output_tensor, output)


ONE_CORE = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
ROW_OF_3 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(2, 1))})


@pytest.mark.parametrize(
    "input_shapes, dim",
    [
        (((1, 1, 33, 129), (1, 1, 33, 129)), 2),
        (((1, 2, 50, 70), (1, 2, 50, 70)), 2),
        (((5, 20, 4), (5, 20, 4)), 1),
        (((20, 4), (20, 4)), 0),
        (((1, 1, 1, 2048), (1, 1, 1, 2048)), 2),
        (((1, 1, 7, 64), (1, 1, 40, 64)), 2),
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize(
    "sub_core_grids",
    [ONE_CORE, ROW_OF_3, ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))})],
    ids=["one_core", "row_of_3", "8x8"],
)
def test_concat_sub_core_grids_tile_padding_on_concat_dim(device, input_shapes, dim, dtype, sub_core_grids):
    """A tiled concat along dim -2 places whole tiles, so the padding rows of an input whose height is not a
    multiple of 32 would land inside the output; with sub_core_grids they must be dropped as on the default path."""
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch_inputs = [torch.randn(shape, dtype=torch_dtype) for shape in input_shapes]
    tt_inputs = [ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device) for t in torch_inputs]

    output = ttnn.concat(tt_inputs, dim=dim, sub_core_grids=sub_core_grids)

    assert_equal(torch.concat(torch_inputs, dim=dim), ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.uint8, ttnn.bfloat8_b])
def test_concat_sub_core_grids_preserves_padded_tile_dtype(device, dtype):
    a = torch.ones((1, 1, 7, 64))
    b = torch.full((1, 1, 40, 64), 2.0)
    tt_inputs = [ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device) for t in [a, b]]

    output = ttnn.concat(tt_inputs, dim=2, sub_core_grids=ONE_CORE)

    assert output.dtype == dtype
    assert_equal(torch.cat([a, b], dim=2), ttnn.to_torch(output).float())


def test_concat_sub_core_grids_strips_explicit_tile_padding(device):
    inputs = [torch.full((1, 1, 32, 64), value, dtype=torch.bfloat16) for value in [1.0, 2.0]]
    row_major = [ttnn.from_torch(t, device=device) for t in inputs]
    tiled = [ttnn.tilize_with_val_padding(t, [1, 1, 64, 64], 0.0) for t in row_major]

    output = ttnn.concat(tiled, dim=2, sub_core_grids=ONE_CORE)

    assert_equal(torch.cat(inputs, dim=2), ttnn.to_torch(output))


def test_concat_sub_core_grids_mixed_layouts(device):
    a = torch.ones((1, 1, 32, 64), dtype=torch.bfloat16)
    b = torch.full((1, 1, 1, 64), 2.0, dtype=torch.bfloat16)
    tile = ttnn.from_torch(a, layout=ttnn.TILE_LAYOUT, device=device)
    row_major = ttnn.from_torch(b, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output = ttnn.concat([tile, row_major], dim=2, sub_core_grids=ONE_CORE)

    assert_equal(torch.cat([a, b], dim=2), ttnn.to_torch(output))


def test_concat_sub_core_grids_replicated_rows(device):
    """32 copies of one row stacked along dim -2 on a sub-grid, the way a batch is built from a single row."""
    row = torch.randn(1, 1, 1, 4096, dtype=torch.bfloat16)
    tt_row = ttnn.from_torch(row, layout=ttnn.TILE_LAYOUT, device=device)

    output = ttnn.concat([tt_row] * 32, dim=2, sub_core_grids=ROW_OF_3)

    assert_equal(row.repeat(1, 1, 32, 1), ttnn.to_torch(output))


@pytest.mark.parametrize(
    "shapes, dim",
    [
        ([[217413, 1]] * 4, 1),
    ],
)
def test_concat_large_page_l1_budget(device, shapes, dim):
    torch_inputs = [torch.rand(*shape, dtype=torch.float32) for shape in shapes]
    torch_output_tensor = torch.concat(torch_inputs, dim=dim)

    input_tensors = [
        ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.float32) for t in torch_inputs
    ]
    output = ttnn.concat(input_tensors, dim=dim)
    output = ttnn.to_torch(output)

    assert_with_pcc(torch_output_tensor, output)


def test_concat_int32_2d_dim1_regression(device):
    """Regression test for issue #43371: ttnn.concat on tile-layout int32 2D tensors
    with non-aligned last dim and large dim[-2] that would overflow L1 after the
    untilize+transpose fallback.

    Computes the smallest tile-aligned height whose post-transpose page size
    exceeds the device's usable L1, keeping runtime and memory pressure minimal."""

    TILE_H = 32
    elem_size = 4  # int32
    l1_unreserved = ttnn.get_max_worker_l1_unreserved_size(device)
    min_overflow_rows = (l1_unreserved // elem_size) + 1
    rows = ((min_overflow_rows + TILE_H - 1) // TILE_H) * TILE_H

    torch.manual_seed(0)

    torch_a = torch.randint(-(2**31), 2**31, [rows, 3], dtype=torch.int32)
    torch_b = torch.randint(-(2**31), 2**31, [rows, 1], dtype=torch.int32)
    torch_output = torch.cat([torch_a, torch_b], dim=1)

    tt_a = ttnn.from_torch(
        torch_a,
        dtype=ttnn.int32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_b = ttnn.from_torch(
        torch_b,
        dtype=ttnn.int32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    tt_output = ttnn.concat([tt_a, tt_b], dim=1)

    assert list(tt_output.shape) == [rows, 4]

    tt_output_torch = ttnn.to_torch(tt_output)
    assert torch.equal(torch_output, tt_output_torch)


@pytest.mark.parametrize("width", [32, 20])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_concat_fp32_last_dim_mantissa_not_truncated(device, width, layout):
    """fp32 concat on the last dim must be bitwise exact, aligned or not."""
    shape = (1, 1, 32, width)
    numel = 32 * width
    k = torch.arange(numel, dtype=torch.int64) % 23 + 1
    torch_input = (1.0 + torch.pow(2.0, -k.to(torch.float64))).to(torch.float32).reshape(shape)
    torch_output = torch.cat([torch_input, torch_input], dim=3)

    tt_a = ttnn.from_torch(torch_input, layout=layout, device=device, dtype=ttnn.float32)
    tt_b = ttnn.from_torch(torch_input, layout=layout, device=device, dtype=ttnn.float32)
    tt_output = ttnn.concat([tt_a, tt_b], dim=3)

    assert tt_output.dtype == ttnn.float32
    assert_equal(torch_output, ttnn.to_torch(tt_output))


@pytest.mark.parametrize("num_cores", [1, 2])
def test_sharded_concat_height_fp32_mantissa_not_truncated(device, num_cores):
    """fp32 width concat of HEIGHT_SHARDED tiled inputs must be bitwise exact.

    This path transposes every tile in the compute kernel; unpacking through SrcA would
    truncate each element to TF32.
    """
    shape = (1, 1, 32 * num_cores, 64)
    numel = shape[2] * shape[3]
    k = torch.arange(numel, dtype=torch.int64) % 23 + 1
    torch_a = (1.0 + torch.pow(2.0, -k.to(torch.float64))).to(torch.float32).reshape(shape)
    torch_b = -torch_a
    torch_output = torch.cat([torch_a, torch_b], dim=3)

    grid = ttnn.CoreGrid(y=1, x=num_cores)
    input_mem = ttnn.create_sharded_memory_config(shape, grid, ttnn.ShardStrategy.HEIGHT)
    tt_a, tt_b = (
        ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.float32, memory_config=input_mem)
        for t in (torch_a, torch_b)
    )
    tt_output = ttnn.concat([tt_a, tt_b], dim=3)

    assert tt_output.dtype == ttnn.float32
    assert_equal(torch_output, ttnn.to_torch(tt_output))


def _sharded_grid(num_cores):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, num_cores - 1))})


def _run_sharded_concat(
    device, layout, dtype, shape, num_inputs, dim, strategy, shard_shape, output_shard, num_cores=1
):
    shard_grid = _sharded_grid(num_cores)
    input_mem = ttnn.create_sharded_memory_config(
        shard_shape,
        core_grid=shard_grid,
        strategy=strategy,
        use_height_and_width_as_shard_shape=True,
    )
    output_mem = ttnn.create_sharded_memory_config(
        output_shard,
        core_grid=shard_grid,
        strategy=strategy,
        use_height_and_width_as_shard_shape=True,
    )

    torch_inputs = [random_torch_tensor(dtype, shape) for _ in range(num_inputs)]
    torch_out = torch.concat(torch_inputs, dim=dim)

    ttnn_inputs = []
    for t in torch_inputs:
        tt = ttnn.from_torch(t, layout=layout, device=device, dtype=dtype)
        ttnn_inputs.append(ttnn.to_memory_config(tt, input_mem))

    ttnn_out = ttnn.concat(ttnn_inputs, dim=dim, memory_config=output_mem)
    # Catches the fallbacks in concat_impl that unshard the inputs or run an interleaved concat
    # and convert afterwards -- those renegotiate the shard spec, so the values can still come
    # back correct while the output is not laid out as asked.
    assert (
        ttnn_out.memory_config() == output_mem
    ), f"output memory config is {ttnn_out.memory_config()}, expected {output_mem}"
    # Spell out the config: the two callers below hardcode shard_shape/output_shard/num_cores,
    # so those do not show up in the pytest node id.
    assert tuple(ttnn_out.shape) == tuple(torch_out.shape), (
        f"wrong output shape: got {tuple(ttnn_out.shape)}, expected {tuple(torch_out.shape)} "
        f"for concat({num_inputs}x{tuple(shape)}, dim={dim}) with {strategy}, {layout}, {dtype}, "
        f"shard {tuple(shard_shape)} -> {tuple(output_shard)} on {num_cores} core(s)"
    )
    assert_equal(torch_out, ttnn.to_torch(ttnn_out))


# Issue #51214 item 4 / #55032: the sharded-to-sharded dispatch and ConcatS2SMultiProgramFactory
# decided height vs width with absolute dim literals (height == 2, width == 3). The dim that
# reaches the device op is already normalized, so those literals only name the right axis at
# rank 4. Every case below picks the wrong path without the rank-relative test:
#   rank 3, dim -1 (== 2)  -> laid out as a height concat: shards stacked below, not beside
#   rank 5, dim -2 (== 3)  -> a height concat routed to the width-only RM/tiled factories
#   rank 5, dim -1 (== 4)  -> matched no branch, fell through to the interleaved factory
#   rank 2, dim -1/-2      -> likewise matched no branch
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint32])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "shape, num_inputs, dim, strategy, shard_shape, output_shard",
    [
        # --- rank 3 ---
        ((1, 4, 16), 2, -1, ttnn.ShardStrategy.HEIGHT, (4, 16), (4, 32)),
        # 3 tensors forces ConcatS2SMultiProgramFactory (2-tensor RM width uses the RM factory).
        ((1, 4, 16), 3, -1, ttnn.ShardStrategy.HEIGHT, (4, 16), (4, 48)),
        ((1, 4, 16), 2, -2, ttnn.ShardStrategy.WIDTH, (4, 16), (8, 16)),
        # --- rank 2 ---
        ((4, 16), 2, -1, ttnn.ShardStrategy.HEIGHT, (4, 16), (4, 32)),
        ((4, 16), 3, -1, ttnn.ShardStrategy.HEIGHT, (4, 16), (4, 48)),
        ((4, 16), 2, -2, ttnn.ShardStrategy.WIDTH, (4, 16), (8, 16)),
        # --- rank 5 ---
        ((1, 1, 1, 4, 16), 2, -1, ttnn.ShardStrategy.HEIGHT, (4, 16), (4, 32)),
        ((1, 1, 1, 4, 16), 3, -1, ttnn.ShardStrategy.HEIGHT, (4, 16), (4, 48)),
        ((1, 1, 1, 4, 16), 2, -2, ttnn.ShardStrategy.WIDTH, (4, 16), (8, 16)),
        # --- tile-aligned repeats, so TILE layout actually runs (H/W multiples of 32) ---
        ((1, 32, 32), 2, -1, ttnn.ShardStrategy.HEIGHT, (32, 32), (32, 64)),
        ((1, 32, 32), 3, -1, ttnn.ShardStrategy.HEIGHT, (32, 32), (32, 96)),
        ((1, 32, 32), 2, -2, ttnn.ShardStrategy.WIDTH, (32, 32), (64, 32)),
        ((32, 32), 2, -1, ttnn.ShardStrategy.HEIGHT, (32, 32), (32, 64)),
        ((32, 32), 2, -2, ttnn.ShardStrategy.WIDTH, (32, 32), (64, 32)),
        ((1, 1, 1, 32, 32), 2, -1, ttnn.ShardStrategy.HEIGHT, (32, 32), (32, 64)),
        ((1, 1, 1, 32, 32), 2, -2, ttnn.ShardStrategy.WIDTH, (32, 32), (64, 32)),
    ],
)
def test_sharded_concat_rank_relative_dim(
    device, layout, dtype, shape, num_inputs, dim, strategy, shard_shape, output_shard
):
    if layout == ttnn.TILE_LAYOUT and (shape[-2] % 32 != 0 or shape[-1] % 32 != 0):
        pytest.skip("TILE layout requires tile-aligned H/W")

    _run_sharded_concat(device, layout, dtype, shape, num_inputs, dim, strategy, shard_shape, output_shard)


# Same fix, at a size where the mis-computed write offsets went out of bounds rather than merely
# to the wrong place: treating a rank-3 width concat as a height concat advanced each input by a
# whole shard (page_size * num_pages) instead of one stick, so with 64 sticks per shard the last
# input's writes landed past the end of the output shard in L1. Multi-core, and with a leading
# dim > 1 so the flattened shard height is not just dim[-2].
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("num_inputs", [2, 3])
@pytest.mark.parametrize("shape", [(1, 256, 32), (2, 128, 32)])
def test_sharded_concat_rank3_width_multicore(device, layout, num_inputs, shape):
    _run_sharded_concat(
        device,
        layout,
        ttnn.bfloat16,
        shape,
        num_inputs,
        -1,
        ttnn.ShardStrategy.HEIGHT,
        (64, 32),
        (64, 32 * num_inputs),
        num_cores=4,
    )


def test_sharded_concat_height_unaligned_shard_rows(device):
    """A height concat of width-sharded RM tensors whose 40-byte shard rows are not 16-byte aligned copies whole rows
    (their padding included), so it is accepted."""
    _run_sharded_concat(
        device,
        ttnn.ROW_MAJOR_LAYOUT,
        ttnn.bfloat16,
        (1, 1, 16, 40),
        2,
        -2,
        ttnn.ShardStrategy.WIDTH,
        (16, 20),
        (32, 20),
        num_cores=2,
    )


# Ragged height sharding: the flattened row count (prod of dims[:-1]) is not a multiple of the
# shard height, so the last core runs a partial arg set. ConcatS2SRMProgramFactory sized that
# from padded_shape()[-2], which under-counts as soon as the leading dims are not all 1 -- the
# last core then copied too few rows and left the tail of the output shard uninitialised.
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 10, 16),  # leading dims all 1: dim[-2] happens to equal the flattened height
        (2, 1, 5, 16),  # rank 4, leading dim 2
        (2, 5, 16),  # rank 3, leading dim 2
    ],
)
def test_sharded_concat_ragged_last_core_width(device, shape):
    _run_sharded_concat(
        device,
        ttnn.ROW_MAJOR_LAYOUT,
        ttnn.bfloat16,
        shape,
        2,
        -1,
        ttnn.ShardStrategy.HEIGHT,
        (4, 16),
        (4, 32),
        num_cores=3,
    )


def _sharded_grid_2d(grid_cols, grid_rows):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_cols - 1, grid_rows - 1))})


def _flat_height(shape):
    """A sharded tensor is stored as the 2D flattening (prod(dims[:-1]), dims[-1])."""
    h = 1
    for d in shape[:-1]:
        h *= d
    return h


def _height_concat_mem_config(shard_shape, grid, strategy, orientation):
    # With use_height_and_width_as_shard_shape, create_sharded_memory_config swaps the shard
    # shape for COL_MAJOR, so pass it pre-swapped to land on the shard spec we actually want.
    h, w = shard_shape
    if orientation == ttnn.ShardOrientation.COL_MAJOR:
        h, w = w, h
    return ttnn.create_sharded_memory_config(
        (h, w),
        core_grid=grid,
        strategy=strategy,
        orientation=orientation,
        use_height_and_width_as_shard_shape=True,
    )


def _run_height_concat(
    device, layout, dtype, shapes, strategy, grid_cols, grid_rows, orientation=ttnn.ShardOrientation.ROW_MAJOR
):
    """Height concat (dim=-2) of per-input `shapes`, which may differ on dim -2 only.

    Shard shapes are derived rather than passed in, so a row only has to name the tensor shapes
    and the grid. Inputs with different heights get different shard specs, which is what exercises
    the per-input block heights and strides.
    """
    width = shapes[0][-1]
    flat_heights = [_flat_height(s) for s in shapes]
    out_flat_height = sum(flat_heights)
    grid = _sharded_grid_2d(grid_cols, grid_rows)

    if strategy == ttnn.ShardStrategy.WIDTH:
        # Width sharding splits only the last dim; every core keeps the whole flattened height.
        num_cores = grid_cols * grid_rows
        in_shards = [(fh, math.ceil(width / num_cores)) for fh in flat_heights]
        out_shard = (out_flat_height, math.ceil(width / num_cores))
    else:
        # Block sharding splits height across the grid rows and width across the grid cols --
        # the other way round for COL_MAJOR, which is the axis swap this exercises.
        #
        # Shard heights are rounded *up*, which is what ttnn does: when the flattened height is
        # not a multiple of the grid rows the last shard is part padding and the capacity exceeds
        # the real height. That is the ragged case, and it is why the factory has to take the
        # block height from the tensor height rather than from shard_h * grid_rows.
        col_major = orientation == ttnn.ShardOrientation.COL_MAJOR
        shard_grid_h = grid_cols if col_major else grid_rows
        shard_grid_w = grid_rows if col_major else grid_cols
        in_shards = [(math.ceil(fh / shard_grid_h), math.ceil(width / shard_grid_w)) for fh in flat_heights]
        out_shard = (math.ceil(out_flat_height / shard_grid_h), math.ceil(width / shard_grid_w))

    torch_inputs = [random_torch_tensor(dtype, s) for s in shapes]
    torch_out = torch.concat(torch_inputs, dim=-2)

    ttnn_inputs = [
        ttnn.to_memory_config(
            ttnn.from_torch(t, layout=layout, device=device, dtype=dtype),
            _height_concat_mem_config(shard, grid, strategy, orientation),
        )
        for t, shard in zip(torch_inputs, in_shards)
    ]
    output_mem = _height_concat_mem_config(out_shard, grid, strategy, orientation)
    ttnn_out = ttnn.concat(ttnn_inputs, dim=-2, memory_config=output_mem)

    config = (
        f"concat({[tuple(s) for s in shapes]}, dim=-2) {strategy}, {orientation}, {layout}, "
        f"{dtype}, shards {in_shards} -> {out_shard} on {grid_cols}x{grid_rows} cores"
    )
    # Catches the fallbacks in concat_impl that unshard the inputs or run an interleaved concat
    # and convert afterwards -- those renegotiate the shard spec, so the values can come back
    # correct while the output is not laid out as asked.
    assert (
        ttnn_out.memory_config() == output_mem
    ), f"output memory config is {ttnn_out.memory_config()}, expected {output_mem} for {config}"
    assert tuple(ttnn_out.shape) == tuple(
        torch_out.shape
    ), f"wrong output shape: got {tuple(ttnn_out.shape)}, expected {tuple(torch_out.shape)} for {config}"
    assert_equal(torch_out, ttnn.to_torch(ttnn_out))


# Issue #55342: a height concat has to interleave per leading index. Both sharded height-concat
# factories instead appended whole input shards, which is the same thing only when every dim
# before rank-2 is 1 -- the rank-4 (1, 1, H, W) model case the existing tests all use. With a
# leading dim > 1 the result was [all of input 0; all of input 1] rather than per-leading-index
# interleaved: right shape, in-bounds writes, silently wrong data.
#
# The comparison has to be exact. The wrong layout is a *permutation* of the correct data, so PCC
# and allclose stay high while every block after the first is misplaced; _run_height_concat uses
# assert_equal.
#
# Layout and dtype are part of each row rather than separate parametrize decorators: the axes are
# largely independent, so a full Cartesian product multiplies the case count for little extra
# coverage. Each row below names what it is for.
@pytest.mark.parametrize(
    "shapes, num_cores, layout, dtype",
    [
        # --- leading dims all 1: one block, which is the pre-fix behaviour ---
        ([(1, 4, 16)] * 2, 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        ([(1, 1, 32, 32)] * 2, 1, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        # --- rank 3, 4, 5 with a leading dim > 1 ---
        ([(2, 4, 16)] * 2, 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        ([(2, 1, 4, 16)] * 2, 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32),
        ([(2, 1, 1, 4, 16)] * 2, 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        ([(2, 32, 32)] * 2, 1, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        ([(2, 1, 32, 32)] * 2, 1, ttnn.TILE_LAYOUT, ttnn.uint32),
        ([(2, 1, 1, 32, 32)] * 2, 1, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        # --- block counts other than a power of two, and more than one leading dim > 1 ---
        ([(3, 4, 16)] * 2, 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        ([(2, 3, 4, 16)] * 2, 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32),
        ([(3, 32, 64)] * 2, 2, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        # --- multi-core: the width split is orthogonal to the block loop, so both must hold ---
        ([(2, 4, 32)] * 2, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        ([(2, 3, 4, 64)] * 2, 4, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32),
        ([(2, 1, 32, 64)] * 2, 2, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        # The issue's hardware-confirmed config. Row-major only: a width-sharded TILE tensor
        # needs a tile-wide shard, and 32 // 2 is not.
        ([(2, 1, 32, 32)] * 2, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        # --- three inputs ---
        ([(2, 4, 16)] * 3, 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        ([(2, 1, 32, 32)] * 3, 1, ttnn.TILE_LAYOUT, ttnn.uint32),
        # --- unequal heights on the concat dim: each input gets its own shard spec, so these are
        # the cases where a reused per-input block height or stride would show up ---
        ([(2, 4, 16), (2, 8, 16)], 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        ([(2, 8, 16), (2, 4, 16)], 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32),
        ([(2, 32, 32), (2, 64, 32)], 1, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        ([(2, 1, 64, 32), (2, 1, 32, 32)], 1, ttnn.TILE_LAYOUT, ttnn.uint32),
        ([(3, 4, 16), (3, 8, 16), (3, 12, 16)], 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
        ([(2, 4, 32), (2, 8, 32)], 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
    ],
)
def test_sharded_concat_height_leading_dims_width_sharded(device, shapes, num_cores, layout, dtype):
    # Width sharding does not consult the shard orientation in this factory -- every core gets the
    # same args -- so only block sharding below varies it.
    _run_height_concat(device, layout, dtype, shapes, ttnn.ShardStrategy.WIDTH, 1, num_cores)


# Same bug in ConcatBlockShardedProgramFactory, where it was the cum_h accumulation advancing by a
# whole input height. Harder than the width-sharded half because block sharding splits the height
# across grid rows: a core's output rows can straddle a leading-index boundary and so pull from
# more than one source core. The (leading index, input) segments are walked in output-row order
# and the existing first_src_r/last_src_r split handles the cross-core sourcing.
#
# COL_MAJOR rows matter for the orientation-dependent core mapping. The block height itself is
# orientation-free -- it is padded_shape[-2] -- but which grid axis carries the height, and so
# which physical core holds a given shard row, is not: sh/sw come from gy/gx under ROW_MAJOR and
# the other way round under COL_MAJOR, and shard_core() resolves a shard row to a core through
# that. Get it wrong and a core reads the right rows from the wrong core. The grids below are
# non-square, otherwise the two orientations would be indistinguishable.
@pytest.mark.parametrize(
    "shapes, grid_cols, grid_rows, layout, dtype, orientation",
    [
        # --- leading dims all 1: one block, which is the pre-fix behaviour ---
        ([(1, 1, 64, 64)] * 2, 2, 2, ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        # --- two blocks over two grid rows: each core's rows are exactly one block ---
        ([(2, 1, 64, 64)] * 2, 2, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        ([(2, 1, 64, 64)] * 2, 2, 2, ttnn.TILE_LAYOUT, ttnn.uint32, ttnn.ShardOrientation.ROW_MAJOR),
        ([(2, 64, 64)] * 2, 2, 2, ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        ([(2, 1, 1, 64, 64)] * 2, 2, 2, ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        # --- three blocks over two grid rows: a core's output rows straddle a block boundary, so
        # its segments pull from two source cores ---
        ([(3, 1, 64, 64)] * 2, 2, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        ([(3, 1, 64, 64)] * 2, 2, 2, ttnn.TILE_LAYOUT, ttnn.uint32, ttnn.ShardOrientation.ROW_MAJOR),
        # --- non-square grid, four blocks ---
        ([(4, 1, 64, 128)] * 2, 4, 2, ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        # --- three inputs ---
        ([(2, 1, 64, 64)] * 3, 2, 2, ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        # --- COL_MAJOR on a non-square grid: height splits across the grid cols instead ---
        ([(2, 1, 64, 128)] * 2, 2, 4, ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.COL_MAJOR),
        ([(3, 1, 64, 128)] * 2, 2, 4, ttnn.TILE_LAYOUT, ttnn.uint32, ttnn.ShardOrientation.COL_MAJOR),
        ([(2, 1, 64, 128)] * 2, 4, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.COL_MAJOR),
        # --- unequal heights on the concat dim: per-input shard specs, so a reused block height
        # or stride would show up here ---
        ([(2, 1, 32, 64), (2, 1, 64, 64)], 2, 2, ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        ([(2, 1, 64, 64), (2, 1, 32, 64)], 2, 2, ttnn.TILE_LAYOUT, ttnn.uint32, ttnn.ShardOrientation.ROW_MAJOR),
        (
            [(2, 1, 32, 64), (2, 1, 64, 64), (2, 1, 96, 64)],
            2,
            2,
            ttnn.TILE_LAYOUT,
            ttnn.bfloat16,
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
        ([(2, 1, 5, 64), (2, 1, 7, 64)], 2, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        # --- unequal heights and COL_MAJOR together ---
        (
            [(2, 1, 32, 128), (2, 1, 64, 128)],
            2,
            4,
            ttnn.TILE_LAYOUT,
            ttnn.bfloat16,
            ttnn.ShardOrientation.COL_MAJOR,
        ),
        # --- ragged height sharding: the flattened height is not a multiple of the grid rows, so
        # the last height shard is part padding and the shard capacity exceeds the real height.
        # Deriving the block height from capacity folds that padding into every block. Wrong on
        # main even at one block, so these are row-major only (a tile shard cannot be ragged). ---
        ([(1, 1, 10, 64)] * 2, 2, 4, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32, ttnn.ShardOrientation.ROW_MAJOR),
        ([(1, 1, 11, 64)] * 2, 2, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        ([(2, 1, 5, 64)] * 2, 2, 4, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        ([(3, 1, 5, 64)] * 2, 2, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint32, ttnn.ShardOrientation.ROW_MAJOR),
        ([(2, 1, 4, 64), (2, 1, 6, 64)], 2, 4, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR),
        ([(2, 1, 5, 64)] * 2, 4, 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.ShardOrientation.COL_MAJOR),
    ],
)
def test_sharded_concat_height_leading_dims_block_sharded(
    device, shapes, grid_cols, grid_rows, layout, dtype, orientation
):
    _run_height_concat(device, layout, dtype, shapes, ttnn.ShardStrategy.BLOCK, grid_cols, grid_rows, orientation)


# Block-sharded concat on a grid bigger than the tensors need: the shards fill only part of the
# grid, and the cores past them hold no shard. The block-sharded factory has to leave those cores
# idle rather than plan copies for shards that do not exist. Width concat leaves a spare shard row,
# height concat a spare shard column; COL_MAJOR moves that spare onto the other grid axis.
@pytest.mark.parametrize(
    "dim, shape, in_shard, out_shard, layout, orientation",
    [
        (-1, (1, 1, 32, 64), (32, 32), (32, 64), ttnn.TILE_LAYOUT, ttnn.ShardOrientation.ROW_MAJOR),
        (-1, (1, 1, 32, 64), (32, 32), (32, 64), ttnn.TILE_LAYOUT, ttnn.ShardOrientation.COL_MAJOR),
        (-1, (1, 1, 32, 64), (32, 32), (32, 64), ttnn.ROW_MAJOR_LAYOUT, ttnn.ShardOrientation.ROW_MAJOR),
        (-2, (1, 1, 64, 32), (32, 32), (64, 32), ttnn.TILE_LAYOUT, ttnn.ShardOrientation.ROW_MAJOR),
        (-2, (1, 1, 64, 32), (32, 32), (64, 32), ttnn.TILE_LAYOUT, ttnn.ShardOrientation.COL_MAJOR),
        (-2, (1, 1, 64, 32), (32, 32), (64, 32), ttnn.ROW_MAJOR_LAYOUT, ttnn.ShardOrientation.ROW_MAJOR),
    ],
)
def test_block_sharded_concat_partially_filled_grid(device, dim, shape, in_shard, out_shard, layout, orientation):
    grid = _sharded_grid_2d(2, 2)
    in_mem = _height_concat_mem_config(in_shard, grid, ttnn.ShardStrategy.BLOCK, orientation)
    output_mem = _height_concat_mem_config(out_shard, grid, ttnn.ShardStrategy.BLOCK, orientation)

    def run_concat():
        torch_inputs = [random_torch_tensor(ttnn.bfloat16, shape) for _ in range(2)]
        ttnn_inputs = [
            ttnn.to_memory_config(ttnn.from_torch(t, layout=layout, device=device, dtype=ttnn.bfloat16), in_mem)
            for t in torch_inputs
        ]
        ttnn_out = ttnn.concat(ttnn_inputs, dim=dim, memory_config=output_mem)
        assert ttnn_out.memory_config() == output_mem
        assert_equal(torch.concat(torch_inputs, dim=dim), ttnn.to_torch(ttnn_out))
        return ttnn_inputs, ttnn_out

    # The second call hits the program cache and must rebind to its own tensors. The first call's
    # tensors stay alive so the second call's land at different addresses and a stale binding shows.
    first_tensors = run_concat()
    entries_after_first = device.num_program_cache_entries()
    run_concat()
    assert device.num_program_cache_entries() == entries_after_first, "second concat missed the program cache"
    del first_tensors


# The issue's repro, spelled out. Distinct arange fills so a failure names which block moved where
# instead of just reporting a mismatch; uint32 so the values are exact at any size. Checks the full
# tensor, and separately the first column of each flattened row, which is the view in the issue:
#   got      [0,16,32,48,  64,  80,  96, 112, 1000,...]   <- all of a, then all of b
#   expected [0,16,32,48,1000,1016,1032,1048,   64,...]   <- interleaved per leading index
@pytest.mark.parametrize(
    "strategy, shape, grid_cols, grid_rows",
    [
        (ttnn.ShardStrategy.WIDTH, (2, 4, 16), 1, 2),
        (ttnn.ShardStrategy.WIDTH, (2, 32, 32), 1, 2),
        (ttnn.ShardStrategy.BLOCK, (2, 1, 64, 64), 2, 2),
    ],
)
def test_sharded_concat_height_interleaves_leading_dims(device, strategy, shape, grid_cols, grid_rows):
    num_inputs = 2
    numel = 1
    for d in shape:
        numel *= d
    torch_inputs = [
        (torch.arange(numel, dtype=torch.int64) + i * 1000).to(torch.int32).reshape(shape) for i in range(num_inputs)
    ]
    torch_out = torch.concat(torch_inputs, dim=-2)

    flat_h = _flat_height(shape)
    if strategy == ttnn.ShardStrategy.WIDTH:
        shard_shape = (flat_h, shape[-1] // (grid_cols * grid_rows))
        output_shard = (flat_h * num_inputs, shape[-1] // (grid_cols * grid_rows))
    else:
        shard_shape = (flat_h // grid_rows, shape[-1] // grid_cols)
        output_shard = (flat_h * num_inputs // grid_rows, shape[-1] // grid_cols)

    shard_grid = _sharded_grid_2d(grid_cols, grid_rows)
    input_mem = ttnn.create_sharded_memory_config(
        shard_shape, core_grid=shard_grid, strategy=strategy, use_height_and_width_as_shard_shape=True
    )
    output_mem = ttnn.create_sharded_memory_config(
        output_shard, core_grid=shard_grid, strategy=strategy, use_height_and_width_as_shard_shape=True
    )

    ttnn_inputs = [
        ttnn.to_memory_config(
            ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, dtype=ttnn.uint32), input_mem
        )
        for t in torch_inputs
    ]
    ttnn_out = ttnn.to_torch(ttnn.concat(ttnn_inputs, dim=-2, memory_config=output_mem))

    got_col0 = ttnn_out.reshape(-1, shape[-1])[:, 0].tolist()
    expected_col0 = torch_out.reshape(-1, shape[-1])[:, 0].tolist()
    assert got_col0 == expected_col0, (
        f"height concat did not interleave the {_flat_height(shape) // shape[-2]} leading indices.\n"
        f"column 0 of each flattened row:\n  got     : {got_col0}\n  expected: {expected_col0}"
    )
    assert_equal(torch_out, ttnn_out)


def _noc_max_burst_bytes():
    """NOC_MAX_BURST_SIZE for the running arch: 256 words x the NoC word width."""
    return {"blackhole": 16384, "quasar": 65536}.get(ttnn.get_arch_name(), 8192)


def _row_width(spec, element_size):
    """Shard width in elements for a row at / just over / well over the one-packet limit.

    Widths step by a whole 32 byte unit: the dataflow buffer rounds its entry size up to 32 B
    while the tensor allocates the unrounded row, so a row that is only 16 B aligned makes the
    buffer larger than the shard it borrows. "double_over" is sized so that even after dividing
    by two groups the row is still over the limit.
    """
    at_limit = _noc_max_burst_bytes() // element_size
    step = 32 // element_size
    return {"at": at_limit, "over": at_limit + step, "double_over": 2 * (at_limit + step)}[spec]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint32])
@pytest.mark.parametrize(
    "spec_0, spec_1, groups, ragged_height",
    (
        ("at", "at", 1, False),
        ("over", "over", 1, False),
        ("over", "at", 1, False),
        ("at", "over", 1, False),
        ("over", "over", 2, False),
        ("double_over", "double_over", 2, False),
        ("over", "over", 1, True),
    ),
    ids=(
        "at_limit_control",
        "both_over",
        "first_over",
        "second_over",
        "groups2_row_over_group_within",
        "groups2_group_over",
        "ragged_height_last_core_short",
    ),
)
def test_height_sharded_width_concat_row_over_noc_burst(device, dtype, spec_0, spec_1, groups, ragged_height):
    """A shard row longer than NOC_MAX_BURST_SIZE used to go out as one oversized packet and hang.

    ConcatS2SRMProgramFactory's kernel asked for one-packet mode unconditionally by passing
    NOC_MAX_BURST_SIZE as the max_page_size template argument. Passing the row instead keeps the
    same instantiation when it fits and takes the splitting path when it does not.

    "at_limit_control" sits exactly on the limit and must keep the one-packet path.
    """
    element_size = 2 if dtype == ttnn.bfloat16 else 4
    width_0 = _row_width(spec_0, element_size)
    width_1 = _row_width(spec_1, element_size)

    num_cores, shard_h = 8, 4
    # A height that is not a multiple of the shard height leaves the last core short, which is
    # what selects the factory's separate "_last" kernel pair.
    height = shard_h * num_cores - 2 if ragged_height else shard_h * num_cores
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})

    def mem(width):
        return ttnn.create_sharded_memory_config(
            (shard_h, width),
            core_grid=grid,
            strategy=ttnn.ShardStrategy.HEIGHT,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            use_height_and_width_as_shard_shape=True,
        )

    torch_inputs = [random_torch_tensor(dtype, (1, 1, height, w)) for w in (width_0, width_1)]
    expected = ttnn.concat.golden_function(torch_inputs, 3, groups)
    tt_inputs = [
        ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem(w))
        for t, w in zip(torch_inputs, (width_0, width_1))
    ]

    result = ttnn.concat(tt_inputs, dim=3, memory_config=mem(width_0 + width_1), groups=groups)
    assert_equal(expected, ttnn.to_torch(result))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint32])
def test_width_sharded_height_concat_page_over_noc_burst(device, dtype):
    """Drive ConcatS2SMultiProgramFactory's page over NOC_MAX_BURST_SIZE.

    That factory's page is the gcd of the aligned stick sizes, so two equal rows push it to the
    row itself. At 8224 B it clears the 8192 B limit on Wormhole and the kernel takes its
    splitting path. Nothing else in the suite reaches that path: every other sharded case has a
    page well under the limit, so the branch would otherwise never run.

    Checked by deliberately halving the read in that branch, which turns this case wrong and
    leaves the rest of the suite passing.

    Sized in elements, not bytes, to work around a known defect: the factory's gcd takes the
    output's stick as a count of elements and the inputs' as bytes, so the page follows the
    element count whatever the dtype. Tracked in #60710; when it is fixed this needs resizing
    to bytes / element_size to keep crossing the limit.
    """
    # Sized in elements because of the unit mismatch noted above, not because that is correct.
    shard_w = _noc_max_burst_bytes() + 32
    num_cores, height = 4, 2
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})

    def mem(h):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, (h, shard_w), ttnn.ShardOrientation.ROW_MAJOR),
        )

    width = shard_w * num_cores
    torch_inputs = [random_torch_tensor(dtype, (1, 1, height, width)) for _ in range(2)]
    expected = torch.cat(torch_inputs, dim=2)
    tt_inputs = [
        ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem(height))
        for t in torch_inputs
    ]

    result = ttnn.concat(tt_inputs, dim=2, memory_config=mem(2 * height))
    assert_equal(expected, ttnn.to_torch(result))


# UINT8 regression: sharded last-dim concat (ConcatS2STiledProgramFactory) ran transpose_tile in 16-bit Dest and zeroed UINT8.
@pytest.mark.parametrize("input_layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_concat_dtype_uint8_interleaved(device, input_layout):
    torch.manual_seed(0)
    x = torch.randint(0, 256, (1, 1, 64, 64), dtype=torch.uint8)
    y = torch.randint(0, 256, (1, 1, 64, 64), dtype=torch.uint8)
    tx = ttnn.from_torch(x, dtype=ttnn.uint8, layout=input_layout, device=device)
    ty = ttnn.from_torch(y, dtype=ttnn.uint8, layout=input_layout, device=device)
    got = ttnn.to_torch(ttnn.concat([tx, ty], -1).cpu().to(ttnn.ROW_MAJOR_LAYOUT))
    assert torch.equal(got, torch.cat([x, y], -1))


def test_concat_dtype_uint8_sharded_s2s_tiled(device):
    """Last-dim concat, both inputs TILE + HEIGHT_SHARDED → ConcatS2STiledProgramFactory."""
    torch.manual_seed(0)
    shapes = [(1, 1, 128, 128), (1, 1, 128, 128)]
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))})
    in_cfg = ttnn.create_sharded_memory_config(
        (32, 128),
        core_grid=shard_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    out_cfg = ttnn.create_sharded_memory_config(
        (32, 256),
        core_grid=shard_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    torch_inputs = [torch.randint(0, 256, s, dtype=torch.uint8) for s in shapes]
    ttnn_inputs = [
        ttnn.to_memory_config(ttnn.from_torch(t, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device), in_cfg)
        for t in torch_inputs
    ]
    got = ttnn.to_torch(ttnn.concat(ttnn_inputs, dim=3, memory_config=out_cfg).cpu().to(ttnn.ROW_MAJOR_LAYOUT))
    assert torch.equal(got, torch.cat(torch_inputs, dim=3))


# INT8 -128 regression (#67429): the Int8 CB format is sign-magnitude, so unpack/pack turned -128 into 0.
# Both inputs are TILE and height sharded, so a last-dim concat reaches ConcatS2STiledProgramFactory with and without
# groups. A width that is not a multiple of 32 cannot reach it: the factory requires logical and padded width to match.
@pytest.mark.parametrize("groups", [1, 2])
def test_concat_dtype_int8_min_value_sharded_s2s_tiled(device, groups):
    shape = [1, 1, 64, 64]
    xs = [int8_with_min_value(shape, seed=seed) for seed in (0, 1)]
    ts = [
        ttnn.from_torch(
            x, dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device, memory_config=height_sharded_l1_config(shape, 2)
        )
        for x in xs
    ]
    out_cfg = height_sharded_l1_config([1, 1, 64, 128], 2)

    out = ttnn.concat(ts, dim=-1, memory_config=out_cfg, groups=groups)

    assert out.memory_config() == out_cfg
    got = ttnn.to_torch(out.cpu().to(ttnn.ROW_MAJOR_LAYOUT))
    assert torch.equal(got, ttnn.concat.golden_function(xs, 3, groups))


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.concat))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.concat))
def test_concat_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every dtype, layout and interleaved buffer type the ttnn.concat docstring lists."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    inputs = [
        ttnn.from_torch(
            full_range_input((1, 1, 32, 64), dtype, seed=seed),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=memory_config,
        )
        for seed in (0, 1)
    ]
    output = ttnn.concat(inputs, dim=2, memory_config=memory_config)

    assert output.dtype == dtype
    assert output.layout == layout
    assert output.memory_config().buffer_type == buffer_type
    assert_exact(torch.concat([ttnn.to_torch(t) for t in inputs], dim=2), ttnn.to_torch(output))


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_concat_height_sharded_taller_output_shard(device, expect_error, layout):
    """Width concat of HEIGHT_SHARDED inputs must reject an output shard taller than the inputs'.

    The height-sharded zero-copy factories (ConcatS2STiledProgramFactory for TILE and
    ConcatS2SRMProgramFactory for ROW_MAJOR) alias one input shard per core and write one
    input-shard-height row band into that core's output shard. The output shard's own height is
    what maps logical rows onto the grid, so a taller output shard used to be accepted by
    validate_on_program_cache_miss (which compared layout, grid and orientation but not shard
    shape) and copy every band to the wrong rows while leaving the tail of each shard stale. The
    failure was silent: right shape, in-bounds writes, wrong values.

    The control below keeps the natural output shard (same height, summed width) and stays on the
    same zero-copy path, so the fix must not perturb it. The second control is the one mismatch
    that is still correct: a tensor smaller than a single shard, where every row is on core 0 at
    offset 0 in both layouts.
    """
    dtype = ttnn.bfloat16
    shape = (1, 1, 128, 32)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
    input_shard = (32, 32)

    def mem(shard_shape, grid=shard_grid):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
        )

    torch_inputs = [random_torch_tensor(dtype, shape) for _ in range(2)]
    torch_output = torch.cat(torch_inputs, dim=3)
    ttnn_inputs = [
        ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mem(input_shard))
        for t in torch_inputs
    ]

    # Control: matching spec, so the zero-copy sharded factories still run and must stay exact.
    control_mem = mem((input_shard[0], 2 * input_shard[1]))
    control = ttnn.concat(ttnn_inputs, dim=3, memory_config=control_mem)
    assert control.memory_config() == control_mem
    assert_equal(torch_output, ttnn.to_torch(control))

    # Regression: a taller output shard on the same grid cannot be served zero-copy correctly.
    taller_mem = mem((2 * input_shard[0], 2 * input_shard[1]))
    with expect_error(RuntimeError, "requires the output shard height to match the input shard heights"):
        ttnn.concat(ttnn_inputs, dim=3, memory_config=taller_mem)

    # A tensor that fits in one shard stays correct with a taller output shard: all of its rows
    # are on core 0 at offset 0 in both layouts, so this must not be rejected.
    small_height = 32 if layout == ttnn.TILE_LAYOUT else 30
    small_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    small_shape = (1, 1, small_height, 32)
    small_torch_inputs = [random_torch_tensor(dtype, small_shape) for _ in range(2)]
    small_inputs = [
        ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mem(input_shard, small_grid))
        for t in small_torch_inputs
    ]
    small_out = ttnn.concat(small_inputs, dim=3, memory_config=mem((64, 64), small_grid))
    assert_equal(torch.cat(small_torch_inputs, dim=3), ttnn.to_torch(small_out))


_BLOCK_WIDTH_SHARD_ERR = "requires the output shard height to match the input shard heights"
_BLOCK_HEIGHT_SHARD_ERR = "requires the output shard width to match the input shard widths"


# Block-sharded zero-copy concat reads the concat-dim shard size from the output shard and lays
# that dimension out from the plan, but it copies the OTHER dimension straight from each source
# shard (concat_block_sharded_program_factory.cpp:273-315 for width concat, :320-383 for height
# concat). A different shard size in that other dimension therefore reads the wrong source rows or
# columns. Probe results on stock 54effbfbb42: width concat with a shorter output shard height had
# 12284/16384 wrong values and height concat with a narrower output shard width had 12285/16384,
# both accepted with mc_match=true (silent). Taller/wider variants crashed the simulator. The concat
# dimension itself is handled by the plan and may differ (out shard width 48 vs 32, out shard
# height 64 vs 32 both exact). A tensor that fits in one shard stays correct with a different other
# dimension as long as the copied band fits inside the source shard, which the validation keeps.
@pytest.mark.parametrize(
    "layout, shapes, shard_shape, out_shard, grid_cols, grid_rows, dim, error",
    [
        # Controls: natural output shard, concat dimension summed.
        (ttnn.TILE_LAYOUT, [(1, 1, 128, 64)] * 2, (32, 64), (32, 128), 1, 4, 3, None),
        (ttnn.TILE_LAYOUT, [(1, 1, 64, 128)] * 2, (32, 128), (32, 128), 1, 4, 2, None),
        # The concat dimension may differ: handled by the block plan, values exact on stock.
        (ttnn.ROW_MAJOR_LAYOUT, [(1, 1, 128, 64)] * 2, (32, 32), (32, 48), 4, 4, 3, None),
        (ttnn.TILE_LAYOUT, [(1, 1, 64, 128)] * 2, (32, 128), (64, 128), 1, 4, 2, None),
        # Single-shard allowance: the whole tensor fits in one shard and the copy band fits in the
        # source shard, so the other dimension may differ.
        (ttnn.TILE_LAYOUT, [(1, 1, 32, 64)] * 2, (64, 64), (32, 64), 2, 1, 3, None),
        (ttnn.TILE_LAYOUT, [(1, 1, 64, 32)] * 2, (64, 64), (128, 32), 2, 1, 2, None),
        # Silent on stock: rejected after the fix.
        (ttnn.TILE_LAYOUT, [(1, 1, 128, 64)] * 2, (64, 64), (32, 128), 1, 4, 3, _BLOCK_WIDTH_SHARD_ERR),
        (ttnn.TILE_LAYOUT, [(1, 1, 64, 128)] * 2, (64, 64), (128, 32), 4, 1, 2, _BLOCK_HEIGHT_SHARD_ERR),
    ],
    ids=[
        "width_control",
        "height_control",
        "width_out_shard_width_diff",
        "height_out_shard_height_diff",
        "width_single_shard_allowed",
        "height_single_shard_allowed",
        "width_shorter_out_shard_height",
        "height_narrower_out_shard_width",
    ],
)
def test_concat_block_sharded_output_shard_shape_mismatch(
    device, expect_error, layout, shapes, shard_shape, out_shard, grid_cols, grid_rows, dim, error
):
    dtype = ttnn.bfloat16
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_cols - 1, grid_rows - 1))})

    def mem(shard):
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR),
        )

    torch_inputs = [random_torch_tensor(dtype, s) for s in shapes]
    torch_output = torch.cat(torch_inputs, dim=dim)
    ttnn_inputs = [
        ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mem(shard_shape))
        for t in torch_inputs
    ]
    output_mem = mem(out_shard)

    if error is not None:
        with expect_error(RuntimeError, error):
            ttnn.concat(ttnn_inputs, dim=dim, memory_config=output_mem)
        return

    output = ttnn.concat(ttnn_inputs, dim=dim, memory_config=output_mem)
    assert output.memory_config() == output_mem
    assert_equal(torch_output, ttnn.to_torch(output))


def _single_core_height_sharded(shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    spec = ttnn.ShardSpec(grid, list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


@pytest.mark.parametrize(
    "out_shard, fits",
    [((64, 64), True), ((32, 64), False)],
    ids=["out_shard_holds_both_rows", "out_shard_one_row_short"],
)
def test_sharded_tiled_width_concat_output_shard_capacity(device, expect_error, out_shard, fits):
    """The height-sharded tiled width concat writes every row of the input shards into the output
    shard. Each (64, 32) input shard holds two tile rows, so a (32, 64) output shard (one tile row)
    is too small and must be rejected rather than written past its end."""
    torch.manual_seed(0)
    shape = (1, 1, 32, 32)
    a_t = torch.randn(shape).bfloat16()
    b_t = torch.randn(shape).bfloat16()
    in_mem = _single_core_height_sharded((64, 32))
    a = ttnn.from_torch(a_t, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mem)
    b = ttnn.from_torch(b_t, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mem)
    out_mem = _single_core_height_sharded(out_shard)

    if fits:
        out = ttnn.concat([a, b], dim=3, memory_config=out_mem)
        assert torch.equal(ttnn.to_torch(out), torch.cat([a_t, b_t], dim=3))
    else:
        with expect_error(RuntimeError, "Output shard is too small to hold the concatenated input shards"):
            ttnn.concat([a, b], dim=3, memory_config=out_mem)
