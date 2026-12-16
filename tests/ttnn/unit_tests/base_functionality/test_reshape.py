# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math
import pytest
import torch

import ttnn
from ttnn.tools import trace_allocation_tracker

from tests.ttnn.utils_for_testing import assert_with_pcc, assert_equal
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_sharded_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input


def test_view_preserves_root_buffer_unique_id(device):
    input_tensor = ttnn.from_torch(
        torch.rand((1, 1, 32, 32), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    input_buffer_id = input_tensor.buffer_unique_id()

    reshaped_tensor = ttnn.experimental.view(input_tensor, (1, 32, 32))

    assert input_buffer_id is not None
    assert reshaped_tensor.buffer_unique_id() == input_buffer_id
    assert trace_allocation_tracker.acknowledge_corruptible(reshaped_tensor) is None


def test_view_buffer_unique_id_after_root_force_deallocated(device, expect_error):
    input_tensor = ttnn.from_torch(
        torch.rand((1, 1, 32, 32), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    reshaped_tensor = ttnn.experimental.view(input_tensor, (1, 32, 32))
    ttnn.deallocate(input_tensor, force=True)

    # The view's own holder still reports allocated, but the root buffer is gone.
    assert reshaped_tensor.buffer_unique_id() is None
    if trace_allocation_tracker.TRACE_ALLOC_TRACKING:
        with expect_error(ValueError, "acknowledge_corruptible expected a tensor with a valid device buffer_unique_id"):
            trace_allocation_tracker.acknowledge_corruptible(reshaped_tensor)
    else:
        assert trace_allocation_tracker.acknowledge_corruptible(reshaped_tensor) is None


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((10, 20), (20, 10)),
    ],
)
@pytest.mark.parametrize("enable_cache", [True])
def test_ttnn_reshape_with_cache(device, enable_cache, input_shape, output_shape):
    if not enable_cache:
        device.disable_program_cache()

    a = torch.randn(input_shape, dtype=torch.bfloat16)
    b = torch.randn(input_shape, dtype=torch.bfloat16)

    tt_a = ttnn.from_torch(a, device=device)
    tt_b = ttnn.from_torch(b, device=device)

    a = a.reshape(output_shape)
    b = b.reshape(output_shape)

    tt_a = ttnn.reshape(tt_a, output_shape)
    tt_b = ttnn.reshape(tt_b, output_shape)

    assert torch.allclose(a, ttnn.to_torch(tt_a))
    assert torch.allclose(b, ttnn.to_torch(tt_b))


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((10, 20), (20, 10)),
    ],
)
@pytest.mark.parametrize("enable_cache", [True])
def test_tensor_reshape_with_cache(device, enable_cache, input_shape, output_shape):
    if not enable_cache:
        device.disable_and_clear_program_cache()

    a = torch.randn(input_shape, dtype=torch.bfloat16)
    b = torch.randn(output_shape, dtype=torch.bfloat16)

    tt_a = ttnn.from_torch(a, device=device)
    tt_b = ttnn.from_torch(b, device=device)

    a = a.reshape(output_shape)
    b = b.reshape(output_shape)

    tt_a = tt_a.reshape(output_shape)
    tt_b = tt_b.reshape(output_shape)

    assert torch.allclose(a, ttnn.to_torch(tt_a))
    assert torch.allclose(b, ttnn.to_torch(tt_b))


@pytest.mark.parametrize(
    "input_shape, input_shard_shape, input_core_grid, output_shape, output_shard_shape, output_core_grid",
    [
        ([1, 1, 1024, 1], [1, 1, 1024, 32], ttnn.CoreGrid(x=1, y=8), [1, 1024], [32, 1024], ttnn.CoreGrid(x=8, y=1)),
        ([1, 1024, 1], [1, 1024, 32], ttnn.CoreGrid(x=1, y=8), [1, 1024], [32, 1024], ttnn.CoreGrid(x=8, y=1)),
        ([1, 32, 512], [32, 128], ttnn.CoreGrid(x=4, y=1), [512, 32], [128, 32], ttnn.CoreGrid(x=1, y=4)),
        ([1, 128, 64], [1, 1, 128, 64], ttnn.CoreGrid(x=1, y=1), [64, 128], [64, 128], ttnn.CoreGrid(x=1, y=1)),
        ([1024, 32, 4], [4096, 32], ttnn.CoreGrid(x=8, y=8), [32, 4, 1024], [128, 128], ttnn.CoreGrid(x=8, y=8)),
    ],
)
def test_reshape_block_shard(
    device, input_shape, input_shard_shape, input_core_grid, output_shape, output_shard_shape, output_core_grid
):
    input_torch = torch.randn(input_shape, dtype=torch.bfloat16)

    block_sharded_config = ttnn.create_sharded_memory_config(
        shape=input_shard_shape,
        core_grid=input_core_grid,
        strategy=ttnn.ShardStrategy.BLOCK,
        use_height_and_width_as_shard_shape=True,
    )
    output_block_sharded_config = ttnn.create_sharded_memory_config(
        shape=output_shard_shape,
        core_grid=output_core_grid,
        strategy=ttnn.ShardStrategy.BLOCK,
        use_height_and_width_as_shard_shape=True,
    )
    input_ttnn = ttnn.from_torch(
        input_torch,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=block_sharded_config,
    )

    output_tensor = ttnn.reshape(input_ttnn, output_shape, memory_config=output_block_sharded_config)

    expected_output = input_torch.reshape(output_shape)
    actual_output = ttnn.to_torch(output_tensor)
    assert torch.allclose(expected_output, actual_output)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_reshape_height_shard(device, layout):
    input_shape = [1, 1, 256, 32]
    output_shape = [1, 1, 32, 256]
    input_torch = torch.randn(input_shape, dtype=torch.bfloat16)

    height_sharded_config = ttnn.create_sharded_memory_config(
        shape=input_shape,
        core_grid=ttnn.CoreGrid(y=8, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=False,
    )
    input_ttnn = ttnn.from_torch(
        input_torch,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=height_sharded_config,
    )
    output_tensor = ttnn.reshape(input_ttnn, output_shape)

    expected_output = input_torch.reshape(output_shape)
    actual_output = ttnn.to_torch(output_tensor)
    assert torch.allclose(expected_output, actual_output)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_reshape_width_shard(device, layout):
    input_shape = [1, 1, 256, 256]
    output_shape = [1, 1, 64, 1024]
    input_torch = torch.randn(input_shape, dtype=torch.bfloat16)

    width_sharded_config = ttnn.create_sharded_memory_config(
        shape=input_shape,
        core_grid=ttnn.CoreGrid(y=1, x=8),
        strategy=ttnn.ShardStrategy.WIDTH,
        use_height_and_width_as_shard_shape=False,
    )
    output_width_sharded_config = ttnn.create_sharded_memory_config(
        shape=output_shape,
        core_grid=ttnn.CoreGrid(y=1, x=8),
        strategy=ttnn.ShardStrategy.WIDTH,
        use_height_and_width_as_shard_shape=False,
    )
    input_ttnn = ttnn.from_torch(
        input_torch,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=width_sharded_config,
    )
    output_tensor = ttnn.reshape(input_ttnn, output_shape, memory_config=output_width_sharded_config)

    expected_output = input_torch.reshape(output_shape)
    actual_output = ttnn.to_torch(output_tensor)
    assert torch.allclose(expected_output, actual_output)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [4])
@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [64])
def test_reshape_sharded_rm(device, n, c, h, w):
    if device.core_grid.y < 8:
        pytest.skip("n300 does not have 8x8 grid")

    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(n, c, h * 2, w // 2)
    torch_output_tensor = torch_output_tensor.transpose(1, 2)

    core_grid = ttnn.CoreGrid(x=8, y=8)
    sharded_mem_config = ttnn.create_sharded_memory_config(
        torch_input_tensor.shape,
        core_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )

    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded_mem_config
    )

    tt_output_tensor = ttnn.experimental.view(tt_input_tensor, n, c, h * 2, w // 2)

    sharded_mem_config = ttnn.create_sharded_memory_config(
        tt_output_tensor.shape,
        core_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )
    tt_output_tensor = ttnn.transpose(tt_output_tensor, 1, 2, memory_config=sharded_mem_config)

    tt_output_tensor = ttnn.to_memory_config(tt_output_tensor, ttnn.L1_MEMORY_CONFIG)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)
    assert_equal(torch_output_tensor, tt_output_tensor)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [4])
@pytest.mark.parametrize("h", [64])
@pytest.mark.parametrize("w", [64])
def test_reshape_sharded_permute_rm(device, n, c, h, w):
    if device.core_grid.y < 8:
        pytest.skip("n300 does not have 8x8 grid")

    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(n, c, h * 2, w // 2)
    torch_output_tensor = torch_output_tensor.permute(1, 0, 2, 3)

    core_grid = ttnn.CoreGrid(x=8, y=8)
    sharded_mem_config = ttnn.create_sharded_memory_config(
        torch_input_tensor.shape,
        core_grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )

    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded_mem_config
    )

    tt_output_tensor = ttnn.experimental.view(tt_input_tensor, n, c, h * 2, w // 2)
    tt_output_tensor = ttnn.permute(tt_output_tensor, (1, 0, 2, 3))

    tt_output_tensor = ttnn.to_memory_config(tt_output_tensor, ttnn.L1_MEMORY_CONFIG)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)
    assert_equal(torch_output_tensor, tt_output_tensor)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_reshape_cw_div2_rm(device, n, c, h, w):
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(n, c * 2, h, w // 2)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    output_tensor = ttnn.reshape_on_device(input_tensor, n, c * 2, h, w // 2, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_reshape_cw_mul2_rm(device, n, c, h, w):
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(n, c // 2, h, w * 2)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    output_tensor = ttnn.reshape_on_device(input_tensor, n, c // 2, h, w * 2, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_reshape_hw_div2_rm(device, n, c, h, w):
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(n, c, h * 2, w // 2)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    output_tensor = ttnn.reshape_on_device(input_tensor, n, c, h * 2, w // 2, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [256])
@pytest.mark.parametrize("w", [8])
def test_reshape_hw_mul2_rm(device, n, c, h, w):
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(n, c, h // 2, w * 2)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    output_tensor = ttnn.reshape_on_device(input_tensor, n, c, h // 2, w * 2, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


def assert_memory_config_equal(actual, expected):
    assert actual.memory_layout == expected.memory_layout
    assert actual.buffer_type == expected.buffer_type
    if expected.shard_spec is None:
        assert actual.shard_spec is None
        return
    assert actual.shard_spec is not None
    assert actual.shard_spec.grid == expected.shard_spec.grid
    assert tuple(actual.shard_spec.shape) == tuple(expected.shard_spec.shape)
    assert actual.shard_spec.orientation == expected.shard_spec.orientation


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "input_memory_config, output_memory_config",
    [
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
        (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (
            ttnn.DRAM_MEMORY_CONFIG,
            ttnn.create_sharded_memory_config(
                (6, 1, 32, 32),
                core_grid=ttnn.CoreGrid(y=1, x=6),
                strategy=ttnn.ShardStrategy.HEIGHT,
                use_height_and_width_as_shard_shape=False,
            ),
        ),
    ],
)
def test_reshape_on_device_view_memory_config(device, layout, input_memory_config, output_memory_config):
    torch_input_tensor = torch.rand((2, 3, 32, 32), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(6, 1, 32, 32)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device, memory_config=input_memory_config)
    output_tensor = ttnn.reshape_on_device(input_tensor, 6, 1, 32, 32, memory_config=output_memory_config)

    assert_memory_config_equal(output_tensor.memory_config(), output_memory_config)
    assert_equal(torch_output_tensor, ttnn.to_torch(output_tensor))


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_reshape_on_device_view_keeps_sharded_input_config(device, layout):
    # No memory_config: the view branch keeps the input's shard spec for the new shape.
    torch_input_tensor = torch.rand((2, 3, 32, 32), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(6, 1, 32, 32)

    sharded_config = ttnn.create_sharded_memory_config(
        (2, 3, 32, 32),
        core_grid=ttnn.CoreGrid(y=1, x=6),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=False,
    )
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device, memory_config=sharded_config)
    output_tensor = ttnn.reshape_on_device(input_tensor, 6, 1, 32, 32)

    assert output_tensor.memory_config().is_sharded()
    assert_memory_config_equal(output_tensor.memory_config(), sharded_config)
    assert_equal(torch_output_tensor, ttnn.to_torch(output_tensor))


def test_reshape_on_device_host_tensor_raises(expect_error):
    # Only the branch that copies rejects host tensors.
    input_tensor = ttnn.from_torch(torch.rand((2, 3, 32, 32), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT)
    with expect_error(RuntimeError, "Input tensor must be on device"):
        ttnn.reshape_on_device(input_tensor, 6, 1, 32, 32, memory_config=ttnn.L1_MEMORY_CONFIG)


def test_reshape_on_device_host_tensor_view_unchanged():
    # A host tensor with an unchanged last dim and no memory_config still takes the view branch.
    torch_input_tensor = torch.rand((2, 3, 32, 32), dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT)
    output_tensor = ttnn.reshape_on_device(input_tensor, 6, 1, 32, 32)

    assert_equal(torch_input_tensor.reshape(6, 1, 32, 32), ttnn.to_torch(output_tensor))


def run_reshape_hw_rm_with_program_cache(device, n, c, h, w):
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(n, c, h // 2, w * 2)

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    with device.cache_entries_counter.measure():
        output_tensor = ttnn.reshape_on_device(input_tensor, n, c, h // 2, w * 2, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [256])
@pytest.mark.parametrize("w", [8])
def test_reshape_hw_rm_with_program_cache(device, n, c, h, w):
    for _ in range(2):
        run_reshape_hw_rm_with_program_cache(device, n, c, h, w)
        # dummy tensor to change tensor alloc
        dummy_shape = [1, 1, 32, 32]
        py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.from_torch(
            py_dummy_tensor,
            dtype=ttnn.DataType.BFLOAT16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
    assert device.cache_entries_counter.total == 1


def test_reshape_on_device_tile_same_padded_shape_different_alignment(device):
    """Two tiled inputs that share a padded shape but differ in logical shape and Alignment share one cached program:
    the factories work only from the padded shape, so the key frees Alignment via relax_tensor_layout_alignment
    (#59915). The cache-hit output must match a freshly built program's output."""
    torch.manual_seed(0)
    # Padded to [1, 1, 64, 64] by the default 32x32 tile alignment.
    tt_default = ttnn.from_torch(
        torch.rand((1, 1, 48, 40), dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device
    )
    # Padded to the same [1, 1, 64, 64] explicitly, which gives it a different Alignment.
    tt_explicit = ttnn.tilize_with_val_padding(
        ttnn.from_torch(torch.rand((1, 1, 30, 64), dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        [1, 1, 64, 64],
        0.0,
    )
    assert list(tt_default.padded_shape) == list(tt_explicit.padded_shape) == [1, 1, 64, 64]

    # References from freshly built programs. The tile path reshapes the padded data, so a logical torch
    # reshape is not a valid reference.
    device.disable_and_clear_program_cache()
    expected = [ttnn.to_torch(ttnn.reshape_on_device(t, 1, 1, 15, 128)) for t in (tt_default, tt_explicit)]
    device.enable_program_cache()

    with device.cache_entries_counter.measure():
        outputs = [ttnn.to_torch(ttnn.reshape_on_device(t, 1, 1, 15, 128)) for t in (tt_default, tt_explicit)]
    assert device.cache_entries_counter.total == 1
    for output, reference in zip(outputs, expected):
        assert torch.equal(output, reference)


@pytest.mark.parametrize("h", [32])
@pytest.mark.parametrize("w", [2 * 32])
def test_reshape(h, w):
    torch_input_tensor = torch.rand((h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(w, h)

    input_tensor = ttnn.from_torch(torch_input_tensor)
    output_tensor = ttnn.reshape(input_tensor, (w, h))
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("h", [32])
@pytest.mark.parametrize("w", [2 * 32])
def test_reshape_negative_1(h, w):
    torch_input_tensor = torch.rand((h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(-1)

    input_tensor = ttnn.from_torch(torch_input_tensor)
    output_tensor = ttnn.reshape(input_tensor, (-1,))
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("n", [32, 32])
@pytest.mark.parametrize("c", [2 * 32, 2 * 32])
@pytest.mark.parametrize("h", [1, 4])
@pytest.mark.parametrize("w", [1, 4])
def test_reshape_in_4D(n, c, h, w):
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(h, w, n, c)

    input_tensor = ttnn.from_torch(torch_input_tensor)
    output_tensor = ttnn.reshape(input_tensor, (h, w, n, c))
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


@pytest.mark.parametrize("n", [32, 64])
@pytest.mark.parametrize("c", [32, 64])
@pytest.mark.parametrize("h", [32, 64])
@pytest.mark.parametrize("w", [32, 64])
def test_reshape_in_4D_on_device(device, n, c, h, w):
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor.reshape(h, w, n, c)

    input_tensor = ttnn.from_torch(torch_input_tensor)
    input_tensor = ttnn.to_device(input_tensor, device)
    output_tensor = ttnn.reshape(input_tensor, (h, w, n, c))
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


def test_permute_reshape(device):
    input_shape = (1, 4, 64, 32)
    output_shape = (1, 64, 128)

    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_output_tensor = torch.permute(torch_input_tensor, (0, 2, 1, 3))
    torch_output_tensor = torch.reshape(torch_output_tensor, output_shape)

    output_tensor = ttnn.from_torch(torch_input_tensor)
    output_tensor = ttnn.to_device(output_tensor, device)
    output_tensor = ttnn.permute(output_tensor, (0, 2, 1, 3))
    output_tensor = ttnn.reshape(output_tensor, output_shape)
    output_tensor = ttnn.from_device(output_tensor)
    output_tensor = ttnn.to_layout(output_tensor, ttnn.ROW_MAJOR_LAYOUT)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_equal(torch_output_tensor, output_tensor)


def test_reshape_with_negative_dim(device):
    input_shape = (1, 4, 64, 32)
    output_shape = (1, -1, 2, 32)
    expected_output_shape = (1, 128, 2, 32)

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    torch_output = torch.reshape(torch_input, output_shape)

    tt_input = ttnn.from_torch(torch_input)
    tt_input = ttnn.to_device(tt_input, device)
    tt_output = ttnn.reshape(tt_input, output_shape)
    tt_output = ttnn.from_device(tt_output)
    tt_output = ttnn.to_torch(tt_output)

    assert list(expected_output_shape) == list(torch_output.shape)
    assert list(expected_output_shape) == list(tt_output.shape)
    assert_equal(torch_output, tt_output)


def test_reshape_tile_layout_mamba(device):
    torch_input_tensor = torch.randn((1, 1, 2048, 64), dtype=torch.bfloat16)
    reshape_shape = (1, 2, 1024, 64)
    torch_result = torch_input_tensor.reshape(reshape_shape)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    ttnn_output = ttnn.reshape(input_tensor, reshape_shape)

    output = ttnn.to_torch(ttnn_output)

    assert_equal(torch_result, output)


def test_reshape_tile_layout_only_change_shape(device):
    torch_input_tensor = torch.randn((1, 64, 32, 4 * 32), dtype=torch.bfloat16)
    reshape_shape = (1, 32, 64, 4 * 32)
    torch_result = torch_input_tensor.reshape(reshape_shape)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    ttnn_output = ttnn.reshape(input_tensor, reshape_shape)

    output = ttnn.to_torch(ttnn_output)

    assert_equal(torch_result, output)


@pytest.mark.parametrize(
    "shape, padded_shape, output_shape",
    [
        ((2, 3, 16, 64), (2, 3, 64, 64), (6, 16, 64)),
        ((2, 3, 16, 64), (2, 3, 64, 64), (1, 6, 16, 64)),
        ((2, 3, 16, 40), (2, 3, 32, 96), (3, 2, 16, 40)),
    ],
    ids=["rank_change", "leading_dims_merge", "width_over_padded"],
)
def test_reshape_view_of_over_padded_tile_input(shape, padded_shape, output_shape, device):
    """ttnn.reshape that keeps the last two dims of a TILE tensor padded past the next multiple of 32, as
    ttnn.tilize_with_val_padding gives: the output is a view that shares the input's buffer and holds its values."""
    torch_input = full_range_input(shape, ttnn.bfloat16, nan=False, negative_zero=False)
    row_major = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device)
    input_tensor = ttnn.tilize_with_val_padding(row_major, list(padded_shape), 0.0)
    assert tuple(input_tensor.padded_shape) == padded_shape
    values = ttnn.to_torch(input_tensor)

    output = ttnn.reshape(input_tensor, output_shape)

    assert tuple(output.shape) == output_shape
    assert output.buffer_address() == input_tensor.buffer_address()
    assert_exact(values.reshape(output_shape), ttnn.to_torch(output))


@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.bfloat8_b],
    ids=["bfloat16", "float32", "int32", "uint32", "bfloat8_b"],
)
@pytest.mark.parametrize(
    "shape, padded_shape, output_shape",
    [
        ((2, 32, 64), (2, 64, 64), (64, 64)),
        ((2, 64, 64), (2, 96, 64), (128, 64)),
        ((2, 32, 40), (2, 32, 96), (64, 40)),
        ((2, 32, 64), (2, 64, 64), (1, 64, 64)),
        ((2, 16, 64), (2, 64, 64), (32, 64)),
        ((2, 32, 64), (2, 64, 64), (4, 16, 64)),
        ((2, 32, 64), (2, 64, 64), (2, 2048)),
        ((2, 32, 64), (2, 64, 64), (4096,)),
    ],
    ids=[
        "height_tile_multiples",
        "height_tile_multiples_64",
        "width_over_padded",
        "rank_kept",
        "height_to_tile_multiple",
        "height_from_tile_multiple",
        "width_changes",
        "rank_1",
    ],
)
def test_reshape_over_padded_tile_input_changing_last_two_dims(shape, padded_shape, output_shape, dtype, device):
    """ttnn.reshape that changes either of the last two dims of a TILE tensor padded past the next multiple of 32, as
    ttnn.tilize_with_val_padding gives. The output holds the input's values in row-major order, in TILE layout with
    its padded shape rounded up to the next tile multiple.

    The copy into tight tiles takes a BFLOAT8_B input through BFLOAT16 and back, so its values are in +-[1, 2): with
    one shared exponent they come back exactly from any block."""
    if dtype == ttnn.bfloat8_b:
        torch.manual_seed(0)
        magnitude = 1 + torch.rand(shape)
        torch_input = torch.where(torch.rand(shape) < 0.5, -magnitude, magnitude)
        row_major = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, device=device)
        input_tensor = ttnn.tilize_with_val_padding(row_major, list(padded_shape), 0.0, dtype=dtype)
    else:
        torch_input = full_range_input(shape, dtype)
        row_major = ttnn.from_torch(torch_input, dtype=dtype, device=device)
        integer = dtype in (ttnn.int32, ttnn.uint32)
        input_tensor = ttnn.tilize_with_val_padding(row_major, list(padded_shape), 0 if integer else 0.0)
    assert tuple(input_tensor.padded_shape) == padded_shape
    values = ttnn.to_torch(input_tensor)

    output = ttnn.reshape(input_tensor, output_shape)

    assert tuple(output.shape) == output_shape
    assert output.dtype == dtype
    assert output.layout == ttnn.TILE_LAYOUT
    if len(output_shape) > 1:
        assert list(output.padded_shape)[-2:] == [math.ceil(dim / 32) * 32 for dim in output_shape[-2:]]
    assert_exact(values.reshape(output_shape), ttnn.to_torch(output))


# An L1 shard spec on the cores (0, 0) and (1, 0) for a (2, 64, 64) TILE tensor (128 x 64 as a 2D tensor).
_OVER_PADDED_SHARDS = {
    "height": (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (64, 64)),
    "width": (ttnn.TensorMemoryLayout.WIDTH_SHARDED, (128, 32)),
    "block": (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (128, 32)),
}


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32], ids=["bfloat16", "int32"])
@pytest.mark.parametrize("sharding", list(_OVER_PADDED_SHARDS))
@pytest.mark.parametrize(
    "shape, output_shape",
    [((2, 32, 64), (64, 64)), ((2, 16, 64), (32, 64)), ((2, 32, 64), (2, 2048)), ((2, 32, 64), (4, 16, 64))],
    ids=["height_tile_multiples", "height_to_tile_multiple", "width_changes", "height_from_tile_multiple"],
)
@pytest.mark.parametrize("memory_config", [None, ttnn.DRAM_MEMORY_CONFIG], ids=["inherited", "dram"])
def test_reshape_over_padded_sharded_tile_input(shape, output_shape, sharding, dtype, memory_config, device):
    """The same reshape of an L1-sharded input padded to (2, 64, 64). The output holds the input's values in row-major
    order. With no memory_config it stays in L1, and with one it uses that config."""
    memory_layout, shard_shape = _OVER_PADDED_SHARDS[sharding]
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    sharded = ttnn.MemoryConfig(
        memory_layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )
    row_major = ttnn.from_torch(full_range_input(shape, dtype), dtype=dtype, device=device)
    input_tensor = ttnn.tilize_with_val_padding(
        row_major, [2, 64, 64], 0.0 if dtype == ttnn.bfloat16 else 0, memory_config=sharded
    )
    assert input_tensor.is_sharded()
    values = ttnn.to_torch(input_tensor)

    output = ttnn.reshape(input_tensor, output_shape, memory_config=memory_config)

    assert tuple(output.shape) == output_shape
    assert output.dtype == dtype
    assert output.layout == ttnn.TILE_LAYOUT
    if memory_config is None:
        assert output.memory_config().buffer_type == ttnn.BufferType.L1
    else:
        assert output.memory_config() == memory_config
    assert_exact(values.reshape(output_shape), ttnn.to_torch(output))


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((1, 8, 8), (1, 16, 4)),
        ((1, 17, 1), (1, 1, 17)),
        ((1, 32, 17), (1, 17, 32)),
        ((2, 32, 17), (2, 17, 32)),
        ((2, 2, 1), (1, 4, 1)),
        ((16, 1, 5), (4, 2, 10)),
        ((1, 256, 1), (1, 256)),
        ((1, 256, 1), (1, 256, 1, 1)),
        ((1, 180, 1), (1, 180, 1, 1)),
        ((1, 256, 1024), (1, 256, 16, 64)),
        ((1, 1445, 192), (1445, 192)),
        ((1, 256), (1, 1, 256)),
        ((16, 1, 32), (16, 1, 32)),
        ((1, 32, 4608), (1, 32, 16, 3, 96)),  # issue 13889
        ((128, 1, 1, 128), (128, 128)),  # issue 14676
        ((16, 33, 1), (176, 3, 1)),
        ((2888, 49, 96), (8, 19, 19, 7, 7, 96)),  # issue 12153
        ((5, 4, 208, 156), (3, 13, 8, 2080)),  # issue 14513
        ((22, 23, 1), (1, 22, 23)),
        ((1, 1500, 1, 512), (1, 1500, 8, 64)),
        ((32, 1, 96, 64), (1, 32, 96, 64)),  # issue 20238
    ],
)
@pytest.mark.parametrize("memory_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "dtype", [(torch.bfloat16, ttnn.bfloat16), (torch.int32, ttnn.uint32), (torch.float32, ttnn.float32)]
)
def test_reshape_tile(device, input_shape, output_shape, layout, memory_config, dtype):
    if memory_config == ttnn.L1_MEMORY_CONFIG and input_shape in [(2888, 49, 96), (1, 1500, 1, 512)]:
        pytest.xfail("Test case is too big for L1")

    torch_dtype, ttnn_dtype = dtype

    size = math.prod(input_shape)
    torch_input_tensor = torch.linspace(1, size, size, dtype=torch_dtype).reshape(input_shape)

    if torch_dtype == torch.int32:
        torch_input_tensor = torch_input_tensor.abs()

    torch_result = torch_input_tensor.reshape(output_shape)
    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=layout, dtype=ttnn_dtype, device=device, memory_config=memory_config
    )
    ttnn_output = ttnn.reshape(input_tensor, output_shape)
    output = ttnn.to_torch(ttnn_output)
    assert_equal(torch_result, output)


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((1, 1445, 192), (1445, 192)),
        ((1, 256), (1, 1, 256)),
        ((16, 1, 32), (16, 1, 32)),
    ],
)
@pytest.mark.parametrize("memory_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize(
    "dtype", [(torch.bfloat16, ttnn.bfloat16), (torch.int32, ttnn.uint32), (torch.float32, ttnn.float32)]
)
@pytest.mark.parametrize(
    "sub_core_grids",
    (
        # single core
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(1, 0))]),
        # multiple disjoint cores
        ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            ]
        ),
    ),
)
def test_reshape_subgrid(device, input_shape, output_shape, layout, memory_config, dtype, sub_core_grids):
    if memory_config == ttnn.L1_MEMORY_CONFIG and input_shape in [(2888, 49, 96), (1, 1500, 1, 512)]:
        pytest.xfail("Test case is too big for L1")

    torch_dtype, ttnn_dtype = dtype

    size = math.prod(input_shape)
    torch_input_tensor = torch.linspace(1, size, size, dtype=torch_dtype).reshape(input_shape)

    if torch_dtype == torch.int32:
        torch_input_tensor = torch_input_tensor.abs()

    torch_result = torch_input_tensor.reshape(output_shape)
    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=layout, dtype=ttnn_dtype, device=device, memory_config=memory_config
    )
    ttnn_output = ttnn.reshape(input_tensor, output_shape, sub_core_grids=sub_core_grids)
    output = ttnn.to_torch(ttnn_output)
    assert_equal(torch_result, output)


@pytest.mark.parametrize("reshape_tile_mode", (ttnn.TileReshapeMapMode.CACHE, ttnn.TileReshapeMapMode.RECREATE))
def test_reshape_tile_program_cache(device, reshape_tile_mode):
    for input_shape, output_shape in ((1, 8, 8), (1, 16, 4)), ((16, 1, 5), (4, 2, 10)):
        for _ in range(3):
            torch_input_tensor = torch.randn(input_shape, dtype=torch.bfloat16)
            torch_result = torch_input_tensor.reshape(output_shape)

            input_tensor = ttnn.from_torch(
                torch_input_tensor, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device
            )
            ttnn_output = ttnn.reshape(input_tensor, output_shape, reshape_tile_mode=reshape_tile_mode)

            output = ttnn.to_torch(ttnn_output)
            assert_equal(torch_result, output)


@pytest.mark.parametrize("channels", (32, 64))
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32])
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_reshape_tile_runtime_rows_one_program(device, channels, dtype, memory_config):
    # The test flattens [1, H, W, C] to [1, 1, H * W, C] with W not whole tiles,
    # at row counts that give the grid's cores all, some or one output tile
    # each. One program serves them all. CACHE mode at a shape none of them
    # had builds its own program, so its key is not the shape-free one.
    entries = None
    for h, w in ((128, 40), (3, 20), (61, 33), (1, 5), (37, 50)):
        if dtype in (ttnn.int32, ttnn.uint32):
            torch_input = torch.randint(0, 1000, (1, h, w, channels), dtype=torch.int32)
        else:
            torch_input = torch.randn(
                1, h, w, channels, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16
            )
        x = ttnn.from_torch(
            torch_input, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device, memory_config=memory_config
        )
        y = ttnn.reshape(x, (1, 1, h * w, channels), reshape_tile_mode=ttnn.TileReshapeMapMode.RUNTIME_ROWS)
        expected = torch_input.reshape(1, 1, h * w, channels)
        assert torch.equal(ttnn.to_torch(y).to(torch_input.dtype), expected)
        if entries is None:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries, (h, w)
    h, w = 9, 27
    if dtype in (ttnn.int32, ttnn.uint32):
        torch_input = torch.randint(0, 1000, (1, h, w, channels), dtype=torch.int32)
    else:
        torch_input = torch.randn(1, h, w, channels, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
    x = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, dtype=dtype, device=device, memory_config=memory_config)
    cached = ttnn.reshape(x, (1, 1, h * w, channels), reshape_tile_mode=ttnn.TileReshapeMapMode.CACHE)
    assert device.num_program_cache_entries() == entries + 1
    assert torch.equal(ttnn.to_torch(cached).to(torch_input.dtype), torch_input.reshape(1, 1, h * w, channels))


# issue 15048
def test_previously_failing_test(device):
    src_shape = (1, 56, 56, 64)
    target_shape = (1, 1, 56 * 56, 64)
    torch_input_tensor = torch.randn(src_shape, dtype=torch.bfloat16)
    torch_result = torch_input_tensor.reshape(target_shape)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    ttnn_output = ttnn.reshape(input_tensor, target_shape)
    output = ttnn.to_torch(ttnn_output)

    assert_equal(torch_result, output)


# Since Inner dim is 1 of bfloat16, can't do on device, testing fallback on host
@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((1, 256, 1), (1, 256)),
        ((1, 1024, 1), (1, 4, 256)),
        ((1, 128, 1), (1, 128)),
    ],
)
def test_reshape_host(input_shape, output_shape, device):
    torch_input_tensor = torch.randn(input_shape, dtype=torch.bfloat16)
    torch_result = torch_input_tensor.reshape(output_shape)

    input_tensor = ttnn.from_torch(torch_input_tensor, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    ttnn_output = ttnn.reshape(input_tensor, output_shape)

    output = ttnn.to_torch(ttnn_output)

    assert_equal(torch_result, output)


# required for Embedding
@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((1, 12), (12, 1)),
        ((1, 32), (32, 1)),
        ((64, 32), (1, 1, 64, 32)),
    ],
)
def test_reshape_int(input_shape, output_shape, device):
    torch_input_tensor = torch.randint(0, 100, input_shape)
    torch_result = torch_input_tensor.reshape(output_shape)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn_output = ttnn.reshape(input_tensor, output_shape)

    output = ttnn.to_torch(ttnn_output)

    assert_equal(torch_result, output)


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((1, 1, 756, 128), (1, 27, 28, 128)),
        ((1, 256, 16), (16, 256)),
        ((1, 256, 1024), (1, 256, 16, 64)),
        ((16, 16), (32, 8)),
        ((1, 1445, 192), (1445, 192)),
        ((1, 256), (1, 1, 256)),
        ((16, 1, 32), (16, 1, 32)),
    ],
)
def test_fp32_support(input_shape, output_shape, device):
    torch_input_tensor = torch.randint(0, 100, input_shape)
    torch_result = torch_input_tensor.reshape(output_shape)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    ttnn_output = ttnn.reshape(input_tensor, output_shape)

    output = ttnn.to_torch(ttnn_output)

    assert_equal(torch_result, output)


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((1, 1, 864, 128), (1, 27, 32, 128)),
        ((1, 256, 32), (32, 256)),
        ((1, 256, 1024), (1, 128, 32, 64)),
        ((64, 32), (32, 64)),
        ((1, 1445, 192), (1445, 192)),
        ((1, 256), (1, 1, 256)),
        ((16, 1, 32), (16, 1, 32)),
    ],
)
def test_bf8_support(input_shape, output_shape, device):
    torch_input_tensor = torch.randint(0, 100, input_shape)
    torch_result = torch_input_tensor.reshape(output_shape)

    input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    ttnn_output = ttnn.reshape(input_tensor, output_shape)

    output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_result, output, 0.9999)


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ([0], [0, 1]),
        ([0], [1, 0]),
        ([0, 5], [0, 0, 5]),
        ([5, 0], [0, 5, 0]),
    ],
)
@pytest.mark.parametrize(
    "layout",
    [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
)
@pytest.mark.parametrize(
    "ttnn_reshape",
    [True, False],
)
@pytest.mark.parametrize(
    "use_device, memory_config",
    [(True, None), (True, ttnn.L1_MEMORY_CONFIG), (False, None)],
)
def test_reshape_zero_element(input_shape, output_shape, layout, ttnn_reshape, use_device, memory_config, device):
    torch_input_tensor = torch.rand(input_shape, dtype=torch.bfloat16)
    if use_device:
        tt_input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout, device=device, memory_config=memory_config)
    else:
        tt_input_tensor = ttnn.from_torch(torch_input_tensor, layout=layout)
    if ttnn_reshape:
        tt_output_tensor = ttnn.reshape(tt_input_tensor, output_shape)
    else:
        tt_output_tensor = ttnn.experimental.view(tt_input_tensor, output_shape)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)
    assert tt_output_tensor.shape == torch.Size(output_shape)


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ([32, 256], [1, 256]),
    ],
)
def test_reshape_replicated_tensor(mesh_device, input_shape, output_shape, expect_error):
    """Reshape against a replicated tensor's physical shape is rejected: the logical
    volumes differ, and only the logical shape is considered."""
    torch_input_tensor = torch.randn(input_shape)
    mesh_mapper = ttnn.ReplicateTensorToMesh(mesh_device)
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=mesh_mapper, device=mesh_device
    )
    with expect_error(RuntimeError, r"Attempting to reshape between two shapes with different volumes"):
        ttnn.reshape(tt_input_tensor, ttnn.Shape(output_shape))


@pytest.mark.timeout(320)
def test_reshape_oob(device):
    """
    Test proves that this reshape op writes data out of bounds, corrupting
    tensors at other memory locations.
    """

    def bf16_tensor(tensor):
        return ttnn.from_torch(tensor, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)

    B, T, H, W, U = 1, 1, 90, 20, 768
    # #28678 let the last core write up to one core's share of pages past the output;
    # 8 MiB sentinels on either side cover that.
    SENTINEL_TENSOR_SIZE = 2**11
    for i in range(2):
        print(f"running test {i}")
        torch_input_tensor = torch.randn(B, T, H, W, U, dtype=torch.bfloat16)
        torch_output = torch_input_tensor.reshape(B, T, H, W, 2, U // 2)
        # Known data below input and output tensors
        pre_tensor = bf16_tensor(torch.full((SENTINEL_TENSOR_SIZE, SENTINEL_TENSOR_SIZE), 2.0, dtype=torch.bfloat16))
        tt_input_tensor = bf16_tensor(torch_input_tensor)
        # Allocate space for output tensor
        dummy_tensor = bf16_tensor(torch.zeros(B, T, H, W, U))
        # Known data above output tensor
        post_tensor = bf16_tensor(torch.full((SENTINEL_TENSOR_SIZE, SENTINEL_TENSOR_SIZE), 2.0, dtype=torch.bfloat16))
        ttnn.deallocate(dummy_tensor)
        tt_output_tensor = ttnn.reshape(tt_input_tensor, (B, T, H, W, 2, U // 2))
        tt_output_tensor_host = ttnn.to_torch(tt_output_tensor)
        tt_input_tensor_host = ttnn.to_torch(tt_input_tensor)
        pre_tensor_host = ttnn.to_torch(pre_tensor)
        post_tensor_host = ttnn.to_torch(post_tensor)
        assert torch.allclose(torch_output, tt_output_tensor_host), "Output tensors do not match"
        assert torch.allclose(torch_input_tensor, tt_input_tensor_host), "Input tensors do not match"
        assert torch.all(pre_tensor_host == 2.0), "Pre tensors do not match"
        assert torch.all(post_tensor_host == 2.0), "Post tensors do not match"
        ttnn.deallocate(tt_input_tensor)
        ttnn.deallocate(tt_output_tensor)
        ttnn.deallocate(pre_tensor)
        ttnn.deallocate(post_tensor)


@pytest.mark.parametrize(
    "shape,shard_shape,output_shape",
    [
        # Batch sharding
        # Batch dims are equal for shape and shard_shape, all other dims of shard shape are 1 (or tile size for the lower two dims, or other combinations)
        ((10, 4, 32 * 17, 32 * 17), (10, 1, 32, 32), (10, 4 * 17 * 17, 32, 32)),
        ((5, 7, 32 * 11, 32 * 11), (5, 1, 32, 32), (5, 7, 32 * 11 * 11, 32)),
        ((10, 4, 32 * 16, 32 * 16), (5, 2, 32, 64), (10 * 16 * 16, 4, 32, 32)),  # half batch sharding
        (
            (10, 5, 32 * 11, 32 * 11),
            (10, 2, 64, 64),
            (10 * 11, 5 * 11, 32, 32),
        ),  # tensor dimensions not evenly divided by shard dimensions
    ],
)
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("interleaved", [False])
def test_reshape_nd_sharded(shape, shard_shape, output_shape, dim, interleaved, device):
    pytest.skip("skipped but must be resolved later - issue 36172")
    torch.manual_seed(0)

    torch_input_tensor = torch_random(shape, -100, 100, dtype=torch.bfloat16)

    grid_size = device.compute_with_storage_grid_size()
    core_range = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1))
    grid = ttnn.CoreRangeSet([core_range])

    torch_output_tensor = torch_input_tensor.reshape(output_shape)

    memory_config = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape(shard_shape), grid))
    output_shard_shape = list(shard_shape)
    output_shard_shape[0] = 1
    output_memory_config = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape(output_shard_shape), grid))

    input_tensor = ttnn.from_torch(
        torch_input_tensor, layout=ttnn.TILE_LAYOUT, memory_config=memory_config, device=device
    )

    output_tensor = ttnn.reshape(input_tensor, output_shape)
    output_tensor = ttnn.to_torch(output_tensor)

    assert_with_pcc(torch_output_tensor, output_tensor, pcc=0.995)


@pytest.mark.parametrize(
    # Conv3d-style dim names. N=batch, D=depth, H=height, W=width, C=channels.
    "N,D,H,W,C",
    [
        # [1, 128, 240, 240, 1],
        # [1, 32, 40, 40, 1],
        # [1, 8, 12, 12, 1],
        # [1, 1, 12, 12, 1],
        [1, 1, 8, 8, 1],
        # [1, 1, 24, 24, 1],
        # [1, 8, 24, 24, 1],
    ],
)
def test_reshape_conv2d(device, N, D, H, W, C):
    torch.manual_seed(0)
    x = torch.randn(N, D, H, W, C, dtype=torch.bfloat16)
    ref = x.float().permute(0, 4, 1, 2, 3).contiguous()  # NDHWC -> NCDHW

    t = ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    t = ttnn.reshape(t, (N, C, D, H, W))
    out = ttnn.to_torch(t, device=device).to(torch.float32)

    assert_with_pcc(ref, out, 0.99)


@pytest.mark.parametrize(
    "H,W,C",
    [
        [8, 8, 1],
    ],
)
def test_reshape_conv2d_rank3(device, H, W, C):
    torch.manual_seed(0)
    x = torch.randn(H, W, C, dtype=torch.bfloat16)
    ref = x.float().permute(0, 2, 1).contiguous()  # HWC -> NCDHW
    import logging

    logging.info(f"{ref.shape}")

    t = ttnn.from_torch(x, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    t = ttnn.reshape(t, (H, C, W))
    out = ttnn.to_torch(t, device=device).to(torch.float32)

    assert_with_pcc(ref, out, 0.99)


def test_reshape_4d_5d_layout(device):
    # https://github.com/tenstorrent/tt-metal/issues/41102
    x = torch.arange(1 * 5 * 16 * 128, dtype=torch.float32).reshape(1, 5, 16, 128)
    expected = x.reshape(1, 5, 8, 2, 128)

    x_tt = ttnn.from_torch(x, device=device, layout=ttnn.ROW_MAJOR_LAYOUT)
    x_tt = ttnn.to_layout(x_tt, layout=ttnn.TILE_LAYOUT)
    result = ttnn.to_torch(ttnn.reshape(x_tt, (1, 5, 8, 2, 128)))

    diff = (result.float() - expected.float()).abs().max().item()
    assert diff == 0.0


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((128, 4096), (64, 8192)),  # 128 source rows -> >1 page per core; wide rows (multi-packet writes)
        ((256, 2048), (128, 4096)),
    ],
)
def test_reshape_rm_interleaved_wide_multi_page(device, input_shape, output_shape):
    """
    Correctness guard for the row-major interleaved reshape data-movement kernel (rm_reshape_interleaved)
    on the wide multi-page path: DRAM row-major input, 16B-aligned wide rows (the clean async_write
    branch), and >1 source page per core.

    The kernel reuses a single L1 source_buffer slot every iteration, so correct output relies on each
    async_write draining before the next iteration's read reuses that slot; otherwise the read would
    overwrite the buffer while the prior write is still sourcing from it (WAR) and corrupt the result.
    This checks the wide multi-page RM path produces the expected reshape.
    """
    torch.manual_seed(0)
    t = torch.randn(*input_shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        t, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    y = ttnn.reshape(x, output_shape)
    assert_equal(t.reshape(*output_shape), ttnn.to_torch(y))


@pytest.mark.parametrize(
    "rows,cols",
    [
        # dest_page_size = 1 * sizeof(bf16) = 2B — non-clean RM reshape path (issue #50191).
        (64, 65),
        (32, 17),
    ],
)
def test_reshape_rm_unit_last_dim_dram(device, rows, cols):
    """ROW_MAJOR reshape to [N, 1] on interleaved DRAM must not hang and must be correct.

    Regression for https://github.com/tenstorrent/tt-metal/issues/50191: previously the
    dual-kernel non-clean path issued millions of barriered 2-byte DRAM writes and could
    hard-deadlock Blackhole (SYS-1419). Shape is smaller than the issue repro but still
    hits dest_page_size_bytes=2; loop a few times to catch intermittent hangs.
    """
    torch.manual_seed(0)
    torch_input = torch.randn((rows, cols), dtype=torch.bfloat16)
    n = rows * cols
    torch_expected = torch_input.reshape(n, 1)

    for _ in range(8):
        tt_input = ttnn.from_torch(
            torch_input,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        tt_out = ttnn.reshape(tt_input, (n, 1))
        ttnn.synchronize_device(device)
        actual = ttnn.to_torch(tt_out)
        assert_equal(torch_expected, actual)
        ttnn.deallocate(tt_out)
        ttnn.deallocate(tt_input)


@pytest.mark.parametrize(
    "input_shape,output_shape",
    [
        # One accumulate + one drain case on the non-clean path (#50191).
        ((96, 3), (32, 9)),  # src=6B, dest=18B — accumulate
        ((32, 9), (96, 3)),  # src=18B, dest=6B — drain
    ],
    ids=["accumulate_6_to_18", "drain_18_to_6"],
)
def test_reshape_rm_nonclean_misaligned_last_dim(device, input_shape, output_shape):
    """Non-clean RM DRAM reshape with odd last dims must stay bit-exact (#50191)."""
    torch.manual_seed(2)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_out = ttnn.reshape(tt_input, output_shape)
    ttnn.synchronize_device(device)
    assert_equal(torch_input.reshape(output_shape), ttnn.to_torch(tt_out))


@pytest.mark.parametrize(
    "input_shape,output_shape",
    [
        ((48, 65), (24, 130)),  # dest_page=260B — multi-slot staging
        # Issue #50191 width: 8 fixed slots would exceed L1; factory must shrink.
        # The dest page drives that (dest_slot_size_bytes = ((200002 - 1) & MASK_64) + 80 =
        # 200080, so 8 slots is 1,600,640 B against 1,499,136 B of L1), so the source only needs
        # to supply the same total in whole pages: 22 x 9091
        # keeps the 2 active cores and the non-clean alignment but drops the source page count
        # from 200002 to 22.  The old (200002, 1) form spent 754 s under ttsim on two-byte page
        # transactions for the same bytes (#53228).
        ((22, 9091), (2, 100001)),
    ],
    ids=["dest_page_260B", "dest_page_200002B_issue_width"],
)
def test_reshape_rm_nonclean_large_odd_dest_page_l1_cb(device, input_shape, output_shape):
    """Non-clean RM reshape with large odd dest pages must fit dest CB and be correct."""
    torch.manual_seed(3)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_out = ttnn.reshape(tt_input, output_shape)
    ttnn.synchronize_device(device)
    assert_equal(torch_input.reshape(output_shape), ttnn.to_torch(tt_out))


@pytest.mark.parametrize("padded_widths", [(32, 64), (64, 32)], ids=["narrow_first", "wide_first"])
def test_reshape_rm_padded_shape_is_new_program(device, padded_widths):
    """The padded shape sets the RM output page size, so it must key the program cache (#55237)."""
    torch.manual_seed(5)
    torch_input = torch.randn((1, 1, 16, 60), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    logical_shape = ttnn.Shape([1, 1, 32, 30])
    expected = torch_input.reshape(1, 1, 32, 30)
    entries = device.num_program_cache_entries()
    for i, padded_width in enumerate(padded_widths):
        tt_out = ttnn.reshape(tt_input, logical_shape, ttnn.Shape([1, 1, 32, padded_width]))
        assert list(tt_out.padded_shape) == [1, 1, 32, padded_width]
        assert device.num_program_cache_entries() == entries + i + 1
        assert_equal(expected, ttnn.to_torch(tt_out))


def test_reshape_rm_nonclean_dest_slots_track_l1_pressure(device):
    """The non-clean staging ring is budgeted against live L1, so a cache hit must not replay a ring
    sized for an emptier L1 (#55237)."""
    # dest page 10004 B (not 16 B aligned): 8 staging slots plus source scratch take ~89 KiB per core.
    input_shape, output_shape = (64, 2501), (32, 5002)
    torch.manual_seed(6)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    expected = torch_input.reshape(output_shape)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    reshape_native = ttnn._ttnn.operations.data_movement.reshape_force_native

    def run():
        tt_out = reshape_native(tt_input, list(output_shape), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert_equal(expected, ttnn.to_torch(tt_out))
        ttnn.deallocate(tt_out)

    run()
    entries = device.num_program_cache_entries()

    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    tiles_per_bank = (view.largest_contiguous_bytes_free_per_bank - 40 * 1024) // (32 * 32 * 2)
    if tiles_per_bank <= 0:
        pytest.skip("L1 already has less free space than the test needs")
    hog = ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, 32, tiles_per_bank * view.num_banks * 32)),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.L1_MEMORY_CONFIG,
    )
    try:
        # Only ~3 slots fit now: a different program, not a hit on the 8-slot one.
        run()
        assert device.num_program_cache_entries() == entries + 1
    finally:
        ttnn.deallocate(hog)
    # With L1 free again the 8-slot program is a hit.
    run()
    assert device.num_program_cache_entries() == entries + 1


def test_quasar_reshape_rm_unit_last_dim(device):
    """Quasar RM factory/kernel: misaligned [N, 1] reshape must stay bit-exact (#50191)."""
    rows, cols = 32, 17
    torch.manual_seed(4)
    torch_input = torch.randn((rows, cols), dtype=torch.bfloat16)
    n = rows * cols
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_out = ttnn.experimental.quasar.reshape(tt_input, (n, 1))
    ttnn.synchronize_device(device)
    assert_equal(torch_input.reshape(n, 1), ttnn.to_torch(tt_out))


def test_quasar_reshape_rm_nonclean_dest_slots_track_l1_pressure(device):
    if not (ttnn.device.is_wormhole_b0(device) or ttnn.device.is_blackhole(device)):
        pytest.skip("This regression covers the WH/BH legacy RM staging ring, not the Quasar Metal-2 factory")
    # dest page 10004 B (not 16 B aligned): 8 staging slots plus source scratch take ~89 KiB per core.
    input_shape, output_shape = (64, 2501), (32, 5002)
    torch.manual_seed(7)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    expected = torch_input.reshape(output_shape)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    def run():
        tt_out = ttnn.experimental.quasar.reshape(tt_input, output_shape, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert_equal(expected, ttnn.to_torch(tt_out))
        ttnn.deallocate(tt_out)

    run()
    entries = device.num_program_cache_entries()

    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    tiles_per_bank = (view.largest_contiguous_bytes_free_per_bank - 40 * 1024) // (32 * 32 * 2)
    if tiles_per_bank <= 0:
        pytest.skip("L1 already has less free space than the test needs")
    hog = ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, 32, tiles_per_bank * view.num_banks * 32)),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.L1_MEMORY_CONFIG,
    )
    try:
        # Only ~3 slots fit now: a different program, not a hit on the 8-slot one.
        run()
        assert device.num_program_cache_entries() == entries + 1
    finally:
        ttnn.deallocate(hog)
    # With L1 free again the 8-slot program is a hit.
    run()
    assert device.num_program_cache_entries() == entries + 1


def test_reshape_rejects_overflowing_volume(device, expect_error):
    x = ttnn.from_torch(
        torch.randn(1, 1, 32, 32).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "Invalid arguments to reshape: the volume of the new shape overflows"):
        ttnn.reshape(x, [-1, 65536, 65536, 65536, 65536])


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.reshape))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.reshape))
def test_reshape_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every dtype, layout and interleaved buffer type the ttnn.reshape docstring lists."""
    check_readable(dtype, layout, buffer_type)
    # The TILE reshape below moves data, which the docstring supports for UINT16 on Wormhole B0 and Blackhole.
    if (
        dtype == ttnn.uint16
        and layout == ttnn.TILE_LAYOUT
        and not (ttnn.device.is_wormhole_b0(device) or ttnn.device.is_blackhole(device))
    ):
        pytest.skip(f"UINT16 reshapes that move data need Wormhole B0 or Blackhole, not {device.arch()}")
    memory_config = interleaved_memory_config(buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input((1, 2, 50, 64), dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    # The last dim stays the same, so block-float values come back unchanged; for TILE the data still moves.
    output = ttnn.reshape(input_tensor, (1, 1, 100, 64), memory_config=memory_config)

    assert output.dtype == dtype
    assert output.layout == layout
    assert output.memory_config().buffer_type == buffer_type
    assert_exact(ttnn.to_torch(input_tensor).reshape(1, 1, 100, 64), ttnn.to_torch(output))


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((4,), (1, 1, 2, 2)),
        ((1, 1, 2, 2), (4,)),
        ((1, 3, 5, 7), (7, 5, 3)),
        ((2, 32, 17), (2, 17, 32)),
        ((1, 256, 1024), (1, 256, 16, 64)),
        ((16, 33, 1), (176, 3, 1)),
    ],
)
# Row-major reshape ignores pad_value, so it runs once; tile padding runs with each value (a fractional value
# truncates, an out-of-range one saturates).
@pytest.mark.parametrize(
    "layout, pad_value",
    [(ttnn.ROW_MAJOR_LAYOUT, None)] + [(ttnn.TILE_LAYOUT, value) for value in (None, 0, 255, 1.999, 300.0)],
)
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
def test_reshape_uint8(device, input_shape, output_shape, layout, memory_config, pad_value):
    torch_input = full_range_input(input_shape, ttnn.uint8)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.uint8, layout=layout, device=device, memory_config=memory_config
    )
    output = ttnn.reshape(input_tensor, output_shape, pad_value=pad_value)

    assert output.dtype == ttnn.uint8
    assert output.layout == layout
    assert_exact(torch_input.reshape(output_shape), ttnn.to_torch(output))

    # to_torch drops tile padding, so read the physical tile and check the lanes outside the logical h x w.
    if layout == ttnn.TILE_LAYOUT and pad_value is not None:
        h, w = ((1,) + tuple(output_shape))[-2:]
        padded = output.cpu().to_torch_with_padded_shape()
        padded = padded.reshape(-1, padded.shape[-2], padded.shape[-1])
        in_padding = torch.ones(padded.shape[-2:], dtype=torch.bool)
        in_padding[:h, :w] = False
        expected = min(int(pad_value), 255)
        assert (padded[:, in_padding] == expected).all(), f"expected tile padding to equal {expected}"


@pytest.mark.parametrize(
    "strategy, core_grid",
    [
        (ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=4, x=1)),
        (ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=1, x=3)),
        (ttnn.ShardStrategy.BLOCK, ttnn.CoreGrid(y=2, x=3)),
    ],
)
@pytest.mark.parametrize("pad_value", [None, 5, 1.999])
def test_reshape_uint8_sharded(device, strategy, core_grid, pad_value):
    # The output height 48 is not a tile multiple, so an explicit pad_value takes the sharded fill branch.
    input_shape, output_shape = (1, 1, 128, 96), (1, 1, 48, 256)
    torch_input = full_range_input(input_shape, ttnn.uint8)
    sharded_config = ttnn.create_sharded_memory_config(
        shape=input_shape,
        core_grid=core_grid,
        strategy=strategy,
        use_height_and_width_as_shard_shape=False,
    )
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device, memory_config=sharded_config
    )
    output = ttnn.reshape(input_tensor, output_shape, pad_value=pad_value)

    assert output.dtype == ttnn.uint8
    assert output.memory_config().is_sharded()
    assert_exact(torch_input.reshape(output_shape), ttnn.to_torch(output))

    if pad_value is not None:
        h, w = output_shape[-2:]
        interleaved = ttnn.sharded_to_interleaved(output, ttnn.DRAM_MEMORY_CONFIG)
        padded = interleaved.cpu().to_torch_with_padded_shape()
        padded = padded.reshape(-1, padded.shape[-2], padded.shape[-1])
        in_padding = torch.ones(padded.shape[-2:], dtype=torch.bool)
        in_padding[:h, :w] = False
        expected = min(int(pad_value), 255)
        assert (padded[:, in_padding] == expected).all(), f"expected tile padding to equal {expected}"


@pytest.mark.parametrize("pad_value", [None, 5])
def test_reshape_uint8_interleaved_to_sharded(device, pad_value):
    # Interleaved input, sharded output: the padded output height 48 takes the sharded fill branch.
    input_shape, output_shape = (1, 1, 128, 96), (1, 1, 48, 256)
    torch_input = full_range_input(input_shape, ttnn.uint8)
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    output_config = ttnn.create_sharded_memory_config(
        shape=output_shape,
        core_grid=ttnn.CoreGrid(y=2, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=False,
    )
    output = ttnn.reshape(input_tensor, output_shape, memory_config=output_config, pad_value=pad_value)

    assert output.memory_config().is_sharded()
    assert_exact(torch_input.reshape(output_shape), ttnn.to_torch(output))

    if pad_value is not None:
        h, w = output_shape[-2:]
        padded = ttnn.sharded_to_interleaved(output, ttnn.DRAM_MEMORY_CONFIG).cpu().to_torch_with_padded_shape()
        padded = padded.reshape(-1, padded.shape[-2], padded.shape[-1])
        in_padding = torch.ones(padded.shape[-2:], dtype=torch.bool)
        in_padding[:h, :w] = False
        assert (padded[:, in_padding] == pad_value).all(), f"expected tile padding to equal {pad_value}"


# (input shape, [W, Z, Y, X]) per layout, each within the rules of the ttnn.reshape_on_device docstring.
_RESHAPE_ON_DEVICE_CASES = {
    ttnn.TILE_LAYOUT: [
        ((1, 2, 64, 64), (1, 1, 128, 64)),  # same last dim: a view of the input
        ((1, 2, 64, 64), (2, 1, 32, 128)),
        ((1, 2, 64, 96), (1, 2, 96, 64)),  # neither last dim is a multiple of the other
        ((1, 2, 64, 64), (-1, 1, 32, 128)),  # W inferred
    ],
    ttnn.ROW_MAJOR_LAYOUT: [
        ((1, 2, 50, 64), (1, 1, 100, 64)),  # same last dim: a view of the input
        ((1, 2, 32, 64), (1, 2, 64, 32)),
        ((1, 2, 30, 32), (1, 2, 10, 96)),  # the larger last dim is 3 times the smaller
        ((1, 2, 30, 16), (1, 2, 60, 8)),
        ((1, 2, 30, 8), (1, -1, 15, 16)),  # Z inferred
    ],
}
# ROW_MAJOR last dims that are not both multiples of 8, which need a BFLOAT16 input.
_RESHAPE_ON_DEVICE_BFLOAT16_CASES = [((1, 2, 30, 10), (1, 2, 20, 15)), ((1, 2, 30, 16), (1, 2, 40, 12))]


def _reshape_on_device_needs_l1_input(dtype, layout, input_last_dim, output_last_dim, device):
    """The DRAM rule of the ttnn.reshape_on_device docstring: a ROW_MAJOR input whose last dim changes, with both last
    dims multiples of 8, can be in DRAM only with rows that are a multiple of 32 bytes on Wormhole, or of 64 bytes on
    Blackhole."""
    row_bytes = input_last_dim * (2 if dtype == ttnn.bfloat16 else 4)
    return (
        layout == ttnn.ROW_MAJOR_LAYOUT
        and input_last_dim != output_last_dim
        and input_last_dim % 8 == 0
        and output_last_dim % 8 == 0
        and row_bytes % (64 if ttnn.device.is_blackhole(device) else 32) != 0
    )


@pytest.mark.parametrize("output_buffer_type", docstring_interleaved_buffer_type_params(ttnn.reshape_on_device))
@pytest.mark.parametrize("input_buffer_type", docstring_interleaved_buffer_type_params(ttnn.reshape_on_device))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.reshape_on_device))
def test_reshape_on_device_docstring_supported_inputs(dtype, layout, input_buffer_type, output_buffer_type, device):
    """Runs every dtype, layout and interleaved buffer type the ttnn.reshape_on_device docstring lists, keeping and
    changing the last dim as its rules allow, into every interleaved buffer type the docstring lists and with the
    default memory_config. A reshape that keeps the last dim returns a view of the input when memory_config is None or
    equal to the input's memory_config, and a copy using the provided memory_config otherwise."""
    check_readable(dtype, layout, input_buffer_type, output_buffer_type)
    cases = _RESHAPE_ON_DEVICE_CASES[layout]
    if dtype == ttnn.bfloat16 and layout == ttnn.ROW_MAJOR_LAYOUT:
        cases = cases + _RESHAPE_ON_DEVICE_BFLOAT16_CASES
    for input_shape, output_shape in cases:
        output_last_dim = torch.empty(input_shape).reshape(output_shape).shape[-1]
        if input_buffer_type == ttnn.BufferType.DRAM and _reshape_on_device_needs_l1_input(
            dtype, layout, input_shape[-1], output_last_dim, device
        ):
            continue
        input_tensor = ttnn.from_torch(
            full_range_input(input_shape, dtype),
            dtype=dtype,
            layout=layout,
            device=device,
            memory_config=interleaved_memory_config(input_buffer_type),
        )
        expected = ttnn.to_torch(input_tensor).reshape(output_shape)
        same_last_dim = output_last_dim == input_shape[-1]
        for memory_config in (interleaved_memory_config(output_buffer_type), None):
            output = ttnn.reshape_on_device(input_tensor, *output_shape, memory_config=memory_config)

            assert output.dtype == dtype
            assert output.layout == layout
            assert output.memory_config() == (memory_config or input_tensor.memory_config())
            if same_last_dim and output.memory_config() == input_tensor.memory_config():
                assert output.buffer_address() == input_tensor.buffer_address()
            assert_exact(expected, ttnn.to_torch(output))


# A reshape that keeps the last dim, per layout, with the shard shape of each shard layout for its [rows, 64] output.
_RESHAPE_ON_DEVICE_VIEW_CASES = {
    ttnn.TILE_LAYOUT: ((1, 2, 64, 64), (1, 1, 128, 64)),
    ttnn.ROW_MAJOR_LAYOUT: ((1, 2, 50, 64), (1, 1, 100, 64)),
}
_TWO_CORES = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})


@pytest.mark.parametrize(
    "memory_layout, buffer_type", docstring_sharded_params(ttnn.reshape_on_device, "Sharded output")
)
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.reshape_on_device))
def test_reshape_on_device_docstring_sharded_outputs(memory_layout, buffer_type, dtype, layout, device):
    """Runs every dtype and layout the ttnn.reshape_on_device docstring lists, from a DRAM interleaved input, into each
    shard layout and buffer type of its Sharded output item, with a reshape that keeps the last dim."""
    check_readable(memory_layout, buffer_type, dtype, layout)
    input_shape, output_shape = _RESHAPE_ON_DEVICE_VIEW_CASES[layout]
    rows, width = math.prod(output_shape[:-1]), output_shape[-1]
    shard_shape = (rows // 2, width) if memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED else (rows, width // 2)
    memory_config = ttnn.MemoryConfig(
        memory_layout, buffer_type, ttnn.ShardSpec(_TWO_CORES, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )
    input_tensor = ttnn.from_torch(
        full_range_input(input_shape, dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    expected = ttnn.to_torch(input_tensor).reshape(output_shape)

    output = ttnn.reshape_on_device(input_tensor, *output_shape, memory_config=memory_config)

    assert output.dtype == dtype
    assert output.layout == layout
    assert output.memory_config() == memory_config
    assert_exact(expected, ttnn.to_torch(output))


def test_reshape_on_device_rejects_unaligned_dram_rows(device, expect_error):
    """A BFLOAT16 ROW_MAJOR input in DRAM with rows of 48 bytes, reshaped to a new width, breaks the DRAM rule of the
    ttnn.reshape_on_device docstring. The op raises instead of returning misplaced rows."""
    input_tensor = ttnn.from_torch(
        torch.ones(1, 1, 96, 24), dtype=ttnn.bfloat16, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    with expect_error(RuntimeError, "multiple of the DRAM alignment"):
        ttnn.reshape_on_device(input_tensor, 1, 1, 48, 48)


_HOST_RESHAPE_OPS = {"ttnn": ttnn.reshape, "quasar": ttnn.experimental.quasar.reshape}


def _host_tile_input(shape, dtype):
    """A host TILE tensor. Block floats get values with one exponent, so values that move to another block come back
    exactly."""
    torch.manual_seed(0)
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        magnitude = 1 + torch.rand(shape)
        torch_input = torch.where(torch.rand(shape) < 0.5, -magnitude, magnitude)
    elif dtype == ttnn.uint32:
        torch_input = torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
    elif dtype == ttnn.int32:
        torch_input = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    elif dtype == ttnn.uint16:
        torch_input = torch.randint(0, 2**16, shape, dtype=torch.int32)
    elif dtype == ttnn.uint8:
        torch_input = torch.randint(0, 2**8, shape, dtype=torch.int32)
    else:
        torch_input = torch.randn(shape, dtype=torch.float32)
    return ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT)


@pytest.mark.parametrize("op_name", list(_HOST_RESHAPE_OPS))
@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32, ttnn.int32, ttnn.uint16, ttnn.uint8],
    ids=str,
)
@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ((1, 1, 32, 64), (1, 1, 64, 32)),  # last dim changes
        ((1, 1, 30, 64), (1, 1, 60, 32)),  # last dim changes, padded height
        ((2, 3, 32, 32), (1, 12, 16, 32)),  # same last dim, second-last dim changes off the tile height
        ((1, 1, 32, 64), (64, 32)),  # rank changes too
        ((2, 1, 32, 64), (1, 2, 32, 64)),  # same last two dims: still a view
        ((1, 1, 64, 64), (1, 2, 32, 64)),  # second-last dims on the tile height: still a view
    ],
)
def test_reshape_host_tile(op_name, dtype, input_shape, output_shape):
    """A host TILE tensor holds its data in tile order, so a reshape that moves values between tiles must re-tile it,
    as the device path does, instead of relabelling the buffer."""
    input_tensor = _host_tile_input(input_shape, dtype)
    output = _HOST_RESHAPE_OPS[op_name](input_tensor, output_shape)

    assert output.storage_type() == ttnn.StorageType.HOST
    assert output.layout == ttnn.TILE_LAYOUT
    assert output.dtype == dtype
    assert list(output.shape) == list(output_shape)
    assert_exact(ttnn.to_torch(input_tensor).reshape(output_shape), ttnn.to_torch(output))


@pytest.mark.parametrize("op_name", list(_HOST_RESHAPE_OPS))
def test_reshape_host_tile_keeps_tile_shape(op_name):
    """The re-tiled host tensor keeps the input's tile shape."""
    torch_input = torch.randn((1, 1, 32, 64), dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile([16, 32]))
    output = _HOST_RESHAPE_OPS[op_name](input_tensor, (1, 1, 64, 32))

    assert output.tile.tile_shape == [16, 32]
    assert_exact(torch_input.reshape(1, 1, 64, 32), ttnn.to_torch(output))


@pytest.mark.parametrize("op_name", list(_HOST_RESHAPE_OPS))
def test_reshape_host_tile_explicit_padded_shape_is_a_view(op_name):
    """A reshape that passes its own padded shape relabels the logical shape inside the existing padding, as conv
    weight preparation does, so the host tile buffer is kept as is."""
    torch_input = torch.randn((1, 1, 64, 64), dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    output = _HOST_RESHAPE_OPS[op_name](input_tensor, ttnn.Shape([1, 1, 60, 50]), ttnn.Shape([1, 1, 64, 64]))

    assert list(output.shape) == [1, 1, 60, 50]
    assert list(output.padded_shape) == [1, 1, 64, 64]
    assert_exact(torch_input[:, :, :60, :50], ttnn.to_torch(output))


@pytest.mark.parametrize("op_name", list(_HOST_RESHAPE_OPS))
def test_reshape_host_tile_after_explicit_padded_shape(op_name):
    """A plain reshape of a host tensor that carries a caller-chosen padded shape re-tiles it: its buffer holds more
    tiles than the new shape's standard spec describes."""
    reshape = _HOST_RESHAPE_OPS[op_name]
    torch.manual_seed(0)
    torch_input = torch.randn((2, 64, 64), dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    relabelled = reshape(input_tensor, ttnn.Shape([2, 32, 64]), ttnn.Shape([2, 64, 64]))
    output = reshape(relabelled, (1, 64, 64))

    assert list(output.padded_shape) == [1, 64, 64]
    assert_exact(torch_input[:, :32, :].reshape(1, 64, 64), ttnn.to_torch(output))


@pytest.mark.parametrize("op_name", list(_HOST_RESHAPE_OPS))
@pytest.mark.parametrize(
    "dtype, pad_value",
    [
        (ttnn.bfloat16, 7.0),
        (ttnn.float32, 7.0),
        (ttnn.uint32, 5),
        (ttnn.int32, -3.0),
        (ttnn.uint16, 5),
        (ttnn.uint8, 5),
    ],
    ids=["bfloat16", "float32", "uint32", "int32", "uint16", "uint8"],
)
def test_reshape_host_tile_pad_value(op_name, dtype, pad_value):
    """A host reshape that moves values between tiles fills the new tile padding with pad_value, as the device path
    does."""
    input_tensor = _host_tile_input((1, 1, 32, 64), dtype)
    output = _HOST_RESHAPE_OPS[op_name](input_tensor, (1, 1, 16, 128), pad_value=pad_value)

    assert list(output.padded_shape) == [1, 1, 32, 128]
    assert_exact(ttnn.to_torch(input_tensor).reshape(1, 1, 16, 128), ttnn.to_torch(output))
    assert (output.to_torch_with_padded_shape()[..., 16:, :] == pad_value).all()


@pytest.mark.parametrize("op_name", list(_HOST_RESHAPE_OPS))
@pytest.mark.parametrize("dtype", ttnn.MX_DTYPES, ids=str)
def test_reshape_host_tile_mx(op_name, dtype, expect_error):
    """MX tensors take only views, on the host as on device: a reshape that keeps the tiles in order keeps the MX
    blocks, and one that would re-tile them is rejected."""
    reshape = _HOST_RESHAPE_OPS[op_name]
    torch.manual_seed(0)
    input_tensor = ttnn.from_torch(torch.randn((2, 1, 32, 64)), dtype=dtype, layout=ttnn.TILE_LAYOUT)

    output = reshape(input_tensor, (1, 2, 32, 64))

    assert output.dtype == dtype
    assert_exact(ttnn.to_torch(input_tensor).reshape(1, 2, 32, 64), ttnn.to_torch(output))
    with expect_error(RuntimeError, "supports only views that keep its tiles in order"):
        reshape(input_tensor, (2, 1, 64, 32))


def _sharded_memory_config(memory_layout, grid_size):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_size[0] - 1, grid_size[1] - 1))})
    if memory_layout is None:
        return ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([1, 32, 32]), grid))
    shard_spec = ttnn.ShardSpec(grid, [32, 32], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(memory_layout, ttnn.BufferType.L1, shard_spec)


# (memory layout or None for ND, input shape, core grid, new shape): each new shape moves values between tiles, except
# nd-same-width's, which keeps the last dim and moves the second-to-last between tile multiples. An ND-only readback
# can't take that as a view either: the host view of an ND-sharded tensor takes no change of padded shape.
_SHARDED_READBACKS = {
    "height": (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (64, 32), (2, 1), (32, 64)),
    "width": (ttnn.TensorMemoryLayout.WIDTH_SHARDED, (32, 64), (2, 1), (64, 32)),
    "block": (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (64, 64), (2, 2), (32, 128)),
    "nd": (None, (2, 32, 64), (2, 2), (2, 64, 32)),
    "nd-same-width": (None, (2, 32, 64), (2, 2), (1, 64, 64)),
}


@pytest.mark.parametrize("op_name", list(_HOST_RESHAPE_OPS))
@pytest.mark.parametrize(
    "readback",
    [pytest.param(name, marks=pytest.mark.requires_grid_size(spec[2])) for name, spec in _SHARDED_READBACKS.items()],
)
def test_reshape_host_tile_sharded_readback(device, op_name, readback):
    """A host tensor read back from a sharded device tensor keeps its shard spec, sized for its own shape. A host
    reshape that re-tiles it lays the result out for the new shape, so the result goes back to the device as is."""
    memory_layout, shape, grid_size, new_shape = _SHARDED_READBACKS[readback]
    memory_config = _sharded_memory_config(memory_layout, grid_size)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    host_input = ttnn.from_device(
        ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    )
    assert host_input.memory_config().is_sharded()

    output = _HOST_RESHAPE_OPS[op_name](host_input, new_shape)

    assert list(output.shape) == list(new_shape)
    assert output.memory_config().is_sharded()
    assert_exact(torch_input.reshape(new_shape), ttnn.to_torch(output))
    assert_exact(torch_input.reshape(new_shape), ttnn.to_torch(ttnn.to_device(output, device)))


@pytest.mark.parametrize("op_name", list(_HOST_RESHAPE_OPS))
def test_reshape_host_tile_sharded_readback_chained(device, op_name):
    """A sharded readback relabelled to a smaller logical shape inside its padded shape keeps its shard spec, which no
    longer fits the standard padding of the smaller shape. Reshaping it again still re-tiles it."""
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [64, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    torch_input = torch.randn((64, 64), dtype=torch.bfloat16)
    host_input = ttnn.from_device(
        ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    )
    relabelled = _HOST_RESHAPE_OPS[op_name](host_input, ttnn.Shape([32, 64]), ttnn.Shape([64, 64]))
    assert relabelled.memory_config().is_sharded()

    output = _HOST_RESHAPE_OPS[op_name](relabelled, (64, 32))

    assert list(output.shape) == [64, 32]
    assert_exact(torch_input[:32].reshape(64, 32), ttnn.to_torch(output))


@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        # These cases are conv2d's flatten of a DRAM-sliced output, with a width
        # that is not whole tiles.
        ((1, 2, 40, 32), (1, 1, 80, 32)),
        ((1, 64, 74, 512), (1, 1, 64 * 74, 512)),
        ((2, 5, 19, 96), (1, 1, 190, 96)),
        # These cases cover odd widths, single rows, padded channels and the
        # reverse direction.
        ((1, 3, 37, 64), (1, 1, 111, 64)),
        ((1, 7, 1, 32), (1, 1, 7, 32)),
        ((1, 2, 17, 20), (1, 1, 34, 20)),
        ((1, 1, 80, 32), (1, 2, 40, 32)),
        ((3, 1, 45, 48), (1, 5, 27, 48)),
        # These cases pass rank-3 shapes to the API.
        ((4, 33, 48), (2, 66, 48)),
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32])
@pytest.mark.parametrize("buffer_type", [ttnn.BufferType.DRAM, ttnn.BufferType.L1])
def test_reshape_tiled_keeps_last_dim(input_shape, output_shape, dtype, buffer_type, device):
    """With RUNTIME_ROWS, a tiled reshape that keeps the last dim moves whole
    rows; its kernels compute the rows each output tile takes instead of reading
    a page map."""
    torch.manual_seed(0)
    if dtype == ttnn.uint32:
        torch_input = torch.randint(0, 2000, input_shape, dtype=torch.int32)
    elif dtype == ttnn.int32:
        torch_input = torch.randint(-1000, 1000, input_shape, dtype=torch.int32)
    else:
        torch_input = torch.randn(input_shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
    memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
    x = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
    y = ttnn.reshape(x, output_shape, reshape_tile_mode=ttnn.TileReshapeMapMode.RUNTIME_ROWS)
    assert tuple(y.shape) == output_shape
    # uint32 comes back as torch.uint32, which torch does not compare with
    # int32.
    assert torch.equal(ttnn.to_torch(y).to(torch_input.dtype), torch_input.reshape(output_shape))
    # The tile padding is zero, as from_torch pads the input. Rows past the
    # output's dim -2 hold no stale rows of another output tile.
    padded = y.cpu().to_torch_with_padded_shape().to(torch_input.dtype)
    expected = torch.zeros(padded.shape, dtype=torch_input.dtype)
    expected[..., : output_shape[-2], : output_shape[-1]] = torch_input.reshape(output_shape)
    assert torch.equal(padded, expected)


def test_reshape_tiled_keeps_last_dim_sub_core_grids(device):
    """The row reshape runs on the given sub-core grid."""
    torch.manual_seed(0)
    torch_input = torch.randn((1, 3, 37, 64), dtype=torch.bfloat16)
    x = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 1))])
    y = ttnn.reshape(x, (1, 1, 111, 64), sub_core_grids=grid, reshape_tile_mode=ttnn.TileReshapeMapMode.RUNTIME_ROWS)
    assert torch.equal(ttnn.to_torch(y), torch_input.reshape(1, 1, 111, 64))


def test_reshape_tiled_keeps_last_dim_uint8(device):
    """uint8 doesn't take the row reshape by default, so the native path is
    forced to run it."""
    torch.manual_seed(0)
    torch_input = torch.randint(0, 255, (1, 2, 17, 64), dtype=torch.uint8)
    x = ttnn.from_torch(torch_input, dtype=ttnn.uint8, layout=ttnn.TILE_LAYOUT, device=device)
    y = ttnn._ttnn.operations.data_movement.reshape_force_native(
        x, [1, 1, 34, 64], reshape_tile_mode=ttnn.TileReshapeMapMode.RUNTIME_ROWS
    )
    assert torch.equal(ttnn.to_torch(y).to(torch.uint8), torch_input.reshape(1, 1, 34, 64))


def test_reshape_tiled_keeps_last_dim_two_shapes_same_channels(device):
    """Shapes A, B, A with the same last dim and different rows: with
    RUNTIME_ROWS the interleaved row reshape builds one program for A and
    reuses it for B and the second A, and every result is exact."""
    torch.manual_seed(0)
    shape_a, shape_b = ((1, 2, 40, 32), (1, 1, 80, 32)), ((1, 3, 19, 32), (1, 1, 57, 32))
    added = []
    for input_shape, output_shape in (shape_a, shape_b, shape_a):
        torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
        x = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
        entries = device.num_program_cache_entries()
        y = ttnn.reshape(x, output_shape, reshape_tile_mode=ttnn.TileReshapeMapMode.RUNTIME_ROWS)
        added.append(device.num_program_cache_entries() - entries)
        assert torch.equal(ttnn.to_torch(y), torch_input.reshape(output_shape)), input_shape
    assert added == [1, 0, 0], added


@pytest.mark.parametrize("output_sharded", [True, False], ids=["to_sharded", "to_interleaved"])
def test_reshape_tiled_keeps_last_dim_height_sharded(output_sharded, device):
    """The row reshape reads and writes through tensor accessors, so
    height-sharded L1 tensors take it as well."""
    torch.manual_seed(0)
    input_shape, output_shape = (1, 4, 40, 64), (1, 1, 160, 64)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    sharded = ttnn.create_sharded_memory_config(
        (64, 64),
        core_grid=ttnn.CoreGrid(y=1, x=4),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    x = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=sharded)
    y = ttnn.reshape(
        x,
        output_shape,
        memory_config=None if output_sharded else ttnn.DRAM_MEMORY_CONFIG,
        reshape_tile_mode=ttnn.TileReshapeMapMode.RUNTIME_ROWS,
    )
    assert y.is_sharded() == output_sharded
    assert torch.equal(ttnn.to_torch(y), torch_input.reshape(output_shape))
