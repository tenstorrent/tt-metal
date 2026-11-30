# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc
from tests.ttnn.unit_tests.base_functionality.test_narrow import assert_quality
from tt_py_test_utils_common.utility_functions import run_for_blackhole


@pytest.mark.parametrize(
    "first_dtype, second_dtype",
    [
        (ttnn.bfloat8_b, ttnn.bfloat16),
        (ttnn.bfloat8_b, ttnn.float32),
        (ttnn.bfloat16, ttnn.bfloat8_b),
        (ttnn.bfloat16, ttnn.float32),
        (ttnn.float32, ttnn.bfloat8_b),
        (ttnn.float32, ttnn.bfloat16),
    ],
)
@pytest.mark.parametrize("input_in_l1", [True, False])
@pytest.mark.parametrize("keep_l1_aligned", [True, False])
def test_interleaved_to_sharded_hash(device, first_dtype, second_dtype, input_in_l1, keep_l1_aligned):
    # Sample tensor size and shard config
    input_tensor_shape = (1, 1, 512, 512)
    input_memory_config = ttnn.L1_MEMORY_CONFIG if input_in_l1 else ttnn.DRAM_MEMORY_CONFIG

    # L1 grid and calculations
    l1_core_grid_x = 4
    l1_core_grid_y = 4
    l1_shard_grid = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(l1_core_grid_x - 1, l1_core_grid_y - 1))}
    )
    l1_h, l1_w = input_tensor_shape[2] // l1_core_grid_x, input_tensor_shape[3] // l1_core_grid_y

    # Shard spec and mem config
    shard_spec = ttnn.ShardSpec(l1_shard_grid, [l1_h, l1_w], ttnn.ShardOrientation.ROW_MAJOR)

    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.BLOCK_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )

    # Create input tensors and send to device
    input_tensor_torch = torch.randn(input_tensor_shape)
    input_tensor = ttnn.from_torch(input_tensor_torch, first_dtype, layout=ttnn.TILE_LAYOUT)
    input_tensor_device = ttnn.allocate_tensor_on_device(
        input_tensor.shape, input_tensor.dtype, input_tensor.layout, device, input_memory_config
    )
    ttnn.copy_host_to_device_tensor(input_tensor, input_tensor_device)

    # Do interleaved to sharded op on device several times to load the program from cache
    for iter in range(0, 5):
        output_tensor = ttnn.interleaved_to_sharded(
            input_tensor_device, sharded_mem_config, first_dtype, keep_l1_aligned=keep_l1_aligned
        )
        pcc_passed_a, pcc_message_a = assert_with_pcc(input_tensor_torch, ttnn.to_torch(output_tensor), pcc=0.9999)

        output_tensor = ttnn.interleaved_to_sharded(
            input_tensor_device, sharded_mem_config, second_dtype, keep_l1_aligned=keep_l1_aligned
        )
        pcc_passed_b, pcc_message_b = assert_with_pcc(input_tensor_torch, ttnn.to_torch(output_tensor), pcc=0.9999)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize(
    "tensor_shape, shard_shape, shard_grid",
    [
        [
            [2, 2, 128, 64],
            (128, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            [1, 1, 416, 64],
            (128, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_interleaved_to_dram_height_sharded(
    device, dtype, layout, tensor_shape, shard_shape, shard_grid, shard_orientation
):
    if dtype == ttnn.bfloat8_b and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("bfloat8_b not supported for i2s row-major")

    # Output memory config
    output_shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, shard_orientation)
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, output_shard_spec
    )

    # Test
    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=layout)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)
    ttnn_output_tensor = ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config)

    assert_quality(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize(
    "tensor_shape, shard_shape, shard_grid",
    [
        [
            [2, 1, 32, 512],
            (64, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            [1, 1, 64, 416],
            (64, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_interleaved_to_dram_width_sharded(
    device, dtype, layout, tensor_shape, shard_shape, shard_grid, shard_orientation
):
    if dtype == ttnn.bfloat8_b and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("bfloat8_b not supported for i2s row-major")

    # Output memory config
    output_shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, shard_orientation)
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, output_shard_spec
    )

    # Test
    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=dtype, layout=layout)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)
    ttnn_output_tensor = ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config)

    assert_quality(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor), dtype)


@pytest.mark.parametrize(
    "in_dtype, out_dtype",
    [
        [ttnn.bfloat8_b, ttnn.float32],
        [ttnn.float32, ttnn.bfloat8_b],
    ],
)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "tensor_shape, shard_type, shard_shape, shard_grid",
    [
        [
            [1, 1, 416, 64],
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            [1, 1, 64, 416],
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (64, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_interleaved_to_dram_sharded_convert_dtype(
    device, in_dtype, out_dtype, layout, tensor_shape, shard_type, shard_shape, shard_grid, shard_orientation
):
    # Output memory config
    output_shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, shard_orientation)
    output_mem_config = ttnn.MemoryConfig(shard_type, ttnn.BufferType.DRAM, output_shard_spec)

    # Test
    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=in_dtype, layout=layout)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)
    ttnn_output_tensor = ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config, out_dtype)

    effective_dtype = ttnn.bfloat8_b if (in_dtype == ttnn.bfloat8_b or out_dtype == ttnn.bfloat8_b) else out_dtype
    assert_quality(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor), effective_dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.float32])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("input_mem_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
@pytest.mark.parametrize(
    "tensor_shape, shard_type, shard_shape, shard_grid",
    [
        [
            [1, 1, 416, 64],
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (128, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        [
            [1, 1, 64, 416],
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (64, 128),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_interleaved_to_dram_sharded_via_to_memory_layout(
    device, dtype, layout, input_mem_config, tensor_shape, shard_type, shard_shape, shard_grid, shard_orientation
):
    if dtype == ttnn.bfloat8_b and layout == ttnn.ROW_MAJOR_LAYOUT:
        pytest.skip("bfloat8_b not supported for i2s row-major")

    # Output memory config
    output_shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, shard_orientation)
    output_mem_config = ttnn.MemoryConfig(shard_type, ttnn.BufferType.DRAM, output_shard_spec)

    # Test
    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=dtype, layout=layout, device=device, memory_config=input_mem_config
    )
    ttnn_output_tensor = ttnn.to_memory_config(ttnn_input_tensor, output_mem_config)

    assert_quality(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor), dtype)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize(
    "tensor_shape, nd_shard_shape, shard_grid",
    [
        # HEIGHT_SHARDED equivalent: shard covers full width, 4 shards along height
        [
            [1, 1, 128, 64],
            [1, 1, 32, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        # WIDTH_SHARDED equivalent: shard covers full height, 4 shards along width
        [
            [1, 1, 64, 256],
            [1, 1, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        # BLOCK_SHARDED equivalent: shard splits both dims, 2x2 grid
        [
            [1, 1, 128, 128],
            [1, 1, 64, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
        ],
        # 3D ND shard folding into HEIGHT_SHARDED: batch dim folds into shard height
        [
            [4, 32, 64],
            [2, 32, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ],
    ],
)
@pytest.mark.parametrize("shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
def test_interleaved_to_sharded_nd_with_equivalent_2d(
    device, layout, tensor_shape, nd_shard_shape, shard_grid, shard_orientation
):
    nd_shard_spec = ttnn.NdShardSpec(nd_shard_shape, shard_grid, orientation=shard_orientation)
    output_mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, nd_shard_spec)

    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.bfloat16, layout=layout)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)
    ttnn_output_tensor = ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config)

    assert_equal(torch_input_tensor, ttnn.to_torch(ttnn_output_tensor))


@pytest.mark.parametrize(
    "tensor_shape, nd_shard_shape, shard_grid",
    [
        # Sharding across non-adjacent dims: volume mismatch prevents 2D flattening
        [
            [6, 32, 64],
            [3, 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        ],
        # Sharding batch and spatial with non-trivial batch shard: can't fold to 2D
        [
            [4, 3, 32, 64],
            [2, 1, 32, 64],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 0))}),
        ],
    ],
)
def test_interleaved_to_sharded_rejects_pure_nd(device, tensor_shape, nd_shard_shape, shard_grid, expect_error):
    nd_shard_spec = ttnn.NdShardSpec(nd_shard_shape, shard_grid, orientation=ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, nd_shard_spec)

    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)

    with expect_error(RuntimeError, r"interleaved_to_sharded does not support ND sharding"):
        ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config)


# Row-major inputs reach the row-major scratch planning in compute_program_hash before validation runs.
@pytest.mark.parametrize(
    "tensor_shape, output_mem_config, message",
    [
        [
            [6, 32, 64],
            ttnn.MemoryConfig(
                ttnn.BufferType.L1,
                ttnn.NdShardSpec(
                    [3, 32, 32],
                    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
                    orientation=ttnn.ShardOrientation.ROW_MAJOR,
                ),
            ),
            r"interleaved_to_sharded does not support ND sharding",
        ],
        [[1, 1, 32, 64], ttnn.L1_MEMORY_CONFIG, r"Output memory config must be sharded"],
    ],
    ids=["pure_nd", "interleaved_output"],
)
def test_interleaved_to_sharded_row_major_rejects_unsharded_output_spec(
    device, tensor_shape, output_mem_config, message, expect_error
):
    ttnn_input_tensor = ttnn.from_torch(
        torch.randn(tensor_shape, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    with expect_error(RuntimeError, message):
        ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config)


@pytest.mark.parametrize(
    "tensor_shape, nd_shard_shape, nd_shard_grid, output_shard_shape, output_shard_grid",
    [
        # Same pure-ND config as above, paired with a legal 2D-sharded pre-allocated output:
        # 6*32 = 192 rows of 64, height-sharded 32 rows per core across 6 cores.
        [
            [6, 32, 64],
            [3, 32, 32],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
            (32, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 0))}),
        ],
    ],
)
def test_interleaved_to_sharded_rejects_pure_nd_with_preallocated_output(
    device, tensor_shape, nd_shard_shape, nd_shard_grid, output_shard_shape, output_shard_grid, expect_error
):
    """A pure-ND output config must be rejected even when a pre-allocated output is supplied.

    validate_inputs used to read the ND check off the caller's own spec, so this was wrongly accepted.
    """
    nd_shard_spec = ttnn.NdShardSpec(nd_shard_shape, nd_shard_grid, orientation=ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, nd_shard_spec)

    torch_input_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    ttnn_input_tensor = ttnn.from_torch(torch_input_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    ttnn_input_tensor = ttnn.to_device(ttnn_input_tensor, device)

    # Valid on its own terms, so the ND output config is the only thing left to object to.
    preallocated_output = ttnn.allocate_tensor_on_device(
        ttnn_input_tensor.shape,
        ttnn_input_tensor.dtype,
        ttnn_input_tensor.layout,
        device,
        ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(output_shard_grid, output_shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
        ),
    )

    with expect_error(RuntimeError, r"interleaved_to_sharded does not support ND sharding"):
        ttnn.interleaved_to_sharded(ttnn_input_tensor, output_mem_config, preallocated_output=preallocated_output)


def _single_core_l1(layout, shard_shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


def _zero_width_tile(device):
    return ttnn.from_torch(torch.zeros(1, 1, 32, 0).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)


def _zero_width_row_major(device):
    return ttnn.from_torch(torch.zeros(1, 1, 32, 0).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


# Each of these used to reach an integer division by the input width (or a truncated num_slices) on the host.
@pytest.mark.parametrize(
    "run, message",
    [
        (
            lambda device: ttnn.interleaved_to_sharded(
                _zero_width_tile(device),
                ttnn.CoreCoord(1, 1),
                [32, 32],
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
            "Input tensor width must be greater than 0",
        ),
        (
            lambda device: ttnn.interleaved_to_sharded(
                _zero_width_tile(device), _single_core_l1(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (32, 32))
            ),
            "Input tensor width must be greater than 0",
        ),
        (
            lambda device: ttnn.interleaved_to_sharded(
                _zero_width_row_major(device), _single_core_l1(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (32, 32))
            ),
            "Input tensor width must be greater than 0",
        ),
        (
            lambda device: ttnn.interleaved_to_sharded_partial(
                _zero_width_tile(device),
                ttnn.CoreCoord(1, 1),
                [32, 32],
                1,
                0,
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
            "Input tensor width must be greater than 0",
        ),
        (
            lambda device: ttnn.interleaved_to_sharded_partial(
                ttnn.from_torch(torch.randn(1, 1, 64, 64).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device),
                ttnn.CoreCoord(1, 1),
                [32, 64],
                2**32,
                0,
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
            "num_slices must be at most UINT32_MAX",
        ),
        (
            lambda device: ttnn.sharded_to_interleaved_partial(
                ttnn.from_torch(
                    torch.randn(1, 1, 32, 32).bfloat16(),
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=_single_core_l1(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 32)),
                ),
                _zero_width_tile(device),
                1,
                0,
            ),
            "Cache tensor width must be greater than 0",
        ),
    ],
    ids=[
        "i2s_zero_width",
        "i2s_memory_config_zero_width",
        "i2s_memory_config_zero_width_row_major",
        "i2s_partial_zero_width",
        "i2s_partial_num_slices_wraps",
        "s2i_partial_zero_width_cache",
    ],
)
def test_sharding_rejects_zero_width_and_wrapping_slices(device, expect_error, run, message):
    with expect_error(RuntimeError, message):
        run(device)


@pytest.mark.parametrize(
    "shape, grid, shard_shape, num_slices, shard_scheme",
    [
        # Unaligned widths: the output used to report the padded width (128 / 96) as its logical width.
        ((1, 1, 64, 100), (1, 1), (64, 128), 1, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ((1, 1, 64, 100), (1, 1), (32, 128), 2, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ((1, 1, 128, 70), (2, 1), (32, 96), 2, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
        ((1, 1, 64, 100), (2, 1), (32, 64), 2, ttnn.TensorMemoryLayout.WIDTH_SHARDED),
        # Control: aligned width.
        ((1, 1, 64, 96), (1, 1), (32, 96), 2, ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
    ],
    ids=["w100_one_slice", "w100_two_slices", "w70_two_cores", "w100_width_sharded", "w96_aligned"],
)
def test_interleaved_to_sharded_partial_keeps_logical_width(device, shape, grid, shard_shape, num_slices, shard_scheme):
    torch.manual_seed(0)
    torch_input = torch.randn(shape).bfloat16()
    input_tensor = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    rows = shape[-2] // num_slices
    for slice_index in range(num_slices):
        output = ttnn.interleaved_to_sharded_partial(
            input_tensor,
            ttnn.CoreCoord(*grid),
            list(shard_shape),
            num_slices,
            slice_index,
            shard_scheme,
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        assert list(output.shape) == [1, 1, rows, shape[-1]]
        expected = torch_input[:, :, slice_index * rows : (slice_index + 1) * rows, :]
        assert_equal(expected, ttnn.to_torch(output))


def _rm_bits(t):
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t.to(torch.int64)


def _rm_make(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype == ttnn.bfloat16:
        return torch.randn(shape, generator=g).to(torch.bfloat16)
    if dtype == ttnn.float32:
        return torch.randn(shape, generator=g, dtype=torch.float32)
    return torch.randint(0, 2**31 - 1, shape, generator=g, dtype=torch.int32)


_RM_ELEMENT_BYTES = {ttnn.bfloat16: 2, ttnn.float32: 4, ttnn.uint32: 4}


@pytest.mark.parametrize(
    "dtype, row_bytes, rows_per_core, grid, orientation",
    [
        (ttnn.bfloat16, 48, 100, "full", ttnn.ShardOrientation.ROW_MAJOR),
        (ttnn.bfloat16, 256, 513, "full", ttnn.ShardOrientation.COL_MAJOR),
        (ttnn.float32, 32, 100, "one_row", ttnn.ShardOrientation.ROW_MAJOR),
        (ttnn.uint32, 240, 100, "full", ttnn.ShardOrientation.ROW_MAJOR),
        (ttnn.bfloat16, 512, 100, "full", ttnn.ShardOrientation.ROW_MAJOR),
    ],
)
def test_interleaved_to_sharded_row_major_dram(device, dtype, row_bytes, rows_per_core, grid, orientation):
    _run_row_major_dram(device, dtype, row_bytes, rows_per_core, grid, orientation)


# Each case sits at one edge of the Blackhole bank-run gate in uses_bank_runs() with every other condition met,
# so the reader it takes is known from the id: rows of at most 256 B (aligned page), at least 8 rows per DRAM
# bank per shard, and DRAM-unaligned rows or at least 32 cores. rows_per_core=None means exactly 8 rows per bank.
@pytest.mark.parametrize(
    "row_bytes, rows_per_core, grid",
    [
        (256, None, "full"),
        (288, None, "full"),
        (48, None, "full"),
        (48, -1, "full"),
        (64, 100, "full"),
        (64, 100, "one_row"),
    ],
    ids=[
        "256B_bank_runs",
        "288B_old_path",
        "8_rows_per_bank_bank_runs",
        "8_rows_per_bank_minus_1_old_path",
        "64B_aligned_full_grid_bank_runs",
        "64B_aligned_under_32_cores_old_path",
    ],
)
def test_interleaved_to_sharded_row_major_dram_gate_edges(device, row_bytes, rows_per_core, grid):
    min_rows_per_core = 8 * device.dram_grid_size().x
    if rows_per_core is None:
        rows_per_core = min_rows_per_core
    elif rows_per_core < 0:
        rows_per_core = min_rows_per_core + rows_per_core
    _run_row_major_dram(device, ttnn.bfloat16, row_bytes, rows_per_core, grid, ttnn.ShardOrientation.ROW_MAJOR)


def _run_row_major_dram(device, dtype, row_bytes, rows_per_core, grid, orientation):
    width = row_bytes // _RM_ELEMENT_BYTES[dtype]
    g = device.compute_with_storage_grid_size()
    grid_y = 1 if grid == "one_row" else g.y
    num_cores = g.x * grid_y
    rows = num_cores * rows_per_core - rows_per_core // 2
    shape = (1, 1, rows, width)

    torch_input = _rm_make(shape, dtype, seed=row_bytes * 1000 + rows_per_core)
    tt_input = ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, grid_y - 1))})
    sharded_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (rows_per_core, width), orientation),
    )

    for out in (
        ttnn.to_memory_config(tt_input, sharded_config),
        ttnn.interleaved_to_sharded(tt_input, sharded_config),
    ):
        assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        assert torch.equal(_rm_bits(ttnn.to_torch(out)), _rm_bits(torch_input))
        ttnn.deallocate(out)


@run_for_blackhole()
def test_interleaved_to_sharded_row_major_dram_under_l1_pressure(device):
    # Free L1 fits the output shard plus the old 4-page scratch but not the 16 KB bank-run stage.
    rows_per_core, width = 2048, 16
    g = device.compute_with_storage_grid_size()
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
    torch_input = _rm_make((1, 1, g.x * g.y * rows_per_core, width), ttnn.bfloat16, seed=0)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    sharded_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (rows_per_core, width), ttnn.ShardOrientation.ROW_MAJOR),
    )

    def check(out):
        assert torch.equal(_rm_bits(ttnn.to_torch(out)), _rm_bits(torch_input))
        ttnn.deallocate(out)

    # Caches the bank-run program so the pressured calls below must not hit it.
    check(ttnn.interleaved_to_sharded(tt_input, sharded_config))
    bank_runs_entries = device.num_program_cache_entries()

    tile_bytes = 2048
    output_shard_bytes = rows_per_core * width * 2
    bank_runs_stage_bytes = 16 * 1024
    target_free = output_shard_bytes + bank_runs_stage_bytes // 2
    l1_view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    blocker_tiles = (l1_view.largest_contiguous_bytes_free_per_bank - target_free) // tile_bytes
    blocker = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32 * blocker_tiles, 32 * l1_view.num_banks]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    try:
        free_after = ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
        assert output_shard_bytes + 1024 < free_after < output_shard_bytes + bank_runs_stage_bytes, free_after
        check(ttnn.interleaved_to_sharded(tt_input, sharded_config))
        # The key includes the scratch size picked from free L1, so the pressured call builds its own program.
        assert device.num_program_cache_entries() == bank_runs_entries + 1
        check(ttnn.to_memory_config(tt_input, sharded_config))
    finally:
        ttnn.deallocate(blocker)

    # With L1 free again the key picks the bank-run scratch and reuses the first program.
    entries = device.num_program_cache_entries()
    check(ttnn.interleaved_to_sharded(tt_input, sharded_config))
    assert device.num_program_cache_entries() == entries
