# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math
import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_conversion_params,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    docstring_quasar_dtypes,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_exact,
    convertible_input,
    full_range_input,
)
from tests.ttnn.python_api_testing.sweep_tests.ttnn_pytorch_ops import (
    tilize_with_val_padding as pytorch_tilize_with_val_padding,
)
from tt_py_test_utils_common.utility_functions import is_blackhole, is_quasar

torch.manual_seed(0)

params = [
    pytest.param(
        [[1, 1, 50, 50]],
        {
            "dtype": [ttnn.bfloat16],
            "layout": [ttnn.ROW_MAJOR_LAYOUT],
            "input_mem_config": [ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)],
            "output_mem_config": ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            "output_tensor_shape": [1, 1, 64, 64],
            "pad_value": 10.0,
        },
    )
]

params += [
    pytest.param(
        [[1, 1, 50, 50]],
        {
            "dtype": [ttnn.bfloat16],
            "layout": [ttnn.ROW_MAJOR_LAYOUT],
            "input_mem_config": [ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)],
            "output_mem_config": ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            "output_tensor_shape": [1, 1, 64, 64],
            "pad_value": 10.0,
        },
    )
]

params += [
    pytest.param(
        [[1, 1, 50, 50]],
        {
            "dtype": [ttnn.bfloat16],
            "layout": [ttnn.ROW_MAJOR_LAYOUT],
            "input_mem_config": [ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)],
            "output_mem_config": ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
            "output_tensor_shape": [1, 1, 64, 64],
            "pad_value": 50.0,
        },
    )
]

params += [
    pytest.param(
        [[1, 1, 50, 50]],
        {
            "dtype": [ttnn.bfloat16],
            "layout": [ttnn.ROW_MAJOR_LAYOUT],
            "input_mem_config": [ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)],
            "output_mem_config": ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
            "output_tensor_shape": [1, 1, 64, 64],
            "pad_value": -18.0,
        },
    )
]

# pad_value == 0.0 exercises the zero-fill path in the row-major tilize_with_val_padding
# reader kernel (the scalar fill_l1_range store loop that also handles non-zero pads).
# Only the multicore reader is covered: the single-core reader path is a broken legacy
# path (garbage output on device, unsupported oversized reads on the simulator) and is
# never used in production, where tilize_with_val_padding always runs multicore.
params += [
    pytest.param(
        [[1, 1, 50, 50]],
        {
            "dtype": [ttnn.bfloat16],
            "layout": [ttnn.ROW_MAJOR_LAYOUT],
            "input_mem_config": [ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)],
            "output_mem_config": ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            "output_tensor_shape": [1, 1, 64, 64],
            "pad_value": 0.0,
            "use_multicore": True,
        },
    )
]

# Column padding wider than one sub-block of the block-interleaved factory: every sub-block after
# the one holding the source's last column starts inside the padding region, so the reader must
# fill it without reading past the source row (the reader used to underflow the remaining width
# and read `width_size` bytes from a 64-byte row). The 100-wide input also exercises the
# misaligned (staging) path.
params += [
    pytest.param(
        [[1, 1, 32, in_w]],
        {
            "dtype": [ttnn.bfloat16],
            "layout": [ttnn.ROW_MAJOR_LAYOUT],
            "input_mem_config": [ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)],
            "output_mem_config": ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
            "output_tensor_shape": [1, 1, 32, out_w],
            "pad_value": 7.0,
        },
        id=f"wide_col_pad-{in_w}-{out_w}",
    )
    for in_w, out_w in [(32, 5120), (2048, 5120), (100, 8448)]
]


@pytest.mark.parametrize("input_shapes, tilize_with_val_padding_args", params)
def test_run_tilize_with_val_padding_test(input_shapes, tilize_with_val_padding_args, device, function_level_defaults):
    shape = input_shapes[0]
    torch_input = (torch.rand(shape) * 200 - 100).to(torch.bfloat16)

    output_tensor_shape = tilize_with_val_padding_args["output_tensor_shape"]
    pad_value = tilize_with_val_padding_args["pad_value"]
    use_multicore = tilize_with_val_padding_args.get("use_multicore", True)

    tt_input = ttnn.from_torch(
        torch_input,
        dtype=tilize_with_val_padding_args["dtype"][0],
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=tilize_with_val_padding_args["input_mem_config"][0],
    )
    tt_output = ttnn.tilize_with_val_padding(
        tt_input,
        output_tensor_shape,
        pad_value,
        memory_config=tilize_with_val_padding_args["output_mem_config"],
        use_multicore=use_multicore,
    )
    torch_output = tt_output.cpu().to_torch_with_padded_shape()

    torch_golden = pytorch_tilize_with_val_padding(torch_input, output_tensor_shape, pad_value)
    assert_equal(torch_golden, torch_output)


@pytest.mark.parametrize("input_shape", [(32, 15916), (16, 5210112), (48, 5210112), (180, 5210116)])
def test_run_tilize_large_row_input(device, input_shape):
    orig_shape = input_shape

    input = torch.randn(orig_shape, dtype=torch.bfloat16)
    halos = ttnn.from_torch(input, dtype=ttnn.bfloat16, device=device)
    halos_tile = ttnn.to_layout(halos, layout=ttnn.TILE_LAYOUT)
    halos_rm = ttnn.to_layout(halos_tile, layout=ttnn.ROW_MAJOR_LAYOUT)

    output = ttnn.to_torch(halos_rm)
    assert_equal(input, output)


@pytest.mark.parametrize(
    "tensor_shape, input_shard_shape, output_padded_shape, output_shard_shape, shard_core_grid",
    [
        (
            [3, 50, 96],
            [2, 50, 96],
            [3, 64, 96],
            [1, 64, 96],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
        (
            [3, 100, 158],
            [2, 64, 96],
            [3, 128, 160],
            [2, 96, 96],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
        (
            [4, 100, 160],
            [2, 100, 160],
            [4, 128, 160],
            [2, 128, 160],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
        (
            [3, 100, 158],
            [2, 64, 96],
            [3, 128, 160],
            [3, 96, 96],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
        (
            [5, 3, 100, 158],
            [4, 2, 64, 96],
            [5, 3, 128, 160],
            [5, 3, 96, 96],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))}),
        ),
    ],
)
@pytest.mark.parametrize("pad_value", [10.2, 0.0])
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_tilize_with_val_padding_nd_sharded(
    device,
    tensor_shape,
    input_shard_shape,
    output_padded_shape,
    output_shard_shape,
    shard_core_grid,
    pad_value,
    input_shard_orientation,
    output_shard_orientation,
):
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape, grid=shard_core_grid, orientation=input_shard_orientation
    )
    input_tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=input_tensor_spec, device=device)

    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_shard_shape, grid=shard_core_grid, orientation=output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)

    ttnn_output_tensor = ttnn.tilize_with_val_padding(
        input_ttnn_tensor,
        output_padded_shape,
        pad_value,
        memory_config=output_memory_config,
    )

    output_torch_tensor = ttnn_output_tensor.cpu().to_torch_with_padded_shape()  # ttnn.to_torch(ttnn_output_tensor)
    expected_torch_tensor = pytorch_tilize_with_val_padding(input_torch_tensor, output_padded_shape, pad_value)
    assert_equal(expected_torch_tensor, output_torch_tensor)


_ND_TO_INTERLEAVED_PARAMS = [
    (
        [3, 50, 96],
        [2, 50, 96],
        [3, 64, 96],
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
    ),
    (
        [3, 100, 158],
        [2, 64, 96],
        [3, 128, 160],
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
    ),
]


@pytest.mark.parametrize(
    "tensor_shape, input_shard_shape, output_padded_shape, shard_core_grid",
    _ND_TO_INTERLEAVED_PARAMS,
)
@pytest.mark.parametrize("pad_value", [10.2, 0.0])
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_tilize_with_val_padding_nd_sharded_to_interleaved(
    device, tensor_shape, input_shard_shape, output_padded_shape, shard_core_grid, pad_value, input_shard_orientation
):
    """tilize_with_val_padding: nd_sharded input -> interleaved output."""
    torch.manual_seed(0)
    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape, grid=shard_core_grid, orientation=input_shard_orientation
    )
    input_tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=input_tensor_spec, device=device)

    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    ttnn_output_tensor = ttnn.tilize_with_val_padding(
        input_ttnn_tensor, output_padded_shape, pad_value, memory_config=output_memory_config
    )
    output_torch_tensor = ttnn_output_tensor.cpu().to_torch_with_padded_shape()
    expected_torch_tensor = pytorch_tilize_with_val_padding(input_torch_tensor, output_padded_shape, pad_value)
    assert_equal(expected_torch_tensor, output_torch_tensor)


@pytest.mark.parametrize(
    "tensor_shape, output_padded_shape, output_shard_shape, shard_core_grid",
    [
        (
            [3, 50, 96],
            [3, 64, 96],
            [1, 64, 96],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
        (
            [3, 100, 158],
            [3, 128, 160],
            [2, 96, 96],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
    ],
)
@pytest.mark.parametrize("pad_value", [10.2, 0.0])
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
def test_tilize_with_val_padding_interleaved_to_nd_sharded(
    device, tensor_shape, output_padded_shape, output_shard_shape, shard_core_grid, pad_value, output_shard_orientation
):
    """tilize_with_val_padding: interleaved input -> nd_sharded output."""
    torch.manual_seed(0)
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(
        input_torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_shard_shape, grid=shard_core_grid, orientation=output_shard_orientation
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)
    ttnn_output_tensor = ttnn.tilize_with_val_padding(
        input_ttnn_tensor, output_padded_shape, pad_value, memory_config=output_memory_config
    )
    output_torch_tensor = ttnn_output_tensor.cpu().to_torch_with_padded_shape()
    expected_torch_tensor = pytorch_tilize_with_val_padding(input_torch_tensor, output_padded_shape, pad_value)
    assert_equal(expected_torch_tensor, output_torch_tensor)


@pytest.mark.parametrize(
    "tensor_shape, output_padded_shape, output_shard_shape, shard_core_grid",
    [
        (
            [3, 100, 128],
            [3, 128, 128],
            [3, 96, 96],
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
    ],
)
@pytest.mark.parametrize("pad_value", [10.2])
@pytest.mark.parametrize(
    "input_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        (
            2,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
    ],
)
def test_tilize_with_val_padding_legacy_sharded_to_nd_sharded(
    device,
    tensor_shape,
    output_padded_shape,
    output_shard_shape,
    shard_core_grid,
    pad_value,
    input_memory_layout,
    input_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    """tilize_with_val_padding: legacy 2D sharded input -> nd_sharded output."""
    torch.manual_seed(0)
    num_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[-1]

    height_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )
    shard_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {"shard_grid": block_shard_core_grid, "shard_shape": block_shard_shape},
    }
    layout_info = shard_layout_map[input_memory_layout]
    input_shard_spec = ttnn.ShardSpec(layout_info["shard_grid"], layout_info["shard_shape"], input_shard_orientation)
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, input_shard_spec)

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)

    output_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=output_shard_shape, grid=shard_core_grid, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    output_memory_config = ttnn.MemoryConfig(buffer_type=ttnn.BufferType.L1, nd_shard_spec=output_nd_shard_spec)
    ttnn_output_tensor = ttnn.tilize_with_val_padding(
        input_ttnn_tensor, output_padded_shape, pad_value, memory_config=output_memory_config
    )
    output_torch_tensor = ttnn_output_tensor.cpu().to_torch_with_padded_shape()
    expected_torch_tensor = pytorch_tilize_with_val_padding(input_torch_tensor, output_padded_shape, pad_value)
    assert_equal(expected_torch_tensor, output_torch_tensor)


# nd_sharded -> legacy: use tile-aligned output (H,W multiple of 32) and grid matching layout.
# Physical output 2D = (3*64, 64) = (192, 64).
# height: 2 cores in column, shard (96, 64) -> 2 height shards
# width:  2 cores in row,    shard (192, 32) -> 2 width shards, full height per shard
# block:  2 rows x 1 col,    shard (96, 64)  -> 2 height shards, 1 width shard
_ND_TO_LEGACY_PARAMS = [
    (
        [3, 50, 64],
        [2, 50, 64],
        [3, 64, 64],
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        (96, 64),
    ),
    (
        [3, 50, 64],
        [2, 50, 64],
        [3, 64, 64],
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        (192, 32),
    ),
    (
        [3, 50, 64],
        [2, 50, 64],
        [3, 64, 64],
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        (96, 64),
    ),
]


@pytest.mark.parametrize(
    "tensor_shape, input_shard_shape, output_padded_shape, shard_core_grid, output_memory_layout, output_shard_shape_legacy",
    _ND_TO_LEGACY_PARAMS,
)
@pytest.mark.parametrize("pad_value", [10.2])
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
def test_tilize_with_val_padding_nd_sharded_to_legacy_sharded(
    device,
    tensor_shape,
    input_shard_shape,
    output_padded_shape,
    shard_core_grid,
    output_memory_layout,
    output_shard_shape_legacy,
    pad_value,
    input_shard_orientation,
    output_shard_orientation,
):
    """tilize_with_val_padding: nd_sharded input -> legacy 2D sharded output."""
    torch.manual_seed(0)
    output_shard_spec = ttnn.ShardSpec(shard_core_grid, output_shard_shape_legacy, output_shard_orientation)
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)

    input_nd_shard_spec = ttnn.NdShardSpec(
        shard_shape=input_shard_shape, grid=shard_core_grid, orientation=input_shard_orientation
    )
    input_tensor_spec = ttnn.TensorSpec(
        shape=tensor_shape,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        nd_shard_spec=input_nd_shard_spec,
        buffer_type=ttnn.BufferType.L1,
    )
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, spec=input_tensor_spec, device=device)

    ttnn_output_tensor = ttnn.tilize_with_val_padding(
        input_ttnn_tensor, output_padded_shape, pad_value, memory_config=output_memory_config
    )
    output_torch_tensor = ttnn_output_tensor.cpu().to_torch_with_padded_shape()
    expected_torch_tensor = pytorch_tilize_with_val_padding(input_torch_tensor, output_padded_shape, pad_value)
    assert_equal(expected_torch_tensor, output_torch_tensor)


@pytest.mark.parametrize(
    "tensor_shape, output_padded_shape",
    [
        # Input smaller than output (padding in both dims). Shard row size must be multiple of 8 (16-byte alignment).
        ([3, 100, 128], [3, 128, 128]),
    ],
)
@pytest.mark.parametrize("pad_value", [10.2])
@pytest.mark.parametrize(
    "input_memory_layout",
    [
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ],
)
@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
@pytest.mark.parametrize(
    "num_shard_cores, standard_shard_core_grid, block_shard_core_grid",
    [
        (
            2,
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
    ],
)
def test_tilize_with_val_padding_legacy_sharded_to_interleaved(
    device,
    tensor_shape,
    output_padded_shape,
    pad_value,
    input_memory_layout,
    input_shard_orientation,
    num_shard_cores,
    standard_shard_core_grid,
    block_shard_core_grid,
):
    """tilize_with_val_padding: legacy 2D sharded input -> interleaved output."""
    torch.manual_seed(0)
    num_dims = len(tensor_shape)
    tensor_height = 1
    for i in range(num_dims - 1):
        tensor_height *= tensor_shape[i]
    tensor_width = tensor_shape[-1]

    height_shard_shape = (tensor_height // num_shard_cores, tensor_width)
    width_shard_shape = (tensor_height, tensor_width // num_shard_cores)
    block_shard_shape = (
        tensor_height // int(math.sqrt(num_shard_cores)),
        tensor_width // int(math.sqrt(num_shard_cores)),
    )
    shard_layout_map = {
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": height_shard_shape,
        },
        ttnn.TensorMemoryLayout.WIDTH_SHARDED: {
            "shard_grid": standard_shard_core_grid,
            "shard_shape": width_shard_shape,
        },
        ttnn.TensorMemoryLayout.BLOCK_SHARDED: {"shard_grid": block_shard_core_grid, "shard_shape": block_shard_shape},
    }
    layout_info = shard_layout_map[input_memory_layout]
    input_shard_spec = ttnn.ShardSpec(layout_info["shard_grid"], layout_info["shard_shape"], input_shard_orientation)
    input_memory_config = ttnn.MemoryConfig(input_memory_layout, ttnn.BufferType.L1, input_shard_spec)

    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    input_ttnn_tensor = ttnn.to_device(input_ttnn_tensor, device, memory_config=input_memory_config)

    output_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    ttnn_output_tensor = ttnn.tilize_with_val_padding(
        input_ttnn_tensor, output_padded_shape, pad_value, memory_config=output_memory_config
    )
    output_torch_tensor = ttnn_output_tensor.cpu().to_torch_with_padded_shape()
    expected_torch_tensor = pytorch_tilize_with_val_padding(input_torch_tensor, output_padded_shape, pad_value)
    assert_equal(expected_torch_tensor, output_torch_tensor)


@pytest.mark.parametrize(
    "tensor_shape, output_padded_shape, output_memory_layout, output_shard_shape, output_shard_core_grid",
    [
        # height sharded: physical (3*128, 64) = (384, 64), 2 cores in column -> (192, 64) per core (tile-aligned)
        (
            [3, 100, 64],
            [3, 128, 64],
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            (192, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        ),
        # width sharded: physical 2D is (3*128, 64) = (384, 64), 2 cores -> (384, 32) per core (tile-aligned)
        (
            [3, 100, 64],
            [3, 128, 64],
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            (384, 32),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
        ),
    ],
)
@pytest.mark.parametrize("pad_value", [10.2])
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR])
def test_tilize_with_val_padding_interleaved_to_legacy_sharded(
    device,
    tensor_shape,
    output_padded_shape,
    output_memory_layout,
    output_shard_shape,
    output_shard_core_grid,
    pad_value,
    output_shard_orientation,
):
    """tilize_with_val_padding: interleaved input -> legacy 2D sharded output."""
    torch.manual_seed(0)
    input_torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    input_ttnn_tensor = ttnn.from_torch(
        input_torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )

    output_shard_spec = ttnn.ShardSpec(output_shard_core_grid, output_shard_shape, output_shard_orientation)
    output_memory_config = ttnn.MemoryConfig(output_memory_layout, ttnn.BufferType.L1, output_shard_spec)
    ttnn_output_tensor = ttnn.tilize_with_val_padding(
        input_ttnn_tensor, output_padded_shape, pad_value, memory_config=output_memory_config
    )
    output_torch_tensor = ttnn_output_tensor.cpu().to_torch_with_padded_shape()
    expected_torch_tensor = pytorch_tilize_with_val_padding(input_torch_tensor, output_padded_shape, pad_value)
    assert_equal(expected_torch_tensor, output_torch_tensor)


@pytest.mark.parametrize(
    "dtype, scalar_val, pad_value",
    [
        (ttnn.bfloat16, 1.5, 0.0),
        (ttnn.bfloat16, 1.5, 42.0),
        (ttnn.bfloat16, 1.5, -32.5),
        (ttnn.float32, 1.5, 0.0),
        (ttnn.float32, 1.5, -0.0),
        (ttnn.float32, 1.5, 42.0),
        (ttnn.float32, 1.5, -32.5),
        (ttnn.int32, 7, 0),
        (ttnn.int32, 7, -32),
        (ttnn.int32, 7, -0),
        (ttnn.uint32, 7, 0),
        (ttnn.uint32, 7, 42),
    ],
)
def test_tilize_with_val_padding_scalar(device, dtype, scalar_val, pad_value):
    """tilize_with_val_padding: scalar (rank-0) input."""
    torch.manual_seed(0)
    torch_dtype = {
        ttnn.bfloat16: torch.bfloat16,
        ttnn.float32: torch.float32,
        ttnn.int32: torch.int32,
        ttnn.uint32: torch.int32,
    }[dtype]

    input_torch_tensor = torch.tensor(scalar_val, dtype=torch_dtype)
    input_ttnn_tensor = ttnn.from_torch(input_torch_tensor, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output_padded_shape = [32, 32]
    ttnn_output_tensor = ttnn.tilize_with_val_padding(input_ttnn_tensor, output_padded_shape, pad_value)
    output_torch_tensor = ttnn_output_tensor.cpu().to_torch_with_padded_shape()

    ref_input = input_torch_tensor.reshape(1, 1)
    expected_torch_tensor = pytorch_tilize_with_val_padding(ref_input, output_padded_shape, pad_value)
    expected_torch_tensor = expected_torch_tensor.to(output_torch_tensor.dtype)
    assert_equal(expected_torch_tensor, output_torch_tensor)


# Only the multicore reader is covered: the single-core reader is a broken legacy path whose
# stale TensorAccessorArgs contract fails to JIT-compile on a cold cache, and it is never used
# in production (tilize_with_val_padding always runs multicore).
@pytest.mark.parametrize("use_multicore", [True])
def test_tilize_with_val_padding_fp32_truncation(device, use_multicore):
    """Regression test: FP32 must not be truncated to TF32 during tilize_with_val_padding (issue #39310)."""
    input_shape = [1, 1, 50, 50]
    output_shape = [1, 1, 64, 64]
    torch_input = torch.full(input_shape, 0.1, dtype=torch.float32)
    tt_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)
    tt_tiled = ttnn.tilize_with_val_padding(tt_input, output_shape, 0.0, use_multicore=use_multicore)
    tt_output = ttnn.untilize(tt_tiled)
    torch_output = ttnn.to_torch(tt_output)
    assert torch.equal(torch_input, torch_output[..., :50, :50])


@pytest.mark.parametrize(
    "hw, kernel, stride, pad",
    [
        ((64, 64), (2, 2), (2, 2), 0),
        ((32, 32), (3, 3), (2, 2), 1),
    ],
)
def test_tilize_with_val_padding_tilize_after_avg_pool2d_sum(device, hw, kernel, stride, pad):
    """
    Tests avg_pool2d followed by to_layout(TILE) on the avg_pool2d output.
    This isolates and validates the to_layout(TILE) step on the avg_pool2d result against a PyTorch avg_pool2d reference.
    """
    h, w = hw
    kh, kw = kernel
    sh, sw = stride

    torch_input = torch.randn(1, 1, h, w, dtype=torch.bfloat16)
    ref = torch.nn.functional.avg_pool2d(
        torch_input, kernel_size=(kh, kw), stride=(sh, sw), padding=pad, count_include_pad=True
    )

    mem_cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)

    x_tt = ttnn.from_torch(
        torch_input.reshape(h, w),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mem_cfg,
    )
    x_flat = ttnn.reshape(x_tt, [1, 1, h * w, 1], memory_config=mem_cfg)
    x_rm = ttnn.to_layout(x_flat, ttnn.ROW_MAJOR_LAYOUT, None, memory_config=None)

    y = ttnn.avg_pool2d(
        x_rm,
        1,
        h,
        w,
        1,
        [kh, kw],
        [sh, sw],
        [pad, pad],
        False,
        True,
        None,
        memory_config=mem_cfg,
        applied_shard_scheme=None,
        compute_kernel_config=None,
        reallocate_halo_output=False,
        config_tensor_in_dram=True,
    )

    y_torch_before_tile = ttnn.to_torch(y)

    y_tiled = ttnn.to_layout(
        y, ttnn.TILE_LAYOUT, None, memory_config=None
    )  # This should call tilize_with_val_padding internally

    y_torch_after_tile = ttnn.to_torch(y_tiled)

    assert_with_pcc(y_torch_before_tile, y_torch_after_tile, pcc=0.999)

    ref_flat = ref.reshape(-1)
    result_flat = y_torch_after_tile.reshape(-1)[: ref_flat.numel()]

    assert_with_pcc(ref_flat, result_flat, pcc=0.999)


# Regression test for issue #51215 bug 4: column/row padding stores must handle a row byte size
# that is not a multiple of 4.  The reader's fill_l1_range<elem_size> helper does element-sized
# head/tail stores around the 4-byte-aligned interior; a naive 4-byte-only fill would clobber
# adjacent input bytes and leave the last 1-3 pad bytes unfilled.  Uses the multicore reader
# (the production path); the single-core reader is a broken legacy path (garbage output, and a
# stale TensorAccessorArgs contract that fails to JIT-compile) and is not exercised here.
@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        # bfloat16: row_bytes = width * 2; odd width → row_bytes % 4 == 2 (unaligned)
        ([1, 1, 32, 31], [1, 1, 32, 32]),
        ([1, 1, 32, 33], [1, 1, 32, 64]),
        ([1, 1, 64, 29], [1, 1, 64, 32]),
        # Partial height: exercises both column-pad and row-pad paths together
        ([1, 1, 30, 31], [1, 1, 32, 32]),
    ],
    ids=["bf16_w31", "bf16_w33", "bf16_w29", "bf16_w31_h30"],
)
def test_tilize_with_val_padding_unaligned_row_width(device, input_shape, output_shape):
    """tilize_with_val_padding with row bytes not a multiple of 4 (issue #51215 bug 4)."""
    pad_value = 7.0
    torch_input = (torch.rand(input_shape) * 200 - 100).to(torch.bfloat16)

    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
    )
    tt_output = ttnn.tilize_with_val_padding(tt_input, output_shape, pad_value, use_multicore=True)
    torch_output = tt_output.cpu().to_torch_with_padded_shape()

    torch_golden = pytorch_tilize_with_val_padding(torch_input, output_shape, pad_value)
    assert_equal(torch_golden, torch_output)


# FP8_E4M3 is a 1-byte-per-element format. A row width of 63 → 63 bytes/row, which is
# not a multiple of 4. This covers the head/tail element-sized stores in
# fill_l1_range<1> that handle the unaligned bytes at the start and end of each
# padding region; an incorrect 4-byte-only fill would corrupt adjacent real data.
# The output must be wider than a single tile (>32): the Blackhole 8-bit unpack-tilize
# path corrupts odd rows when the block is a single column tile (ct_dim == 1), so that
# case is rejected by the op guard (tt-llk narrow 8-bit tilize bug).
# Uses the multicore reader (production path); the single-core reader is broken legacy.
@pytest.mark.skipif(not is_blackhole(), reason="FP8_E4M3 tilize runs only on Blackhole")
def test_tilize_with_val_padding_fp8_unaligned_row_width(device):
    """FP8_E4M3 tilize_with_val_padding where the row byte size (width × 1) is not a
    multiple of 4: verifies that padding is written exactly and real data is preserved."""
    input_shape = [1, 1, 32, 63]
    output_shape = [1, 1, 32, 64]
    # Use a nonzero FP8-exact pad value so the padding assertion fails loudly if the
    # fill is reverted — 0.0 can pass silently when the CB happens to be zeroed.
    pad_value = 2.0

    torch_input = (torch.rand(input_shape) * 2 - 1).to(torch.float32)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.fp8_e4m3,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
    )
    tt_tiled = ttnn.tilize_with_val_padding(tt_input, output_shape, pad_value, use_multicore=True)
    tt_untiled = ttnn.untilize(tt_tiled)
    torch_output = ttnn.to_torch(tt_untiled).float()

    # Real data region: use the exact device-quantised FP8 values as golden (converted to
    # float32 host-side via to_dtype, since single-device FP8→torch is unsupported). This
    # avoids the lossy float32→FP8→float32 round-trip that weakens detection of the
    # misaligned-store bug (which clobbers the last real byte of each row).
    torch_golden = ttnn.to_torch(ttnn.to_dtype(tt_input.cpu(), ttnn.float32)).float()
    assert_equal(torch_golden, torch_output[..., :63])
    # Padding column: FP8 2.0 (0x40) round-trips to exactly 2.0.
    assert torch.all(
        torch_output[..., 63:] == pad_value
    ), f"Expected pad_value={pad_value} in padding column, got unique values: {torch_output[..., 63:].unique()}"


FILL_L1_RANGE_KERNEL = """
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

void kernel_main() {
    constexpr uint32_t val_size = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = 2048, slot_bytes = 32;
    const auto output = TensorAccessor(TensorAccessorArgs<1>(), get_arg_val<uint32_t>(0));
    const uint32_t fill_value = get_arg_val<uint32_t>(1);
    const uint32_t num_cases = get_arg_val<uint32_t>(2);
    Noc noc;
    CircularBuffer scratch(0);
    scratch.reserve_back(1);
    const uint32_t address = scratch.get_write_ptr();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    for (uint32_t i = 0; i < page_bytes / 4; ++i) {
        words[i] = 0xA5A5A5A5;
    }
    for (uint32_t c = 0; c < num_cases; ++c) {
        const uint32_t offset = get_arg_val<uint32_t>(3 + 2 * c);
        const uint32_t n_bytes = get_arg_val<uint32_t>(4 + 2 * c);
        dataflow_kernel_lib::fill_l1_range<val_size>(address + c * slot_bytes + offset, n_bytes, fill_value);
    }
    noc.async_write(CoreLocalMem<uint32_t>(address), output, page_bytes, {}, {.page_id = 0});
    noc.async_write_barrier();
}
"""


# Regression test for issue #70486: fill_l1_range must write exactly [start, start + n_bytes) for
# every alignment. Short ranges with no complete 4-byte aligned word inside them used to write
# outside the range. Each (offset, n_bytes) case runs in its own 32-byte slot of a page filled
# with 0xA5, and every byte of the page is compared. Offsets start at 4 so the bytes just before
# each range are inside the slot.
@pytest.mark.parametrize(
    "val_size, cases, fill_value",
    [
        (1, [(4 + start, n) for start in range(4) for n in range(10)], 0x3C),
        (2, [(4 + start, n) for start in (0, 2) for n in range(0, 12, 2)], 0xBEEF),
        (4, [(4, n) for n in range(0, 16, 4)], 0x12345678),
    ],
    ids=["1B", "2B", "4B"],
)
def test_fill_l1_range_writes_only_the_range(device, val_size, cases, fill_value):
    if is_quasar():
        pytest.skip("This test requires a Quasar-compatible launcher and scratch-memory synchronization")
    page_bytes, slot_bytes = 2048, 32
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    output = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, page_bytes // 2]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [output.buffer_address(), fill_value, len(cases)] + [v for case in cases for v in case]
    kernel = ttnn.KernelDescriptor(
        kernel_source=FILL_L1_RANGE_KERNEL,
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=core,
        compile_time_args=[val_size] + list(ttnn.TensorAccessorArgs(output).get_compile_time_args()),
        runtime_args=rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=page_bytes,
        core_ranges=core,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=page_bytes)],
    )
    actual = ttnn.generic_op([output, output], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[cb]))
    got = ttnn.to_torch(actual).contiguous().view(torch.uint8).flatten()

    expected = torch.full((page_bytes,), 0xA5, dtype=torch.uint8)
    pattern = list(fill_value.to_bytes(val_size, "little"))
    for slot, (offset, n_bytes) in enumerate(cases):
        start = slot * slot_bytes + offset
        for i in range(n_bytes):
            expected[start + i] = pattern[i % val_size]
    mismatches = (got != expected).nonzero().flatten().tolist()
    assert not mismatches, [
        (
            cases[i // slot_bytes] if i // slot_bytes < len(cases) else "unused slot",
            i % slot_bytes,
            hex(got[i].item()),
            hex(expected[i].item()),
        )
        for i in mismatches[:8]
    ]


def _assert_program_cache_reuse_across_new_allocations(
    device, tensor_shape, output_padded_shape, in_mem_cfg, out_mem_cfg, use_multicore
):
    """Run tilize_with_val_padding four times, allocating a fresh input and output every
    iteration so each dispatch sees a DIFFERENT buffer address, and assert that the results stay
    correct while the program cache is only ever populated once.

    A tensor address reaches this op's kernels one of two ways, and both are re-resolved on every
    cache hit rather than baked into the program: the sharded factory backs borrowed-memory
    dataflow buffers with the input and output shards (their L1 addresses are reattached per
    dispatch), and the interleaved factory carries the addresses on typed tensor bindings. A stale
    address on the second dispatch corrupts results silently, which a single-shot test cannot
    catch."""
    torch.manual_seed(0)
    pad_value = 3.5

    device.enable_program_cache()
    device.clear_program_cache()

    keep_alive = []  # retain prior tensors so each iteration allocates at a NEW address
    entries = None
    for i in range(4):
        torch_input = (torch.rand(tensor_shape) * 200 - 100).to(torch.bfloat16)
        tt_input = ttnn.from_torch(
            torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_mem_cfg
        )
        tt_output = ttnn.tilize_with_val_padding(
            tt_input,
            ttnn.Shape(output_padded_shape),
            pad_value,
            memory_config=out_mem_cfg,
            use_multicore=use_multicore,
        )
        keep_alive += [tt_input, tt_output]

        readback = tt_output
        if tt_output.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            readback = ttnn.sharded_to_interleaved(
                tt_output, ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
            )

        torch_golden = pytorch_tilize_with_val_padding(torch_input, output_padded_shape, pad_value)
        assert_equal(torch_golden, readback.cpu().to_torch_with_padded_shape())

        if i == 0:
            entries = device.num_program_cache_entries()
            assert entries >= 1, "the first invocation should have populated the program cache"
        else:
            # Not an exact count: the sharded case also runs from_torch / sharded_to_interleaved,
            # which cache programs of their own. What matters is that iteration 2+ adds none.
            assert (
                device.num_program_cache_entries() == entries
            ), "tilize_with_val_padding must reuse the cached program on a hit"


def test_tilize_with_val_padding_program_cache_addr_change_sharded(device):
    """Sharded factory: the input and output shards back borrowed-memory dataflow buffers."""
    tensor_shape = (50, 256)
    num_cores = 4
    shard_spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))}),
        [tensor_shape[0], tensor_shape[1] // num_cores],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    _assert_program_cache_reuse_across_new_allocations(
        device,
        tensor_shape=tensor_shape,
        output_padded_shape=[64, 256],
        in_mem_cfg=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, shard_spec),
        # The op derives the output shard spec itself (height becomes the padded height), so pass
        # the layout only -- supplying a stale shard shape here would fight that.
        out_mem_cfg=ttnn.MemoryConfig(
            memory_layout=ttnn.TensorMemoryLayout.WIDTH_SHARDED, buffer_type=ttnn.BufferType.L1
        ),
        use_multicore=True,
    )


# Only the multicore reader is covered here, matching the rest of this file: the single-core reader
# is a broken legacy path (garbage output for pad_value == 0) that production never selects, since
# tilize_with_val_padding always runs multicore. Its factory is ported, so the tensor-binding refresh
# it relies on is the same one this test exercises through the multicore path.
def test_tilize_with_val_padding_program_cache_addr_change_interleaved_multicore(device):
    """Multicore-default factory: addresses ride typed tensor bindings."""
    dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    _assert_program_cache_reuse_across_new_allocations(
        device,
        tensor_shape=(1, 1, 100, 128),
        output_padded_shape=[1, 1, 128, 128],
        in_mem_cfg=dram,
        out_mem_cfg=dram,
        use_multicore=True,
    )


def _one_mib_l1_config():
    """[512, 1024] bfloat16 TILE in L1 on core (0, 0): 1 MiB. L1 is allocated in lockstep across
    cores, so a tensor with this config lowers free L1 on every core by 1 MiB."""
    shard = ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
        [512, 1024],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)


@pytest.mark.parametrize(
    "tilize_op",
    [ttnn.tilize_with_val_padding, ttnn.experimental.quasar.tilize_with_val_padding],
    ids=["ttnn", "quasar"],
)
def test_tilize_with_val_padding_program_cache_ignores_unrelated_l1_allocations(device, tilize_op):
    """Unrelated resident L1 tensors must not fork the program cache (#58402 item 9).

    [1, 5120, 32] is one tile wide and 160 tiles tall, so CBs for a row of tiles need about 4 KB and
    CBs for a column about 650 KB. Between the two calls a 1 MiB L1 tensor is allocated, which
    shrinks free L1 on every core to a few hundred KB.
    A row still fits and a column no longer does. The program depends only on the row, so the
    second call must hit the entry the first one created.
    """
    torch.manual_seed(0)
    shape = ttnn.Shape([1, 5120, 32])
    dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    torch_input = torch.rand(list(shape), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram
    )

    device.enable_program_cache()
    device.clear_program_cache()

    tt_output = tilize_op(tt_input, shape, 0.0, memory_config=dram, use_multicore=True)
    assert_equal(torch_input, ttnn.to_torch(tt_output))
    entries = device.num_program_cache_entries()
    assert entries == 1, "the first invocation should have populated the program cache"

    keep_alive = ttnn.allocate_tensor_on_device(  # held across the second call so the L1 stays occupied
        ttnn.Shape([512, 1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, _one_mib_l1_config()
    )

    tt_output = tilize_op(tt_input, shape, 0.0, memory_config=dram, use_multicore=True)
    assert_equal(torch_input, ttnn.to_torch(tt_output))
    assert (
        device.num_program_cache_entries() == entries
    ), "resident L1 allocations must not change tilize_with_val_padding's program-cache key"


@pytest.mark.parametrize("height", [64, 5120])
def test_tilize_with_val_padding_block_factory_after_l1_allocation(device, height):
    """A block-factory program must not be replayed once free L1 no longer fits its buffers.

    A 16384-wide row of tiles does not fit in L1, so the block factory runs, and with two cores
    each core's buffers fill most of free L1. The factory sizes them from the L1 free when the
    program is built, so after a 1 MiB L1 allocation the same call must build a smaller plan
    instead of reusing the first one, whose buffers would clash with the new tensor.
    """
    torch.manual_seed(0)
    shape = ttnn.Shape([1, height, 16384])
    dram = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    two_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    torch_input = torch.rand(list(shape), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=dram
    )

    device.enable_program_cache()
    device.clear_program_cache()

    def tilize():
        return ttnn.tilize_with_val_padding(
            tt_input, shape, 0.0, memory_config=dram, use_multicore=True, sub_core_grids=two_cores
        )

    assert_equal(torch_input, ttnn.to_torch(tilize()))

    torch_l1 = torch.rand(512, 1024, dtype=torch.bfloat16)
    tt_l1 = ttnn.from_torch(
        torch_l1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_one_mib_l1_config()
    )

    assert_equal(torch_input, ttnn.to_torch(tilize()))
    assert_equal(torch_l1, ttnn.to_torch(tt_l1))


# TilizeWithValPaddingMultiCoreBlockInterleavedFactory gives cores one of two block widths, and a
# block's width fixes the size of the buffers carrying it: the reader fills a block with one raw
# linear write, and cb_push_back requires the producer to write contiguously, so a buffer whose
# size is not an exact multiple of its block overruns the next one. Each width therefore gets its
# own buffers (#51305). Widths here are indivisible by any plausible block size, so both widths are
# live at once; 8192 is the single-width case. Each shape runs twice to cover the program-cache
# hit, where every reader/writer pair has to be re-pointed at the new buffers.
@pytest.mark.parametrize(
    "input_shape",
    [
        (1, 1, 30, 7328),
        (1, 1, 100, 7328),
        (1, 1, 60, 8192),
        (1, 1, 90, 7392),
        (1, 1, 150, 6304),
        (2, 1, 60, 7328),
    ],
)
@pytest.mark.parametrize("pad_value", [1.0])
def test_tilize_with_val_padding_block_per_node_cb_size(device, input_shape, pad_value):
    output_shape = (
        input_shape[0],
        input_shape[1],
        math.ceil(input_shape[2] / 32) * 32,
        input_shape[3],
    )
    dram_cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)

    device.enable_program_cache()
    device.clear_program_cache()

    keep_alive = []  # retain prior tensors so each iteration allocates at a NEW address
    entries = None
    for i in range(2):
        torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
        tt_rm = ttnn.from_torch(
            torch_input,
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=dram_cfg,
            device=device,
        )

        tt_tile = ttnn.tilize_with_val_padding(tt_rm, output_shape, pad_value, use_multicore=True)
        keep_alive += [tt_rm, tt_tile]

        assert tt_tile.layout == ttnn.TILE_LAYOUT
        torch_golden = pytorch_tilize_with_val_padding(torch_input, output_shape, pad_value)
        assert_equal(torch_golden, tt_tile.cpu().to_torch_with_padded_shape())

        if i == 0:
            entries = device.num_program_cache_entries()
            assert entries >= 1, "the first invocation should have populated the program cache"
        else:
            assert (
                device.num_program_cache_entries() == entries
            ), "tilize_with_val_padding must reuse the cached program on a cache hit"


# Wide rows select the block-interleaved factory; the output height exceeds the input height rounded up
# to a tile, so whole tile-rows (and, for batched inputs, every later slice) lie past the source rows.
@pytest.mark.parametrize(
    "input_shape, output_shape",
    [
        ([1, 1, 100, 2048], [1, 1, 256, 2048]),
        ([2, 1, 100, 2048], [2, 1, 192, 2048]),
        ([1, 1, 100, 2048], [1, 1, 256, 2112]),
    ],
)
def test_tilize_with_val_padding_block_output_taller_than_input(device, input_shape, output_shape):
    pad_value = 3.0
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_output = ttnn.tilize_with_val_padding(tt_input, output_shape, pad_value, use_multicore=True)

    torch_golden = pytorch_tilize_with_val_padding(torch_input, output_shape, pad_value)
    assert_equal(torch_golden, tt_output.cpu().to_torch_with_padded_shape())


@pytest.mark.parametrize("pad_value", [10.2, 0.0])
def test_tilize_with_val_padding_width_sharded_to_width_sharded(device, pad_value):
    """WIDTH_SHARDED (legacy) input -> WIDTH_SHARDED (legacy) output, with height padding.

    This shape selects TilizeWithValPaddingMultiCoreShardedFactory (see
    can_use_tilize_with_val_padding_sharded_factory: L1 WIDTH_SHARDED in and out, non-ND, no
    sub_core_grids, shapes equal except the padded height dim). That factory's reader
    (reader_unary_pad_height_width_sharded) carries the borrowed input shard (via LocalTensorAccessor),
    the STAGE dataflow buffer, and the PAD Scratchpad; the other
    sharded tests in this file output ND_SHARDED and take the default factory instead
    (test_tilize_with_val_padding_program_cache_addr_change_sharded is the exception -- it also hits
    this factory, but only with the default pad_value). The incremental coverage here is the
    pad-value axis: height padding (H_out > H_in) exercises the PAD buffer's fill/broadcast path, and
    pad_value == 0.0 covers the zero-fill store loop.
    """
    torch.manual_seed(0)
    num_cores = 2
    # H_in is intentionally not tile-aligned: compute_output_specs derives the output shard height from
    # the padded volume (64), while the output tensor's physical height is round_up(H_in, 32). Picking
    # H_in=50 makes round_up(50,32)==64 so the two agree, and leaves 14 rows for the PAD path to fill.
    height_in = 50
    height_out = 64
    width = 128
    input_shape = [1, height_in, width]
    output_padded_shape = [1, height_out, width]

    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    input_shard_spec = ttnn.ShardSpec(shard_grid, (height_in, width // num_cores), ttnn.ShardOrientation.ROW_MAJOR)
    input_memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, input_shard_spec)
    output_shard_spec = ttnn.ShardSpec(shard_grid, (height_out, width // num_cores), ttnn.ShardOrientation.ROW_MAJOR)
    output_memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, output_shard_spec
    )

    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    tt_input = ttnn.to_device(tt_input, device, memory_config=input_memory_config)

    tt_output = ttnn.tilize_with_val_padding(
        tt_input, output_padded_shape, pad_value, memory_config=output_memory_config
    )
    assert tt_output.layout == ttnn.TILE_LAYOUT
    torch_golden = pytorch_tilize_with_val_padding(torch_input, output_padded_shape, pad_value)
    assert_equal(torch_golden, tt_output.cpu().to_torch_with_padded_shape())


L1 = ttnn.BufferType.L1
DRAM = ttnn.BufferType.DRAM


@pytest.mark.parametrize(
    "in_buffer, out_buffer, width, num_cores",
    [
        (DRAM, DRAM, 512, 4),  # zero-copy factory needs L1
        (DRAM, L1, 512, 4),
        (L1, DRAM, 512, 4),
        (DRAM, DRAM, 16384, 8),  # row of tiles doesn't fit in L1
        (DRAM, L1, 16384, 8),  # wide row to L1 sharded output
        (L1, None, 16384, 8),  # wide L1 sharded to DRAM interleaved
    ],
)
def test_tilize_with_val_padding_width_sharded_dram_and_wide(device, in_buffer, out_buffer, width, num_cores):
    torch.manual_seed(0)
    height_in, height_out = 50, 64
    input_shape = [1, height_in, width]
    output_padded_shape = [1, height_out, width]
    if DRAM in (in_buffer, out_buffer):
        num_cores = min(num_cores, device.dram_grid_size().x)
    while width % (num_cores * ttnn.TILE_SIZE) != 0:
        num_cores -= 1
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})

    def width_sharded(buffer_type, height):
        spec = ttnn.ShardSpec(shard_grid, (height, width // num_cores), ttnn.ShardOrientation.ROW_MAJOR)
        return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, buffer_type, spec)

    output_memory_config = (
        width_sharded(out_buffer, height_out)
        if out_buffer is not None
        else ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, DRAM)
    )

    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=width_sharded(in_buffer, height_in),
    )

    tt_output = ttnn.tilize_with_val_padding(tt_input, output_padded_shape, 0.0, memory_config=output_memory_config)
    assert tt_output.layout == ttnn.TILE_LAYOUT
    assert tt_output.memory_config() == output_memory_config
    torch_golden = pytorch_tilize_with_val_padding(torch_input, output_padded_shape, 0.0)
    assert_equal(torch_golden, tt_output.cpu().to_torch_with_padded_shape())


def test_tilize_with_val_padding_wide_row_dram_width_sharded(device):
    """DRAM width-sharded input whose row of tiles doesn't fit in L1."""
    torch.manual_seed(0)
    num_cores = device.dram_grid_size().x  # 12 DRAM banks on WH, 8 on BH
    shard_shape = (2048, 3584)
    tensor_shape = (shard_shape[0], shard_shape[1] * num_cores)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores - 1, 0))})
    sharded_dram_cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )

    torch_tensor = torch.randn(tensor_shape, dtype=torch.bfloat16)
    tt_rm = ttnn.from_torch(
        torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=sharded_dram_cfg, device=device
    )

    tt_tile = ttnn.tilize_with_val_padding(
        tt_rm, list(tensor_shape), 0.0, memory_config=sharded_dram_cfg, use_multicore=True
    )

    assert tt_tile.layout == ttnn.TILE_LAYOUT
    assert torch.equal(torch_tensor, ttnn.to_torch(tt_tile))


# A pad value of the kind the docstring's pad_value line asks for: a float for BFLOAT16 and FLOAT32, and for the
# integer dtypes an int at the end of the documented range.
_DOCSTRING_PAD_VALUES = {
    ttnn.bfloat16: -2.5,
    ttnn.float32: -2.5,
    ttnn.int32: -(2**24),
    ttnn.uint32: 2**32 - 1,
    ttnn.uint16: 2**16 - 1,
}


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.tilize_with_val_padding))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.tilize_with_val_padding))
@pytest.mark.parametrize(
    "input_shape, output_tensor_shape",
    [
        ((2, 3, 50, 70), (2, 3, 128, 96)),  # pads the height past the next multiple of 32
        ((2, 50, 64), (2, 64, 128)),  # pads the width past the next multiple of 32
        ((1, 1, 40, 2000), (1, 1, 64, 2048)),  # a last dim of more than 1024
        ((2, 2, 2, 50, 50), (2, 2, 2, 64, 64)),  # rank 5
    ],
    ids=["height", "width", "wide", "rank5"],
)
def test_tilize_with_val_padding_docstring_supported_inputs(
    input_shape, output_tensor_shape, dtype, layout, buffer_type, device, expect_error
):
    """Runs every dtype, layout and interleaved buffer type the ttnn.tilize_with_val_padding docstring lists.

    The output shapes follow the docstring's output_tensor_shape rules. The data must come back unchanged and the
    padding must hold pad_value. BFLOAT16 inputs leave out NaN, as the docstring requires, and -0.0 as well.
    On Quasar, an input that the docstring's Quasar rule leaves out must raise.
    """
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    pad_value = _DOCSTRING_PAD_VALUES[dtype]
    input_tensor = ttnn.from_torch(
        full_range_input(input_shape, dtype, nan=dtype != ttnn.bfloat16, negative_zero=dtype != ttnn.bfloat16),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
    )
    if is_quasar() and dtype not in docstring_quasar_dtypes(ttnn.tilize_with_val_padding, "input"):
        with expect_error(RuntimeError, "not supported on architecture quasar"):
            ttnn.tilize_with_val_padding(input_tensor, list(output_tensor_shape), pad_value)
        return
    output = ttnn.tilize_with_val_padding(input_tensor, list(output_tensor_shape), pad_value)

    assert output.layout == ttnn.TILE_LAYOUT
    assert output.dtype == dtype
    assert output.memory_config() == memory_config
    assert list(output.shape) == list(input_shape)
    assert list(output.padded_shape) == list(output_tensor_shape)
    expected = torch.full(output_tensor_shape, pad_value, dtype=torch.float64)
    expected[tuple(slice(0, size) for size in input_shape)] = ttnn.to_torch(input_tensor).to(torch.float64)
    actual = ttnn.from_device(output).to_torch_with_padded_shape()
    assert_exact(expected, actual)


_TILIZE_VAL_MODULES = {"ttnn": ttnn, "quasar": ttnn.experimental.quasar}


def _tilize_val_entry(module, entry, tensor):
    shape = list(tensor.shape)
    padded = shape[:-2] + [max(32, -(-shape[-2] // 32) * 32), max(32, -(-shape[-1] // 32) * 32)]
    if entry == "val_padding":
        return module.tilize_with_val_padding(tensor, ttnn.Shape(padded), 0.0)
    return module.tilize_with_zero_padding(tensor)


@pytest.mark.parametrize("module_name", list(_TILIZE_VAL_MODULES))
@pytest.mark.parametrize("entry", ["val_padding", "zero_padding"])
@pytest.mark.parametrize("input_kind", ["host", "deallocated"])
@pytest.mark.parametrize("shape", [(1, 1, 0, 32), (1, 1, 30, 32)], ids=["empty", "non_empty"])
def test_tilize_with_val_padding_rejects_input_not_on_device(
    module_name, entry, input_kind, shape, device, expect_error
):
    """A host or deallocated ROW_MAJOR input raises the device op's error instead of crashing.

    The empty-tensor branch used to build its output from input_tensor.device(), which is null for these inputs.
    """
    torch_input = torch.zeros(shape, dtype=torch.bfloat16)
    if input_kind == "host":
        tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        message = "Operands need to be on device"
    else:
        tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        ttnn.deallocate(tensor)
        message = "Operands need to be allocated in buffers on device"
    with expect_error(RuntimeError, message):
        _tilize_val_entry(_TILIZE_VAL_MODULES[module_name], entry, tensor)


@pytest.mark.parametrize("module_name", list(_TILIZE_VAL_MODULES))
@pytest.mark.parametrize("entry", ["val_padding", "zero_padding"])
def test_tilize_with_val_padding_returns_host_tile_input(module_name, entry):
    """A TILE input is already tiled and comes back as is, so a host TILE input needs no device."""
    torch_input = torch.randn((1, 1, 32, 32), dtype=torch.bfloat16)
    tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    output = _tilize_val_entry(_TILIZE_VAL_MODULES[module_name], entry, tensor)
    assert output.storage_type() == ttnn.StorageType.HOST
    assert output.layout == ttnn.TILE_LAYOUT
    assert torch.equal(ttnn.to_torch(output), torch_input)


def _empty_tilize_padded(shape, requested=None):
    """Padded shape of an empty tilized tensor; a zero H or W stays zero, other H/W take the request or round up."""
    padded = list(shape)
    for dim in (-2, -1):
        if shape[dim] != 0:
            padded[dim] = requested[dim] if requested else (shape[dim] + 31) // 32 * 32
    return padded


@pytest.mark.parametrize("pad_shape_type", [list, ttnn.Shape], ids=["list", "ttnn_shape"])
@pytest.mark.parametrize(
    "shape, requested",
    [
        ((2, 0, 3), (2, 32, 32)),
        ((0, 5), (32, 32)),
        ((0, 32, 32), (0, 32, 32)),
        ((1, 2, 0, 33), (1, 2, 32, 64)),
        ((2, 3, 0), (2, 32, 32)),
        ((2, 3, 0), (2, 64, 64)),
    ],
)
def test_tilize_empty_keeps_logical_shape(device, shape, requested, pad_shape_type):
    """Tilizing an empty ROW_MAJOR tensor preserves its logical shape on every entry point."""
    tensor = ttnn.from_torch(torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    expected_padded = _empty_tilize_padded(shape)

    tiled = ttnn.to_layout(tensor, ttnn.TILE_LAYOUT)
    assert tuple(tiled.shape) == shape
    assert list(tiled.padded_shape) == expected_padded
    assert tuple(ttnn.to_layout(tiled, ttnn.ROW_MAJOR_LAYOUT).shape) == shape

    zero_padded = ttnn.tilize_with_zero_padding(tensor)
    assert tuple(zero_padded.shape) == shape
    assert list(zero_padded.padded_shape) == expected_padded

    val_padded = ttnn.tilize_with_val_padding(tensor, pad_shape_type(list(requested)), 0.0)
    assert tuple(val_padded.shape) == shape
    assert list(val_padded.padded_shape) == _empty_tilize_padded(shape, requested)


@pytest.mark.skipif(not is_blackhole(), reason="FP8_E4M3 tilize runs only on Blackhole")
def test_tilize_empty_fp8_defaults_to_float32(device):
    """An empty FP8_E4M3 input tilizes to FLOAT32 on every entry point, as the non-empty path does."""
    shape = (2, 0, 3)
    tensor = ttnn.from_torch(torch.zeros(shape), dtype=ttnn.fp8_e4m3, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    for tiled in (
        ttnn.to_layout(tensor, ttnn.TILE_LAYOUT),
        ttnn.tilize_with_zero_padding(tensor),
        ttnn.tilize_with_val_padding(tensor, [2, 32, 32], 0.0),
        ttnn.tilize_with_val_padding(tensor, ttnn.Shape([2, 32, 32]), 0.0),
    ):
        assert tiled.dtype == ttnn.float32
        assert tuple(tiled.shape) == shape


@pytest.mark.parametrize("pad_shape_type", [list, ttnn.Shape], ids=["list", "ttnn_shape"])
def test_tilize_empty_rejects_padded_shape_smaller_than_logical(device, pad_shape_type, expect_error):
    """An empty tensor's requested padded shape must cover its logical shape, as for non-empty inputs."""
    tensor = ttnn.from_torch(torch.zeros((2, 0, 3)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, "must be greater than or equal to input shape"):
        ttnn.tilize_with_val_padding(tensor, pad_shape_type([2, 32, 2]), 0.0)


@pytest.mark.parametrize(
    "input_dtype, output_dtype", docstring_dtype_conversion_params(ttnn.tilize_with_val_padding, "input", "output")
)
def test_tilize_with_val_padding_docstring_dtype_conversions(input_dtype, output_dtype, device, expect_error):
    """Runs each output dtype the ttnn.tilize_with_val_padding docstring lists for an input of another dtype, with values that both
    dtypes hold exactly and no NaN or -0.0. On Quasar, an output that the docstring's Quasar rule leaves out must
    raise."""
    check_readable(input_dtype, output_dtype)
    shape = (2, 3, 50, 70)
    input_tensor = ttnn.from_torch(
        convertible_input(shape, input_dtype, output_dtype),
        dtype=input_dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    if is_quasar() and output_dtype not in docstring_quasar_dtypes(ttnn.tilize_with_val_padding, "output"):
        with expect_error(RuntimeError, "not supported on architecture quasar"):
            ttnn.tilize_with_val_padding(input_tensor, (2, 3, 64, 96), 0.0, dtype=output_dtype)
        return
    output = ttnn.tilize_with_val_padding(input_tensor, (2, 3, 64, 96), 0.0, dtype=output_dtype)

    assert output.dtype == output_dtype
    assert output.layout == ttnn.TILE_LAYOUT
    assert_exact(ttnn.to_torch(input_tensor), ttnn.to_torch(output))


# One case per tilize_with_val_padding program factory: (input shape, output padded shape, use_multicore, WIDTH_SHARDED
# input). The block case pads to one row of 768 tiles, whose BFLOAT16 and FLOAT32 tiles (4.5 MiB) don't fit in L1 on
# any arch, so the op splits the row into blocks. The sharded case has (50, 64) shards in L1 on cores (0, 0) and (1, 0)
# and pads only the second-to-last dimension.
_BFLOAT16_TO_FLOAT32_FACTORY_CASES = {
    "default": ((2, 3, 50, 70), (2, 3, 64, 96), True, False),
    "single_core": ((2, 3, 50, 70), (2, 3, 64, 96), False, False),
    "block": ((1, 1, 30, 24576), (1, 1, 32, 24576), True, False),
    "sharded": ((1, 1, 50, 128), (1, 1, 64, 128), True, True),
}


@pytest.mark.parametrize("case", list(_BFLOAT16_TO_FLOAT32_FACTORY_CASES))
def test_tilize_with_val_padding_bfloat16_to_float32_each_factory(case, device):
    """A BFLOAT16 input tilized to FLOAT32 through each program factory, with pad_value in the padding. On Quasar the
    packer can't write a 16-bit Dest into a Float32 tile, so a FLOAT32 output needs a 32-bit Dest (#68925)."""
    input_shape, padded_shape, use_multicore, sharded = _BFLOAT16_TO_FLOAT32_FACTORY_CASES[case]
    memory_config = ttnn.DRAM_MEMORY_CONFIG
    if sharded:
        memory_config = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))}),
                (50, 64),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
    input_tensor = ttnn.from_torch(
        convertible_input(input_shape, ttnn.bfloat16, ttnn.float32),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=memory_config,
    )
    pad_value = 0.5
    output = ttnn.tilize_with_val_padding(
        input_tensor, padded_shape, pad_value, dtype=ttnn.float32, use_multicore=use_multicore
    )

    assert output.dtype == ttnn.float32
    assert output.layout == ttnn.TILE_LAYOUT
    expected = torch.full(padded_shape, pad_value, dtype=torch.float32)
    expected[tuple(slice(0, size) for size in input_shape)] = ttnn.to_torch(input_tensor).float()
    assert_exact(expected, ttnn.from_device(output).to_torch_with_padded_shape())


@pytest.mark.parametrize(
    "shapes",
    [
        # FLUX.2's VAE decoder takes [1, h/4, w/2, C] over the latent sizes,
        # whole tiles first, as the warm size is.
        [(1, 32, 64, 32), (1, 12, 169, 32), (1, 24, 115, 32), (1, 90, 45, 32)],
        [(1, 32, 64, 512), (1, 12, 169, 512), (1, 24, 115, 512)],
        # These cases have fewer tile rows than cores.
        [(1, 1, 50, 64), (1, 1, 100, 64), (1, 2, 40, 64)],
    ],
)
def test_tilize_with_val_padding_runtime_shapes_one_program(device, shapes):
    # With runtime_shapes the multi-core interleaved program runs on the whole
    # grid and takes every count at run time, so one program serves every shape
    # with the same last dims, whole tiles or not.
    entries = None
    for shape in shapes:
        torch_input = torch.randn(shape, dtype=torch.bfloat16)
        x = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        padded = list(shape[:-2]) + [-(-shape[-2] // 32) * 32, -(-shape[-1] // 32) * 32]
        y = ttnn.tilize_with_val_padding(x, padded, 0.0, runtime_shapes=True)
        assert list(y.padded_shape) == padded, shape
        assert torch.equal(ttnn.to_torch(y), torch_input), shape
        if entries is None:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries, shape


def test_tilize_with_val_padding_without_runtime_shapes_keeps_one_program_per_shape(device):
    entries = []
    for shape in [(1, 24, 115, 32), (1, 42, 135, 32)]:
        x = ttnn.from_torch(torch.randn(shape, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        padded = list(shape[:-2]) + [-(-shape[-2] // 32) * 32, 32]
        ttnn.tilize_with_val_padding(x, padded, 0.0)
        entries.append(device.num_program_cache_entries())
    assert entries[1] == entries[0] + 1


def test_tilize_with_val_padding_runtime_shapes_pads_outer_dims(device):
    # Padding an outer dim is outside the shape-free program, which keeps
    # padding to the last two dims; with runtime_shapes such a call still runs,
    # on a program of its own per shape.
    new_entries = []
    for shape, padded in [((64, 3, 20, 30), [64, 4, 32, 32]), ((64, 5, 20, 30), [64, 6, 32, 32])]:
        torch_input = torch.randn(shape, dtype=torch.bfloat16)
        x = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        before = device.num_program_cache_entries()
        y = ttnn.tilize_with_val_padding(x, padded, 0.0, runtime_shapes=True)
        new_entries.append(device.num_program_cache_entries() - before)
        assert list(y.padded_shape) == padded
        full = ttnn.to_torch(ttnn.untilize_with_unpadding(y, [d - 1 for d in padded]))
        expected = torch.zeros(padded, dtype=torch.bfloat16)
        expected[: shape[0], : shape[1], : shape[2], : shape[3]] = torch_input
        assert torch.equal(full, expected), shape
    assert all(n > 0 for n in new_entries), new_entries


def test_tilize_with_val_padding_runtime_shapes_sub_core_grids(device):
    sub_core_grids = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(3, 2))])
    entries = None
    for shape in [(1, 12, 169, 32), (1, 24, 115, 32), (1, 1, 50, 32)]:
        torch_input = torch.randn(shape, dtype=torch.bfloat16)
        x = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        padded = list(shape[:-2]) + [-(-shape[-2] // 32) * 32, 32]
        y = ttnn.tilize_with_val_padding(x, padded, 0.0, sub_core_grids=sub_core_grids, runtime_shapes=True)
        assert list(y.padded_shape) == padded, shape
        assert torch.equal(ttnn.to_torch(y), torch_input), shape
        if entries is None:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries, shape


def test_tilize_with_val_padding_runtime_shapes_pad_value_is_a_runtime_arg(device):
    # Pad values share the program; each call fills its own.
    shape, padded = (1, 1, 50, 60), [1, 1, 64, 64]
    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    entries = None
    for pad_value in [0.0, 7.0, -3.0]:
        y = ttnn.tilize_with_val_padding(x, padded, pad_value, runtime_shapes=True)
        full = ttnn.to_torch(ttnn.untilize_with_unpadding(y, [d - 1 for d in padded]))
        expected = torch.full(padded, pad_value, dtype=torch.bfloat16)
        expected[..., : shape[-2], : shape[-1]] = torch_input
        assert torch.equal(full, expected), pad_value
        if entries is None:
            entries = device.num_program_cache_entries()
        assert device.num_program_cache_entries() == entries, pad_value
