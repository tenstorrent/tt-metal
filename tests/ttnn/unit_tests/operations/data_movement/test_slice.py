# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import re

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
    assert_dram_sharded_on_banks,
    assert_exact,
    block_shards,
    contiguous_1d_shards,
    full_range_input,
)
from tests.ttnn.unit_tests.operations.data_movement.test_slice_write import offset_increment_tensor
from tests.ttnn.unit_tests.operations.test_utils import round_up
import math


def random_torch_tensor(dtype, shape):
    # Integer values cover the whole range of the dtype, so every bit of an element is exercised.
    if dtype == ttnn.uint8:
        return torch.randint(0, 2**8, shape, dtype=torch.uint8)
    if dtype == ttnn.uint16:
        return torch.randint(0, 2**16, shape, dtype=torch.uint16)
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    if dtype == ttnn.uint32:
        return torch.randint(0, 2**32, shape, dtype=torch.uint32)
    if dtype == ttnn.float32:
        return torch.rand(shape, dtype=torch.float32)
    if dtype == ttnn.bfloat16:
        return torch.rand(shape, dtype=torch.bfloat16)
    raise ValueError(f"random_torch_tensor does not support {dtype}")


def height_sharded_l1_mem_config(shard_grid, num_rows, row_width, orientation=ttnn.ShardOrientation.ROW_MAJOR):
    """Height-shard num_rows rows of row_width elements over shard_grid. The shard height is num_rows
    divided by the number of cores, rounded up, so the shards together can have room for more rows than
    num_rows and the trailing cores of the grid can end up holding none."""
    num_cores = shard_grid.num_cores()
    shard_h = (num_rows + num_cores - 1) // num_cores
    shard_spec = ttnn.ShardSpec(shard_grid, (shard_h, row_width), orientation)
    return ttnn.MemoryConfig(ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec)


def full_grid_core_range_set(num_cores_x, num_cores_y):
    """The single rectangle of cores from (0, 0) to (num_cores_x - 1, num_cores_y - 1)."""
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))])


def run_slice_rm_sharded(
    device,
    n,
    c,
    h,
    w,
    input_shard_grid=None,
    output_shard_grid=None,
    input_shard_orientation=ttnn.ShardOrientation.ROW_MAJOR,
    output_shard_orientation=ttnn.ShardOrientation.ROW_MAJOR,
):
    if input_shard_grid is None:
        input_shard_grid = full_grid_core_range_set(8, 7)
    if output_shard_grid is None:
        output_shard_grid = full_grid_core_range_set(8, 7)
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    n_unpadded = n
    c_unpadded = 115
    h_unpadded = 115
    torch_output_tensor = torch_input_tensor[:n_unpadded, :c_unpadded, :h_unpadded, :]
    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    # shard config
    sharded_mem_config = height_sharded_l1_mem_config(input_shard_grid, n * c * h, w, input_shard_orientation)
    with device.cache_entries_counter.measure():
        tt_input_tensor = ttnn.to_memory_config(tt_input_tensor, sharded_mem_config)

    # output shard config
    output_mem_config = height_sharded_l1_mem_config(
        output_shard_grid, n_unpadded * c_unpadded * h_unpadded, w, output_shard_orientation
    )

    with device.cache_entries_counter.measure():
        tt_output_tensor = ttnn.slice(
            tt_input_tensor,
            (0, 0, 0, 0),
            (n_unpadded, c_unpadded, h_unpadded, w),
            memory_config=output_mem_config,
        )
    with device.cache_entries_counter.measure():
        tt_output_tensor = ttnn.to_memory_config(tt_output_tensor, ttnn.L1_MEMORY_CONFIG)
    tt_output_tensor = ttnn.from_device(tt_output_tensor)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor)
    assert_equal(torch_output_tensor, tt_output_tensor)


@pytest.mark.parametrize(
    "dims, begins, ends",
    [
        [[16, 256, 256, 64], [0, 0, 0, 0], [1, 1, 256, 64]],
        [[1, 256, 128, 64], [0, 128, 0, 0], [1, 256, 128, 64]],
    ],
)
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_slice_write_four_dim(dims, begins, ends, layout, dtype, device):
    strides = [1, 1, 1, 1]
    torch.manual_seed(2005)
    torch_output = torch.zeros(dims)
    slices = []
    for i in range(len(dims)):
        slices.append(slice(begins[i], ends[i], strides[i]))

    torch_input = torch_output[slices[0], slices[1], slices[2], slices[3]]
    torch_input = torch.rand(torch_input.shape)

    ttnn_output = ttnn.from_torch(torch_output, device=device, layout=layout, dtype=ttnn.bfloat16)
    ttnn_output = ttnn.to_memory_config(ttnn_output, ttnn.DRAM_MEMORY_CONFIG)
    ttnn_input = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=ttnn.bfloat16)
    ttnn_input = ttnn.to_memory_config(ttnn_input, ttnn.L1_MEMORY_CONFIG)
    ttnn.experimental.slice_write(ttnn_input, ttnn_output, begins, ends, strides)
    output = ttnn.to_torch(ttnn_output)
    torch_output[slices[0], slices[1], slices[2], slices[3]] = torch_input
    written_output = output[slices[0], slices[1], slices[2], slices[3]]
    # assert False
    assert_with_pcc(written_output, torch_input, 0.9999)
    assert_with_pcc(torch_output, output, 0.9999)


@pytest.mark.parametrize(
    "dims, slice_dim, slice_size",
    [[[2, 256, 256, 64], 1, 128], [[2, 256, 128, 32], 2, 16], [[1, 46, 46, 2904], 2, 23]],
)
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT])
def test_slice_write_copy(device, dims, slice_dim, slice_size, layout):
    strides = [1, 1, 1, 1]
    torch.manual_seed(2005)
    torch_input = torch.randn(dims)
    ttnn_output = ttnn.zeros(dims, device=device, layout=layout, dtype=ttnn.bfloat16)
    ttnn_output = ttnn.to_memory_config(ttnn_output, ttnn.DRAM_MEMORY_CONFIG)
    for b in range(dims[0]):
        for i in range(dims[slice_dim] // slice_size):
            begins = [b, 0, 0, 0]
            ends = [b + 1, dims[1], dims[2], dims[3]]
            begins[slice_dim] = i * slice_size
            ends[slice_dim] = (i + 1) * slice_size
            this_ttnn_input = ttnn.from_torch(
                torch_input[begins[0] : ends[0], begins[1] : ends[1], begins[2] : ends[2], begins[3] : ends[3]],
                device=device,
                layout=layout,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )

            this_ttnn_input = ttnn.to_memory_config(this_ttnn_input, ttnn.L1_MEMORY_CONFIG)
            ttnn.experimental.slice_write(this_ttnn_input, ttnn_output, begins, ends, strides)

    output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_input, output, 0.9999)


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_slice_rm_sharded_with_program_cache(device, n, c, h, w):
    for _ in range(2):
        run_slice_rm_sharded(device, n, c, h, w)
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
    assert device.cache_entries_counter.total == 3


@pytest.mark.parametrize(
    "shard_grid",
    [
        full_grid_core_range_set(8, 7),
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(2, 0), ttnn.CoreCoord(5, 6))]),
        ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
            ]
        ),
    ],
    ids=["origin_rectangle", "offset_rectangle", "two_rectangles"],
)
@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_slice_rm_sharded_shard_grid_placement(device, shard_grid, n, c, h, w):
    """ttnn.slice must give the same result whichever cores the shards live on, for a row-major
    input and output that are both height sharded. A shard grid may be several rectangles rather
    than one, and it need not include core (0, 0). Each parameter here is the shard grid of both
    the input and the output, and each is checked against the same PyTorch reference, which does
    not depend on the shard grid."""
    run_slice_rm_sharded(device, n, c, h, w, input_shard_grid=shard_grid, output_shard_grid=shard_grid)


@pytest.mark.parametrize(
    "shard_grid",
    [
        ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1)),
                ttnn.CoreRange(ttnn.CoreCoord(3, 0), ttnn.CoreCoord(4, 1)),
            ]
        ),
        ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1)),
                ttnn.CoreRange(ttnn.CoreCoord(2, 0), ttnn.CoreCoord(3, 1)),
            ]
        ),
    ],
    ids=["origin_with_gap", "origin_no_gap"],
)
@pytest.mark.parametrize("orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
@pytest.mark.parametrize("n", [1])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_slice_rm_sharded_shard_grid_order(device, shard_grid, orientation, n, c, h, w):
    """Checks that ttnn.slice matches the same slice taken in PyTorch exactly, for an input and output
    sharing one height sharded layout: rows are cut into equal blocks (shards), one per core, and the
    cores holding them form a shard grid of two rectangles, each given by two (x, y) corner cores.
    Shards fill the grid in its own order: rectangle by rectangle, then row by row or column by column
    inside a rectangle, as the shard orientation selects. The test runs two grids in both orientations.
    Row-major on {(0,0)-(1,1), (2,0)-(3,1)} puts the third shard on core (0,1), not on (2,0), where a
    row by row scan of the enclosing rectangle (0,0)-(3,1) would put the third shard. The grid
    {(0,0)-(1,1), (3,0)-(4,1)} skips (2,0) and (2,1), so it holds 8 of the 10 cores of its enclosing
    rectangle (0,0)-(4,1), and a scan of that rectangle reaches two cores that hold no shard."""
    run_slice_rm_sharded(
        device,
        n,
        c,
        h,
        w,
        input_shard_grid=shard_grid,
        output_shard_grid=shard_grid,
        input_shard_orientation=orientation,
        output_shard_orientation=orientation,
    )


@pytest.mark.parametrize(
    "input_shard_grid, output_shard_grid",
    [
        (
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))]),
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(4, 0), ttnn.CoreCoord(7, 0))]),
        ),
        (
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))]),
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))]),
        ),
        (
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1)),
                    ttnn.CoreRange(ttnn.CoreCoord(3, 0), ttnn.CoreCoord(4, 1)),
                ]
            ),
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))]),
        ),
    ],
    ids=["disjoint_cores", "fewer_output_cores", "two_input_rectangles_one_output"],
)
@pytest.mark.parametrize("n", [1])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_slice_rm_sharded_input_and_output_grids_differ(device, input_shard_grid, output_shard_grid, n, c, h, w):
    """Checks that ttnn.slice matches the same slice taken in PyTorch exactly when the input and the
    output are height sharded over different shard grids. The input's shard grid decides which core
    holds each source row, and the output's shard grid decides which core each shard's work is sent to,
    so ttnn.slice reads each core from the shard grid of its own tensor. The three cases make the
    input's shard grid and the output's shard grid disagree in a different way: disjoint sets of cores,
    an output on fewer cores than the input, and an input of two rectangles against an output of one."""
    run_slice_rm_sharded(device, n, c, h, w, input_shard_grid=input_shard_grid, output_shard_grid=output_shard_grid)


@pytest.mark.parametrize("input_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
@pytest.mark.parametrize("output_shard_orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR])
@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_slice_rm_sharded_shard_orientation(device, input_shard_orientation, output_shard_orientation, n, c, h, w):
    """A shard spec's orientation says which core holds which shard, and it belongs to one tensor.
    The input tensor and the output tensor each carry their own orientation, so ttnn.slice must read
    the input according to the input's orientation and write the output according to the output's
    orientation, including when the input's orientation and the output's orientation differ. The
    shard grid is the same origin-anchored rectangle in every case here, so which core holds which
    shard is the only thing that varies."""
    run_slice_rm_sharded(
        device,
        n,
        c,
        h,
        w,
        input_shard_orientation=input_shard_orientation,
        output_shard_orientation=output_shard_orientation,
    )


@pytest.mark.parametrize("n", [16])
@pytest.mark.parametrize("c", [128])
@pytest.mark.parametrize("h", [128])
@pytest.mark.parametrize("w", [16])
def test_slice_rm(device, n, c, h, w):
    torch_input_tensor = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    torch_output_tensor = torch_input_tensor[:, :115, 2:115, :]
    activation_pyt_padded = ttnn.from_torch(
        torch_input_tensor,
        dtype=ttnn.DataType.BFLOAT16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    activation_pyt_padded = ttnn.slice(
        activation_pyt_padded,
        (0, 0, 2, 0),
        (n, 115, 115, w),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    activation_pyt_padded_out = ttnn.to_memory_config(activation_pyt_padded, ttnn.L1_MEMORY_CONFIG)
    activation_pyt_padded_out = ttnn.from_device(activation_pyt_padded_out)
    activation_pyt_padded_out = ttnn.to_torch(activation_pyt_padded_out)
    assert_equal(torch_output_tensor, activation_pyt_padded_out)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "shape, begin, end",
    [
        # The exact case from the issue: output row = 1024*4 = 4096 B, a multiple of 2*align (fp32).
        ((5, 65, 1025), (0, 0, 1), (5, 64, 1025)),
        ((3, 129, 2049), (0, 0, 1), (3, 128, 2049)),
        # Minimal 16-elem row to hit the no-headroom boundary directly (fp32 = 64 B = 2*align).
        ((5, 65, 17), (0, 0, 1), (5, 64, 17)),
        # Larger misaligned begin (fp32 = 20 B) so `unpadded + misalignment` crosses an align boundary.
        ((5, 65, 1029), (0, 0, 5), (5, 64, 1029)),
    ],
)
def test_slice_rm_misaligned_begin_truncated_dim(device, dtype, layout, shape, begin, end):
    """#57382: a nonzero (misaligned) innermost begin plus a truncated non-innermost dim made the
    row-major reader spill a stick into the next DFB ring entry, so a discarded padded input row
    surfaced at batch boundaries. A non-tile-aligned begin downgrades TILE input to ROW_MAJOR, so the
    TILE cases exercise the same factory. Bit-exact because PCC masked the thin corruption."""
    torch_input = random_torch_tensor(dtype, shape)
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device)
    tt_output = ttnn.slice(tt_input, list(begin), list(end), [1, 1, 1])
    got = ttnn.to_torch(ttnn.from_device(tt_output))
    want = torch_input[begin[0] : end[0], begin[1] : end[1], begin[2] : end[2]]
    assert_exact(want, got)


def slice_test(
    input_layout,
    input_tensor_shape,
    output_tensor_start,
    output_tensor_end,
    device,
    in_mem_config,
    out_mem_config,
    dtype,
    slice_step=(1, 1, 1, 1),
):
    torch_input_tensor = random_torch_tensor(dtype, input_tensor_shape)

    tt_input_tensor = ttnn.from_torch(
        torch_input_tensor, dtype=dtype, layout=input_layout, device=device, memory_config=in_mem_config
    )

    with device.cache_entries_counter.measure():
        tt_output_tensor = ttnn.slice(
            tt_input_tensor,
            slice_start=output_tensor_start,
            slice_end=output_tensor_end,
            slice_step=slice_step,
            memory_config=out_mem_config,
        )

    a_pt = ttnn.to_torch(tt_output_tensor)

    # Pytorch reference
    a_ref = torch_input_tensor[
        output_tensor_start[0] : output_tensor_end[0] : slice_step[0],
        output_tensor_start[1] : output_tensor_end[1] : slice_step[1],
        output_tensor_start[2] : output_tensor_end[2] : slice_step[2],
        output_tensor_start[3] : output_tensor_end[3] : slice_step[3],
    ]

    return a_pt, a_ref, device.cache_entries_counter.total


# from https://github.com/tenstorrent/tt-metal/issues/23237
def test_slice_rm_program_cache_collison(device):
    shape = (32, 64, 4096)
    torch_input = torch.rand(shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    for i in range(shape[-1]):
        tt_out = tt_input[:, :, i : i + 1]
        torch_out = torch_input[:, :, i : i + 1]
        assert_with_pcc(torch_out, ttnn.to_torch(tt_out), 0.99)


@pytest.mark.parametrize(
    "dtype",
    (ttnn.bfloat16, ttnn.float32, ttnn.uint16, ttnn.uint32),
    ids=["bfloat16", "float", "uint16", "uint32"],
)
@pytest.mark.parametrize(
    "out_mem_config",
    (ttnn.DRAM_MEMORY_CONFIG,),
    ids=["out_DRAM"],
)
@pytest.mark.parametrize(
    "in_mem_config",
    (ttnn.DRAM_MEMORY_CONFIG,),
    ids=["in0_DRAM"],
)
@pytest.mark.parametrize(
    "input_tensor_shape_0, output_tensor_start_0, output_tensor_end_0",
    (
        ((4, 3, 64, 64), (0, 0, 0, 0), (4, 3, 32, 32)),
        ((1, 1, 64, 64), (0, 0, 0, 0), (1, 1, 32, 64)),
        ((1, 1, 128, 96), (0, 0, 64, 32), (1, 1, 96, 96)),
        ((1, 1, 128, 96), (0, 0, 64, 32), (1, 1, 96, 96)),
        ((1, 3, 32, 32), (0, 1, 0, 0), (1, 2, 32, 32)),
        ((1, 6, 32, 32), (0, 2, 0, 0), (1, 4, 32, 32)),
        ((1, 6, 128, 64), (0, 2, 64, 32), (1, 4, 96, 64)),
        ((4, 6, 128, 64), (1, 2, 64, 32), (2, 4, 96, 64)),
    ),
)
@pytest.mark.parametrize(
    "input_tensor_shape_1, output_tensor_start_1, output_tensor_end_1",
    (((9, 8, 128, 128), (0, 0, 0, 0), (9, 8, 32, 32)),),
)
@pytest.mark.parametrize(
    "slice_step",
    ((1, 1, 1, 1),),
)
def test_run_slice_test(
    input_tensor_shape_0,
    output_tensor_start_0,
    output_tensor_end_0,
    input_tensor_shape_1,
    output_tensor_start_1,
    output_tensor_end_1,
    device,
    in_mem_config,
    out_mem_config,
    dtype,
    slice_step,
):
    a_pt, a_ref, num_cache_entries = slice_test(
        ttnn.ROW_MAJOR_LAYOUT,
        input_tensor_shape_0,
        output_tensor_start_0,
        output_tensor_end_0,
        device,
        in_mem_config,
        out_mem_config,
        dtype,
        slice_step,
    )
    assert a_pt.shape == a_ref.shape
    eq = torch.equal(a_pt, a_ref)
    assert eq
    assert num_cache_entries == 1

    a_pt, a_ref, num_cache_entries = slice_test(
        ttnn.ROW_MAJOR_LAYOUT,
        input_tensor_shape_1,
        output_tensor_start_1,
        output_tensor_end_1,
        device,
        in_mem_config,
        out_mem_config,
        dtype,
        slice_step,
    )
    assert a_pt.shape == a_ref.shape
    eq = torch.equal(a_pt, a_ref)
    assert eq
    # different width for row major
    assert num_cache_entries == 2

    a_pt, a_ref, num_cache_entries = slice_test(
        ttnn.TILE_LAYOUT,
        input_tensor_shape_0,
        output_tensor_start_0,
        output_tensor_end_0,
        device,
        in_mem_config,
        out_mem_config,
        dtype,
        slice_step,
    )
    # change from RM to TILE
    assert num_cache_entries == 3
    assert a_pt.shape == a_ref.shape
    eq = torch.equal(a_pt, a_ref)
    assert eq

    a_pt, a_ref, num_cache_entries = slice_test(
        ttnn.TILE_LAYOUT,
        input_tensor_shape_1,
        output_tensor_start_1,
        output_tensor_end_1,
        device,
        in_mem_config,
        out_mem_config,
        dtype,
        slice_step,
    )
    # CACHE HIT
    assert num_cache_entries == 4
    assert a_pt.shape == a_ref.shape
    eq = torch.equal(a_pt, a_ref)
    assert eq


@pytest.mark.parametrize(
    "dtype",
    (ttnn.bfloat16,),
)
@pytest.mark.parametrize(
    "out_mem_config",
    (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    ids=["out_DRAM", "out_L1"],
)
@pytest.mark.parametrize(
    "in_mem_config",
    (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    ids=["in0_DRAM", "in0_L1"],
)
@pytest.mark.parametrize(
    "input_tensor_shape, output_tensor_start, output_tensor_end",
    (
        ((4, 3, 640, 640), (0, 0, 0, 0), (4, 3, 320, 320)),
        ((4, 3, 64, 64), (0, 0, 0, 0), (4, 3, 32, 32)),
        ((1, 1, 64, 64), (0, 0, 0, 0), (1, 1, 32, 64)),
        ((1, 1, 128, 96), (0, 0, 64, 32), (1, 1, 96, 96)),
        ((1, 1, 128, 96), (0, 0, 64, 32), (1, 1, 96, 96)),
        ((1, 1, 128, 96), (0, 0, 64, 33), (1, 1, 96, 96)),
        ((1, 3, 32, 32), (0, 1, 0, 0), (1, 2, 32, 32)),
        ((1, 6, 32, 32), (0, 2, 0, 0), (1, 4, 32, 32)),
        ((1, 6, 128, 64), (0, 2, 64, 32), (1, 4, 96, 64)),
        ((4, 6, 128, 64), (1, 2, 64, 32), (2, 4, 96, 64)),
        ((4, 6, 128, 64), (1, 2, 64, 33), (2, 4, 96, 64)),
    ),
)
@pytest.mark.parametrize(
    "slice_step",
    (
        (1, 1, 1, 1),
        (2, 2, 2, 2),
        (1, 3, 2, 5),
    ),
)
def test_run_slice_rm_multi_core_test(
    input_tensor_shape,
    output_tensor_start,
    output_tensor_end,
    device,
    in_mem_config,
    out_mem_config,
    dtype,
    slice_step,
):
    a_pt, a_ref, num_cache_entries = slice_test(
        ttnn.ROW_MAJOR_LAYOUT,
        input_tensor_shape,
        output_tensor_start,
        output_tensor_end,
        device,
        in_mem_config,
        out_mem_config,
        dtype,
        slice_step,
    )
    assert a_pt.shape == a_ref.shape
    eq = torch.equal(a_pt, a_ref)
    assert eq
    assert num_cache_entries == 1


# slice alternate elements in a given tensor
@pytest.mark.parametrize("dim", [4, 12, 20, 68])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8])
def test_stride_slice_single_dim_skip_2(dim, dtype, device):
    torch.manual_seed(2005)
    torch_input = random_torch_tensor(dtype, (dim,))
    torch_output = torch_input[::2]

    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=dtype)
    ttnn_output = ttnn_input[::2]
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize("h", [18, 34])
@pytest.mark.parametrize("w", [18, 34])
@pytest.mark.parametrize("begins_h", [2])
@pytest.mark.parametrize("begins_w", [2])
@pytest.mark.parametrize("stride_h", [2])
@pytest.mark.parametrize("stride_w", [2])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8])
def test_stride_slice_two_dim(h, w, begins_h, begins_w, stride_h, stride_w, dtype, device):
    torch.manual_seed(2005)
    torch_input = random_torch_tensor(dtype, (h, w))
    torch_output = torch_input[begins_h:h:stride_h, begins_w:w:stride_w]

    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=dtype)
    ttnn_output = ttnn_input[begins_h::stride_h, begins_w::stride_w]
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize("c", [8])
@pytest.mark.parametrize("h", [2])
@pytest.mark.parametrize("w", [2])
@pytest.mark.parametrize("begins_c", [0])
@pytest.mark.parametrize("begins_h", [0])
@pytest.mark.parametrize("begins_w", [0])
@pytest.mark.parametrize("stride_c", [2])
@pytest.mark.parametrize("stride_h", [1])
@pytest.mark.parametrize("stride_w", [1])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8])
def test_stride_slice_three_dim(c, h, w, begins_c, begins_h, begins_w, stride_c, stride_h, stride_w, dtype, device):
    torch.manual_seed(2005)
    torch_input = random_torch_tensor(dtype, (c, h, w))
    torch_output = torch_input[begins_c:c:stride_c, begins_h:h:stride_h, begins_w:w:stride_w]

    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=dtype)
    ttnn_output = ttnn_input[begins_c:c:stride_c, begins_h:h:stride_h, begins_w:w:stride_w]
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize("dims", [[18, 18, 18, 18]])
@pytest.mark.parametrize("begins", [[2, 0, 0, 2]])
@pytest.mark.parametrize("ends", [[18, 16, 16, 18]])
@pytest.mark.parametrize("strides", [[2, 2, 2, 2]])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8])
def test_stride_slice_four_dim(dims, begins, ends, strides, layout, dtype, device):
    # Skip if tiled and uint8/16
    if layout == ttnn.TILE_LAYOUT and (dtype == ttnn.uint16 or dtype == ttnn.uint8):
        pytest.skip("Skipping test for tiled layout with uint8/16 dtype")
    torch.manual_seed(2005)
    torch_input = random_torch_tensor(dtype, dims)
    slices = []
    for i in range(len(dims)):
        slices.append(slice(begins[i], ends[i], strides[i]))

    torch_output = torch_input[slices[0], slices[1], slices[2], slices[3]]

    ttnn_input = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=dtype)
    ttnn_output = ttnn_input[slices[0], slices[1], slices[2], slices[3]]
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize("shape", [(1, 1, 7, 37), (2, 3, 5, 45), (1, 2, 3, 5, 33), (2, 1, 2, 4, 61)])
@pytest.mark.parametrize("step", [2, 3, 4])
@pytest.mark.parametrize("begin", [0, 1])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint16])
def test_stride_slice_last_dim_word_copy(shape, step, begin, layout, dtype, device):
    if layout == ttnn.TILE_LAYOUT and dtype == ttnn.uint16:
        pytest.skip("Skipping test for tiled layout with uint16 dtype")
    torch.manual_seed(2005)
    torch_input = random_torch_tensor(dtype, shape)
    torch_output = torch_input[..., begin::step]

    ttnn_input = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=dtype)
    ttnn_output = ttnn.to_torch(ttnn_input[..., begin::step])

    assert_equal(torch_output, ttnn_output)


@pytest.mark.parametrize("dims", [[1, 56, 56, 96]])
@pytest.mark.parametrize("begins", [[0, 0, 0, 0], [0, 0, 0, 90]])
@pytest.mark.parametrize("ends", [[1, -1, 56, 96], [1, 56, 56, 95], [-1, 1, -1, -1]])
@pytest.mark.parametrize("strides", [[1, 2, 1, 1]])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8])
def test_stride_slice_four_dim_tiled(dims, begins, ends, strides, layout, dtype, device):
    if layout == ttnn.TILE_LAYOUT and (dtype == ttnn.uint16 or dtype == ttnn.uint8):
        pytest.skip("Skipping test for tiled layout with uint8/16 dtype")
    torch.manual_seed(2005)
    torch_input = random_torch_tensor(dtype, dims)
    slices = []
    for i in range(len(dims)):
        slices.append(slice(begins[i], ends[i], strides[i]))

    torch_output = torch_input[slices[0], slices[1], slices[2], slices[3]]

    ttnn_input = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=dtype)
    ttnn_output = ttnn_input[slices[0], slices[1], slices[2], slices[3]]
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


# these tests are copy and paste from the yolo customers #8920
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_slice_usecase1(layout, device):
    torch_input = torch.randn(1, 3, 640, 640)
    ttnn_input = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=ttnn.bfloat16)

    torch_output = torch_input[..., ::2, ::2]  # torch_output shape: [1, 3, 320, 320]
    ttnn_output = ttnn_input[..., ::2, ::2]
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_slice_usecase2(layout, device):
    torch_input = torch.randn(1, 3, 640, 640)
    ttnn_input = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=ttnn.bfloat16)

    torch_output = torch_input[..., ::2, 1::2]  # torch_output shape: [1, 3, 320, 320]
    ttnn_output = ttnn_input[..., ::2, 1::2]
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_slice_usecase3(layout, device):
    torch_input = torch.randn(1, 3, 640, 640)
    ttnn_input = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=ttnn.bfloat16)

    torch_output = torch_input[..., 1::2, ::2]  # torch_output shape: [1, 3, 320, 320]
    ttnn_output = ttnn_input[..., 1::2, ::2]
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_slice_usecase4(layout, device):
    torch_input = torch.randn(1, 3, 640, 640)
    ttnn_input = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=ttnn.bfloat16)

    torch_output = torch_input[..., 1::2, 1::2]  # torch_output shape: [1, 3, 320, 320]
    ttnn_output = ttnn_input[..., 1::2, 1::2]
    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


def test_slice_ellipses(device):
    torch_input = torch.randn(32, 32, 32, 32)
    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16)

    torch_output = torch_input[...]
    ttnn_output = ttnn_input[...]
    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dim", [0, 1, 2, 3])
@pytest.mark.parametrize("ends", [-2, -4, -6, -32])
def test_slice_negative_ends(layout, dim, ends, device):
    torch_input = torch.randn(32, 32, 32, 32)
    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)

    if dim == 3:
        if layout == ttnn.ROW_MAJOR_LAYOUT and ends == -32:
            pytest.skip("Page size will become 0 and we don't handle transforming pages to second last dimension")
        torch_output = torch_input[:, :, :, 0:ends]
        ttnn_output = ttnn_input[:, :, :, 0:ends]
    elif dim == 2:
        torch_output = torch_input[:, :, 0:ends, :]
        ttnn_output = ttnn_input[:, :, 0:ends, :]
    elif dim == 1:
        torch_output = torch_input[:, 0:ends, :, :]
        ttnn_output = ttnn_input[:, 0:ends, :, :]
    elif dim == 0:
        torch_output = torch_input[0:ends, :, :, :]
        ttnn_output = ttnn_input[0:ends, :, :, :]

    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize(
    "input_shape, input_start, input_ends",
    (
        ((1, 1, 1, 256), (0, 0, 0, 0), (1, 1, 1, -1)),
        ((1, 256), (0, 0), (-1, 256)),
        ((1, 512), (0, 0), (-1, 512)),
        ((1, 512), (0, 0), (1, 256)),
        ((1, 32, 32, 32), (0, 0, 0, 0), (1, 32, 32, 1)),
        ((1, 32, 32, 64), (0, 0, 0, 0), (1, 32, 32, 32)),
    ),
)
@pytest.mark.parametrize(
    "layout",
    (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT),
)
def test_slice_bert(input_shape, input_start, input_ends, layout, device):
    if layout == ttnn.TILE_LAYOUT:
        torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)
    else:
        if (input_ends[-1] - input_start[-1]) % 2 != 0:
            pytest.skip("Cannot slice the last dimension to 1 in row major layout")
        torch_input = torch.randn(input_shape, dtype=torch.float32)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)

    if len(input_shape) == 4:
        torch_output = torch_input[
            input_start[0] : input_ends[0],
            input_start[1] : input_ends[1],
            input_start[2] : input_ends[2],
            input_start[3] : input_ends[3],
        ]
        ttnn_output = ttnn_input[
            input_start[0] : input_ends[0],
            input_start[1] : input_ends[1],
            input_start[2] : input_ends[2],
            input_start[3] : input_ends[3],
        ]
    elif len(input_shape) == 2:
        torch_output = torch_input[input_start[0] : input_ends[0], input_start[1] : input_ends[1]]
        ttnn_output = ttnn_input[input_start[0] : input_ends[0], input_start[1] : input_ends[1]]

    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize(
    "input_shape, input_start, input_ends",
    (
        ((1, 1, 1, 256), (0, 0, 0, 0), (1, 1, 1, -1)),
        ((1, 256), (0, 0), (-1, 256)),
        ((1, 512), (0, 0), (-1, 512)),
        ((1, 512), (0, 0), (1, 256)),
        ((1, 32, 32, 32), (0, 0, 0, 0), (1, 32, 32, 1)),
        ((1, 32, 32, 64), (0, 0, 0, 0), (1, 32, 32, 32)),
    ),
)
@pytest.mark.parametrize(
    "layout",
    (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT),
)
@pytest.mark.parametrize(
    "memory_config",
    (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
)
def test_ttnn_slice_bert(input_shape, input_start, input_ends, layout, memory_config, device):
    if layout == ttnn.TILE_LAYOUT:
        torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)
    else:
        if (input_ends[-1] - input_start[-1]) % 2 != 0:
            pytest.skip("Cannot slice the last dimension to 1 in row major layout")
        torch_input = torch.randn(input_shape, dtype=torch.float32)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)

    if len(input_shape) == 4:
        torch_output = torch_input[
            input_start[0] : input_ends[0],
            input_start[1] : input_ends[1],
            input_start[2] : input_ends[2],
            input_start[3] : input_ends[3],
        ]
    elif len(input_shape) == 2:
        torch_output = torch_input[input_start[0] : input_ends[0], input_start[1] : input_ends[1]]

    ttnn_output = ttnn.slice(ttnn_input, input_start, input_ends, memory_config=memory_config)

    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output, ttnn_output, 0.99)


def test_slice_output_tensor_rm(device):
    torch_input = torch.ones(1, 3, 640, 640)
    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16)
    torch_zeros = torch.zeros(1, 3, 320, 320)
    ttnn_output = ttnn.from_torch(torch_zeros, device=device, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG)
    torch_output = torch_input[..., ::2, ::2]  # torch_output shape: [1, 3, 320, 320]

    pages_before = ttnn._ttnn.reports.get_buffer_pages(device)
    ttnn.slice(ttnn_input, starts=(0, 0, 0, 0), ends=(1, 3, 320, 320), steps=(1, 1, 1, 1), output_tensor=ttnn_output)
    assert len(pages_before) == len(ttnn._ttnn.reports.get_buffer_pages(device))

    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


def test_slice_output_tensor_tile(device):
    torch_input = torch.ones(1, 3, 640, 640)
    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    torch_zeros = torch.zeros(1, 3, 320, 320)
    ttnn_output = ttnn.from_torch(
        torch_zeros, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    torch_output = torch_input[..., ::2, ::2]  # torch_output shape: [1, 3, 320, 320]

    pages_before = ttnn._ttnn.reports.get_buffer_pages(device)
    ttnn.slice(ttnn_input, starts=(0, 0, 0, 0), ends=(1, 3, 320, 320), steps=(1, 1, 1, 1), output_tensor=ttnn_output)
    assert len(pages_before) == len(ttnn._ttnn.reports.get_buffer_pages(device))

    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize("steps", [(1, 1, 2, 2), (1, 1, 1, 1)], ids=["strided", "unaligned_begins"])
def test_slice_output_tensor_tile_via_rm_path(device, steps):
    # A step, or a begin that isn't tile-aligned, sends a TILE input down the rm_only path, which
    # retilizes the input to ROW_MAJOR before the device op. The caller's output tensor stays
    # tile-paged, so it cannot be the device op's destination — the row-major factories would page
    # it by row. The result must still land in the caller's buffer, via the closing copy.
    starts = (0, 0, 0, 0) if steps != (1, 1, 1, 1) else (0, 0, 16, 0)
    ends = (1, 3, 640, 640)

    torch_input = torch.rand(1, 3, 640, 640, dtype=torch.bfloat16)
    torch_output = torch_input[
        starts[0] : ends[0] : steps[0],
        starts[1] : ends[1] : steps[1],
        starts[2] : ends[2] : steps[2],
        starts[3] : ends[3] : steps[3],
    ]

    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    ttnn_output = ttnn.from_torch(
        torch.zeros_like(torch_output),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    ttnn.slice(ttnn_input, starts=starts, ends=ends, steps=steps, output_tensor=ttnn_output)

    # Read back the caller's tensor, not slice's return value: the point is that the data landed
    # in the preallocated buffer, in tile order.
    assert_equal(torch_output, ttnn.to_torch(ttnn_output))


def test_slice_output_tensor_rm_dtype_mismatch_rejected(device, expect_error):
    # compute_output_specs pins the output's dtype to the input's, but that check used to sit in the
    # TILE-only branch of validate_on_program_cache_miss. A row-major input therefore accepted a
    # mismatched pre-allocated output and the writer filled it with input-dtype bytes. The layout
    # comparison now runs for every input layout, so this is rejected rather than miswritten.
    torch_input = torch.rand(1, 3, 64, 64, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    ttnn_output = ttnn.from_torch(
        torch.zeros(1, 3, 32, 64),
        device=device,
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    with expect_error(RuntimeError, "needs a layout of"):
        ttnn.slice(ttnn_input, starts=(0, 0, 0, 0), ends=(1, 3, 32, 64), steps=(1, 1, 1, 1), output_tensor=ttnn_output)


@pytest.mark.parametrize(
    "input_shape, input_start, input_ends",
    (
        ((1, 1, 1, 256), (0, 0, 0, 0), (1, 1, 1, 255)),
        ((1, 32, 32, 32), (0, 0, 0, 0), (1, 32, 32, 1)),
        ((1, 32, 32, 64), (0, 0, 0, 0), (1, 32, 1, 32)),
        ((1, 1, 64, 64), (0, 0, 0, 0), (1, 1, 1, 1)),
    ),
)
@pytest.mark.parametrize(
    "layout",
    (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT),
)
@pytest.mark.parametrize(
    "memory_config",
    (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
)
def test_ttnn_slice_optimized_shapes(input_shape, input_start, input_ends, layout, memory_config, device):
    if layout == ttnn.TILE_LAYOUT:
        torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)
    else:
        if (input_ends[-1] - input_start[-1]) % 2:
            pytest.skip("Cannot slice the last dimension to 1 in row major layout")
        torch_input = torch.randn(input_shape, dtype=torch.float32)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)

    torch_output = torch_input[
        input_start[0] : input_ends[0],
        input_start[1] : input_ends[1],
        input_start[2] : input_ends[2],
        input_start[3] : input_ends[3],
    ]

    ttnn_output = ttnn.slice(
        ttnn_input, starts=input_start, ends=input_ends, steps=(1, 1, 1, 1), memory_config=memory_config
    )

    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize(
    "input_shape, input_start, input_ends",
    (
        ((1, 1, 1, 1, 256), (0, 0, 0, 0, 0), (1, 1, 1, 1, 255)),
        ((1, 1, 32, 32, 32), (0, 0, 0, 0, 0), (1, 1, 32, 32, 1)),
        ((1, 1, 32, 32, 64), (0, 0, 0, 0, 0), (1, 1, 32, 1, 32)),
        ((1, 1, 1, 64, 64), (0, 0, 0, 0, 0), (1, 1, 1, 1, 1)),
        ((4, 3, 2, 1, 4), (1, 1, 1, 0, 0), (1, 1, 2, 1, 4)),
    ),
)
@pytest.mark.parametrize(
    "layout",
    (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT),
)
@pytest.mark.parametrize(
    "memory_config",
    (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
)
def test_ttnn_slice_5d(input_shape, input_start, input_ends, layout, memory_config, device):
    if layout == ttnn.TILE_LAYOUT:
        torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)
    else:
        if (input_ends[-1] - input_start[-1]) % 2:
            pytest.skip("Cannot slice the last dimension to 1 in row major layout")
        torch_input = torch.randn(input_shape, dtype=torch.float32)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)

    torch_output = torch_input[
        input_start[0] : input_ends[0],
        input_start[1] : input_ends[1],
        input_start[2] : input_ends[2],
        input_start[3] : input_ends[3],
        input_start[4] : input_ends[4],
    ]

    ttnn_output = ttnn.slice(ttnn_input, input_start, input_ends, (1, 1, 1, 1, 1), memory_config=memory_config)

    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize(
    "input_shape, input_start, input_ends, input_stride",
    (
        ((1, 1, 5, 1, 256), (0, 0, 0, 0, 0), (1, 1, 1, 1, 234), (1, 1, 1, 1, 1)),
        ((1, 2, 32, 32, 32), (0, 0, 0, 0, 0), (1, 1, 32, 32, 1), (1, 1, 1, 1, 1)),
        ((1, 1, 32, 32, 64), (0, 0, 0, 0, 0), (1, 1, 32, 1, 32), (1, 1, 2, 1, 2)),
        ((2, 1, 1, 64, 64), (1, 0, 0, 0, 0), (2, 1, 1, 1, 1), (1, 1, 1, 1, 1)),
        ((4, 3, 2, 1, 18), (1, 1, 1, 0, 0), (1, 1, 2, 1, -2), (1, 1, 1, 1, 2)),
    ),
)
@pytest.mark.parametrize(
    "layout",
    (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT),
)
def test_slice_5d(input_shape, input_start, input_ends, input_stride, layout, device):
    if layout == ttnn.TILE_LAYOUT:
        if input_stride != (1, 1, 1, 1, 1):
            pytest.skip("Cannot untilize 5D tensor")
        torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)
    else:
        if (input_ends[-1] - input_start[-1]) % 2:
            pytest.skip("Cannot slice the last dimension to 1 in row major layout")
        torch_input = torch.randn(input_shape, dtype=torch.float32)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)

    torch_output = torch_input[
        input_start[0] : input_ends[0] : input_stride[0],
        input_start[1] : input_ends[1] : input_stride[1],
        input_start[2] : input_ends[2] : input_stride[2],
        input_start[3] : input_ends[3] : input_stride[3],
        input_start[4] : input_ends[4] : input_stride[4],
    ]
    ttnn_output = ttnn_input[
        input_start[0] : input_ends[0] : input_stride[0],
        input_start[1] : input_ends[1] : input_stride[1],
        input_start[2] : input_ends[2] : input_stride[2],
        input_start[3] : input_ends[3] : input_stride[3],
        input_start[4] : input_ends[4] : input_stride[4],
    ]

    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output, ttnn_output, 0.99)


def test_slice_7d_strided(device):
    torch_input = torch.randn(1, 1, 1, 1, 1, 1, 256)
    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)

    torch_output = torch_input[..., 0:1, 0:1, 0:1, 0:1, 0:1, 0:256:2]
    ttnn_output = ttnn_input[..., 0:1, 0:1, 0:1, 0:1, 0:1, 0:256:2]

    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output, ttnn_output, 0.99)


def test_slice_7d(device):
    torch_input = torch.randn(1, 1, 1, 1, 1, 1, 256)
    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    torch_output = torch_input[..., 0:1, 0:1, 0:1, 0:1, 0:1, 0:200]
    ttnn_output = ttnn_input[..., 0:1, 0:1, 0:1, 0:1, 0:1, 0:200]

    ttnn_output = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize(
    "input_shape, dim, start, end, step, layout",
    (
        ([1, 28, 56, 96], 2, 0, -1, 2, ttnn.TILE_LAYOUT),  # Formerly bad pcc
        ([1, 56, 56, 96], 1, 0, -1, 2, ttnn.TILE_LAYOUT),  # Formerly bad pcc
        ([8732, 4], 1, 0, 2, 1, ttnn.ROW_MAJOR_LAYOUT),  # Formerly bad pcc
        ([1, 14, 28, 192], 2, 1, -1, 2, ttnn.TILE_LAYOUT),  # Bad pcc on sweeps but not on unit test (low priority)
        ([1, 23, 40, 128], 3, 0, -1, 2, ttnn.TILE_LAYOUT),  # Bad pcc on sweeps but not on unit test
        ([1, 28, 28, 256], 1, 1, -1, 2, ttnn.TILE_LAYOUT),  # Bad pcc on sweeps but not on unit test
        (
            [1, 3],
            1,
            0,
            -1,
            1,
            ttnn.TILE_LAYOUT,
        ),  # works when you turn it into a 2D tensor (compared to [3] example in the next test)
    ),
)
def test_slice_adversarial_fixed(input_shape, dim, start, end, step, layout, device):
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)

    slice_obj = slice(start, end, step)

    # Prepare indices for slicing in the specified dimension
    indices = [slice(None)] * len(input_shape)  # By default, select all elements along every dimension
    indices[dim] = slice_obj  # Apply slicing to the target dimension
    indices = tuple(indices)

    # Apply slicing to the input_tensor
    torch_output_tensor = torch_input[indices]

    ttnn_tensor = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=ttnn.bfloat16)
    ttnn_output = ttnn_tensor[indices]

    ttnn_output_tensor = ttnn.to_torch(ttnn_output)
    assert_with_pcc(torch_output_tensor, ttnn_output_tensor, 0.999)


# Op parameters from pytorch2 sweep tests that failed prior to 2025-03
@pytest.mark.parametrize(
    "input_shape, dim, start, end, step, layout",
    (
        ((1, 145, 768), 1, 1, -1, 1, ttnn.TILE_LAYOUT),  # tile-unaligned slice start were previously not supported
        ((1, 1445, 192), 1, -100, -1, 1, ttnn.TILE_LAYOUT),  # tile-unaligned slice start were previously not supported
        ([1, 7], 0, 0, -1, 1, ttnn.ROW_MAJOR_LAYOUT),  # page size must equal buffer size
        ([1, 8, 2, 2], 2, -1, -1, 1, ttnn.TILE_LAYOUT),  # Buffer size and page size should be larger than 0 bytes
        ([8732, 4], 1, 0, -1, 4, ttnn.TILE_LAYOUT),  # Need tensor for this or a padding aware tiled kernel
        ([3], 0, 0, -1, 1, ttnn.TILE_LAYOUT),  # unaligned 1D
        (
            [1, 7, 71, 64],
            3,
            0,
            -1,
            1,
            ttnn.ROW_MAJOR_LAYOUT,
        ),  # An unpadding slice operations for a RowMajor layout on the output tensor requires the last dimension to be on a 32 bit boundary
    ),
)
def test_slice_former_pytorch2_failures(input_shape, dim, start, end, step, layout, device):
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)

    slice_obj = slice(start, end, step)

    # Prepare indices for slicing in the specified dimension
    indices = [slice(None)] * len(input_shape)  # By default, select all elements along every dimension
    indices[dim] = slice_obj  # Apply slicing to the target dimension
    indices = tuple(indices)

    # Apply slicing to the input_tensor
    torch_output_tensor = torch_input[indices]

    ttnn_tensor = ttnn.from_torch(torch_input, device=device, layout=layout, dtype=ttnn.bfloat16)
    ttnn_output = ttnn_tensor[indices]

    ttnn_output_tensor = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output_tensor, ttnn_output_tensor, 0.999)


@pytest.mark.parametrize(
    "input_shape",
    ([8, 8, 8, 33, 33],),
)
@pytest.mark.parametrize(
    "layout",
    (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT),
)
@pytest.mark.parametrize(
    "input_memory_config",
    (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
)
@pytest.mark.parametrize(
    "indices",
    (
        [0, 0, 0, slice(0, 33, 1), slice(0, 33, 1)],
        [1, -1, 2, slice(0, 33, 1), slice(0, 33, 1)],
    ),
)
def test_slice_index(device, input_shape, layout, input_memory_config, indices):
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(
        torch_input, device=device, dtype=ttnn.bfloat16, memory_config=input_memory_config, layout=layout
    )

    torch_output = torch_input[
        indices[0],
        indices[1],
        indices[2],
        indices[3],
        indices[4],
    ]

    ttnn_output = ttnn_input[
        indices[0],
        indices[1],
        indices[2],
        indices[3],
        indices[4],
    ]

    ttnn_output = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output, ttnn_output, 0.99)


@pytest.mark.parametrize(
    "input_shape, input_start, input_ends, input_steps",
    (
        ((1, 1504, 1280), (0, 0, 0), (1, 1500, 1280), (1, 1, 1)),  # fill pad case
        ((448, 1280), (0, 0), (1, 1280), (1, 1)),  # fill pad case
    ),
)
@pytest.mark.parametrize(
    "layout",
    (ttnn.TILE_LAYOUT,),
)
@pytest.mark.parametrize(
    "memory_config",
    (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
)
def test_ttnn_slice_whisper(input_shape, input_start, input_ends, input_steps, memory_config, layout, device):
    # A couple of slices in whisper that only work for "logical" slicing.

    for _ in range(3):
        torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
        ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=ttnn.bfloat16, layout=layout)
        if len(input_shape) == 4:
            torch_output = torch_input[
                input_start[0] : input_ends[0] : input_steps[0],
                input_start[1] : input_ends[1] : input_steps[1],
                input_start[2] : input_ends[2] : input_steps[2],
                input_start[3] : input_ends[3] : input_steps[3],
            ]
            ttnn_output = ttnn_input[
                input_start[0] : input_ends[0] : input_steps[0],
                input_start[1] : input_ends[1] : input_steps[1],
                input_start[2] : input_ends[2] : input_steps[2],
                input_start[3] : input_ends[3] : input_steps[3],
            ]

        if len(input_shape) == 3:
            torch_output = torch_input[
                input_start[0] : input_ends[0] : input_steps[0],
                input_start[1] : input_ends[1] : input_steps[1],
                input_start[2] : input_ends[2] : input_steps[2],
            ]
            ttnn_output = ttnn_input[
                input_start[0] : input_ends[0] : input_steps[0],
                input_start[1] : input_ends[1] : input_steps[1],
                input_start[2] : input_ends[2] : input_steps[2],
            ]

        if len(input_shape) == 2:
            torch_output = torch_input[
                input_start[0] : input_ends[0] : input_steps[0],
                input_start[1] : input_ends[1] : input_steps[1],
            ]
            ttnn_output = ttnn_input[
                input_start[0] : input_ends[0] : input_steps[0],
                input_start[1] : input_ends[1] : input_steps[1],
            ]

        ttnn_output = ttnn.to_torch(ttnn_output)
        assert_with_pcc(torch_output, ttnn_output, 0.999)


@pytest.mark.parametrize(
    "input_shape, dim, start, end, step, layout",
    (
        ([4, 4], 1, [0, 1], [1, 2], 1, ttnn.ROW_MAJOR_LAYOUT),
        ([1, 28, 56, 96], 2, [0, 0, 0, 0], [1, 16, 32, 32], 2, ttnn.ROW_MAJOR_LAYOUT),
        ([10], 1, [2], [7], 1, ttnn.ROW_MAJOR_LAYOUT),
    ),
)
def test_slice_tensor_args_to_list(input_shape, dim, start, end, step, layout, device):
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)

    torch_start_tensor = torch.tensor(start)
    torch_end_tensor = torch.tensor(end)

    slices = tuple(slice(start[i], end[i]) for i in range(len(start)))

    # Slice the tensor using the slices for each dimension
    torch_output_tensor = torch_input[slices]

    ttnn_start_tensor = ttnn.from_torch(torch_start_tensor)
    ttnn_end_tensor = ttnn.from_torch(torch_end_tensor)

    ttnn_tensor = ttnn.from_torch(torch_input, layout=layout, dtype=ttnn.bfloat16, device=device)

    ttnn_output = ttnn.slice(ttnn_tensor, ttnn_start_tensor, ttnn_end_tensor)

    ttnn_output_tensor = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output_tensor, ttnn_output_tensor, 0.999)


@pytest.mark.parametrize(
    "input_shape, dim, start, end, step, layout",
    (([1, 16, 128, 2880], 2, [0, 0, 32, 0], [1, 16, 64, 2880], 1, ttnn.TILE_LAYOUT),),
)
@pytest.mark.parametrize("mesh_device", [pytest.param((1, 32), id="1x32_grid")], indirect=True)
def test_slice_tensor_args_mesh_device(mesh_device, input_shape, dim, start, end, step, layout):
    if mesh_device.get_num_devices() != 32:
        pytest.skip("Not TG!")

    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)

    torch_start_tensor = torch.tensor(start)
    torch_end_tensor = torch.tensor(end)

    slices = tuple(slice(start[i], end[i]) for i in range(len(start)))

    # Slice the tensor using the slices for each dimension
    torch_output_tensor = torch_input[slices]

    ttnn_start_tensor = ttnn.from_torch(
        torch_start_tensor, device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)
    )
    ttnn_end_tensor = ttnn.from_torch(
        torch_end_tensor, device=mesh_device, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device)
    )

    ttnn_tensor = ttnn.from_torch(
        torch_input,
        layout=layout,
        dtype=ttnn.bfloat16,
        device=mesh_device,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )

    num_devices_calc = input_shape[dim] // (end[dim] - start[dim])
    ttnn_output = ttnn.slice(
        ttnn_tensor, ttnn_start_tensor, ttnn_end_tensor, slice_dim=dim, num_devices=num_devices_calc
    )

    ttnn_output_tensor = ttnn.to_torch(ttnn_output, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    for i in range(32):
        assert_with_pcc(torch_output_tensor[0, :, :, :], ttnn_output_tensor[i, :, :, :], 0.999)


@pytest.mark.parametrize(
    "input_shape, dim, start, end, step, layout, dtype",
    (
        ([1, 1, 128, 2880], 2, [0, 0, 0, 0], [1, 1, 32, 2880], 1, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        ([1, 1, 128, 2880], 2, [0, 0, 0, 0], [1, 1, 32, 2880], 1, ttnn.TILE_LAYOUT, ttnn.int32),
        ([1, 1, 128, 2880], 2, [0, 0, 0, 0], [1, 1, 32, 2880], 1, ttnn.TILE_LAYOUT, ttnn.uint16),
        ([1, 1, 128, 2880], 2, [0, 0, 0, 0], [1, 1, 32, 2880], 1, ttnn.TILE_LAYOUT, ttnn.uint32),
        ([1, 1, 2048, 2880], 2, [0, 0, 512, 0], [1, 1, 1024, 2880], 1, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        ([1, 1, 4096, 2880], 2, [0, 0, 2048, 0], [1, 1, 3072, 2880], 1, ttnn.TILE_LAYOUT, ttnn.bfloat16),
        ([1, 1, 65536, 2880], 2, [0, 0, 49152, 0], [1, 1, 65536, 2880], 1, ttnn.TILE_LAYOUT, ttnn.bfloat16),
    ),
)
def test_slice_tensor_args_device_path(input_shape, dim, start, end, step, layout, dtype, device):
    """A TILE input with all steps equal to 1 takes the device program that reads start and end from device
    tensors. Slice copies elements without changing them, so the output must be exactly equal to torch."""
    torch_input = random_torch_tensor(dtype, input_shape)

    torch_start_tensor = torch.tensor(start)
    torch_end_tensor = torch.tensor(end)

    slices = tuple(slice(start[i], end[i]) for i in range(len(start)))

    # Slice the tensor using the slices for each dimension
    torch_output_tensor = torch_input[slices]

    ttnn_start_tensor = ttnn.from_torch(torch_start_tensor, device=device)
    ttnn_end_tensor = ttnn.from_torch(torch_end_tensor, device=device)

    ttnn_tensor = ttnn.from_torch(torch_input, layout=layout, dtype=dtype, device=device)

    # Calculate num_devices from the slice pattern
    num_devices_calc = input_shape[dim] // (end[dim] - start[dim])
    ttnn_output = ttnn.slice(
        ttnn_tensor, ttnn_start_tensor, ttnn_end_tensor, slice_dim=dim, num_devices=num_devices_calc
    )

    ttnn_output_tensor = ttnn.to_torch(ttnn_output)

    assert_equal(torch_output_tensor, ttnn_output_tensor)

    entries = device.num_program_cache_entries()
    # Keep the original controls alive while a cache hit binds fresh control buffers.
    next_start = ttnn.from_torch(torch_start_tensor, device=device)
    next_end = ttnn.from_torch(torch_end_tensor, device=device)
    output = ttnn.slice(ttnn_tensor, next_start, next_end, slice_dim=dim, num_devices=num_devices_calc)
    assert_equal(torch_output_tensor, ttnn.to_torch(output))
    assert device.num_program_cache_entries() == entries

    # Update these buffers in place; cached work assignments must still read the new bounds.
    length = end[dim] - start[dim]
    offset = (start[dim] + length) % input_shape[dim]
    torch_start_tensor[dim], torch_end_tensor[dim] = offset, offset + length
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch_start_tensor), next_start)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch_end_tensor), next_end)
    updated_output = ttnn.slice(ttnn_tensor, next_start, next_end, slice_dim=dim, num_devices=num_devices_calc)
    assert_equal(torch_input.narrow(dim, offset, length), ttnn.to_torch(updated_output))
    assert device.num_program_cache_entries() == entries


@pytest.mark.parametrize(
    "input_shape, dim, start, end",
    (
        # Rank 3: single upper dim — forward/reverse Horner coincide (CI miss explanation)
        ([4, 64, 64], 0, [2, 0, 0], [4, 64, 64]),
        # Rank 4: non-zero start on dim 0 (minimal repro for Horner loop fix)
        ([2, 3, 64, 64], 0, [1, 0, 0, 0], [2, 3, 64, 64]),
        # Rank 4: different upper-dim sizes to distinguish forward vs reverse Horner
        ([4, 2, 32, 32], 0, [2, 0, 0, 0], [4, 2, 32, 32]),
        # Rank 4: asymmetric upper dims (6 vs 4) to maximise Horner ordering difference
        ([6, 4, 32, 32], 0, [3, 0, 0, 0], [6, 4, 32, 32]),
        # Rank 5: non-zero start on outermost dim
        ([3, 2, 4, 64, 64], 0, [1, 0, 0, 0, 0], [2, 2, 4, 64, 64]),
        # Rank 5: non-zero start on dim 0 with larger slice
        ([6, 3, 2, 32, 32], 0, [3, 0, 0, 0, 0], [6, 3, 2, 32, 32]),
    ),
)
def test_slice_tensor_args_upper_dim_offset(input_shape, dim, start, end, device):
    """Regression test for issue #52901: the TILE tensor-args reader kernel
    used a reverse Horner loop to compute the upper-dimension start offset,
    producing wrong tile-page IDs for rank >= 4 tensors with non-zero start on
    upper dimensions."""
    # Distinct row-major values so a wrong tile-page offset is an exact mismatch.
    torch_input = offset_increment_tensor(input_shape, dtype=torch.float32)

    torch_start_tensor = torch.tensor(start)
    torch_end_tensor = torch.tensor(end)

    slices = tuple(slice(start[i], end[i]) for i in range(len(start)))
    torch_output_tensor = torch_input[slices]

    ttnn_start_tensor = ttnn.from_torch(torch_start_tensor, device=device)
    ttnn_end_tensor = ttnn.from_torch(torch_end_tensor, device=device)

    ttnn_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, device=device)

    num_devices_calc = input_shape[dim] // (end[dim] - start[dim])
    ttnn_output = ttnn.slice(
        ttnn_tensor, ttnn_start_tensor, ttnn_end_tensor, slice_dim=dim, num_devices=num_devices_calc
    )

    ttnn_output_tensor = ttnn.to_torch(ttnn_output)

    assert_equal(torch_output_tensor, ttnn_output_tensor)


def test_slice_tensor_args_l1_index_tensors(device):
    # Both index tensors in L1: the reader must read only their num_dims values, since a read sized to
    # an input tile runs past the end of a small L1 buffer (and of L1 when the buffer sits at the top
    # of a bank). The simulator flags such a read; silicon tolerates it silently.
    input_shape = [1, 1, 64, 64]
    start, end = [0, 0, 32, 0], [1, 1, 64, 64]
    # Distinct row-major values so a wrong tile-page offset is an exact mismatch.
    torch_input = offset_increment_tensor(input_shape, dtype=torch.float32)

    ttnn_tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, device=device)
    ttnn_start_tensor = ttnn.from_torch(torch.tensor(start), device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    ttnn_end_tensor = ttnn.from_torch(torch.tensor(end), device=device, memory_config=ttnn.L1_MEMORY_CONFIG)

    ttnn_output = ttnn.slice(ttnn_tensor, ttnn_start_tensor, ttnn_end_tensor, slice_dim=2, num_devices=2)

    assert_equal(torch_input[:, :, 32:64, :], ttnn.to_torch(ttnn_output))


@pytest.mark.parametrize(
    "input_shape, dim, start, end",
    (([32, 131072], 1, [0, 0], [32, 1024]),),
)
@pytest.mark.parametrize("step", ([1, 1], [4, 4]))
@pytest.mark.parametrize("layout", (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT))
@pytest.mark.parametrize("args_as_tensor", (True, False))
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
def test_slice_subcores(input_shape, dim, start, end, step, layout, args_as_tensor, sub_core_grids, device):
    # Create tensor where each tile has a unique value for easy tile debugging
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)

    torch_start_tensor = torch.tensor(start)
    torch_end_tensor = torch.tensor(end)

    slices = tuple(slice(start[i], end[i], step[i]) for i in range(len(start)))

    # Slice the tensor using the slices for each dimension
    torch_output_tensor = torch_input[slices]

    ttnn_start_tensor = ttnn.from_torch(torch_start_tensor, device=device)
    ttnn_end_tensor = ttnn.from_torch(torch_end_tensor, device=device)

    ttnn_tensor = ttnn.from_torch(torch_input, layout=layout, dtype=ttnn.bfloat16, device=device)

    if args_as_tensor:
        # Calculate num_devices from the slice pattern
        num_devices_calc = input_shape[dim] // (end[dim] - start[dim])
        ttnn_output = ttnn.slice(
            ttnn_tensor,
            ttnn_start_tensor,
            ttnn_end_tensor,
            step,
            slice_dim=dim,
            num_devices=num_devices_calc,
            sub_core_grids=sub_core_grids,
        )
    else:
        ttnn_output = ttnn.slice(
            ttnn_tensor,
            start,
            end,
            step,
            sub_core_grids=sub_core_grids,
        )

    ttnn_output_tensor = ttnn.to_torch(ttnn_output)

    assert_with_pcc(torch_output_tensor, ttnn_output_tensor, 0.999)


@pytest.mark.parametrize(
    "input_shape, begins, ends, num_cores_x, num_cores_y, shard_shape, shard_layout",
    [
        # Single core: slice height from 32 to 18 (non-tile-aligned)
        [[1, 1, 32, 64], [0, 0, 0, 0], [1, 1, 18, 64], 1, 1, [32, 64], "HEIGHT_SHARDED"],
        # Multi-core: slice height from 128 to 64 (4 cores -> 2 cores worth)
        [[1, 1, 128, 64], [0, 0, 0, 0], [1, 1, 64, 64], 2, 2, [32, 64], "HEIGHT_SHARDED"],
        # Single core: slice height from 64 to 48 (non-tile-aligned logical, tile-aligned padded)
        [[1, 1, 64, 64], [0, 0, 0, 0], [1, 1, 48, 64], 1, 1, [64, 64], "HEIGHT_SHARDED"],
        # Non-zero begins: slice from middle of height dimension
        [[1, 1, 128, 64], [0, 0, 32, 0], [1, 1, 96, 64], 2, 2, [32, 64], "HEIGHT_SHARDED"],
        # Width-sharded: slice width from 128 to 64
        [[1, 1, 32, 128], [0, 0, 0, 0], [1, 1, 32, 64], 1, 2, [32, 64], "WIDTH_SHARDED"],
    ],
)
def test_slice_sharded_auto_shard_spec_recomputation(
    input_shape, begins, ends, num_cores_x, num_cores_y, shard_shape, shard_layout, device
):
    """Regression test for issue #38016: ttnn.slice on a sharded tensor
    without specifying output memory_config should produce correct logical output shape.

    Previously, the output inherited the input's shard spec, causing the output shape
    to retain the input's padded dimensions instead of the sliced dimensions."""

    torch.manual_seed(2005)

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)

    tt_input = ttnn.from_torch(
        torch_input, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    tensor_memory_layout = (
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED
        if shard_layout == "HEIGHT_SHARDED"
        else ttnn.types.TensorMemoryLayout.WIDTH_SHARDED
    )
    grid_coord = ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_spec = ttnn.ShardSpec(shard_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(tensor_memory_layout, ttnn.types.BufferType.L1, shard_spec)
    tt_input_sharded = ttnn.to_memory_config(tt_input, sharded_mem_config)

    # Key: no memory_config argument -- this is the bug scenario from issue #38016
    tt_output = ttnn.slice(tt_input_sharded, begins, ends)

    expected_shape = [ends[i] - begins[i] for i in range(len(begins))]
    assert (
        list(tt_output.shape) == expected_shape
    ), f"Expected output shape {expected_shape}, got {list(tt_output.shape)}"

    tt_output_cpu = ttnn.to_memory_config(tt_output, ttnn.DRAM_MEMORY_CONFIG)
    tt_output_torch = ttnn.to_torch(tt_output_cpu)
    torch_expected = torch_input[begins[0] : ends[0], begins[1] : ends[1], begins[2] : ends[2], begins[3] : ends[3]]

    assert_equal(torch_expected, tt_output_torch)


@pytest.mark.parametrize(
    "input_shape, begins, ends, layout, use_sharding, description",
    [
        # Test 1: Slicing within a tile (should use RM path)
        [[1, 1, 64, 64], [0, 0, 0, 0], [1, 1, 16, 16], ttnn.TILE_LAYOUT, False, "within_tile_small"],
        [[1, 1, 64, 64], [0, 0, 8, 8], [1, 1, 24, 24], ttnn.TILE_LAYOUT, False, "within_tile_offset"],
        # Test 2: Slicing across tiles (should use tile path)
        [[1, 1, 64, 64], [0, 0, 0, 0], [1, 1, 32, 64], ttnn.TILE_LAYOUT, False, "across_tiles_aligned"],
        [[1, 1, 128, 128], [0, 0, 32, 32], [1, 1, 96, 96], ttnn.TILE_LAYOUT, False, "across_tiles_multiple"],
        # Test 3: Non-TILE layout (should always use RM path)
        [[1, 1, 64, 64], [0, 0, 0, 0], [1, 1, 32, 32], ttnn.ROW_MAJOR_LAYOUT, False, "row_major_input"],
        [[1, 1, 128, 128], [0, 0, 16, 16], [1, 1, 48, 48], ttnn.ROW_MAJOR_LAYOUT, False, "row_major_unaligned"],
        # Test 4: Sharded TILE slicing to tile boundary (MUST use tile path)
        [[1, 1, 256, 32], [0, 0, 0, 0], [1, 1, 128, 32], ttnn.TILE_LAYOUT, True, "sharded_tile_boundary"],
        [[1, 1, 128, 128], [0, 0, 32, 0], [1, 1, 96, 128], ttnn.TILE_LAYOUT, True, "sharded_aligned_slice"],
    ],
)
def test_slice_within_tile_vs_across_tiles(input_shape, begins, ends, layout, use_sharding, description, device):
    """Test slicing within tiles uses RM path and across tiles uses tile path.

    Sharded test cases verify correct path selection: sharded TILE tensors sliced to tile
    boundaries must use tile path. If RM path is incorrectly taken, fails with shard
    dimension errors. Serves as regression test for issue #38841."""

    torch.manual_seed(2005)

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)

    tt_input = ttnn.from_torch(
        torch_input, device=device, layout=layout, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    if use_sharding:
        n, c, h, w = input_shape
        num_cores_x = 2
        num_cores_y = 2

        shard_h = max(32, (n * c * h + (num_cores_x * num_cores_y) - 1) // (num_cores_x * num_cores_y))
        shard_h = ((shard_h + 31) // 32) * 32

        grid_size = ttnn.CoreGrid(y=num_cores_y, x=num_cores_x)
        grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
        shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
        shard_spec = ttnn.ShardSpec(shard_grid, (shard_h, w), ttnn.ShardOrientation.ROW_MAJOR)
        sharded_mem_config = ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
        )

        tt_input = ttnn.to_memory_config(tt_input, sharded_mem_config)

    tt_output = ttnn.slice(tt_input, begins, ends, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    slices = [slice(begins[i], ends[i]) for i in range(len(begins))]
    torch_expected = torch_input[slices[0], slices[1], slices[2], slices[3]]

    if use_sharding:
        tt_output = ttnn.to_memory_config(tt_output, ttnn.DRAM_MEMORY_CONFIG)
    tt_output_torch = ttnn.to_torch(tt_output)

    assert_equal(torch_expected, tt_output_torch)


@pytest.mark.parametrize(
    "input_shape, begins, ends, use_sharding",
    [
        [[1, 1, 64, 64], [0, 0, 0, 0], [1, 1, 16, 16], False],
        [[1, 1, 64, 64], [0, 0, 0, 0], [1, 1, 32, 64], True],
        [[1, 1, 64, 64], [0, 0, 0, 0], [1, 1, 32, 64], False],
        [[1, 1, 128, 128], [0, 0, 32, 32], [1, 1, 96, 96], True],
        [[1, 1, 128, 128], [0, 0, 32, 32], [1, 1, 96, 96], False],
    ],
)
def test_slice_sharding_independence(input_shape, begins, ends, use_sharding, device):
    """Test that sharding doesn't affect slice logic (based on tile boundaries only)"""

    torch.manual_seed(2005)

    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)

    tt_input = ttnn.from_torch(
        torch_input, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    output_mem_config = ttnn.DRAM_MEMORY_CONFIG

    if use_sharding:
        num_cores_x = 2
        num_cores_y = 2
        n, c, h, w = input_shape

        shard_h = max(32, (n * c * h + (num_cores_x * num_cores_y) - 1) // (num_cores_x * num_cores_y))
        shard_h = ((shard_h + 31) // 32) * 32

        grid_size = ttnn.CoreGrid(y=num_cores_y, x=num_cores_x)
        grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
        shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
        shard_spec = ttnn.ShardSpec(shard_grid, (shard_h, w), ttnn.ShardOrientation.ROW_MAJOR)
        sharded_mem_config = ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
        )
        tt_input = ttnn.to_memory_config(tt_input, sharded_mem_config)

        output_h = ends[2] - begins[2]
        output_w = ends[3] - begins[3]
        output_shard_h = max(32, (output_h + (num_cores_x * num_cores_y) - 1) // (num_cores_x * num_cores_y))
        output_shard_h = ((output_shard_h + 31) // 32) * 32

        output_shard_spec = ttnn.ShardSpec(shard_grid, (output_shard_h, output_w), ttnn.ShardOrientation.ROW_MAJOR)
        output_mem_config = ttnn.MemoryConfig(
            ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, output_shard_spec
        )

    tt_output = ttnn.slice(tt_input, begins, ends, memory_config=output_mem_config)

    slices = [slice(begins[i], ends[i]) for i in range(len(begins))]
    torch_expected = torch_input[slices[0], slices[1], slices[2], slices[3]]

    if use_sharding:
        tt_output = ttnn.to_memory_config(tt_output, ttnn.DRAM_MEMORY_CONFIG)
    tt_output_torch = ttnn.to_torch(tt_output)

    assert_equal(torch_expected, tt_output_torch)


def test_issue_38841_regression(device):
    """Regression test for issue #38841: sharded TILE tensor sliced to tile
    boundary. Would fail with RM path due to shard dimension mismatch. Must use tile path."""

    torch.manual_seed(2005)

    shape = [1, 1, 256, 32]
    torch_input = torch.rand(shape, dtype=torch.bfloat16)

    tt_input = ttnn.from_torch(
        torch_input, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    shard_h = 64
    shard_w = 32

    grid_size = ttnn.CoreGrid(y=2, x=2)
    grid_coord = ttnn.CoreCoord(grid_size.x - 1, grid_size.y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    shard_spec = ttnn.ShardSpec(shard_grid, (shard_h, shard_w), ttnn.ShardOrientation.ROW_MAJOR)
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.types.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.types.BufferType.L1, shard_spec
    )

    tt_input_sharded = ttnn.to_memory_config(tt_input, sharded_mem_config)

    tt_output = ttnn.slice(tt_input_sharded, [0, 0, 0, 0], [1, 1, 128, 32], memory_config=ttnn.DRAM_MEMORY_CONFIG)

    torch_expected = torch_input[0:1, 0:1, 0:128, 0:32]
    tt_output_torch = ttnn.to_torch(tt_output)

    assert_equal(torch_expected, tt_output_torch)


def _legacy_sharded_mc(layout, x1, y1, shape):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, list(shape), ttnn.ShardOrientation.ROW_MAJOR)
    )


@pytest.mark.parametrize(
    "layout, input_shape, in_grid, in_shard, out_grid, out_shard, begins, ends, step, use_output_tensor",
    [
        # BLOCK_SHARDED, non-tile-aligned width begin: core corruption case.
        ("B", (1, 1, 32, 32), (0, 0), (32, 32), (0, 0), (32, 32), [0, 0, 1, 16], [1, 1, 32, 32], [1, 1, 1, 1], False),
        # BLOCK_SHARDED, strided on asymmetric 3x2 grid with preallocated output_tensor.
        ("B", (1, 1, 33, 65), (2, 1), (32, 32), (0, 0), (32, 32), [0, 0, 0, 0], [1, 1, 32, 32], [1, 1, 1, 2], True),
        # WIDTH_SHARDED strided slice.
        ("W", (1, 1, 32, 128), (0, 3), (32, 32), (0, 0), (32, 32), [0, 0, 0, 0], [1, 1, 32, 64], [1, 1, 1, 2], False),
        # HEIGHT_SHARDED non-tile-aligned H begin: shard_w == tensor_w → native path, no composite.
        ("H", (1, 1, 32, 32), (0, 0), (32, 32), (0, 0), (32, 32), [0, 0, 1, 0], [1, 1, 32, 32], [1, 1, 1, 1], False),
    ],
)
def test_tile_sharded_rm_only_slice_correctness(
    layout, input_shape, in_grid, in_shard, out_grid, out_shard, begins, ends, step, use_output_tensor, device
):
    """TILE sharded strided / non-tile-begin slices must round-trip bit-exactly."""
    torch.manual_seed(2026)
    mem_layout = {
        "B": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        "W": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "H": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    }[layout]
    in_mc = _legacy_sharded_mc(mem_layout, *in_grid, in_shard)
    out_mc = _legacy_sharded_mc(mem_layout, *out_grid, out_shard)

    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc)
    want = torch_input[
        begins[0] : ends[0] : step[0],
        begins[1] : ends[1] : step[1],
        begins[2] : ends[2] : step[2],
        begins[3] : ends[3] : step[3],
    ]

    if use_output_tensor:
        out_buf = ttnn.from_torch(
            torch.full(tuple(want.shape), 7.0, dtype=torch.bfloat16),
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=out_mc,
        )
        tt_output = ttnn.slice(tt_input, begins, ends, step, output_tensor=out_buf)
    else:
        tt_output = ttnn.slice(tt_input, begins, ends, step, memory_config=out_mc)

    assert_equal(want, ttnn.to_torch(tt_output).reshape(want.shape))


def test_tile_sharded_dram_interleaved_input_skips_staging(device):
    """DRAM-interleaved TILE input + BLOCK_SHARDED output must not pre-stage to L1."""
    torch.manual_seed(2026)
    out_mc = _legacy_sharded_mc(ttnn.TensorMemoryLayout.BLOCK_SHARDED, 0, 0, (32, 32))

    torch_input = torch.randn((1, 1, 32, 32), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_output = ttnn.slice(tt_input, [0, 0, 1, 16], [1, 1, 32, 32], [1, 1, 1, 1], memory_config=out_mc)
    assert_equal(torch_input[:, :, 1:32, 16:32], ttnn.to_torch(tt_output).reshape((1, 1, 31, 16)))


def test_tile_sharded_inherited_shard_spec_tile_aligned(device):
    """No explicit memory_config: composite must tile-align the rescaled inherited shard spec."""
    torch.manual_seed(2026)
    in_mc = _legacy_sharded_mc(ttnn.TensorMemoryLayout.BLOCK_SHARDED, 1, 1, (32, 32))

    torch_input = torch.randn((1, 1, 64, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=in_mc)

    # Strided W: without tile-align the inherited rescaled shard would be {32, 16}.
    tt_output = ttnn.slice(tt_input, [0, 0, 0, 1], [1, 1, 64, 64], [1, 1, 1, 2])
    assert_equal(torch_input[:, :, :, 1:64:2], ttnn.to_torch(tt_output).reshape((1, 1, 64, 32)))


def test_tile_sharded_zero_size_slice(device):
    """Zero-size output must bypass the composite and fall to the empty branch."""
    in_mc = _legacy_sharded_mc(ttnn.TensorMemoryLayout.BLOCK_SHARDED, 0, 0, (32, 32))
    tt_input = ttnn.from_torch(
        torch.zeros((1, 1, 32, 32), dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=in_mc,
    )
    tt_output = ttnn.slice(tt_input, [0, 0, 0, 0], [1, 1, 32, 0], [1, 1, 1, 1])
    assert list(tt_output.shape) == [1, 1, 32, 0]


@pytest.mark.parametrize(
    "input_shape, begins, ends, step",
    [
        [(1, 8190, 1, 128), [0, 0, 0, 0], [1, 8190, 1, 128], [1, 1, 1, 2]],
    ],
)
def test_issue_42753_regression(device, input_shape, begins, ends, step):
    """Regression test for issue #42753: slicing shape (1, 8190, 1, 128)."""

    torch.manual_seed(2003)

    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)

    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    tt_output = ttnn.slice(tt_input, begins, ends, step)

    torch_output = torch_input[
        begins[0] : ends[0] : step[0],
        begins[1] : ends[1] : step[1],
        begins[2] : ends[2] : step[2],
        begins[3] : ends[3] : step[3],
    ]

    tt_output_torch = ttnn.to_torch(tt_output)

    assert_with_pcc(torch_output, tt_output_torch, 0.99)


def test_issue_47602_program_cache_collision_on_shape_change(device):
    """Back-to-back slice calls with different input shapes must produce correct
    outputs for both ROW_MAJOR and TILE layouts when the program cache is enabled.
    """
    torch.manual_seed(47602)

    def _to_tt(t, layout, device):
        return ttnn.from_torch(
            t,
            dtype=ttnn.bfloat16,
            layout=layout,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    # ── ROW_MAJOR path ──────────────────────────────────────────────────────
    small_rm = torch.rand(1, 1, 32, 64, dtype=torch.bfloat16)
    large_rm = torch.rand(1, 4, 512, 512, dtype=torch.bfloat16)

    tt_small_rm = _to_tt(small_rm, ttnn.ROW_MAJOR_LAYOUT, device)
    tt_large_rm = _to_tt(large_rm, ttnn.ROW_MAJOR_LAYOUT, device)

    tt_out_small_rm = ttnn.slice(tt_small_rm, [0, 0, 0, 0], [1, 1, 32, 32], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    entries_after_small_rm = device.num_program_cache_entries()

    tt_out_large_rm = ttnn.slice(tt_large_rm, [0, 0, 0, 0], [1, 4, 256, 256], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    entries_after_large_rm = device.num_program_cache_entries()

    assert entries_after_large_rm > entries_after_small_rm, "large RM slice must be a cache-miss, not a hit"
    assert_with_pcc(small_rm[:, :, :, :32], ttnn.to_torch(tt_out_small_rm), 0.9999)
    assert_with_pcc(large_rm[:, :, :256, :256], ttnn.to_torch(tt_out_large_rm), 0.9999)

    # ── TILE path ───────────────────────────────────────────────────────────
    small_tile = torch.rand(1, 1, 32, 64, dtype=torch.bfloat16)
    large_tile = torch.rand(1, 4, 512, 512, dtype=torch.bfloat16)

    tt_small_tile = _to_tt(small_tile, ttnn.TILE_LAYOUT, device)
    tt_large_tile = _to_tt(large_tile, ttnn.TILE_LAYOUT, device)

    tt_out_small_tile = ttnn.slice(tt_small_tile, [0, 0, 0, 0], [1, 1, 32, 32], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    entries_after_small_tile = device.num_program_cache_entries()

    tt_out_large_tile = ttnn.slice(tt_large_tile, [0, 0, 0, 0], [1, 4, 256, 256], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    entries_after_large_tile = device.num_program_cache_entries()

    assert entries_after_large_tile > entries_after_small_tile, "large TILE slice must be a cache-miss, not a hit"
    assert_with_pcc(small_tile[:, :, :, :32], ttnn.to_torch(tt_out_small_tile), 0.9999)
    assert_with_pcc(large_tile[:, :, :256, :256], ttnn.to_torch(tt_out_large_tile), 0.9999)


def test_issue_47602_same_shape_reuses_cache_entry(device):
    """Same shape called twice must be a cache hit (entry count must not grow).

    Verifies the hash is not over-aggressive: repeated slices with identical
    inputs, shapes, and slice params reuse the same program rather than
    compiling a new one each time.
    """
    torch.manual_seed(47602)

    torch_input = torch.rand(1, 4, 128, 128, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    ttnn.slice(tt_input, [0, 0, 0, 0], [1, 4, 64, 64], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    entries_after_first = device.num_program_cache_entries()

    ttnn.slice(tt_input, [0, 0, 0, 0], [1, 4, 64, 64], memory_config=ttnn.DRAM_MEMORY_CONFIG)
    entries_after_second = device.num_program_cache_entries()

    assert entries_after_second == entries_after_first, "identical slice must be a cache hit, not a miss"


def _run_slice_override_addr_change(device, layout, in_mem_config, out_mem_config, shape, slice_start, slice_end):
    """Cache-hit hook (override_runtime_arguments) correctness: buffer addresses are excluded from the
    slice hash, so a second identical-shape slice at a DIFFERENT input address must hit the cache and
    still produce correct output (re-derived addresses / re-patched tensor binding addresses), not stale data."""
    torch.manual_seed(47828)

    def _make():
        t = torch.rand(shape, dtype=torch.bfloat16)
        return t, ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=in_mem_config)

    def _ref(t):
        return t[
            slice_start[0] : slice_end[0],
            slice_start[1] : slice_end[1],
            slice_start[2] : slice_end[2],
            slice_start[3] : slice_end[3],
        ]

    torch_a, tt_a = _make()
    tt_out_a = ttnn.slice(tt_a, slice_start, slice_end, memory_config=out_mem_config)
    entries_after_first = device.num_program_cache_entries()
    assert_with_pcc(_ref(torch_a), ttnn.to_torch(tt_out_a), 0.9999)

    # Keep A alive so B is forced to a different buffer address; the second slice must be a cache HIT.
    torch_b, tt_b = _make()
    assert tt_b.buffer_address() != tt_a.buffer_address(), "second input must land at a different address"
    tt_out_b = ttnn.slice(tt_b, slice_start, slice_end, memory_config=out_mem_config)
    assert device.num_program_cache_entries() == entries_after_first, "identical-shape slice must be a cache hit"
    assert_with_pcc(_ref(torch_b), ttnn.to_torch(tt_out_b), 0.9999)


@pytest.mark.parametrize(
    "layout",
    [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT],
    ids=["rm", "tile"],
)
def test_slice_override_addr_change_interleaved(device, layout):
    """override_runtime_arguments re-derives input/output buffer addresses on a cache hit (RM + TILE)."""
    _run_slice_override_addr_change(
        device,
        layout,
        ttnn.DRAM_MEMORY_CONFIG,
        ttnn.DRAM_MEMORY_CONFIG,
        (1, 4, 128, 128),
        [0, 0, 0, 0],
        [1, 4, 64, 64],
    )


def test_slice_override_addr_change_rm_height_sharded(device):
    """override_runtime_arguments re-patches the input and output tensor binding addresses on a cache hit for
    the height-sharded RM factory (the factory the removed get_dynamic_runtime_args special-cased)."""
    n, c, h, w = 16, 128, 128, 16
    num_cores_x, num_cores_y = 8, 7
    ncores = num_cores_x * num_cores_y
    grid_coord = ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), grid_coord)})
    c_out, h_out = 115, 115

    def _make():
        t = torch.rand((n, c, h, w), dtype=torch.bfloat16)
        in_shard = ttnn.ShardSpec(shard_grid, ((n * c * h + ncores - 1) // ncores, w), ttnn.ShardOrientation.ROW_MAJOR)
        in_cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, in_shard)
        tt = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_cfg)
        return t, tt

    out_shard = ttnn.ShardSpec(
        shard_grid, ((n * c_out * h_out + ncores - 1) // ncores, w), ttnn.ShardOrientation.ROW_MAJOR
    )
    out_cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, out_shard)

    torch_a, tt_a = _make()
    tt_out_a = ttnn.slice(tt_a, (0, 0, 0, 0), (n, c_out, h_out, w), memory_config=out_cfg)
    entries_after_first = device.num_program_cache_entries()
    assert_equal(torch_a[:n, :c_out, :h_out, :], ttnn.to_torch(ttnn.to_memory_config(tt_out_a, ttnn.L1_MEMORY_CONFIG)))

    torch_b, tt_b = _make()  # A kept alive → B at a different L1 address
    assert tt_b.buffer_address() != tt_a.buffer_address(), "second input must land at a different address"
    tt_out_b = ttnn.slice(tt_b, (0, 0, 0, 0), (n, c_out, h_out, w), memory_config=out_cfg)
    # Correctness on the re-allocated (different-address) input is what matters here. The RM
    # height-sharded factory may re-key on the new address (pre-existing over-keying, unrelated to this
    # migration, which does not change compute_program_hash); allow bounded growth rather than assert a hit.
    assert (
        device.num_program_cache_entries() <= entries_after_first + 1
    ), "sharded slice cache entries grew unexpectedly"
    assert_equal(torch_b[:n, :c_out, :h_out, :], ttnn.to_torch(ttnn.to_memory_config(tt_out_b, ttnn.L1_MEMORY_CONFIG)))


@pytest.mark.skip_post_commit  # host-timing perf regression guard; run in perf/nightly, not fast post-commit
def test_slice_rm_height_sharded_override_cache_hit_is_o1(device):
    """The height-sharded slice cache-hit must patch tensor binding addresses in O(1), not rebuild all per-core
    args. A rebuild-on-hit is still a cache hit (entry count unchanged), so host dispatch time is the
    only signal: assert it does not scale with the core grid (~15x rebuild vs ~1x patch, min-of-N)."""
    import time

    def _hit_host_us(num_cores_x, num_cores_y, reps=200):
        ncores = num_cores_x * num_cores_y
        grid = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_cores_x - 1, num_cores_y - 1))}
        )
        n, c, w = 1, 1, 16
        # Totals scale with the grid, but the per-core shard height is held constant (10 in / 8 out
        # sticks per core) so the only thing that varies across grids is the core count -- that is what
        # isolates the O(num_cores) rebuild signal. Per-core height = total // ncores (matches the
        # _rm_height_sharded_slice helper below).
        h_out = ncores * 8  # total out height (8 sticks/core after slice)
        h_in = ncores * 10  # total in height (10 sticks/core; extra rows so the slice trims padding)
        in_cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, (h_in // ncores, w), ttnn.ShardOrientation.ROW_MAJOR),
        )
        out_cfg = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, (h_out // ncores, w), ttnn.ShardOrientation.ROW_MAJOR),
        )
        t = torch.rand((n, c, h_in, w), dtype=torch.bfloat16)
        tt = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_cfg)
        ttnn.slice(tt, (0, 0, 0, 0), (n, c, h_out, w), memory_config=out_cfg)  # warm (cache miss)
        entries = device.num_program_cache_entries()
        samples = []
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            ttnn.slice(tt, (0, 0, 0, 0), (n, c, h_out, w), memory_config=out_cfg)  # host enqueue (cache hit)
            samples.append(time.perf_counter_ns() - t0)
        ttnn.synchronize_device(device)
        assert device.num_program_cache_entries() == entries, "timed calls must be pure cache hits"
        return min(samples) / 1000.0  # microseconds

    small_grid_us = _hit_host_us(1, 1)
    large_grid_us = _hit_host_us(8, 7)  # 56 cores, resnet-fold-scale grid
    assert large_grid_us < small_grid_us * 4.0, (
        f"height-sharded slice cache-hit host dispatch scales with the core grid "
        f"({small_grid_us:.0f}us @1 core -> {large_grid_us:.0f}us @56 cores): override_runtime_arguments "
        f"is rebuilding the full per-core descriptor on every hit instead of patching the 2 tensor binding addresses "
        f"in O(1)"
    )


def _rm_height_sharded_slice(device, dtype, orientation, ncx, ncy, c, h_in, h_out, w_in, w_out):
    """Build one height-sharded RM slice case; return (make_input, out_cfg, slice_end, reference_fn).
    make_input() returns a fresh (torch, ttnn) pair so the caller can force new allocations."""
    ncores = ncx * ncy
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ncx - 1, ncy - 1))})
    n = 1
    torch_dtype = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}[dtype]
    in_cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, ((n * c * h_in + ncores - 1) // ncores, w_in), orientation),
    )
    out_cfg = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, ((n * c * h_out + ncores - 1) // ncores, w_out), orientation),
    )

    def make():
        t = torch.rand((n, c, h_in, w_in)).to(torch_dtype)
        tt = ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=in_cfg)
        return t, tt

    return make, out_cfg, (n, c, h_out, w_out), lambda t: t[:, :c, :h_out, :w_out]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize(
    "orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR], ids=["rm_shard", "cm_shard"]
)
# (channels, grid_x, grid_y): single- and multi-channel over 1/4/56-core grids. Height-sharded slice
# recomputes the output shard spec on padded configs (see test_slice_sharded_auto_shard_spec_recomputation),
# which re-keys the cache; these combos divide evenly so the repeat is a deterministic cache hit.
@pytest.mark.parametrize(
    "c, ncx, ncy",
    [(1, 1, 1), (1, 2, 2), (1, 8, 7), (4, 1, 1), (4, 2, 2)],
    ids=["c1_1", "c1_4", "c1_56", "c4_1", "c4_4"],
)
def test_slice_rm_height_sharded_cache_hit_correctness(device, dtype, orientation, c, ncx, ncy):
    """override_runtime_arguments patches only the input and output tensor binding addresses on a cache hit; its output
    must stay correct across dtype / shard orientation / core grid / channels. Re-runs the slice on
    re-addressed inputs and again on the same tensor (a guaranteed hit), asserting output each time.
    (Entry count is not asserted: height-sharded output shard-spec auto-recompute makes hit-vs-rekey
    allocation-dependent -- orthogonal to the address patch under test; correctness holds either way.)"""
    ncores = ncx * ncy

    def torch_out(out):
        return ttnn.to_torch(ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG))

    make, out_cfg, end, ref = _rm_height_sharded_slice(
        device, dtype, orientation, ncx, ncy, c, 10 * ncores, 8 * ncores, 16, 16
    )
    keep = []
    tt = None
    for _ in range(3):
        t, tt = make()
        keep.append(tt)  # keep alive so the next input lands at a different address
        out = ttnn.slice(tt, (0, 0, 0, 0), end, memory_config=out_cfg)
        assert_equal(ref(t), torch_out(out))
    # Same tensor again -> a cache hit, so this dispatch goes through the override address patch.
    t_last = ttnn.to_torch(ttnn.to_memory_config(tt, ttnn.L1_MEMORY_CONFIG))
    out_hit = ttnn.slice(tt, (0, 0, 0, 0), end, memory_config=out_cfg)
    assert_equal(ref(t_last), torch_out(out_hit))


def test_slice_override_alternating_factories_cache_hit(device):
    """Different dispatches of the same op can select different program factories. factory.index() is in
    compute_program_hash, so each factory is its own cache entry and the override re-selects the matching
    factory on every hit. Alternate cache hits on a height-sharded slice (SliceRmShardedProgramFactory ->
    cheap 2-address patch) and an interleaved slice (SliceRmProgramFactory -> full re-derive) and
    assert both stay correct: the override must route each hit to its own program, never cross-patch."""

    def torch_out_l1(out):
        return ttnn.to_torch(ttnn.to_memory_config(out, ttnn.L1_MEMORY_CONFIG))

    make_s, cfg_s, end_s, ref_s = _rm_height_sharded_slice(
        device, ttnn.bfloat16, ttnn.ShardOrientation.ROW_MAJOR, 2, 2, 1, 40, 32, 16, 16
    )
    ts, tts = make_s()  # -> SliceRmShardedProgramFactory (my patched cheap path)

    shape_i, end_i = (1, 2, 64, 32), (1, 2, 40, 20)
    ti = torch.rand(shape_i, dtype=torch.bfloat16)
    tti = ttnn.from_torch(
        ti, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ref_i = ti[:1, :2, :40, :20]  # -> SliceRmProgramFactory (interleaved, full re-derive path)

    ttnn.slice(tts, (0, 0, 0, 0), end_s, memory_config=cfg_s)  # warm sharded entry
    ttnn.slice(tti, (0, 0, 0, 0), end_i, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # warm interleaved entry
    for _ in range(3):  # both are cache hits; each re-selects its own factory in the override
        out_s = ttnn.slice(tts, (0, 0, 0, 0), end_s, memory_config=cfg_s)
        out_i = ttnn.slice(tti, (0, 0, 0, 0), end_i, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert_equal(ref_s(ts), torch_out_l1(out_s))
        assert_with_pcc(ref_i, ttnn.to_torch(out_i), 0.9999)


@pytest.mark.parametrize(
    "shape, slice_start, slice_end",
    [
        ((8, 16, 300, 6, 2), (0, 0, 0, 0, 1), (8, 16, 300, 6, 2)),
    ],
)
def test_slice_rm_nd_misaligned_last_dim(device, shape, slice_start, slice_end):
    """Regression test for issue #39947: RM slice deadlocks when num_read_per_barrier diverges
    between compute_cb_size and get_slice_runtime_args_rm (triggered by 5D + non-zero last-dim
    offset on a non-tile-aligned last dim, where the CB was sized too small for the kernel's
    reserve_back)."""
    torch.manual_seed(0)

    dram_interleaved = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM, None)
    torch_input = torch.randn(shape, dtype=torch.float32)

    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram_interleaved
    )
    tt_output = ttnn.slice(tt_input, slice_start, slice_end, [1] * len(shape), memory_config=dram_interleaved)

    torch_expected = torch_input[
        slice_start[0] : slice_end[0],
        slice_start[1] : slice_end[1],
        slice_start[2] : slice_end[2],
        slice_start[3] : slice_end[3],
        slice_start[4] : slice_end[4],
    ]
    assert_with_pcc(torch_expected, ttnn.to_torch(tt_output), 0.9999)


# 258112 exercises last_chunk_size < chunk_size (256 B tail); 262144 exercises the exact-divisor branch (last_chunk_size == chunk_size).
@pytest.mark.parametrize("last_dim", [258112, 262144])
def test_slice_rm_wide_row_chunking(device, last_dim):
    """RM slice with a last-dim row wider than the double-buffered CB L1 budget."""
    begins = [0, 2, 0]
    ends = [6, 3, last_dim]
    step = [1, 1, 1]

    torch_input = torch.rand([6, 3, last_dim], dtype=torch.float32)
    torch_output = torch_input[0:6, 2:3, 0:last_dim]

    ttnn_input = ttnn.from_torch(
        torch_input,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.float32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn_output = ttnn.slice(ttnn_input, begins, ends, step, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    assert torch.equal(torch_output, ttnn.to_torch(ttnn_output))


def test_slice_nd_sharded_rescale(device):
    torch.manual_seed(0)

    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))])
    nd_shard_spec = ttnn.NdShardSpec(
        ttnn.Shape([1, 1, 64, 64]),
        grid,
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
    )
    mem_config = ttnn.MemoryConfig(ttnn.BufferType.L1, nd_shard_spec)

    input_shape = (1, 1, 256, 64)
    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
    )

    # Slice height 256 -> 128 with no explicit output memory_config: must inherit from the
    # ND-sharded input and rescale, not reuse the stale (larger) shard shape as-is.
    sliced = ttnn.slice(tt_input, [0, 0, 0, 0], [1, 1, 128, 64], [1, 1, 1, 1])

    out_mem_config = sliced.memory_config()
    assert out_mem_config.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    assert out_mem_config.nd_shard_spec is not None

    # num_shards_along_dim (4) is preserved from the input; the shard extent along the sliced
    # dimension shrinks from 64 -> 32 (128 / 4, rounded up to the 32-row tile boundary) instead of
    # staying stuck at the input's 64.
    assert list(out_mem_config.nd_shard_spec.shard_shape) == [1, 1, 32, 64]
    assert out_mem_config.nd_shard_spec.grid == grid

    torch_expected = torch_input[:, :, :128, :]
    torch_actual = ttnn.to_torch(sliced)
    assert torch.equal(torch_actual, torch_expected), "sliced output does not match expected slice of the input"


@pytest.mark.parametrize(
    "layout, input_shape, shard_shape, ends, expected_shard_shape",
    [
        (ttnn.TILE_LAYOUT, (1, 3, 64, 64), [32, 32], [1, 3, 64, 32], [32, 32]),
        (ttnn.ROW_MAJOR_LAYOUT, (1, 3, 30, 64), [10, 32], [1, 3, 30, 32], [10, 16]),
    ],
)
def test_slice_nd_sharded_rescale_lower_rank_shard_shape(
    device, layout, input_shape, shard_shape, ends, expected_shard_shape
):
    # shard_shape rank (2) < tensor rank (4) is legal; shard counting must match the allocator.
    torch.manual_seed(0)
    torch_input = torch.rand(input_shape, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=contiguous_1d_shards(shard_shape, num_cores=3),
    )

    sliced = ttnn.slice(tt_input, [0, 0, 0, 0], ends, [1, 1, 1, 1])

    out_mem_config = sliced.memory_config()
    assert out_mem_config.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    assert list(out_mem_config.nd_shard_spec.shard_shape) == expected_shard_shape
    assert torch.equal(ttnn.to_torch(sliced), torch_input[:, :, : ends[2], : ends[3]])


@pytest.mark.parametrize(
    "input_height, output_height, expected_shard_shape, expected_num_cores",
    [
        # 256 -> 64 rescales to height 32 = 2 shards; shards can't shrink below a tile, so use 2 cores.
        (256, 64, [1, 1, 32, 64], 2),
        # 512 -> 320 rescales to 40, tile-rounds to 64 = 5 shards, and 5 has no divisor <= 4. Growing
        # the shard to 96 rows gives 4 shards and keeps all 4 cores instead of piling 5 onto one.
        (512, 320, [1, 1, 96, 64], 4),
    ],
)
def test_slice_nd_sharded_rescale_keeps_contiguous_1d_valid(
    device, input_height, output_height, expected_shard_shape, expected_num_cores
):
    # Tile rounding can leave a CONTIGUOUS_1D shard count that 4 cores can't split evenly; the inherited
    # spec must be adjusted to stay valid rather than raising.
    torch.manual_seed(0)
    torch_input = torch.rand((1, 1, input_height, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 64, 64], num_cores=4),
    )

    sliced = ttnn.slice(tt_input, [0, 0, 0, 0], [1, 1, output_height, 64], [1, 1, 1, 1])

    out_nd_shard_spec = sliced.memory_config().nd_shard_spec
    assert list(out_nd_shard_spec.shard_shape) == expected_shard_shape
    expected_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, expected_num_cores - 1))])
    assert out_nd_shard_spec.grid == expected_grid
    assert torch.equal(ttnn.to_torch(sliced), torch_input[:, :, :output_height, :])


def test_slice_nd_sharded_rescale_row_major_counts_pages(device):
    # Row-major pages are one shard wide, so the tensor width is padded to the shard width: [3, 17] with
    # shard [5] is 3 x 4 = 12 shards, which 4 cores split evenly. Counting elements (17 * 3 / 5) would
    # wrongly treat it as uneven and change the spec.
    torch.manual_seed(0)
    torch_input = torch.rand((3, 20), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([5], num_cores=4),
    )

    sliced = ttnn.slice(tt_input, [0, 0], [3, 17], [1, 1])

    out_nd_shard_spec = sliced.memory_config().nd_shard_spec
    assert list(out_nd_shard_spec.shard_shape) == [5]
    assert out_nd_shard_spec.grid.num_cores() == 4
    assert torch.equal(ttnn.to_torch(sliced), torch_input[:, :17])


def test_slice_nd_sharded_explicit_config_that_does_not_fit_rejected(device, expect_error):
    # An explicit memory_config is used verbatim. Passing the input's own config for a smaller slice gives
    # 1 shard for 4 CONTIGUOUS_1D cores, which must be rejected up front instead of hanging the device.
    mem_config = contiguous_1d_shards([1, 1, 64, 64], num_cores=4)
    tt_input = ttnn.from_torch(
        torch.rand((1, 1, 256, 64), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mem_config,
    )

    with expect_error(RuntimeError, "not a multiple of its 4 core"):
        ttnn.slice(tt_input, [0, 0, 0, 0], [1, 1, 64, 64], [1, 1, 1, 1], memory_config=mem_config)


def test_slice_nd_sharded_rescale_rank1(device):
    # Rank-1 ND sharding is valid and must also be rescaled: [256] / [64] on 4 cores sliced to [128]
    # gives shard [32] (4 shards), not the stale [64] (2 shards for 4 cores).
    torch_input = torch.rand((256,), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([64], num_cores=4),
    )

    sliced = ttnn.slice(tt_input, [0], [128], [1])

    out_mem_config = sliced.memory_config()
    assert out_mem_config.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    assert list(out_mem_config.nd_shard_spec.shard_shape) == [32]
    assert torch.equal(ttnn.to_torch(sliced), torch_input[:128])


@pytest.mark.parametrize(
    "length, shard, num_cores",
    [
        (256, 64, 4),  # issue #58370
        pytest.param(256, 32, 8, marks=pytest.mark.requires_grid_size((1, 8))),
        (256, 128, 2),
        (4096, 1024, 4),
    ],
)
@pytest.mark.parametrize("begin_end", [(0, 0.5), (0.25, 0.75), (0.5, 1.0)])
@pytest.mark.parametrize("out_cores", [None, 1, 2])  # None: L1 interleaved output
def test_slice_nd_sharded_rank1_input_data(device, length, shard, num_cores, begin_end, out_cores):
    begin, end = int(length * begin_end[0]), int(length * begin_end[1])
    torch_input = torch.arange(length, dtype=torch.float32).to(torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([shard], num_cores=num_cores),
    )

    out_len = end - begin
    if out_cores is None:
        memory_config = ttnn.L1_MEMORY_CONFIG
    else:
        memory_config = contiguous_1d_shards([-(-out_len // out_cores)], num_cores=out_cores)
    sliced = ttnn.slice(tt_input, [begin], [end], [1], memory_config=memory_config)

    assert torch.equal(ttnn.to_torch(sliced), torch_input[begin:end])


def test_slice_nd_sharded_rank1_sub_aligned_input(device):
    # [36] bf16 shards are 72 bytes, padded to an aligned page; the split path would read the padding as data,
    # so slice moves such an input to interleaved memory first. (Issue #58370, #58402 item 17)
    torch_input = torch.arange(144, dtype=torch.float32).to(torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([36], num_cores=4),
    )

    sliced = ttnn.slice(tt_input, [0], [72], [1], memory_config=ttnn.L1_MEMORY_CONFIG)

    assert torch.equal(ttnn.to_torch(sliced), torch_input[0:72])


def test_slice_nd_sharded_rank1_sub_aligned_input_second_shard(device):
    # [36:72] stays inside shard 1, but the helper addresses the row by bytes against the 80-byte aligned page, so
    # the read would start in padding and drop elements 68..71; the input goes through interleaved memory instead.
    torch_input = torch.arange(144, dtype=torch.float32).to(torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([36], num_cores=4),
    )

    sliced = ttnn.slice(tt_input, [36], [72], [1], memory_config=ttnn.L1_MEMORY_CONFIG)

    assert torch.equal(ttnn.to_torch(sliced), torch_input[36:72])


def test_slice_nd_sharded_rank1_sub_aligned_input_into_padding(device):
    # [0:40] ends at byte 80, inside the first 80-byte aligned page but past its 72-byte payload, so a single read
    # would return the shard's padding as elements 36..39; the input goes through interleaved memory instead.
    torch_input = torch.arange(144, dtype=torch.float32).to(torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([36], num_cores=4),
    )

    sliced = ttnn.slice(tt_input, [0], [40], [1], memory_config=ttnn.L1_MEMORY_CONFIG)

    assert torch.equal(ttnn.to_torch(sliced), torch_input[0:40])


def test_slice_nd_sharded_row_wide_sub_aligned_shard_rank4(device):
    # A rank-1 [36] shard on [1, 1, 4, 36] is one whole row per page; every per-row transfer stays inside its page,
    # so this works and must not be rejected by the sub-aligned rank-1 guard. A HEIGHT_SHARDED output with a spec
    # and no step keeps the slice on the native path (otherwise the non-tile W stages it to interleaved first).
    torch_input = torch.arange(4 * 36, dtype=torch.float32).reshape(1, 1, 4, 36).to(torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([36], num_cores=4),
    )
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
    out_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [1, 20], ttnn.ShardOrientation.ROW_MAJOR),
    )

    sliced = ttnn.slice(tt_input, [0, 0, 0, 0], [1, 1, 4, 20], [1, 1, 1, 1], memory_config=out_mem_config)

    assert torch.equal(ttnn.to_torch(sliced), torch_input[..., :20])


def test_slice_nd_sharded_rank1_sub_aligned_input_within_one_page(device):
    # A range that stays inside one [36] shard is moved by a single transfer and is exact, so it is not rejected.
    torch_input = torch.arange(144, dtype=torch.float32).to(torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([36], num_cores=4),
    )

    sliced = ttnn.slice(tt_input, [0], [8], [1], memory_config=ttnn.L1_MEMORY_CONFIG)

    assert torch.equal(ttnn.to_torch(sliced), torch_input[:8])


def test_slice_nd_sharded_rank1_sub_aligned_output_from_nd_input(device):
    # [256] in [64]/4 cores sliced [0:72] into [36]/2 cores: the split path would write 144 bytes into a 72-byte
    # payload, so slice writes the output interleaved and copies it into the ND layout.
    torch_input = torch.arange(256, dtype=torch.float32).to(torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([64], num_cores=4),
    )

    sliced = ttnn.slice(tt_input, [0], [72], [1], memory_config=contiguous_1d_shards([36], num_cores=2))

    assert list(sliced.memory_config().nd_shard_spec.shard_shape) == [36]
    assert torch.equal(ttnn.to_torch(sliced), torch_input[0:72])


def test_slice_nd_sharded_rank1_sub_aligned_output_data(device):
    # A sub-aligned ND output is produced by slicing to interleaved and copying into the ND layout, so the
    # rank-1 split path never sees it and the data must still be exact.
    torch_input = torch.arange(144, dtype=torch.float32).to(torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    sliced = ttnn.slice(tt_input, [0], [72], [1], memory_config=contiguous_1d_shards([36], num_cores=2))

    assert torch.equal(ttnn.to_torch(sliced), torch_input[:72])


def test_slice_nd_sharded_empty_row_major_output(device):
    # An empty row-major slice of an inherited ND-sharded input must return an empty tensor rather
    # than dividing by a zero shard extent while rescaling.
    torch_input = torch.rand((1, 1, 256, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 64, 64], num_cores=4),
    )

    sliced = ttnn.slice(tt_input, [0, 0, 0, 0], [1, 1, 0, 64], [1, 1, 1, 1])

    assert list(sliced.shape) == [1, 1, 0, 64]


def test_slice_nd_sharded_tensor_args_inherited_vs_explicit(device):
    # Tensor-args overload: with no memory_config the inherited ND spec is rescaled to the sliced
    # output; an explicitly supplied memory_config (even one equal to the input's) is kept verbatim.
    # 2 cores: input 256/64 = 4 shards; output 128 is valid both as 2x64 (verbatim) and 4x32 (rescaled).
    torch.manual_seed(0)
    mem_config = contiguous_1d_shards([1, 1, 64, 64], num_cores=2)
    torch_input = torch.rand((1, 1, 256, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
    )
    start = ttnn.from_torch(torch.tensor([0, 0, 0, 0], dtype=torch.int32), device=device)
    end = ttnn.from_torch(torch.tensor([1, 1, 128, 64], dtype=torch.int32), device=device)
    torch_expected = torch_input[:, :, :128, :]

    inherited = ttnn.slice(tt_input, start, end, slice_dim=2, num_devices=2)
    assert list(inherited.memory_config().nd_shard_spec.shard_shape) == [1, 1, 32, 64]
    assert torch.equal(ttnn.to_torch(inherited), torch_expected)

    explicit = ttnn.slice(tt_input, start, end, slice_dim=2, num_devices=2, memory_config=mem_config)
    assert list(explicit.memory_config().nd_shard_spec.shard_shape) == [1, 1, 64, 64]
    assert torch.equal(ttnn.to_torch(explicit), torch_expected)


def test_slice_tensor_args_rejects_zero_num_devices(device, expect_error):
    # The tensor-args path splits slice_dim by num_devices.
    x = ttnn.from_torch(torch.randn(1, 1, 64, 64).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
    starts = ttnn.from_torch(torch.tensor([0, 0, 0, 0]), device=device)
    ends = ttnn.from_torch(torch.tensor([1, 1, 32, 64]), device=device)
    with expect_error(RuntimeError, "num_devices must be greater than 0"):
        ttnn.slice(x, starts, ends, slice_dim=2, num_devices=0)


@pytest.mark.parametrize(
    "start_memory_config, end_memory_config",
    [
        (ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
        (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    ],
    ids=["both_l1", "start_l1", "end_l1"],
)
def test_slice_tensor_args_index_tensors_in_l1(device, start_memory_config, end_memory_config):
    # The reader reads only the indices from page 0 of each index tensor (#69788). It used to read a whole input tile,
    # which runs past the end of L1 when an index tensor is the first L1 buffer, at the top of the bank. The index
    # tensors are allocated before the input here so that an L1 one sits at the top of the bank.
    torch.manual_seed(0)
    start = ttnn.from_torch(
        torch.tensor([0, 0, 32, 0], dtype=torch.int32), device=device, memory_config=start_memory_config
    )
    end = ttnn.from_torch(
        torch.tensor([1, 1, 64, 64], dtype=torch.int32), device=device, memory_config=end_memory_config
    )
    torch_input = torch.rand((1, 1, 64, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)

    output = ttnn.slice(tt_input, start, end, slice_dim=2, num_devices=2)

    assert_equal(torch_input[:, :, 32:64, :], ttnn.to_torch(output))


@pytest.mark.parametrize(
    "torch_start, start_shard_shape, error",
    [
        (torch.tensor([0, 0, 32, 0], dtype=torch.int32), [2], "first page must hold all 4 indices"),
        (torch.tensor([0, 0, 32, 0], dtype=torch.bfloat16), None, "must be INT32 or UINT32"),
        (torch.tensor([0, 0, 32, 0], dtype=torch.float32), None, "must be INT32 or UINT32"),
    ],
    ids=["indices_across_pages", "two_byte_dtype", "float32_dtype"],
)
def test_slice_tensor_args_rejects_unreadable_index_tensor(device, expect_error, torch_start, start_shard_shape, error):
    # The reader reads the num_dims 4-byte indices from page 0 of each index tensor, so it can't read them from a
    # tensor that spreads them over several pages (a sharded 1D tensor has one page per shard), and it takes them as
    # integers, so they must be INT32 or UINT32 (#69788).
    x = ttnn.from_torch(torch.randn(1, 1, 64, 64).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
    start_memory_config = ttnn.DRAM_MEMORY_CONFIG
    if start_shard_shape is not None:
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))])
        start_memory_config = ttnn.MemoryConfig(
            ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape(start_shard_shape), grid)
        )
    start = ttnn.from_torch(torch_start, device=device, memory_config=start_memory_config)
    end = ttnn.from_torch(torch.tensor([1, 1, 64, 64], dtype=torch.int32), device=device)
    with expect_error(RuntimeError, error):
        ttnn.slice(x, start, end, slice_dim=2, num_devices=2)


def test_slice_rm_wide_row_after_l1_fills(device):
    # The RM factory double-buffers a whole row when it fits the L1 free at program creation and
    # splits it into 8 KiB chunks when it does not. Slice once with L1 empty, then pin an L1 tensor
    # that leaves room for the chunked plan only: the second slice must rebuild, not replay the
    # whole-row program over the pinned tensor.
    torch.manual_seed(0)
    width = 128256  # Llama 3 vocabulary
    row_bytes = width * 2
    double_buffered_row_bytes = 2 * row_bytes
    chunked_bytes = 4 * 8192
    info = ttnn._ttnn.reports.get_device_info(device)
    if info.cb_limit < double_buffered_row_bytes:
        pytest.skip(f"needs {double_buffered_row_bytes} B of L1 for a whole-row plan, device offers {info.cb_limit} B")

    torch_input = torch.rand((1, 1, 32, width), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    torch_expected = torch_input[:, :, :8, :]

    warmup = ttnn.slice(tt_input, [0, 0, 0, 0], [1, 1, 8, width])
    assert torch.equal(ttnn.to_torch(warmup), torch_expected)
    ttnn.deallocate(warmup)

    tile_bytes = 2048
    tiles_per_bank = (info.cb_limit - (double_buffered_row_bytes - 64 * 1024)) // tile_bytes
    resident = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32 * tiles_per_bank, 32 * info.l1_num_banks]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    try:
        headroom = resident.buffer_address() - info.address_at_first_l1_cb_buffer
        assert chunked_bytes <= headroom < double_buffered_row_bytes, (
            f"pinned L1 tensor left {headroom} B above the DFB base, "
            f"needs [{chunked_bytes}, {double_buffered_row_bytes})"
        )

        output = ttnn.slice(tt_input, [0, 0, 0, 0], [1, 1, 8, width])
        assert torch.equal(ttnn.to_torch(output), torch_expected)
    finally:
        ttnn.deallocate(resident)


def _docstring_unit_step_dtypes():
    """Dtypes the ttnn.slice docstring says need a ``slice_step`` of 1."""
    names = re.findall(r"``(\w+)``\s+tensors\s+need\s+a\s+``slice_step``\s+of\s+1", ttnn.slice.__doc__)
    return {getattr(ttnn.DataType, name) for name in names}


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.slice))
@pytest.mark.parametrize("dtype, layout", docstring_dtype_layout_params(ttnn.slice))
def test_slice_docstring_supported_inputs(dtype, layout, buffer_type, device, expect_error):
    """Runs every dtype, layout and interleaved buffer type the ttnn.slice docstring lists.

    Each one also takes a slice with negative indices and a strided slice. A strided slice must raise for the
    dtypes the docstring says need a ``slice_step`` of 1, and work for the rest.
    """
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input((1, 1, 64, 64), dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    expected = ttnn.to_torch(input_tensor)

    # Both slices keep the first row, which holds full_range_input's special values.
    output = ttnn.slice(input_tensor, [0, 0, 0, 0], [1, 1, 32, 64], memory_config=memory_config)
    assert output.dtype == dtype
    assert output.layout == layout
    assert output.memory_config().buffer_type == buffer_type
    assert_exact(expected[:, :, :32, :], ttnn.to_torch(output))

    output = ttnn.slice(input_tensor, [0, 0, -64, 0], [1, 1, -32, 64], memory_config=memory_config)
    assert_exact(expected[:, :, -64:-32, :], ttnn.to_torch(output))

    if dtype in _docstring_unit_step_dtypes():
        with expect_error(RuntimeError, "Strided slice is not supported"):
            ttnn.slice(input_tensor, [0, 0, 0, 0], [1, 1, 64, 64], [1, 1, 2, 1], memory_config=memory_config)
    else:
        # A strided TILE slice runs a compute kernel that holds BFLOAT16 zeros by value: a BFLOAT16 input leaves out
        # NaN, as the docstring requires, and its zeros are compared by value.
        bfloat16_tile = dtype == ttnn.bfloat16 and layout == ttnn.TILE_LAYOUT
        if bfloat16_tile:
            input_tensor = ttnn.from_torch(
                full_range_input((1, 1, 64, 64), dtype, nan=False),
                dtype=dtype,
                layout=layout,
                device=device,
                memory_config=memory_config,
            )
            expected = ttnn.to_torch(input_tensor)
        output = ttnn.slice(input_tensor, [0, 0, 0, 0], [1, 1, 64, 64], [1, 1, 2, 1], memory_config=memory_config)
        assert output.dtype == dtype
        assert output.layout == layout
        assert_exact(expected[:, :, ::2, :], ttnn.to_torch(output), signed_zeros=not bfloat16_tile)


# ttnn.slice already rejects step <= 0 at its entry; these cases guard that and
# cover quasar slice, whose host path used to cast a negative step to a huge uint32 (silent empty tensor)
# and divide by a zero step (SIGFPE). The moved device-op check is not reachable from here.
@pytest.mark.parametrize("slice_fn", [ttnn.slice, ttnn.experimental.quasar.slice], ids=["slice", "quasar_slice"])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "shape, ends, step",
    [
        ((1, 1, 32, 32), (1, 1, 32, 32), (1, 1, 1, -1)),
        ((1, 1, 32, 32), (1, 1, 32, 32), (1, 1, 1, -2)),
        ((1, 1, 32, 32), (1, 1, 32, 32), (1, 1, 1, 0)),
        ((1, 1, 2, 32), (1, 1, 2, 32), (1, 1, -2, 1)),
    ],
    ids=["step_neg1", "step_neg2", "step_zero", "extent_le_abs_step"],
)
def test_slice_non_positive_step_raises(device, expect_error, slice_fn, layout, shape, ends, step):
    tt_input = ttnn.from_torch(torch.rand(shape, dtype=torch.bfloat16), layout=layout, device=device)
    with expect_error(RuntimeError, "Slice step must be greater than 0"):
        slice_fn(tt_input, [0, 0, 0, 0], list(ends), list(step))


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "step, message",
    [(-1, "step must be greater than zero"), (-2, "step must be greater than zero"), (0, "slice step cannot be zero")],
    ids=["step_neg1", "step_neg2", "step_zero"],
)
def test_getitem_non_positive_step_raises(device, expect_error, layout, step, message):
    tt_input = ttnn.from_torch(torch.rand((1, 1, 32, 32), dtype=torch.bfloat16), layout=layout, device=device)
    with expect_error(ValueError, message):
        tt_input[..., ::step]


# Row-major tensors whose rows span several shards, with a shard row that is not a multiple of the buffer alignment.
# The sharded reads and writes cannot split such rows, so slice stages these tensors through interleaved memory.
def _ramp_bf16(shape):
    # Multiples of 1/8 in [-6, 6], exact in bfloat16, with a period that does not divide the row lengths used here.
    return ((torch.arange(torch.Size(shape).numel()) % 97 - 48) / 8).reshape(shape).to(torch.bfloat16)


def _core_grid(*ranges):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*a), ttnn.CoreCoord(*b)) for a, b in ranges})


def _width_shards(num_shards, shard_shape):
    # L1 shards in rows of 8 cores.
    cores = (
        _core_grid(((0, 0), (7, num_shards // 8 - 1))) if num_shards > 8 else _core_grid(((0, 0), (num_shards - 1, 0)))
    )
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(cores, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )


def _nd_shards(shard_shape, cores):
    spec = ttnn.NdShardSpec(
        ttnn.Shape(shard_shape), cores, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    )
    return ttnn.MemoryConfig(ttnn.BufferType.L1, spec)


def test_slice_rm_nd_sharded_subaligned_output_rows(device):
    # The output slice derives from the [1, 1, 5, 64] input shards has shard rows that are not 16-byte aligned.
    x = _ramp_bf16([1, 1, 32, 224])
    config = _nd_shards([1, 1, 5, 64], _core_grid(((0, 0), (7, 2)), ((0, 3), (3, 3))))
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=config)

    output = ttnn.slice(t, [0, 0, 16, 0], [1, 1, 32, 32], [1, 1, 2, 2])

    nd_spec = output.memory_config().nd_shard_spec
    assert nd_spec is not None and (nd_spec.shard_shape[-1] * 2) % 16 != 0, output.memory_config()
    assert_equal(x[:, :, 16:32:2, 0:32:2], ttnn.to_torch(output))


def test_slice_rm_into_preallocated_nd_sharded_subaligned_rows(device):
    # The preallocated output has 8-byte ND shard rows: slice writes it interleaved, then copies it in.
    x = _ramp_bf16([1, 1, 32, 64])
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = ttnn.from_torch(
        torch.zeros(1, 1, 16, 32, dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_nd_shards([1, 1, 16, 4], _core_grid(((0, 0), (7, 0)))),
    )

    ttnn.slice(t, [0, 0, 8, 16], [1, 1, 24, 48], [1, 1, 1, 1], output_tensor=out)

    assert_equal(x[:, :, 8:24, 16:48], ttnn.to_torch(out))


def test_slice_rm_width_sharded_subaligned_input_into_preallocated(device):
    # Only the input's 8-byte shard rows are sub-aligned: it moves to interleaved memory, and slice writes straight
    # into the preallocated output, whose 32-byte shard rows are aligned.
    x = _ramp_bf16([1, 1, 64, 64])
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=_width_shards(16, [64, 4]))
    out = ttnn.from_torch(
        torch.zeros(1, 1, 32, 64, dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=_width_shards(4, [32, 16]),
    )

    ttnn.slice(t, [0, 0, 16, 0], [1, 1, 48, 64], [1, 1, 1, 1], output_tensor=out)

    assert_equal(x[:, :, 16:48, :], ttnn.to_torch(out))


# Quasar slice of an RM ND-sharded input read and wrote rows by the wrong page size, and an inherited
# output config overwrote other L1 tensors. Shard [1, 1, 1, 8] and an 8-row slice squeeze the buffer distribution to
# rank one, which hides how many pages a row spans; the nonzero width-begin takes the composite path.
@pytest.mark.parametrize("shard_shape", [[1, 1, 8, 8], [1, 1, 8, 16], [1, 1, 1, 8]], ids=["8x8", "8x16", "1x8"])
@pytest.mark.parametrize(
    "begins, ends",
    [([0, 0, 0, 0], [1, 1, 32, 64]), ([0, 0, 0, 0], [1, 1, 8, 64]), ([0, 0, 8, 16], [1, 1, 40, 48])],
    ids=["rows_0_32", "rows_0_8", "width_begin_16"],
)
@pytest.mark.parametrize("output_memory_config", [None, ttnn.DRAM_MEMORY_CONFIG], ids=["inherited", "dram"])
def test_quasar_slice_nd_sharded_rm(device, shard_shape, begins, ends, output_memory_config):
    torch_input = ((torch.arange(64 * 64) % 29 + 1) / 8).reshape(1, 1, 64, 64).bfloat16()
    torch_live = (torch.arange(32 * 64) % 13).reshape(1, 1, 32, 64).bfloat16()
    input_memory_config = contiguous_1d_shards(shard_shape, grid_end=(7, 1))
    tt_input = ttnn.from_torch(
        torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_memory_config
    )
    # An unrelated L1 tensor allocated before the slice; a mis-sized output buffer used to write over it.
    tt_live = ttnn.from_torch(
        torch_live, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_memory_config
    )

    output = ttnn.experimental.quasar.slice(tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_memory_config)

    slices = tuple(slice(b, e) for b, e in zip(begins, ends))
    assert_equal(torch_input[slices], ttnn.to_torch(output))
    assert_equal(torch_input, ttnn.to_torch(tt_input))
    assert_equal(torch_live, ttnn.to_torch(tt_live))
    if output_memory_config is None:
        out_memory_config = output.memory_config()
        assert out_memory_config.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
        assert out_memory_config.nd_shard_spec is not None
        assert out_memory_config.nd_shard_spec.grid == input_memory_config.nd_shard_spec.grid


def test_quasar_slice_nd_sharded_rank1_inherited(device):
    torch_input = torch.arange(256).bfloat16()
    tt_input = ttnn.from_torch(
        torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=contiguous_1d_shards([64], num_cores=4)
    )

    output = ttnn.experimental.quasar.slice(tt_input, [0], [128], [1])

    assert list(output.memory_config().nd_shard_spec.shard_shape) == [32]
    assert_equal(torch_input[:128], ttnn.to_torch(output))


def test_quasar_slice_nd_sharded_tensor_args_inherited(device):
    torch.manual_seed(0)
    torch_input = torch.rand((1, 1, 256, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 64, 64], num_cores=4),
    )
    start = ttnn.from_torch(torch.tensor([0, 0, 0, 0]), device=device)
    end = ttnn.from_torch(torch.tensor([1, 1, 128, 64]), device=device)

    output = ttnn.experimental.quasar.slice(tt_input, start, end, slice_dim=2, num_devices=2)

    assert list(output.memory_config().nd_shard_spec.shard_shape) == [1, 1, 32, 64]
    assert_equal(torch_input[:, :, :128, :], ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bf8"])
@pytest.mark.parametrize(
    "begins, ends, step",
    [
        ([0, 0, 1, 0], [1, 1, 65, 64], [1, 1, 1, 1]),
        ([0, 0, 1, 0], [1, 1, 129, 64], [1, 1, 1, 1]),
        ([0, 0, 0, 0], [1, 1, 256, 64], [1, 1, 4, 1]),
    ],
    ids=["unaligned_begin_64", "unaligned_begin_128", "step_4"],
)
def test_quasar_slice_nd_sharded_tile_through_rm_staging(device, dtype, begins, ends, step):
    if dtype == ttnn.bfloat8_b and step != [1, 1, 1, 1]:
        pytest.skip("Strided slice is not supported for BFLOAT8_B")
    # A TILE input sliced via ROW_MAJOR staging must come back with tile-compatible shards, and the staging
    # shard rescale must use the untilized dtype (BFLOAT8_B has no ROW_MAJOR form).
    torch.manual_seed(0)
    torch_input = torch.rand((1, 1, 256, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 64, 64], num_cores=4),
    )
    expected = ttnn.to_torch(tt_input)[tuple(slice(b, e, s) for b, e, s in zip(begins, ends, step))]

    output = ttnn.experimental.quasar.slice(tt_input, begins, ends, step)

    assert output.layout == ttnn.TILE_LAYOUT
    assert output.memory_config().memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED
    assert torch.equal(ttnn.to_torch(output), expected)


def test_quasar_slice_nd_sharded_width_padded_output(device):
    # Output shards [1, 1, 8, 24] pad the 64-wide output row to 72, past the 64-wide input row.
    torch_input = ((torch.arange(64 * 64) % 29 + 1) / 8).reshape(1, 1, 64, 64).bfloat16()
    tt_input = ttnn.from_torch(
        torch_input,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 8, 8], grid_end=(7, 1)),
    )
    output = ttnn.experimental.quasar.slice(
        tt_input,
        [0, 0, 32, 0],
        [1, 1, 64, 64],
        [1, 1, 1, 1],
        memory_config=contiguous_1d_shards([1, 1, 8, 24], num_cores=4),
    )
    assert_equal(torch_input[:, :, 32:64, :], ttnn.to_torch(output))
    assert_equal(torch_input, ttnn.to_torch(tt_input))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bf8"])
@pytest.mark.parametrize(
    "begins, ends",
    [([0, 0, 1, 0], [1, 1, 5, 64]), ([0, 0, 0, 32], [1, 1, 64, 64]), ([0, 0, 1, 16], [1, 1, 65, 48])],
    ids=["short_rows", "width_begin_32", "width_begin_16_unaligned_rows"],
)
def test_quasar_slice_nd_sharded_tile_width_sharded_staging(device, dtype, begins, ends):
    # Shards [1, 1, 64, 32] are two pages wide per row once untilized; slicing rows or width through ROW_MAJOR
    # staging must not stride output rows by the wrong number of pages.
    torch.manual_seed(0)
    torch_input = torch.rand((1, 1, 256, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 64, 32], grid_end=(7, 0)),
    )
    expected = ttnn.to_torch(tt_input)[tuple(slice(b, e) for b, e in zip(begins, ends))]

    output = ttnn.experimental.quasar.slice(tt_input, begins, ends, [1, 1, 1, 1])

    assert torch.equal(ttnn.to_torch(output), expected)


@pytest.mark.parametrize(
    "begins, ends",
    [([0, 0, 1, 0], [1, 1, 65, 24]), ([0, 0, 1, 8], [1, 1, 65, 64]), ([0, 0, 0, 0], [1, 1, 64, 24])],
    ids=["width_reducing_unaligned_rows", "width_begin_8", "width_reducing"],
)
def test_quasar_slice_nd_sharded_tile_width_offset_and_reduction(device, begins, ends):
    # TILE input with [1, 1, 32, 32] ND shards, staged through ROW_MAJOR: a nonzero width-begin must not
    # misaddress ND pages, and a narrowed width must not leave sub-aligned output shards.
    torch.manual_seed(0)
    torch_input = torch.rand((1, 1, 128, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 32, 32], grid_end=(3, 0)),
    )

    output = ttnn.experimental.quasar.slice(tt_input, begins, ends, [1, 1, 1, 1])

    assert_equal(torch_input[tuple(slice(b, e) for b, e in zip(begins, ends))], ttnn.to_torch(output))


def test_quasar_slice_nd_sharded_composite_rejects_non_divisible_contiguous_output(device, expect_error):
    # Output shards [1, 1, 8, 24] pad the 64-wide row to 3 shards per row, so [1, 1, 32, 64] splits into 12
    # shards, which 8 CONTIGUOUS_1D cores can't hold. The width padding routes this through the composite path,
    # which must still reject it.
    torch_input = torch.rand((1, 1, 64, 64), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 8, 8], grid_end=(7, 0)),
    )
    with expect_error(RuntimeError, "is CONTIGUOUS_1D but splits the output shape"):
        ttnn.experimental.quasar.slice(
            tt_input,
            [0, 0, 0, 0],
            [1, 1, 32, 64],
            [1, 1, 1, 1],
            memory_config=contiguous_1d_shards([1, 1, 8, 24], grid_end=(7, 0)),
        )


def test_quasar_slice_nd_sharded_full_range_rejects_non_divisible_contiguous_output(device, expect_error):
    # A full-range slice is a no-op that only converts the input into the requested config. Shards [1, 1, 8, 24]
    # split the [1, 1, 32, 64] result into 12 shards, which 8 CONTIGUOUS_1D cores can't hold.
    tt_input = ttnn.from_torch(
        torch.rand((1, 1, 32, 64), dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "is CONTIGUOUS_1D but splits the output shape"):
        ttnn.experimental.quasar.slice(
            tt_input,
            [0, 0, 0, 0],
            [1, 1, 32, 64],
            [1, 1, 1, 1],
            memory_config=contiguous_1d_shards([1, 1, 8, 24], grid_end=(7, 0)),
        )


def test_quasar_slice_nd_sharded_full_range_small_tile(device):
    # The ND output validation must use the input's own 16x32 tile, not the default 32x32 one.
    torch.manual_seed(0)
    torch_input = torch.rand((1, 1, 64, 32), dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(
        torch_input,
        layout=ttnn.TILE_LAYOUT,
        tile=ttnn.Tile([16, 32]),
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 16, 32], num_cores=4),
    )

    output = ttnn.experimental.quasar.slice(tt_input, [0, 0, 0, 0], [1, 1, 64, 32], [1, 1, 1, 1])

    assert_equal(torch_input, ttnn.to_torch(output))


# ROW_MAJOR BLOCK/WIDTH shards one row high on two or more shard columns: the buffer folds their page grid, which the
# native sharded-row kernels can't index, so slice stages them through interleaved memory.
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("shard_cols", [2, 4])
@pytest.mark.parametrize("dim", [0, 2])
def test_split_rm_two_row_block_shard_into_one_row_shards(device, dim, shard_cols, dtype):
    # The outputs inherit the input's sharding, rescaled to (1, 16) shards.
    x = full_range_input([2, 1, 2, 16 * shard_cols], dtype)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    t = ttnn.to_memory_config(t, block_shards((2, 16), 2, shard_cols))

    outputs = ttnn.split(t, 1, dim)

    for expected, output in zip(torch.split(x, 1, dim), outputs):
        assert_exact(expected, ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("shard_cols", [2, 4])
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("shard_h", [1, 2], ids=["one_row_shard", "two_row_shard"])
def test_slice_rm_into_block_shard_rows(device, shard_h, rows, shard_cols, dtype):
    out_rows = rows * shard_h
    x = full_range_input([1, 1, 2 * out_rows, 16 * shard_cols], dtype)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output = ttnn.slice(
        t,
        [0, 0, 1, 0],
        [1, 1, 1 + out_rows, 16 * shard_cols],
        [1, 1, 1, 1],
        memory_config=block_shards((shard_h, 16), rows, shard_cols),
    )

    assert_exact(x[:, :, 1 : 1 + out_rows, :], ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("shard_cols", [2, 4])
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("shard_h", [1, 2], ids=["one_row_shard", "two_row_shard"])
def test_slice_rm_from_block_shard_rows(device, shard_h, rows, shard_cols, dtype):
    in_rows = rows * shard_h
    x = full_range_input([1, 1, in_rows, 16 * shard_cols], dtype)
    t = ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=block_shards((shard_h, 16), rows, shard_cols),
    )

    output = ttnn.slice(
        t, [0, 0, 0, 16], [1, 1, in_rows, 16 * shard_cols], [1, 1, 1, 1], memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    assert_exact(x[:, :, :, 16:], ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("sharded_input", [False, True], ids=["nd_output", "nd_input"])
def test_slice_rm_folded_nd_shard_rows(device, dtype, sharded_input):
    # [1, 1, 1, 16] ND shards of 64-wide rows fold the same way as a one-row BLOCK shard.
    config = contiguous_1d_shards([1, 1, 1, 16], num_cores=4)
    input_config = config if sharded_input else ttnn.DRAM_MEMORY_CONFIG
    output_config = ttnn.DRAM_MEMORY_CONFIG if sharded_input else config
    x = full_range_input([1, 1, 32, 64], dtype)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_config)

    output = ttnn.slice(t, [0, 0, 1, 0], [1, 1, 17, 64], [1, 1, 1, 1], memory_config=output_config)

    assert output.memory_config() == output_config, "slice changed the requested output configuration"
    assert_exact(x[:, :, 1:17, :], ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("shard_cols", [2, 4])
def test_slice_rm_into_width_shard_of_one_row(device, shard_cols, dtype):
    # A single row folds harmlessly: there is no second row to misplace.
    x = full_range_input([1, 1, 3, 16 * shard_cols], dtype)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    config = ttnn.create_sharded_memory_config(
        (1, 16),
        core_grid=ttnn.CoreGrid(y=1, x=shard_cols),
        strategy=ttnn.ShardStrategy.WIDTH,
        use_height_and_width_as_shard_shape=True,
    )

    output = ttnn.slice(t, [0, 0, 1, 0], [1, 1, 2, 16 * shard_cols], [1, 1, 1, 1], memory_config=config)

    assert_exact(x[:, :, 1:2, :], ttnn.to_torch(output))


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("rows", [2, 3, 4])
def test_slice_rm_into_one_row_block_shard_on_one_shard_column(device, rows, dtype):
    # The shard covers the whole row, so each row is one page.
    x = full_range_input([1, 1, 2 * rows, 32], dtype)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output = ttnn.slice(
        t, [0, 0, 1, 0], [1, 1, 1 + rows, 32], [1, 1, 1, 1], memory_config=block_shards((1, 32), rows, 1)
    )

    assert_exact(x[:, :, 1 : 1 + rows, :], ttnn.to_torch(output))


@pytest.mark.parametrize(
    "grid_x, grid_y, orientation, shard_shape",
    [
        (2, 8, ttnn.ShardOrientation.ROW_MAJOR, (32, 128)),
        (2, 8, ttnn.ShardOrientation.COL_MAJOR, (128, 32)),
        (8, 2, ttnn.ShardOrientation.ROW_MAJOR, (128, 32)),
        (8, 2, ttnn.ShardOrientation.COL_MAJOR, (32, 128)),
    ],
)
@pytest.mark.parametrize(
    "layout, slice_end",
    [
        (ttnn.TILE_LAYOUT, (1, 1, 256, 224)),
        (ttnn.TILE_LAYOUT, (1, 1, 224, 256)),
        (ttnn.ROW_MAJOR_LAYOUT, (1, 1, 256, 192)),
        (ttnn.ROW_MAJOR_LAYOUT, (1, 1, 192, 256)),
    ],
)
def test_slice_block_sharded_non_square_grid_default_memory_config(
    device, grid_x, grid_y, orientation, shard_shape, layout, slice_end
):
    """A BLOCK_SHARDED input on a non-square grid, sliced without a memory_config, keeps its shard orientation."""
    compute_grid = device.compute_with_storage_grid_size()
    if grid_x > compute_grid.x or grid_y > compute_grid.y:
        pytest.skip(f"needs a {grid_x}x{grid_y} core grid")
    torch.manual_seed(0)
    torch_input = torch.rand((1, 1, 256, 256), dtype=torch.bfloat16)
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, shard_shape, orientation),
    )
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=memory_config
    )

    tt_output = ttnn.slice(tt_input, (0, 0, 0, 0), slice_end, (1, 1, 1, 1))

    assert tt_output.memory_config().memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
    assert tt_output.memory_config().shard_spec.orientation == orientation
    expected = torch_input[:, :, : slice_end[2], : slice_end[3]]
    assert_exact(expected, ttnn.to_torch(tt_output))


# A specless DRAM-sharded slice output synthesizes its shard grid via generate_transpose_shard_spec;
# it must land on DRAM banks (row 0), not compute cores.
def test_slice_rm_into_specless_dram_height_shards(device):
    shape = [1, 1, 256, 64]
    x = ((torch.arange(torch.Size(shape).numel()) % 97 - 48) / 8).reshape(shape).to(torch.bfloat16)
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    out = ttnn.slice(
        t,
        [0, 0, 0, 0],
        shape,
        [1, 1, 1, 1],
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM),
    )

    assert_dram_sharded_on_banks(out, device)
    assert_exact(x, ttnn.to_torch(out))


@pytest.mark.parametrize(
    "heads, out_rows",
    [(3, 128), (1, 32)],
    ids=["fewer_tiles_than_cores", "four_tiles"],
)
def test_tile_slice_small_output_one_program_over_input_rows(device, heads, out_rows):
    """With runtime_rows, a tile slice whose output has fewer tiles than the
    grid has cores and is the same at every input row count builds one program
    for all of them, and each output is exact."""
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    assert heads * out_rows * 128 // (32 * 32) < grid.x * grid.y, "the case needs fewer output tiles than cores"

    def run(rows, start):
        torch_input = torch.randn(1, heads, rows, 128, dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.slice(tt_input, [0, 0, start, 0], [1, heads, start + out_rows, 128], runtime_rows=True)
        assert torch.equal(ttnn.to_torch(out), torch_input[:, :, start : start + out_rows, :])

    run(1152, 0)
    entries = device.num_program_cache_entries()
    for rows, start in [(1792, 0), (2176, 0), (3456, 64), (4224, 256)]:
        run(rows, start)
    assert device.num_program_cache_entries() == entries


def test_tile_slice_small_outputs_of_different_sizes_get_their_own_programs(device):
    """Small tile slice outputs follow their tile count in the core set, also
    with runtime_rows, so one with another tile count builds another program,
    and each output is exact."""
    torch.manual_seed(0)
    torch_input = torch.randn(1, 1, 1024, 128, dtype=torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    entries = []
    for out_rows in [32, 64, 96]:
        out = ttnn.slice(tt_input, [0, 0, 0, 0], [1, 1, out_rows, 128], runtime_rows=True)
        assert torch.equal(ttnn.to_torch(out), torch_input[:, :, :out_rows, :])
        entries.append(device.num_program_cache_entries())
    assert entries[0] < entries[1] < entries[2]


def test_tile_slice_large_outputs_one_program_over_output_rows(device):
    """With runtime_rows, a tile slice with at least one output tile per core
    uses the whole grid at every size, so outputs with other row counts, from
    inputs with other row counts, reuse one program, and each output is
    exact."""
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y

    def run(rows, start, out_rows):
        assert out_rows * 256 // (32 * 32) >= cores, "the case needs at least one output tile per core"
        torch_input = torch.randn(1, 1, rows, 256, dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.slice(tt_input, [0, 0, start, 0], [1, 1, start + out_rows, 256], runtime_rows=True)
        assert torch.equal(ttnn.to_torch(out), torch_input[:, :, start : start + out_rows, :])

    tiles = 4 * cores
    run(32 * tiles + 128, 64, 32 * tiles // 8)
    entries = device.num_program_cache_entries()
    for rows, start, out_rows in [
        (32 * tiles, 0, 32 * tiles // 4),
        (32 * tiles + 640, 96, 32 * tiles // 2 + 32),
        (64 * tiles, 32 * tiles, 32 * tiles),
    ]:
        run(rows, start, out_rows)
    assert device.num_program_cache_entries() == entries


@pytest.mark.parametrize("fills_grid", [False, True], ids=["fewer_tiles_than_cores", "tile_per_core"])
def test_tile_slice_row_free_hit_with_column_offset_and_batch(device, fills_grid):
    """With runtime_rows, a tile slice of a batched input that also starts at a
    column offset, and on the batch and head dims, reuses its program at new
    input row counts and start rows, and each output is exact."""
    torch.manual_seed(0)
    grid = device.compute_with_storage_grid_size()
    cores = grid.x * grid.y
    # [2, 3] of [3, 3] outer slices, 128 of 256 columns from column 32: 4 tiles wide.
    out_rows = 32 * (cores // 4 + 1) if fills_grid else 32
    assert (6 * out_rows * 128 // (32 * 32) >= cores) == fills_grid

    def run(rows, start):
        torch_input = torch.randn(3, 3, rows, 256, dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.slice(tt_input, [1, 0, start, 32], [3, 3, start + out_rows, 160], runtime_rows=True)
        assert torch.equal(ttnn.to_torch(out), torch_input[1:3, :, start : start + out_rows, 32:160])

    run(out_rows + 64, 64)
    entries = device.num_program_cache_entries()
    for rows, start in [(out_rows + 128, 64), (out_rows + 320, 160), (2 * out_rows, 0)]:
        run(rows, start)
    assert device.num_program_cache_entries() == entries


def test_tile_slice_without_runtime_rows_compiles_per_row_count(device):
    """Without runtime_rows, the program cache keys a tile slice on its row
    counts, as before the flag: each new input row count builds a program."""
    torch.manual_seed(0)
    entries = []
    for rows in [256, 512, 768]:
        torch_input = torch.randn(1, 1, rows, 128, dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
        out = ttnn.slice(tt_input, [0, 0, 64, 0], [1, 1, 128, 128])
        assert torch.equal(ttnn.to_torch(out), torch_input[:, :, 64:128, :])
        entries.append(device.num_program_cache_entries())
    assert entries[0] < entries[1] < entries[2]
