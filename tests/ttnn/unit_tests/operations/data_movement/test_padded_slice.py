# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal


def _bf16_pattern(shape, offset):
    numel = 1
    for dim in shape:
        numel *= dim
    return ((torch.arange(numel) + offset) % 64).to(torch.bfloat16).reshape(shape)


def _height_sharded_memory_config(device, shard_height, shard_width, num_cores):
    core_grid = device.compute_with_storage_grid_size()
    if core_grid.x * core_grid.y < num_cores:
        pytest.skip(f"Need {num_cores} cores, device has {core_grid.x * core_grid.y}")
    grid = ttnn.num_cores_to_corerangeset(num_cores, core_grid, row_wise=True)
    shard_spec = ttnn.ShardSpec(grid, (shard_height, shard_width), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)


@pytest.mark.parametrize(
    "layout, shape, slice_ends",
    [
        # Full row-major bounds with shard width == input width hit the no-op in
        # padded_slice.cpp and return through to_memory_config. Cut the height so both
        # calls dispatch PaddedSliceRMProgramFactory.
        (ttnn.ROW_MAJOR_LAYOUT, (1, 1, 16, 32), (1, 1, 8, 32)),
        (ttnn.TILE_LAYOUT, (1, 1, 64, 32), (1, 1, 64, 32)),
    ],
    ids=["rm", "tile"],
)
def test_padded_slice_cache_hit(layout, shape, slice_ends, device):
    """A second allocation with the same slice bounds must hit the cached program and read the new buffers.

    Row-major selects PaddedSliceRMProgramFactory, which rewrites the reader address and the output CB.
    Tiled selects PaddedSliceTileProgramFactory, which binds the reader buffer and the output CB.
    The row-major case slices height so it cannot take the full-tensor no-op path.
    """
    num_cores = 2
    begins = [0, 0, 0, 0]
    ends = list(slice_ends)
    step = [1, 1, 1, 1]
    sliced_shape = [end - begin for begin, end in zip(begins, ends)]
    output_height = sliced_shape[0] * sliced_shape[1] * sliced_shape[2]
    output_width = sliced_shape[3]
    shard_height = output_height // num_cores
    output_mem_config = _height_sharded_memory_config(device, shard_height, output_width, num_cores)

    def allocate_input(offset):
        src = _bf16_pattern(shape, offset)
        tt_in = ttnn.from_torch(
            src, device=device, layout=layout, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        return src, tt_in

    def reference(src):
        return src[begins[0] : ends[0], begins[1] : ends[1], begins[2] : ends[2], begins[3] : ends[3]]

    src_a, tt_in_a = allocate_input(0)
    tt_out_a = ttnn.experimental.padded_slice(tt_in_a, begins, ends, step, memory_config=output_mem_config)
    assert list(tt_out_a.shape) == [1, 1, output_height, output_width]
    assert_equal(reference(src_a), ttnn.to_torch(tt_out_a))

    src_b, tt_in_b = allocate_input(17)
    assert tt_in_b.buffer_address() != tt_in_a.buffer_address(), "second input must land at a new address"
    entries = device.num_program_cache_entries()
    tt_out_b = ttnn.experimental.padded_slice(tt_in_b, begins, ends, step, memory_config=output_mem_config)
    assert list(tt_out_b.shape) == [1, 1, output_height, output_width]
    assert tt_out_b.buffer_address() != tt_out_a.buffer_address(), "second output must land at a new address"
    assert device.num_program_cache_entries() == entries
    assert_equal(reference(src_b), ttnn.to_torch(tt_out_b))


# 8 and 24 bf16 channels give rows of 16 and 48 B, not a multiple of the DRAM
# alignment, so the reader takes its non-aligned path. 64 channels give 128 B,
# the aligned path.
@pytest.mark.parametrize("channels", [8, 24, 64])
def test_padded_slice_runtime_shape(device, channels):
    """With runtime_shape, a row-major interleaved input's slices of one extent
    at several starts and input sizes use one program, and read zeros where the
    slice reaches past the input's H or W.

    This is how conv2d's fixed 2D DRAM slices read each slice's input.
    """
    slice_h, slice_w, num_cores = 4, 8, 4
    shard_height = slice_h * slice_w // num_cores
    output_mem_config = _height_sharded_memory_config(device, shard_height, channels, num_cores)
    # (input H, input W, H start, W start). The first and last lie inside the
    # input, the others reach past its H, its W or both.
    cases = [(8, 16, 0, 0), (8, 16, 6, 0), (6, 12, 0, 8), (5, 10, 3, 6), (12, 20, 8, 12)]
    entries = []
    for i, (in_h, in_w, h_start, w_start) in enumerate(cases):
        src = _bf16_pattern((1, in_h, in_w, channels), 7 * i + 1)
        tt_in = ttnn.from_torch(
            src,
            device=device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        before = device.num_program_cache_entries()
        tt_out = ttnn.experimental.padded_slice(
            tt_in,
            [0, h_start, w_start, 0],
            [1, h_start + slice_h, w_start + slice_w, channels],
            [1, 1, 1, 1],
            memory_config=output_mem_config,
            runtime_shape=True,
        )
        entries.append(device.num_program_cache_entries() - before)
        padded = torch.zeros((1, h_start + slice_h, w_start + slice_w, channels), dtype=torch.bfloat16)
        valid_h = min(in_h, h_start + slice_h)
        valid_w = min(in_w, w_start + slice_w)
        padded[:, :valid_h, :valid_w, :] = src[:, :valid_h, :valid_w, :]
        expected = padded[:, h_start:, w_start:, :].reshape(1, 1, slice_h * slice_w, channels)
        assert list(tt_out.shape) == [1, 1, slice_h * slice_w, channels]
        assert torch.equal(expected, ttnn.to_torch(tt_out)), f"case {i} {(in_h, in_w, h_start, w_start)}"
        ttnn.deallocate(tt_out)
        ttnn.deallocate(tt_in)
    assert entries[1:] == [0] * (len(entries) - 1), entries


@pytest.mark.parametrize("pad_value, accepted", [(None, True), (0.0, True), (5.0, False)])
def test_padded_slice_runtime_shape_pad_value(device, expect_error, pad_value, accepted):
    """With runtime_shape the reader fills past the input with zeros, so a
    nonzero pad_value is rejected instead of being ignored."""
    output_mem_config = _height_sharded_memory_config(device, 8, 32, 4)
    tt_in = ttnn.from_torch(
        _bf16_pattern((1, 6, 12, 32), 1),
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    def run():
        return ttnn.experimental.padded_slice(
            tt_in,
            [0, 4, 8, 0],
            [1, 8, 16, 32],
            [1, 1, 1, 1],
            memory_config=output_mem_config,
            pad_value=pad_value,
            runtime_shape=True,
        )

    if accepted:
        run()
    else:
        with expect_error(RuntimeError, "pads with zeros"):
            run()


def _last_dim_padded_slice_setup(device, begins, ends, shard_shape, core_grid):
    requested_num_cores = core_grid.num_cores()
    device_num_cores = device.compute_with_storage_grid_size().x * device.compute_with_storage_grid_size().y
    if device_num_cores < requested_num_cores:
        pytest.skip(f"Not enough cores to run test case (need {requested_num_cores} but have {device_num_cores})")

    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 64], dtype=torch.bfloat16)
    sliced = torch_input[..., begins[3] : ends[3]]
    pad = shard_shape[1] - sliced.shape[-1]
    expected = torch.nn.functional.pad(sliced, (0, pad)) if pad > 0 else sliced

    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_shard_spec = ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    output_mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, output_shard_spec)
    return tt_input, output_mem_config, expected


# Last-dim slice with output padding.
@pytest.mark.parametrize(
    "begins, ends, shard_shape, core_grid",
    (
        (
            [0, 0, 0, 16],
            [1, 1, 64, 64],
            (8, 64),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))}),
        ),
        (
            [0, 0, 0, 0],
            [1, 1, 64, 40],
            (8, 48),
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))}),
        ),
    ),
)
def test_padded_slice_rm_last_dim_pads_sliced_row(device, begins, ends, shard_shape, core_grid):
    tt_input, output_mem_config, expected = _last_dim_padded_slice_setup(device, begins, ends, shard_shape, core_grid)
    actual = ttnn.experimental.padded_slice(tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config)
    passed, message = assert_equal(expected, ttnn.to_torch(actual))
    assert passed, message


# Last-dim start that isn't a multiple of the DRAM alignment (64 B on Blackhole, 32 B on Wormhole),
# including starts that aren't 16 B aligned either.
@pytest.mark.parametrize(
    "begins, ends, shard_shape",
    (
        ([0, 0, 0, 1], [1, 1, 64, 57], (8, 56)),
        ([0, 0, 0, 4], [1, 1, 64, 64], (8, 64)),
        ([0, 0, 0, 8], [1, 1, 64, 64], (8, 64)),
        ([0, 0, 0, 24], [1, 1, 64, 64], (8, 48)),
    ),
)
def test_padded_slice_rm_last_dim_unaligned_start(device, begins, ends, shard_shape):
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    tt_input, output_mem_config, expected = _last_dim_padded_slice_setup(device, begins, ends, shard_shape, core_grid)
    actual = ttnn.experimental.padded_slice(tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config)
    passed, message = assert_equal(expected, ttnn.to_torch(actual))
    assert passed, message


# Row-major block-sharded output: each column of cores reads from the slice's W-begin plus its own
# width offset, so the misalignment to the source buffer differs per column (and can be zero on one
# column while the other is unaligned). Columns past the sliced width are zero-padded.
@pytest.mark.parametrize(
    "begins, ends, shard_shape",
    (
        # 16 B begin: column 0 is unaligned, column 1 (16 B + 112 B) is 64 B aligned.
        ([0, 0, 0, 8], [1, 1, 32, 120], (16, 56)),
        # aligned begin; column 1's 96 B offset is misaligned on Blackhole (64 B) and aligned on Wormhole (32 B).
        ([0, 0, 0, 0], [1, 1, 32, 96], (16, 48)),
        # 2 B begin: neither column's skip is a 16 B multiple, so both go through the RISC memmove.
        ([0, 0, 0, 1], [1, 1, 32, 113], (16, 56)),
        # shard width past the sliced width: column 1 reads 96 B and pads the rest.
        ([0, 0, 0, 8], [1, 1, 32, 120], (16, 64)),
    ),
)
def test_padded_slice_rm_block_sharded_unaligned_start(device, begins, ends, shard_shape):
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    num_cores_h, num_cores_w = 2, 2
    device_grid = device.compute_with_storage_grid_size()
    if device_grid.x < num_cores_w or device_grid.y < num_cores_h:
        pytest.skip(f"Need a {num_cores_w}x{num_cores_h} grid, device has {device_grid.x}x{device_grid.y}")

    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 32, 128], dtype=torch.bfloat16)
    sliced = torch_input[..., begins[3] : ends[3]]
    pad = shard_shape[1] * num_cores_w - sliced.shape[-1]
    expected = torch.nn.functional.pad(sliced, (0, pad)) if pad > 0 else sliced

    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    actual = ttnn.experimental.padded_slice(tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config)
    actual_torch = ttnn.to_torch(actual)
    passed, message = assert_equal(expected[..., : actual_torch.shape[-1]], actual_torch)
    assert passed, message


# On Blackhole, BF16 begins 16/8 (32 B/16 B starts) use the non-aligned reader's NoC copy;
# the begin-1 cases below exercise its CPU copy.
@pytest.mark.parametrize("begin, shard_width", ((16, 48), (16, 64), (8, 64)))
def test_quasar_padded_slice_rm_last_dim_offset(device, begin, shard_width):
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    begins, ends, shard_shape = [0, 0, 0, begin], [1, 1, 64, begin + 48], (8, shard_width)
    tt_input, output_mem_config, expected = _last_dim_padded_slice_setup(device, begins, ends, shard_shape, core_grid)
    actual = ttnn.experimental.quasar.padded_slice(
        tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config
    )
    passed, message = assert_equal(expected, ttnn.to_torch(actual))
    assert passed, message


@pytest.mark.requires_grid_size((2, 1))
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize(
    "memory_layout, grid_end, shard_height, shard_width",
    [
        (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (1, 0), 16, 64),
        (ttnn.TensorMemoryLayout.WIDTH_SHARDED, (1, 0), 32, 32),
        pytest.param(
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            (1, 1),
            16,
            32,
            marks=pytest.mark.requires_grid_size((2, 2)),
        ),
    ],
    ids=["height", "width", "block"],
)
def test_quasar_padded_slice_rm_unaligned_start(
    device, dtype, padded, memory_layout, grid_end, shard_height, shard_width
):
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    torch_input = ((torch.arange(32 * 128) * 37) % 251).reshape(1, 1, 32, 128).to(torch_dtype)
    expected = torch_input[..., 1:65]
    if padded:
        shard_width = shard_width * 3 // 2
        if memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
            expected = torch.nn.functional.pad(expected, (0, shard_width - 64))
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid_end))})
    output_mem_config = ttnn.MemoryConfig(
        memory_layout,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, (shard_height, shard_width), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    actual = ttnn.experimental.quasar.padded_slice(
        tt_input, [0, 0, 0, 1], [1, 1, 32, 65], [1, 1, 1, 1], memory_config=output_mem_config
    )
    assert_equal(expected, ttnn.to_torch(actual))


# Sliced last dim narrower than the output shard: Quasar pad-row path zero-fills the rest of each row.
@pytest.mark.parametrize(
    "begins, ends, shard_shape",
    (
        ([0, 0, 0, 16], [1, 1, 64, 64], (8, 64)),
        ([0, 0, 0, 0], [1, 1, 64, 40], (8, 48)),
    ),
)
def test_quasar_padded_slice_rm_last_dim_pads_sliced_row(device, begins, ends, shard_shape):
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    tt_input, output_mem_config, expected = _last_dim_padded_slice_setup(device, begins, ends, shard_shape, core_grid)
    actual = ttnn.experimental.quasar.padded_slice(
        tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config
    )
    passed, message = assert_equal(expected, ttnn.to_torch(actual))
    assert passed, message


# The row-major pad writer zero-filled its scratch page only for 2- and 4-byte elements, so a uint8
# output copied stale L1 into the padding columns.
@pytest.mark.requires_grid_size((8, 1))
def test_padded_slice_rm_uint8_pads_with_zeros(device):
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    begins, ends, shard_shape = [0, 0, 0, 0], [1, 1, 64, 40], (8, 64)

    # Leave non-zero data behind in L1 for a pad page that is never cleared to pick up.
    for _ in range(2):
        poison = ttnn.from_torch(
            torch.full([1, 1, 512, 512], 0x7B7B, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        ttnn.deallocate(ttnn.add(poison, poison))
        ttnn.deallocate(poison)

    torch.manual_seed(0)
    torch_input = torch.randint(1, 256, [1, 1, 64, 64], dtype=torch.uint8)
    expected = torch.nn.functional.pad(torch_input[..., :40], (0, shard_shape[1] - 40))
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    actual = ttnn.experimental.padded_slice(tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config)
    passed, message = assert_equal(expected, ttnn.to_torch(actual))
    assert passed, message


def _pad_value_expected(sliced, shard_width, pad_value):
    fill = 0.0 if pad_value is None else pad_value
    expected = torch.full(sliced.shape[:-1] + (shard_width,), fill, dtype=sliced.dtype)
    expected[..., : sliced.shape[-1]] = sliced
    return expected


# pad_value fills the columns of the output shard past the sliced width; None keeps them zero.
@pytest.mark.requires_grid_size((8, 1))
@pytest.mark.parametrize("pad_value", (None, 5.0, -3.25))
def test_padded_slice_rm_pad_value(device, pad_value):
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    begins, ends, shard_shape = [0, 0, 0, 0], [1, 1, 64, 40], (8, 48)
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 64], dtype=torch.bfloat16)
    expected = _pad_value_expected(torch_input[..., :40], shard_shape[1], pad_value)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    actual = ttnn.experimental.padded_slice(
        tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config, pad_value=pad_value
    )
    passed, message = assert_equal(expected, ttnn.to_torch(actual))
    assert passed, message


@pytest.mark.requires_grid_size((8, 1))
@pytest.mark.parametrize("pad_value", (None, 5.0))
def test_padded_slice_rm_float32_pad_value(device, pad_value):
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    begins, ends, shard_shape = [0, 0, 0, 0], [1, 1, 64, 40], (8, 48)
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 64, 64], dtype=torch.float32)
    expected = _pad_value_expected(torch_input[..., :40], shard_shape[1], pad_value)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    actual = ttnn.experimental.padded_slice(
        tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config, pad_value=pad_value
    )
    passed, message = assert_equal(expected, ttnn.to_torch(actual))
    assert passed, message


# Width-sharded output from a tiled input: the last core's shard extends past the 96 input columns, and its
# last 32 columns are padding.
@pytest.mark.requires_grid_size((2, 1))
@pytest.mark.parametrize("pad_value", (None, 5.0, -3.25))
def test_padded_slice_tile_pad_value(device, pad_value):
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    begins, ends, shard_shape = [0, 0, 0, 0], [1, 1, 32, 96], (32, 64)
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 32, 96], dtype=torch.bfloat16)
    expected = _pad_value_expected(torch_input, 2 * shard_shape[1], pad_value)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    actual = ttnn.experimental.padded_slice(
        tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config, pad_value=pad_value
    )
    actual_torch = actual.cpu().to_torch_with_padded_shape()
    passed, message = assert_equal(expected, actual_torch)
    assert passed, message


def _rm_pad_value_setup(device, ttnn_dtype, torch_dtype):
    """Height-sharded output of a row-major slice, 40 of 48 columns sliced, so 8 columns are padding."""
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    begins, ends, shard_shape = [0, 0, 0, 0], [1, 1, 64, 40], (8, 48)
    torch.manual_seed(0)
    torch_input = torch.randint(1, 100, [1, 1, 64, 64]).to(torch_dtype)
    tt_input = ttnn.from_torch(
        torch_input,
        dtype=ttnn_dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    return torch_input, tt_input, begins, ends, shard_shape, output_mem_config


# pad_value is part of the program hash and baked into the kernels, so a new value on the same shapes must
# compile its own program and still fill the padding with that value.
@pytest.mark.requires_grid_size((8, 1))
@pytest.mark.parametrize("pad_values", ((5.0, -3.25), (None, 5.0)), ids=["5_then_-3.25", "none_then_5"])
def test_padded_slice_rm_pad_value_program_cache(device, pad_values):
    torch_input, tt_input, begins, ends, shard_shape, output_mem_config = _rm_pad_value_setup(
        device, ttnn.bfloat16, torch.bfloat16
    )
    entries = device.num_program_cache_entries()
    for pad_value in pad_values:
        expected = _pad_value_expected(torch_input[..., :40], shard_shape[1], pad_value)
        actual = ttnn.experimental.padded_slice(
            tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config, pad_value=pad_value
        )
        passed, message = assert_equal(expected, ttnn.to_torch(actual))
        assert passed, f"pad_value={pad_value}: {message}"
    assert device.num_program_cache_entries() == entries + 2


# Integer output dtypes take the pad value as an exact integer of the output type.
@pytest.mark.requires_grid_size((8, 1))
@pytest.mark.parametrize(
    "ttnn_dtype, torch_dtype, pad_value",
    (
        (ttnn.uint8, torch.uint8, 5.0),
        (ttnn.int8, torch.int8, -9.0),
        (ttnn.int8, torch.int8, 0.0),
        (ttnn.uint16, torch.int32, 7.0),
        (ttnn.int32, torch.int32, -9.0),
        (ttnn.uint32, torch.int32, 123456.0),
    ),
    ids=["uint8", "int8_negative", "int8_zero", "uint16", "int32", "uint32"],
)
def test_padded_slice_rm_integer_pad_value(device, ttnn_dtype, torch_dtype, pad_value):
    torch_input, tt_input, begins, ends, shard_shape, output_mem_config = _rm_pad_value_setup(
        device, ttnn_dtype, torch_dtype
    )
    expected = _pad_value_expected(torch_input[..., :40].to(torch.int64), shard_shape[1], int(pad_value))
    actual = ttnn.experimental.padded_slice(
        tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config, pad_value=pad_value
    )
    passed, message = assert_equal(expected, ttnn.to_torch(actual).to(torch.int64))
    assert passed, message


# A float cast to an integer type is undefined for a fractional, non-finite or out-of-range value, so
# validation rejects them for every integer output dtype.
@pytest.mark.requires_grid_size((8, 1))
@pytest.mark.parametrize(
    "ttnn_dtype, torch_dtype, pad_value",
    (
        (ttnn.uint8, torch.uint8, -3.0),
        (ttnn.uint8, torch.uint8, 256.0),
        (ttnn.int8, torch.int8, 128.0),
        (ttnn.int8, torch.int8, -129.0),
        (ttnn.uint16, torch.int32, 65536.0),
        (ttnn.int32, torch.int32, 5.5),
        (ttnn.int32, torch.int32, float("nan")),
        (ttnn.int32, torch.int32, float("inf")),
        (ttnn.int32, torch.int32, 1e10),
        (ttnn.uint32, torch.int32, -1.0),
    ),
    ids=[
        "uint8_neg",
        "uint8_256",
        "int8_128",
        "int8_-129",
        "uint16_65536",
        "int32_frac",
        "int32_nan",
        "int32_inf",
        "int32_1e10",
        "uint32_neg",
    ],
)
def test_padded_slice_rm_integer_pad_value_rejected(device, ttnn_dtype, torch_dtype, pad_value, expect_error):
    _, tt_input, begins, ends, _, output_mem_config = _rm_pad_value_setup(device, ttnn_dtype, torch_dtype)
    with expect_error(RuntimeError, "must be a finite integer"):
        ttnn.experimental.padded_slice(
            tt_input, begins, ends, [1, 1, 1, 1], memory_config=output_mem_config, pad_value=pad_value
        )
