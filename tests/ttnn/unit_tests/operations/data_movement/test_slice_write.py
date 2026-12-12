# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import torch

import random

import ttnn
from tests.ttnn.utils_for_testing import assert_equal


def random_torch_tensor(dtype, shape):
    if dtype == ttnn.uint16:
        return torch.randint(0, 100, shape).to(torch.int16)
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    return torch.rand(shape).bfloat16().float()


def _rand_shape(dim_size, choices=(8, 16, 32, 64, 128, 256)):
    # Choose a reasonable size per dim (keeps DRAM/L1 happy)
    ret = [random.choice(choices) for _ in range(dim_size)]
    if dim_size > 5:
        ret[: dim_size - 5] = [1 for _ in range(dim_size - 5)]  # rank 6+ tensors are too big
    return ret


def _rand_slice_params(
    shape,
    *,
    max_stride_per_dim=None,  # e.g. [8, 4, 4, 1] or None -> clamp to dim size
    allow_last_dim_stride=True,  # keep last dim stride=1 if False
    always_nonempty=True,  # guarantee at least one element per dim
):
    begins, ends, strides = [], [], []
    ndim = len(shape)

    for dim, size in enumerate(shape):
        assert size > 0, "All dims must be > 0"

        # ----- begin & end (positive stride case) -----
        # choose a start < size
        b = random.randint(0, size - 1)

        if always_nonempty:
            # ensure at least one element: need e > b
            e = random.randint(b + 1, size)
        else:
            # allow empty slices too (rare); still keep e in [0..size]
            # bias toward non-empty
            if random.random() < 0.9 and b + 1 <= size:
                e = random.randint(b + 1, size)
            else:
                e = random.randint(0, size)

        # ----- stride -----
        if (dim == ndim - 1) and not allow_last_dim_stride:
            s = 1
        else:
            s = random.randint(1, e - b)

        begins.append(b)
        ends.append(e)
        strides.append(s)

    return begins, ends, strides


def offset_increment_tensor(shape, offset=0, dtype=torch.int32, step=1):
    """
    Create a tensor of given shape where values start from `offset`
    and increment by `step` in row-major order.

    Args:
        shape  : tuple of ints for the tensor dimensions
        offset : starting value
        dtype  : torch dtype
        step   : increment between consecutive elements
    """
    numel = 1
    for s in shape:
        numel *= s
    return torch.arange(
        offset,
        offset + numel * step,
        step=step,
        dtype=dtype,
    ).reshape(shape)


@pytest.mark.parametrize("rank", range(1, 9))  # 1D … 8D
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_slice_write_nd(rank, layout, device):
    base_seed = 2005
    random.seed(base_seed)
    torch.manual_seed(base_seed)

    shape = _rand_shape(rank)
    begins, ends, strides = _rand_slice_params(shape)
    # Build PyTorch reference slice
    slices = tuple(slice(b, e, s) for b, e, s in zip(begins, ends, strides))

    # Destination and source (match slice shape)
    torch_out_ref = torch.zeros(shape, dtype=torch.bfloat16)
    torch_src = torch.full(torch_out_ref[slices].shape, 1, dtype=torch.bfloat16)

    # PyTorch ground truth
    torch_out_ref[slices] = torch_src

    # TTNN copies
    tt_out = ttnn.from_torch(torch_out_ref * 0, device=device, layout=layout, dtype=ttnn.bfloat16)
    tt_out = ttnn.to_memory_config(tt_out, ttnn.DRAM_MEMORY_CONFIG)

    tt_in = ttnn.from_torch(torch_src, device=device, layout=layout, dtype=ttnn.bfloat16)
    tt_in = ttnn.to_memory_config(tt_in, ttnn.L1_MEMORY_CONFIG)

    # Perform the slice write
    ttnn.experimental.slice_write(tt_in, tt_out, begins, ends, strides)

    # Compare full tensors and the written region explicitly
    out_host = ttnn.to_torch(tt_out)
    written_region = out_host[slices]

    assert_equal(torch_src, written_region)
    assert_equal(torch_out_ref, out_host)

    # A second allocation of the same spec must hit the cached program and still write the new buffers.
    retained = [(tt_in, tt_out)]
    tt_in_hit = ttnn.from_torch(torch_src, device=device, layout=layout, dtype=ttnn.bfloat16)
    tt_in_hit = ttnn.to_memory_config(tt_in_hit, ttnn.L1_MEMORY_CONFIG)
    tt_out_hit = ttnn.from_torch(torch_out_ref * 0, device=device, layout=layout, dtype=ttnn.bfloat16)
    tt_out_hit = ttnn.to_memory_config(tt_out_hit, ttnn.DRAM_MEMORY_CONFIG)
    retained.append((tt_in_hit, tt_out_hit))
    entries = device.num_program_cache_entries()
    ttnn.experimental.slice_write(tt_in_hit, tt_out_hit, begins, ends, strides)
    assert device.num_program_cache_entries() == entries
    assert_equal(torch_src, ttnn.to_torch(tt_out_hit)[slices])
    assert_equal(torch_out_ref, ttnn.to_torch(tt_out_hit))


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
    "layout, shape",
    [
        (ttnn.ROW_MAJOR_LAYOUT, (1, 1, 16, 32)),
        (ttnn.TILE_LAYOUT, (1, 1, 64, 32)),
    ],
    ids=["rm_sharded", "tile_sharded"],
)
def test_slice_write_sharded_cache_hit(layout, shape, device):
    """A second allocation with the same slice bounds must hit the sharded program and write the new buffers.

    Row-major selects SliceWriteRMShardedInputProgramFactory, which patches the writer address and the input CB.
    Tiled selects SliceWriteTiledShardedInputProgramFactory, which binds the input CB and the writer buffer.
    """
    num_cores = 2
    shard_height = shape[2] // num_cores
    input_mem_config = _height_sharded_memory_config(device, shard_height, shape[3], num_cores)
    begins = [0, 0, 0, 0]
    ends = list(shape)
    strides = [1, 1, 1, 1]

    def allocate(offset):
        src = _bf16_pattern(shape, offset)
        tt_in = ttnn.from_torch(src, device=device, layout=layout, dtype=ttnn.bfloat16, memory_config=input_mem_config)
        tt_out = ttnn.from_torch(
            torch.zeros(shape, dtype=torch.bfloat16),
            device=device,
            layout=layout,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return src, tt_in, tt_out

    src_a, tt_in_a, tt_out_a = allocate(0)
    ttnn.experimental.slice_write(tt_in_a, tt_out_a, begins, ends, strides)
    assert_equal(src_a, ttnn.to_torch(tt_out_a))

    src_b, tt_in_b, tt_out_b = allocate(17)
    assert tt_in_b.buffer_address() != tt_in_a.buffer_address(), "second sharded input must land at a new address"
    assert tt_out_b.buffer_address() != tt_out_a.buffer_address(), "second output must land at a new address"
    entries = device.num_program_cache_entries()
    ttnn.experimental.slice_write(tt_in_b, tt_out_b, begins, ends, strides)
    assert device.num_program_cache_entries() == entries
    assert_equal(src_b, ttnn.to_torch(tt_out_b))


@pytest.mark.parametrize(
    "out_shape, begins, in_shape",
    [
        ((1, 1, 64, 32), (0, 0, 0, 0), (1, 1, 64, 32)),
        ((1, 1, 128, 64), (0, 0, 32, 0), (1, 1, 64, 64)),
    ],
)
def test_slice_write_rm_sharded_input_rejects_tile_output(out_shape, begins, in_shape, device, expect_error):
    """A ROW_MAJOR sharded input writes the output as ROW_MAJOR sticks, so a TILE output must be rejected.

    Before the check this ran and left the TILE output corrupted (PCC ~0.01 against the torch reference).
    """
    num_cores = 2
    input_mem_config = _height_sharded_memory_config(device, in_shape[2] // num_cores, in_shape[3], num_cores)
    ends = [b + s for b, s in zip(begins, in_shape)]
    tt_in = ttnn.from_torch(
        _bf16_pattern(in_shape, 0),
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=input_mem_config,
    )
    tt_out = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.bfloat16),
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "expects output tensor to be in ROW_MAJOR layout"):
        ttnn.experimental.slice_write(tt_in, tt_out, list(begins), ends, [1, 1, 1, 1])


def test_slice_write_rm_sharded_input_rejects_width_padded_output(device, expect_error):
    """A ROW_MAJOR sharded input writes output rows with the logical row size as the page size, so an output whose
    padded last dim differs from its logical last dim must be rejected.

    Before the check this ran and left 56 of 64 rows at the wrong offsets on Blackhole.
    """
    in_shape = (1, 1, 64, 32)
    num_cores = 2
    input_mem_config = _height_sharded_memory_config(device, in_shape[2] // num_cores, in_shape[3], num_cores)
    tt_in = ttnn.from_torch(
        _bf16_pattern(in_shape, 0),
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=input_mem_config,
    )
    host_out = ttnn.from_torch(torch.zeros(in_shape, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT)
    host_out = host_out.pad([1, 1, 64, 33], [0, 0, 0, 0], 0.0)
    tt_out = ttnn.to_device(host_out, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert tt_out.padded_shape[-1] == 33 and tt_out.shape[-1] == 32
    with expect_error(RuntimeError, "padded last dim to equal its logical last dim"):
        ttnn.experimental.slice_write(tt_in, tt_out, [0, 0, 0, 0], list(in_shape), [1, 1, 1, 1])


@pytest.mark.parametrize("out_width, step", [(256, 8), (1024, 32)])
def test_slice_write_last_dim_strided_wide_output(out_width, step, device):
    torch.manual_seed(0)
    out_shape = [1, 2, 256, out_width]
    torch_out = torch.randn(out_shape, dtype=torch.bfloat16)
    slices = (slice(None), slice(None), slice(None), slice(0, out_width, step))
    torch_src = torch.randn(torch_out[slices].shape, dtype=torch.bfloat16)

    tt_out = ttnn.from_torch(
        torch_out, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_in = ttnn.from_torch(torch_src, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
    ttnn.experimental.slice_write(tt_in, tt_out, [0, 0, 0, 0], out_shape, [1, 1, 1, step])

    torch_out[slices] = torch_src
    assert_equal(torch_out, ttnn.to_torch(tt_out))


@pytest.mark.parametrize(
    "shape, shard_shape",
    [
        ([1, 2, 4, 8], [4, 4]),
        ([1, 2, 4, 24], [4, 12]),
        ([1, 2, 4, 16], [4, 8]),
    ],
    ids=["8B_shard_row", "24B_shard_row", "16B_shard_row"],
)
@pytest.mark.parametrize("out_mem_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["out_l1", "out_dram"])
def test_slice_write_rm_block_sharded_subaligned_rows(shape, shard_shape, out_mem_config, device):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    in_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    numel = shape[0] * shape[1] * shape[2] * shape[3]
    torch_src = ((torch.arange(numel) % 200 + 1) / 8).reshape(shape).to(torch.bfloat16)
    torch_out = torch.full(shape, -1.0, dtype=torch.bfloat16)

    tt_in = ttnn.from_torch(
        torch_src, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=in_mem_config
    )
    tt_out = ttnn.from_torch(
        torch_out, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=out_mem_config
    )
    ttnn.experimental.slice_write(tt_in, tt_out, [0, 0, 0, 0], list(shape), [1, 1, 1, 1])
    assert_equal(torch_src, ttnn.to_torch(tt_out))


@pytest.mark.parametrize(
    "out_mem_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["out_l1", "out_dram"]
)
def test_slice_write_rm_block_sharded_subaligned_partial_slice(out_mem_config, device):
    in_shape = [1, 2, 4, 8]
    out_shape = [1, 4, 4, 8]
    shard_shape = [4, 4]
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    in_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
    )
    numel = in_shape[0] * in_shape[1] * in_shape[2] * in_shape[3]
    torch_src = ((torch.arange(numel) % 200 + 1) / 8).reshape(in_shape).to(torch.bfloat16)
    torch_out = torch.full(out_shape, -1.0, dtype=torch.bfloat16)

    tt_in = ttnn.from_torch(
        torch_src, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=in_mem_config
    )
    tt_out = ttnn.from_torch(
        torch_out, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=out_mem_config
    )
    begins = [0, 1, 0, 0]
    ends = [1, 3, 4, 8]
    ttnn.experimental.slice_write(tt_in, tt_out, begins, ends, [1, 1, 1, 1])

    torch_expected = torch_out.clone()
    torch_expected[:, 1:3, :, :] = torch_src
    assert_equal(torch_expected, ttnn.to_torch(tt_out))


@pytest.mark.parametrize(
    "first_core, last_core",
    [
        ((0, 0), (1, 3)),
        ((0, 1), (1, 4)),
        ((1, 1), (2, 4)),
    ],
    ids=["origin_0_0", "offset_0_1", "offset_1_1"],
)
@pytest.mark.parametrize(
    "orientation",
    [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR],
    ids=["row_major", "col_major"],
)
def test_slice_write_rm_block_sharded_offset_grid(first_core, last_core, orientation, device):
    core_grid = device.compute_with_storage_grid_size()
    if core_grid.x <= last_core[0] or core_grid.y <= last_core[1]:
        pytest.skip(f"Device grid {core_grid} too small for {last_core}")
    grid_x = last_core[0] - first_core[0] + 1
    grid_y = last_core[1] - first_core[1] + 1
    shape = [1, 1, 64, 128]
    if orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = [shape[2] // grid_y, shape[3] // grid_x]
    else:
        shard_shape = [shape[2] // grid_x, shape[3] // grid_y]
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*first_core), ttnn.CoreCoord(*last_core))})
    in_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard_shape, orientation),
    )
    numel = shape[0] * shape[1] * shape[2] * shape[3]
    torch_src = ((torch.arange(numel) % 200 + 1) / 8).reshape(shape).to(torch.bfloat16)
    torch_out = torch.full(shape, -1.0, dtype=torch.bfloat16)

    tt_in = ttnn.from_torch(
        torch_src, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=in_mem_config
    )
    tt_out = ttnn.from_torch(
        torch_out,
        device=device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.experimental.slice_write(tt_in, tt_out, [0, 0, 0, 0], list(shape), [1, 1, 1, 1])
    assert_equal(torch_src, ttnn.to_torch(tt_out))


@pytest.mark.parametrize(
    "first_core, last_core",
    [
        ((0, 0), (1, 3)),
        ((1, 1), (2, 4)),
    ],
    ids=["origin_0_0", "offset_1_1"],
)
@pytest.mark.parametrize(
    "orientation",
    [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR],
    ids=["row_major", "col_major"],
)
def test_slice_write_tiled_block_sharded_offset_grid(first_core, last_core, orientation, device):
    core_grid = device.compute_with_storage_grid_size()
    if core_grid.x <= last_core[0] or core_grid.y <= last_core[1]:
        pytest.skip(f"Device grid {core_grid} too small for {last_core}")
    grid_x = last_core[0] - first_core[0] + 1
    grid_y = last_core[1] - first_core[1] + 1
    shape = [1, 1, 128, 128]
    if orientation == ttnn.ShardOrientation.ROW_MAJOR:
        shard_shape = [shape[2] // grid_y, shape[3] // grid_x]
    else:
        shard_shape = [shape[2] // grid_x, shape[3] // grid_y]
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(*first_core), ttnn.CoreCoord(*last_core))})
    in_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, shard_shape, orientation),
    )
    numel = shape[0] * shape[1] * shape[2] * shape[3]
    torch_src = ((torch.arange(numel) % 200 + 1) / 8).reshape(shape).to(torch.bfloat16)
    torch_out = torch.full(shape, -1.0, dtype=torch.bfloat16)

    tt_in = ttnn.from_torch(
        torch_src, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=in_mem_config
    )
    tt_out = ttnn.from_torch(
        torch_out,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.experimental.slice_write(tt_in, tt_out, [0, 0, 0, 0], list(shape), [1, 1, 1, 1])
    assert_equal(torch_src, ttnn.to_torch(tt_out))
