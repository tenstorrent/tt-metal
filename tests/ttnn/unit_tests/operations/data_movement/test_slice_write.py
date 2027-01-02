# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest

import torch

import math
import os

import numpy as np

import ttnn
from tests.ttnn.utils_for_testing import assert_equal


def random_torch_tensor(dtype, shape):
    if dtype == ttnn.uint16:
        return torch.randint(0, 100, shape).to(torch.int16)
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    return torch.rand(shape).bfloat16().float()


def _rand_shape(rng, dim_size, choices=(8, 16, 32, 64, 128, 256), max_numel=1 << 22):
    # Choose a reasonable size per dim (keeps DRAM/L1 happy), at most max_numel elements in all
    while True:
        ret = [int(rng.choice(choices)) for _ in range(dim_size)]
        if dim_size > 5:
            ret[: dim_size - 5] = [1 for _ in range(dim_size - 5)]  # keep leading dims at 1 (keeps rank 6 shape stable)
        # <= not <: the rank 5 and 6 shapes are exactly max_numel
        if math.prod(ret) <= max_numel:
            return ret


def _rand_slice_params(
    rng,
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
        b = int(rng.integers(0, size))

        if always_nonempty:
            # ensure at least one element: need e > b
            e = int(rng.integers(b + 1, size + 1))
        else:
            # allow empty slices too (rare); still keep e in [0..size]
            # bias toward non-empty
            if rng.random() < 0.9 and b + 1 <= size:
                e = int(rng.integers(b + 1, size + 1))
            else:
                e = int(rng.integers(0, size + 1))

        # ----- stride -----
        if (dim == ndim - 1) and not allow_last_dim_stride:
            s = 1
        else:
            s = int(rng.integers(1, e - b + 1))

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
    # Deterministic by default; set SLICE_WRITE_ND_SEED=<seed> to explore other shapes and slices locally.
    # The printed line below is enough to replay a failing case.
    seed = int(os.environ.get("SLICE_WRITE_ND_SEED", 14))
    rng = np.random.default_rng([seed, rank])  # per-rank stream, so each rank gets its own shape and slice
    shape = _rand_shape(rng, rank)
    begins, ends, strides = _rand_slice_params(rng, shape)
    print(f"SLICE_WRITE_ND_SEED={seed} shape={shape} begins={begins} ends={ends} strides={strides}")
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


@pytest.mark.parametrize("stride", [2, 3, 4])
@pytest.mark.parametrize("width", [64, 100, 130])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint16])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_slice_write_last_dim_stride(stride, width, dtype, layout, device):
    # Last-dim strided slice_write compacts each output stick from the input with a stride; the
    # reference is out[..., begin:end:stride] = input. Values are small integers so bf16/fp32
    # round-trip exactly and the compare can be exact.
    shape = (1, 2, 16, width)
    begins = [0, 0, 0, 0]
    ends = list(shape)
    strides = [1, 1, 1, stride]

    selected = len(range(begins[-1], ends[-1], strides[-1]))
    in_shape = (1, 2, 16, selected)

    src = torch.randint(0, 100, in_shape).to(torch.float32)
    if dtype == ttnn.int32:
        src = src.to(torch.int32)
    elif dtype == ttnn.uint16:
        src = src.to(torch.int16)
    elif dtype == ttnn.bfloat16:
        src = src.to(torch.bfloat16)

    torch_out_ref = torch.zeros(shape, dtype=src.dtype)
    torch_out_ref[..., begins[-1] : ends[-1] : strides[-1]] = src

    tt_out = ttnn.from_torch(torch.zeros(shape, dtype=src.dtype), device=device, layout=layout, dtype=dtype)
    tt_out = ttnn.to_memory_config(tt_out, ttnn.DRAM_MEMORY_CONFIG)
    tt_in = ttnn.from_torch(src, device=device, layout=layout, dtype=dtype)
    tt_in = ttnn.to_memory_config(tt_in, ttnn.L1_MEMORY_CONFIG)

    ttnn.experimental.slice_write(tt_in, tt_out, begins, ends, strides)

    out_host = ttnn.to_torch(tt_out)
    written_region = out_host[..., begins[-1] : ends[-1] : strides[-1]]
    assert_equal(src, written_region)
    assert_equal(torch_out_ref, out_host)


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
    "out_shape, begins, ends",
    [
        ((128, 128), (32, 0), (96, 64)),
        ((2, 128, 96), (1, 32, 32), (2, 128, 96)),
        ((1, 8, 256, 512), (0, 3, 64, 0), (1, 4, 192, 512)),
        ((1, 8, 256, 512), (0, 0, 32, 32), (1, 8, 224, 480)),  # 672 tiles: mid-core row and outer-dim carries
        ((1, 4, 100, 70), (0, 1, 32, 32), (1, 3, 100, 70)),  # non-tile-multiple logical tails
        ((2, 3, 2, 96, 64), (1, 1, 0, 32, 0), (2, 3, 2, 64, 64)),  # 5D
    ],
)
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("in_mem", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG])
def test_slice_write_tiled_interleaved(out_shape, begins, ends, dtype, in_mem, device):
    torch.manual_seed(42)
    pt_dtype = torch.bfloat16
    if dtype == ttnn.float32:
        pt_dtype = torch.float32
    slices = tuple(slice(b, e, 1) for b, e in zip(begins, ends))

    torch_out = torch.randn(out_shape, dtype=pt_dtype)
    torch_src = torch.randn(torch_out[slices].shape, dtype=pt_dtype)

    tt_out = ttnn.from_torch(
        torch_out, device=device, layout=ttnn.TILE_LAYOUT, dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    out_addr_before = tt_out.buffer_address()
    tt_in = ttnn.from_torch(torch_src, device=device, layout=ttnn.TILE_LAYOUT, dtype=dtype, memory_config=in_mem)

    ttnn.experimental.slice_write(tt_in, tt_out, list(begins), list(ends), [1] * len(out_shape))

    assert tt_out.buffer_address() == out_addr_before, "tiled interleaved slice_write must mutate output in-place"
    torch_out[slices] = torch_src
    assert_equal(torch_out, ttnn.to_torch(tt_out))


@pytest.mark.parametrize(
    "out_shape, begins, ends",
    [
        ((1, 8, 512, 128), (0, 0, 0, 0), (1, 8, 256, 128)),  # Whisper-like KV prefill write
        ((1, 4, 256, 192), (0, 1, 32, 64), (1, 3, 192, 192)),
    ],
)
@pytest.mark.parametrize("in_mem", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG])
def test_slice_write_tiled_interleaved_bfloat8_b(out_shape, begins, ends, in_mem, device):
    """Block-float bfloat8_b tiles are copied raw in-place without re-quantization."""
    torch.manual_seed(17)
    slices = tuple(slice(b, e, 1) for b, e in zip(begins, ends))
    torch_out = torch.randn(out_shape, dtype=torch.bfloat16)
    torch_src = torch.randn(torch_out[slices].shape, dtype=torch.bfloat16)

    tt_out = ttnn.from_torch(
        torch_out, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_in = ttnn.from_torch(
        torch_src, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b, memory_config=in_mem
    )
    expected_out = ttnn.to_torch(tt_out)
    expected_src = ttnn.to_torch(tt_in)
    expected_out[slices] = expected_src

    out_addr_before = tt_out.buffer_address()
    ttnn.experimental.slice_write(tt_in, tt_out, list(begins), list(ends), [1] * len(out_shape))

    assert tt_out.buffer_address() == out_addr_before, "bfloat8_b tiled interleaved slice_write must be in-place"
    assert_equal(expected_out, ttnn.to_torch(tt_out))


def test_slice_write_tiled_interleaved_cache_hit_across_offsets(device):
    """Writing multiple equal-shaped L1 TILE chunks into different outer, row, and width (begin[-1]) offsets
    of one DRAM TILE tensor must hit the cached program on every chunk after the first and mutate in-place.
    """
    torch.manual_seed(123)
    num_heads, height, width = 2, 128, 192
    chunk_height, chunk_width = 64, 64
    torch_ref = torch.zeros((1, num_heads, height, width), dtype=torch.float32)
    tt_out = ttnn.from_torch(
        torch_ref,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.float32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out_addr = tt_out.buffer_address()

    entries_after_first = None
    for head_idx in range(num_heads):
        for chunk_y in range(height // chunk_height):
            for chunk_x in range(width // chunk_width):
                row_start = chunk_y * chunk_height
                row_end = row_start + chunk_height
                col_start = chunk_x * chunk_width
                col_end = col_start + chunk_width
                chunk = torch.randn((1, 1, chunk_height, chunk_width), dtype=torch.float32)
                torch_ref[:, head_idx : head_idx + 1, row_start:row_end, col_start:col_end] = chunk
                tt_in = ttnn.from_torch(
                    chunk,
                    device=device,
                    layout=ttnn.TILE_LAYOUT,
                    dtype=ttnn.float32,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
                ttnn.experimental.slice_write(
                    tt_in,
                    tt_out,
                    [0, head_idx, row_start, col_start],
                    [1, head_idx + 1, row_end, col_end],
                    [1, 1, 1, 1],
                )
                ttnn.deallocate(tt_in)
                if entries_after_first is None:
                    entries_after_first = device.num_program_cache_entries()
                else:
                    assert device.num_program_cache_entries() == entries_after_first

    assert tt_out.buffer_address() == out_addr
    assert_equal(torch_ref, ttnn.to_torch(tt_out))


@pytest.mark.parametrize(
    "out_shape, begins, ends",
    [
        ((1, 2, 128, 64), (0, 0, 16, 0), (1, 2, 80, 64)),  # unaligned begin[-2]
        ((1, 2, 64, 128), (0, 0, 0, 16), (1, 2, 64, 80)),  # unaligned begin[-1]
        ((1, 2, 128, 64), (0, 0, 0, 0), (1, 2, 50, 64)),  # unaligned end[-2] < logical size
        ((1, 2, 64, 128), (0, 0, 0, 0), (1, 2, 64, 50)),  # unaligned end[-1] < logical size
    ],
    ids=["unaligned_begin_h", "unaligned_begin_w", "unaligned_end_h", "unaligned_end_w"],
)
def test_slice_write_tiled_interleaved_fallback_preserves_neighbors(out_shape, begins, ends, device):
    """TILE->TILE slices rejected by can_use_tiled_interleaved must fall back to RM without clobbering live elements."""
    torch.manual_seed(31)
    slices = tuple(slice(b, e, 1) for b, e in zip(begins, ends))
    torch_out = torch.randn(out_shape, dtype=torch.bfloat16)
    torch_src = torch.randn(torch_out[slices].shape, dtype=torch.bfloat16)

    tt_out = ttnn.from_torch(
        torch_out, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_in = ttnn.from_torch(
        torch_src, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG
    )

    tt_out = ttnn.experimental.slice_write(tt_in, tt_out, list(begins), list(ends), [1] * len(out_shape))

    torch_out[slices] = torch_src
    assert_equal(torch_out, ttnn.to_torch(tt_out))


def test_slice_write_tiled_interleaved_fallback_mismatched_dtype(device, expect_error):
    """Mismatched dtypes must not take the raw tiled copy path."""
    torch.manual_seed(37)
    out_shape = (1, 2, 128, 64)
    begins = [0, 0, 32, 0]
    ends = [1, 2, 96, 64]
    slices = tuple(slice(b, e, 1) for b, e in zip(begins, ends))

    # bfloat8_b -> bfloat16: falls back to RM (untilize converts bfloat8_b to bfloat16) and preserves neighbors.
    torch_out = torch.randn(out_shape, dtype=torch.bfloat16)
    torch_src = torch.randn(torch_out[slices].shape, dtype=torch.bfloat16)
    tt_out = ttnn.from_torch(
        torch_out, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_in_bf8 = ttnn.from_torch(
        torch_src, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    expected_src = ttnn.to_torch(tt_in_bf8).to(torch.bfloat16)
    tt_out = ttnn.experimental.slice_write(tt_in_bf8, tt_out, begins, ends, [1, 1, 1, 1])
    torch_out[slices] = expected_src
    assert_equal(torch_out, ttnn.to_torch(tt_out))

    # bfloat16 -> float32: falls back to RM and is rejected rather than copying mismatched tile bytes.
    tt_out_fp32 = ttnn.from_torch(
        torch.randn(out_shape, dtype=torch.float32),
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.float32,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_in_bf16 = ttnn.from_torch(
        torch_src, device=device, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    with expect_error(RuntimeError, "same element size"):
        ttnn.experimental.slice_write(tt_in_bf16, tt_out_fp32, begins, ends, [1, 1, 1, 1])


def test_slice_write_tiled_interleaved_tiny_tile_and_oob_rejected(device, expect_error):
    """Verify non-32x32 tiles use tile-accurate byte sizes and out-of-bounds logical/padded ends are rejected."""
    torch.manual_seed(7)
    tiny_tile = ttnn.Tile((16, 32))
    torch_out = torch.randn((1, 2, 64, 64), dtype=torch.bfloat16)
    torch_src = torch.randn((1, 1, 32, 32), dtype=torch.bfloat16)
    tt_out = ttnn.from_torch(
        torch_out,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        tile=tiny_tile,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_in = ttnn.from_torch(
        torch_src,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        tile=tiny_tile,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    out_addr = tt_out.buffer_address()

    ttnn.experimental.slice_write(tt_in, tt_out, [0, 1, 16, 32], [1, 2, 48, 64], [1, 1, 1, 1])
    assert tt_out.buffer_address() == out_addr
    torch_out[:, 1:2, 16:48, 32:64] = torch_src
    assert_equal(torch_out, ttnn.to_torch(tt_out))

    # Out-of-bounds slice_end must be rejected (including on logical vs padded bounds).
    with expect_error(RuntimeError, "End 80 must be less than or equal to output logical shape 64"):
        ttnn.experimental.slice_write(tt_in, tt_out, [0, 1, 48, 32], [1, 2, 80, 64], [1, 1, 1, 1])

    torch_padded_out = torch.randn((100, 70), dtype=torch.bfloat16)
    torch_padded_src = torch.randn((32, 32), dtype=torch.bfloat16)
    tt_padded_out = ttnn.from_torch(
        torch_padded_out,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_padded_src = ttnn.from_torch(
        torch_padded_src,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    with expect_error(RuntimeError, "End 128 must be less than or equal to output logical shape 100"):
        ttnn.experimental.slice_write(tt_padded_src, tt_padded_out, [96, 32], [128, 64], [1, 1])


def test_slice_write_tiled_interleaved_multi_burst(device):
    """Exercise >= 33 tiles per core (multiple full bursts + partial tail) with nonzero offsets."""
    torch.manual_seed(99)
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    tiles_per_core = 33
    src_h_tiles = num_cores
    src_w_tiles = tiles_per_core
    out_h_tiles = src_h_tiles + 2
    out_w_tiles = src_w_tiles + 2

    torch_out = torch.randn((out_h_tiles * 32, out_w_tiles * 32), dtype=torch.bfloat16)
    torch_src = torch.randn((src_h_tiles * 32, src_w_tiles * 32), dtype=torch.bfloat16)
    tt_out = ttnn.from_torch(
        torch_out,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tt_in = ttnn.from_torch(
        torch_src,
        device=device,
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    out_addr = tt_out.buffer_address()

    begins = [32, 32]
    ends = [(src_h_tiles + 1) * 32, (src_w_tiles + 1) * 32]
    ttnn.experimental.slice_write(tt_in, tt_out, begins, ends, [1, 1])

    assert tt_out.buffer_address() == out_addr
    torch_out[begins[0] : ends[0], begins[1] : ends[1]] = torch_src
    assert_equal(torch_out, ttnn.to_torch(tt_out))


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_slice_write_last_dim_strided_keeps_gaps(layout, device):
    """The elements between strided last-dim elements must keep their previous values.

    The writer reads each 16-byte output row back into L1 before filling it. With rows packed 16 bytes apart, every
    second row was read to an L1 address that did not match the 32-byte alignment of its DRAM page, and garbage was
    written into the gaps (issue #69346).
    """
    torch.manual_seed(0)
    out_shape = [256, 16, 8, 16, 8]
    begins = [84, 7, 4, 0, 0]
    ends = [226, 16, 6, 6, 7]
    strides = [40, 3, 2, 1, 6]
    slices = tuple(slice(b, e, s) for b, e, s in zip(begins, ends, strides))
    torch_out = torch.randn(out_shape, dtype=torch.bfloat16)
    torch_src = torch.randn(torch_out[slices].shape, dtype=torch.bfloat16)
    torch_ref = torch_out.clone()
    torch_ref[slices] = torch_src

    def allocate():
        tt_out = ttnn.from_torch(torch_out, device=device, layout=layout, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        tt_in = ttnn.from_torch(torch_src, device=device, layout=layout, memory_config=ttnn.L1_MEMORY_CONFIG)
        return tt_in, tt_out

    tt_in_a, tt_out_a = allocate()
    ttnn.experimental.slice_write(tt_in_a, tt_out_a, begins, ends, strides)
    assert_equal(torch_ref, ttnn.to_torch(tt_out_a))

    # A second allocation of the same spec must hit the cached program and still write the new buffers.
    tt_in_b, tt_out_b = allocate()
    assert tt_in_b.buffer_address() != tt_in_a.buffer_address(), "second input must land at a new address"
    assert tt_out_b.buffer_address() != tt_out_a.buffer_address(), "second output must land at a new address"
    entries = device.num_program_cache_entries()
    ttnn.experimental.slice_write(tt_in_b, tt_out_b, begins, ends, strides)
    assert device.num_program_cache_entries() == entries
    assert_equal(torch_ref, ttnn.to_torch(tt_out_b))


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


@pytest.mark.parametrize("out_mem_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["out_l1", "out_dram"])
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
