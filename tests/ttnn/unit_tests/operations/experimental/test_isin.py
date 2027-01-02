# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch
import ttnn


def _isin_matches(dtype, invert, device):
    # 190 is not a multiple of the uint32 width, and matches sit in the second half.
    elements = torch.arange(190, dtype=torch.int64)
    test_elements = torch.arange(100, 190, 7, dtype=torch.int64)
    elements_ttnn = ttnn.from_torch(elements, device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
    test_elements_ttnn = ttnn.from_torch(test_elements, device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)

    torch_result = torch.isin(elements, test_elements, invert=invert)
    ttnn_result = ttnn.to_torch(ttnn.experimental.isin(elements_ttnn, test_elements_ttnn, invert=invert))
    assert ttnn_result.shape == torch_result.shape
    assert torch.equal(ttnn_result != 0, torch_result)


@pytest.mark.merge_gate
@pytest.mark.parametrize("dtype", [ttnn.uint16, ttnn.uint8, ttnn.bfloat16])
@pytest.mark.parametrize("invert", [False, True])
def test_isin_narrow_dtype_writes_uint32_mask(dtype, invert, device):
    _isin_matches(dtype, invert, device)


@pytest.mark.merge_gate
# Sizes just past each dtype's single-subchunk limit on WH, so a later subchunk is written at a non-zero offset.
@pytest.mark.parametrize("dtype, size", [(ttnn.uint16, 160000), (ttnn.bfloat16, 160000), (ttnn.uint8, 210000)])
def test_isin_spans_two_subchunks(dtype, size, device):
    elements = torch.arange(size, dtype=torch.int64) % 250  # exact in uint8 and bfloat16
    test_elements = torch.tensor([0, 17, 100, 249], dtype=torch.int64)
    torch_dtype = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.int64
    elements_ttnn = ttnn.from_torch(elements.to(torch_dtype), device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)
    test_elements_ttnn = ttnn.from_torch(
        test_elements.to(torch_dtype), device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT
    )

    torch_result = torch.isin(elements, test_elements)
    ttnn_result = ttnn.to_torch(ttnn.experimental.isin(elements_ttnn, test_elements_ttnn))
    assert torch.equal(ttnn_result != 0, torch_result)


def _assert_int32_isin(elements, test_elements, invert, device):
    elements_ttnn = ttnn.from_torch(elements, device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
    test_elements_ttnn = ttnn.from_torch(test_elements, device=device, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)

    torch_result = torch.isin(elements, test_elements, invert=invert)
    ttnn_result = ttnn.to_torch(ttnn.experimental.isin(elements_ttnn, test_elements_ttnn, invert=invert))
    assert torch.equal(ttnn_result != 0, torch_result)


# More int32 values per core than one L1 chunk holds, ending in a partial chunk.
@pytest.mark.parametrize("invert", [False, True])
def test_isin_elements_span_several_chunks_per_core(invert, device):
    grid = device.compute_with_storage_grid_size()
    elements = torch.arange(grid.x * grid.y * 2**17 + 37, dtype=torch.int64) % 1009
    test_elements = torch.arange(0, 1009, 17, dtype=torch.int64)
    _assert_int32_isin(elements, test_elements, invert, device)


# More int32 test values than one L1 chunk holds; some elements match only in the partial final test chunk.
@pytest.mark.parametrize("invert", [False, True])
def test_isin_test_elements_span_several_chunks(invert, device):
    test_elements = torch.arange(3 * 2**17 + 37, dtype=torch.int64) * 2
    first, last = test_elements[:64], test_elements[-64:]
    elements = torch.cat([torch.stack([first, last, first + 1], dim=1).flatten(), last[-5:]])
    _assert_int32_isin(elements, test_elements, invert, device)


@pytest.mark.parametrize(
    "case, message",
    [
        ("host_elements", "Elements tensor is not on a device"),
        ("deallocated_elements", "Elements tensor's buffer is null"),
        ("host_test_elements", "Test elements tensor is not on a device"),
        ("deallocated_test_elements", "Test elements tensor's buffer is null"),
    ],
)
def test_isin_rejects_inputs_not_on_device(case, message, expect_error, device):
    elements = torch.arange(100, dtype=torch.int32)
    test_elements = torch.tensor([3, 5, 7], dtype=torch.int32)
    elements_ttnn = ttnn.from_torch(elements, dtype=ttnn.int32, device=None if case == "host_elements" else device)
    test_elements_ttnn = ttnn.from_torch(
        test_elements, dtype=ttnn.int32, device=None if case == "host_test_elements" else device
    )
    if case == "deallocated_elements":
        ttnn.deallocate(elements_ttnn)
    elif case == "deallocated_test_elements":
        ttnn.deallocate(test_elements_ttnn)

    with expect_error(RuntimeError, message):
        ttnn.experimental.isin(elements_ttnn, test_elements_ttnn)


@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_isin_rejects_block_float(dtype, expect_error, device):
    values = ttnn.from_torch(torch.ones(32, 32), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    with expect_error(RuntimeError, "is not supported"):
        ttnn.experimental.isin(values, values)


@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("shape", [[0], [2, 0, 3]])
def test_isin_empty_elements(shape, layout, use_out, device):
    elements = ttnn.from_torch(torch.zeros(shape, dtype=torch.int32), dtype=ttnn.int32, layout=layout, device=device)
    test_elements = ttnn.from_torch(torch.tensor([0, 1], dtype=torch.int32), dtype=ttnn.int32, device=device)
    out = (
        ttnn.from_torch(torch.zeros(shape, dtype=torch.int64), dtype=ttnn.uint32, layout=layout, device=device)
        if use_out
        else None
    )

    result = ttnn.experimental.isin(elements, test_elements, out=out)

    assert result.dtype == ttnn.uint32
    assert result.layout == layout
    assert list(result.shape) == shape


@pytest.mark.parametrize(
    "out_dtype, out_shape, message",
    [
        (ttnn.int32, [0], "should be of uint32 dtype"),
        (ttnn.uint32, [4], "should be empty"),
    ],
)
def test_isin_empty_elements_rejects_unfit_out(out_dtype, out_shape, message, expect_error, device):
    elements = ttnn.from_torch(torch.zeros([0], dtype=torch.int32), dtype=ttnn.int32, device=device)
    test_elements = ttnn.from_torch(torch.tensor([0, 1], dtype=torch.int32), dtype=ttnn.int32, device=device)
    out = ttnn.from_torch(torch.zeros(out_shape, dtype=torch.int64), dtype=out_dtype, device=device)

    with expect_error(RuntimeError, message):
        ttnn.experimental.isin(elements, test_elements, out=out)


TORCH_DTYPE = {
    ttnn.int32: torch.int32,
    ttnn.uint32: torch.int64,
    ttnn.float32: torch.float32,
    ttnn.uint16: torch.int32,
    ttnn.bfloat16: torch.bfloat16,
    ttnn.uint8: torch.uint8,
}
VALUE_RANGE = {
    ttnn.int32: (-(2**31), 2**31 - 1),
    ttnn.uint32: (0, 2**32 - 1),
    ttnn.float32: (-(2**20), 2**20),
    ttnn.uint16: (0, 2**16 - 1),
    ttnn.bfloat16: (-(2**7), 2**7),
    ttnn.uint8: (0, 2**8 - 1),
}

# (elements, test elements) per core count, around the thresholds that select each of the three paths.
SIZES = {
    "one_test_value": lambda cores: (cores * 1024, 1),
    "little_work": lambda cores: (63, 16),
    "few_test_values": lambda cores: (cores * 1024 - 7, 16),
    "few_test_values_wide": lambda cores: (cores * 2048, 100),
    "many_test_values": lambda cores: (cores * 64 + 5, 1000),
    "many_test_values_wide": lambda cores: (cores * 1024, 300),
}


def _sizes(name, device):
    grid = device.compute_with_storage_grid_size()
    return SIZES[name](grid.x * grid.y)


def _run(elements, test_elements, dtype, invert, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    elements_ttnn = ttnn.from_torch(
        elements, device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config
    )
    test_elements_ttnn = ttnn.from_torch(
        test_elements, device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=memory_config
    )
    result = ttnn.to_torch(ttnn.experimental.isin(elements_ttnn, test_elements_ttnn, invert=invert)).to(torch.int64)
    assert torch.all((result == 0) | (result == 0xFFFFFFFF))
    return result != 0


def _expected(elements, test_elements, invert):
    if elements.dtype == torch.bfloat16:
        elements, test_elements = elements.float(), test_elements.float()
    return torch.isin(elements, test_elements, invert=invert)


def _random(dtype, size, generator):
    low, high = VALUE_RANGE[dtype]
    values = torch.randint(low, high, (size,), generator=generator, dtype=torch.int64)
    return values.to(TORCH_DTYPE[dtype])


@pytest.mark.parametrize("dtype", list(TORCH_DTYPE))
@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("sizes", list(SIZES))
def test_isin_paths_match_torch(dtype, invert, sizes, device):
    elements_size, test_elements_size = _sizes(sizes, device)
    generator = torch.Generator().manual_seed(elements_size * 7 + test_elements_size)
    test_elements = _random(dtype, test_elements_size, generator)
    elements = _random(dtype, elements_size, generator)
    # about half of the elements are present
    take = torch.randint(0, test_elements_size, (elements_size // 2,), generator=generator)
    elements[: elements_size // 2] = test_elements[take]
    assert torch.equal(_run(elements, test_elements, dtype, invert, device), _expected(elements, test_elements, invert))


def _special_case(values, test_values, filler_start, sizes, device):
    """values repeated to the elements size; test_values followed by distinct fillers that match none of them."""
    elements_size, test_elements_size = _sizes(sizes, device)
    elements = torch.tensor(values * (elements_size // len(values) + 1))[:elements_size]
    fillers = filler_start + torch.arange(test_elements_size - len(test_values), dtype=torch.int64)
    return elements, torch.cat([torch.tensor(test_values, dtype=elements.dtype), fillers.to(elements.dtype)])


SPECIAL = [-0.0, 0.0, float("nan"), -float("nan"), 1.0, -1.0, float("inf"), -float("inf"), 2.5]


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16])
@pytest.mark.parametrize("test_values", [[0.0], [-0.0], [float("nan"), 1.0], [float("inf"), -float("inf"), 2.5]])
@pytest.mark.parametrize("sizes", ["few_test_values", "many_test_values"])
@pytest.mark.parametrize("invert", [False, True])
def test_isin_paths_signed_zero_nan_inf(dtype, test_values, sizes, invert, device):
    elements, test_elements = _special_case(SPECIAL, test_values, 10, sizes, device)
    elements, test_elements = elements.to(TORCH_DTYPE[dtype]), test_elements.to(TORCH_DTYPE[dtype])
    assert torch.equal(_run(elements, test_elements, dtype, invert, device), _expected(elements, test_elements, invert))


# 0 marks an empty hash slot and -1 is all ones, so both need their own handling.
@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.uint32])
@pytest.mark.parametrize("test_values", [[0], [-1], [0, -1, 5], [7]])
@pytest.mark.parametrize("sizes", ["few_test_values", "many_test_values"])
def test_isin_paths_zero_and_all_ones(dtype, test_values, sizes, device):
    mask = 0xFFFFFFFF if dtype == ttnn.uint32 else -1
    elements, test_elements = _special_case([0, -1, 5, 7, 1, -2], test_values, 1000, sizes, device)
    elements, test_elements = (elements & mask).to(TORCH_DTYPE[dtype]), (test_elements & mask).to(TORCH_DTYPE[dtype])
    assert torch.equal(_run(elements, test_elements, dtype, False, device), _expected(elements, test_elements, False))


def _fits_in_l1(dtype, size, device):
    """Whether size values of dtype, their uint32 mask and 16 test values fit in L1 together."""
    tensors = []
    try:
        for tensor_dtype, tensor_size in ((dtype, size), (ttnn.uint32, size), (dtype, 16)):
            values = torch.zeros(tensor_size, dtype=TORCH_DTYPE[tensor_dtype])
            tensors.append(
                ttnn.from_torch(
                    values,
                    device=device,
                    dtype=tensor_dtype,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )
            )
        return True
    except RuntimeError:
        return False
    finally:
        for tensor in tensors:
            ttnn.deallocate(tensor)


# Inputs in L1 so large that the L1 left over is only a little more than the multi-core compare needs on each core.
@pytest.mark.parametrize("dtype", list(TORCH_DTYPE))
def test_isin_paths_large_l1_inputs(dtype, device):
    grid = device.compute_with_storage_grid_size()
    low, high = 64, 128
    while _fits_in_l1(dtype, high, device):
        low, high = high, 2 * high
    while high - low > 64:
        middle = (low + high) // 2 // 64 * 64
        low, high = (middle, high) if _fits_in_l1(dtype, middle, device) else (low, middle)
    elements_size = int(low * (1 - 1.25 / (grid.x * grid.y))) // 64 * 64
    generator = torch.Generator().manual_seed(elements_size)
    test_elements = _random(dtype, 16, generator)
    elements = _random(dtype, elements_size, generator)
    take = torch.randint(0, 16, (elements_size // 2,), generator=generator)
    elements[: elements_size // 2] = test_elements[take]
    result = _run(elements, test_elements, dtype, False, device, ttnn.L1_MEMORY_CONFIG)
    assert torch.equal(result, _expected(elements, test_elements, False))


# More test values than one hash table holds, so the set is built and probed in several pieces.
@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.uint32, ttnn.float32])
def test_isin_paths_long_test_elements(dtype, device):
    generator = torch.Generator().manual_seed(5)
    test_elements = torch.randperm(600000, generator=generator)[:400000].to(torch.int64) * 3 + 1
    elements = torch.cat([test_elements[::5000], test_elements[-7:], torch.tensor([0, 2, 5, 1799999])])
    test_elements, elements = test_elements.to(TORCH_DTYPE[dtype]), elements.to(TORCH_DTYPE[dtype])
    for invert in (False, True):
        assert torch.equal(
            _run(elements, test_elements, dtype, invert, device), _expected(elements, test_elements, invert)
        )


MEMORY_KINDS = ["dram", "l1", "height_l1", "width_l1", "block_l1", "height_dram", "width_dram", "nd_l1", "nd_dram"]
SHAPE = [64, 128]


def _cores(end_x, end_y):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(end_x, end_y))})


# Grids of at most 2x2 cores and 4 DRAM banks, which every card has.
def _memory_config(kind, shape):
    if kind == "dram":
        return ttnn.DRAM_MEMORY_CONFIG
    if kind == "l1":
        return ttnn.L1_MEMORY_CONFIG
    if kind.startswith("nd_"):
        shard = [1] * (len(shape) - 2) + [shape[-2] // 2, shape[-1] // 2]
        buffer_type, cores = (
            (ttnn.BufferType.L1, _cores(1, 1)) if kind == "nd_l1" else (ttnn.BufferType.DRAM, _cores(3, 0))
        )
        return ttnn.MemoryConfig(buffer_type, ttnn.NdShardSpec(ttnn.Shape(shard), cores))
    height, width = math.prod(shape[:-1]), shape[-1]
    memory_layout, buffer_type, cores, shard = {
        "height_l1": (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, _cores(1, 0), [height // 2, width]),
        "width_l1": (ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, _cores(3, 0), [height, width // 4]),
        "block_l1": (
            ttnn.TensorMemoryLayout.BLOCK_SHARDED,
            ttnn.BufferType.L1,
            _cores(1, 1),
            [height // 2, width // 2],
        ),
        "height_dram": (
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.DRAM,
            _cores(1, 0),
            [height // 2, width],
        ),
        "width_dram": (ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, _cores(3, 0), [height, width // 4]),
    }[kind]
    return ttnn.MemoryConfig(memory_layout, buffer_type, ttnn.ShardSpec(cores, shard, ttnn.ShardOrientation.ROW_MAJOR))


def _to_device(values, dtype, layout, memory_config, device):
    return ttnn.to_memory_config(ttnn.from_torch(values, dtype=dtype, layout=layout, device=device), memory_config)


def _values(shape, dtype):
    generator = torch.Generator().manual_seed(0)
    elements = torch.randint(-40, 40, shape, generator=generator)
    test_elements = torch.randint(-20, 20, shape, generator=generator) * 2
    return elements.to(TORCH_DTYPE[dtype]), test_elements.to(TORCH_DTYPE[dtype])


def _mask(result):
    values = ttnn.to_torch(result).to(torch.int64)
    assert torch.all((values == 0) | (values == 0xFFFFFFFF))
    return values != 0


def _assert_memory_config(tensor, expected):
    if expected.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED:
        # An ND shard spec that is also a valid block-sharded layout is reported as BLOCK_SHARDED.
        assert tensor.memory_config().is_sharded()
        assert tensor.memory_config().buffer_type == expected.buffer_type
    else:
        assert tensor.memory_config() == expected


@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.bfloat16])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize(
    "kind, shape",
    [(kind, SHAPE) for kind in MEMORY_KINDS[1:]] + [("nd_l1", [2, *SHAPE]), ("nd_dram", [2, *SHAPE])],
)
def test_isin_inputs_in_any_memory(kind, shape, layout, dtype, device):
    elements, test_elements = _values(shape, dtype)
    memory_config = _memory_config(kind, shape)
    elements_ttnn = _to_device(elements, dtype, layout, memory_config, device)
    test_elements_ttnn = _to_device(test_elements, dtype, layout, memory_config, device)

    result = ttnn.experimental.isin(elements_ttnn, test_elements_ttnn)

    assert list(result.shape) == shape
    assert result.layout == layout
    _assert_memory_config(result, elements_ttnn.memory_config())
    assert torch.equal(_mask(result), _expected(elements, test_elements, False))


@pytest.mark.parametrize(
    "elements_kind, test_elements_kind", [("block_l1", "dram"), ("dram", "width_l1"), ("height_dram", "l1")]
)
def test_isin_inputs_in_different_memories(elements_kind, test_elements_kind, device):
    elements, test_elements = _values(SHAPE, ttnn.int32)
    elements_ttnn = _to_device(
        elements, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, _memory_config(elements_kind, SHAPE), device
    )
    test_elements_ttnn = _to_device(
        test_elements, ttnn.int32, ttnn.TILE_LAYOUT, _memory_config(test_elements_kind, SHAPE), device
    )

    result = ttnn.experimental.isin(elements_ttnn, test_elements_ttnn, invert=True)

    _assert_memory_config(result, elements_ttnn.memory_config())
    assert torch.equal(_mask(result), _expected(elements, test_elements, True))


# Flattened in L1, this input would be a single 1 MB page held in every bank.
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_isin_large_multi_dim_l1_input(layout, device):
    elements, test_elements = _values([256, 1024], ttnn.int32)
    test_elements = test_elements.flatten()[:16]
    elements_ttnn = _to_device(elements, ttnn.int32, layout, ttnn.L1_MEMORY_CONFIG, device)
    test_elements_ttnn = ttnn.from_torch(test_elements, dtype=ttnn.int32, device=device)

    result = ttnn.experimental.isin(elements_ttnn, test_elements_ttnn)

    assert result.memory_config() == ttnn.L1_MEMORY_CONFIG
    assert torch.equal(_mask(result), _expected(elements, test_elements, False))


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("kind", MEMORY_KINDS)
def test_isin_output_memory_config(kind, layout, device):
    elements, test_elements = _values(SHAPE, ttnn.int32)
    elements_ttnn = ttnn.from_torch(elements, dtype=ttnn.int32, layout=layout, device=device)
    test_elements_ttnn = ttnn.from_torch(test_elements, dtype=ttnn.int32, layout=layout, device=device)
    memory_config = _memory_config(kind, SHAPE)

    result = ttnn.experimental.isin(elements_ttnn, test_elements_ttnn, memory_config=memory_config)

    assert list(result.shape) == SHAPE
    assert result.layout == layout
    _assert_memory_config(result, memory_config)
    assert torch.equal(_mask(result), _expected(elements, test_elements, False))


@pytest.mark.parametrize("out_layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("kind", MEMORY_KINDS)
def test_isin_out_in_any_layout_and_memory(kind, out_layout, device):
    elements, test_elements = _values(SHAPE, ttnn.int32)
    elements_ttnn = ttnn.from_torch(elements, dtype=ttnn.int32, device=device)
    test_elements_ttnn = ttnn.from_torch(test_elements, dtype=ttnn.int32, device=device)
    out = _to_device(
        torch.zeros(SHAPE, dtype=torch.int64), ttnn.uint32, out_layout, _memory_config(kind, SHAPE), device
    )
    address = out.buffer_address()

    result = ttnn.experimental.isin(elements_ttnn, test_elements_ttnn, out=out)

    assert result.buffer_address() == address
    assert torch.equal(_mask(out), _expected(elements, test_elements, False))


@pytest.mark.parametrize("kind", ["dram", "l1"])
def test_isin_flat_out(kind, device):
    elements, test_elements = _values(SHAPE, ttnn.int32)
    elements_ttnn = ttnn.from_torch(elements, dtype=ttnn.int32, device=device)
    test_elements_ttnn = ttnn.from_torch(test_elements, dtype=ttnn.int32, device=device)
    out = ttnn.from_torch(
        torch.zeros([math.prod(SHAPE)], dtype=torch.int64),
        dtype=ttnn.uint32,
        device=device,
        memory_config=_memory_config(kind, SHAPE),
    )

    result = ttnn.experimental.isin(elements_ttnn, test_elements_ttnn, out=out)

    expected = _expected(elements, test_elements, False)
    assert torch.equal(_mask(out), expected.flatten())
    assert list(result.shape) == SHAPE
    assert torch.equal(_mask(result), expected)


@pytest.mark.parametrize(
    "out_dtype, out_shape, message",
    [
        (ttnn.uint32, [32, 128], "must have the shape of elements"),
        (ttnn.uint32, [128, 64], "must have the shape of elements"),
        (ttnn.int32, SHAPE, "should be of uint32 dtype"),
    ],
)
def test_isin_rejects_unfit_out(out_dtype, out_shape, message, expect_error, device):
    elements, test_elements = _values(SHAPE, ttnn.int32)
    elements_ttnn = ttnn.from_torch(elements, dtype=ttnn.int32, device=device)
    test_elements_ttnn = ttnn.from_torch(test_elements, dtype=ttnn.int32, device=device)
    out = ttnn.from_torch(torch.zeros(out_shape, dtype=torch.int64), dtype=out_dtype, device=device)

    with expect_error(RuntimeError, message):
        ttnn.experimental.isin(elements_ttnn, test_elements_ttnn, out=out)


def test_isin_out_takes_precedence_over_memory_config(device):
    elements, test_elements = _values(SHAPE, ttnn.int32)
    elements_ttnn = ttnn.from_torch(elements, dtype=ttnn.int32, device=device)
    test_elements_ttnn = ttnn.from_torch(test_elements, dtype=ttnn.int32, device=device)
    out = ttnn.from_torch(torch.zeros(SHAPE, dtype=torch.int64), dtype=ttnn.uint32, device=device)

    result = ttnn.experimental.isin(elements_ttnn, test_elements_ttnn, out=out, memory_config=ttnn.L1_MEMORY_CONFIG)

    assert result.buffer_address() == out.buffer_address()
    assert result.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    assert torch.equal(_mask(result), _expected(elements, test_elements, False))


def test_isin_empty_elements_memory_config(device):
    elements = ttnn.from_torch(torch.zeros([0], dtype=torch.int32), dtype=ttnn.int32, device=device)
    test_elements = ttnn.from_torch(torch.tensor([0, 1], dtype=torch.int32), dtype=ttnn.int32, device=device)

    result = ttnn.experimental.isin(elements, test_elements, memory_config=ttnn.L1_MEMORY_CONFIG)

    assert result.dtype == ttnn.uint32
    assert list(result.shape) == [0]
    assert result.memory_config() == ttnn.L1_MEMORY_CONFIG
