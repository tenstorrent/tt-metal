# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

# Each of these zero-volume inputs used to reach an integer division by an empty dim on the host (SIGFPE), index an
# empty core list (SIGSEGV), fail to compile a kernel, or read input pages that do not exist. torch returns an empty
# result for the zero-volume ones, and pad of an empty tensor is all padding.

TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _grid(x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})


def _shards(layout, x1, y1, shape):
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(_grid(x1, y1), shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


HEIGHT_SHARDED = _shards(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 1, 0, [32, 64])
BLOCK_SHARDED = _shards(ttnn.TensorMemoryLayout.BLOCK_SHARDED, 1, 1, [32, 32])


def _to_device(device, src, layout=TILE, memory_config=DRAM, dtype=ttnn.bfloat16):
    return ttnn.from_torch(src, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _ints(shape, offset=0):
    n = 1
    for d in shape:
        n *= d
    return (torch.arange(n) % 251 - 125 + offset).reshape(shape).to(torch.bfloat16)


@pytest.mark.parametrize("shape", [[1, 1, 0, 16], [1, 1, 16, 0]], ids=["h0", "w0"])
def test_transpose_row_major_zero_volume(device, shape):
    out = ttnn.transpose(_to_device(device, _ints(shape), RM), -2, -1)
    assert list(out.shape) == [shape[0], shape[1], shape[3], shape[2]]


def test_permute_row_major_zero_last_dim_kept(device):
    out = ttnn.permute(_to_device(device, _ints([1, 2, 16, 0]), RM), (0, 2, 1, 3))
    assert list(out.shape) == [1, 16, 2, 0]


# 8- and 16-wide bfloat16 rows are 16 and 32 B. A row below the DRAM alignment (32 B on Wormhole, 64 B on Blackhole)
# makes concat transpose to [1, 1, width, 0] and concatenate along dim -2, which the concat device op itself runs.
@pytest.mark.parametrize("width", [8, 16])
@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
def test_concat_last_dim_zero_height(device, layout, width):
    xs = [_to_device(device, _ints([1, 1, 0, width], i), layout) for i in range(2)]
    assert list(ttnn.concat(xs, dim=-1).shape) == [1, 1, 0, 2 * width]


def test_embedding_row_major_zero_width_weight(device):
    idx = ttnn.from_torch(
        (torch.arange(32) * 3 % 8).reshape(1, 32).to(torch.int32),
        dtype=ttnn.uint32,
        layout=RM,
        device=device,
        memory_config=DRAM,
    )
    weight = _to_device(device, _ints([8, 0]), RM)
    assert list(ttnn.embedding(idx, weight, memory_config=DRAM).shape) == [1, 32, 0]


def test_repeat_tile_zero_volume_into_l1(device):
    x = _to_device(device, _ints([2, 0, 32, 32]))
    assert list(ttnn.repeat(x, [2, 1, 1, 1], memory_config=ttnn.L1_MEMORY_CONFIG).shape) == [4, 0, 32, 32]


@pytest.mark.parametrize("memory_config", [HEIGHT_SHARDED, BLOCK_SHARDED], ids=["height", "block"])
def test_interleaved_to_sharded_zero_volume(device, memory_config):
    out = ttnn.interleaved_to_sharded(_to_device(device, _ints([1, 1, 0, 64])), memory_config)
    assert list(out.shape) == [1, 1, 0, 64]
    assert out.memory_config().memory_layout == memory_config.memory_layout


@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
def test_sharded_to_interleaved_zero_volume(device, layout):
    x = _to_device(device, _ints([1, 1, 0, 64]), layout, HEIGHT_SHARDED)
    out = ttnn.sharded_to_interleaved(x, DRAM)
    assert list(out.shape) == [1, 1, 0, 64]
    assert not out.is_sharded()


def test_sharded_to_interleaved_partial_zero_volume_leaves_cache(device):
    x = _to_device(device, _ints([1, 1, 0, 64]), TILE, HEIGHT_SHARDED)
    cache_src = torch.full((1, 1, 128, 64), 3.0, dtype=torch.bfloat16)
    cache = _to_device(device, cache_src)
    ttnn.sharded_to_interleaved_partial(x, cache, 2, 0, memory_config=DRAM)
    assert torch.equal(ttnn.to_torch(cache), cache_src)


@pytest.mark.parametrize(
    "layout, input_config, output_config",
    [
        (TILE, DRAM, None),
        (RM, DRAM, None),
        (TILE, HEIGHT_SHARDED, DRAM),
        (TILE, HEIGHT_SHARDED, None),
    ],
    ids=["tile_dram", "rm_dram", "tile_sharded_to_dram", "tile_sharded"],
)
def test_pad_zero_volume_is_all_padding(device, layout, input_config, output_config):
    x = _to_device(device, _ints([1, 1, 0, 64]), layout, input_config)
    out = ttnn.pad(x, [(0, 0), (0, 0), (0, 32), (0, 0)], 1.0, memory_config=output_config)
    assert out.is_sharded() == (output_config is None and input_config.is_sharded())
    assert torch.equal(ttnn.to_torch(out), torch.ones((1, 1, 32, 64), dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "padding, output_shape",
    [([(0, 0), (0, 0), (0, 32), (0, 32)], [1, 1, 32, 96]), ([(0, 0), (0, 0), (0, 64), (0, 0)], [1, 1, 64, 64])],
    ids=["width", "height"],
)
def test_pad_zero_volume_sharded_grows_past_input_shard(device, padding, output_shape):
    # The input's [32, 64] shard does not fit the output, so without a memory_config the output gets a HEIGHT_SHARDED
    # spec of its own on the input's cores.
    x = _to_device(device, _ints([1, 1, 0, 64]), TILE, HEIGHT_SHARDED)
    out = ttnn.pad(x, padding, 1.0)
    assert out.is_sharded()
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert torch.equal(ttnn.to_torch(out), torch.ones(output_shape, dtype=torch.bfloat16))


# The zero-volume skip still runs each op's validation first.
def test_embedding_zero_width_weight_still_validated(device, expect_error):
    idx = ttnn.from_torch(torch.zeros(1, 32, dtype=torch.int32), dtype=ttnn.uint32, layout=RM, device=device)
    weight = _to_device(device, _ints([8, 0]), RM)
    with expect_error(RuntimeError, "Weight tensor must have 2 embeddings for BINARY Embeddings Type"):
        ttnn.embedding(idx, weight, embeddings_type=ttnn.EmbeddingsType.BINARY, memory_config=DRAM)


def test_sharded_to_interleaved_partial_zero_volume_still_validated(device, expect_error):
    x = _to_device(device, _ints([1, 1, 0, 64]), TILE, HEIGHT_SHARDED)
    cache = _to_device(device, torch.zeros((1, 1, 128, 64), dtype=torch.bfloat16))
    with expect_error(RuntimeError, "Slice index and num_slices don't match"):
        ttnn.sharded_to_interleaved_partial(x, cache, 2, 2, memory_config=DRAM)


@pytest.mark.parametrize("device_params", [{"trace_region_size": 32768}], indirect=True)
@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
def test_pad_zero_volume_trace(device, layout):
    # The padding must be written on device: trace capture rejects a host upload.
    x = _to_device(device, _ints([1, 1, 0, 64]), layout)
    ttnn.pad(x, [(0, 0), (0, 0), (0, 32), (0, 0)], 1.0)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    out = ttnn.pad(x, [(0, 0), (0, 0), (0, 32), (0, 0)], 1.0)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
    ttnn.release_trace(device, trace_id)
    assert torch.equal(ttnn.to_torch(out), torch.ones((1, 1, 32, 64), dtype=torch.bfloat16))


def test_pad_zero_volume_still_empty_keeps_requested_sharding(device):
    # Padding only the width leaves the output empty: it is allocated in the requested sharded config, not interleaved.
    x = _to_device(device, _ints([1, 1, 0, 64]), TILE, HEIGHT_SHARDED)
    out = ttnn.pad(
        x,
        [(0, 0), (0, 0), (0, 0), (0, 32)],
        1.0,
        memory_config=_shards(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 1, 0, [32, 96]),
    )
    assert list(out.shape) == [1, 1, 0, 96]
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED


def test_pad_zero_volume_uint16_rounds_like_native_pad(device):
    # Native pad converts the value for UINT16 with float_to_uint16, which rounds 1.75 to 2.
    x = ttnn.from_torch(torch.zeros((1, 1, 0, 64), dtype=torch.int32), dtype=ttnn.uint16, layout=TILE, device=device)
    out = ttnn.pad(x, [(0, 0), (0, 0), (0, 32), (0, 0)], 1.75)
    assert torch.equal(ttnn.to_torch(out).to(torch.int32), torch.full((1, 1, 32, 64), 2, dtype=torch.int32))


L1 = ttnn.L1_MEMORY_CONFIG
_repeat_native = ttnn._ttnn.operations.data_movement.repeat_force_native


@pytest.mark.parametrize(
    "shape",
    [[4, 0], [0, 32], [2, 0, 32, 32], [0, 0], [1, 1, 32, 0]],
    ids=["4x0", "0x32", "2x0x32x32", "0x0", "w0"],
)
@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
def test_clone_zero_volume(device, shape, layout):
    # The row-major clone factory divides by the last logical dim.
    out = ttnn.clone(_to_device(device, _ints(shape), layout))
    ttnn.synchronize_device(device)
    assert list(out.shape) == shape
    assert out.layout == layout


def test_clone_zero_volume_keeps_requested_dtype_and_memory_config(device):
    out = ttnn.clone(_to_device(device, _ints([2, 0, 32, 32])), dtype=ttnn.float32, memory_config=L1)
    assert list(out.shape) == [2, 0, 32, 32]
    assert out.dtype == ttnn.float32
    assert out.memory_config().buffer_type == ttnn.BufferType.L1


def test_clone_zero_volume_keeps_sharding(device):
    x = _to_device(device, _ints([1, 1, 0, 64]), TILE, HEIGHT_SHARDED)
    out = ttnn.clone(x)
    assert list(out.shape) == [1, 1, 0, 64]
    assert out.memory_config() == x.memory_config()


# ttnn.repeat sends most empty inputs to codegen, which already skips them, so force the native implementation too.
@pytest.mark.parametrize("repeat", [ttnn.repeat, _repeat_native], ids=["routed", "native"])
@pytest.mark.parametrize(
    "shape, repeats, layout",
    [
        ([4, 0], [1, 2], RM),
        ([4, 0], [2, 1], RM),
        ([0, 32], [2, 1], RM),
        ([4, 0], [1, 1], RM),
        ([1, 1, 1, 4, 0], [1, 1, 1, 1, 2], RM),
        ([2, 0, 32, 32], [2, 1, 1, 1], TILE),
        ([2, 0, 32, 32], [1, 1, 2, 2], TILE),
        ([0, 29], [2, 2], TILE),
        ([1, 1, 1, 0, 32], [2, 1, 1, 1, 1], TILE),
        ([0], [1], TILE),
    ],
    ids=[
        "4x0_w",
        "4x0_h",
        "0x32_h",
        "4x0_ones",
        "rank5",
        "tile",
        "tile_hw",
        "tile_unaligned",
        "tile_rank5",
        "tile_rank1",
    ],
)
def test_repeat_zero_volume(device, repeat, shape, repeats, layout):
    out = repeat(_to_device(device, _ints(shape), layout), repeats)
    ttnn.synchronize_device(device)
    assert list(out.shape) == list(_ints(shape).repeat(*repeats).shape)
    assert out.layout == layout
    assert out.dtype == ttnn.bfloat16


@pytest.mark.parametrize("repeat", [ttnn.repeat, _repeat_native], ids=["routed", "native"])
@pytest.mark.parametrize("layout", [TILE, RM], ids=["tile", "rm"])
@pytest.mark.parametrize("repeats", [[2, 1, 1, 1], [1, 1, 1, 1]], ids=["batch", "ones"])
def test_repeat_zero_volume_keeps_requested_memory_config(device, repeat, layout, repeats):
    x = _to_device(device, _ints([2, 0, 32, 32]), layout)
    out = repeat(x, repeats, memory_config=L1)
    assert list(out.shape) == [2 * repeats[0], 0, 32, 32]
    assert out.layout == layout
    assert out.memory_config().buffer_type == ttnn.BufferType.L1


# A sharded request without a shard spec has no spec to derive for an empty output, so it lands interleaved.
@pytest.mark.parametrize("repeat", [ttnn.repeat, _repeat_native], ids=["routed", "native"])
def test_repeat_zero_volume_sharded_request_without_shard_spec(device, repeat):
    x = _to_device(device, _ints([2, 0, 32, 32]))
    requested = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1)
    out = repeat(x, [2, 1, 1, 1], memory_config=requested)
    assert list(out.shape) == [4, 0, 32, 32]
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert out.memory_config().buffer_type == ttnn.BufferType.L1


@pytest.mark.parametrize("repeat", [ttnn.repeat, _repeat_native], ids=["routed", "native"])
def test_repeat_zero_volume_sharded_input(device, repeat):
    out = repeat(_to_device(device, _ints([1, 1, 0, 64]), TILE, HEIGHT_SHARDED), [2, 1, 1, 1])
    assert list(out.shape) == [2, 1, 0, 64]


@pytest.mark.parametrize(
    "shape, repeats, out_shape, layout",
    [
        ([4, 0], [2, 1], [8, 0], RM),
        ([2, 0, 32, 32], [2, 1, 1, 1], [4, 0, 32, 32], TILE),
        ([1, 1, 1, 4, 0], [1, 1, 1, 1, 2], [1, 1, 1, 4, 0], RM),
        ([4, 0], [1, 1], [4, 0], RM),
    ],
    ids=["rm", "tile", "rank5", "ones"],
)
def test_repeat_zero_volume_preallocated_output(device, shape, repeats, out_shape, layout):
    output = _to_device(device, _ints(out_shape), layout, L1)
    result = ttnn.repeat(_to_device(device, _ints(shape), layout), repeats, optional_output_tensor=output)
    ttnn.synchronize_device(device)
    assert list(result.shape) == out_shape
    assert result.memory_config().buffer_type == ttnn.BufferType.L1


# All-ones repeats and preallocated outputs end in to_memory_config or ttnn.copy.
@pytest.mark.parametrize("repeat", [ttnn.repeat, _repeat_native], ids=["routed", "native"])
@pytest.mark.parametrize("shape", [[4, 0], [0, 32]], ids=["4x0", "0x32"])
def test_repeat_zero_volume_uint8_row_major_ones(device, repeat, shape):
    x = ttnn.from_torch(torch.zeros(shape, dtype=torch.uint8), dtype=ttnn.uint8, layout=RM, device=device)
    for memory_config in (DRAM, L1):
        out = repeat(x, [1, 1], memory_config=memory_config)
        assert list(out.shape) == shape
        assert out.dtype == ttnn.uint8
        assert out.memory_config().buffer_type == memory_config.buffer_type


@pytest.mark.parametrize("repeat", [ttnn.repeat, _repeat_native], ids=["routed", "native"])
@pytest.mark.parametrize("repeats", [[2, 1, 1, 1], [1, 1, 1, 1]], ids=["batch", "ones"])
def test_repeat_zero_volume_row_major_sharded_output(device, repeat, repeats):
    x = _to_device(device, _ints([1, 1, 0, 64]), RM)
    out = repeat(x, repeats, memory_config=HEIGHT_SHARDED)
    ttnn.synchronize_device(device)
    assert list(out.shape) == [repeats[0], 1, 0, 64]
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED


@pytest.mark.parametrize("device_params", [{"trace_region_size": 1 << 20}], indirect=True)
def test_clone_and_repeat_zero_volume_under_trace(device):
    x = _to_device(device, _ints([4, 0]), RM)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    cloned = ttnn.clone(x)
    routed = ttnn.repeat(x, [2, 1])
    native = _repeat_native(x, [2, 1])
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
    ttnn.release_trace(device, trace_id)
    assert [list(t.shape) for t in (cloned, routed, native)] == [[4, 0], [8, 0], [8, 0]]
