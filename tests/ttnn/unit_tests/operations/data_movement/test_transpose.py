# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import is_quasar
from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_dram_sharded_on_banks,
    bfloat16_with_special_bits,
    height_sharded_l1_config,
    int8_with_min_value,
)


def _ramp_bf16(shape):
    # Multiples of 1/8 in [-6, 6], exact in bfloat16, with a period that does not divide the row lengths used here.
    return ((torch.arange(torch.Size(shape).numel()) % 97 - 48) / 8).reshape(shape).to(torch.bfloat16)


# 4D shapes cover tile-aligned and unaligned H (40); the rank 3 shape goes through the unsqueeze/squeeze to 4D.
_DIMS_4D = [(1, 2), (0, 2), (0, 3), (1, 3), (2, 3), (0, 1)]
_DIMS_3D = [(0, 1), (0, 2), (1, 2)]
_SHAPE_DIMS = [(shape, dims) for shape in ([2, 3, 64, 96], [1, 2, 32, 64], [1, 2, 40, 64]) for dims in _DIMS_4D]
_SHAPE_DIMS += [([3, 64, 96], dims) for dims in _DIMS_3D]


@pytest.mark.parametrize("height, width", [(32, 48), (30, 48), (32, 64)])
@pytest.mark.parametrize("explicit_output", [False, True])
@pytest.mark.parametrize("use_quasar", [False, True])
def test_transpose_hc_row_major_height_sharded_padded_width(device, height, width, explicit_output, use_quasar):
    shape = (2, 4, height, width)
    torch_input = (torch.arange(2 * 4 * height * width) % 251).reshape(shape).to(torch.bfloat16)
    origin = ttnn.CoreCoord(0, 0)
    memory_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(origin, origin)}),
            [2 * 4 * height, 64],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    transpose = ttnn.experimental.quasar.transpose if use_quasar else ttnn.transpose
    options = {"memory_config": memory_config} if explicit_output else {}
    output = ttnn.to_torch(transpose(input_tensor, 1, 2, **options))
    assert torch.equal(output, torch_input.transpose(1, 2))


def _assert_hc_transpose_with_two_shards(device, shape, grid_cores, transpose, explicit_output):
    batches, channels, height, width = shape
    rows = batches * channels * height
    shard_width = 64
    torch_input = (torch.arange(rows * width) % 251).reshape(shape).to(torch.bfloat16)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_cores - 1, 0))})
    memory_config = ttnn.create_sharded_memory_config(
        (rows // 2, shard_width),
        core_grid=grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    assert tuple(input_tensor.padded_shape) == (batches, channels, height, shard_width)
    assert input_tensor.memory_config().shard_spec.grid == grid

    options = {"memory_config": memory_config} if explicit_output else {}
    output = ttnn.to_torch(transpose(input_tensor, 1, 2, **options))
    torch.testing.assert_close(output, torch_input.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("width", [48, 64], ids=["padded", "unpadded"])
@pytest.mark.parametrize("explicit_output", [False, True], ids=["default-output", "explicit-output"])
@pytest.mark.parametrize("use_quasar", [False, True], ids=["standard", "experimental"])
def test_transpose_hc_row_major_height_sharded_special_case(device, width, explicit_output, use_quasar):
    # Each shard holds exactly one batch (C * H sticks), and H is a multiple of C.
    # This satisfies the special-case predicate in both factories.
    transpose = ttnn.experimental.quasar.transpose if use_quasar else ttnn.transpose
    _assert_hc_transpose_with_two_shards(device, (2, 4, 32, width), 2, transpose, explicit_output)


def test_transpose_hc_row_major_height_sharded_unused_grid_core(device):
    # One batch spans two shards. Running the third grid core would gather from a nonexistent fourth shard.
    _assert_hc_transpose_with_two_shards(device, (1, 4, 32, 48), 3, ttnn.transpose, explicit_output=True)


@pytest.mark.parametrize("width", [28, 36], ids=["padded", "unpadded"])
@pytest.mark.parametrize("shards", [1, 2], ids=["generic", "special-case"])
@pytest.mark.parametrize("explicit_output", [False, True], ids=["default-output", "explicit-output"])
@pytest.mark.parametrize("use_quasar", [False, True], ids=["standard", "experimental"])
def test_transpose_hc_row_major_height_sharded_aligned_pitch(device, width, shards, explicit_output, use_quasar):
    shape = (2, 8, 32, width)
    torch_input = (torch.arange(2 * 8 * 32 * width) % 251).reshape(shape).to(torch.bfloat16)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(shards - 1, 0))})
    # BF16 width 36 has 72 bytes of data per row, requiring an 80-byte L1 pitch on Wormhole.
    # Both shard sizes contain a multiple of 1024 elements, keeping the native HC path eligible.
    memory_config = ttnn.create_sharded_memory_config(
        (512 // shards, 36),
        core_grid=grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    assert tuple(input_tensor.padded_shape) == (2, 8, 32, 36)
    assert input_tensor.buffer_page_size() == 72
    assert input_tensor.buffer_aligned_page_size() > input_tensor.buffer_page_size()
    transpose = ttnn.experimental.quasar.transpose if use_quasar else ttnn.transpose
    options = {"memory_config": memory_config} if explicit_output else {}
    output = ttnn.to_torch(transpose(input_tensor, 1, 2, **options))
    torch.testing.assert_close(output, torch_input.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize("output_sharding", ["matching", "wider", "taller", "column-major"])
@pytest.mark.parametrize("use_quasar", [False, True], ids=["standard", "experimental"])
def test_transpose_hc_row_major_height_sharded_output_geometry(device, output_sharding, use_quasar):
    shape = (4, 4, 32, 48)
    torch_input = (torch.arange(4 * 4 * 32 * 48) % 251).reshape(shape).to(torch.bfloat16)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    input_config = ttnn.create_sharded_memory_config(
        (128, 64),
        core_grid=grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    output_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            grid,
            [256 if output_sharding == "taller" else 128, 96 if output_sharding == "wider" else 64],
            ttnn.ShardOrientation.COL_MAJOR if output_sharding == "column-major" else ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    input_tensor = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_config
    )
    transpose = ttnn.experimental.quasar.transpose if use_quasar else ttnn.transpose
    output_tensor = transpose(input_tensor, 1, 2, memory_config=output_config)
    assert output_tensor.memory_config() == output_config
    torch.testing.assert_close(ttnn.to_torch(output_tensor), torch_input.transpose(1, 2), rtol=0, atol=0)


@pytest.mark.parametrize(
    "shape, dims", _SHAPE_DIMS, ids=[f"{'x'.join(map(str, shape))}-{dims[0]}{dims[1]}" for shape, dims in _SHAPE_DIMS]
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b])
def test_transpose_block_float_tile(device, shape, dims, dtype):
    torch.manual_seed(2005)
    torch_input = torch.randn(shape, dtype=torch.bfloat16)

    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    quantized_input = ttnn.to_torch(input_tensor)

    output_tensor = ttnn.transpose(input_tensor, dims[0], dims[1])
    assert output_tensor.dtype == dtype
    output = ttnn.to_torch(output_tensor)

    # Transposing the last dim moves values between shared-exponent blocks, so those results are requantized
    # and only match the transposed quantized input within the format's precision. The other pairs keep every
    # block intact and must be exact.
    expected = quantized_input.transpose(dims[0], dims[1]).contiguous()

    assert list(output.shape) == list(expected.shape)
    if len(shape) - 1 in dims:
        assert_with_pcc(expected, output, 0.99)
    else:
        assert_equal(expected, output)


# Factories reached by ttnn.transpose of the last two dims:
#   tile_interleaved, tile_interleaved_unaligned: TransposeWHProgramFactory (Wormhole and Blackhole).
#   tile_height_sharded: TransposeWHShardedProgramFactory (Wormhole and Blackhole).
#   row_major_interleaved: ttnn::transpose -> prim::permute -> MultiCoreBlockedGeneric (Wormhole and Blackhole).
#   row_major_height_sharded, row_major_height_sharded_staged: Wormhole reaches TransposeWHShardedRMProgramFactory;
#     288 rows are 9 tile rows, and the factory stages its output only when it has more than 8, so the staged case
#     covers that path. Blackhole moves sharded 8-bit row-major input to interleaved L1 first (pack_untilize_dest
#     truncation in the sharded RM factory) and reaches prim::permute MultiCoreBlockedGeneric. Both architectures
#     therefore run a factory that needed the fix.
_WH_FACTORY_ROUTES = [
    pytest.param([1, 1, 64, 64], ttnn.TILE_LAYOUT, None, id="tile_interleaved"),
    pytest.param([1, 1, 50, 70], ttnn.TILE_LAYOUT, None, id="tile_interleaved_unaligned"),
    pytest.param([1, 2, 64, 64], ttnn.TILE_LAYOUT, 2, id="tile_height_sharded"),
    pytest.param([1, 1, 64, 64], ttnn.ROW_MAJOR_LAYOUT, None, id="row_major_interleaved"),
    pytest.param([1, 2, 64, 64], ttnn.ROW_MAJOR_LAYOUT, 2, id="row_major_height_sharded"),
    pytest.param([1, 2, 288, 64], ttnn.ROW_MAJOR_LAYOUT, 2, id="row_major_height_sharded_staged"),
]


# INT8 -128 regression (#67429): the Int8 CB format is sign-magnitude, so unpack/pack turned -128 into 0.
@pytest.mark.parametrize("shape, layout, num_shard_cores", _WH_FACTORY_ROUTES)
def test_transpose_wh_int8_min_value(device, shape, layout, num_shard_cores):
    x = int8_with_min_value(shape)
    in_config = out_config = ttnn.DRAM_MEMORY_CONFIG
    if num_shard_cores is not None:
        in_config = height_sharded_l1_config(shape, num_shard_cores)
        out_config = height_sharded_l1_config(shape[:2] + [shape[3], shape[2]], num_shard_cores)
    t = ttnn.from_torch(x, dtype=ttnn.int8, layout=layout, device=device, memory_config=in_config)

    got = ttnn.to_torch(ttnn.from_device(ttnn.transpose(t, -2, -1, memory_config=out_config)).to(ttnn.ROW_MAJOR_LAYOUT))

    assert torch.equal(got, x.transpose(-2, -1))


@pytest.mark.parametrize(
    "dtype, pad_value, expected_pad",
    [
        (ttnn.int32, 5.0, 5),
        (ttnn.int32, -7.9, -7),
        (ttnn.int32, 3e10, 2**31 - 1),
        (ttnn.uint32, 5.0, 5),
    ],
    ids=["int32", "int32_truncates", "int32_saturates", "uint32"],
)
@pytest.mark.parametrize("op", ["transpose", "permute"])
def test_transpose_hc_integer_pad_value(device, op, dtype, pad_value, expected_pad):
    """pad_value is a number for integer outputs too: INT32 used to get the float's bit pattern (5.0 -> 1084227584)."""
    torch_input = torch.arange(3 * 64 * 32, dtype=torch.int32).reshape(1, 3, 64, 32)
    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    if op == "transpose":
        result = ttnn.transpose(input_tensor, 1, 2, pad_value=pad_value)
    else:
        result = ttnn.permute(input_tensor, (0, 2, 1, 3), pad_value=pad_value)

    assert list(result.shape) == [1, 64, 3, 32]
    with_padding = ttnn.to_torch(ttnn.reshape(result, result.padded_shape, result.padded_shape)).to(torch.int64)
    assert torch.equal(with_padding[:, :, :3, :], torch_input.permute(0, 2, 1, 3).to(torch.int64))
    assert torch.all(with_padding[:, :, 3:, :] == expected_pad)


@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.uint32], ids=["int32", "uint32"])
@pytest.mark.parametrize("dims", [(2, 0, 1, 3), (2, 3, 0, 1)], ids=["tile_row_invariant", "tiled_generic"])
def test_permute_tiled_integer_pad_value(device, dims, dtype):
    """Permute's own tiled factories (one tile dim moved: MultiCoreTileRowInvariant; both: MultiCoreTiledGeneric) fill
    integer padding with the numeric pad value."""
    torch_input = torch.arange(3 * 64 * 32, dtype=torch.int32).reshape(1, 3, 64, 32)
    input_tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

    result = ttnn.permute(input_tensor, dims, pad_value=5.0)

    expected = torch_input.permute(dims).to(torch.int64)
    assert list(result.shape) == list(expected.shape)
    with_padding = ttnn.from_device(result).to_torch_with_padded_shape().to(torch.int64)
    logical = tuple(slice(0, d) for d in expected.shape)
    assert torch.equal(with_padding[logical], expected)
    padding = torch.ones(with_padding.shape, dtype=torch.bool)
    padding[logical] = False
    assert padding.any() and torch.all(with_padding[padding] == 5)


# A specless DRAM-sharded output makes transpose synthesize the shard grid; it must stay on DRAM
# banks for every sharding kind, else allocation hits a "no DRAM bank" fatal (only block fails pre-fix).
@pytest.mark.parametrize(
    "layout, shape",
    [
        (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, [1, 1, 256, 64]),
        (ttnn.TensorMemoryLayout.WIDTH_SHARDED, [1, 1, 64, 256]),
        (ttnn.TensorMemoryLayout.BLOCK_SHARDED, [1, 1, 320, 320]),
    ],
    ids=["height", "width", "block"],
)
def test_transpose_wh_rm_into_specless_dram_shards(device, layout, shape):
    x = _ramp_bf16(shape)
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    out = ttnn.transpose(t, -2, -1, memory_config=ttnn.MemoryConfig(layout, ttnn.BufferType.DRAM))

    assert out.memory_config().memory_layout == layout
    assert_dram_sharded_on_banks(out, device)
    assert_equal(x.transpose(-2, -1), ttnn.to_torch(out))


# L1-sharded input on a 2-row grid → specless DRAM output must re-synthesize onto DRAM banks, not
# reuse the input's L1 grid (which would land a DRAM shard on a bankless core).
def test_transpose_wh_rm_l1_sharded_in_specless_dram_out(device):
    shape = [1, 1, 256, 64]
    x = _ramp_bf16(shape)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))})
    in_spec = ttnn.ShardSpec(grid, (16, shape[-1]), ttnn.ShardOrientation.ROW_MAJOR)
    l1_in = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, in_spec)
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=l1_in)

    out = ttnn.transpose(
        t, -2, -1, memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM)
    )

    assert_dram_sharded_on_banks(out, device)
    assert_equal(x.transpose(-2, -1), ttnn.to_torch(out))


# BFLOAT16 NaN and -0.0 regression (#67719): the compute kernels turned NaN into inf and -0.0 into +0.0. The output
# is converted to ROW_MAJOR on the host, since a device untilize would change them again.
@pytest.mark.skipif(
    is_quasar(), reason="Quasar keeps BFLOAT16 on SrcA in these kernels; NaN and -0.0 there are unverified (#67719)"
)
@pytest.mark.parametrize("shape, layout, num_shard_cores", _WH_FACTORY_ROUTES)
def test_transpose_wh_bfloat16_keeps_bits(device, shape, layout, num_shard_cores):
    x = bfloat16_with_special_bits(shape)
    in_config = out_config = ttnn.DRAM_MEMORY_CONFIG
    if num_shard_cores is not None:
        in_config = height_sharded_l1_config(shape, num_shard_cores)
        out_config = height_sharded_l1_config(shape[:2] + [shape[3], shape[2]], num_shard_cores)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=in_config)

    got = ttnn.to_torch(ttnn.from_device(ttnn.transpose(t, -2, -1, memory_config=out_config)).to(ttnn.ROW_MAJOR_LAYOUT))

    assert torch.equal(got.view(torch.int16), x.transpose(-2, -1).contiguous().view(torch.int16))


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bfloat16", "float32"])
@pytest.mark.parametrize("w", [32, 40, 64])
@pytest.mark.parametrize("h", [4, 8, 12, 16, 17, 20, 24, 28, 31, 32, 40, 50])
def test_transpose_wh_sharded_rm_output_row_widths(device, h, w, dtype):
    """Row-major height-sharded WH transpose with whole HxW planes in each shard, for output rows of
    every width class: H % 32 up to one face, wider than one face (#24095), above one tile, and W % 32
    both zero and nonzero."""
    # The sharded row-major factory needs shard elements to be a multiple of a tile.
    planes_per_shard = 1024 // math.gcd(h * w, 1024)
    torch.manual_seed(0)
    torch_input = torch.randn((1, 2 * planes_per_shard, h, w), dtype=torch.float32).to(
        torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    )
    shard_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    sharded_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard_grid, (planes_per_shard * h, w), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_input = ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=sharded_mem_config
    )

    tt_output = ttnn.transpose(tt_input, 2, 3)

    assert tt_output.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    assert_equal(torch_input.transpose(2, 3), ttnn.to_torch(tt_output))


@pytest.mark.parametrize(
    "h, dtype", [(2304, ttnn.float32), (4608, ttnn.bfloat16)], ids=["float32-2304", "bfloat16-4608"]
)
def test_transpose_wh_sharded_rm_output_rows_longer_than_a_noc_burst(device, h, dtype):
    """Row-major WH transpose of one [h, 8] plane, height sharded on one core, into a WIDTH_SHARDED output on the
    same core. Each output row of h datums is 9216 B, more than one NoC burst on Wormhole (8192 B)."""
    torch.manual_seed(0)
    torch_input = torch.randn((1, 1, h, 8), dtype=torch.float32).to(
        torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    )
    core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    input_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core, (h, 8), ttnn.ShardOrientation.ROW_MAJOR),
    )
    output_mem_config = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core, (8, h), ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_input = ttnn.from_torch(
        torch_input, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_mem_config
    )

    tt_output = ttnn.transpose(tt_input, 2, 3, memory_config=output_mem_config)

    assert tt_output.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED
    assert_equal(torch_input.transpose(2, 3), ttnn.to_torch(tt_output))
