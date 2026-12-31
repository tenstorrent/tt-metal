# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""matmul and linear on TILE tensors whose padded shape has whole tiles past the tile-rounded logical
shape (https://github.com/tenstorrent/tt-metal/issues/65486). tilize_with_val_padding makes one when
asked for a larger padded shape. Each op must give bit-identical results to the same op on tensors
made from the same logical values with the default padding.
"""

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_equal, assert_with_pcc
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

pytestmark = pytest.mark.use_module_device

# (logical shape, padded shape) of A, whose inner dim is K = 96 or 70: extra tile columns, extra tile
# rows, both with a partial last tile, padding in every tile dim of a rank-4 batch, rank 3, padding in
# an outer dim, and rank 5.
_A_SHAPES = [
    ([1, 1, 64, 96], [1, 1, 64, 128]),
    ([1, 1, 64, 96], [1, 1, 128, 96]),
    ([1, 1, 50, 70], [1, 1, 96, 128]),
    ([2, 3, 64, 96], [2, 3, 96, 128]),
    ([3, 40, 96], [3, 64, 128]),
    ([1, 2, 64, 96], [2, 2, 64, 96]),
    ([2, 2, 1, 64, 96], [2, 2, 1, 64, 128]),
]

_PAD_VALUE = 7.0


def _padded(device, torch_tensor, padded_shape):
    row_major = ttnn.from_torch(torch_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    padded = ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), _PAD_VALUE)
    assert list(padded.padded_shape) == padded_shape
    return padded


def _plain(device, torch_tensor):
    return ttnn.from_torch(torch_tensor, layout=ttnn.TILE_LAYOUT, device=device)


@pytest.mark.parametrize("logical_shape, padded_shape", _A_SHAPES, ids=[str(p) for _, p in _A_SHAPES])
def test_matmul_a_with_whole_padding_tiles(device, logical_shape, padded_shape):
    torch.manual_seed(0)
    torch_a = torch.randn(logical_shape).bfloat16()
    torch_b = torch.randn([logical_shape[-1], 64]).bfloat16()
    b = _plain(device, torch_b)

    expected = ttnn.to_torch(ttnn.matmul(_plain(device, torch_a), b))
    result = ttnn.to_torch(ttnn.matmul(_padded(device, torch_a, padded_shape), b))
    assert_equal(expected, result)


@pytest.mark.parametrize(
    "b_logical_shape, b_padded_shape",
    [([96, 64], [96, 128]), ([96, 64], [128, 64]), ([70, 50], [128, 96]), ([1, 1, 96, 64], [1, 2, 96, 64])],
    ids=["cols", "rows", "both_partial", "outer"],
)
def test_matmul_b_with_whole_padding_tiles(device, b_logical_shape, b_padded_shape):
    torch.manual_seed(0)
    torch_a = torch.randn([1, 1, 64, b_logical_shape[-2]]).bfloat16()
    torch_b = torch.randn(b_logical_shape).bfloat16()
    a = _plain(device, torch_a)

    expected = ttnn.to_torch(ttnn.matmul(a, _plain(device, torch_b)))
    result = ttnn.to_torch(ttnn.matmul(a, _padded(device, torch_b, b_padded_shape)))
    assert_equal(expected, result)


def test_linear_with_whole_padding_tiles(device):
    torch.manual_seed(0)
    torch_a = torch.randn([1, 1, 64, 96]).bfloat16()
    torch_b = torch.randn([96, 64]).bfloat16()
    torch_bias = torch.randn([1, 64]).bfloat16()

    expected = ttnn.to_torch(
        ttnn.linear(_plain(device, torch_a), _plain(device, torch_b), bias=_plain(device, torch_bias))
    )
    result = ttnn.to_torch(
        ttnn.linear(
            _padded(device, torch_a, [1, 1, 128, 128]),
            _padded(device, torch_b, [128, 128]),
            bias=_padded(device, torch_bias, [64, 128]),
        )
    )
    assert_equal(expected, result)


@skip_for_slow_dispatch()
def test_matmul_padded_operand_on_offset_sub_device(device):
    """The rebuild of a padded operand runs on the matmul's sub-device, here one that does not start at core (0, 0)."""
    torch.manual_seed(0)
    torch_a = torch.randn([1, 1, 64, 96]).bfloat16()
    torch_b = torch.randn([96, 64]).bfloat16()
    plain_a = _plain(device, torch_a)
    a = _padded(device, torch_a, [1, 1, 128, 128])
    b = _plain(device, torch_b)

    grid = device.compute_with_storage_grid_size()
    skip_rows = 2
    if grid.y <= skip_rows:
        pytest.skip("the grid needs more than two rows")
    dummy = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, skip_rows - 1))})
    worker = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, skip_rows), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    manager = device.create_sub_device_manager([ttnn.SubDevice([dummy]), ttnn.SubDevice([worker])], 0)
    device.load_sub_device_manager(manager)
    device.set_sub_device_stall_group([ttnn.SubDeviceId(0), ttnn.SubDeviceId(1)])
    try:
        on_sub_device = dict(core_grid=ttnn.CoreGrid(x=grid.x, y=grid.y - skip_rows), sub_device_id=ttnn.SubDeviceId(1))
        expected = ttnn.to_torch(ttnn.matmul(plain_a, b, **on_sub_device))
        result = ttnn.to_torch(ttnn.matmul(a, b, **on_sub_device))
    finally:
        device.reset_sub_device_stall_group()
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)
    assert_equal(expected, result)


@pytest.mark.parametrize(
    "b_logical_shape, b_padded_shape",
    [([64, 96], [64, 128]), ([64, 96], [96, 96])],
    ids=["extra_cols", "extra_rows"],
)
def test_matmul_transposed_tile_b_with_whole_padding_tiles(device, b_logical_shape, b_padded_shape):
    """A transposed-tile B is rebuilt with the same values: the untilize reads its tiles by their transposed layout, so
    the product matches the one with a default-padded transposed-tile B."""
    torch.manual_seed(0)
    transposed = ttnn.Tile((32, 32), transpose_tile=True)
    torch_a = torch.randn([64, 64]).bfloat16()
    torch_b_full = torch.randn(b_padded_shape).bfloat16()
    torch_b = torch_b_full[: b_logical_shape[0], : b_logical_shape[1]].contiguous()
    a = _plain(device, torch_a)
    full = ttnn.from_torch(torch_b_full, layout=ttnn.TILE_LAYOUT, device=device, tile=transposed)
    b = ttnn.reshape(full, ttnn.Shape(b_logical_shape), ttnn.Shape(b_padded_shape))
    assert list(b.padded_shape) == b_padded_shape and b.tile.transpose_of_faces

    expected = ttnn.to_torch(
        ttnn.matmul(a, ttnn.from_torch(torch_b, layout=ttnn.TILE_LAYOUT, device=device, tile=transposed))
    )
    assert_equal(expected, ttnn.to_torch(ttnn.matmul(a, b)))


def test_matmul_sharded_a_and_b_with_matching_whole_padding_k_tiles(device):
    """A sharded A is used as is, so a B with the same extra zero K tile must keep it rather than be rebuilt onto
    fewer K tiles than A."""
    torch.manual_seed(0)
    torch_a = torch.randn([1, 1, 64, 96]).bfloat16()
    torch_b = torch.randn([96, 64]).bfloat16()
    sharded = ttnn.create_sharded_memory_config(
        shape=(32, 128),
        core_grid=ttnn.CoreGrid(y=2, x=1),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    a = ttnn.tilize_with_val_padding(
        ttnn.from_torch(torch_a, layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        ttnn.Shape([1, 1, 64, 128]),
        0.0,
        memory_config=sharded,
    )
    b = ttnn.tilize_with_val_padding(
        ttnn.from_torch(torch_b, layout=ttnn.ROW_MAJOR_LAYOUT, device=device), ttnn.Shape([128, 64]), 0.0
    )
    assert a.is_sharded() and list(a.padded_shape) == [1, 1, 64, 128] and list(b.padded_shape) == [128, 64]

    # The sharded matmul accumulates in a different order from the interleaved one, so this compares against torch.
    assert_with_pcc(torch_a.float() @ torch_b.float(), ttnn.to_torch(ttnn.matmul(a, b)).float(), 0.999)


def _zero_padded(device, torch_tensor, padded_shape):
    row_major = ttnn.from_torch(torch_tensor, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    return ttnn.tilize_with_val_padding(row_major, ttnn.Shape(padded_shape), 0.0)


def test_matmul_tiny_tile_a_and_b_with_matching_whole_padding_k_tiles(device):
    """A tiny-tile A is not rebuilt, so a B with the same extra zero K tile keeps it too."""
    torch.manual_seed(0)
    torch_a = torch.randn([32, 96]).bfloat16()
    torch_b = torch.randn([96, 32]).bfloat16()
    full_a = torch.nn.functional.pad(torch_a, (0, 32))
    tiny = ttnn.Tile((16, 32))
    a = ttnn.reshape(
        ttnn.from_torch(full_a, layout=ttnn.TILE_LAYOUT, device=device, tile=tiny),
        ttnn.Shape([32, 96]),
        ttnn.Shape([32, 128]),
    )
    b = _zero_padded(device, torch_b, [128, 32])
    assert list(a.padded_shape) == [32, 128] and list(b.padded_shape) == [128, 32]
    assert_with_pcc(torch_a.float() @ torch_b.float(), ttnn.to_torch(ttnn.matmul(a, b)).float(), 0.999)


def test_matmul_explicit_program_config_keeps_whole_padding_k_tiles(device):
    """An explicit program config is sized for the padded K (in0_block_w = 4 tiles here), so the operands are used
    as given rather than rebuilt onto 3 K tiles."""
    torch.manual_seed(0)
    torch_a = torch.randn([32, 96]).bfloat16()
    torch_b = torch.randn([96, 32]).bfloat16()
    a = _zero_padded(device, torch_a, [32, 128])
    b = _zero_padded(device, torch_b, [128, 32])
    program_config = ttnn.MatmulMultiCoreReuseProgramConfig(
        compute_with_storage_grid_size=(1, 1),
        in0_block_w=4,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=1,
    )
    result = ttnn.to_torch(ttnn.matmul(a, b, program_config=program_config)).float()
    assert_with_pcc(torch_a.float() @ torch_b.float(), result, 0.999)


def test_matmul_rank_5_padded_middle_batch_dim_is_rejected(device, expect_error):
    """At rank > 4 the rebuild folds the batch dims into one, which needs the dims between the first and the last
    four unpadded; a padded middle batch dim is rejected with a matmul error."""
    torch.manual_seed(0)
    host = ttnn.reshape(
        ttnn.from_torch(torch.randn([2, 3, 1, 64, 96]).bfloat16(), layout=ttnn.TILE_LAYOUT),
        ttnn.Shape([2, 2, 1, 64, 96]),
        ttnn.Shape([2, 3, 1, 64, 96]),
    )
    a = ttnn.to_device(host, device)
    assert list(a.padded_shape) == [2, 3, 1, 64, 96]
    b = _plain(device, torch.randn([96, 64]).bfloat16())
    with expect_error(RuntimeError, "padded in batch dim 1"):
        ttnn.matmul(a, b)
