# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The untilize and tiled reshape kernels read a transposed tile (ttnn.Tile((32, 32), transpose_tile=True)) as if it
were not transposed, so they used to give wrong values without an error (#71931). They now reject it. A reshape that
is a view keeps the tiles as they are, so it still works, including one that drops whole padding tiles."""

import pytest
import torch
import ttnn

TRANSPOSED = ttnn.Tile((32, 32), transpose_tile=True)


def _transposed(device, shape, dtype=ttnn.bfloat16):
    torch.manual_seed(0)
    x = torch.randn(shape).bfloat16()
    return x, ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, tile=TRANSPOSED)


def test_untilize_rejects_transposed_tiles(device, expect_error):
    _, x = _transposed(device, [64, 96])
    with expect_error(RuntimeError, "untilize: transposed tiles are not supported"):
        ttnn.untilize(x)


def test_untilize_rejects_transposed_tiles_on_a_program_cache_hit(device, expect_error):
    """The program hash keys the tile's shape, not its transpose flags, so a transposed input after a plain one of the
    same shape hits the cached program. With runtime_rows the cache-hit check is shorter; it must still reject it."""
    untilize_native = ttnn._ttnn.operations.data_movement.untilize_force_native
    torch_x = torch.randn([64, 96]).bfloat16()
    plain = ttnn.from_torch(torch_x, layout=ttnn.TILE_LAYOUT, device=device)
    assert torch.equal(ttnn.to_torch(untilize_native(plain, runtime_rows=True)), torch_x)
    _, x = _transposed(device, [64, 96])
    with expect_error(RuntimeError, "untilize: transposed tiles are not supported"):
        untilize_native(x, runtime_rows=True)


def test_untilize_with_unpadding_rejects_transposed_tiles(device, expect_error):
    _, x = _transposed(device, [64, 96])
    with expect_error(RuntimeError, "untilize_with_unpadding: transposed tiles are not supported"):
        ttnn.untilize_with_unpadding(x, [63, 63])


@pytest.mark.parametrize(
    "shape, new_shape",
    [([64, 96], [32, 192]), ([64, 96], [96, 64]), ([64, 96], [6144])],
    ids=["regroup_rows", "swap_dims", "flatten"],
)
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bf16", "bf8_b", "bf4_b"])
def test_reshape_rejects_transposed_tiles_when_it_moves_data(device, shape, new_shape, dtype, expect_error):
    # Block-float inputs are typecast to bfloat16 tiles without the transpose flags, so they are checked first.
    _, x = _transposed(device, shape, dtype)
    with expect_error(RuntimeError, "reshape: transposed tiles are only supported when the reshape is a view"):
        ttnn.reshape(x, new_shape)


@pytest.mark.parametrize(
    "shape, new_shape",
    [([64, 96], [2, 32, 96]), ([2, 32, 96], [64, 96]), ([1, 1, 64, 96], [64, 96])],
    ids=["split_rows", "merge_rows", "squeeze"],
)
def test_reshape_view_keeps_transposed_tiles(device, shape, new_shape):
    torch_x, x = _transposed(device, shape)
    result = ttnn.reshape(x, new_shape)
    assert result.tile.transpose_of_faces and result.tile.transpose_within_face
    assert torch.equal(ttnn.to_torch(result), torch_x.reshape(new_shape))


@pytest.mark.parametrize(
    "logical_shape, padded_shape", [([64, 96], [64, 128]), ([64, 96], [96, 96])], ids=["extra_cols", "extra_rows"]
)
def test_reshape_drops_whole_padding_tiles_of_transposed_tiles(device, logical_shape, padded_shape):
    """Dropping the padding of a tensor with whole padding tiles rebuilds it through untilize and tilize for 32x32
    tiles; transposed tiles keep the view, which reads the same values."""
    torch_full, full = _transposed(device, padded_shape)
    padded = ttnn.reshape(full, ttnn.Shape(logical_shape), ttnn.Shape(padded_shape))
    result = ttnn.reshape(padded, ttnn.Shape(logical_shape))
    assert result.tile.transpose_of_faces
    assert torch.equal(ttnn.to_torch(result), torch_full[: logical_shape[0], : logical_shape[1]])


def test_reshape_rejects_transposed_tiles_with_padding_in_leading_dims(device, expect_error):
    """A view keeps the last two padded dims only, so it would read the padding slice of a leading dim as data."""
    torch_full, full = _transposed(device, [2, 4, 32, 32])
    padded = ttnn.reshape(full, ttnn.Shape([2, 3, 32, 32]), ttnn.Shape([2, 4, 32, 32]))
    with expect_error(RuntimeError, "reshape: transposed tiles are only supported when the reshape is a view"):
        ttnn.reshape(padded, ttnn.Shape([2, 3, 32, 32]))
