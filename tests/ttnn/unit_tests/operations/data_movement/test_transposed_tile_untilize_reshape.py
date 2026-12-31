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


def _transposed(device, shape):
    torch.manual_seed(0)
    x = torch.randn(shape).bfloat16()
    return x, ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device, tile=TRANSPOSED)


def test_untilize_rejects_transposed_tiles(device, expect_error):
    _, x = _transposed(device, [64, 96])
    with expect_error(RuntimeError, "untilize: transposed tiles are not supported"):
        ttnn.untilize(x)


def test_untilize_with_unpadding_rejects_transposed_tiles(device, expect_error):
    _, x = _transposed(device, [64, 96])
    with expect_error(RuntimeError, "untilize_with_unpadding: transposed tiles are not supported"):
        ttnn.untilize_with_unpadding(x, [63, 63])


@pytest.mark.parametrize(
    "shape, new_shape",
    [([64, 96], [32, 192]), ([64, 96], [96, 64]), ([64, 96], [6144])],
    ids=["regroup_rows", "swap_dims", "flatten"],
)
def test_reshape_rejects_transposed_tiles_when_it_moves_data(device, shape, new_shape, expect_error):
    _, x = _transposed(device, shape)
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
