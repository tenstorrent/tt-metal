# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc


def test_shape_equality_operator():
    input_shape_a = ttnn.Shape((1, 2, 3, 4))
    assert input_shape_a == (1, 2, 3, 4)
    assert (1, 2, 3, 4) == input_shape_a

    input_shape_b = ttnn.Shape((1, 2, 3, 4))

    assert input_shape_a == input_shape_b

    input_shape_d = ttnn.Shape((1, 2, 32, 32))
    assert input_shape_a != input_shape_d
    assert input_shape_b != input_shape_d
    assert input_shape_d == (1, 2, 32, 32)
    assert (1, 2, 32, 32) == input_shape_d


def test_has_tile_padding_rank_1_tile_padded():
    tensor = ttnn.from_torch(torch.arange(7, dtype=torch.float32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    assert tuple(tensor.shape) == (7,)
    assert ttnn.has_tile_padding(tensor)
    assert ttnn.has_tile_padding(tensor, dim=0)


def test_has_tile_padding_rank_1_tile_aligned():
    tensor = ttnn.from_torch(torch.arange(64, dtype=torch.float32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    assert tuple(tensor.shape) == (64,)
    assert not ttnn.has_tile_padding(tensor)
    assert not ttnn.has_tile_padding(tensor, dim=0)
    assert not ttnn.has_tile_padding(tensor, dim=-1)


@pytest.mark.parametrize("dim", [-2, 1])
def test_has_tile_padding_rejects_dim_outside_logical_rank(dim, expect_error):
    tensor = ttnn.from_torch(torch.arange(64, dtype=torch.float32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    with expect_error(IndexError, f"Dimension {dim} is out of range for a rank-1 tensor"):
        ttnn.has_tile_padding(tensor, dim=dim)
