# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


@pytest.mark.parametrize("padding", [(1, 1, 1, 1), (1, 0, 1, 2)])
def test_max_pool_golden_padding_does_not_win_negative_infinity_ties(padding):
    height, width = 3, 4
    tensor = torch.full((1, 1, height * width, 1), -torch.inf)
    golden = ttnn.get_golden_function(ttnn.max_pool2d)
    output, indices = golden(tensor, 1, height, width, 1, (2, 2), (1, 1), padding, (2, 2), return_indices=True)
    top, bottom, left, right = padding
    expected = []
    for out_row in range(height + top + bottom - 2):
        for out_col in range(width + left + right - 2):
            expected.append(
                next(
                    row * width + col
                    for row in (out_row - top, out_row - top + 2)
                    for col in (out_col - left, out_col - left + 2)
                    if 0 <= row < height and 0 <= col < width
                )
            )
    assert torch.isneginf(output).all()
    assert indices.flatten().tolist() == expected


def test_avg_pool_golden_symmetric_padding_matches_native_ceil_mode():
    tensor = torch.arange(25, dtype=torch.float32).reshape(1, 1, 5, 5)
    golden = ttnn.get_golden_function(ttnn.avg_pool2d)
    actual = golden(tensor.reshape(1, 1, 25, 1), 1, 5, 5, 1, (2, 2), (2, 2), (1, 1, 1, 1), ceil_mode=True)
    expected = torch.nn.functional.avg_pool2d(tensor, 2, 2, 1, ceil_mode=True)
    torch.testing.assert_close(actual.flatten(), expected.flatten())


@pytest.mark.parametrize("count_include_pad", [True, False])
def test_avg_pool_golden_asymmetric_ceil_keeps_edge_window(count_include_pad):
    tensor = torch.arange(1, 13, dtype=torch.bfloat16).reshape(1, 1, 12, 1)
    golden = ttnn.get_golden_function(ttnn.avg_pool2d)
    actual = golden(
        tensor, 1, 4, 3, 1, (2, 2), (2, 2), (1, 0, 0, 1), ceil_mode=True, count_include_pad=count_include_pad
    )
    if count_include_pad:
        expected = [3 / 4, 3 / 4, 24 / 4, 15 / 4, 21 / 2, 12 / 2]
    else:
        expected = [3 / 2, 3, 24 / 4, 15 / 2, 21 / 2, 12]
    torch.testing.assert_close(actual.flatten(), torch.tensor(expected, dtype=tensor.dtype))
