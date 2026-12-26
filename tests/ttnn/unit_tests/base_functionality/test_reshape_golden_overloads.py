# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def _input():
    return torch.arange(8, dtype=torch.float32).reshape(2, 4)


def test_reshape_golden_positional_shape():
    output = ttnn.get_golden_function(ttnn.reshape)(_input(), (4, 2))

    assert torch.equal(output, _input().reshape(4, 2))


def test_reshape_golden_accepts_logical_and_padded_shape_keywords():
    output = ttnn.get_golden_function(ttnn.reshape)(_input(), logical_shape=(4, 2), padded_shape=(4, 2))

    assert torch.equal(output, _input().reshape(4, 2))


def test_reshape_golden_accepts_two_positional_shapes():
    output = ttnn.get_golden_function(ttnn.reshape)(_input(), (4, 2), (4, 2))

    assert torch.equal(output, _input().reshape(4, 2))


def test_reshape_fallback_accepts_logical_and_padded_shape_keywords():
    input_tensor = ttnn.from_torch(_input(), layout=ttnn.ROW_MAJOR_LAYOUT)

    output = ttnn.get_fallback_function(ttnn.reshape)(input_tensor, logical_shape=[4, 2], padded_shape=[4, 2])

    assert tuple(output.shape) == (4, 2)
    assert torch.equal(ttnn.to_torch(output), _input().reshape(4, 2))


def test_reshape_golden_and_fallback_crop_padded_view():
    padded_shape = (1, 1, 64, 64)
    logical_shape = (1, 1, 60, 50)
    padded_input = torch.arange(64 * 64, dtype=torch.bfloat16).reshape(padded_shape)
    expected = padded_input[:, :, :60, :50]

    golden = ttnn.get_golden_function(ttnn.reshape)
    assert torch.equal(golden(padded_input, logical_shape=logical_shape, padded_shape=padded_shape), expected)

    tt_input = ttnn.from_torch(padded_input, layout=ttnn.TILE_LAYOUT)
    fallback = ttnn.get_fallback_function(ttnn.reshape)
    output = fallback(tt_input, logical_shape=logical_shape, padded_shape=padded_shape)
    assert tuple(output.shape) == logical_shape
    assert tuple(output.padded_shape) == padded_shape
    assert torch.equal(ttnn.to_torch(output), expected)
