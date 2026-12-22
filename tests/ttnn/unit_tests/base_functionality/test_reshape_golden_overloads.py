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
