# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _reference(x, cos_cached, sin_cached, token_index=None):
    if token_index is None:
        seq_len = x.shape[-2]
        cos = cos_cached[:, :, :seq_len, ...]
        sin = sin_cached[:, :, :seq_len, ...]
    else:
        cos = cos_cached[:, :, token_index : token_index + 1, ...]
        sin = sin_cached[:, :, token_index : token_index + 1, ...]
    return (x * cos) + (_rotate_half(x) * sin)


def _golden():
    return ttnn.get_golden_function(ttnn.experimental.rotary_embedding)


@pytest.fixture
def inputs():
    torch.manual_seed(0)
    x = torch.randn(1, 1, 32, 64)
    cos_cached = torch.randn(1, 1, 64, 64)
    sin_cached = torch.randn(1, 1, 64, 64)
    return x, cos_cached, sin_cached


def test_rotary_embedding_golden_prefill(inputs):
    x, cos_cached, sin_cached = inputs
    torch.testing.assert_close(_golden()(x, cos_cached, sin_cached), _reference(x, cos_cached, sin_cached))


def test_rotary_embedding_golden_decode_keyword(inputs):
    x, cos_cached, sin_cached = inputs
    x = x[:, :, :1, :]
    torch.testing.assert_close(
        _golden()(x, cos_cached, sin_cached, token_index=5),
        _reference(x, cos_cached, sin_cached, token_index=5),
    )


def test_rotary_embedding_golden_decode_positional(inputs):
    x, cos_cached, sin_cached = inputs
    x = x[:, :, :1, :]
    torch.testing.assert_close(
        _golden()(x, cos_cached, sin_cached, 5), _reference(x, cos_cached, sin_cached, token_index=5)
    )


def test_rotary_embedding_golden_decode_token_idx_keyword(inputs):
    x, cos_cached, sin_cached = inputs
    x = x[:, :, :1, :]
    torch.testing.assert_close(
        _golden()(x, cos_cached, sin_cached, token_idx=5),
        _reference(x, cos_cached, sin_cached, token_index=5),
    )
