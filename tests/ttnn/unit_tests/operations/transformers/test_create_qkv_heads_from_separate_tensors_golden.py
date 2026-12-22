# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def _qkv_inputs():
    torch.manual_seed(0)
    query = torch.randn(1, 1, 3, 8)
    key_value = torch.randn(1, 1, 3, 16)
    return query, key_value


def test_create_qkv_heads_from_separate_tensors_golden_accepts_explicit_positional_call():
    query, key_value = _qkv_inputs()
    golden = ttnn.get_golden_function(ttnn.experimental.create_qkv_heads_from_separate_tensors)

    query_heads, key_heads, value_heads = golden(query, key_value, num_heads=2, num_kv_heads=2)

    assert query_heads.shape == (1, 2, 3, 4)
    assert key_heads.shape == (1, 2, 4, 3)
    assert value_heads.shape == (1, 2, 3, 4)


def test_create_qkv_heads_from_separate_tensors_golden_defaults_num_kv_heads():
    query, key_value = _qkv_inputs()
    golden = ttnn.get_golden_function(ttnn.experimental.create_qkv_heads_from_separate_tensors)

    explicit = golden(query, key_value, num_heads=2, num_kv_heads=2)
    omitted = golden(query, key_value, num_heads=2)

    for expected, actual in zip(explicit, omitted):
        assert torch.equal(expected, actual)


def test_create_qkv_heads_from_separate_tensors_golden_accepts_bound_argument_names():
    query, key_value = _qkv_inputs()
    golden = ttnn.get_golden_function(ttnn.experimental.create_qkv_heads_from_separate_tensors)

    positional = golden(query, key_value, num_heads=2, num_kv_heads=2)
    keyword = golden(input=query, input_kv=key_value, num_heads=2, num_kv_heads=2)

    for expected, actual in zip(positional, keyword):
        assert torch.equal(expected, actual)
