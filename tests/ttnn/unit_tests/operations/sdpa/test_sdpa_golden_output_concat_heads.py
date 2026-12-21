# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def test_scaled_dot_product_attention_golden_output_concat_heads():
    torch.manual_seed(0)
    query = torch.randn(1, 4, 5, 8)
    key = torch.randn(1, 2, 5, 8)
    value = torch.randn(1, 2, 5, 6)
    golden = ttnn.get_golden_function(ttnn.transformer.scaled_dot_product_attention)

    head_major = golden(query, key, value, is_causal=False)
    concat_heads = golden(query, key, value, is_causal=False, output_concat_heads=True)

    assert tuple(concat_heads.shape) == (1, 1, 5, 24)
    torch.testing.assert_close(concat_heads, head_major.transpose(1, 2).reshape(1, 1, 5, 24))
