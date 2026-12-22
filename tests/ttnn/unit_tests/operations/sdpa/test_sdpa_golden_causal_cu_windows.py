# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


@pytest.mark.parametrize("is_causal", [False, True], ids=["non-causal", "causal"])
def test_scaled_dot_product_attention_golden_honors_cu_window_seqlens(is_causal):
    torch.manual_seed(20)
    query = torch.randn(1, 2, 7, 4)
    key = torch.randn(1, 1, 7, 4)
    value = torch.randn_like(key)
    cu_window_seqlens = torch.tensor([0, 3, 7], dtype=torch.int32)
    golden = ttnn.get_golden_function(ttnn.transformer.scaled_dot_product_attention)

    actual = golden(query, key, value, is_causal=is_causal, cu_window_seqlens=cu_window_seqlens)

    allowed = torch.zeros((7, 7), dtype=torch.bool)
    boundaries = cu_window_seqlens.tolist()
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        allowed[start:stop, start:stop] = True
    if is_causal:
        allowed &= torch.tril(torch.ones((7, 7), dtype=torch.bool))
    expected = torch.nn.functional.scaled_dot_product_attention(
        query,
        key.repeat_interleave(2, dim=1),
        value.repeat_interleave(2, dim=1),
        attn_mask=allowed.reshape(1, 1, 7, 7),
    )
    torch.testing.assert_close(actual, expected)
