# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


@pytest.mark.parametrize(
    "op_name",
    [
        "scale_mask_softmax",
        "scale_mask_softmax_in_place",
        "scale_causal_mask_hw_dims_softmax_in_place",
    ],
)
def test_scale_mask_softmax_golden_preserves_bfloat16_dtype(op_name):
    torch.manual_seed(0)
    input_tensor = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16)
    mask = torch.randn(1, 1, 1, 64, dtype=torch.bfloat16)
    golden = ttnn.get_golden_function(getattr(ttnn, op_name))

    output = golden(input_tensor, 0.5, mask)

    expected = torch.softmax(input_tensor.float() * 0.5 + mask.float(), dim=-1).to(torch.bfloat16)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, expected)


def test_scale_mask_softmax_golden_keeps_float32():
    torch.manual_seed(0)
    input_tensor = torch.randn(1, 1, 4, 32)
    mask = torch.randn(1, 1, 1, 32)
    golden = ttnn.get_golden_function(ttnn.scale_mask_softmax)

    output = golden(input_tensor, 0.5, mask)

    expected = torch.softmax(input_tensor * 0.5 + mask, dim=-1)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, expected)
