# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


@pytest.mark.parametrize(
    "input_dtype, output_dtype_name, expected_dtype",
    [
        (torch.bfloat16, "float32", torch.float32),
        (torch.float32, "bfloat16", torch.bfloat16),
    ],
    ids=["bf16-to-fp32", "fp32-to-bf16"],
)
def test_layer_norm_golden_honours_output_dtype(input_dtype, output_dtype_name, expected_dtype):
    golden = ttnn.get_golden_function(ttnn.layer_norm)
    output_dtype = getattr(ttnn, output_dtype_name)
    torch.manual_seed(0)
    input_tensor = torch.randn(2, 4, 8, 32, dtype=input_dtype)
    weight = torch.randn(1, 1, 32, dtype=input_dtype)
    bias = torch.randn(1, 1, 32, dtype=input_dtype)

    output = golden(input_tensor, epsilon=1e-5, weight=weight, bias=bias, dtype=output_dtype)

    compute_dtype = torch.promote_types(input_dtype, expected_dtype)
    expected = torch.nn.functional.layer_norm(
        input_tensor.to(compute_dtype),
        (input_tensor.shape[-1],),
        weight.reshape(-1).to(compute_dtype),
        bias.reshape(-1).to(compute_dtype),
        eps=1e-5,
    ).to(expected_dtype)
    assert output.dtype == expected_dtype
    torch.testing.assert_close(output, expected)
