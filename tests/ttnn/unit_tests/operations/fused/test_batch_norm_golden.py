# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
@pytest.mark.parametrize(
    "input_dtype,parameter_dtype", [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)]
)
def test_batch_norm_golden_accepts_mixed_precision_parameters(training, input_dtype, parameter_dtype):
    input_tensor = torch.arange(32, dtype=input_dtype).reshape(2, 4, 2, 2) / 8
    shape = (1, 4, 1, 1)
    running_mean = torch.zeros(shape, dtype=parameter_dtype)
    running_var = torch.ones(shape, dtype=parameter_dtype)
    weight = torch.ones(shape, dtype=parameter_dtype)
    bias = torch.full(shape, 0.25, dtype=parameter_dtype)

    reference_mean = running_mean.flatten().float().clone()
    reference_var = running_var.flatten().float().clone()
    expected = torch.nn.functional.batch_norm(
        input_tensor.float(), reference_mean, reference_var, weight.flatten().float(), bias.flatten().float(), training
    ).to(input_dtype)

    golden = ttnn.get_golden_function(ttnn.batch_norm)
    actual = golden(
        input_tensor, running_mean=running_mean, running_var=running_var, weight=weight, bias=bias, training=training
    )

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(running_mean.flatten(), reference_mean.to(parameter_dtype))
    torch.testing.assert_close(running_var.flatten(), reference_var.to(parameter_dtype))
