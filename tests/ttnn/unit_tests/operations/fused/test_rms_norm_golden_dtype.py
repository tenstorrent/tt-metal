# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def _rms_norm_reference(input_tensor, weight=None):
    x = input_tensor.float()
    normalized = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-12)
    if weight is not None:
        normalized = normalized * weight.float()
    return normalized.to(input_tensor.dtype)


def test_rms_norm_golden_without_weight_keeps_bfloat16():
    torch.manual_seed(0)
    input_tensor = torch.randn(2, 8, 64, dtype=torch.bfloat16)

    output = ttnn.get_golden_function(ttnn.rms_norm)(input_tensor)

    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, _rms_norm_reference(input_tensor))


def test_rms_norm_golden_with_bfloat16_weight_keeps_float32():
    torch.manual_seed(0)
    input_tensor = torch.randn(2, 8, 64, dtype=torch.float32)
    weight = torch.randn(64, dtype=torch.bfloat16)

    output = ttnn.get_golden_function(ttnn.rms_norm)(input_tensor, weight=weight)

    assert output.dtype == torch.float32
    torch.testing.assert_close(output, _rms_norm_reference(input_tensor, weight))


def test_rms_norm_golden_with_float32_weight_keeps_bfloat16():
    torch.manual_seed(0)
    input_tensor = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    weight = torch.randn(64, dtype=torch.float32)

    output = ttnn.get_golden_function(ttnn.rms_norm)(input_tensor, weight=weight)

    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, _rms_norm_reference(input_tensor, weight))


def test_rms_norm_golden_float32_control():
    torch.manual_seed(0)
    input_tensor = torch.randn(2, 8, 64, dtype=torch.float32)
    weight = torch.randn(64, dtype=torch.float32)

    output = ttnn.get_golden_function(ttnn.rms_norm)(input_tensor, weight=weight)

    assert output.dtype == torch.float32
    torch.testing.assert_close(output, _rms_norm_reference(input_tensor, weight))
